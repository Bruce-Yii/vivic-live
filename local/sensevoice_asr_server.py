"""
Local streaming ASR + Online Speech Enhancement + 3D-Speaker Diarization/Lock server
powered by FunAudioLLM SenseVoiceSmall + Neural Silero VAD + DPDFNet2/GTCRN + 3D-Speaker
(Sherpa-ONNX on CPU) for Vivic Live (`LIVE_ASR_PROVIDER=local`).

Runs 100% on CPU so there is ZERO Apple Silicon Metal GPU contention with MLX LLM + MLX TTS:
  1. Causal online speech denoising (DPDFNet2 ~2.9ms/32ms frame or GTCRN ~1.2ms/frame)
     runs per-session ahead of VAD, ASR, and speaker embeddings (registration & matching
     always share the exact same enhanced audio pipeline).
  2. Neural Silero VAD rejects hum/clicks while recognizing quiet AGC microphones.
  3. 3D-Speaker ERes2Net (512-d, ~20ms/utt) provides:
     - Meeting mode: real-time online cosine clustering (`spk_A`, `spk_B`, ...),
       merge support, and clean speech sample emission for voice-preview naming.
     - Single-user mode: silent background primary-speaker enrollment emitting
       `primary_speaker.progress` / `primary_speaker.ready` so "只听我说" lights up
       automatically, then tags each utterance with `is_primary` & `speaker_sim`.

Protocol (100% backward compatible with local/asr_server.py):
  client -> server : binary PCM16 mono 16 kHz frames; text "EOS" to flush;
                     or JSON control {"cmd": "config"|"reset_speakers"|"merge_speakers"|"primary_reset", ...}
  server -> client : JSON utterance {"key", "text", "definite", "start_ms", "end_ms",
                                     optional "speaker_id", "speaker_label", "speaker_sim", "is_primary", "audio_ms"}
                     or JSON control {"event": "primary_speaker.progress"|"primary_speaker.ready"|"speaker.sample", ...}
"""
import argparse
import asyncio
import base64
import json
import os
import re
import threading
import time
import numpy as np
import sherpa_onnx
import websockets

PUNCT_ONLY_RE = re.compile(r"^[\s\.,!?;:，。！？；：、…—\-~·\"'‘’“”()（）\[\]【】]+$")
SPEAKER_LETTERS = "ABCDEFGHIJKL"


class SenseVoiceAsr:
    def __init__(
        self,
        model_dir: str,
        num_threads: int = 4,
        language: str = "zh",
        vad_model: str = "",
        denoiser_model: str = "",
        denoiser_kind: str = "dpdfnet",
        speaker_model: str = "",
        speaker_threads: int = 2,
    ):
        t0 = time.perf_counter()
        int8_model = os.path.join(model_dir, "model.int8.onnx")
        fp32_model = os.path.join(model_dir, "model.onnx")
        model_path = int8_model if os.path.isfile(int8_model) else fp32_model
        tokens_path = os.path.join(model_dir, "tokens.txt")
        if not os.path.isfile(model_path) or not os.path.isfile(tokens_path):
            raise FileNotFoundError(f"SenseVoice model/tokens not found in {model_dir}")
        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model_path,
            tokens=tokens_path,
            num_threads=num_threads,
            use_itn=True,
            language=language,
            debug=False,
        )
        self.vad_model = vad_model if (vad_model and os.path.isfile(vad_model)) else ""
        self.denoiser_model = (
            denoiser_model
            if (denoiser_model and os.path.isfile(denoiser_model) and hasattr(sherpa_onnx, "OnlineSpeechDenoiser"))
            else ""
        )
        self.denoiser_kind = denoiser_kind if denoiser_kind in ("dpdfnet", "gtcrn") else "dpdfnet"
        self.lock = threading.Lock()
        self.speaker_lock = threading.Lock()
        self.speaker_ext = None
        if speaker_model and os.path.isfile(speaker_model):
            scfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=speaker_model,
                num_threads=max(1, int(speaker_threads)),
                debug=False,
            )
            self.speaker_ext = sherpa_onnx.SpeakerEmbeddingExtractor(scfg)

        # Warmup ASR & speaker extractor
        self.transcribe_sync(np.zeros(16000, dtype=np.float32))
        if self.speaker_ext is not None:
            self.extract_embedding_sync(np.zeros(16000, dtype=np.float32))

        print(
            f"[sensevoice-asr] ready in {time.perf_counter() - t0:.2f}s "
            f"model={os.path.basename(model_path)} threads={num_threads} "
            f"vad={'silero' if self.vad_model else 'rms'} "
            f"denoiser={self.denoiser_kind if self.denoiser_model else 'off'} "
            f"speaker={'3d-speaker' if self.speaker_ext is not None else 'off'}",
            flush=True,
        )

    def create_vad(self, endpoint_ms: int, threshold: float = 0.35):
        if not self.vad_model:
            return None
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = self.vad_model
        cfg.silero_vad.threshold = threshold
        cfg.silero_vad.min_silence_duration = max(0.25, endpoint_ms / 1000.0)
        cfg.silero_vad.min_speech_duration = 0.16
        cfg.silero_vad.max_speech_duration = 25.0
        cfg.silero_vad.window_size = 512
        cfg.sample_rate = 16000
        cfg.num_threads = 1
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)

    def create_denoiser(self):
        if not self.denoiser_model or not hasattr(sherpa_onnx, "OnlineSpeechDenoiser"):
            return None
        if self.denoiser_kind == "gtcrn":
            mcfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=self.denoiser_model),
                num_threads=1,
                debug=False,
            )
        else:
            mcfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(model=self.denoiser_model),
                num_threads=1,
                debug=False,
            )
        return sherpa_onnx.OnlineSpeechDenoiser(sherpa_onnx.OnlineSpeechDenoiserConfig(model=mcfg))

    def transcribe_sync(self, pcm_f32: np.ndarray) -> str:
        if len(pcm_f32) < 2400:  # <150ms
            return ""
        t0 = time.perf_counter()
        with self.lock:
            s = self.rec.create_stream()
            s.accept_waveform(16000, pcm_f32)
            self.rec.decode_stream(s)
            text = (s.result.text or "").strip()
        if not text or PUNCT_ONLY_RE.match(text):
            return ""
        dt = (time.perf_counter() - t0) * 1000
        print(f"[sensevoice-asr] {len(pcm_f32)/16000:.2f}s -> {dt:.0f}ms: {text}", flush=True)
        return text

    def extract_embedding_sync(self, pcm_f32: np.ndarray):
        if self.speaker_ext is None or len(pcm_f32) < 12000:  # require >= 0.75s for voiceprint check
            return None
        with self.speaker_lock:
            s = self.speaker_ext.create_stream()
            s.accept_waveform(16000, pcm_f32)
            s.input_finished()
            vec = np.asarray(self.speaker_ext.compute(s), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm < 1e-6:
            return None
        return vec / norm


async def session_handler_silero(
    ws,
    rec: SenseVoiceAsr,
    endpoint_ms: int,
    partial_interval_ms: int,
    vad_thresh: float,
    speaker_thresh: float = 0.45,
    primary_thresh: float = 0.46,
):
    loop = asyncio.get_running_loop()
    vad = rec.create_vad(endpoint_ms, threshold=vad_thresh)
    denoiser = rec.create_denoiser()
    window = 512
    pending = np.zeros(0, dtype=np.float32)
    audio_ms = 0.0
    utt_start_ms = 0.0
    in_speech = False
    since_partial_ms = 0.0
    last_text = ""
    seq = 0
    pre_roll: list[np.ndarray] = []
    live_chunks: list[np.ndarray] = []
    infer_busy = False

    # Speaker mode & anti-echo state (session-scoped, memory-only)
    mode = "single"  # "single" | "meeting"
    speaker_lock_enabled = False
    assistant_audible = False
    last_audible_end = 0.0

    # Meeting diarization state
    clusters: list[dict] = []
    next_cluster_idx = 0
    last_speaker: tuple[str, str] | None = None

    # Single-user primary speaker voiceprint state ("只听我说")
    primary_samples: list[np.ndarray] = []
    primary_rms_samples: list[float] = []
    primary_ms = 0
    primary_emb: np.ndarray | None = None
    primary_rms: float = 0.0
    primary_ready_sent = False

    def is_contaminated() -> bool:
        return assistant_audible or (last_audible_end > 0.0 and (time.monotonic() - last_audible_end) < 0.65)

    def reset_meeting_speakers():
        nonlocal clusters, next_cluster_idx, last_speaker
        clusters = []
        next_cluster_idx = 0
        last_speaker = None

    def reset_primary_speaker():
        nonlocal primary_samples, primary_rms_samples, primary_ms, primary_emb, primary_rms, primary_ready_sent
        primary_samples = []
        primary_rms_samples = []
        primary_ms = 0
        primary_emb = None
        primary_rms = 0.0
        primary_ready_sent = False

    async def send_json(obj: dict):
        try:
            await ws.send(json.dumps(obj, ensure_ascii=False))
        except Exception:
            pass

    async def emit(text: str, definite: bool, cur_seq: int, s_ms: float, e_ms: float, extra: dict | None = None):
        payload = {
            "key": str(cur_seq),
            "text": text,
            "definite": definite,
            "start_ms": int(s_ms),
            "end_ms": int(e_ms),
        }
        if extra:
            payload.update(extra)
        await send_json(payload)

    async def run_partial(snapshot: np.ndarray, cur_seq: int, s_ms: float, e_ms: float):
        nonlocal infer_busy, last_text
        try:
            text = await loop.run_in_executor(None, rec.transcribe_sync, snapshot)
            if cur_seq == seq and in_speech and text and text != last_text:
                last_text = text
                extra: dict = {"audio_ms": int(round(snapshot.size / 16.0))}
                # When "只听我说" is active, score sliding window >= 0.9s on partials so TV/bystanders
                # NEVER barge-in or interrupt Vivic before final!
                if mode == "single" and speaker_lock_enabled and primary_emb is not None and snapshot.size >= 14400:
                    tail = snapshot[-24000:] if snapshot.size > 24000 else snapshot
                    rms_val = float(np.sqrt(np.mean(tail * tail))) if tail.size else 0.0
                    emb = await loop.run_in_executor(None, rec.extract_embedding_sync, tail)
                    if emb is not None:
                        sim = float(np.dot(emb, primary_emb))
                        near_ok = (primary_rms <= 0.0) or (rms_val >= primary_rms * 0.36)
                        extra["speaker_sim"] = round(sim, 3)
                        extra["is_primary"] = bool(sim >= primary_thresh and near_ok)
                await emit(text, False, cur_seq, s_ms, e_ms, extra)
        except Exception as e:
            print(f"[sensevoice-asr] partial err: {e}", flush=True)
        finally:
            infer_busy = False

    async def analyze_meeting_speaker(samples: np.ndarray, final_text: str, contaminated: bool) -> dict:
        nonlocal next_cluster_idx, last_speaker
        dur_ms = int(round(samples.size / 16.0))
        extra: dict = {"audio_ms": dur_ms}
        if rec.speaker_ext is None:
            return extra
        rms_val = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        emb = None
        if not contaminated and samples.size >= 16000:
            emb = await loop.run_in_executor(None, rec.extract_embedding_sync, samples)

        chosen = None
        best_sim = 0.0
        if emb is not None:
            for c in clusters:
                sim = float(np.dot(emb, c["emb"]))
                if sim > best_sim:
                    best_sim = sim
                    chosen = c
            if chosen is not None and best_sim >= speaker_thresh:
                merged = 0.75 * chosen["emb"] + 0.25 * emb
                norm = float(np.linalg.norm(merged))
                if norm > 1e-6:
                    chosen["emb"] = merged / norm
                chosen["count"] += 1
            elif samples.size >= 17600 and len(clusters) < 24:
                idx = next_cluster_idx
                next_cluster_idx += 1
                if idx < len(SPEAKER_LETTERS):
                    suffix = SPEAKER_LETTERS[idx]
                else:
                    suffix = str(idx + 1)
                chosen = {
                    "id": f"spk_{suffix}",
                    "label": f"说话人 {suffix}",
                    "emb": emb,
                    "count": 1,
                    "best_sample_ms": 0,
                }
                clusters.append(chosen)
                best_sim = 1.0
            elif chosen is not None and best_sim >= max(0.32, speaker_thresh - 0.10):
                chosen["count"] += 1
            else:
                chosen = None

        if chosen is not None:
            last_speaker = (chosen["id"], chosen["label"])
            extra["speaker_id"] = chosen["id"]
            extra["speaker_label"] = chosen["label"]
            extra["speaker_sim"] = round(best_sim, 3)
            # Emit a clean voice sample for immediate playback + idle voice-clone preview
            if not contaminated and rms_val >= 0.010 and dur_ms >= 1500:
                prev_ms = chosen["best_sample_ms"]
                target = 3200
                better = prev_ms == 0 or (
                    2000 <= dur_ms <= 4500 and abs(dur_ms - target) < abs(prev_ms - target) - 350
                )
                if better:
                    chosen["best_sample_ms"] = min(dur_ms, 4200)
                    clipped = samples[: int(4.2 * 16000)]
                    pcm_bytes = (np.clip(clipped, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                    await send_json({
                        "event": "speaker.sample",
                        "speaker_id": chosen["id"],
                        "speaker_label": chosen["label"],
                        "sample_rate": 16000,
                        "duration_ms": int(round(clipped.size / 16.0)),
                        "text": final_text,
                        "pcm16_base64": base64.b64encode(pcm_bytes).decode("ascii"),
                    })
        elif last_speaker is not None:
            extra["speaker_id"] = last_speaker[0]
            extra["speaker_label"] = last_speaker[1]
        return extra

    async def analyze_single_speaker(samples: np.ndarray, final_text: str, contaminated: bool) -> dict:
        nonlocal primary_ms, primary_emb, primary_rms, primary_ready_sent
        dur_ms = int(round(samples.size / 16.0))
        extra: dict = {"audio_ms": dur_ms}
        if rec.speaker_ext is None:
            return extra
        rms_val = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0

        # Progressive background enrollment for "只听我说" (with inter-sample consistency check
        # + near-field RMS calibration so far-field TV audio is decisively rejected!)
        if primary_emb is None:
            extra["is_primary"] = True
            if not contaminated and samples.size >= 19200 and rms_val >= 0.012 and len(final_text) >= 4:
                emb = await loop.run_in_executor(None, rec.extract_embedding_sync, samples)
                if emb is not None:
                    if primary_samples:
                        ref = np.mean(np.stack(primary_samples, axis=0), axis=0)
                        ref_norm = float(np.linalg.norm(ref))
                        sim_prev = float(np.dot(emb, ref / ref_norm)) if ref_norm > 1e-6 else 1.0
                        if sim_prev < 0.40:
                            # Inconsistent voices during enrollment: discard both and wait for two consistent turns
                            primary_samples[:] = []
                            primary_rms_samples[:] = []
                            primary_ms = 0
                        else:
                            primary_samples.append(emb)
                            primary_rms_samples.append(rms_val)
                            primary_ms += dur_ms
                    else:
                        primary_samples.append(emb)
                        primary_rms_samples.append(rms_val)
                        primary_ms += dur_ms
                    await send_json({
                        "event": "primary_speaker.progress",
                        "collected_ms": min(5000, primary_ms),
                        "target_ms": 5000,
                    })
                    if len(primary_samples) >= 2 and primary_ms >= 4500:
                        avg = np.mean(np.stack(primary_samples, axis=0), axis=0)
                        norm = float(np.linalg.norm(avg))
                        if norm > 1e-6:
                            primary_emb = avg / norm
                            primary_rms = float(np.median(primary_rms_samples)) if primary_rms_samples else rms_val
                            primary_ready_sent = True
                            await send_json({
                                "event": "primary_speaker.ready",
                                "collected_ms": max(5000, primary_ms),
                                "samples": len(primary_samples),
                            })
            return extra

        # Primary voiceprint is ready: score >= 0.75s utterances (even during playback so
        # TV/bystander interruptions are rejected while Vivic keeps speaking!).
        if samples.size < 12000:
            near_ok = (primary_rms <= 0.0) or (rms_val >= primary_rms * 0.42)
            extra["is_primary"] = bool(near_ok)
            return extra

        emb = await loop.run_in_executor(None, rec.extract_embedding_sync, samples)
        if emb is None:
            extra["is_primary"] = True
            return extra
        sim = float(np.dot(emb, primary_emb))
        near_ok = (primary_rms <= 0.0) or (rms_val >= primary_rms * 0.36)
        is_primary = bool(sim >= primary_thresh and near_ok)
        extra["speaker_sim"] = round(sim, 3)
        extra["is_primary"] = is_primary
        return extra

    async def emit_vad_segments():
        nonlocal in_speech, since_partial_ms, last_text, seq, live_chunks
        while not vad.empty():
            seg = vad.front
            samples = np.asarray(seg.samples, dtype=np.float32)
            s_ms = (seg.start / 16000.0) * 1000.0
            e_ms = s_ms + (samples.size / 16000.0) * 1000.0
            vad.pop()
            cur_seq = seq
            seq += 1
            prev_text = last_text
            last_text = ""
            live_chunks = []
            in_speech = False
            since_partial_ms = 0.0
            contaminated = is_contaminated()
            try:
                text = await loop.run_in_executor(None, rec.transcribe_sync, samples)
                final_text = text or prev_text
                if final_text:
                    if mode == "meeting":
                        extra = await analyze_meeting_speaker(samples, final_text, contaminated)
                    else:
                        extra = await analyze_single_speaker(samples, final_text, contaminated)
                    await emit(final_text, True, cur_seq, s_ms, e_ms, extra)
            except Exception as e:
                print(f"[sensevoice-asr] final err: {e}", flush=True)

    async def feed_audio(samples_f32: np.ndarray):
        nonlocal pending, audio_ms, in_speech, utt_start_ms, live_chunks, pre_roll, since_partial_ms, infer_busy
        if samples_f32.size == 0:
            return
        pending = np.concatenate([pending, samples_f32])
        while pending.size >= window:
            frame = pending[:window]
            pending = pending[window:]
            audio_ms += (window / 16000.0) * 1000.0
            vad.accept_waveform(frame)
            speech_now = vad.is_speech_detected()
            if speech_now:
                if not in_speech:
                    in_speech = True
                    utt_start_ms = max(0.0, audio_ms - sum(len(c) for c in pre_roll) / 16.0)
                    live_chunks = list(pre_roll)
                    pre_roll = []
                    since_partial_ms = 0.0
                live_chunks.append(frame)
                since_partial_ms += (window / 16000.0) * 1000.0
                total_samples = sum(len(c) for c in live_chunks)
                if since_partial_ms >= partial_interval_ms and not infer_busy and total_samples >= 4800:
                    since_partial_ms = 0.0
                    infer_busy = True
                    snap = np.concatenate(live_chunks)
                    asyncio.create_task(run_partial(snap, seq, utt_start_ms, audio_ms))
            else:
                pre_roll.append(frame)
                while sum(len(c) for c in pre_roll) > 4096 and len(pre_roll) > 1:
                    pre_roll.pop(0)
            if not vad.empty():
                await emit_vad_segments()

    def handle_control(msg_str: str):
        nonlocal mode, speaker_lock_enabled, assistant_audible, last_audible_end, last_speaker
        try:
            obj = json.loads(msg_str)
        except Exception:
            return
        if not isinstance(obj, dict):
            return
        cmd = obj.get("cmd")
        if cmd == "config":
            new_mode = obj.get("mode")
            if new_mode in ("meeting", "single") and new_mode != mode:
                mode = new_mode
                reset_meeting_speakers()
            if isinstance(obj.get("speaker_lock"), bool):
                speaker_lock_enabled = obj["speaker_lock"]
            if isinstance(obj.get("assistant_audible"), bool):
                if assistant_audible and not obj["assistant_audible"]:
                    last_audible_end = time.monotonic()
                assistant_audible = obj["assistant_audible"]
        elif cmd == "reset_speakers":
            reset_meeting_speakers()
        elif cmd == "primary_reset":
            reset_primary_speaker()
        elif cmd == "merge_speakers":
            from_id = str(obj.get("from_id", "")).strip()
            to_id = str(obj.get("to_id", "")).strip()
            if from_id and to_id and from_id != to_id:
                src = next((c for c in clusters if c["id"] == from_id), None)
                dst = next((c for c in clusters if c["id"] == to_id), None)
                if src is not None and dst is not None:
                    w_dst = max(1, int(dst["count"]))
                    w_src = max(1, int(src["count"]))
                    merged = (dst["emb"] * w_dst + src["emb"] * w_src) / (w_dst + w_src)
                    norm = float(np.linalg.norm(merged))
                    if norm > 1e-6:
                        dst["emb"] = merged / norm
                    dst["count"] = w_dst + w_src
                    clusters[:] = [c for c in clusters if c["id"] != from_id]
                    if last_speaker and last_speaker[0] == from_id:
                        last_speaker = (dst["id"], dst["label"])

    try:
        async for msg in ws:
            if isinstance(msg, (bytes, bytearray)):
                pcm = np.frombuffer(msg, dtype=np.int16).astype(np.float32) / 32768.0
                if pcm.size == 0:
                    continue
                if denoiser is not None:
                    out = denoiser(pcm, 16000)
                    clean = np.asarray(out.samples, dtype=np.float32)
                    await feed_audio(clean)
                else:
                    await feed_audio(pcm)
            elif msg == "EOS":
                if denoiser is not None:
                    flushed = denoiser.flush()
                    if flushed.samples:
                        await feed_audio(np.asarray(flushed.samples, dtype=np.float32))
                vad.flush()
                await emit_vad_segments()
            elif isinstance(msg, str) and msg.startswith("{"):
                handle_control(msg)
    except websockets.exceptions.ConnectionClosed:
        pass


async def session_handler_rms(ws, rec: SenseVoiceAsr, endpoint_ms: int, partial_interval_ms: int, rms_thresh: float):
    loop = asyncio.get_running_loop()
    audio_ms = 0.0
    utt_start_ms = 0.0
    in_speech = False
    silence_ms = 0.0
    speech_ms = 0.0
    since_partial_ms = 0.0
    last_text = ""
    seq = 0
    pre_roll: list[np.ndarray] = []
    utt_chunks: list[np.ndarray] = []
    infer_busy = False
    noise_floor = rms_thresh * 0.4

    async def emit(text: str, definite: bool, cur_seq: int, s_ms: float, e_ms: float):
        try:
            await ws.send(json.dumps({
                "key": str(cur_seq),
                "text": text,
                "definite": definite,
                "start_ms": int(s_ms),
                "end_ms": int(e_ms),
            }, ensure_ascii=False))
        except Exception:
            pass

    async def run_partial(snapshot: np.ndarray, cur_seq: int, s_ms: float, e_ms: float):
        nonlocal infer_busy, last_text
        try:
            text = await loop.run_in_executor(None, rec.transcribe_sync, snapshot)
            if cur_seq == seq and in_speech and text and text != last_text:
                last_text = text
                extra: dict = {"audio_ms": int(round(snapshot.size / 16.0))}
                # When "只听我说" is active, score sliding window >= 0.9s on partials so TV/bystanders
                # NEVER barge-in or interrupt Vivic before final!
                if mode == "single" and speaker_lock_enabled and primary_emb is not None and snapshot.size >= 14400:
                    tail = snapshot[-24000:] if snapshot.size > 24000 else snapshot
                    rms_val = float(np.sqrt(np.mean(tail * tail))) if tail.size else 0.0
                    emb = await loop.run_in_executor(None, rec.extract_embedding_sync, tail)
                    if emb is not None:
                        sim = float(np.dot(emb, primary_emb))
                        near_ok = (primary_rms <= 0.0) or (rms_val >= primary_rms * 0.36)
                        extra["speaker_sim"] = round(sim, 3)
                        extra["is_primary"] = bool(sim >= primary_thresh and near_ok)
                await emit(text, False, cur_seq, s_ms, e_ms, extra)
        except Exception as e:
            print(f"[sensevoice-asr] partial err: {e}", flush=True)
        finally:
            infer_busy = False

    async def finalize():
        nonlocal in_speech, silence_ms, speech_ms, since_partial_ms, last_text, seq, utt_chunks
        if not utt_chunks:
            in_speech = False
            return
        cur_seq = seq
        s_ms = utt_start_ms
        e_ms = audio_ms
        full = np.concatenate(utt_chunks)
        trim_samples = int(max(0.0, silence_ms - 140.0) * 16.0)
        if trim_samples > 0 and full.size - trim_samples >= 3200:
            full = full[:-trim_samples]
        utt_chunks = []
        in_speech = False
        silence_ms = 0.0
        speech_ms = 0.0
        since_partial_ms = 0.0
        prev_text = last_text
        last_text = ""
        seq += 1
        try:
            text = await loop.run_in_executor(None, rec.transcribe_sync, full)
            final_text = text or prev_text
            if final_text:
                await emit(final_text, True, cur_seq, s_ms, e_ms)
        except Exception as e:
            print(f"[sensevoice-asr] final err: {e}", flush=True)

    try:
        async for msg in ws:
            if isinstance(msg, (bytes, bytearray)):
                pcm = np.frombuffer(msg, dtype=np.int16).astype(np.float32) / 32768.0
                if pcm.size == 0:
                    continue
                dur_ms = (pcm.size / 16000.0) * 1000.0
                audio_ms += dur_ms
                energy = float(np.sqrt(np.mean(pcm * pcm)))
                onset_thresh = max(rms_thresh, min(0.018, noise_floor * 2.0))
                hold_thresh = max(rms_thresh * 0.7, min(0.013, noise_floor * 1.45))
                if not in_speech:
                    if energy < onset_thresh:
                        noise_floor = min(0.009, noise_floor * 0.94 + energy * 0.06)
                    pre_roll.append(pcm)
                    while sum(len(c) for c in pre_roll) > 3840 and len(pre_roll) > 1:
                        pre_roll.pop(0)
                    if energy >= onset_thresh:
                        in_speech = True
                        utt_start_ms = max(0.0, audio_ms - sum(len(c) for c in pre_roll) / 16.0)
                        utt_chunks = list(pre_roll)
                        pre_roll = []
                        speech_ms = dur_ms
                        silence_ms = 0.0
                        since_partial_ms = dur_ms
                else:
                    utt_chunks.append(pcm)
                    since_partial_ms += dur_ms
                    if energy >= hold_thresh:
                        speech_ms += dur_ms
                        silence_ms = 0.0
                    else:
                        silence_ms += dur_ms

                    if silence_ms >= endpoint_ms and speech_ms >= 180.0:
                        await finalize()
                    elif silence_ms >= endpoint_ms and speech_ms < 180.0:
                        utt_chunks = []
                        in_speech = False
                        silence_ms = 0.0
                        speech_ms = 0.0
                    elif sum(len(c) for c in utt_chunks) >= 16000 * 25:
                        await finalize()
                    elif since_partial_ms >= partial_interval_ms and not infer_busy and speech_ms >= 200.0 and silence_ms < 120.0:
                        since_partial_ms = 0.0
                        infer_busy = True
                        snap = np.concatenate(utt_chunks)
                        asyncio.create_task(run_partial(snap, seq, utt_start_ms, audio_ms))
            elif msg == "EOS":
                await finalize()
    except websockets.exceptions.ConnectionClosed:
        pass


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--vad-model", default="")
    ap.add_argument("--vad-thresh", type=float, default=0.35)
    ap.add_argument("--denoiser-model", default="")
    ap.add_argument("--denoiser-kind", choices=["dpdfnet", "gtcrn"], default="dpdfnet")
    ap.add_argument("--speaker-model", default="")
    ap.add_argument("--speaker-threads", type=int, default=2)
    ap.add_argument("--speaker-thresh", type=float, default=0.45)
    ap.add_argument("--primary-thresh", type=float, default=0.46)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--language", default="zh")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6016)
    ap.add_argument("--endpoint-ms", type=int, default=450)
    ap.add_argument("--partial-ms", type=int, default=300)
    ap.add_argument("--rms-thresh", type=float, default=0.005)
    a = ap.parse_args()
    rec = SenseVoiceAsr(
        a.model_dir,
        num_threads=a.threads,
        language=a.language,
        vad_model=a.vad_model,
        denoiser_model=a.denoiser_model,
        denoiser_kind=a.denoiser_kind,
        speaker_model=a.speaker_model,
        speaker_threads=a.speaker_threads,
    )
    print(f"sensevoice-asr ready on ws://{a.host}:{a.port} (endpoint={a.endpoint_ms}ms)", flush=True)
    handler = (
        (lambda ws: session_handler_silero(ws, rec, a.endpoint_ms, a.partial_ms, a.vad_thresh, a.speaker_thresh, a.primary_thresh))
        if rec.vad_model
        else (lambda ws: session_handler_rms(ws, rec, a.endpoint_ms, a.partial_ms, a.rms_thresh))
    )
    async with websockets.serve(handler, a.host, a.port, max_size=2**20, ping_interval=20):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
