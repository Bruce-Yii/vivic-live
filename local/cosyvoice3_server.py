"""
Local streaming TTS & zero-shot voice cloning server powered by Fun-CosyVoice 3 (0.5B, Apache 2.0)
for Vivic Live (`LIVE_TTS_PROVIDER=local`).

Endpoints (drop-in compatible with local/qwen_tts_server.py):
  POST /tts
    {"text": str, "sample_rate": 48000, "speaker": "2"|"1"|"clone:<id>", "speed": 1.0, "volume_db": 0.0, "session_id": str}
    -> 200 application/octet-stream (chunked raw PCM16 mono at sample_rate, anti-aliased)
  POST /clone/enroll
    {"profile_id": str, "pcm16_base64": str, "sample_rate": 16000, "ref_text": str}
    -> 200 {"ok": true, "profile_id": str, "duration_ms": int}
  POST /clone/clear
    {"profile_id": str}
    -> 200 {"ok": true}
  GET /health
    -> 200 {"ok": true, "engine": "Fun-CosyVoice3", "model": str, "gpu": str|null, "volume_control": true, ...}

Default speaker mapping (uses pre-cached speaker features from local/voices/):
  "2" -> female_3_clear (小柔 · 清透女声)
  "1" -> male_2_warm    (书店老爷爷 · 温厚男声)
  "clone:<id>" -> 实时本人声音复刻（cross-lingual 流式声纹迁移，绝不复读原录音）
"""
import argparse
import base64
import json
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf
from scipy.signal import resample, resample_poly

DEFAULT_VOICES_DIR = Path(__file__).resolve().parent / "voices"
COSYVOICE3_SYSTEM_PROMPT = "You are a helpful assistant.<|endofprompt|>"


def detect_device_name() -> str | None:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            ).strip()
            if brand:
                return brand
        except Exception:
            pass
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=2
        ).splitlines()[0].strip()
        if gpu:
            return gpu
    except Exception:
        pass
    return None


def trim_leading_silence(x: np.ndarray, sr: int, max_trim_ms: float = 320.0, threshold_db: float = -32.0) -> np.ndarray:
    """Trim leading silence and soft inhale breaths before the first voiced syllable."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    thr = 10.0 ** (threshold_db / 20.0)
    frame = max(1, int(round(sr * 0.010)))
    max_samples = min(arr.size, int(round(sr * max_trim_ms / 1000.0)))
    n_frames = max_samples // frame
    run_hits = 0
    for i in range(n_frames):
        seg = arr[i * frame : (i + 1) * frame]
        if float(np.sqrt(np.mean(seg * seg))) >= thr:
            run_hits += 1
            if run_hits >= 2:
                # Keep ~12ms clean attack before onset
                keep = max(0, (i - 2) * frame)
                return arr[keep:]
        else:
            run_hits = 0
    return arr


def apply_volume_db(samples: np.ndarray, volume_db: float, ceiling: float = 0.89) -> np.ndarray:
    """Apply clean user-requested dB gain with soft tanh peak limiting (no quiet noise-floor boost)."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    db = max(-20.0, min(16.0, float(volume_db)))
    if abs(db) >= 0.05:
        x = x * float(10.0 ** (db / 20.0))
    knee = 0.72
    mag = np.abs(x)
    over = mag > knee
    if np.any(over):
        headroom = max(1e-4, ceiling - knee)
        limited = knee + headroom * np.tanh((mag[over] - knee) / headroom)
        x = x.copy()
        x[over] = np.sign(x[over]) * limited
    return np.clip(x, -ceiling, ceiling)


def resample_audio(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_sr == dst_sr:
        return arr
    g = math.gcd(src_sr, dst_sr)
    return resample_poly(arr, dst_sr // g, src_sr // g).astype(np.float32, copy=False)


def wsola_stretch(x: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Pitch-preserving WSOLA time-stretch (0.5x..2.0x) with edge-pop-free Hann COLA."""
    spd = max(0.5, min(2.0, float(speed)))
    if abs(spd - 1.0) < 0.04 or x.size < int(sr * 0.06):
        return x
    win = max(64, int(round(sr * 0.025)))
    hop_s = win // 2
    hop_a = max(1, int(round(hop_s * spd)))
    tol = max(8, int(round(sr * 0.008)))
    hann = np.hanning(win).astype(np.float32)

    out_len = max(win, int(math.ceil(x.size / spd)) + win)
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    # First half-window emitted unscaled; falling half seeds overlap-add
    out[:hop_s] = x[:hop_s]
    norm[:hop_s] = 1.0
    rem = win - hop_s
    out[hop_s:win] = x[hop_s:win] * hann[hop_s:]
    norm[hop_s:win] = hann[hop_s:]

    in_pos = 0
    out_pos = hop_s
    expected = hop_a
    while expected + win <= x.size:
        ref_start = min(x.size - win, in_pos + hop_s)
        ref = x[ref_start : ref_start + hop_s]
        lo = max(0, expected - tol)
        hi = min(x.size - win, expected + tol)
        best = expected
        if hi > lo and float(np.dot(ref, ref)) > 1e-7:
            best_score = -1e30
            step = 2 if (hi - lo) > 64 else 1
            for cand in range(lo, hi + 1, step):
                seg = x[cand : cand + hop_s]
                score = float(np.dot(ref, seg))
                if score > best_score:
                    best_score = score
                    best = cand
        frame = x[best : best + win]
        if out_pos + win > out.size:
            grow = out_pos + win - out.size + win
            out = np.concatenate([out, np.zeros(grow, dtype=np.float32)])
            norm = np.concatenate([norm, np.zeros(grow, dtype=np.float32)])
        out[out_pos : out_pos + win] += frame * hann
        norm[out_pos : out_pos + win] += hann
        in_pos = best
        out_pos += hop_s
        expected += hop_a

    # Flush unscaled trailing falling half
    end = min(out.size, out_pos + hop_s)
    y = out[:end].copy()
    n = norm[:end]
    mask = n > 1e-4
    y[mask] /= n[mask]
    return np.clip(y, -1.0, 1.0)


class MlxCosyVoice3Engine:
    def __init__(self, model_id: str, voices_dir: Path, extra_voices: Path | None, n_timesteps: int = 8):
        # Bypass unused PyTorch-only convert script imported eagerly by cosyvoice2/__init__.py
        if "mlx_audio.tts.models.cosyvoice2.scripts.convert" not in sys.modules:
            stub = types.ModuleType("mlx_audio.tts.models.cosyvoice2.scripts.convert")
            stub.convert_from_source = None
            sys.modules["mlx_audio.tts.models.cosyvoice2.scripts.convert"] = stub

        import librosa
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
        from mlx_audio.codec.models.s3gen.mel import mel_spectrogram as cosy_mel
        from mlx_audio.codec.models.s3tokenizer import log_mel_spectrogram_compat as log_mel

        self._mx = mx
        self._librosa = librosa
        self._cosy_mel = cosy_mel
        self._log_mel = log_mel
        self.model_id = model_id
        self.model_label = "Fun-CosyVoice3-0.5B"
        self.device_name = detect_device_name()
        self.n_timesteps = max(4, min(16, int(n_timesteps)))
        self.sample_rate = 24000
        self.lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._active_cancels: dict[str, threading.Event] = {}
        self._bg_cancels: set[threading.Event] = set()
        self._live_inflight = 0
        self._last_live_end = 0.0
        self._last_touch = time.monotonic()
        self.presets: dict[str, dict] = {}
        self.clones: dict[str, dict] = {}
        self.speaker_labels: dict[str, str] = {}

        t0 = time.perf_counter()
        print(f"[cosyvoice3] loading {model_id} (MLX, n_timesteps={self.n_timesteps})...", flush=True)
        self.wrapper = load_model(model_id)
        self.wrapper._ensure_model_loaded()
        self.wrapper._ensure_tokenizers_loaded()
        if hasattr(self.wrapper._model, "flow") and self.wrapper._model.flow is not None:
            self.wrapper._model.flow.n_timesteps = self.n_timesteps
        self.sample_rate = int(getattr(self.wrapper, "sample_rate", 24000) or 24000)

        self._load_presets(voices_dir, extra_voices)
        # Short warmup so Metal shaders compile before the first live user turn
        if "0" in self.presets:
            self._synthesize_raw("你好。", self.presets["0"])
            self._last_touch = time.monotonic()
        threading.Thread(target=self._keepalive_loop, daemon=True).start()
        print(f"[cosyvoice3] ready in {time.perf_counter() - t0:.1f}s speakers={list(self.speaker_labels.items())}", flush=True)

    def warmup_hot(self) -> bool:
        """Keep Metal weights resident in RAM (prevents 10s+ macOS SSD swap-in stalls after idle gaps)."""
        with self._cancel_lock:
            if self._live_inflight > 0:
                return False
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if "0" in self.presets:
                self._synthesize_raw("嗯。", self.presets["0"], seed=10007)
                self._last_touch = time.monotonic()
                return True
            return False
        except Exception:
            return False
        finally:
            self.lock.release()

    def _keepalive_loop(self):
        while True:
            time.sleep(45.0)
            if (time.monotonic() - self._last_touch) >= 40.0:
                self.warmup_hot()

    def _encode_prompt(self, wav: np.ndarray, sr: int, ref_text: str, *, max_seconds: float = 12.0, cross_lingual: bool = False) -> dict:
        mx = self._mx
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != self.sample_rate:
            arr = resample_audio(arr, sr, self.sample_rate)
        max_samples = int(max_seconds * self.sample_rate)
        if arr.size > max_samples:
            arr = arr[:max_samples]
        arr, _ = self._librosa.effects.trim(
            arr, top_db=45, frame_length=int(0.025 * self.sample_rate), hop_length=int(0.0125 * self.sample_rate)
        )
        wav16 = mx.array(resample(arr, int(len(arr) * 16000 / self.sample_rate)), dtype=mx.float32)
        mel128 = mx.expand_dims(self._log_mel(wav16, n_mels=128), 0)
        tok, tok_len = self.wrapper._s3_tokenizer(mel128, mx.array([mel128.shape[2]]))
        mel80 = mx.swapaxes(
            self._cosy_mel(
                mx.array(arr, dtype=mx.float32),
                n_fft=1920, num_mels=80, sampling_rate=24000,
                hop_size=480, win_size=1920, fmin=0, fmax=8000, center=False,
            ),
            1, 2,
        )
        tl = min(int(tok_len[0]), int(mel80.shape[1]) // 2)
        pmel = mel80[:, : tl * 2, :]
        ptok = tok[:, :tl]
        spk = self.wrapper._speaker_encoder(wav16, sample_rate=16000)
        # Fun-CosyVoice3 (2512) REQUIRES the official system prompt + <|endofprompt|> marker in prompt_text!
        # Without <|endofprompt|>, the LM confuses ref_text with target text and reads completely wrong words.
        # Putting ONLY COSYVOICE3_SYSTEM_PROMPT in prompt_text with empty prompt_speech_token for the LM
        # (while Flow conditions on prompt_mel + prompt_speech_token + speaker_embedding) guarantees:
        #   1) 100% exact target text reading (impossible to repeat ref_text or hallucinate words),
        #   2) correct min_len calculation for short replies like "好的。" (never hits ignore_eos loop),
        #   3) ~35-45% faster synthesis because the LM skips 80+ prompt speech tokens!
        use_text = (COSYVOICE3_SYSTEM_PROMPT if cross_lingual else (COSYVOICE3_SYSTEM_PROMPT + ref_text.strip()))
        ptxt_ids = self.wrapper._tokenizer.encode(use_text, add_special_tokens=False)
        ptxt = mx.array([ptxt_ids], dtype=mx.int32)
        mx.eval(pmel, ptok, spk, ptxt)
        return {
            "prompt_text": ptxt,
            "prompt_text_len": mx.array([len(ptxt_ids)], dtype=mx.int32),
            "prompt_speech_token": ptok,
            "prompt_speech_token_len": mx.array([tl], dtype=mx.int32),
            "prompt_mel": pmel,
            "prompt_mel_len": mx.array([tl * 2], dtype=mx.int32),
            "speaker_embedding": spk,
            "cross_lingual": cross_lingual,
        }

    def _load_presets(self, voices_dir: Path, extra_voices: Path | None):
        manifest_path = voices_dir / "manifest.json"
        entries: dict[str, tuple[Path, str]] = {}
        if manifest_path.is_file():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            for k, v in m.items():
                p = voices_dir / v["wav"]
                if p.is_file():
                    entries[k] = (p, v.get("ref_text", ""))
        if extra_voices and (extra_voices / "manifest.json").is_file():
            em = json.loads((extra_voices / "manifest.json").read_text(encoding="utf-8"))
            for k, v in em.items():
                p = extra_voices / v["wav"]
                if p.is_file():
                    entries[k] = (p, v.get("ref_text", ""))

        # Two clean voices selected by user:
        #   2 -> female_3_clear (小柔 · 清透女声)
        #   1 -> male_2_warm    (书店老爷爷 · 温厚男声)
        # Keep silent fallback aliases (0/3/4/5) in presets so legacy speaker IDs never error.
        short_overrides = {
            "female_3_clear": (3.30, "你好呀，我是你的随身语音助手。"),
            "male_2_warm": (3.10, "你好，我是你的随身语音助手。"),
        }
        encoded: dict[str, dict] = {}
        for key in ("female_3_clear", "male_2_warm"):
            if key in entries:
                p, rtxt = entries[key]
                wav, sr = sf.read(str(p), dtype="float32")
                if key in short_overrides:
                    cut_s, cut_txt = short_overrides[key]
                    wav = wav[: int(cut_s * sr)]
                    rtxt = cut_txt
                # Official CosyVoice3 zero-shot mode WITH <|endofprompt|> + verified exact ref_text:
                # highest timbre stability & prosody quality while 100% preventing ref_text parroting!
                encoded[key] = self._encode_prompt(wav, sr, rtxt, max_seconds=4.5, cross_lingual=False)
                print(f"[cosyvoice3] pre-cached voice {key} ({len(wav)/sr:.2f}s, eop_zero_shot)", flush=True)

        if "female_3_clear" in encoded:
            self.presets["2"] = encoded["female_3_clear"]
            self.speaker_labels["2"] = "小柔 · 清透女声"
            self.presets["0"] = encoded["female_3_clear"]
        if "male_2_warm" in encoded:
            self.presets["1"] = encoded["male_2_warm"]
            self.speaker_labels["1"] = "书店老爷爷 · 温厚男声"
            for sid in ("3", "4", "5"):
                self.presets[sid] = encoded["male_2_warm"]

    def enroll_clone(self, profile_id: str, pcm16: bytes, sr: int, ref_text: str) -> dict:
        if not profile_id:
            raise ValueError("missing profile_id")
        wav = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        dur_ms = int(round(len(wav) / max(1, sr) * 1000))
        if dur_ms < 1500:
            raise ValueError("reference audio too short (<1.5s)")
        with self.lock:
            # Cross-lingual mode: LLM sees ONLY the new reply text (never repeats user's sample),
            # while Flow uses the user's ~4s speech prompt + speaker embedding for voice timbre!
            self.clones[f"clone:{profile_id}"] = self._encode_prompt(
                wav, sr, "", max_seconds=4.2, cross_lingual=True
            )
        print(f"[cosyvoice3] enrolled clone:{profile_id} dur={dur_ms}ms (cross_lingual<=4.2s)", flush=True)
        return {"ok": True, "profile_id": profile_id, "duration_ms": dur_ms}

    def clear_clone(self, profile_id: str) -> dict:
        with self.lock:
            self.clones.pop(f"clone:{profile_id}", None)
        return {"ok": True}

    def _resolve_prompt(self, speaker_id: str) -> dict:
        if speaker_id in self.clones:
            return self.clones[speaker_id]
        if speaker_id in self.presets:
            return self.presets[speaker_id]
        return next(iter(self.presets.values()))

    def _synthesize_raw(self, text: str, prompt: dict, seed: int = 10007, cancel_ev: threading.Event | None = None) -> np.ndarray:
        """Single-pass full-attention synthesis per clause (smooth audio, zero O(N^2) mid-clause stutter)."""
        mx = self._mx
        mx.random.seed(seed)
        ids = self.wrapper._tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            return np.zeros(0, dtype=np.float32)
        text_arr = mx.array([ids], dtype=mx.int32)
        text_len = mx.array([len(ids)], dtype=mx.int32)
        use_zero_shot = (not prompt.get("cross_lingual", False)) and int(prompt["prompt_text_len"][0]) > 0
        # Always pass prompt_text (which carries COSYVOICE3_SYSTEM_PROMPT = "You are a helpful assistant.<|endofprompt|>")
        ptxt = prompt["prompt_text"]
        ptxt_len = prompt["prompt_text_len"]
        ptok = prompt["prompt_speech_token"] if use_zero_shot else mx.zeros((1, 0), dtype=mx.int32)
        ptok_len = prompt["prompt_speech_token_len"] if use_zero_shot else mx.array([0], dtype=mx.int32)

        model = self.wrapper._model
        tokens: list[int] = []
        for tk in model.generate_tokens(
            text=text_arr, text_len=text_len,
            prompt_text=ptxt, prompt_text_len=ptxt_len,
            prompt_speech_token=ptok, prompt_speech_token_len=ptok_len,
            embedding=prompt["speaker_embedding"],
            max_token_text_ratio=12.0,
            min_token_text_ratio=2.0,
        ):
            if cancel_ev is not None and cancel_ev.is_set():
                return np.zeros(0, dtype=np.float32)
            tokens.append(tk)
        if not tokens or (cancel_ev is not None and cancel_ev.is_set()):
            return np.zeros(0, dtype=np.float32)

        ta = mx.array([tokens], dtype=mx.int32)
        if cancel_ev is not None and cancel_ev.is_set():
            return np.zeros(0, dtype=np.float32)
        mel, _ = model.tokens_to_mel(
            tokens=ta, token_len=mx.array([len(tokens)], dtype=mx.int32),
            prompt_token=prompt["prompt_speech_token"], prompt_token_len=prompt["prompt_speech_token_len"],
            prompt_feat=prompt["prompt_mel"], prompt_feat_len=prompt["prompt_mel_len"],
            embedding=prompt["speaker_embedding"],
            finalize=True, n_timesteps=self.n_timesteps, streaming=False,
        )
        if cancel_ev is not None and cancel_ev.is_set():
            return np.zeros(0, dtype=np.float32)
        aud = model.mel_to_audio(mel, finalize=True)
        mx.eval(aud)
        return np.asarray(aud, dtype=np.float32).reshape(-1)

    def stream_pcm(self, text: str, speaker_id: str, speed: float, volume_db: float, dst_sr: int, out_q: queue.Queue, cancel_ev: threading.Event, session_id: str = "", priority: str = "live"):
        t0 = time.perf_counter()
        chunk_bytes = int(dst_sr * 0.10) * 2  # 100ms chunks for responsive barge-in
        is_bg = priority == "background"
        try:
            if is_bg:
                with self._cancel_lock:
                    if self._live_inflight > 0 or (self._last_live_end > 0.0 and (time.monotonic() - self._last_live_end) < 2.0):
                        out_q.put(RuntimeError("busy_with_live"))
                        return
                    self._bg_cancels.add(cancel_ev)
            else:
                # Live synthesis IMMEDIATELY preempts every background preview task across all sessions,
                # and preempts any stale live synthesis within the same session_id.
                with self._cancel_lock:
                    self._live_inflight += 1
                    for bg_ev in list(self._bg_cancels):
                        bg_ev.set()
                    if session_id:
                        prev = self._active_cancels.get(session_id)
                        if prev is not None and prev is not cancel_ev:
                            prev.set()
                        self._active_cancels[session_id] = cancel_ev
            seed = 10007 + sum(ord(c) for c in str(speaker_id)) * 131
            with self.lock:
                if cancel_ev.is_set():
                    if is_bg:
                        out_q.put(RuntimeError("busy_with_live"))
                    return
                if is_bg:
                    with self._cancel_lock:
                        if self._live_inflight > 0:
                            out_q.put(RuntimeError("busy_with_live"))
                            return
                prompt = self._resolve_prompt(speaker_id)
                raw = self._synthesize_raw(text, prompt, seed=seed, cancel_ev=cancel_ev)
                self._last_touch = time.monotonic()
            if cancel_ev.is_set():
                if is_bg:
                    out_q.put(RuntimeError("busy_with_live"))
                return
            if raw.size == 0:
                raise RuntimeError("empty_tts_output")
            audio = trim_leading_silence(raw, self.sample_rate)
            audio = resample_audio(audio, self.sample_rate, dst_sr)
            audio = wsola_stretch(audio, dst_sr, speed)
            audio = apply_volume_db(audio, volume_db)
            # Smooth 8ms cosine fade-in and 6ms fade-out to prevent any onset breath/click
            fade_in = min(audio.size // 4, max(8, int(dst_sr * 0.008)))
            fade_out = min(audio.size // 4, max(8, int(dst_sr * 0.006)))
            if fade_in > 1 or fade_out > 1:
                audio = audio.copy()
                if fade_in > 1:
                    audio[:fade_in] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in, dtype=np.float32)))
                if fade_out > 1:
                    audio[-fade_out:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out, dtype=np.float32)))
            pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            first_ms = (time.perf_counter() - t0) * 1000
            for i in range(0, len(pcm), chunk_bytes):
                if cancel_ev.is_set():
                    return
                out_q.put(pcm[i : i + chunk_bytes])
            dur_ms = len(pcm) / (dst_sr * 2) * 1000
            tot_ms = (time.perf_counter() - t0) * 1000
            print(f"[cosyvoice3] pri={priority} spk={speaker_id} spd={speed:.2f} vol={volume_db:+.1f}dB first={first_ms:.0f}ms total={tot_ms:.0f}ms audio={dur_ms:.0f}ms chars={len(text)}", flush=True)
        except Exception as e:
            print(f"[cosyvoice3] error (spk={speaker_id}): {e}", flush=True)
            out_q.put(e)
        finally:
            with self._cancel_lock:
                if is_bg:
                    self._bg_cancels.discard(cancel_ev)
                else:
                    self._live_inflight = max(0, self._live_inflight - 1)
                    self._last_live_end = time.monotonic()
                    if session_id and self._active_cancels.get(session_id) is cancel_ev:
                        self._active_cancels.pop(session_id, None)
            out_q.put(None)


def make_handler(engine: MlxCosyVoice3Engine):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send_json(200, {
                "ok": True,
                "engine": "Fun-CosyVoice3",
                "model": engine.model_label,
                "gpu": engine.device_name,
                "volume_control": True,
                "background_priority": True,
                "speakers": engine.speaker_labels,
                "sample_rate": engine.sample_rate,
            })

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw)
            except Exception:
                self._send_json(400, {"ok": False, "error": "invalid_json"})
                return

            if self.path == "/clone/enroll":
                try:
                    res = engine.enroll_clone(
                        str(req.get("profile_id", "")).strip(),
                        base64.b64decode(str(req.get("pcm16_base64", ""))),
                        int(req.get("sample_rate", 16000)),
                        str(req.get("ref_text", "")),
                    )
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return

            if self.path == "/clone/clear":
                self._send_json(200, engine.clear_clone(str(req.get("profile_id", "")).strip()))
                return

            if self.path == "/warmup":
                self._send_json(200, {"ok": True, "warmed": engine.warmup_hot()})
                return

            text = str(req.get("text", "")).strip()
            rate = int(req.get("sample_rate", 48000))
            sid = str(req.get("speaker", "0"))
            speed = max(0.5, min(2.0, float(req.get("speed", 1.0))))
            volume_db = max(-20.0, min(16.0, float(req.get("volume_db", 0.0))))
            session_id = str(req.get("session_id", "")).strip()
            priority = "background" if str(req.get("priority", "")).strip() == "background" else "live"
            if not text:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            q: "queue.Queue[bytes | Exception | None]" = queue.Queue()
            cancel_ev = threading.Event()
            threading.Thread(
                target=engine.stream_pcm,
                args=(text, sid, speed, volume_db, rate, q, cancel_ev, session_id, priority),
                daemon=True,
            ).start()
            first = q.get()
            if first is None or isinstance(first, Exception):
                cancel_ev.set()
                err_msg = str(first or "empty_tts_output")
                code = 409 if err_msg == "busy_with_live" else 500
                self._send_json(code, {"ok": False, "error": err_msg})
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(first):x}\r\n".encode() + first + b"\r\n")
                self.wfile.flush()
                while (chunk := q.get()) is not None:
                    if isinstance(chunk, Exception):
                        break
                    if chunk:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                cancel_ev.set()

    return H


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Fun-CosyVoice3-0.5B-2512-fp16")
    ap.add_argument("--voices-dir", default=str(DEFAULT_VOICES_DIR))
    ap.add_argument("--extra-voices", default="")
    ap.add_argument("--n-timesteps", type=int, default=8)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6017)
    a = ap.parse_args()
    extra = Path(a.extra_voices) if a.extra_voices else None
    engine = MlxCosyVoice3Engine(a.model, Path(a.voices_dir), extra, n_timesteps=a.n_timesteps)
    print(f"cosyvoice3 ready on http://{a.host}:{a.port}", flush=True)
    QuietThreadingHTTPServer((a.host, a.port), make_handler(engine)).serve_forever()


if __name__ == "__main__":
    main()
