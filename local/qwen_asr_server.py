"""
Local streaming ASR server powered by Qwen3-ASR (Qwen/Qwen3-ASR-1.7B or Qwen/Qwen3-ASR-0.6B)
for Vivic Live (duplex-live) `LIVE_ASR_PROVIDER=local`.

Protocol (identical to local/asr_server.py):
  client -> server : binary PCM16 mono 16 kHz frames; text "EOS" to flush
  server -> client : JSON {"key": str, "text": str, "definite": bool, "start_ms": int, "end_ms": int}

Uses energy VAD + sliding incremental window over GPU-accelerated Qwen3ASRModel so
partial transcripts arrive within ~350-450ms (for fast barge-in detection) and
final transcripts arrive immediately after endpoint silence (~550ms).
"""
import argparse, asyncio, io, json, os, tempfile, threading, time, wave
import numpy as np
import torch
import websockets
from qwen_asr import Qwen3ASRModel


class QwenRecognizer:
    def __init__(self, model_name: str, device: str = "cuda:0"):
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
        print(f"[qwen-asr] loading {model_name} on {device} (dtype={dtype})...", flush=True)
        self.lock = threading.Lock()
        self.model = Qwen3ASRModel.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device,
            max_inference_batch_size=4,
            max_new_tokens=128,
        )
        self._accepts_tuple = True
        self._warmup()

    def _write_temp_wav(self, pcm_f32: np.ndarray) -> str:
        pcm_i16 = (np.clip(pcm_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        fd, path = tempfile.mkstemp(suffix=".wav", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        os.close(fd)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_i16.tobytes())
        return path

    def _warmup(self):
        dummy = np.zeros(16000, dtype=np.float32)
        try:
            self.model.transcribe(audio=(dummy, 16000), language=None)
            print("[qwen-asr] warmup ok (direct numpy tuple supported)", flush=True)
        except Exception:
            self._accepts_tuple = False
            p = self._write_temp_wav(dummy)
            try:
                self.model.transcribe(audio=p, language=None)
            finally:
                try:
                    os.remove(p)
                except OSError:
                    pass
            print("[qwen-asr] warmup ok (shm wav mode)", flush=True)

    def transcribe_sync(self, pcm_f32: np.ndarray) -> str:
        if len(pcm_f32) < 2400:  # < 150ms
            return ""
        t0 = time.perf_counter()
        with self.lock:
            if self._accepts_tuple:
                res = self.model.transcribe(audio=(pcm_f32, 16000), language=None)
            else:
                p = self._write_temp_wav(pcm_f32)
                try:
                    res = self.model.transcribe(audio=p, language=None)
                finally:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
        text = (res[0].text if res else "").strip()
        dt = (time.perf_counter() - t0) * 1000
        if text:
            print(f"[qwen-asr] {len(pcm_f32)/16000:.2f}s audio -> {dt:.0f}ms chars={len(text)}", flush=True)
        return text


async def session_handler(ws, rec: QwenRecognizer, endpoint_ms: int, partial_interval_ms: int, rms_thresh: float):
    loop = asyncio.get_running_loop()
    audio_ms = 0.0
    utt_start_ms = 0.0
    in_speech = False
    silence_ms = 0.0
    speech_ms = 0.0
    since_last_partial_ms = 0.0
    last_text = ""
    seq = 0

    pre_roll: list[np.ndarray] = []  # keep ~240ms pre-roll before speech onset
    utt_chunks: list[np.ndarray] = []
    infer_busy = False

    async def run_partial(snapshot: np.ndarray, cur_seq: int, s_ms: float, e_ms: float):
        nonlocal infer_busy, last_text
        try:
            text = await loop.run_in_executor(None, rec.transcribe_sync, snapshot)
            if cur_seq == seq and in_speech and text and text != last_text:
                last_text = text
                await ws.send(json.dumps({
                    "key": str(cur_seq),
                    "text": text,
                    "definite": False,
                    "start_ms": int(s_ms),
                    "end_ms": int(e_ms),
                }, ensure_ascii=False))
        except Exception as e:
            print(f"[qwen-asr] partial err: {e}", flush=True)
        finally:
            infer_busy = False

    async def finalize():
        nonlocal in_speech, silence_ms, speech_ms, since_last_partial_ms, last_text, seq, utt_chunks
        if not utt_chunks:
            in_speech = False
            silence_ms = 0.0
            speech_ms = 0.0
            return
        full = np.concatenate(utt_chunks)
        s_ms = utt_start_ms
        e_ms = audio_ms
        cur_seq = seq
        seq += 1
        in_speech = False
        silence_ms = 0.0
        speech_ms = 0.0
        since_last_partial_ms = 0.0
        utt_chunks = []
        last_prev = last_text
        last_text = ""
        text = await loop.run_in_executor(None, rec.transcribe_sync, full)
        text = text or last_prev
        if text:
            await ws.send(json.dumps({
                "key": str(cur_seq),
                "text": text,
                "definite": True,
                "start_ms": int(s_ms),
                "end_ms": int(e_ms),
            }, ensure_ascii=False))

    async for msg in ws:
        if isinstance(msg, (bytes, bytearray)):
            if not msg:
                continue
            pcm = np.frombuffer(msg, dtype=np.int16).astype(np.float32) / 32768.0
            frame_ms = len(pcm) / 16.0
            audio_ms += frame_ms
            energy = float(np.sqrt(np.mean(pcm * pcm))) if len(pcm) else 0.0

            if not in_speech:
                pre_roll.append(pcm)
                while sum(len(x) for x in pre_roll) > 3840:  # 240ms
                    pre_roll.pop(0)
                if energy >= rms_thresh:
                    in_speech = True
                    utt_start_ms = max(0.0, audio_ms - sum(len(x) for x in pre_roll) / 16.0)
                    utt_chunks = list(pre_roll)
                    pre_roll.clear()
                    speech_ms = frame_ms
                    silence_ms = 0.0
                    since_last_partial_ms = frame_ms
            else:
                utt_chunks.append(pcm)
                if energy >= rms_thresh * 0.75:
                    speech_ms += frame_ms
                    silence_ms = 0.0
                else:
                    silence_ms += frame_ms
                since_last_partial_ms += frame_ms

                total_utt_ms = sum(len(x) for x in utt_chunks) / 16.0
                if silence_ms >= endpoint_ms or total_utt_ms >= 25000:
                    if speech_ms >= 100:
                        await finalize()
                    else:
                        in_speech = False
                        utt_chunks.clear()
                        silence_ms = 0.0
                        speech_ms = 0.0
                elif not infer_busy and speech_ms >= 260 and since_last_partial_ms >= partial_interval_ms:
                    since_last_partial_ms = 0.0
                    infer_busy = True
                    snap = np.concatenate(utt_chunks)
                    asyncio.create_task(run_partial(snap, seq, utt_start_ms, audio_ms))
        elif msg == "EOS":
            if in_speech and utt_chunks:
                await finalize()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6016)
    ap.add_argument("--endpoint-ms", type=int, default=520)
    ap.add_argument("--partial-ms", type=int, default=360)
    ap.add_argument("--rms-thresh", type=float, default=0.015)
    a = ap.parse_args()

    rec = QwenRecognizer(a.model, a.device)
    print(f"qwen_asr ready on ws://{a.host}:{a.port} model={a.model}", flush=True)
    async with websockets.serve(
        lambda ws: session_handler(ws, rec, a.endpoint_ms, a.partial_ms, a.rms_thresh),
        a.host, a.port, max_size=2**20, ping_interval=20
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
