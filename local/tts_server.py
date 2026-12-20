"""
Local TTS server (sherpa-onnx, CPU) for duplex-live's `local` provider.

  POST /tts  {"text": str, "sample_rate": 48000, "speaker": "0", "speed": 1.0, "volume_db": 0.0}
  -> 200 application/octet-stream: raw PCM16 mono at sample_rate, streamed as soon as it is generated
  GET /health -> {"ok": true, "engine": str, "model": str, "speakers": n, "native_rate": r, "volume_control": true}

  python tts_server.py --model-dir models/kokoro-multi-lang-v1_1 --port 6007
Supports Kokoro (multi-lang, zh+en) and Matcha (zh) model directories.
"""
import argparse, json, os, threading, queue
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import sherpa_onnx


def build(model_dir: str, threads: int):
    p = lambda name: os.path.join(model_dir, name)
    if os.path.exists(p("voices.bin")):  # Kokoro
        lexicon = ",".join(x for x in [p("lexicon-us-en.txt"), p("lexicon-zh.txt")] if os.path.exists(x))
        model = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=p("model.onnx"), voices=p("voices.bin"), tokens=p("tokens.txt"),
                data_dir=p("espeak-ng-data"), dict_dir=p("dict") if os.path.isdir(p("dict")) else "", lexicon=lexicon),
            num_threads=threads)
    else:  # Matcha zh (needs a vocoder next to it)
        model = sherpa_onnx.OfflineTtsModelConfig(
            matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                acoustic_model=p("model-steps-3.onnx"), vocoder=p("vocos-22khz-univ.onnx"),
                lexicon=p("lexicon.txt"), tokens=p("tokens.txt"), dict_dir=p("dict")),
            num_threads=threads)
    rule_fsts = ",".join(x for x in [p("phone-zh.fst"), p("date-zh.fst"), p("number-zh.fst")] if os.path.exists(x))
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model, rule_fsts=rule_fsts, max_num_sentences=1))


def detect_engine_name(model_dir: str) -> str:
    return "Kokoro TTS" if os.path.exists(os.path.join(model_dir, "voices.bin")) else "Matcha TTS"


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(x) == 0:
        return x
    n = int(round(len(x) * dst / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def apply_volume_db(samples: np.ndarray, volume_db: float, ceiling: float = 0.89) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0 or abs(volume_db) < 0.05:
        return np.clip(x, -1.0, 1.0)
    db = max(-20.0, min(16.0, float(volume_db)))
    gain = float(10.0 ** (db / 20.0))
    scaled = x * gain
    # Soft tanh peak limiter above 0.72 so positive dB boosts stay free of hard clipping
    knee = 0.72
    mag = np.abs(scaled)
    over = mag > knee
    if np.any(over):
        headroom = max(1e-4, ceiling - knee)
        limited = knee + headroom * np.tanh((mag[over] - knee) / headroom)
        scaled = scaled.copy()
        scaled[over] = np.sign(scaled[over]) * limited
    return np.clip(scaled, -ceiling, ceiling)


def make_handler(tts, lock, engine_name: str = "Sherpa-ONNX TTS", model_name: str = ""):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({
                "ok": True,
                "engine": engine_name,
                "model": model_name,
                "speakers": tts.num_speakers,
                "native_rate": tts.sample_rate,
                "volume_control": True,
            }).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            text = str(req.get("text", "")).strip()
            rate = int(req.get("sample_rate", 48000))
            sid = int(req.get("speaker", 0)) if str(req.get("speaker", "0")).isdigit() else 0
            speed = max(0.5, min(2.0, float(req.get("speed", 1.0))))
            volume_db = max(-20.0, min(16.0, float(req.get("volume_db", 0.0))))
            if not text:
                self.send_response(400); self.send_header("Content-Length", "0"); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            q: "queue.Queue[bytes | None]" = queue.Queue()

            def on_chunk(samples, progress):  # called from generate() as audio is produced
                audio = resample(np.asarray(samples, dtype=np.float32), tts.sample_rate, rate)
                audio = apply_volume_db(audio, volume_db)
                q.put((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
                return 1

            def run():
                try:
                    with lock:
                        tts.generate(text, sid=sid, speed=speed, callback=on_chunk)
                finally:
                    q.put(None)

            threading.Thread(target=run, daemon=True).start()
            try:
                while (chunk := q.get()) is not None:
                    if chunk:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n"); self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6007)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    tts = build(a.model_dir, a.threads)
    engine_name = detect_engine_name(a.model_dir)
    model_name = os.path.basename(os.path.normpath(a.model_dir))
    print(f"tts ready on http://{a.host}:{a.port} engine={engine_name} speakers={tts.num_speakers} rate={tts.sample_rate}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(tts, threading.Lock(), engine_name, model_name)).serve_forever()


if __name__ == "__main__":
    main()
