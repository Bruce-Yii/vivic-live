"""
Local streaming ASR server (sherpa-onnx, CPU) for duplex-live's `local` provider.

Protocol (one WebSocket per realtime session):
  client -> server : binary PCM16 mono 16 kHz frames (any size); text "EOS" to flush
  server -> client : JSON {"key": str, "text": str, "definite": bool, "start_ms": int, "end_ms": int}
Partial results are sent whenever the text changes; an endpoint (silence) sends
definite=true and starts a new utterance.

  python asr_server.py --model-dir models/sherpa-onnx-streaming-paraformer-bilingual-zh-en --endpoint-ms 320 --port 6016
"""
import argparse, asyncio, json, os
import numpy as np
import sherpa_onnx
import websockets


def build(model_dir: str, threads: int, endpoint_ms: int):
    p = lambda name: os.path.join(model_dir, name)
    enc = p("encoder.int8.onnx") if os.path.exists(p("encoder.int8.onnx")) else p("encoder.onnx")
    dec = p("decoder.int8.onnx") if os.path.exists(p("decoder.int8.onnx")) else p("decoder.onnx")
    return sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=p("tokens.txt"), encoder=enc, decoder=dec,
        provider="cpu", num_threads=threads, sample_rate=16000, feature_dim=80,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,                 # nothing said yet
        rule2_min_trailing_silence=endpoint_ms / 1000,  # silence after speech ends an utterance
        rule3_min_utterance_length=30.0,
        decoding_method="greedy_search",
    )


async def session(ws, recognizer):
    stream = recognizer.create_stream()
    audio_ms = 0.0
    utt_start = 0.0
    last_text = ""
    seq = 0

    async def flush(final: bool):
        nonlocal last_text, utt_start, stream, seq
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        text = recognizer.get_result(stream).strip()
        endpoint = final or recognizer.is_endpoint(stream)
        if text and (text != last_text or endpoint):
            await ws.send(json.dumps({"key": f"{seq}", "text": text, "definite": bool(endpoint),
                                      "start_ms": int(utt_start), "end_ms": int(audio_ms)}, ensure_ascii=False))
            last_text = text
        if endpoint:
            recognizer.reset(stream)
            seq += 1
            last_text = ""
            utt_start = audio_ms

    async for msg in ws:
        if isinstance(msg, (bytes, bytearray)):
            pcm = np.frombuffer(msg, dtype=np.int16).astype(np.float32) / 32768.0
            audio_ms += len(pcm) / 16
            stream.accept_waveform(16000, pcm)
            await flush(False)
        elif msg == "EOS":
            stream.accept_waveform(16000, np.zeros(8000, dtype=np.float32))  # 0.5 s tail
            await flush(True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--endpoint-ms", type=int, default=320)
    a = ap.parse_args()
    recognizer = build(a.model_dir, a.threads, a.endpoint_ms)
    print(f"asr ready on ws://{a.host}:{a.port}", flush=True)
    async with websockets.serve(lambda ws: session(ws, recognizer), a.host, a.port, max_size=2**20, ping_interval=20):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
