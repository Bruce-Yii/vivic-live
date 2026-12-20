#!/usr/bin/env python3
"""
Vivic Live GPU Sidecar Server powered by SoulX-FlashHead Lite (Apache 2.0).

Protocol (matches src/avatar.ts):
  WebSocket /ws:
    <- JSON {"type": "start_run", "run_id": "...", "character": "gta2_yujie"}
    <- JSON {"type": "audio_pcm16k", "run_id": "...", "offset_ms": 0} followed by binary PCM16 LE 16kHz mono
    <- JSON {"type": "end_run", "run_id": "..."}
    <- JSON {"type": "abort_run", "run_id": "..."}
    -> Binary AVF1 frames: b"AVF1" + uint32LE(header_len) + UTF-8 JSON({run_id, seq, audio_ms, pts_ms, mime:"image/jpeg"}) + JPEG
    -> JSON {"type": "run_ended", "run_id": "..."} when a run drains cleanly
  HTTP GET /healthz:
    -> JSON {"ok": true, "gpu": "...", "vram_mb": ..., "active_runs": ..., "frame_num": 25}
"""
import argparse, asyncio, io, json, math, os, struct, sys, threading, time
import numpy as np
from PIL import Image

AVF_MAGIC = b"AVF1"
FPS = 25
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # 640 samples = 40 ms
MOTION_FRAMES = 9

def pack_avf1(run_id: str, seq: int, audio_ms: int, jpeg_bytes: bytes, pts_ms: int | None = None) -> bytes:
    meta = {
        "run_id": run_id,
        "seq": seq,
        "audio_ms": audio_ms,
        "pts_ms": max(0, audio_ms - int(round(1000.0 / FPS))) if pts_ms is None else pts_ms,
        "mime": "image/jpeg",
    }
    header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return AVF_MAGIC + struct.pack("<I", len(header)) + header + jpeg_bytes

def build_aligned_window(audio: np.ndarray, prev_s: int, end_s: int, context_samples: int, new_frames: int):
    """
    Build an exact context_samples window anchored at prev_s so window[:MOTION_FRAMES]
    ALWAYS matches self.pipe.latent_motion_frames (left-padded with zeros at t<0,
    right-padded with zeros past EOF on short/tail chunks).
    Returns (window_f32, n_new_frames, frame_end_ms_list) where caller slices frs[:n_new].
    """
    motion_samples = context_samples - new_frames * SAMPLES_PER_FRAME
    win_start = prev_s - motion_samples
    win_end = win_start + context_samples
    window = np.zeros(context_samples, dtype=np.float32)
    src_lo = max(0, win_start)
    src_hi = min(len(audio), win_end)
    if src_hi > src_lo:
        dst_lo = src_lo - win_start
        window[dst_lo : dst_lo + (src_hi - src_lo)] = audio[src_lo:src_hi]
    n_new = max(1, min(new_frames, int(math.ceil((end_s - prev_s) / SAMPLES_PER_FRAME))))
    start_frame_idx = int(round(prev_s / SAMPLES_PER_FRAME))
    frame_end_ms = [int(round((start_frame_idx + i + 1) * (1000.0 / FPS))) for i in range(n_new)]
    return window, n_new, frame_end_ms

class FlashHeadEngine:
    def __init__(self, flashhead_dir: str, ckpt_dir: str, wav2vec_dir: str, assets_dir: str, frame_num: int = 25, jpeg_quality: int = 82, sampling_steps: int = 4, crop_9x16: bool = True, model_type: str = "lite"):
        import torch
        self.torch = torch
        self.frame_num = frame_num
        self.model_type = model_type
        self.jpeg_quality = jpeg_quality
        self.sampling_steps = sampling_steps
        self.crop_9x16 = crop_9x16
        self.assets_dir = assets_dir
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self.vram_mb = int(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)) if torch.cuda.is_available() else 0

        sys.path.insert(0, flashhead_dir)
        os.chdir(flashhead_dir)
        # Single-GPU sidecar runs with use_usp=False; shim xfuser if absent or missing multi-GPU deps (distvae/yunchang).
        try:
            import xfuser.core.distributed  # noqa: F401
            import xfuser.core.long_ctx_attention  # noqa: F401
        except Exception:
            import types
            xf = types.ModuleType("xfuser")
            xf_core = types.ModuleType("xfuser.core")
            xf_dist = types.ModuleType("xfuser.core.distributed")
            xf_dist.get_sequence_parallel_rank = lambda: 0
            xf_dist.get_sequence_parallel_world_size = lambda: 1
            xf_dist.get_sp_group = lambda: None
            xf_attn = types.ModuleType("xfuser.core.long_ctx_attention")
            class _NoopLongCtxAttention:
                def __init__(self, *a, **kw): pass
            xf_attn.xFuserLongContextAttention = _NoopLongCtxAttention
            xf.core = xf_core
            xf_core.distributed = xf_dist
            xf_core.long_ctx_attention = xf_attn
            for k, v in [("xfuser", xf), ("xfuser.core", xf_core), ("xfuser.core.distributed", xf_dist), ("xfuser.core.long_ctx_attention", xf_attn)]:
                sys.modules[k] = v
        # We always pass use_face_crop=False (anchors are pre-cropped 512x512); shim facecrop if mediapipe is absent (e.g. Python 3.13).
        try:
            import mediapipe  # noqa: F401
        except Exception:
            import types
            fc = types.ModuleType("flash_head.utils.facecrop")
            fc.process_image = lambda img, *a, **kw: img
            sys.modules["flash_head.utils.facecrop"] = fc
        from flash_head.src.pipeline.flash_head_pipeline import FlashHeadPipeline
        from flash_head.inference import get_audio_embedding

        self.get_audio_embedding = get_audio_embedding
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        self.pipe = FlashHeadPipeline(
            checkpoint_dir=ckpt_dir,
            model_type=self.model_type,
            wav2vec_dir=wav2vec_dir,
            device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
            use_usp=False,
            param_dtype=dtype,
        )
        # Match official inference.py: lite (VAE_LTX stride=8) -> 9 motion frames, pro (Wan2.1_VAE stride=4) -> 5 motion frames
        self.motion_frames = (2 - 1) * int(self.pipe.config.vae_stride[0]) + 1
        self.new_frames = self.frame_num - self.motion_frames
        self.anchors = {}  # character_id -> (poster_path, pre-encoded motion_frames latent)
        self.active_char = None
        self.lock = threading.Lock()
        self._load_character("gta2_yujie")
        # Warm up torch.compile once at boot so the first live turn never stalls on compilation
        print("Warming up FlashHead pipeline (1 chunk)...", flush=True)
        t_w = time.perf_counter()
        self.reset_for_run("gta2_yujie")
        self.run_chunk(np.zeros(self.frame_num * SAMPLES_PER_FRAME, dtype=np.float32), threading.Event())
        print(f"Warmup complete in {time.perf_counter() - t_w:.2f}s", flush=True)

    def _poster_for(self, char_id: str) -> str:
        p = os.path.join(self.assets_dir, char_id, "poster.jpg")
        if os.path.exists(p):
            return p
        # Fallback to first available character poster
        for entry in sorted(os.listdir(self.assets_dir)):
            cand = os.path.join(self.assets_dir, entry, "poster.jpg")
            if os.path.exists(cand):
                return cand
        raise FileNotFoundError(f"No poster.jpg found under {self.assets_dir}")

    def _load_character(self, char_id: str):
        if char_id in self.anchors:
            return
        poster = self._poster_for(char_id)
        self.pipe.prepare_params(
            cond_image_path_or_dir=poster,
            target_size=(512, 512),
            frame_num=self.frame_num,
            motion_frames_num=self.motion_frames,
            sampling_steps=self.sampling_steps,
            seed=42,
            shift=5.0,
            color_correction_strength=1.0,
            use_face_crop=False,
        )
        self.active_char = char_id
        # Pre-encode identical anchor frames so Speaking starts seamlessly from the exact poster
        im = Image.open(poster).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        arr = np.stack([np.array(im, dtype=np.uint8)] * self.motion_frames, axis=0)
        ten = ((self.torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).to(self.pipe.device, dtype=self.pipe.param_dtype) / 255.0) - 0.5) * 2.0
        with self.torch.no_grad():
            latent = self.pipe.vae.encode(ten)
        self.anchors[char_id] = (poster, latent)

    def reset_for_run(self, char_id: str):
        self._load_character(char_id)
        poster, latent = self.anchors[char_id]
        if self.active_char != char_id:
            self.pipe.prepare_params(
                cond_image_path_or_dir=poster,
                target_size=(512, 512),
                frame_num=self.frame_num,
                motion_frames_num=self.motion_frames,
                sampling_steps=self.sampling_steps,
                seed=42,
                shift=5.0,
                color_correction_strength=1.0,
                use_face_crop=False,
            )
            self.active_char = char_id
        else:
            # Skip redundant disk read + VAE/CLIP conditioning re-encode for the same character
            self.pipe.generator = self.torch.Generator(device=self.pipe.device).manual_seed(42)
        self.pipe.reset_person_name()
        self.pipe.latent_motion_frames = latent.clone()

    def run_chunk(self, audio_f32: np.ndarray, abort_evt: threading.Event):
        """
        Generate one chunk (frame_num - 9 new frames) with mid-chunk abort check
        between the 4 denoising steps so barge-in frees the GPU promptly.
        """
        torch = self.torch
        if abort_evt.is_set():
            return None
        emb_all = self.get_audio_embedding(self.pipe, audio_f32)
        if emb_all.shape[1] < self.frame_num:
            pad = emb_all[:, -1:].repeat(1, self.frame_num - emb_all.shape[1], 1, 1)
            emb = torch.cat([emb_all, pad], dim=1)
        else:
            emb = emb_all[:, -self.frame_num:]
        emb = emb.to(self.pipe.device)

        # Pre-forward hook aborts cleanly between the 4 denoising steps without breaking torch.compile
        def _abort_hook(_mod, _args):
            if abort_evt.is_set():
                raise InterruptedError("run_aborted")

        handle = self.pipe.model.register_forward_pre_hook(_abort_hook)
        try:
            with torch.no_grad():
                sample = self.pipe.generate(emb)
            frames = (((sample + 1) / 2).permute(1, 2, 3, 0).clip(0, 1) * 255).contiguous().cpu().numpy().astype(np.uint8)
            return frames[self.motion_frames:]
        except InterruptedError:
            return None
        finally:
            handle.remove()

    def encode_jpegs(self, frames_np: np.ndarray):
        out = []
        for fr in frames_np:
            if self.crop_9x16 and fr.shape[1] == 512 and fr.shape[0] == 512:
                # Exact center 288x512 (9:16) crop matching the 576x1024 portrait canvas 1:1 (~44% fewer pixels)
                fr = fr[:, 112:400, :]
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="JPEG", quality=self.jpeg_quality)
            out.append(buf.getvalue())
        return out

class SidecarServer:
    def __init__(self, engine: FlashHeadEngine):
        self.engine = engine
        self.runs = {}  # run_id -> dict(audio, character, abort, ended, seq, processed_samples)

    async def handle_ws(self, ws):
        loop = asyncio.get_running_loop()
        conn_runs: set[str] = set()

        async def process_run(run_id: str):
            st = self.runs.get(run_id)
            if not st:
                return
            chunk_samples = self.engine.new_frames * SAMPLES_PER_FRAME
            context_samples = self.engine.frame_num * SAMPLES_PER_FRAME
            try:
                while not st["abort"].is_set():
                    avail = len(st["audio"]) - st["processed_samples"]
                    ready = avail >= chunk_samples or (st["ended"] and avail > 0)
                    if not ready:
                        if st["ended"]:
                            break
                        await asyncio.sleep(0.015)
                        continue
                    if st["ended"] and not st["tail_padded"]:
                        # Append 400ms silence so FlashHead naturally closes the mouth
                        st["audio"] = np.concatenate([st["audio"], np.zeros(int(0.40 * SAMPLE_RATE), dtype=np.float32)])
                        st["tail_padded"] = True
                    prev_s = st["processed_samples"]
                    end_s = min(len(st["audio"]), prev_s + chunk_samples)
                    window, n_new, frame_end_ms = build_aligned_window(
                        st["audio"], prev_s, end_s, context_samples, self.engine.new_frames
                    )
                    st["processed_samples"] = end_s

                    def _infer():
                        with self.engine.lock:
                            if not st["initialized"]:
                                self.engine.reset_for_run(st["character"])
                                st["initialized"] = True
                            frs = self.engine.run_chunk(window, st["abort"])
                            if frs is None:
                                return None
                            return self.engine.encode_jpegs(frs[:n_new])

                    jpegs = await loop.run_in_executor(None, _infer)
                    if jpegs is None or st["abort"].is_set():
                        break
                    for jpg, audio_ms in zip(jpegs, frame_end_ms):
                        if st["abort"].is_set():
                            break
                        seq = st["seq"]
                        pts_ms = max(0, audio_ms - int(round(1000.0 / FPS)))
                        st["seq"] += 1
                        try:
                            await ws.send_bytes(pack_avf1(run_id, seq, audio_ms, jpg, pts_ms=pts_ms))
                        except Exception:
                            st["abort"].set()
                            return
                if not st["abort"].is_set():
                    try:
                        await ws.send_json({"type": "run_ended", "run_id": run_id})
                    except Exception:
                        pass
            except Exception as err:
                import traceback
                traceback.print_exc()
                sys.stderr.flush()
                try:
                    await ws.send_json({"type": "degraded", "run_id": run_id, "reason": f"sidecar_error:{type(err).__name__}"})
                except Exception:
                    pass
            finally:
                conn_runs.discard(run_id)
                self.runs.pop(run_id, None)

        pending_audio_run = None
        try:
            async for msg in ws:
                import aiohttp
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except Exception:
                        continue
                    typ = data.get("type")
                    run_id = data.get("run_id")
                    if typ == "start_run" and run_id:
                        st = {
                            "audio": np.zeros(0, dtype=np.float32),
                            "character": data.get("character") or "gta2_yujie",
                            "abort": threading.Event(),
                            "ended": False,
                            "tail_padded": False,
                            "initialized": False,
                            "seq": 0,
                            "processed_samples": 0,
                        }
                        self.runs[run_id] = st
                        conn_runs.add(run_id)
                        asyncio.create_task(process_run(run_id))
                    elif typ == "audio_pcm16k" and run_id:
                        pending_audio_run = run_id
                    elif typ == "end_run" and run_id and run_id in self.runs:
                        self.runs[run_id]["ended"] = True
                    elif typ == "abort_run" and run_id and run_id in self.runs:
                        self.runs[run_id]["abort"].set()
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    rid = pending_audio_run
                    pending_audio_run = None
                    if rid and rid in self.runs:
                        pcm = np.frombuffer(msg.data, dtype=np.int16).astype(np.float32) / 32768.0
                        self.runs[rid]["audio"] = np.concatenate([self.runs[rid]["audio"], pcm])
        finally:
            for rid in conn_runs:
                st = self.runs.get(rid)
                if st:
                    st["abort"].set()

    async def serve(self, host: str, port: int):
        from aiohttp import web
        app = web.Application(client_max_size=16 * 1024 * 1024)

        async def healthz(_req):
            return web.json_response({
                "ok": True,
                "gpu": self.engine.gpu_name,
                "vram_mb": self.engine.vram_mb,
                "active_runs": len(self.runs),
                "frame_num": self.engine.frame_num,
            })

        async def ws_handler(req):
            ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024)
            await ws.prepare(req)
            await self.handle_ws(ws)
            return ws

        app.router.add_get("/healthz", healthz)
        app.router.add_get("/ws", ws_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        print(f"flashhead_server listening on http://{host}:{port} (gpu={self.engine.gpu_name}, frame_num={self.engine.frame_num})", flush=True)
        while True:
            await asyncio.sleep(3600)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--flashhead-dir", default="/content/SoulX-FlashHead")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--wav2vec-dir", required=True)
    ap.add_argument("--assets-dir", default=os.path.join(os.path.dirname(__file__), "..", "web", "avatar-assets"))
    ap.add_argument("--frame-num", type=int, default=25, choices=[25, 33])
    ap.add_argument("--model-type", default="lite", choices=["lite", "pro"])
    ap.add_argument("--steps", type=int, default=4, choices=[2, 4])
    ap.add_argument("--jpeg-quality", type=int, default=82)
    ap.add_argument("--no-crop-9x16", action="store_true")
    args = ap.parse_args()
    eng = FlashHeadEngine(
        args.flashhead_dir, args.ckpt_dir, args.wav2vec_dir, args.assets_dir,
        args.frame_num, args.jpeg_quality, args.steps, not args.no_crop_9x16, args.model_type
    )
    asyncio.run(SidecarServer(eng).serve(args.host, args.port))
