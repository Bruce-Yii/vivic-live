"""
Unit tests for local Python audio pipeline:
  1. CosyVoice3 background priority yielding (`busy_with_live` when live inflight or in cooldown,
     and immediate cancellation of background event when a live request arrives).
  2. SenseVoiceAsr DPDFNet2 + 3D-Speaker embedding separation when local models are present.
"""
import os
import queue
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosyvoice3_server  # noqa: E402
import sensevoice_asr_server  # noqa: E402


class _FakeCosyEngine:
    """Minimal stand-in binding MlxCosyVoice3Engine.stream_pcm priority logic without loading MLX weights."""
    def __init__(self):
        self.sample_rate = 24000
        self.lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._active_cancels = {}
        self._bg_cancels = set()
        self._live_inflight = 0
        self._last_live_end = 0.0

    def _resolve_prompt(self, speaker_id: str):
        return {"speaker_id": speaker_id}

    def _synthesize_raw(self, text: str, prompt: dict, seed: int, cancel_ev: threading.Event):
        for _ in range(20):
            if cancel_ev.is_set():
                return np.zeros(0, dtype=np.float32)
            time.sleep(0.01)
        return np.full(4800, 0.2, dtype=np.float32)


class CosyVoicePriorityTest(unittest.TestCase):
    def test_system_prompt_contains_endofprompt_marker(self):
        self.assertIn("<|endofprompt|>", cosyvoice3_server.COSYVOICE3_SYSTEM_PROMPT)

    def test_background_yields_when_live_inflight(self):
        eng = _FakeCosyEngine()
        eng._live_inflight = 1
        q = queue.Queue()
        ev = threading.Event()
        cosyvoice3_server.MlxCosyVoice3Engine.stream_pcm(
            eng, "你好，我是说话人 A", "2", 1.0, 0.0, 16000, q, ev, session_id="bg", priority="background"
        )
        first = q.get_nowait()
        self.assertIsInstance(first, RuntimeError)
        self.assertEqual(str(first), "busy_with_live")

    def test_live_cancels_active_background_event(self):
        eng = _FakeCosyEngine()
        bg_ev = threading.Event()
        eng._bg_cancels.add(bg_ev)
        q = queue.Queue()
        live_ev = threading.Event()
        cosyvoice3_server.MlxCosyVoice3Engine.stream_pcm(
            eng, "实时回复", "2", 1.0, 0.0, 16000, q, live_ev, session_id="s1", priority="live"
        )
        self.assertTrue(bg_ev.is_set(), "live request must signal all background events immediately")
        first = q.get_nowait()
        self.assertIsInstance(first, (bytes, bytearray))
        self.assertGreater(len(first), 0)
        self.assertEqual(eng._live_inflight, 0)


class LocalModelsPipelineTest(unittest.TestCase):
    def test_sensevoice_denoiser_and_3dspeaker_when_installed(self):
        base = Path(os.environ.get("LOCAL_DEMO_STATE_DIR", Path.home() / ".vivic-runs/local-m4-live"))
        state = Path(os.environ.get("LOCAL_DEMO_MODELS_DIR", base / "models"))
        sv_dir = state / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
        spk_model = state / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
        den_model = state / "dpdfnet2.onnx"
        voices = Path(__file__).resolve().parent / "voices"
        if not (sv_dir.is_dir() and spk_model.is_file() and den_model.is_file() and (voices / "female_3_clear.wav").is_file()):
            self.skipTest("local ONNX models not installed on this machine")

        import soundfile as sf
        from scipy.signal import resample_poly

        def load16k(p: Path):
            x, sr = sf.read(str(p), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype(np.float32)
            return x

        rec = sensevoice_asr_server.SenseVoiceAsr(
            str(sv_dir), num_threads=2, language="zh",
            denoiser_model=str(den_model), denoiser_kind="dpdfnet",
            speaker_model=str(spk_model), speaker_threads=2,
        )
        osd = rec.create_denoiser()
        self.assertIsNotNone(osd)
        f_wav = load16k(voices / "female_3_clear.wav")
        m_wav = load16k(voices / "male_2_warm.wav")
        out = osd(f_wav[:512], 16000)
        self.assertGreater(len(out.samples), 0)
        e_f1 = rec.extract_embedding_sync(f_wav[:32000])
        e_f2 = rec.extract_embedding_sync(f_wav[32000:64000])
        e_m1 = rec.extract_embedding_sync(m_wav[:32000])
        self.assertIsNotNone(e_f1)
        self.assertGreater(float(np.dot(e_f1, e_f2)), 0.55)
        self.assertLess(float(np.dot(e_f1, e_m1)), 0.35)


if __name__ == "__main__":
    unittest.main()
