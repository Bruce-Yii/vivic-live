"""Exercise model routing with real reference WAVs and lightweight model doubles."""
import importlib.util
import json
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from local import qwen_tts_server as tts

ROOT = Path(__file__).resolve().parents[1]


class Encoder:
    def __init__(self):
        self.encoded = []

    def create_voice_clone_prompt(self, ref_audio, ref_text, x_vector_only_mode=False):
        assert Path(ref_audio).is_file()
        prompt = (ref_audio, ref_text, object())
        self.encoded.append(prompt)
        return prompt


class StreamingBase:
    def __init__(self):
        self.model = Encoder()
        self.used = []

    def generate_voice_clone_streaming(self, *, voice_clone_prompt, **kwargs):
        self.used.append(voice_clone_prompt)
        yield np.ones(240, dtype=np.float32) * 0.1, 24000, None


class FileStreamingBase(StreamingBase):
    def generate_voice_clone_streaming(self, *, ref_audio, ref_text, **kwargs):
        prompt = self.model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
        yield from super().generate_voice_clone_streaming(voice_clone_prompt=prompt)


class BrandPresetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enter_patch(patch.object(tts, "CLONE_TEMP_PARENT", tmp.name))
        self.enter_patch(patch.object(tts, "LEGACY_CLONE_DIRS", (Path(tmp.name) / "vivic_clones",)))
        self.custom = Mock()
        self.custom.generate_custom_voice_streaming.side_effect = lambda **kw: [
            (np.ones(240, dtype=np.float32) * 0.2, 24000, None)
        ]

    def enter_patch(self, p):
        obj = p.start()
        self.addCleanup(p.stop)
        return obj

    def start(self, model="custom", base=None, clone="base", voices_dir=tts.DEFAULT_VOICES_DIR):
        self.base = base or StreamingBase()
        models = {"custom": self.custom, "base": self.base}
        self.loader = Mock(side_effect=lambda name, **kwargs: models[name])
        faster = SimpleNamespace(FasterQwen3TTS=SimpleNamespace(from_pretrained=self.loader))
        self.enter_patch(patch.dict("sys.modules", {"faster_qwen3_tts": faster}))
        engine = tts.QwenTtsEngine(model, clone, "cpu", voices_dir=voices_dir)
        self.addCleanup(engine.clone_directory.cleanup)
        return engine

    def speak(self, engine, sid):
        self.assertTrue(b"".join(engine.synthesize_stream("你好。", sid, "", 1.0, 48000)))

    def health(self, engine):
        handler = SimpleNamespace(_send_json=Mock())
        tts.make_handler(engine).do_GET(handler)
        return handler._send_json.call_args.args[1]

    def test_startup_secures_only_legacy_owned_regular_recordings(self):
        directory = Path(tts.CLONE_TEMP_PARENT) / "vivic_clones"
        directory.mkdir()
        recording = directory / "clone_owner.ep12.wav"
        original = directory / "clone_owner.wav"
        other = directory.parent / "other.wav"
        for path in (recording, original, other):
            path.write_bytes(b"voice")
            path.chmod(0o644)
        (directory / "clone_link.wav").symlink_to(other)
        os.link(other, directory / "clone_hardlink.wav")
        (directory / "clone_directory.wav").mkdir()
        os.mkfifo(directory / "clone_pipe.wav")
        with patch.object(tts.os, "getuid", return_value=os.getuid() + 1):
            tts.secure_legacy_recordings(directory)
        self.assertEqual(stat.S_IMODE(recording.stat().st_mode), 0o644)
        self.start()
        for path in (recording, original):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(other.stat().st_mode), 0o644)
        self.assertTrue((directory / "clone_link.wav").is_symlink())

    def test_clone_recording_is_private_and_cleared(self):
        previous = os.umask(0)
        self.addCleanup(os.umask, previous)
        engine = self.start()
        pcm = (np.sin(np.arange(32000) * 0.1) * 5000).astype("<i2").tobytes()
        engine.enroll_clone("owner", pcm, 16000, "你好")
        recording = Path(engine.profiles["owner"].wav_path)
        self.assertEqual(stat.S_IMODE(recording.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(recording.stat().st_mode), 0o600)
        engine.clear_clone("owner")
        self.assertFalse(recording.exists())

    def test_warmup_routing_and_session_clear_with_colliding_id(self):
        engine = self.start()
        encoded = self.base.model.encoded
        self.assertEqual([Path(p[0]).stem for p in encoded], ["female_3_clear", "male_2_warm"])
        self.assertEqual(self.base.used, encoded)
        health = self.health(engine)
        self.assertEqual(health["brand_presets"], ["0", "3"])
        self.assertEqual(health["speakers"], {**tts.SPEAKERS, "0": "Brand_Female_3", "3": "Brand_Male_2"})

        for sid in ("1", "2", "4", "5"):
            self.speak(engine, sid)
            self.assertEqual(self.custom.generate_custom_voice_streaming.call_args.kwargs["speaker"], tts.SPEAKERS[sid])
        for sid in ("0", "3"):
            preset = engine.preset_profiles[sid]
            self.speak(engine, sid)
            self.assertIs(self.base.used[-1], preset.prompt_cache)
            pcm = (np.sin(np.arange(32000) * 0.1) * 5000).astype("<i2").tobytes()
            for rollback in (True, False):
                res = engine.enroll_clone(sid, pcm, 16000, "你好")
                self.speak(engine, "clone:" + sid)
                self.assertIs(self.base.used[-1], engine.profiles[sid].prompt_cache)
                engine.clear_clone(sid, expected_epoch=res["epoch"] if rollback else None)
                self.assertNotIn(sid, engine.profiles)
                self.assertTrue(Path(preset.wav_path).is_file())
                self.speak(engine, sid)
                self.assertIs(self.base.used[-1], preset.prompt_cache)
        self.assertEqual(len(encoded), 6)  # two presets plus four session enrollments

    def test_clone_only_skips_custom_and_falls_back_to_female(self):
        engine = self.start(model="none")
        self.assertEqual([call.args[0] for call in self.loader.call_args_list], ["base"])
        for sid in ("1", "2", "4", "5", "42"):
            self.speak(engine, sid)
            self.assertIs(self.base.used[-1], engine.preset_profiles["0"].prompt_cache)
        with self.assertRaisesRegex(RuntimeError, "clone_profile_not_found"):
            self.speak(engine, "clone:missing")
        self.assertEqual(len(self.base.model.encoded), 2)
        self.assertEqual(set(self.health(engine)["speakers"]), {"0", "3"})

    def test_file_only_stream_reuses_the_precomputed_prompts(self):
        engine = self.start(base=FileStreamingBase())
        for sid in ("3", "0", "3"):
            self.speak(engine, sid)
            self.assertIs(self.base.used[-1], engine.preset_profiles[sid].prompt_cache)
        self.assertEqual(len(self.base.model.encoded), 2)

    def test_override_uses_reference_paths_and_text_from_selected_manifest(self):
        voices_dir = Path(tts.CLONE_TEMP_PARENT) / "voices"
        voices_dir.mkdir()
        manifest = json.loads((tts.DEFAULT_VOICES_DIR / "manifest.json").read_text())
        for entry in manifest.values():
            source = tts.DEFAULT_VOICES_DIR / entry["wav"]
            entry["wav"] = "selected_" + source.name
            entry["ref_text"] = "这是覆盖目录中的参考文本"
            (voices_dir / entry["wav"]).symlink_to(source)
        (voices_dir / "manifest.json").write_text(json.dumps(manifest))
        engine = self.start(voices_dir=voices_dir)
        for sid, (key, _) in tts.BRAND_PRESETS.items():
            path, text, _ = engine.preset_profiles[sid].prompt_cache
            self.assertEqual(Path(path), voices_dir / manifest[key]["wav"])
            self.assertEqual(text, manifest[key]["ref_text"])

    def test_custom_only_keeps_original_speakers(self):
        engine = self.start(clone=None)
        self.assertEqual(self.health(engine)["brand_presets"], [])
        for sid in ("0", "3"):
            self.speak(engine, sid)
            self.assertEqual(self.custom.generate_custom_voice_streaming.call_args.kwargs["speaker"], tts.SPEAKERS[sid])

    def test_native_base_fallback_also_reuses_prompts(self):
        model = Encoder()
        model.generate_voice_clone = Mock(return_value=([np.ones(240, dtype=np.float32)], 24000))
        loader = Mock(return_value=model)
        native = SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=loader))
        with patch.dict("sys.modules", {"faster_qwen3_tts": None, "qwen_tts": native}):
            engine = tts.QwenTtsEngine("none", "base", "cpu")
            self.addCleanup(engine.clone_directory.cleanup)
        self.speak(engine, "3")
        self.assertIs(model.generate_voice_clone.call_args.kwargs["voice_clone_prompt"], model.encoded[1])
        self.assertEqual(len(model.encoded), 2)

    def test_custom_voice_wsola_speed_scaling(self):
        sr = 24000
        t = np.arange(sr // 2, dtype=np.float32) / sr  # 500ms tone
        tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        self.custom.generate_custom_voice_streaming.side_effect = lambda **kw: [
            (tone[:4800], sr, None),
            (tone[4800:9600], sr, None),
            (tone[9600:], sr, None),
        ]
        engine = self.start(clone=None)
        b1 = b"".join(engine.synthesize_stream("测试正常语速。", "0", "", 1.0, 24000))
        b15 = b"".join(engine.synthesize_stream("测试一点五倍。", "0", "", 1.5, 24000))
        b20 = b"".join(engine.synthesize_stream("测试两倍速度。", "0", "", 2.0, 24000))
        b075 = b"".join(engine.synthesize_stream("测试慢速。", "0", "", 0.75, 24000))
        self.assertLess(len(b15), len(b1) * 0.78)
        self.assertLess(len(b20), len(b15) * 0.85)
        self.assertGreater(len(b075), len(b1) * 1.18)

    def test_leading_silence_trimmer_removes_silence_and_flushes_short_clip(self):
        sr = 24000
        silence = np.zeros(int(sr * 0.14), dtype=np.float32)
        speech = 0.2 * np.sin(2.0 * np.pi * 300.0 * np.arange(int(sr * 0.10), dtype=np.float32) / sr).astype(np.float32)
        trimmer = tts.LeadingSilenceTrimmer()
        out = trimmer.push(np.concatenate([silence, speech]), sr)
        # 140ms silence trimmed down to ~10ms pre-roll + 100ms speech (~110ms total)
        self.assertTrue(trimmer.triggered)
        self.assertGreaterEqual(len(out), int(sr * 0.10))
        self.assertLessEqual(len(out), int(sr * 0.125))
        # Very short 10ms mock clip must NOT vanish on flush
        short_trimmer = tts.LeadingSilenceTrimmer()
        self.assertEqual(len(short_trimmer.push(np.ones(240, dtype=np.float32) * 0.1, sr)), 0)
        flushed = short_trimmer.flush()
        self.assertEqual(len(flushed), 240)

    def test_loudness_processor_gain_and_soft_limiter(self):
        sr = 24000
        t = np.arange(sr // 2, dtype=np.float32) / sr
        raw = (np.sin(2.0 * np.pi * 440.0 * t) * 0.15 * 32767.0).astype("<i2").tobytes()
        p0 = np.frombuffer(tts.StreamingLoudnessProcessor(sr, volume_db=0.0).process(raw), dtype="<i2").astype(np.float32) / 32768.0
        p_up = np.frombuffer(tts.StreamingLoudnessProcessor(sr, volume_db=6.0).process(raw), dtype="<i2").astype(np.float32) / 32768.0
        p_dn = np.frombuffer(tts.StreamingLoudnessProcessor(sr, volume_db=-6.0).process(raw), dtype="<i2").astype(np.float32) / 32768.0
        p_max = np.frombuffer(tts.StreamingLoudnessProcessor(sr, volume_db=16.0).process(raw), dtype="<i2").astype(np.float32) / 32768.0
        rms0 = float(np.sqrt(np.mean(p0 * p0)))
        rms_up = float(np.sqrt(np.mean(p_up * p_up)))
        rms_dn = float(np.sqrt(np.mean(p_dn * p_dn)))
        self.assertGreater(rms_up, rms0 * 1.7)
        self.assertLess(rms_dn, rms0 * 0.6)
        self.assertLessEqual(float(np.max(np.abs(p_max))), 0.90)

    def test_deterministic_speaker_seed_and_stability_params(self):
        calls = []

        class SigCustom:
            def generate_custom_voice_streaming(self, text, language="Chinese", speaker="Vivian",
                                                temperature=0.8, chunk_size=4, top_p=1.0, top_k=50,
                                                repetition_penalty=1.0, seed=None):
                calls.append(dict(speaker=speaker, temperature=temperature, top_p=top_p, top_k=top_k,
                                  repetition_penalty=repetition_penalty, seed=seed))
                yield np.ones(480, dtype=np.float32) * 0.2, 24000, None

        self.custom = SigCustom()
        engine = self.start(clone=None)
        calls.clear()
        self.speak(engine, "0")
        self.speak(engine, "0")
        self.speak(engine, "3")
        self.assertEqual(len(calls), 3)
        self.assertAlmostEqual(calls[0]["temperature"], 0.55)
        self.assertAlmostEqual(calls[0]["top_p"], 0.85)
        self.assertEqual(calls[0]["top_k"], 20)
        self.assertAlmostEqual(calls[0]["repetition_penalty"], 1.05)
        self.assertEqual(calls[0]["seed"], calls[1]["seed"])
        self.assertNotEqual(calls[0]["seed"], calls[2]["seed"])

    def test_wsola_edges_have_no_amplification_pop(self):
        sr = 48000
        t = np.arange(int(sr * 0.4), dtype=np.float32) / sr
        raw = (0.25 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype("<i2").tobytes()
        edge_n = int(sr * 0.025)
        for spd in (0.75, 1.5, 2.0):
            # Streaming WSOLA
            w = tts.StreamingWsola(sr, spd)
            step = sr // 10 * 2  # 100ms PCM16 chunks
            parts = [w.push(raw[i:i + step]) for i in range(0, len(raw), step)]
            parts.append(w.flush())
            y_stream = np.frombuffer(b"".join(parts), dtype="<i2").astype(np.float32) / 32768.0
            self.assertLessEqual(float(np.max(np.abs(y_stream[:edge_n]))), 0.30, f"stream start spike at speed={spd}")
            self.assertLessEqual(float(np.max(np.abs(y_stream[-edge_n:]))), 0.30, f"stream end spike at speed={spd}")
            # Batch WSOLA fallback
            y_batch = np.frombuffer(tts.wsola_time_stretch_pcm16(raw, sr, spd), dtype="<i2").astype(np.float32) / 32768.0
            self.assertLessEqual(float(np.max(np.abs(y_batch[:edge_n]))), 0.30, f"batch start spike at speed={spd}")
            self.assertLessEqual(float(np.max(np.abs(y_batch[-edge_n:]))), 0.30, f"batch end spike at speed={spd}")

    def test_kokoro_tts_server_volume_db_and_engine_detection(self):
        # Load local/tts_server.py with stubbed sherpa_onnx so CPU volume_db & engine probe are unit-tested
        fake_sherpa = types.ModuleType("sherpa_onnx")
        prev = sys.modules.get("sherpa_onnx")
        sys.modules["sherpa_onnx"] = fake_sherpa
        try:
            spec = importlib.util.spec_from_file_location("local_tts_server_mod", ROOT / "local" / "tts_server.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            if prev is None:
                sys.modules.pop("sherpa_onnx", None)
            else:
                sys.modules["sherpa_onnx"] = prev

        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(mod.detect_engine_name(td), "Matcha TTS")
            (Path(td) / "voices.bin").write_bytes(b"ok")
            self.assertEqual(mod.detect_engine_name(td), "Kokoro TTS")

        tone = (0.12 * np.sin(np.linspace(0, 100, 4800, dtype=np.float32))).astype(np.float32)
        base_rms = float(np.sqrt(np.mean(mod.apply_volume_db(tone, 0.0) ** 2)))
        up_rms = float(np.sqrt(np.mean(mod.apply_volume_db(tone, 6.0) ** 2)))
        down_rms = float(np.sqrt(np.mean(mod.apply_volume_db(tone, -6.0) ** 2)))
        self.assertGreater(up_rms, base_rms * 1.6)
        self.assertLess(down_rms, base_rms * 0.65)
        hot = mod.apply_volume_db(tone * 3.0, 16.0)
        self.assertLessEqual(float(np.max(np.abs(hot))), 0.891)
