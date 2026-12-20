"""
Local streaming TTS & zero-shot voice cloning server powered by Qwen3-TTS
(FasterQwen3TTS CUDA-Graph streaming, with automatic fallback to Qwen3TTSModel)
for Vivic Live (`LIVE_TTS_PROVIDER=local`).

Endpoints:
  POST /tts
    {"text": str, "sample_rate": 48000, "speaker": "0".."5"|"clone:<id>", "speed": 1.0, "volume_db": 0.0, "instruct": str}
    -> 200 application/octet-stream (chunked raw PCM16 mono at sample_rate, polyphase anti-aliased)
  POST /clone/enroll
    {"profile_id": str, "pcm16_base64": str, "sample_rate": 16000, "ref_text": str}
    -> 200 {"ok": true, "profile_id": str, "duration_ms": int}
  POST /clone/clear
    {"profile_id": str}
    -> 200 {"ok": true}
  GET /health
    -> 200 {"ok": true, "engine": str, "model": str, "clone_model": str|null, "speakers": dict, "brand_presets": list}

Speaker ID mapping:
  "0" -> Brand_Female_3 (小V · 清透轻盈女声；无 Base 时使用 Vivian)
  "1" -> Uncle_Fu (书店老爷爷 · 温厚醇厚长者男声)
  "2" -> Serena   (小柔 · 温柔亲切女声)
  "3" -> Brand_Male_2   (小朗 · 沉稳温和男声；无 Base 时使用 Ryan)
  "4" -> Eric     (川哥 · 成都四川话男声)
  "5" -> Dylan    (京哥 · 地道北京话男声)
  "clone:<id>" -> 实时零样本复刻说话人音色 (Qwen3-TTS Base)
"""
import argparse
import errno
import base64
import gc
import inspect
import json
import math
import os
import queue
import re
import stat
import tempfile
import threading
import time
import wave
from contextvars import ContextVar, copy_context
from functools import wraps
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

# Compatibility patches for newer transformers 5.x (MimiModel read-only properties & MimiEncoderConfig.rope_theta)
try:
    from transformers.models.mimi.modeling_mimi import MimiModel
    for _attr in ("upsample", "decoder_transformer", "decoder"):
        _prop = getattr(MimiModel, _attr, None)
        if isinstance(_prop, property) and _prop.fset is None:
            setattr(MimiModel, _attr, property(_prop.fget, lambda self, val: None))
except Exception:
    pass

try:
    import qwen_tts._transformers_compat as _qtc
    _orig_rope = _qtc._default_rope_parameters

    def _safe_default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
        if not hasattr(config, "rope_theta"):
            rp = getattr(config, "rope_parameters", None) or {}
            config.rope_theta = rp.get("rope_theta", 10000.0) if isinstance(rp, dict) else 10000.0
        return _orig_rope(config, device=device, seq_len=seq_len, layer_type=layer_type)

    _qtc._default_rope_parameters = _safe_default_rope_parameters
    _qtc._PATCHED = False
    _qtc.patch_transformers_rope_registry()
except Exception:
    pass

try:
    from scipy.signal import resample_poly as _resample_poly
except Exception:
    _resample_poly = None

SPEAKERS = {
    "0": "Vivian",
    "1": "Uncle_Fu",
    "2": "Serena",
    "3": "Ryan",
    "4": "Eric",
    "5": "Dylan",
}

DEFAULT_VOICES_DIR = Path(__file__).resolve().parent / "voices"
CLONE_TEMP_PARENT = "/dev/shm" if os.path.isdir("/dev/shm") else None
LEGACY_CLONE_DIRS = ("/dev/shm/vivic_clones", "/tmp/vivic_clones")
BRAND_PRESETS = {
    "0": ("female_3_clear", "Brand_Female_3"),
    "3": ("male_2_warm", "Brand_Male_2"),
}

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def secure_legacy_recordings(directory):
    """Restrict only recordings from the old shared directory, without following links."""
    try:
        parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return
        if exc.errno == errno.EACCES and os.lstat(directory).st_uid != os.getuid():
            return
        raise
    try:
        for name in os.listdir(parent):
            if not re.fullmatch(r"clone_[A-Za-z0-9_-]{1,64}(?:\.ep[0-9]+)?\.wav", name):
                continue
            try:
                entry = os.lstat(name, dir_fd=parent)
                if not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.getuid():
                    continue
                # Recheck the opened inode, including hard links, before changing its mode.
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                try:
                    opened = os.fstat(fd)
                    if (os.path.samestat(entry, opened) and stat.S_ISREG(opened.st_mode)
                            and opened.st_uid == os.getuid() and opened.st_nlink == 1):
                        os.fchmod(fd, 0o600)
                finally:
                    os.close(fd)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ELOOP):
                    raise
    finally:
        os.close(parent)


def resample_f32(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """High-quality polyphase FIR anti-aliased resampling (single-shot fallback)."""
    if src == dst or len(x) == 0:
        return x
    if _resample_poly is not None:
        g = math.gcd(src, dst)
        return _resample_poly(x, dst // g, src // g).astype(np.float32, copy=False)
    n = int(round(len(x) * dst / src))
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def apply_edge_fade(arr: np.ndarray, is_first: bool, sr: int) -> np.ndarray:
    """Soft 4ms cosine fade-in on the very first chunk to prevent onset DC pop/click."""
    if not is_first or len(arr) < 32:
        return arr
    fade_n = min(len(arr) // 4, max(16, int(sr * 0.004)))
    out = arr.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
    out[:fade_n] *= ramp
    return out


class StreamResampler:
    """Stateful overlap-save polyphase FIR resampler eliminating inter-chunk boundary clicks."""

    def __init__(self, dst_sr: int):
        self.dst_sr = dst_sr
        self.src_sr: int | None = None
        self.started = False
        self.up = 1
        self.down = 1
        self.pad_in = 0
        self.pad_out = 0
        self.total_in = 0
        self.total_out = 0
        self.linear_acc = 0.0
        self.linear_prev: float | None = None
        self.hist = np.zeros(0, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)

    def _init_rates(self, src_sr: int):
        self.src_sr = src_sr
        if src_sr != self.dst_sr and _resample_poly is not None:
            g = math.gcd(src_sr, self.dst_sr)
            self.up = self.dst_sr // g
            self.down = src_sr // g
            self.pad_in = 12 * self.down
            self.pad_out = 12 * self.up
            self.hist = np.zeros(self.pad_in, dtype=np.float32)

    def _to_f32(self, audio_chunk) -> np.ndarray:
        if isinstance(audio_chunk, torch.Tensor):
            arr = audio_chunk.detach().float().cpu().numpy()
        else:
            arr = np.asarray(audio_chunk, dtype=np.float32)
        return arr.reshape(-1)

    def push(self, audio_chunk, src_sr: int) -> bytes:
        arr = self._to_f32(audio_chunk)
        if len(arr) == 0:
            return b""
        if self.src_sr is None:
            self._init_rates(src_sr)
        if not self.started:
            arr = apply_edge_fade(arr, True, src_sr)
            self.started = True

        self.total_in += len(arr)
        if src_sr == self.dst_sr:
            self.total_out += len(arr)
            return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

        if _resample_poly is None:
            target_total = int(round(self.total_in * self.dst_sr / src_sr))
            need = max(0, target_total - self.total_out)
            if need <= 0:
                self.linear_prev = float(arr[-1])
                return b""
            src_ext = np.concatenate([[self.linear_prev], arr]) if self.linear_prev is not None else arr
            out = np.interp(
                np.linspace(0, len(src_ext) - 1, need + (1 if self.linear_prev is not None else 0)),
                np.arange(len(src_ext)),
                src_ext,
            ).astype(np.float32)
            if self.linear_prev is not None:
                out = out[1:]
            self.linear_prev = float(arr[-1])
            self.total_out += len(out)
            return (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

        buf = np.concatenate([self.pending, arr]) if len(self.pending) else arr
        if len(buf) <= self.pad_in:
            self.pending = buf.copy()
            return b""
        avail = len(buf) - self.pad_in
        emit_in = (avail // self.down) * self.down
        if emit_in <= 0:
            self.pending = buf.copy()
            return b""

        win = np.concatenate([self.hist, buf[:emit_in + self.pad_in]])
        y = _resample_poly(win, self.up, self.down).astype(np.float32, copy=False)
        emit_out = (emit_in // self.down) * self.up
        out = y[self.pad_out : self.pad_out + emit_out]
        self.total_out += len(out)

        consumed = buf[:emit_in]
        if len(consumed) >= self.pad_in:
            self.hist = consumed[-self.pad_in:].copy()
        else:
            self.hist = np.concatenate([self.hist, consumed])[-self.pad_in:].copy()
        self.pending = buf[emit_in:].copy()
        return (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    def flush(self) -> bytes:
        if self.src_sr is None or len(self.pending) == 0:
            return b""
        tail = self.pending.copy()
        self.pending = np.zeros(0, dtype=np.float32)
        if len(tail) >= 16:
            fade_n = min(len(tail), max(8, int(self.src_sr * 0.003)))
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            tail[-fade_n:] *= ramp
        expected_total = (self.total_in * self.up + self.down - 1) // self.down
        emit_out = max(0, expected_total - self.total_out)
        if emit_out <= 0:
            return b""
        rem = len(tail) % self.down
        pad_extra = (self.down - rem) if rem else 0
        right_pad = np.zeros(self.pad_in + pad_extra + self.down, dtype=np.float32)
        win = np.concatenate([self.hist, tail, right_pad])
        y = _resample_poly(win, self.up, self.down).astype(np.float32, copy=False)
        out = y[self.pad_out : self.pad_out + emit_out]
        self.total_out += len(out)
        return (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class LeadingSilenceTrimmer:
    """Streaming onset trimmer removing leading silence/breath sighs (capped at max_trim_ms)."""

    def __init__(self, max_trim_ms: float = 220.0, threshold_db: float = -42.0,
                 confirm_frames: int = 2, pre_roll_frames: int = 1):
        self.max_trim_ms = max_trim_ms
        self.threshold = 10.0 ** (threshold_db / 20.0)
        self.confirm_frames = max(1, confirm_frames)
        self.pre_roll_frames = max(0, pre_roll_frames)
        self.triggered = False
        self.src_sr: int | None = None
        self.buf = np.zeros(0, dtype=np.float32)

    @staticmethod
    def _to_f32(audio_chunk) -> np.ndarray:
        if isinstance(audio_chunk, torch.Tensor):
            arr = audio_chunk.detach().float().cpu().numpy()
        else:
            arr = np.asarray(audio_chunk, dtype=np.float32)
        return arr.reshape(-1)

    def push(self, audio_chunk, src_sr: int) -> np.ndarray:
        arr = self._to_f32(audio_chunk)
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float32)
        if self.src_sr is None:
            self.src_sr = src_sr
        if self.triggered:
            return arr

        buf = np.concatenate([self.buf, arr]) if len(self.buf) else arr
        frame_len = max(1, int(round(src_sr * 0.010)))
        max_trim_samples = max(frame_len, int(round(src_sr * self.max_trim_ms / 1000.0)))
        n_frames = len(buf) // frame_len

        consec = 0
        onset_frame: int | None = None
        for i in range(n_frames):
            seg = buf[i * frame_len : (i + 1) * frame_len]
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms >= self.threshold:
                consec += 1
                if consec >= self.confirm_frames:
                    onset_frame = i - self.confirm_frames + 1
                    break
            else:
                consec = 0

        if onset_frame is not None:
            keep_from = min(max_trim_samples, max(0, (onset_frame - self.pre_roll_frames) * frame_len))
            self.triggered = True
            self.buf = np.zeros(0, dtype=np.float32)
            return buf[keep_from:]

        if len(buf) >= max_trim_samples:
            self.triggered = True
            self.buf = np.zeros(0, dtype=np.float32)
            return buf

        self.buf = buf.copy()
        return np.zeros(0, dtype=np.float32)

    def flush(self) -> np.ndarray:
        if self.triggered or len(self.buf) == 0:
            return np.zeros(0, dtype=np.float32)
        self.triggered = True
        out = self.buf
        self.buf = np.zeros(0, dtype=np.float32)
        return out


class StreamingWsola:
    """Stateful streaming pitch-preserving WSOLA time-stretcher (0.5x..2.0x)."""

    def __init__(self, sr: int, speed: float):
        self.sr = sr
        self.speed = max(0.5, min(2.0, float(speed)))
        self.bypass = abs(self.speed - 1.0) < 0.04
        self.win_len = max(64, int(round(sr * 0.025)))
        self.hop_s = self.win_len // 2
        self.hop_a = max(1, int(round(self.hop_s * self.speed)))
        self.tol = max(8, int(round(sr * 0.008)))
        self.hann = np.hanning(self.win_len).astype(np.float32)
        self.in_buf = np.zeros(0, dtype=np.float32)
        self.out_tail = np.zeros(self.win_len, dtype=np.float32)
        self.norm_tail = np.zeros(self.win_len, dtype=np.float32)
        self.started = False
        self.in_pos = 0
        self.expected_next = 0

    def push(self, pcm_bytes: bytes) -> bytes:
        if self.bypass or not pcm_bytes:
            return pcm_bytes
        x = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        if len(x) == 0:
            return b""
        self.in_buf = np.concatenate([self.in_buf, x]) if len(self.in_buf) else x.copy()
        return self._process(final=False)

    def flush(self) -> bytes:
        if self.bypass:
            return b""
        return self._process(final=True)

    def _emit_step(self, frame: np.ndarray) -> np.ndarray:
        self.out_tail += frame * self.hann
        self.norm_tail += self.hann
        out_seg = np.zeros(self.hop_s, dtype=np.float32)
        n = self.norm_tail[:self.hop_s]
        mask = n > 1e-4
        out_seg[mask] = self.out_tail[:self.hop_s][mask] / n[mask]
        # Shift overlap-add tail left by hop_s
        rem = self.win_len - self.hop_s
        next_out = np.zeros(self.win_len, dtype=np.float32)
        next_norm = np.zeros(self.win_len, dtype=np.float32)
        next_out[:rem] = self.out_tail[self.hop_s:]
        next_norm[:rem] = self.norm_tail[self.hop_s:]
        self.out_tail = next_out
        self.norm_tail = next_norm
        return out_seg

    def _process(self, final: bool) -> bytes:
        chunks: list[np.ndarray] = []
        if not self.started:
            if len(self.in_buf) < self.win_len:
                if final and len(self.in_buf):
                    raw = self.in_buf
                    self.in_buf = np.zeros(0, dtype=np.float32)
                    return (np.clip(raw, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                return b""
            self.started = True
            self.in_pos = 0
            self.expected_next = self.hop_a
            # Emit first half-window unscaled (StreamResampler already applied 4ms onset fade-in)
            # and seed the overlap-add tail with the falling right half of the Hann window.
            chunks.append(self.in_buf[:self.hop_s].copy())
            rem = self.win_len - self.hop_s
            self.out_tail[:rem] = self.in_buf[self.hop_s:self.win_len] * self.hann[self.hop_s:]
            self.norm_tail[:rem] = self.hann[self.hop_s:]

        buf = self.in_buf
        while True:
            need = self.expected_next + self.win_len if final else self.expected_next + self.tol + self.win_len
            if len(buf) < need:
                break
            ref_start = min(len(buf) - self.win_len, self.in_pos + self.hop_s)
            ref_seg = buf[ref_start : ref_start + self.hop_s]
            s_min = max(0, self.expected_next - self.tol)
            s_max = min(len(buf) - self.win_len, self.expected_next + self.tol)
            best_pos = min(max(self.expected_next, s_min), s_max)
            if s_max > s_min and float(np.dot(ref_seg, ref_seg)) > 1e-7:
                best_corr = -1e18
                for cand in range(s_min, s_max + 1, 2):
                    c = float(np.dot(ref_seg, buf[cand : cand + self.hop_s]))
                    if c > best_corr:
                        best_corr = c
                        best_pos = cand
                for cand in (best_pos - 1, best_pos + 1):
                    if s_min <= cand <= s_max:
                        c = float(np.dot(ref_seg, buf[cand : cand + self.hop_s]))
                        if c > best_corr:
                            best_corr = c
                            best_pos = cand
            self.in_pos = best_pos
            chunks.append(self._emit_step(buf[self.in_pos : self.in_pos + self.win_len]))
            self.expected_next += self.hop_a

            # Trim already-consumed history to keep memory bounded
            drop = min(self.in_pos, max(0, self.expected_next - self.tol - self.hop_s))
            if drop > self.win_len * 4:
                buf = buf[drop:]
                self.in_pos -= drop
                self.expected_next -= drop

        self.in_buf = buf
        if final and self.started:
            # Final half-window only has the falling right half of the last Hann window:
            # emit directly as a smooth cosine fade-out (never divide by tiny hann^2).
            rem = self.win_len - self.hop_s
            if np.any(self.norm_tail[:rem] > 1e-4):
                chunks.append(self.out_tail[:rem].copy())
            self.in_buf = np.zeros(0, dtype=np.float32)
            self.out_tail.fill(0.0)
            self.norm_tail.fill(0.0)

        if not chunks:
            return b""
        out = np.concatenate(chunks)
        return (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class StreamingLoudnessProcessor:
    """Zero-extra-latency streaming loudness normalizer (-20 dBFS target), volume_db gain, and tanh soft limiter (-1 dBFS)."""

    def __init__(self, sr: int, volume_db: float = 0.0, target_dbfs: float = -20.0, calib_ms: float = 200.0):
        self.sr = sr
        self.volume_db = max(-20.0, min(16.0, float(volume_db)))
        self.user_gain = 10.0 ** (self.volume_db / 20.0)
        self.target_rms = 10.0 ** (target_dbfs / 20.0)
        self.calib_samples = max(1, int(round(sr * calib_ms / 1000.0)))
        self.calib_sum_sq = 0.0
        self.calib_count = 0
        self.norm_gain: float | None = None
        self.prev_gain: float | None = None
        self.locked = False

    def _compute_norm_gain(self, rms: float) -> float:
        if rms < 1e-4:
            return 1.0
        return max(0.5, min(2.2, self.target_rms / rms))

    @staticmethod
    def _soft_limit(x: np.ndarray, knee: float = 0.72, ceiling: float = 0.89) -> np.ndarray:
        abs_x = np.abs(x)
        over = abs_x > knee
        if not np.any(over):
            return x
        out = x.copy()
        headroom = ceiling - knee
        out[over] = np.sign(x[over]) * (knee + headroom * np.tanh((abs_x[over] - knee) / headroom))
        return out

    def process(self, pcm_bytes: bytes) -> bytes:
        if not pcm_bytes:
            return b""
        x = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        if len(x) == 0:
            return b""

        if not self.locked:
            take = min(len(x), self.calib_samples - self.calib_count)
            if take > 0:
                seg = x[:take]
                self.calib_sum_sq += float(np.dot(seg, seg))
                self.calib_count += take
            rms = math.sqrt(self.calib_sum_sq / max(1, self.calib_count))
            target_norm = self._compute_norm_gain(rms)
            if self.calib_count >= self.calib_samples:
                self.locked = True
            self.norm_gain = target_norm

        end_gain = (self.norm_gain if self.norm_gain is not None else 1.0) * self.user_gain
        start_gain = end_gain if self.prev_gain is None else self.prev_gain
        self.prev_gain = end_gain

        if abs(end_gain - start_gain) > 1e-4 and len(x) > 1:
            ramp_n = min(len(x), max(16, int(self.sr * 0.015)))
            y = x.copy()
            y[:ramp_n] *= np.linspace(start_gain, end_gain, ramp_n, dtype=np.float32)
            if ramp_n < len(x):
                y[ramp_n:] *= end_gain
        else:
            y = x * end_gain

        y = self._soft_limit(y)
        return (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def wsola_time_stretch_pcm16(pcm_bytes: bytes, sr: int, speed: float) -> bytes:
    """Pitch-preserving WSOLA time-stretching for PCM16 mono audio when speed != 1.0."""
    clamped = max(0.5, min(2.0, float(speed)))
    if abs(clamped - 1.0) < 0.04 or len(pcm_bytes) < 4:
        return pcm_bytes
    x = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    win_len = max(64, int(round(sr * 0.025)))
    if len(x) < win_len * 2:
        return pcm_bytes
    hop_s = win_len // 2
    hop_a = max(1, int(round(hop_s * clamped)))
    tol = max(8, int(round(sr * 0.008)))
    hann = np.hanning(win_len).astype(np.float32)
    est_len = int(len(x) / clamped) + win_len * 2
    y = np.zeros(est_len, dtype=np.float32)
    norm = np.zeros(est_len, dtype=np.float32)

    in_pos = 0
    out_pos = 0
    # First half-window emitted unscaled; falling half enters steady-state OLA.
    y[:hop_s] = x[:hop_s]
    norm[:hop_s] = 1.0
    y[hop_s:win_len] += x[hop_s:win_len] * hann[hop_s:]
    norm[hop_s:win_len] += hann[hop_s:]
    expected_next = hop_a
    out_pos += hop_s

    while expected_next + win_len < len(x) and out_pos + win_len < est_len:
        ref_start = min(len(x) - win_len, in_pos + hop_s)
        ref_seg = x[ref_start : ref_start + hop_s]
        s_min = max(0, expected_next - tol)
        s_max = min(len(x) - win_len, expected_next + tol)
        best_pos = expected_next
        if s_max > s_min and float(np.dot(ref_seg, ref_seg)) > 1e-7:
            best_corr = -1e18
            for cand in range(s_min, s_max + 1, 2):
                c = float(np.dot(ref_seg, x[cand : cand + hop_s]))
                if c > best_corr:
                    best_corr = c
                    best_pos = cand
            for cand in (best_pos - 1, best_pos + 1):
                if s_min <= cand <= s_max:
                    c = float(np.dot(ref_seg, x[cand : cand + hop_s]))
                    if c > best_corr:
                        best_corr = c
                        best_pos = cand
        in_pos = best_pos
        y[out_pos : out_pos + win_len] += x[in_pos : in_pos + win_len] * hann
        norm[out_pos : out_pos + win_len] += hann
        expected_next += hop_a
        out_pos += hop_s

    valid = min(out_pos + hop_s, est_len)
    out = np.zeros(valid, dtype=np.float32)
    # Steady-state region [0, out_pos): two overlapping Hann windows (norm >= 0.5).
    steady = min(out_pos, valid)
    mask = norm[:steady] > 1e-4
    out[:steady][mask] = y[:steady][mask] / norm[:steady][mask]
    # Final half-window [out_pos, valid): single falling Hann tail, emit unscaled as smooth fade-out.
    if valid > steady:
        out[steady:valid] = y[steady:valid]
    return (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def to_pcm16_bytes(audio_chunk, src_sr: int, dst_sr: int, is_first: bool = False, speed: float = 1.0,
                   volume_db: float = 0.0) -> bytes:
    if isinstance(audio_chunk, torch.Tensor):
        arr = audio_chunk.detach().float().cpu().numpy()
    else:
        arr = np.asarray(audio_chunk, dtype=np.float32)
    arr = arr.reshape(-1)
    if len(arr) == 0:
        return b""
    trimmer = LeadingSilenceTrimmer()
    trimmed = trimmer.push(arr, src_sr)
    if len(trimmed) == 0:
        trimmed = trimmer.flush()
    arr = resample_f32(trimmed, src_sr, dst_sr)
    arr = apply_edge_fade(arr, is_first, dst_sr)
    raw = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    stretched = wsola_time_stretch_pcm16(raw, dst_sr, speed)
    return StreamingLoudnessProcessor(dst_sr, volume_db=volume_db).process(stretched)


class CloneProfile:
    def __init__(self, profile_id: str, wav_path: str, ref_text: str, duration_ms: int, prompt_cache=None, epoch: int = 0):
        self.profile_id = profile_id
        self.wav_path = wav_path
        self.ref_text = ref_text
        self.duration_ms = duration_ms
        self.prompt_cache = prompt_cache
        self.epoch = epoch


class QwenTtsEngine:
    def __init__(self, model_name: str, clone_model_name: str | None, device: str, chunk_size: int = 4,
                 voices_dir: Path = DEFAULT_VOICES_DIR, temperature: float | None = None,
                 seed: int | None = None):
        custom_enabled = model_name.lower() != "none"
        if not custom_enabled and not clone_model_name:
            raise ValueError("at least one TTS model must be enabled")
        self.model = None
        self.model_name = model_name
        self.clone_model_name = clone_model_name
        self.device = device
        self.chunk_size = chunk_size
        self.temperature = float(os.environ.get("TTS_TEMPERATURE", "0.55")) if temperature is None else float(temperature)
        env_seed = os.environ.get("TTS_SEED", "").strip()
        self.seed_override = int(seed) if seed is not None else (int(env_seed) if env_seed else None)
        self.lock = threading.Lock()
        self.profiles_lock = threading.Lock()
        self.profiles: dict[str, CloneProfile] = {}
        self.preset_profiles: dict[str, CloneProfile] = {}
        self.profile_epochs: dict[str, int] = {}
        for legacy_dir in LEGACY_CLONE_DIRS:
            secure_legacy_recordings(legacy_dir)
        # TemporaryDirectory atomically creates a fresh 0700 directory for this engine.
        self.clone_directory = tempfile.TemporaryDirectory(prefix="vivic_clones_", dir=CLONE_TEMP_PARENT)
        self.shm_dir = self.clone_directory.name
        os.chmod(self.shm_dir, 0o700)

        # Qwen3-TTS weights overflow float16 range on older GPUs; use bfloat16 on SM80+ or float32 on SM75
        self.dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float32
        self.engine_type = "faster_qwen3_tts"
        self.clone_model = None
        self.clone_stream_params = {}
        self._legacy_prompt = ContextVar("cached_clone_prompt", default=None)

        max_seq = 512 if self.dtype == torch.float32 else 1024
        try:
            from faster_qwen3_tts import FasterQwen3TTS
            if custom_enabled:
                print(f"[qwen-tts] loading FasterQwen3TTS({model_name}) on {device} (dtype={self.dtype}, max_seq_len={max_seq})...", flush=True)
                self.model = FasterQwen3TTS.from_pretrained(model_name, device=device, dtype=self.dtype, max_seq_len=max_seq)
                if not hasattr(self.model, "generate_custom_voice_streaming"):
                    raise RuntimeError("FasterQwen3TTS missing generate_custom_voice_streaming")
                for spk in ("Vivian", "Uncle_Fu"):
                    for _chunk, _sr, _t in self.model.generate_custom_voice_streaming(
                        text="你好，欢迎来到书店。",
                        language="Chinese",
                        speaker=spk,
                        temperature=self.temperature,
                        chunk_size=self.chunk_size,
                    ):
                        pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print("[qwen-tts] CustomVoice CUDA-graph streaming warmup complete!", flush=True)

            if clone_model_name:
                candidates = [clone_model_name]
                if "1.7B" in clone_model_name:
                    candidates.append("Qwen/Qwen3-TTS-12Hz-0.6B-Base")
                for cand in candidates:
                    try:
                        print(f"[qwen-tts] loading clone base FasterQwen3TTS({cand}) on {device} (max_seq_len={max_seq})...", flush=True)
                        self.clone_model = FasterQwen3TTS.from_pretrained(cand, device=device, dtype=self.dtype, max_seq_len=max_seq)
                        self.clone_model_name = cand
                        self.clone_stream_params = inspect.signature(self.clone_model.generate_voice_clone_streaming).parameters
                        break
                    except Exception as ce:
                        print(f"[qwen-tts] clone base {cand} load/warmup failed ({ce})", flush=True)
                        self.clone_model = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[qwen-tts] FasterQwen3TTS unavailable ({e}), falling back to qwen_tts.Qwen3TTSModel...", flush=True)
            from qwen_tts import Qwen3TTSModel
            self.engine_type = "qwen_tts"
            if custom_enabled:
                self.model = Qwen3TTSModel.from_pretrained(model_name, device_map=device, dtype=self.dtype)
                self.model.generate_custom_voice(text="你好。", language="Chinese", speaker="Vivian")
            if clone_model_name:
                self.clone_model = Qwen3TTSModel.from_pretrained(clone_model_name, device_map=device, dtype=self.dtype)
            print("[qwen-tts] Qwen3TTSModel fallback warmup complete!", flush=True)

        if self.clone_model is not None:
            if self.engine_type == "faster_qwen3_tts" and "voice_clone_prompt" not in self.clone_stream_params:
                # File-only streaming APIs call the Base encoder internally. Supply the
                # active generator's cached result at that call, including during warmup.
                encoder = self._clone_encoder()
                create = encoder.create_voice_clone_prompt

                @wraps(create)
                def cached_create(*args, **kwargs):
                    prompt = self._legacy_prompt.get()
                    return create(*args, **kwargs) if prompt is None else prompt

                encoder.create_voice_clone_prompt = cached_create
            self._load_brand_presets(Path(voices_dir))
        elif not custom_enabled:
            raise RuntimeError("clone-only mode requires a working Base model")

    def _clone_encoder(self):
        if hasattr(self.clone_model, "create_voice_clone_prompt"):
            return self.clone_model
        return self.clone_model.model

    def _create_clone_prompt(self, wav_path: str, ref_text: str):
        return self._clone_encoder().create_voice_clone_prompt(
            ref_audio=wav_path, ref_text=ref_text, x_vector_only_mode=not bool(ref_text),
        )

    def _load_brand_presets(self, voices_dir: Path):
        manifest = json.loads((voices_dir / "manifest.json").read_text(encoding="utf-8"))
        for sid, (key, _) in BRAND_PRESETS.items():
            entry = manifest[key]
            wav_path = str(voices_dir / entry["wav"])
            with wave.open(wav_path, "rb") as wav:
                duration_ms = round(1000 * wav.getnframes() / wav.getframerate())
            ref_text = entry["ref_text"].strip()
            prompt = self._create_clone_prompt(wav_path, ref_text)
            if prompt is None:
                raise RuntimeError(f"no clone prompt for brand preset {key}")
            self.preset_profiles[sid] = CloneProfile(sid, wav_path, ref_text, duration_ms, prompt)
            # Exercise the same cached route and resampler used by POST /tts before serving.
            if not sum(len(chunk) for chunk in self.synthesize_stream("你好。", sid, "", 1.0, 48000)):
                raise RuntimeError(f"empty warmup for brand preset {key}")
            print(f"[qwen-tts] brand preset {sid} ({key}) ready", flush=True)

    def enroll_clone(self, profile_id: str, pcm16_bytes: bytes, sample_rate: int, ref_text: str) -> dict:
        if not SAFE_ID_RE.match(profile_id):
            raise ValueError("invalid profile_id")
        if self.clone_model is None:
            raise RuntimeError("voice clone model is not loaded on this server")
        samples = np.frombuffer(pcm16_bytes, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) < sample_rate * 2:
            raise ValueError("reference audio too short (need >= 2s)")
        # Remove DC offset and normalize peak to -1.5 dBFS so distant mics still produce clear cloned voices
        samples = samples - float(np.mean(samples))
        peak = float(np.max(np.abs(samples)))
        if peak < 0.008:
            raise ValueError("reference audio too quiet")
        samples = np.clip(samples * (0.84 / peak), -0.98, 0.98)
        # Keep between 3s and 10s for optimal zero-shot prompt conditioning
        max_samples = int(sample_rate * 10.0)
        if len(samples) > max_samples:
            samples = samples[:max_samples]
        duration_ms = int(round(len(samples) / sample_rate * 1000))

        with self.profiles_lock:
            epoch = self.profile_epochs.get(profile_id, 0) + 1
            self.profile_epochs[profile_id] = epoch

        wav_path = os.path.join(self.shm_dir, f"clone_{profile_id}.ep{epoch}.wav")
        pcm_norm = (samples * 32767.0).astype("<i2")
        prompt_cache = None
        fd = os.open(wav_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "wb") as recording, wave.open(recording, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_norm.tobytes())

            if self.engine_type == "qwen_tts" and hasattr(self.clone_model, "create_voice_clone_prompt"):
                with self.lock:
                    prompt_cache = self._create_clone_prompt(wav_path, ref_text.strip())
            elif self.engine_type == "faster_qwen3_tts":
                try:
                    with self.lock:
                        prompt_cache = self._create_clone_prompt(wav_path, ref_text.strip())
                except Exception:
                    prompt_cache = None
        except Exception:
            try:
                os.remove(wav_path)
            except OSError:
                pass
            raise

        prof = CloneProfile(profile_id, wav_path, ref_text.strip(), duration_ms, prompt_cache, epoch=epoch)
        with self.profiles_lock:
            if self.profile_epochs.get(profile_id) != epoch:
                cancelled = True
                old = None
            else:
                cancelled = False
                old = self.profiles.get(profile_id)
                self.profiles[profile_id] = prof
        if cancelled:
            try:
                os.remove(wav_path)
            except OSError:
                pass
            return {"ok": False, "error": "cancelled_by_clear"}
        if old and old.wav_path != wav_path:
            try:
                os.remove(old.wav_path)
            except OSError:
                pass
        print(f"[qwen-tts] enrolled clone profile={profile_id} dur={duration_ms}ms chars={len(ref_text.strip())}", flush=True)
        return {"ok": True, "profile_id": profile_id, "duration_ms": duration_ms, "epoch": epoch}

    def clear_clone(self, profile_id: str, expected_epoch: int | None = None) -> dict:
        if not SAFE_ID_RE.match(profile_id):
            return {"ok": False}
        if expected_epoch is not None:
            epoch_wav = os.path.join(self.shm_dir, f"clone_{profile_id}.ep{expected_epoch}.wav")
            with self.profiles_lock:
                cur_epoch = self.profile_epochs.get(profile_id, 0)
                if cur_epoch == expected_epoch:
                    self.profile_epochs[profile_id] = cur_epoch + 1
                cur_prof = self.profiles.get(profile_id)
                if cur_prof is not None and cur_prof.epoch == expected_epoch:
                    prof = self.profiles.pop(profile_id, None)
                else:
                    prof = None
            targets = {epoch_wav}
            if prof is not None:
                targets.add(prof.wav_path)
            removed_any = False
            for path in targets:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                        removed_any = True
                    except OSError:
                        pass
            if removed_any or prof is not None:
                print(f"[qwen-tts] rolled back clone profile={profile_id} epoch={expected_epoch}", flush=True)
            return {"ok": True}

        with self.profiles_lock:
            cleared_epoch = self.profile_epochs.get(profile_id, 0) + 1
            self.profile_epochs[profile_id] = cleared_epoch
            prof = self.profiles.pop(profile_id, None)
        removed = False
        candidates = {os.path.join(self.shm_dir, f"clone_{profile_id}.wav")}
        if prof:
            candidates.add(prof.wav_path)
        ep_prefix = f"clone_{profile_id}.ep"
        try:
            for fn in os.listdir(self.shm_dir):
                if fn.startswith(ep_prefix) and fn.endswith(".wav"):
                    ep_str = fn[len(ep_prefix):-4]
                    if ep_str.isdigit() and int(ep_str) <= cleared_epoch:
                        candidates.add(os.path.join(self.shm_dir, fn))
        except OSError:
            pass
        for path in candidates:
            if os.path.exists(path):
                try:
                    os.remove(path)
                    removed = True
                except OSError:
                    pass
        if removed or prof is not None:
            print(f"[qwen-tts] cleared clone profile={profile_id}", flush=True)
        return {"ok": True}

    def _speaker_seed(self, sid: str) -> int:
        if self.seed_override is not None:
            return self.seed_override
        return 10007 + sum(ord(c) for c in sid) * 131

    @staticmethod
    def _supported_params(fn) -> dict:
        try:
            return dict(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            return {}

    def _apply_stability_params(self, generate, kwargs: dict, seed: int) -> None:
        params = self._supported_params(generate)
        for name, value in (
            ("top_p", 0.85),
            ("top_k", 20),
            ("repetition_penalty", 1.05),
            ("seed", seed),
        ):
            if name in params:
                kwargs[name] = value

    def synthesize_stream(self, text: str, speaker_id: str, instruct: str, speed: float, dst_sr: int,
                          volume_db: float = 0.0):
        sid = str(speaker_id)
        if sid.startswith("clone:"):
            with self.profiles_lock:
                prof = self.profiles.get(sid[6:])
            if prof is None:
                raise RuntimeError("clone_profile_not_found")
        elif self.clone_model is not None:
            prof = self.preset_profiles.get(sid)
            if prof is None and self.model is None:
                prof = self.preset_profiles["0"]
        else:
            prof = None

        seed = self._speaker_seed(sid)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        kwargs = dict(text=text, language="Chinese")
        if prof is not None:
            if prof.prompt_cache is not None and (self.engine_type != "faster_qwen3_tts" or "voice_clone_prompt" in self.clone_stream_params):
                kwargs["voice_clone_prompt"] = prof.prompt_cache
                # Some stream signatures still require the reference arguments when a prompt is supplied.
                for name, value in (("ref_audio", prof.wav_path), ("ref_text", prof.ref_text)):
                    param = self.clone_stream_params.get(name)
                    if param is not None and param.default is inspect.Parameter.empty:
                        kwargs[name] = value
            else:
                kwargs.update(ref_audio=prof.wav_path, ref_text=prof.ref_text)
                if not prof.ref_text:
                    for param in ("xvec_only", "x_vector_only_mode"):
                        if param in self.clone_stream_params:
                            kwargs[param] = True
                            break
        else:
            kwargs["speaker"] = SPEAKERS.get(sid, "Vivian")

        if self.engine_type == "faster_qwen3_tts":
            generate = (self.clone_model.generate_voice_clone_streaming if prof is not None
                        else self.model.generate_custom_voice_streaming)
            gen_params = self._supported_params(generate)
            if prof is None and instruct and "instruct" in gen_params:
                kwargs["instruct"] = instruct
            kwargs.update(temperature=self.temperature, chunk_size=self.chunk_size)
            self._apply_stability_params(generate, kwargs, seed)
            trimmer = LeadingSilenceTrimmer()
            resampler = StreamResampler(dst_sr)
            wsola = StreamingWsola(dst_sr, speed)
            loudness = StreamingLoudnessProcessor(dst_sr, volume_db=volume_db)
            if prof is not None and prof.prompt_cache is not None and "voice_clone_prompt" not in self.clone_stream_params:
                stream = self._stream_with_cached_encoder(generate, kwargs, prof.prompt_cache)
            else:
                stream = generate(**kwargs)
            last_sr = 24000
            for chunk, sr, _timing in stream:
                last_sr = int(sr)
                trimmed = trimmer.push(chunk, last_sr)
                if len(trimmed) == 0:
                    continue
                pcm = resampler.push(trimmed, last_sr)
                if pcm:
                    pcm = wsola.push(pcm)
                    if pcm:
                        out = loudness.process(pcm)
                        if out:
                            yield out
            rem_trim = trimmer.flush()
            if len(rem_trim):
                pcm = resampler.push(rem_trim, last_sr)
                if pcm:
                    pcm = wsola.push(pcm)
                    if pcm:
                        out = loudness.process(pcm)
                        if out:
                            yield out
            tail = resampler.flush()
            if tail:
                tail = wsola.push(tail)
                if tail:
                    out = loudness.process(tail)
                    if out:
                        yield out
            wsola_tail = wsola.flush()
            if wsola_tail:
                out = loudness.process(wsola_tail)
                if out:
                    yield out
        else:
            if prof is not None:
                self._apply_stability_params(self.clone_model.generate_voice_clone, kwargs, seed)
                wavs, sr = self.clone_model.generate_voice_clone(**kwargs)
            else:
                if instruct:
                    kwargs["instruct"] = instruct
                self._apply_stability_params(self.model.generate_custom_voice, kwargs, seed)
                wavs, sr = self.model.generate_custom_voice(**kwargs)
            pcm = to_pcm16_bytes(wavs[0], int(sr), dst_sr, is_first=True, speed=speed, volume_db=volume_db)
            step = max(2, dst_sr * 2 // 10)
            for i in range(0, len(pcm), step):
                yield pcm[i:i + step]

    def _stream_with_cached_encoder(self, generate, kwargs, prompt):
        # File-only backends may encode at generator creation or on first iteration.
        # Scope both to this stream, including when the consumer cancels mid-chunk.
        context = copy_context()
        context.run(self._legacy_prompt.set, prompt)
        stream = iter(context.run(generate, **kwargs))
        try:
            while (chunk := context.run(next, stream, None)) is not None:
                yield chunk
        finally:
            if hasattr(stream, "close"):
                context.run(stream.close)

    def stream_pcm(
        self, text: str, speaker_id: str, instruct: str, speed: float, dst_sr: int,
        out_q: "queue.Queue[bytes | Exception | None]", cancel_ev: threading.Event,
        volume_db: float = 0.0,
    ):
        t0 = time.perf_counter()
        first_ms = None
        total_bytes = 0
        try:
            with self.lock:
                if cancel_ev.is_set():
                    return
                for pcm in self.synthesize_stream(text, speaker_id, instruct, speed, dst_sr, volume_db=volume_db):
                    if cancel_ev.is_set():
                        break
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000
                    total_bytes += len(pcm)
                    out_q.put(pcm)
            if not total_bytes and not cancel_ev.is_set():
                raise RuntimeError("empty_tts_output")
            dur_ms = total_bytes / (dst_sr * 2) * 1000
            tot_ms = (time.perf_counter() - t0) * 1000
            print(f"[qwen-tts] spk={speaker_id} spd={speed:.2f} vol={volume_db:+.1f}dB first={first_ms or 0:.0f}ms total={tot_ms:.0f}ms audio={dur_ms:.0f}ms chars={len(text)}", flush=True)
        except Exception as e:
            print(f"[qwen-tts] synthesis error (spk={speaker_id}): {e}", flush=True)
            out_q.put(e)
        finally:
            out_q.put(None)


def make_handler(engine: QwenTtsEngine):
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
            gpu_name = None
            try:
                if torch is not None and torch.cuda.is_available():
                    gpu_name = str(torch.cuda.get_device_name(0)).strip() or None
            except Exception:
                gpu_name = None
            self._send_json(200, {
                "ok": True,
                "engine": engine.engine_type,
                "model": engine.model_name,
                "gpu": gpu_name,
                "volume_control": True,
                "clone_model": engine.clone_model_name if engine.clone_model is not None else None,
                "resampler": "scipy_polyphase" if _resample_poly is not None else "linear",
                "speakers": {
                    **(SPEAKERS if engine.model is not None else {}),
                    **{sid: BRAND_PRESETS[sid][1] for sid in engine.preset_profiles},
                },
                "brand_presets": sorted(engine.preset_profiles),
                "temperature": engine.temperature,
                "dtype": str(engine.dtype),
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
                pid = ""
                enrolled_epoch: int | None = None
                try:
                    pid = str(req.get("profile_id", "")).strip()
                    pcm_b64 = str(req.get("pcm16_base64", ""))
                    sr = int(req.get("sample_rate", 16000))
                    ref_text = str(req.get("ref_text", ""))
                    res = engine.enroll_clone(pid, base64.b64decode(pcm_b64), sr, ref_text)
                    if res.get("ok"):
                        enrolled_epoch = int(res["epoch"])
                    out_res = {k: v for k, v in res.items() if k != "epoch"}
                    self._send_json(200 if enrolled_epoch is not None else 409, out_res)
                except (BrokenPipeError, ConnectionResetError):
                    if enrolled_epoch is not None and pid:
                        engine.clear_clone(pid, expected_epoch=enrolled_epoch)
                except Exception as e:
                    try:
                        self._send_json(400, {"ok": False, "error": str(e)})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return

            if self.path == "/clone/clear":
                pid = str(req.get("profile_id", "")).strip()
                self._send_json(200, engine.clear_clone(pid))
                return

            text = str(req.get("text", "")).strip()
            rate = int(req.get("sample_rate", 48000))
            sid = str(req.get("speaker", "0"))
            instruct = str(req.get("instruct", "")).strip()
            speed = float(req.get("speed", 1.0))
            volume_db = max(-20.0, min(16.0, float(req.get("volume_db", 0.0))))
            if not text:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            q: "queue.Queue[bytes | Exception | None]" = queue.Queue()
            cancel_ev = threading.Event()
            threading.Thread(target=engine.stream_pcm, args=(text, sid, instruct, speed, rate, q, cancel_ev, volume_db), daemon=True).start()
            first_item = q.get()
            if first_item is None or isinstance(first_item, Exception):
                cancel_ev.set()
                self._send_json(500, {"ok": False, "error": str(first_item or "empty_tts_output")})
                return

            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(first_item):x}\r\n".encode() + first_item + b"\r\n")
                self.wfile.flush()
                while (chunk := q.get()) is not None:
                    if isinstance(chunk, Exception):
                        cancel_ev.set()
                        self.close_connection = True
                        return
                    if chunk:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                cancel_ev.set()

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", help="CustomVoice model id, or 'none' for Base only")
    ap.add_argument("--voices-dir", type=Path, default=DEFAULT_VOICES_DIR)
    ap.add_argument("--clone-model", default="auto", help="Model id for zero-shot voice cloning, 'auto' matches size of --model, 'none' disables")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6017)
    ap.add_argument("--chunk-size", type=int, default=os.environ.get("TTS_CHUNK_SIZE", "4"))
    ap.add_argument("--temperature", type=float, default=float(os.environ.get("TTS_TEMPERATURE", "0.55")))
    ap.add_argument("--seed", type=int, default=None, help="Fixed RNG seed override (default: deterministic per-speaker seed)")
    a = ap.parse_args()
    if a.chunk_size < 1:
        ap.error("--chunk-size must be positive")

    clone_model = a.clone_model
    if clone_model == "auto":
        clone_model = "Qwen/Qwen3-TTS-12Hz-1.7B-Base" if a.model.lower() == "none" or "1.7B" in a.model else "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    elif clone_model.lower() in ("none", "", "false", "0"):
        clone_model = None

    engine = QwenTtsEngine(a.model, clone_model, a.device, a.chunk_size, a.voices_dir,
                           temperature=a.temperature, seed=a.seed)
    print(f"qwen_tts ready on http://{a.host}:{a.port} engine={engine.engine_type} clone={clone_model} temp={engine.temperature}", flush=True)
    try:
        with ThreadingHTTPServer((a.host, a.port), make_handler(engine)) as server:
            server.serve_forever()
    finally:
        engine.clone_directory.cleanup()


if __name__ == "__main__":
    main()
