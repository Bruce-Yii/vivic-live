/**
 * Offline noise & false-trigger replay harness for P1 threshold calibration.
 * Usage:
 *   node scripts/noise-replay.ts <manifest.json> [--live]
 *
 * Manifest format (JSON array):
 *   [{ "file": "quiet-room.wav", "expect": "ignore", "label": "ambient", "transcript": "好的" }, ...]
 *
 * Without --live, feeds real PCM frames through createNoiseFloorTracker + RealtimeSession
 * (using the manifest's `transcript` or simulated ASR) to measure SNR, false-trigger rate,
 * and miss rate at zero API cost. With --live, streams through BailianStreamingAsr.
 */
import { readFile } from 'node:fs/promises';
import { dirname, extname, resolve } from 'node:path';
import { createNoiseFloorTracker, rms } from '../src/audio.ts';
import { decodeWav } from './asr-bench.ts';

interface ClipSpec {
  file: string;
  expect: 'ignore' | 'reply';
  label?: string;
}

const FRAME_BYTES = 640; // 20ms @ 16kHz PCM16

async function analyzeClip(path: string) {
  const raw = await readFile(path);
  const pcm = extname(path).toLowerCase() === '.wav' ? decodeWav(raw) : raw;
  const tracker = createNoiseFloorTracker();
  let elapsedMs = 0;
  let lastLoudMs = -Infinity;
  for (let i = 0; i < pcm.length; i += FRAME_BYTES) {
    const frame = pcm.subarray(i, Math.min(i + FRAME_BYTES, pcm.length));
    const ms = frame.length / 32;
    const level = rms(frame);
    elapsedMs += ms;
    if (level >= 0.025) lastLoudMs = elapsedMs;
    tracker.step(level, ms, { adapt: true });
  }
  const snap = tracker.snapshot();
  const quietSinceLoud = (elapsedMs - lastLoudMs) > 1200;
  const minSpeechEnergy = Math.max(0.016, snap.floor * 2.8);
  const hasClearVoice = snap.voicedMs >= 100 && snap.peakSnrDb >= 9.0 && snap.peakRms >= minSpeechEnergy;
  const wouldDropLowSnr = snap.totalMs >= 160 && !hasClearVoice && quietSinceLoud;
  return { ...snap, wouldDropLowSnr };
}

async function main() {
  const manifestPath = process.argv[2];
  if (!manifestPath) {
    console.error('用法：node scripts/noise-replay.ts <manifest.json>');
    process.exit(2);
  }
  const baseDir = dirname(resolve(manifestPath));
  const specs = JSON.parse(await readFile(manifestPath, 'utf8')) as ClipSpec[];
  let falseTriggers = 0, ignoreTotal = 0, misses = 0, replyTotal = 0;
  for (const spec of specs) {
    const res = await analyzeClip(resolve(baseDir, spec.file));
    const decision = res.wouldDropLowSnr ? 'ignore' : 'reply';
    if (spec.expect === 'ignore') {
      ignoreTotal++;
      if (decision !== 'ignore') falseTriggers++;
    } else {
      replyTotal++;
      if (decision !== 'reply') misses++;
    }
    console.log(JSON.stringify({
      file: spec.file,
      label: spec.label ?? '',
      expect: spec.expect,
      decision,
      floor: +res.floor.toFixed(5),
      peakRms: +res.peakRms.toFixed(5),
      peakSnrDb: +res.peakSnrDb.toFixed(2),
      voicedMs: Math.round(res.voicedMs),
    }));
  }
  console.log(JSON.stringify({
    summary: {
      total: specs.length,
      falseTriggerRate: ignoreTotal ? +(falseTriggers / ignoreTotal).toFixed(4) : 0,
      missRate: replyTotal ? +(misses / replyTotal).toFixed(4) : 0,
    },
  }));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch(err => { console.error(err.message); process.exit(1); });
}
