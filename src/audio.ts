/** PCM16 helpers and a debounced energy VAD (from vivic-team fullDuplex.ts). */
export function rms(pcm: Buffer) {
  const n = pcm.length >> 1;
  if (!n) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const s = pcm.readInt16LE(i * 2) / 32768;
    sum += s * s;
  }
  return Math.sqrt(sum / n);
}

export interface VadConfig { threshold: number; onsetMs: number; hangoverMs: number }

export function createVad({ threshold, onsetMs, hangoverMs }: VadConfig) {
  let speaking = false, voicedMs = 0, silentMs = 0;
  return {
    get speaking() { return speaking; },
    step(level: number, ms: number): 'none' | 'start' | 'end' {
      const above = level > threshold;
      if (!speaking) {
        voicedMs = above ? voicedMs + ms : 0;
        if (voicedMs >= onsetMs) { speaking = true; voicedMs = 0; silentMs = 0; return 'start'; }
        return 'none';
      }
      silentMs = above ? 0 : silentMs + ms;
      if (silentMs >= hangoverMs) { speaking = false; voicedMs = 0; silentMs = 0; return 'end'; }
      return 'none';
    },
  };
}

export interface UtteranceAcousticSnapshot {
  floor: number;
  peakRms: number;
  peakSnrDb: number;
  voicedMs: number;
  strongVoicedMs: number;
  totalMs: number;
}

/**
 * Lightweight adaptive noise-floor and relative SNR tracker (zero deps, O(1) memory).
 * Adapts slowly upward only on quiet-envelope frames (<2.2x floor) and freezes upward
 * adaptation while assistant audio is audible so speaker echo never inflates the floor.
 */
export function createNoiseFloorTracker(initialFloor = 0.008) {
  let floor = Math.max(0.002, Math.min(0.04, initialFloor));
  let peakRms = 0;
  let peakSnrDb = 0;
  let voicedMs = 0;
  let strongVoicedMs = 0;
  let totalMs = 0;

  return {
    get floor() { return floor; },
    step(energy: number, ms: number, opts?: { adapt?: boolean; countSpeech?: boolean }) {
      const safeEnergy = Number.isFinite(energy) && energy > 0 ? energy : 0;
      const safeMs = Number.isFinite(ms) && ms > 0 ? ms : 0;
      const snrDb = 20 * Math.log10((safeEnergy + 1e-6) / (floor + 1e-6));
      totalMs += safeMs;
      if (opts?.countSpeech !== false) {
        if (safeEnergy > peakRms) peakRms = safeEnergy;
        if (snrDb > peakSnrDb) peakSnrDb = snrDb;
        if (snrDb >= 6.0 && safeEnergy >= Math.max(0.014, floor * 2.0)) voicedMs += safeMs;
        if (snrDb >= 9.0 && safeEnergy >= Math.max(0.022, floor * 2.8)) strongVoicedMs += safeMs;
      }

      if (opts?.adapt !== false && safeEnergy > 0) {
        if (safeEnergy < floor) {
          floor = floor * 0.92 + safeEnergy * 0.08;
        } else if (safeEnergy < floor * 2.2) {
          floor = floor * 0.988 + safeEnergy * 0.012;
        }
        floor = Math.max(0.002, Math.min(0.04, floor));
      }
      return { floor, snrDb };
    },
    snapshot(): UtteranceAcousticSnapshot {
      return { floor, peakRms, peakSnrDb, voicedMs, strongVoicedMs, totalMs };
    },
    resetUtterance() {
      peakRms = 0;
      peakSnrDb = 0;
      voicedMs = 0;
      strongVoicedMs = 0;
      totalMs = 0;
    },
  };
}
