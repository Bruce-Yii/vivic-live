/**
 * Fully local speech providers (see local/asr_server.py and local/qwen_tts_server.py):
 * the same surfaces as the Volcengine adapters, talking to services on this machine.
 */
import { EventEmitter } from 'node:events';
import { WebSocket } from 'ws';
import { withIdleTimeout } from './llm.ts';
import type { AsrUtterance } from './volcAsr.ts';
import type { TtsRequest } from './volcTts.ts';

export class LocalStreamingAsr extends EventEmitter {
  audioMs = 0;
  private readonly url: string;
  private ws?: WebSocket;
  private closed = false;
  private pending: Buffer[] = [];
  private pendingControls: string[] = [];

  private readonly mayForward?: () => boolean;
  constructor(url: string, mayForward?: () => boolean) { super(); this.mayForward = mayForward; this.url = url; }

  get isClosed() { return this.closed; }

  sendControl(payload: Record<string, unknown>) {
    if (this.closed) return;
    const raw = JSON.stringify(payload);
    if (this.ws?.readyState === WebSocket.OPEN) {
      try { this.ws.send(raw); } catch { /* ignore */ }
    } else {
      if (this.pendingControls.length >= 16) this.pendingControls.shift();
      this.pendingControls.push(raw);
    }
  }

  start() {
    const ws = new WebSocket(this.url, { perMessageDeflate: false });
    this.ws = ws;
    const timer = setTimeout(() => this.fail(new Error('local_asr_connect_timeout')), 5000);
    ws.on('open', () => {
      clearTimeout(timer);
      for (const ctrl of this.pendingControls) {
        if (this.closed) break;
        ws.send(ctrl);
      }
      this.pendingControls = [];
      for (const b of this.pending) {
        if (this.closed || this.mayForward?.() === false) break;
        ws.send(b);
      }
      this.pending = [];
    });
    ws.on('message', (raw, isBinary) => {
      if (isBinary) return;
      let m: any;
      try { m = JSON.parse(raw.toString()); } catch { return; }
      if (typeof m?.event === 'string') {
        this.emit('control', m);
        return;
      }
      if (typeof m?.text !== 'string') return;
      this.emit('utterance', {
        key: String(m.key ?? '0'),
        text: m.text,
        definite: !!m.definite,
        startMs: Number(m.start_ms ?? 0),
        endMs: Number(m.end_ms ?? 0),
        ...(typeof m.speaker_id === 'string' && m.speaker_id ? { speakerId: m.speaker_id } : {}),
        ...(typeof m.speaker_label === 'string' && m.speaker_label ? { speakerLabel: m.speaker_label } : {}),
        ...(typeof m.speaker_sim === 'number' && Number.isFinite(m.speaker_sim) ? { speakerSim: m.speaker_sim } : {}),
        ...(typeof m.is_primary === 'boolean' ? { isPrimary: m.is_primary } : {}),
        ...(typeof m.audio_ms === 'number' && Number.isFinite(m.audio_ms) ? { audioMs: m.audio_ms } : {}),
      } satisfies AsrUtterance);
    });
    ws.on('error', err => this.fail(err));
    ws.on('close', () => { clearTimeout(timer); if (!this.closed) { this.closed = true; this.emit('close'); } });
  }

  push(pcm: Buffer) {
    if (this.closed) return;
    if (this.mayForward?.() === false) return;
    this.audioMs += pcm.length / 32;
    if (this.ws?.readyState === WebSocket.OPEN) { if (this.ws.bufferedAmount < 512_000) this.ws.send(pcm); }
    else if (this.pending.length < 150) this.pending.push(pcm); // ~3 s before the socket opens
  }

  finish() { if (this.ws?.readyState === WebSocket.OPEN) this.ws.send('EOS'); }

  close() {
    if (this.closed) return;
    this.closed = true;
    try { this.ws?.terminate(); } catch { /* ignore */ }
    this.emit('close');
  }

  private fail(err: Error) {
    if (this.closed) return;
    this.emit('error', err);
    this.close();
  }
}

export interface LocalTtsRequest extends TtsRequest {
  instruct?: string;
  volumeDb?: number;
  sessionId?: string;
  priority?: 'live' | 'background';
}

export interface LocalTtsHealth {
  engine?: string;
  model?: string;
  gpu?: string;
  volumeControl?: boolean;
  speakers?: Record<string, string>;
}

const probedLocalTts = new Map<string, LocalTtsHealth>();

function normBase(url: string): string {
  return url.replace(/\/+$/, '');
}

export function getProbedLocalTtsHealth(url: string): LocalTtsHealth | undefined {
  return probedLocalTts.get(normBase(url));
}

export function setProbedLocalTtsHealth(url: string, info: LocalTtsHealth | null) {
  const key = normBase(url);
  if (info) probedLocalTts.set(key, info);
  else probedLocalTts.delete(key);
}

/** Query GET /health on the local TTS server to discover its real engine, model, GPU, and volume capability. */
export async function probeLocalTtsHealth(url: string, offline = false): Promise<LocalTtsHealth | null> {
  const key = normBase(url);
  try {
    const res = await fetch(`${key}/health`, {
      method: 'GET',
      redirect: offline ? 'error' : 'follow',
      signal: AbortSignal.timeout(1500),
    });
    if (!res.ok) return null;
    const raw = await res.json() as Record<string, unknown>;
    const rawSpeakers = raw.speakers && typeof raw.speakers === 'object' && !Array.isArray(raw.speakers)
      ? Object.fromEntries(
        Object.entries(raw.speakers as Record<string, unknown>)
          .filter(([k, v]) => /^\d+$/.test(k) && typeof v === 'string' && v.trim())
          .map(([k, v]) => [k, String(v).trim()]),
      )
      : undefined;
    const info: LocalTtsHealth = {
      engine: typeof raw.engine === 'string' && raw.engine.trim() ? raw.engine.trim() : undefined,
      model: typeof raw.model === 'string' && raw.model.trim() ? raw.model.trim() : undefined,
      gpu: typeof raw.gpu === 'string' && raw.gpu.trim() ? raw.gpu.trim() : undefined,
      volumeControl: typeof raw.volume_control === 'boolean' ? raw.volume_control : undefined,
      ...(rawSpeakers && Object.keys(rawSpeakers).length ? { speakers: rawSpeakers } : {}),
    };
    probedLocalTts.set(key, info);
    return info;
  } catch {
    return null;
  }
}

const VALID_LOCAL_SPEAKER = /^(?:\d+|clone:[A-Za-z0-9_-]{1,64})$/;

/** Raw PCM16 at req.sampleRate, streamed by the local TTS server. */
export async function* synthesizeLocal(opts: { url: string; defaultSpeaker: string; offline?: boolean }, req: LocalTtsRequest): AsyncGenerator<Buffer> {
  const speaker = VALID_LOCAL_SPEAKER.test(req.speaker) ? req.speaker : opts.defaultSpeaker;
  // speechRate is Volcengine's -50..100 scale; map it to a 0.5x..2.0x speed factor
  const speed = Math.max(.5, Math.min(2.0, 1 + (req.speechRate ?? 0) / 100));
  const payload: Record<string, unknown> = { text: req.text, sample_rate: req.sampleRate, speaker, speed };
  if (typeof req.volumeDb === 'number' && Number.isFinite(req.volumeDb) && Math.abs(req.volumeDb) >= 0.05) {
    payload.volume_db = Math.max(-20, Math.min(16, req.volumeDb));
  }
  if (req.instruct) payload.instruct = req.instruct;
  if (req.sessionId) payload.session_id = req.sessionId;
  if (req.priority === 'background') payload.priority = 'background';
  const response = await fetch(opts.url.replace(/\/+$/, '') + '/tts', {
    method: 'POST', redirect: opts.offline ? 'error' : 'follow', signal: req.signal, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (response.status === 409) throw new Error('busy_with_live');
  if (!response.ok || !response.body) throw new Error(`local_tts_http_${response.status}`);
  let carry: Buffer | null = null;
  for await (const chunk of withIdleTimeout(response.body, 15_000, req.signal)) {
    let pcm = Buffer.from(chunk);
    if (carry) { pcm = Buffer.concat([carry, pcm]); carry = null; }
    if (pcm.length % 2) { carry = pcm.subarray(pcm.length - 1); pcm = pcm.subarray(0, pcm.length - 1); }
    if (pcm.length) yield pcm;
  }
}

export async function enrollLocalVoiceClone(
  baseUrl: string,
  params: { profileId: string; pcm16: Buffer; sampleRate: number; refText: string; signal?: AbortSignal },
): Promise<{ ok: boolean; durationMs?: number }> {
  const res = await fetch(baseUrl.replace(/\/+$/, '') + '/clone/enroll', {
    method: 'POST', redirect: 'error',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      profile_id: params.profileId,
      pcm16_base64: params.pcm16.toString('base64'),
      sample_rate: params.sampleRate,
      ref_text: params.refText,
    }),
    signal: params.signal ? AbortSignal.any([params.signal, AbortSignal.timeout(12_000)]) : AbortSignal.timeout(12_000),
  });
  if (!res.ok) return { ok: false };
  const body = await res.json() as { ok?: boolean; duration_ms?: number };
  return { ok: !!body?.ok, durationMs: body?.duration_ms };
}

export async function clearLocalVoiceClone(baseUrl: string, profileId: string): Promise<void> {
  try {
    await fetch(baseUrl.replace(/\/+$/, '') + '/clone/clear', {
      method: 'POST', redirect: 'error',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_id: profileId }),
      signal: AbortSignal.timeout(3_000),
    });
  } catch { /* ignore on teardown */ }
}

/** Pull local TTS weights back into physical RAM during session preheat to avoid swap-in stalls. */
export async function warmupLocalTts(baseUrl: string, signal?: AbortSignal): Promise<void> {
  try {
    await fetch(baseUrl.replace(/\/+$/, '') + '/warmup', {
      method: 'POST', redirect: 'error',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
      signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(8_000)]) : AbortSignal.timeout(8_000),
    });
  } catch { /* best effort */ }
}

/** Wrap mono 16-bit PCM into an in-memory standard RIFF/WAVE base64 string for instant browser <audio> playback. */
export function pcm16ToWavBase64(pcm16: Buffer, sampleRate = 16000): string {
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + pcm16.length, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(pcm16.length, 40);
  return Buffer.concat([header, pcm16]).toString('base64');
}
