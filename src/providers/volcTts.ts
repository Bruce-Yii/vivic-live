import { canonicalVoiceId, isUnmappedLegacyVolcVoiceId, legacyVoiceId } from '../tools/voice.ts';
import { withIdleTimeout } from './llm.ts';

/**
 * Volcengine (豆包) Seed-TTS 3.0 HTTP JSONL streaming (default), with optional
 * explicit fallback to legacy 2.0/1.0 SSE only when configured. One request per
 * sentence; Node's fetch keeps the TLS connection alive so warm requests return
 * first audio in ~0.4 s (call warmTts() at session start).
 */
export const DEFAULT_VOLC_TTS_V3_URL = 'https://voice.cn-beijing.volces.com/api/v3/text-to-speech';
export const DEFAULT_VOLC_TTS_V3_MODEL = 'doubao-seed-tts-3.0';
export const LEGACY_VOLC_TTS_V2_URL = 'https://openspeech.bytedance.com/api/v3/tts/unidirectional/sse';
export const LEGACY_VOLC_TTS_V2_RESOURCE = 'seed-tts-2.0';

/** Domestic post-paid list prices (元 per 10,000 billing chars). */
export const VOLC_TTS_V3_YUAN_PER_10K = 1.5;
export const VOLC_TTS_V2_YUAN_PER_10K = 3;
export const VOLC_TTS_V1_YUAN_PER_10K = 5;
export const VOLC_ICL_V1_YUAN_PER_10K = 8;

export function volcTtsYuanPer10k(options: Pick<TtsOptions, 'url' | 'resourceId'>): number {
  if (!isLegacyVolcTts(options)) return VOLC_TTS_V3_YUAN_PER_10K;
  const id = options.resourceId.trim().toLowerCase();
  if (id.endsWith('-concurr')) return 0;
  if (id === 'seed-icl-1.0') return VOLC_ICL_V1_YUAN_PER_10K;
  if (id === 'seed-tts-1.0') return VOLC_TTS_V1_YUAN_PER_10K;
  return VOLC_TTS_V2_YUAN_PER_10K;
}

export interface TtsOptions {
  url: string;
  apiKey: string;
  /** Seed-TTS 3.0 model_id (default doubao-seed-tts-3.0), or legacy X-Api-Resource-Id (seed-tts-2.0 / seed-tts-1.0). */
  resourceId: string;
}

export interface TtsRequest {
  text: string;
  speaker: string;
  sampleRate: number;
  /** -50..100, 0 = normal (mapped to 0.5..2.0 speed on 3.0, or speech_rate on 2.0). */
  speechRate?: number;
  /** -50..100, 0 = normal (mapped to 0.5..2.0 volume on 3.0, or loudness_rate on 2.0). */
  loudnessRate?: number;
  signal?: AbortSignal;
}

export function isLegacyVolcResource(resourceId: string): boolean {
  return /^(?:seed-(?:tts|icl)-[12](?:\.|$|-)|volc\.(?:megatts|service_type)\.)/i.test(resourceId.trim());
}

export function isLegacyVolcUrl(url: string): boolean {
  return /\/tts\/unidirectional\/sse(?:$|\?)/i.test(url.trim());
}

export function isV3VolcUrl(url: string): boolean {
  return /\/text-to-speech(?:\/|$|\?)/i.test(url.trim());
}

export function isLegacyVolcTts(options: Pick<TtsOptions, 'url' | 'resourceId'>): boolean {
  return isLegacyVolcResource(options.resourceId) || isLegacyVolcUrl(options.url);
}

/**
 * Volcengine Seed-TTS 3.0 bills Han characters (Chinese / Japanese kanji) as 2
 * billing characters and all other code points (letters, kana, punctuation,
 * spaces, newlines, tags) as 1 billing character. Legacy 2.0 bills 1 per code point.
 */
export function volcTtsBillingChars(text: string, legacy = false): number {
  let n = 0;
  for (const ch of text) n += !legacy && /\p{Script=Han}/u.test(ch) ? 2 : 1;
  return n;
}

export function isValidVolcSpeaker(speaker: string): boolean {
  return speaker.length > 0 && speaker.length <= 128 && speaker !== '.' && speaker !== '..' && /^[A-Za-z0-9._-]+$/.test(speaker);
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function resolveV3ModelId(resourceId: string): string {
  const id = resourceId.trim();
  if (!id || /^seed-tts-3\.0$/i.test(id)) return DEFAULT_VOLC_TTS_V3_MODEL;
  return id;
}

function buildV3Url(baseUrl: string, speaker: string): string {
  if (!isValidVolcSpeaker(speaker)) throw new Error('tts_invalid_speaker: invalid Volcengine voice_id');
  const trimmed = baseUrl.trim();
  if (trimmed.includes('{voice_id}')) return trimmed.replaceAll('{voice_id}', encodeURIComponent(speaker));
  if (/\/streaming(?:$|\?)/.test(trimmed)) return trimmed;
  return `${trimmed.replace(/\/+$/, '')}/${encodeURIComponent(speaker)}/streaming`;
}

function v3VoiceSettings(req: TtsRequest): Record<string, number> | undefined {
  const settings: Record<string, number> = {};
  if (req.speechRate) settings.speed = +clamp(1 + req.speechRate / 100, 0.5, 2.0).toFixed(2);
  if (req.loudnessRate) settings.volume = +clamp(1 + req.loudnessRate / 100, 0.5, 2.0).toFixed(2);
  return Object.keys(settings).length ? settings : undefined;
}

export async function warmTts(options: TtsOptions, sessionSignal?: AbortSignal) {
  const target = options.url.includes('{voice_id}')
    ? options.url.slice(0, options.url.indexOf('{voice_id}')).replace(/\/+$/, '') || options.url
    : options.url;
  const timeout = AbortSignal.timeout(5000);
  const signal = sessionSignal ? AbortSignal.any([sessionSignal, timeout]) : timeout;
  try { await fetch(target, { method: 'HEAD', signal }).then(r => r.body?.cancel()); } catch { /* best effort */ }
}

async function* synthesizeLegacyV2(options: TtsOptions, req: TtsRequest): AsyncGenerator<Buffer> {
  const speaker = legacyVoiceId(req.speaker);
  const response = await fetch(options.url, {
    method: 'POST',
    signal: req.signal,
    headers: { 'Content-Type': 'application/json', 'X-Api-Key': options.apiKey, 'X-Api-Resource-Id': options.resourceId },
    body: JSON.stringify({
      req_params: {
        text: req.text,
        speaker,
        audio_params: {
          format: 'pcm',
          sample_rate: req.sampleRate,
          ...(req.speechRate ? { speech_rate: req.speechRate } : {}),
          ...(req.loudnessRate ? { loudness_rate: req.loudnessRate } : {}),
        },
      },
    }),
  });
  if (!response.ok || !response.body) {
    const body = await response.text().catch(() => '');
    throw new Error(`tts_http_${response.status}: ${body.slice(0, 200)}`);
  }
  const decoder = new TextDecoder();
  let buffer = '';
  let carry: Buffer | null = null; // keep PCM aligned to 2-byte samples
  for await (const chunk of withIdleTimeout(response.body, 10_000, req.signal)) {
    buffer += decoder.decode(chunk, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop()!;
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (!data) continue;
      const event = JSON.parse(data);
      if (event.code === 20000000) return;
      if (event.code && event.code !== 0) throw new Error(`tts_error_${event.code}: ${String(event.message).slice(0, 200)}`);
      if (!event.data) continue;
      let pcm: Buffer = Buffer.from(event.data, 'base64');
      if (carry) { pcm = Buffer.concat([carry, pcm]); carry = null; }
      if (pcm.length % 2) { carry = pcm.subarray(pcm.length - 1); pcm = pcm.subarray(0, pcm.length - 1); }
      if (pcm.length) yield pcm;
    }
  }
}

/** Yields raw PCM16 mono chunks at the requested sample rate. */
export async function* synthesize(options: TtsOptions, req: TtsRequest): AsyncGenerator<Buffer> {
  if (isLegacyVolcTts(options)) {
    yield* synthesizeLegacyV2(options, req);
    return;
  }
  if (isUnmappedLegacyVolcVoiceId(req.speaker)) {
    throw new Error(`tts_unsupported_legacy_speaker: ${req.speaker} is a legacy 1.0/2.0 voice without a verified 3.0 mapping`);
  }
  const speaker = canonicalVoiceId(req.speaker);
  const url = buildV3Url(options.url, speaker);
  const voiceSettings = v3VoiceSettings(req);
  const response = await fetch(url, {
    method: 'POST',
    signal: req.signal,
    headers: { 'Content-Type': 'application/json', 'X-Api-Key': options.apiKey },
    body: JSON.stringify({
      text: req.text,
      model_id: resolveV3ModelId(options.resourceId),
      output_format: { format: 'pcm', sample_rate: req.sampleRate },
      ...(voiceSettings ? { voice_settings: voiceSettings } : {}),
      enable_subtitle: false,
    }),
  });
  if (!response.ok || !response.body) {
    const body = await response.text().catch(() => '');
    throw new Error(`tts_http_${response.status}: ${body.slice(0, 200)}`);
  }
  const decoder = new TextDecoder();
  let buffer = '';
  let carry: Buffer | null = null; // keep PCM aligned to 2-byte samples
  let sawFinal = false;
  const decodeLine = (rawLine: string): { done?: boolean; pcm?: Buffer } => {
    const trimmed = rawLine.trim();
    if (!trimmed) return {};
    const event = JSON.parse(trimmed);
    if (event.event === 'error') {
      const code = event.error?.code ?? 'unknown';
      const message = event.error?.message ?? event.message ?? '';
      throw new Error(`tts_error_${code}: ${String(message).slice(0, 200)}`);
    }
    if (event.event === 'final') {
      if (event.is_final === false) throw new Error('tts_error_final: unexpected non-final event');
      if (event.reason && event.reason !== 'TTS_STREAM_FINAL_REASON_CLOSED') {
        throw new Error(`tts_error_final: ${String(event.reason).slice(0, 200)}`);
      }
      if (carry) throw new Error('tts_unaligned_pcm: trailing odd PCM byte');
      sawFinal = true;
      return { done: true };
    }
    if (event.event !== 'audio' || typeof event.audio !== 'string' || !event.audio) return {};
    let pcm: Buffer = Buffer.from(event.audio, 'base64');
    if (carry) { pcm = Buffer.concat([carry, pcm]); carry = null; }
    if (pcm.length % 2) { carry = pcm.subarray(pcm.length - 1); pcm = pcm.subarray(0, pcm.length - 1); }
    return pcm.length ? { pcm } : {};
  };
  for await (const chunk of withIdleTimeout(response.body, 10_000, req.signal)) {
    buffer += decoder.decode(chunk, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop()!;
    for (const line of lines) {
      const result = decodeLine(line);
      if (result.pcm) yield result.pcm;
      if (result.done) return;
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) {
    const result = decodeLine(buffer);
    if (result.pcm) yield result.pcm;
    if (result.done) return;
  }
  if (!sawFinal) throw new Error('tts_incomplete_stream: stream ended before final event');
  if (carry) throw new Error('tts_unaligned_pcm: trailing odd PCM byte');
}
