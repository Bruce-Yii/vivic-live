/**
 * DeepSeek TTS (POST /v1/tools/tts, streamed response body). Native output is
 * 24 kHz PCM16 mono; we resample to the session's output rate.
 * Voices: stella (女) / tide (男). No speech-rate control.
 */
import { withIdleTimeout } from './llm.ts';
import type { TtsRequest } from './volcTts.ts';

export const DEEPSEEK_VOICES = ['stella', 'tide'];
const SRC_RATE = 24000;

/** Streaming linear resampler for PCM16 mono. */
export function createResampler(from: number, to: number) {
  if (from === to) return (pcm: Buffer) => pcm;
  const step = from / to;
  let pos = 0;           // fractional read position relative to `prev` start
  let prev = 0;          // last sample of the previous chunk
  return (pcm: Buffer) => {
    const n = pcm.length >> 1;
    const at = (i: number) => (i < 0 ? prev : pcm.readInt16LE(i * 2));
    const out: number[] = [];
    // Positions are measured with index -1 = prev.
    while (pos < n - 1 + 1e-9) {
      const i = Math.floor(pos), f = pos - i;
      const a = at(i - 1), b = at(i);
      out.push(Math.round(a + (b - a) * f));
      pos += step;
    }
    if (n) prev = pcm.readInt16LE((n - 1) * 2);
    pos -= n;
    const buf = Buffer.alloc(out.length * 2);
    out.forEach((v, k) => buf.writeInt16LE(Math.max(-32768, Math.min(32767, v)), k * 2));
    return buf;
  };
}

export async function* synthesizeDeepSeek(opts: { apiKey: string; baseUrl?: string }, req: TtsRequest): AsyncGenerator<Buffer> {
  const response = await fetch(`${opts.baseUrl ?? 'https://api.deepseek.com'}/v1/tools/tts`, {
    method: 'POST', signal: req.signal,
    headers: { Authorization: 'Bearer ' + opts.apiKey, 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: req.text, voice_id: DEEPSEEK_VOICES.includes(req.speaker) ? req.speaker : 'stella', format: 'pcm' }),
  });
  if (!response.ok || !response.body) {
    const body = await response.text().catch(() => '');
    throw new Error(`deepseek_tts_http_${response.status}: ${body.slice(0, 200)}`);
  }
  const resample = createResampler(SRC_RATE, req.sampleRate);
  let carry: Buffer | null = null;
  for await (const chunk of withIdleTimeout(response.body, 10_000, req.signal)) {
    let pcm = Buffer.from(chunk);
    if (carry) { pcm = Buffer.concat([carry, pcm]); carry = null; }
    if (pcm.length % 2) { carry = pcm.subarray(pcm.length - 1); pcm = pcm.subarray(0, pcm.length - 1); }
    if (pcm.length) { const out = resample(pcm); if (out.length) yield out; }
  }
}

/** DeepSeek bills Chinese characters as 2 and everything else as 1. */
export function deepseekBillingChars(text: string) {
  let n = 0;
  for (const ch of text) n += /[㐀-鿿豈-﫿　-〿＀-￯]/.test(ch) ? 2 : 1;
  return n;
}
