/**
 * DeepSeek ASR adapter with the same surface as VolcStreamingAsr.
 * DeepSeek's ASR is file-based (no streaming), so we segment the mic stream
 * with an energy VAD and POST each utterance as a WAV:
 *   - while the user is still talking, an interim snapshot is recognised every
 *     ~interimMs (one request in flight at a time) -> definite:false partials,
 *     which keep barge-in / backchannel decisions working;
 *   - after endWindowMs of silence the whole utterance is recognised -> definite:true.
 * Expect ~0.7-0.9 s extra latency on the final versus Volcengine streaming.
 */
import { EventEmitter } from 'node:events';
import { createVad, rms } from '../audio.ts';
import type { AsrUtterance } from './volcAsr.ts';

export interface DeepSeekAsrOptions {
  apiKey: string;
  baseUrl?: string;
  endWindowMs: number;
  interimMs?: number;
  threshold?: number;
}

const RATE = 16000;
const BYTES_PER_MS = RATE * 2 / 1000;
const PREROLL_MS = 300;
const MAX_UTTERANCE_MS = 110_000; // API limit is 120 s

export function wavFromPcm(pcm: Buffer, rate = RATE) {
  const h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + pcm.length, 4); h.write('WAVE', 8); h.write('fmt ', 12);
  h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22); h.writeUInt32LE(rate, 24);
  h.writeUInt32LE(rate * 2, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34); h.write('data', 36); h.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([h, pcm]);
}

export class DeepSeekChunkedAsr extends EventEmitter {
  audioMs = 0; // billed audio (interim snapshots included)
  /** Interim snapshots are billed too; the session only needs them while the assistant is replying (barge-in). */
  partialsWanted: () => boolean = () => true;
  private readonly options: DeepSeekAsrOptions;
  private closed = false;
  private vad;
  private streamMs = 0;
  private preroll: Buffer[] = [];
  private prerollBytes = 0;
  private utter: Buffer[] | null = null;
  private utterBytes = 0;
  private utterStart = 0;
  private lastInterimAt = 0;
  private interimBusy = false;
  private finalSeq = 0; // interim results older than the latest final are dropped
  private pendingFinals = new Set<Promise<void>>();
  private controller = new AbortController();

  private readonly mayForward?: () => boolean;
  constructor(options: DeepSeekAsrOptions, mayForward?: () => boolean) {
    super(); this.mayForward = mayForward;
    this.options = options;
    // A little more sensitive than the session's barge-in VAD so ASR never starts later than it.
    this.vad = createVad({ threshold: options.threshold ?? 0.015, onsetMs: 100, hangoverMs: options.endWindowMs });
  }

  get isClosed() { return this.closed; }

  start() { /* stateless HTTP: nothing to open */ }

  push(pcm: Buffer) {
    if (this.closed) return;
    const ms = pcm.length / BYTES_PER_MS;
    this.streamMs += ms;
    const edge = this.vad.step(rms(pcm), ms);
    if (!this.utter) {
      this.preroll.push(pcm); this.prerollBytes += pcm.length;
      while (this.prerollBytes > PREROLL_MS * BYTES_PER_MS && this.preroll.length > 1) this.prerollBytes -= this.preroll.shift()!.length;
      if (edge === 'start') {
        this.utter = this.preroll; this.utterBytes = this.prerollBytes;
        this.utterStart = Math.max(0, Math.round(this.streamMs - this.prerollBytes / BYTES_PER_MS));
        this.preroll = []; this.prerollBytes = 0;
        this.lastInterimAt = this.streamMs;
      }
      return;
    }
    this.utter.push(pcm); this.utterBytes += pcm.length;
    if (edge === 'end' || this.utterBytes / BYTES_PER_MS > MAX_UTTERANCE_MS) return this.endUtterance();
    if (this.streamMs - this.lastInterimAt >= (this.options.interimMs ?? 700) && !this.interimBusy && this.partialsWanted()) {
      this.lastInterimAt = this.streamMs;
      void this.interim();
    }
  }

  /** Client signalled end of input: flush whatever is buffered as a final utterance. */
  async finish() {
    if (this.utter) this.endUtterance();
    await Promise.all(this.pendingFinals);
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.controller.abort();
    this.emit('close');
  }

  private async interim() {
    if (!this.utter) return;
    this.interimBusy = true;
    const seq = this.finalSeq, key = String(this.utterStart), start = this.utterStart;
    const pcm = Buffer.concat(this.utter);
    try {
      const text = await this.recognise(pcm);
      if (text && seq === this.finalSeq && !this.closed) this.emit('utterance', { key, text, definite: false, startMs: start, endMs: start + pcm.length / BYTES_PER_MS } satisfies AsrUtterance);
    } catch (err) {
      if (!this.closed) this.emit('error', err as Error);
    } finally { this.interimBusy = false; }
  }

  private endUtterance() {
    const pcm = Buffer.concat(this.utter!);
    const start = this.utterStart;
    this.utter = null; this.utterBytes = 0;
    this.finalSeq++;
    const final = this.recognise(pcm).then(text => {
      if (this.closed) return;
      // An empty final still closes the utterance so a pending partial does not linger.
      this.emit('utterance', { key: String(start), text, definite: true, startMs: start, endMs: start + pcm.length / BYTES_PER_MS } satisfies AsrUtterance);
    }, err => { if (!this.closed) this.emit('error', err as Error); });
    this.pendingFinals.add(final);
    void final.finally(() => this.pendingFinals.delete(final));
  }

  private async recognise(pcm: Buffer): Promise<string> {
    if (this.mayForward?.() === false || pcm.length < 0.25 * 1000 * BYTES_PER_MS) return '';
    this.audioMs += Math.ceil(pcm.length / BYTES_PER_MS / 1000) * 1000; // billed per started second
    this.emit('meter');
    if (this.closed) return '';
    const form = new FormData();
    form.append('file', new Blob([new Uint8Array(wavFromPcm(pcm))], { type: 'audio/wav' }), 'speech.wav');
    const signal = AbortSignal.any([this.controller.signal, AbortSignal.timeout(15_000)]);
    const r = await fetch(`${this.options.baseUrl ?? 'https://api.deepseek.com'}/v1/tools/asr`, {
      method: 'POST', headers: { Authorization: 'Bearer ' + this.options.apiKey }, body: form, signal,
    });
    if (!r.ok) throw new Error(`deepseek_asr_http_${r.status}: ${(await r.text().catch(() => '')).slice(0, 200)}`);
    const j: any = await r.json();
    return String(j?.text ?? '').trim();
  }
}
