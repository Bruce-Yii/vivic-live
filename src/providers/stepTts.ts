/** StepAudio 3. One request per socket, one unclaimed socket per session. */
import WebSocket from 'ws';
import { createResampler } from './deepseekTts.ts';
import type { TtsRequest } from './volcTts.ts';

type Options = { url: string; apiKey: string; defaultSpeaker: string };
export interface StepTiming {
  warm?: boolean;
  readyMs?: number;
  waitMs?: number;
  afterTextMs?: number;
  maxGapMs?: number;
  endWaitMs?: number;
  endedBy?: string;
}

const WARM_MS = 35_000;
const IDLE_MS = 6000;

function connect(opts: Options, timing: StepTiming) {
  const born = performance.now();
  const ws = new WebSocket(opts.url, {
    headers: { Authorization: 'Bearer ' + opts.apiKey }, handshakeTimeout: 4000, perMessageDeflate: false,
  });
  const queue: Buffer[] = [];
  let sessionId: string | undefined, sentenceId: string | undefined;
  let ready = false, closed = false, complete = false, finished = false;
  let exactBoundaries = true;
  let sent: number | undefined, last: number | undefined, submitted: string | undefined;
  let accounted = '';
  let wake: (() => void) | undefined;
  const expiry = setTimeout(() => close('expired'), WARM_MS);
  expiry.unref();

  function close(reason: string) {
    if (closed) return;
    closed = true;
    clearTimeout(expiry);
    if (last !== undefined) timing.endWaitMs = Math.round(performance.now() - last);
    timing.endedBy = reason;
    wake?.();
    ws.terminate();
  }
  function send(type: string, data = {}) {
    ws.send(JSON.stringify({ type, data: { session_id: sessionId, ...data } }));
  }
  ws.on('error', () => close('socket_error'));
  ws.on('close', () => close('closed'));
  ws.on('message', raw => {
    if (closed) return;
    try {
      const { type, data } = JSON.parse(raw.toString());
      if (type?.includes('error')) return close('provider_error');
      if (type === 'tts.connection.done') {
        if (sessionId || !data?.session_id) return close('invalid_session');
        sessionId = data.session_id;
        send('tts.create', { voice_id: opts.defaultSpeaker, response_format: 'pcm', sample_rate: 24000 });
      } else if (type === 'tts.response.created' && sessionId) {
        ready = true;
        timing.readyMs = Math.round(performance.now() - born);
        wake?.();
      } else if (sent !== undefined) {
        if (type === 'tts.response.sentence.start') {
          if (sentenceId || data.session_id !== sessionId || !data.request_id) exactBoundaries = false;
          sentenceId = data.session_id === sessionId ? data.request_id : undefined;
          finished = false;
        } else if (type === 'tts.response.audio.delta') {
          if (data.session_id && data.session_id !== sessionId) return close('invalid_session');
          finished = data.status === 'finished' && data.session_id === sessionId &&
            (!data.request_id || data.request_id === sentenceId);
          const pcm = Buffer.from(data.audio ?? '', 'base64');
          if (!pcm.length) return;
          const now = performance.now();
          if (last === undefined) timing.afterTextMs = Math.round(now - sent);
          else timing.maxGapMs = Math.max(timing.maxGapMs ?? 0, Math.round(now - last));
          last = now;
          queue.push(pcm);
          wake?.();
        } else if (type === 'tts.response.sentence.end') {
          // The provider can split a request. If any boundary is ambiguous,
          // rely on audio.done, never on a silence timer or a short packet.
          if (sentenceId && sentenceId === data.request_id && data.session_id === sessionId && typeof data.text === 'string') {
            accounted += data.text;
            if (exactBoundaries && finished && last !== undefined && accounted === submitted) {
              complete = true;
              close('sentence');
            }
          } else exactBoundaries = false;
          sentenceId = undefined;
        } else if (type === 'tts.response.audio.done') {
          complete = true;
          close('done');
        }
      }
    } catch { close('invalid_message'); }
  });

  async function wait() {
    if (closed) throw new Error('step_tts_' + timing.endedBy);
    const timer = setTimeout(() => close('timeout'), IDLE_MS);
    try { await new Promise<void>(resolve => { wake = resolve; }); }
    finally { clearTimeout(timer); wake = undefined; }
  }

  async function* stream(req: TtsRequest, signal: AbortSignal) {
    clearTimeout(expiry);
    const abort = () => close('aborted');
    const start = performance.now();
    timing.warm = ready;
    signal.addEventListener('abort', abort, { once: true });
    try {
      if (!ready) await wait();
      if (signal.aborted) return;
      if (!ready || closed) throw new Error('step_tts_not_ready');
      sent = performance.now();
      timing.waitMs = Math.round(sent - start);
      submitted = req.text;
      send('tts.text.delta', { text: submitted });
      send('tts.text.done');
      const resample = createResampler(24000, req.sampleRate);
      let carry: Buffer | undefined;
      while (!signal.aborted) {
        if (!queue.length) {
          if (complete) {
            if (last === undefined || carry) throw new Error('step_tts_invalid_pcm');
            return;
          }
          await wait();
          continue;
        }
        let pcm = queue.shift()!;
        if (carry) { pcm = Buffer.concat([carry, pcm]); carry = undefined; }
        if (pcm.length % 2) { carry = pcm.subarray(-1); pcm = pcm.subarray(0, -1); }
        if (pcm.length) {
          const out = resample(pcm);
          if (out.length) yield out;
        }
      }
    } finally {
      signal.removeEventListener('abort', abort);
      close(signal.aborted ? 'aborted' : 'discarded');
    }
  }
  return { stream, close, usable: (margin: number) => !closed && performance.now() - born < WARM_MS - margin };
}

export class StepTts {
  private readonly opts: Options;
  private readonly owner: AbortSignal;
  private spare?: ReturnType<typeof connect>;
  private readonly timings?: StepTiming[];

  constructor(opts: Options, owner: AbortSignal, timings?: StepTiming[]) {
    this.opts = opts;
    this.owner = owner;
    this.timings = timings;
    owner.addEventListener('abort', () => this.spare?.close('aborted'), { once: true });
  }

  warm(margin = 1500) {
    if (this.owner.aborted || this.spare?.usable(margin)) return;
    this.spare?.close('expired');
    const timing: StepTiming = {};
    if (this.timings && this.timings.length < 256) this.timings.push(timing);
    this.spare = connect(this.opts, timing);
  }

  async *synthesize(req: TtsRequest): AsyncGenerator<Buffer> {
    const signal = req.signal ? AbortSignal.any([this.owner, req.signal]) : this.owner;
    if (signal.aborted) return;
    if (req.speaker !== this.opts.defaultSpeaker || req.speechRate || req.loudnessRate) {
      throw new Error('step_tts_unsupported_settings');
    }
    this.warm(0);
    const socket = this.spare!;
    this.spare = undefined;
    yield* socket.stream(req, signal);
  }
}

/** Estimated StepAudio 3 billing units. Count discarded previews as well. */
export function stepBillingChars(text: string) {
  let count = 0;
  for (const ch of text) {
    count += /\p{Script=Han}/u.test(ch) ? 3 : /[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(ch) ? 2.5 : 1;
  }
  return count;
}
