/**
 * Volcengine (豆包) streaming ASR over the v3 binary WebSocket protocol.
 * One long-lived recognition stream per realtime session; audio is pushed
 * continuously (also while the assistant speaks, so barge-in can be heard).
 */
import { EventEmitter } from 'node:events';
import { randomUUID } from 'node:crypto';
import { WebSocket } from 'ws';

export interface AsrOptions {
  url: string;
  apiKey: string;
  resourceId: string;
  endWindowMs: number;
  sampleRate?: number;
}

export interface AsrUtterance {
  /** Stable key for this utterance within the stream (start time). */
  key: string;
  text: string;
  definite: boolean;
  startMs: number;
  endMs: number;
  speakerId?: string;
  speakerLabel?: string;
  speakerSim?: number;
  isPrimary?: boolean;
  audioMs?: number;
}

const MSG_FULL_CLIENT = 0b0001;
const MSG_AUDIO = 0b0010;
const MSG_SERVER = 0b1001;
const MSG_ERROR = 0b1111;

function header(type: number, flags: number, serialization: number) {
  return Buffer.from([0x11, (type << 4) | flags, (serialization << 4) | 0, 0]);
}

function frame(type: number, flags: number, serialization: number, payload: Buffer) {
  const size = Buffer.alloc(4);
  size.writeUInt32BE(payload.length);
  return Buffer.concat([header(type, flags, serialization), size, payload]);
}

/** Parse one server frame. Exported for tests. */
export function parseServerFrame(data: Buffer): { kind: 'result'; json: any; last: boolean } | { kind: 'error'; code: number; message: string } | null {
  if (data.length < 4) return null;
  const type = data[1] >> 4;
  const flags = data[1] & 0x0f;
  let offset = (data[0] & 0x0f) * 4;
  if (type === MSG_ERROR) {
    const code = data.readUInt32BE(offset);
    const size = data.readUInt32BE(offset + 4);
    return { kind: 'error', code, message: data.subarray(offset + 8, offset + 8 + size).toString('utf8') };
  }
  if (type !== MSG_SERVER) return null;
  if (flags & 0b0001) offset += 4; // sequence number
  const size = data.readUInt32BE(offset);
  const body = data.subarray(offset + 4, offset + 4 + size);
  return { kind: 'result', json: body.length ? JSON.parse(body.toString('utf8')) : {}, last: (flags & 0b0010) !== 0 };
}

/**
 * Events: 'utterance' (AsrUtterance), 'error' (Error), 'close'.
 * Call push() with 16 kHz mono PCM16; frames are batched into ~100 ms packets.
 */
export class VolcStreamingAsr extends EventEmitter {
  private ws?: WebSocket;
  private pending: Buffer[] = [];
  private pendingBytes = 0;
  private ready = false;
  private closed = false;
  private handshake?: NodeJS.Timeout;
  /** Audio seconds actually streamed (billing). */
  audioMs = 0;
  readonly connectId = randomUUID();

  private readonly options: AsrOptions;
  private readonly mayForward?: () => boolean;
  constructor(options: AsrOptions, mayForward?: () => boolean) { super(); this.mayForward = mayForward; this.options = options; }

  start() {
    const ws = new WebSocket(this.options.url, {
      headers: {
        'X-Api-Key': this.options.apiKey,
        'X-Api-Resource-Id': this.options.resourceId,
        'X-Api-Request-Id': randomUUID(),
        'X-Api-Connect-Id': this.connectId,
      },
      perMessageDeflate: false,
    });
    this.ws = ws;
    this.handshake = setTimeout(() => this.fail(new Error('asr_handshake_timeout')), 5000);
    ws.on('unexpected-response', (_req, res) => {
      let body = '';
      res.on('data', c => { body += c; });
      res.on('end', () => this.fail(new Error(`asr_http_${res.statusCode}: ${body.slice(0, 200)}`)));
    });
    ws.on('open', () => {
      const request = {
        user: { uid: 'duplex-live' },
        audio: { format: 'pcm', codec: 'raw', rate: this.options.sampleRate ?? 16000, bits: 16, channel: 1 },
        request: {
          model_name: 'bigmodel',
          enable_itn: true,
          enable_punc: true,
          show_utterances: true,
          result_type: 'single',
          end_window_size: this.options.endWindowMs,
        },
      };
      clearTimeout(this.handshake);
      ws.send(frame(MSG_FULL_CLIENT, 0, 1, Buffer.from(JSON.stringify(request))));
      this.ready = true;
      this.flush(false);
    });
    ws.on('message', (raw: Buffer) => {
      let parsed;
      try { parsed = parseServerFrame(raw); } catch (e) { return this.fail(e as Error); }
      if (!parsed) return;
      if (parsed.kind === 'error') return this.fail(new Error(`asr_error_${parsed.code}: ${parsed.message.slice(0, 200)}`));
      const utterances: any[] = parsed.json?.result?.utterances ?? [];
      for (const u of utterances) {
        if (typeof u?.text !== 'string') continue;
        this.emit('utterance', {
          key: String(u.start_time ?? 0), text: u.text, definite: !!u.definite,
          startMs: Number(u.start_time ?? 0), endMs: Number(u.end_time ?? 0),
        } satisfies AsrUtterance);
      }
      if (parsed.last) this.close();
    });
    ws.on('error', err => this.fail(err));
    ws.on('close', () => { if (!this.closed) { this.closed = true; this.emit('close'); } });
  }

  get isClosed() { return this.closed; }

  push(pcm: Buffer) {
    if (this.closed) return;
    this.pending.push(pcm);
    this.pendingBytes += pcm.length;
    // Before the socket is ready keep at most ~3 s of audio (drop the oldest).
    while (!this.ready && this.pendingBytes > 96_000 && this.pending.length > 1) this.pendingBytes -= this.pending.shift()!.length;
    // 100 ms at 16 kHz mono 16-bit = 3200 bytes; Volcengine recommends 100–200 ms packets.
    if (this.pendingBytes >= 3200) this.flush(false);
  }

  private flush(last: boolean) {
    if (!this.ready || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    if (!this.pendingBytes && !last) return;
    // Upstream not draining: drop rather than grow memory without bound.
    if (this.ws.bufferedAmount > 512_000 && !last) { this.pending = []; this.pendingBytes = 0; return; }
    if (this.mayForward?.() === false) return;
    const audio = Buffer.concat(this.pending);
    this.pending = [];
    this.pendingBytes = 0;
    this.audioMs += audio.length / 32;
    this.ws.send(frame(MSG_AUDIO, last ? 0b0010 : 0, 0, audio));
    this.emit('meter');
  }

  finish() { this.flush(true); }

  close() {
    if (this.closed) return;
    this.closed = true;
    clearTimeout(this.handshake);
    try { this.ws?.terminate(); } catch { /* ignore */ }
    this.emit('close');
  }

  private fail(err: Error) {
    if (this.closed) return;
    this.emit('error', err);
    this.close();
  }
}
