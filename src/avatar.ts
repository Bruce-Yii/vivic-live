/**
 * Bypass digital-human video channel.
 *
 * AvatarHub is the process-level owner of:
 *  - single-use client tokens binding a browser `/v1/avatar` socket to a session;
 *  - one shared WebSocket connection to the FlashHead GPU sidecar;
 *  - per-run concurrency admission (a single L4 only sustains one speaking run).
 *
 * AvatarBridge is the per-session façade used by RealtimeSession. Every failure
 * mode (sidecar missing/disconnected, no concurrency slot, gate timeout) degrades
 * the affected run to audio-only instead of ever blocking the audio pipeline.
 */
import { randomBytes } from 'node:crypto';
import { WebSocket } from 'ws';
import type { Config } from './config.ts';

export interface AvatarFrameMeta {
  run_id: string;
  seq: number;
  audio_ms: number;
  pts_ms?: number;
  mime: 'image/jpeg';
}

const AVF_MAGIC = Buffer.from('AVF1', 'ascii');
const HEADER_PREFIX_LEN = 8;
export const AVATAR_TARGET_RATE = 16_000;

/** Minimal socket surface so tests can inject a fake sidecar without touching the network. */
export interface AvatarSidecarSocketLike {
  readonly readyState: number;
  send(data: string | Buffer, cb?: (err?: Error | null) => void): void;
  close(code?: number, reason?: string): void;
  terminate?(): void;
  on(event: string, listener: (...args: any[]) => void): this;
  off?(event: string, listener: (...args: any[]) => void): this;
}

export type AvatarSidecarFactory = (url: string) => AvatarSidecarSocketLike;

export interface AvatarClientSocketLike {
  readonly readyState: number;
  send(data: string | Buffer, cb?: (err?: Error | null) => void): void;
  close(code?: number, reason?: string): void;
}

interface RunVideoState {
  id: string;
  character?: string;
  /** Holds one of the hub's concurrency slots. */
  admitted: boolean;
  degraded: boolean;
  /** flushRun already fired; subsequent flush/end calls become no-ops for this run. */
  flushed: boolean;
  /** Highest audio_ms covered by a JPEG frame received from the sidecar. */
  videoReadyMs: number;
  /** Wall-clock (ms) at which the pump first waited for this run's video gate. */
  gateStartedAt?: number;
  frameSeq: number;
  ended: boolean;
}

export type GateDecision = 'ready' | 'wait' | 'degraded';

/**
 * Linear-resample PCM16 little-endian mono audio from 48k/24k/16k down to 16k.
 * Fractional ratios (24k -> 16k = 1.5) are handled with position interpolation.
 */
export function downsamplePcm16(input: Buffer, inputSampleRate: number): Buffer {
  if (inputSampleRate === AVATAR_TARGET_RATE) return Buffer.from(input);
  if (![48_000, 24_000].includes(inputSampleRate)) {
    throw new Error(`unsupported avatar input sample rate: ${inputSampleRate}`);
  }
  const sampleCount = Math.floor(input.length / 2);
  if (!sampleCount) return Buffer.alloc(0);
  const ratio = inputSampleRate / AVATAR_TARGET_RATE;
  const outCount = Math.floor(sampleCount / ratio);
  const out = Buffer.alloc(outCount * 2);
  const last = sampleCount - 1;
  for (let i = 0; i < outCount; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const frac = pos - i0;
    const a = input.readInt16LE(Math.min(i0, last) * 2);
    const b = input.readInt16LE(Math.min(i0 + 1, last) * 2);
    const v = Math.round(a + (b - a) * frac);
    out.writeInt16LE(v, i * 2);
  }
  return out;
}

/** Pack a JPEG frame: 'AVF1' + uint32LE header_len + UTF-8 JSON header + raw JPEG bytes. */
export function encodeAvatarFrame(meta: AvatarFrameMeta, jpegBytes: Buffer): Buffer {
  const header = Buffer.from(JSON.stringify(meta), 'utf8');
  const frame = Buffer.alloc(HEADER_PREFIX_LEN + header.length + jpegBytes.length);
  AVF_MAGIC.copy(frame, 0);
  frame.writeUInt32LE(header.length, 4);
  header.copy(frame, HEADER_PREFIX_LEN);
  jpegBytes.copy(frame, HEADER_PREFIX_LEN + header.length);
  return frame;
}

export function decodeAvatarFrame(frame: Buffer): { meta: AvatarFrameMeta; payload: Buffer } {
  if (frame.length < HEADER_PREFIX_LEN || !frame.subarray(0, 4).equals(AVF_MAGIC)) {
    throw new Error('bad avatar frame magic');
  }
  const headerLen = frame.readUInt32LE(4);
  if (frame.length < HEADER_PREFIX_LEN + headerLen) throw new Error('truncated avatar frame header');
  const meta = JSON.parse(frame.subarray(HEADER_PREFIX_LEN, HEADER_PREFIX_LEN + headerLen).toString('utf8')) as AvatarFrameMeta;
  return { meta, payload: frame.subarray(HEADER_PREFIX_LEN + headerLen) };
}

const defaultSidecarFactory: AvatarSidecarFactory = url => new WebSocket(url, { perMessageDeflate: false });

export class AvatarHub {
  private readonly cfg: Config['avatar'];
  private readonly createSidecar: AvatarSidecarFactory;
  /** One-time token -> owning session id. */
  private readonly tokens = new Map<string, string>();
  private readonly sessionTokens = new Map<string, Set<string>>();
  private readonly bridges = new Map<string, AvatarBridge>();
  /** Run ids currently holding a GPU concurrency slot. */
  private readonly activeRuns = new Set<string>();
  private sidecar: AvatarSidecarSocketLike | null = null;
  private sidecarConnecting = false;
  private reconnectTimer?: NodeJS.Timeout;
  private closed = false;

  constructor(cfg: Config['avatar'], createSidecar: AvatarSidecarFactory = defaultSidecarFactory) {
    this.cfg = cfg;
    this.createSidecar = createSidecar;
  }

  get configured(): boolean {
    return this.cfg.enabled && Boolean(this.cfg.url);
  }

  get sidecarConnected(): boolean {
    return this.sidecar?.readyState === WebSocket.OPEN;
  }

  get activeCount(): number {
    return this.activeRuns.size;
  }

  get gateTimeoutMs(): number {
    return this.cfg.gateTimeoutMs;
  }

  /** Mint a one-time token bound to this session (24 random bytes, base64url). */
  issueToken(sessionId: string): string {
    const token = randomBytes(24).toString('base64url');
    this.tokens.set(token, sessionId);
    const set = this.sessionTokens.get(sessionId) ?? new Set<string>();
    set.add(token);
    this.sessionTokens.set(sessionId, set);
    return token;
  }

  /** Consume a token exactly once; reuse or a foreign session id always fails. */
  consumeToken(sessionId: string, token: string): boolean {
    if (typeof token !== 'string' || !token) return false;
    const owner = this.tokens.get(token);
    if (!owner || owner !== sessionId) return false;
    this.tokens.delete(token);
    this.sessionTokens.get(sessionId)?.delete(token);
    return true;
  }

  bridgeFor(sessionId: string): AvatarBridge {
    let bridge = this.bridges.get(sessionId);
    if (!bridge) {
      bridge = new AvatarBridge(this, sessionId);
      this.bridges.set(sessionId, bridge);
    }
    return bridge;
  }

  releaseBridge(sessionId: string) {
    const bridge = this.bridges.get(sessionId);
    if (!bridge) return;
    bridge.close();
    this.bridges.delete(sessionId);
    for (const token of this.sessionTokens.get(sessionId) ?? []) this.tokens.delete(token);
    this.sessionTokens.delete(sessionId);
  }

  /** Attempt to reserve one GPU slot for a run. False means the run must degrade. */
  admit(runId: string): boolean {
    if (!this.configured || this.activeRuns.has(runId)) return this.activeRuns.has(runId);
    if (this.activeRuns.size >= this.cfg.maxActiveRuns) return false;
    if (!this.sidecarConnected) return false;
    this.activeRuns.add(runId);
    return true;
  }

  release(runId: string) {
    this.activeRuns.delete(runId);
  }

  isActive(runId: string): boolean {
    return this.activeRuns.has(runId);
  }

  connect(): void {
    if (!this.configured || this.closed || this.sidecar || this.sidecarConnecting) return;
    this.sidecarConnecting = true;
    let socket: AvatarSidecarSocketLike;
    try {
      socket = this.createSidecar(this.cfg.url);
    } catch (err) {
      this.sidecarConnecting = false;
      console.error('[avatar] sidecar connect failed', (err as Error).message);
      this.scheduleReconnect();
      return;
    }
    this.sidecar = socket;
    socket.on('open', () => {
      this.sidecarConnecting = false;
    });
    socket.on('message', (data: Buffer | ArrayBuffer | string, isBinary?: boolean) => {
      this.handleSidecarMessage(data, isBinary);
    });
    socket.on('close', () => {
      this.sidecarConnecting = false;
      if (this.sidecar === socket) this.sidecar = null;
      // Runs keep their audio; without a sidecar they cannot produce video, so free their slots and degrade.
      for (const runId of [...this.activeRuns]) {
        this.activeRuns.delete(runId);
        this.bridges.forEach(b => b.degradeRun(runId, 'sidecar_closed'));
      }
      this.scheduleReconnect();
    });
    socket.on('error', () => { /* close follows and drives reconnect */ });
  }

  private scheduleReconnect() {
    if (this.closed || !this.configured || this.reconnectTimer) return;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = undefined;
      this.connect();
    }, 1000).unref();
  }

  sendSidecar(message: Json, binary?: Buffer): boolean {
    if (!this.sidecarConnected || !this.sidecar) return false;
    try {
      this.sidecar.send(JSON.stringify(message));
      if (binary) this.sidecar.send(binary);
      return true;
    } catch (err) {
      console.error('[avatar] sidecar send failed', (err as Error).message);
      return false;
    }
  }

  private handleSidecarMessage(data: Buffer | ArrayBuffer | string, isBinary?: boolean) {
    const buf = Buffer.isBuffer(data) ? data
      : data instanceof ArrayBuffer ? Buffer.from(data)
      : Buffer.from(String(data));
    if (isBinary || buf.subarray(0, 4).equals(AVF_MAGIC)) {
      let decoded: ReturnType<typeof decodeAvatarFrame>;
      try {
        decoded = decodeAvatarFrame(buf);
      } catch {
        return;
      }
      this.bridges.forEach(bridge => bridge.onSidecarFrame(decoded.meta, buf));
      return;
    }
    let msg: Json;
    try {
      msg = JSON.parse(buf.toString('utf8'));
    } catch {
      return;
    }
    if (msg && typeof msg === 'object' && typeof msg.run_id === 'string') {
      this.bridges.forEach(bridge => bridge.onSidecarEvent(msg));
    }
  }

  close() {
    this.closed = true;
    clearTimeout(this.reconnectTimer);
    this.reconnectTimer = undefined;
    for (const bridge of [...this.bridges.values()]) bridge.close();
    this.bridges.clear();
    this.tokens.clear();
    this.sessionTokens.clear();
    this.activeRuns.clear();
    try { this.sidecar?.close(); } catch { /* best effort */ }
    this.sidecar = null;
  }
}

type Json = Record<string, any>;

export class AvatarBridge {
  private readonly hub: AvatarHub;
  readonly sessionId: string;
  private readonly runs = new Map<string, RunVideoState>();
  private client: AvatarClientSocketLike | null = null;

  constructor(hub: AvatarHub, sessionId: string) {
    this.hub = hub;
    this.sessionId = sessionId;
  }

  /** Bind the authenticated `/v1/avatar` browser socket, replacing any stale connection. */
  bindClient(ws: AvatarClientSocketLike) {
    if (this.client && this.client !== ws && this.client.readyState === WebSocket.OPEN) {
      this.client.close(1008, 'rebound');
    }
    this.client = ws;
  }

  unbindClient(ws: AvatarClientSocketLike) {
    if (this.client === ws) this.client = null;
  }

  get clientBound(): boolean {
    return this.client?.readyState === WebSocket.OPEN;
  }

  private sendClient(message: Json) {
    if (this.client?.readyState === WebSocket.OPEN) {
      try { this.client.send(JSON.stringify(message)); } catch { /* socket may be closing */ }
    }
  }

  private sendClientBinary(frame: Buffer) {
    if (this.client?.readyState === WebSocket.OPEN) {
      try { this.client.send(frame); } catch { /* socket may be closing */ }
    }
  }

  private notifyDegraded(runId: string, reason: string) {
    this.sendClient({ type: 'degraded', run_id: runId, reason });
  }

  /** Test/sidecar visibility into a run's video state. */
  getRun(runId: string): RunVideoState | undefined {
    return this.runs.get(runId);
  }

  isDegraded(runId: string): boolean {
    return this.runs.get(runId)?.degraded ?? false;
  }

  isActive(runId: string): boolean {
    return this.hub.isActive(runId);
  }

  /**
   * Try to start a sidecar run. Any rejection (disabled feature, no URL, sidecar
   * offline, no concurrency slot) permanently degrades this run and never blocks audio.
   * Returns true when a GPU slot was acquired.
   */
  startRun(runId: string, character?: string): boolean {
    const existing = this.runs.get(runId);
    if (existing) return existing.admitted && !existing.degraded;
    const run: RunVideoState = {
      id: runId, character, admitted: false, degraded: false, flushed: false, videoReadyMs: 0, frameSeq: 0, ended: false,
    };
    this.runs.set(runId, run);
    if (!this.hub.configured) {
      this.degradeRun(runId, 'not_configured');
      return false;
    }
    this.hub.connect();
    if (!this.hub.admit(runId)) {
      const reason = !this.hub.sidecarConnected ? 'sidecar_unavailable' : 'concurrency_busy';
      this.degradeRun(runId, reason);
      return false;
    }
    run.admitted = true;
    const ok = this.hub.sendSidecar({ type: 'start_run', run_id: runId, ...(character ? { character } : {}) });
    if (!ok) {
      this.hub.release(runId);
      this.degradeRun(runId, 'sidecar_unavailable');
      return false;
    }
    return true;
  }

  /** Downlink audio mirror: resample to 16k PCM16 and forward to the sidecar. */
  pushAudio(runId: string, pcmBuf: Buffer, inputSampleRate: number, offsetMs: number): void {
    const run = this.runs.get(runId);
    if (!run || run.degraded || !run.admitted || run.ended) return;
    const pcm16k = downsamplePcm16(pcmBuf, inputSampleRate);
    if (!pcm16k.length) return;
    this.hub.sendSidecar({ type: 'audio_pcm16k', run_id: runId, offset_ms: Math.round(offsetMs) }, pcm16k);
  }

  /** Tell the sidecar to append tail silence so the mouth closes naturally. */
  endRun(runId: string): void {
    const run = this.runs.get(runId);
    if (!run || run.flushed || !run.admitted || run.ended) return;
    run.ended = true;
    this.hub.sendSidecar({ type: 'end_run', run_id: runId });
  }

  /** Immediate abort: sidecar aborts generation, the GPU slot frees, the client is told to flush. */
  flushRun(runId: string): void {
    const run = this.runs.get(runId);
    if (!run || run.flushed) return;
    run.flushed = true;
    if (run.admitted) {
      this.hub.sendSidecar({ type: 'abort_run', run_id: runId });
      this.hub.release(runId);
      run.admitted = false;
    }
    run.degraded = true;
    this.sendClient({ type: 'flush', run_id: runId });
    this.runs.delete(runId);
  }

  /** Permanently degrade a run and release its GPU slot so another run can use the card. */
  degradeRun(runId: string, reason: string): void {
    const run = this.runs.get(runId);
    if (!run || run.degraded) return;
    run.degraded = true;
    if (run.admitted) {
      this.hub.release(runId);
      run.admitted = false;
    }
    this.notifyDegraded(runId, reason);
  }

  /**
   * Video gate. `ready`  -> frames already cover the chunk about to be sent.
   *              `wait`   -> within the timeout budget, hold the chunk briefly.
   *              `degraded`-> timeout exhausted (or already degraded); audio must flow freely.
   */
  waitOrDegrade(runId: string, needMs: number, nowMs: number): GateDecision {
    const run = this.runs.get(runId);
    if (!run || run.degraded) return 'ready';
    if (run.videoReadyMs >= needMs) {
      run.gateStartedAt = undefined;
      return 'ready';
    }
    if (run.gateStartedAt === undefined) run.gateStartedAt = nowMs;
    if (nowMs - run.gateStartedAt >= this.gateTimeoutMs) {
      this.degradeRun(runId, 'gate_timeout');
      return 'degraded';
    }
    return 'wait';
  }

  private get gateTimeoutMs(): number {
    return this.hub.gateTimeoutMs;
  }

  /** Called by the hub when a JPEG frame arrives from the sidecar. */
  onSidecarFrame(meta: AvatarFrameMeta, encoded: Buffer) {
    const run = this.runs.get(meta.run_id);
    if (!run || run.degraded) return;
    run.videoReadyMs = Math.max(run.videoReadyMs, meta.audio_ms);
    run.frameSeq = meta.seq;
    this.sendClientBinary(encoded);
  }

  onSidecarEvent(msg: Json) {
    const run = this.runs.get(msg.run_id);
    if (!run) return;
    if (msg.type === 'degraded' && typeof msg.reason === 'string') this.degradeRun(run.id, msg.reason);
    else if (msg.type === 'run_ended') {
      run.ended = true;
      if (run.admitted) {
        this.hub.release(run.id);
        run.admitted = false;
      }
      this.runs.delete(run.id);
    }
  }

  close() {
    for (const runId of [...this.runs.keys()]) {
      const run = this.runs.get(runId)!;
      if (run.admitted) {
        this.hub.sendSidecar({ type: 'abort_run', run_id: runId });
        this.hub.release(runId);
      }
    }
    this.runs.clear();
    this.client = null;
  }
}
