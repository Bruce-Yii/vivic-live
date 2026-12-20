import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { WebSocket } from 'ws';
import type { AsrUtterance } from './volcAsr.ts';

export const BAILIAN_YUAN_PER_SECOND = {
  'fun-asr-realtime': 0.00033,
  'paraformer-realtime-v2': 0.00024,
} as const;

export function bailianAsrModel(value: string = 'fun-asr-realtime'): keyof typeof BAILIAN_YUAN_PER_SECOND {
  const model = value.trim();
  if (Object.hasOwn(BAILIAN_YUAN_PER_SECOND, model)) return model as keyof typeof BAILIAN_YUAN_PER_SECOND;
  throw new Error('LIVE_BAILIAN_ASR_MODEL 仅支持 ' + Object.keys(BAILIAN_YUAN_PER_SECOND).join('、'));
}

export interface BailianAsrOptions {
  apiKey: string;
  model: keyof typeof BAILIAN_YUAN_PER_SECOND;
  vocabularyId?: string;
  /** Optional VAD sentence-end silence threshold in ms ([200, 6000]); enables VAD punctuation mode when set. */
  maxSentenceSilence?: number;
  /** Optional speech/noise VAD sensitivity in [-1.0, 1.0]; higher is stricter against background noise. */
  speechNoiseThreshold?: number;
  /** Optional disfluency/filler removal toggle. */
  disfluencyRemovalEnabled?: boolean;
}

export const BAILIAN_KEY_ERROR = '百炼语音识别缺少密钥，请设置 DASHSCOPE_API_KEY';
const URL = 'wss://dashscope.aliyuncs.com/api-ws/v1/inference';
const FRAME_BYTES = 3200; // 100 ms of 16 kHz mono PCM16

export class BailianStreamingAsr extends EventEmitter {
  audioMs = 0;
  private readonly options: BailianAsrOptions;
  private readonly taskId = randomUUID().replaceAll('-', '');
  private ws?: WebSocket;
  private state: 'waiting' | 'streaming' | 'finishing' | 'closed' = 'waiting';
  private inputEnded = false;
  private pending: Buffer[] = [];
  private pendingBytes = 0;
  private deadline?: NodeJS.Timeout;
  private sentenceIndex = 0;

  private readonly mayForward?: () => boolean;
  constructor(options: BailianAsrOptions, mayForward?: () => boolean) { super(); this.mayForward = mayForward; this.options = options; }
  get isClosed() { return this.state === 'closed'; }

  start() {
    if (this.ws || this.isClosed) return;
    const { apiKey, model, vocabularyId, maxSentenceSilence, speechNoiseThreshold, disfluencyRemovalEnabled } = this.options;
    if (!apiKey.trim()) throw new Error(BAILIAN_KEY_ERROR);
    const ws = new WebSocket(URL, { headers: { Authorization: 'bearer ' + apiKey }, perMessageDeflate: false });
    this.ws = ws;
    this.deadline = setTimeout(() => this.fail('等待任务启动超时'), 10_000);
    ws.on('open', () => this.command('run-task', {
      task_group: 'audio', task: 'asr', function: 'recognition', model,
      parameters: {
        format: 'pcm',
        sample_rate: 16000,
        heartbeat: true,
        ...(vocabularyId && { vocabulary_id: vocabularyId }),
        ...(maxSentenceSilence !== undefined && {
          semantic_punctuation_enabled: false,
          max_sentence_silence: maxSentenceSilence,
        }),
        ...(speechNoiseThreshold !== undefined && { speech_noise_threshold: speechNoiseThreshold }),
        ...(disfluencyRemovalEnabled !== undefined && { disfluency_removal_enabled: disfluencyRemovalEnabled }),
      },
      input: {},
    }));
    ws.on('message', (raw, binary) => {
      if (binary || this.isClosed) return;
      let message;
      try { message = JSON.parse(raw.toString()); } catch { return this.fail('收到无效的 JSON 响应'); }
      const header = message?.header;
      if (header?.task_id && header.task_id !== this.taskId) return;
      switch (header?.event) {
        case 'task-started':
          if (this.state !== 'waiting') return;
          clearTimeout(this.deadline);
          this.state = 'streaming';
          this.flush();
          this.emit('ready');
          break;
        case 'result-generated': {
          const sentence = message.payload?.output?.sentence;
          if (sentence?.heartbeat === true || typeof sentence?.text !== 'string' || !sentence.text.trim()) return;
          const definite = sentence.sentence_end === true;
          this.emit('utterance', {
            key: String(sentence.sentence_id ?? this.sentenceIndex), text: sentence.text, definite,
            startMs: sentence.begin_time ?? 0, endMs: sentence.end_time ?? this.audioMs,
          } satisfies AsrUtterance);
          if (definite) this.sentenceIndex++;
          break;
        }
        case 'task-failed':
          return this.fail(`任务失败（${header.error_code ?? '未知错误码'}）：${header.error_message ?? '未提供错误详情'}`);
        case 'task-finished':
          if (this.state !== 'finishing') return this.fail('任务意外结束');
          return this.shutdown(true);
      }
    });
    ws.on('error', err => this.fail(`连接出错：${err.message}`));
    ws.on('close', code => this.fail(`连接已中断（${code}）`));
  }

  private command(action: 'run-task' | 'finish-task', payload: object) {
    this.ws!.send(JSON.stringify({ header: { action, task_id: this.taskId, streaming: 'duplex' }, payload }));
  }

  push(pcm: Buffer) {
    if (this.inputEnded || this.isClosed || !pcm.length) return;
    this.pending.push(pcm);
    this.pendingBytes += pcm.length;
    if (this.state === 'waiting' && this.pendingBytes > 320_000) return this.fail('等待任务启动时积压的音频超过 10 秒');
    if (this.pendingBytes >= FRAME_BYTES) this.flush();
  }

  private flush() {
    const ws = this.ws;
    if (this.state !== 'streaming' || ws?.readyState !== WebSocket.OPEN) return;
    const bytes = this.inputEnded ? this.pendingBytes : this.pendingBytes - this.pendingBytes % FRAME_BYTES;
    if (bytes) {
      const audio = Buffer.concat(this.pending, this.pendingBytes);
      this.pendingBytes -= bytes;
      this.pending = this.pendingBytes ? [audio.subarray(bytes)] : [];
      for (let offset = 0; offset < bytes; offset += FRAME_BYTES) {
        if (this.mayForward?.() === false) return;
        if (ws.bufferedAmount > 512_000) return this.fail('发送音频积压，连接中断');
        const frame = audio.subarray(offset, Math.min(offset + FRAME_BYTES, bytes));
        ws.send(frame);
        this.audioMs += frame.length / 32;
      }
    }
    if (this.inputEnded) {
      this.state = 'finishing';
      this.command('finish-task', { input: {} });
      this.deadline = setTimeout(() => this.fail('等待任务结束超时'), 10_000);
    }
    if (bytes) this.emit('meter');
  }

  finish() {
    if (this.inputEnded || this.isClosed) return;
    this.inputEnded = true;
    this.flush(); // If still waiting, task-started will flush the tail and send finish-task.
  }

  close(drainPendingAudio = false) {
    if (this.state === 'waiting') {
      if (drainPendingAudio && this.ws && this.pendingBytes) {
        // At the trial deadline the session can wait for the existing startup timeout.
        // 'ready' follows flush(), and 'close' covers startup failure with zero sent bytes.
        return new Promise<void>(resolve => {
          const done = () => {
            this.off('ready', done);
            this.off('close', done);
            resolve();
          };
          this.once('ready', done);
          this.once('close', done);
          this.finish();
        });
      }
      if (this.ws?.readyState !== WebSocket.OPEN) return this.shutdown(false);
      this.pending = [];
      this.pendingBytes = 0;
    }
    this.finish();
  }

  cancel() { this.shutdown(false); }

  private fail(reason: string) {
    if (this.isClosed) return;
    try { this.emit('error', new Error('百炼语音识别' + reason)); }
    finally { this.shutdown(false); }
  }

  private shutdown(graceful: boolean) {
    if (this.isClosed) return;
    this.state = 'closed';
    clearTimeout(this.deadline);
    this.pending = [];
    this.pendingBytes = 0;
    if (graceful) this.ws?.close();
    else this.ws?.terminate();
    this.emit('close');
  }
}
