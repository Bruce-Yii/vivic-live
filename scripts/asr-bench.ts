import { spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { extname } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import { rms } from '../src/audio.ts';
import { loadConfig } from '../src/config.ts';
import { BailianStreamingAsr } from '../src/providers/bailianAsr.ts';
import { DeepSeekChunkedAsr } from '../src/providers/deepseekAsr.ts';
import type { AsrUtterance } from '../src/providers/volcAsr.ts';

type Provider = 'deepseek' | 'bailian';
const FRAME_BYTES = 640; // 20 ms microphone frames
const usage = '用法：node scripts/asr-bench.ts <录音.pcm 或 .wav> <deepseek,bailian>';

export function decodeWav(wav: Buffer): Buffer {
  if (wav.length < 12 || wav.toString('ascii', 0, 4) !== 'RIFF' || wav.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('无效的 RIFF/WAVE 文件');
  }
  const end = 8 + wav.readUInt32LE(4);
  if (end > wav.length) throw new Error('WAV 文件不完整');
  let nativePcm: boolean | undefined;
  let audio: Buffer | undefined;
  for (let offset = 12; offset + 8 <= end;) {
    const tag = wav.toString('ascii', offset, offset + 4);
    const size = wav.readUInt32LE(offset + 4);
    const body = offset + 8;
    if (body + size > end) throw new Error('WAV 数据块不完整');
    if (tag === 'fmt ') {
      if (size < 16) throw new Error('WAV 格式块不完整');
      nativePcm = wav.readUInt16LE(body) === 1 && wav.readUInt16LE(body + 2) === 1
        && wav.readUInt32LE(body + 4) === 16000 && wav.readUInt16LE(body + 12) === 2
        && wav.readUInt16LE(body + 14) === 16;
    } else if (tag === 'data') {
      audio = wav.subarray(body, body + size);
    }
    offset = body + size + (size % 2);
  }
  if (nativePcm === undefined || !audio?.length) throw new Error('WAV 缺少格式或音频数据');
  if (nativePcm) {
    if (audio.length % 2) throw new Error('WAV 含不完整的 16 位样本');
    return audio;
  }
  const converted = spawnSync('ffmpeg', [
    '-v', 'error', '-f', 'wav', '-i', 'pipe:0', '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1',
  ], { input: wav, maxBuffer: 256 * 1024 * 1024 });
  if (converted.error || converted.status !== 0 || !converted.stdout.length) {
    throw new Error('此 WAV 需要本机 ffmpeg 转换：' + (converted.error?.message ?? converted.stderr.toString().trim()));
  }
  return converted.stdout;
}

export async function benchmark(pcm: Buffer, provider: Provider) {
  const cfg = loadConfig({ ...process.env, LIVE_ASR_PROVIDER: provider });
  if (provider === 'deepseek' && !cfg.deepseek.apiKey) throw new Error('DeepSeek 语音识别缺少密钥，请设置 DEEPSEEK_API_KEY');
  const asr = provider === 'bailian' ? new BailianStreamingAsr(cfg.bailian)
    : new DeepSeekChunkedAsr({ ...cfg.deepseek, endWindowMs: cfg.asr.endWindowMs });
  const errors = new AbortController();
  asr.on('error', err => errors.abort(err));
  let firstPartial: number | undefined, speechEnd: number | undefined;
  const finals = new Map<string, { text: string; startMs: number; received: number }>();
  asr.on('utterance', (u: AsrUtterance) => {
    if (!u.text.trim()) return;
    const received = performance.now();
    if (u.definite) finals.set(u.key, { text: u.text, startMs: u.startMs, received });
    else firstPartial ??= received;
  });
  try {
    asr.start();
    if (asr instanceof BailianStreamingAsr) await once(asr, 'ready');
    const start = performance.now();
    for (let offset = 0; offset < pcm.length; offset += FRAME_BYTES) {
      const frame = pcm.subarray(offset, offset + FRAME_BYTES);
      const due = start + (offset + frame.length) / 32;
      await delay(Math.max(0, due - performance.now()), undefined, { signal: errors.signal });
      if (rms(frame) >= 0.015) speechEnd = performance.now();
      asr.push(frame);
    }
    if (asr instanceof BailianStreamingAsr) {
      const closed = once(asr, 'close', { signal: errors.signal });
      asr.finish();
      await closed;
    } else {
      await asr.finish();
    }
    errors.signal.throwIfAborted();
    const sentences = [...finals.values()].sort((a, b) => a.startMs - b.startMs);
    const last = sentences.at(-1);
    return {
      provider, text: sentences.map(s => s.text).join(''),
      firstPartialMs: firstPartial === undefined ? null : Math.round(firstPartial - start),
      speechEndToFinalMs: last && speechEnd !== undefined && last.received >= speechEnd
        ? Math.round(last.received - speechEnd) : null,
    };
  } catch (err) {
    throw errors.signal.reason ?? err;
  } finally {
    asr.close();
  }
}

async function main() {
  const [file, providers, ...extra] = process.argv.slice(2);
  if (!file || !providers || extra.length) throw new Error(usage);
  const names = providers.split(',').map(name => name.trim());
  if (names.some(name => name !== 'deepseek' && name !== 'bailian')) throw new Error(usage);
  const ext = extname(file).toLowerCase();
  if (ext !== '.pcm' && ext !== '.wav') throw new Error(usage);
  const input = await readFile(file);
  const pcm = ext === '.wav' ? decodeWav(input) : input;
  if (!pcm.length || pcm.length % 2) throw new Error('PCM 文件为空或含不完整的 16 位样本');
  for (const provider of new Set(names)) {
    try {
      console.log(JSON.stringify(await benchmark(pcm, provider as Provider)));
    } catch (err) {
      console.error(JSON.stringify({ provider, error: (err as Error).message }));
      process.exitCode = 1;
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(err => { console.error(err.message); process.exitCode = 1; });
}
