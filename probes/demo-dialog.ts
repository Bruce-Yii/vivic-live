// 演示对话录制：按脚本播放用户语音，录下真实时间线上的双方声音和每轮延迟。
// 用法：node probes/demo-dialog.ts <输出目录> <场景json>
// 场景 json：{ "instructions": "...", "turns": [{ "say": "...", "bargeAfterMs"?: 2500, "gapMs"?: 800 }] }
// bargeAfterMs：上一轮回答播到这么多毫秒时就开口打断，不等它说完。
// 用户语音缓存在 USER_PCM_DIR（默认 <输出目录>/../_user）的 user_<序号>.pcm，同一批对比都用同一段用户语音。
// LIVE_URL / LIVE_ASR 可改连线上服务。
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { WebSocket } from 'ws';
import { rms } from '../src/audio.ts';
import { wavFromPcm } from '../src/providers/deepseekAsr.ts';

const [outDir = 'demo-out', scenePath] = process.argv.slice(2);
const scene = JSON.parse(readFileSync(scenePath, 'utf8')) as { instructions: string; userSpeaker?: string; turns: { say: string; bargeAfterMs?: number; gapMs?: number }[] };
const ttsUrl = 'http://127.0.0.1:6017';
const realtimeUrl = process.env.LIVE_URL || 'ws://127.0.0.1:18790/v1/realtime?model=duplex-live-1';
const userPcmDir = process.env.USER_PCM_DIR || join(outDir, '..', '_user');
const frameBytes = 640;
const silence = Buffer.alloc(frameBytes);
mkdirSync(outDir, { recursive: true });

interface Turn {
  say: string; asr?: string; text?: string; speaker?: string; status?: string;
  ttsFirstPacketMs?: number; endToEndMs?: number; userStartMs: number; userEndMs: number;
  replyStartMs?: number; replyEndMs?: number; audioMs: number; playUntil: number; interruptedAtMs?: number;
}
const t0 = performance.now();
const now = () => performance.now() - t0;
const turns: Turn[] = [];
const runs = new Map<string, Turn>();
const userClips: { atMs: number; pcm: Buffer }[] = [];
const botClips: { atMs: number; pcm: Buffer }[] = [];
let active: Turn | undefined;
let context: string | undefined;
let ws: WebSocket;
let sessionId = '';
let ready = 0;
let error: Error | undefined;
let bargeStopMs: number | undefined;
let bargeAt: number | undefined;

const send = (d: object) => ws.send(JSON.stringify(d));
async function waitFor(label: string, test: () => boolean, ms = 60_000) {
  const end = performance.now() + ms;
  while (!test()) {
    if (error) throw error;
    if (performance.now() > end) throw new Error(label + ' 超时');
    if (ws.readyState === WebSocket.OPEN) ws.send(silence);
    await sleep(20);
  }
}
async function synth(text: string) {
  const res = await fetch(ttsUrl + '/tts', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: AbortSignal.timeout(60_000),
    body: JSON.stringify({ text, sample_rate: 16000, speaker: scene.userSpeaker ?? '2' }),
  });
  if (!res.ok) throw new Error('用户语音合成失败 ' + res.status);
  let pcm = Buffer.from(await res.arrayBuffer());
  let a = 0, b = pcm.length - (pcm.length % 2);
  while (a < b && rms(pcm.subarray(a, a + frameBytes)) < 0.012) a += frameBytes;
  while (b > a && rms(pcm.subarray(Math.max(a, b - frameBytes), b)) < 0.012) b -= frameBytes;
  return pcm.subarray(a, b);
}
async function speak(say: string, pcm: Buffer) {
  const turn: Turn = { say, userStartMs: now(), userEndMs: 0, audioMs: 0, playUntil: 0 };
  active = turn; turns.push(turn);
  userClips.push({ atMs: turn.userStartMs, pcm });
  for (let i = 0; i < pcm.length; i += frameBytes) {
    if (error) throw error;
    const f = pcm.subarray(i, i + frameBytes);
    ws.send(f.length === frameBytes ? f : Buffer.concat([f, Buffer.alloc(frameBytes - f.length)]));
    await sleep(20);
  }
  turn.userEndMs = now();
  return turn;
}
const played = (t: Turn) => Math.max(0, t.audioMs - Math.max(0, t.playUntil - now()));

async function main() {
  const key = process.env.LIVE_API_KEY?.trim() || readFileSync('/content/vivic-local/live_api.key', 'utf8').trim();
  const pcms = [];
  for (let i = 0; i < scene.turns.length; i++) {
    const saved = join(userPcmDir, `user_${i}.pcm`);
    const pcm = existsSync(saved) ? readFileSync(saved) : await synth(scene.turns[i].say);
    mkdirSync(userPcmDir, { recursive: true });
    writeFileSync(saved, pcm);
    pcms.push(pcm);
  }
  ws = new WebSocket(realtimeUrl, { headers: { Authorization: 'Bearer ' + key } });
  ws.on('error', e => { error ??= e; });
  ws.on('close', () => { error ??= new Error('实时连接已关闭'); });
  ws.on('message', (raw, binary) => {
    try {
      if (binary) {
        const run = runs.get(context ?? ''); context = undefined;
        if (!run || run.status) return;
        const pcm = Buffer.from(raw as Buffer);
        const at = Math.max(run.playUntil, now());
        if (run.replyStartMs === undefined) { run.replyStartMs = at; run.endToEndMs = Math.round(at - run.userEndMs); }
        botClips.push({ atMs: at, pcm });
        run.audioMs += pcm.length / 96;
        run.playUntil = at + pcm.length / 96;
        run.replyEndMs = run.playUntil;
        return;
      }
      const { action, data: d } = JSON.parse(raw.toString());
      const run = runs.get(d?.run_id);
      switch (action) {
        case 'error': throw new Error(JSON.stringify(d));
        case 'session_attached': sessionId = d.session_id; break;
        case 'media.configured': case 'session.updated': if (d?.error) throw new Error(d.error); ready++; break;
        case 'input.transcript.done': if (active) active.asr = active.asr ? active.asr + ' ' + d.text : d.text; break;
        case 'response.audio.started':
          if (active) { active.status = undefined; active.speaker = d.speaker; active.ttsFirstPacketMs ??= d.tts_first_packet_ms; runs.set(d.run_id, active); }
          break;
        case 'response.audio.context': context = d.run_id; break;
        case 'output.transcript.updated': case 'output.transcript.done': if (run) run.text = d.text; break;
        case 'response.audio.stop':
          if (run) {
            run.status = 'interrupted'; run.interruptedAtMs = now(); run.replyEndMs = now();
            if (bargeAt !== undefined) bargeStopMs ??= Math.round(now() - bargeAt);
            send({ action: 'playback.stopped', run_id: d.run_id, turn_id: d.turn_id, played_audio_ms: Math.floor(played(run)) });
          }
          break;
        case 'response.ended':
          if (run && !run.status) run.status = d.status === 'completed' ? 'completed' : d.status;
          break;
      }
    } catch (e) { error ??= e as Error; }
  });
  await waitFor('连接', () => ws.readyState === WebSocket.OPEN);
  send(process.env.LIVE_ASR === 'default' ? { action: 'attach_session' } : { action: 'attach_session', asr_provider: 'local' });
  await waitFor('会话', () => !!sessionId);
  send({ action: 'media.configure', playback: 'server', output_audio: { sample_rate: 48000, format: 'pcm16' } });
  send({ action: 'session.update', session: { cards: false, instructions: scene.instructions } });
  await waitFor('配置', () => ready >= 2);
  await sleep(600);
  for (let i = 0; i < scene.turns.length; i++) {
    const next = scene.turns[i + 1];
    const t = await speak(scene.turns[i].say, pcms[i]);
    if (next?.bargeAfterMs) {
      await waitFor('等回答开口', () => played(t) >= next.bargeAfterMs!, 90_000);
      bargeAt = now();
      continue;
    }
    // 回答说完（含工具后续）再停一会儿
    await waitFor('回答结束', () => !!t.status && (t.status !== 'completed' || now() >= t.playUntil), 120_000);
    const quietUntil = now() + 1500;
    await waitFor('静默', () => now() >= Math.max(quietUntil, t.playUntil), 60_000);
    await sleep(next?.gapMs ?? 600);
  }
}

try { await main(); } catch (e) { error ??= e as Error; process.exitCode = 1; }
finally {
  // 时间线混音：48k 单声道，用户 16k 语音按 3 倍重复上采样
  const endMs = Math.max(now(), ...botClips.map(c => c.atMs + c.pcm.length / 96)) + 500;
  const mix = new Int32Array(Math.ceil(endMs * 48));
  for (const { atMs, pcm } of botClips) {
    const o = Math.floor(atMs * 48);
    for (let i = 0; i < pcm.length / 2; i++) if (o + i < mix.length) mix[o + i] += pcm.readInt16LE(i * 2);
  }
  for (const { atMs, pcm } of userClips) {
    const o = Math.floor(atMs * 48);
    for (let i = 0; i < pcm.length / 2; i++) for (let k = 0; k < 3; k++) if (o + i * 3 + k < mix.length) mix[o + i * 3 + k] += Math.round(pcm.readInt16LE(i * 2) * 0.8);
  }
  const out = Buffer.alloc(mix.length * 2);
  for (let i = 0; i < mix.length; i++) out.writeInt16LE(Math.max(-32768, Math.min(32767, mix[i])), i * 2);
  writeFileSync(join(outDir, 'dialog.wav'), wavFromPcm(out, 48000));
  const report = {
    ok: !error, error: error?.message, model: process.env.DEMO_MODEL_LABEL, sessionId, bargeStopMs,
    turns: turns.map(({ playUntil, ...t }) => ({ ...t, audioMs: Math.round(t.audioMs) })),
  };
  writeFileSync(join(outDir, 'report.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report, null, 2));
  ws?.terminate();
}
