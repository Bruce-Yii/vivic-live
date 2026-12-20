/**
 * End-to-end probe acting like Vivic Core: connects to a MOSS-Live compatible
 * endpoint, streams real speech in real time, plays audio back at real-time
 * speed (sending receipts), answers a sync tool, then barges in.
 * Usage: node probes/e2e.ts [ws-url] [model]
 */
import { readFileSync, existsSync, writeFileSync } from 'node:fs';
import { WebSocket } from 'ws';
import { loadConfig } from '../src/config.ts';
import { synthesize } from '../src/providers/volcTts.ts';

const url = process.argv[2] || 'ws://127.0.0.1:18790/v1/realtime';
const model = process.argv[3] || 'duplex-live-1';
// Bind credentials to exact origins; unknown targets get none, plaintext only on loopback.
const target = new URL(url);
const loopback = ['127.0.0.1', 'localhost', '[::1]'].includes(target.hostname);
if (target.protocol !== 'wss:' && !loopback) throw new Error('refusing plaintext ws:// to a non-loopback host');
const key = target.origin === 'wss://api.mosi.cn' ? process.env.MOSS_API_KEY : loopback ? process.env.LIVE_API_KEYS?.split(',')[0] : undefined;
const cfg = loadConfig();

async function fixture(name: string, text: string) {
  const path = `test/fixtures/${name}.pcm`;
  if (!existsSync(path)) {
    const parts: Buffer[] = [];
    for await (const c of synthesize(cfg.tts, { text, speaker: 'multi_male_m191_v3_uranus_bigtts', sampleRate: 16000 })) parts.push(c);
    writeFileSync(path, Buffer.concat(parts));
  }
  return readFileSync(path);
}
const ask = await fixture('ask_weather', '帮我查一下明天上海的天气，然后说说适不适合跑步');
const barge = await fixture('barge', '等一下，我想问的是杭州');
const backch = await fixture('backchannel', '嗯');

const t0 = performance.now();
const ts = () => `${((performance.now() - t0) / 1000).toFixed(2)}s`;
const ws = new WebSocket(`${url}?model=${model}`, { headers: key ? { Authorization: 'Bearer ' + key } : {} });
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));
let speechEndAt = 0, bargeStartAt = 0;
const marks: Record<string, number> = {};
let current: { run: string; turn: string } | null = null;
let toolRun = '';
let playing: { run: string; turn: string; chunks: string[]; until: number } | null = null;
let ctx: any = null;
let audioMs = 0;

ws.on('message', (raw, binary) => {
  if (binary) {
    const ms = ((raw as Buffer).length / 96000) * 1000;
    audioMs += ms;
    if (ctx && playing && ctx.run_id === playing.run) {
      // simulate a real-time player: each chunk completes after its duration
      const start = Math.max(performance.now(), playing.until);
      playing.until = start + ms;
      const c = ctx;
      setTimeout(() => { if (playing?.run === c.run_id) ws.send(JSON.stringify({ action: 'playback.chunk.completed', run_id: c.run_id, turn_id: c.turn_id, chunk_id: c.chunk_id })); }, playing.until - performance.now());
    }
    return;
  }
  const ev = JSON.parse(raw.toString());
  const d = ev.data ?? {};
  switch (ev.action) {
    case 'session_attached': console.log(ts(), 'attached', d.session_id, 'delegation=' + d.delegation); break;
    case 'session.updated': console.log(ts(), 'session.updated', JSON.stringify(d)); marks.ready = performance.now(); break;
    case 'input.speech.started': console.log(ts(), '🎙 speech.started'); if (bargeStartAt && !marks.bargeVad) marks.bargeVad = performance.now(); break;
    case 'input.transcript.updated': if (bargeStartAt && !marks.bargePartial) marks.bargePartial = performance.now(); break;
    case 'input.transcript.done': console.log(ts(), `👤 "${d.text}" (${speechEndAt ? Math.round(performance.now() - speechEndAt) + 'ms after speech end' : ''})`); break;
    case 'response.audio.started':
      current = { run: d.run_id, turn: d.turn_id };
      // The spoken answer is the first audio of a *later* run than the one that called the tool (that run only says the ack).
      if (marks.tool && !marks.answerAudio && toolRun && d.run_id !== toolRun) marks.answerAudio = performance.now();
      playing = { run: d.run_id, turn: d.turn_id, chunks: [], until: performance.now() };
      console.log(ts(), `🔊 audio.started ${speechEndAt ? '(first audio ' + Math.round(performance.now() - speechEndAt) + 'ms after user speech end)' : ''}`);
      speechEndAt = 0;
      break;
    case 'response.audio.context': ctx = d; break;
    case 'output.transcript.done': console.log(ts(), `🤖 "${d.text}"`); break;
    case 'response.audio.done': if (playing?.run === d.run_id) { const p = playing; setTimeout(() => ws.send(JSON.stringify({ action: 'playback.completed', run_id: p.run, turn_id: p.turn })), Math.max(0, p.until - performance.now())); } break;
    case 'response.audio.stop':
      marks.stop = performance.now();
      console.log(ts(), `⏹ audio.stop reason=${d.reason}  [barge-in: VAD ${Math.round(marks.bargeVad - bargeStartAt)}ms, first partial ${Math.round(marks.bargePartial - bargeStartAt)}ms, stop ${Math.round(marks.stop - bargeStartAt)}ms after user started talking]`);
      if (playing) ws.send(JSON.stringify({ action: 'playback.stopped', run_id: playing.run, turn_id: playing.turn, played_audio_ms: 0 }));
      playing = null;
      break;
    case 'response.interrupted': console.log(ts(), `✂️ interrupted, heard="${d.text}"`); break;
    case 'response.ended': console.log(ts(), `■ response.ended ${d.status}`); if (current?.run === d.run_id) current = null; break;
    case 'response.function_call_arguments.done':
      marks.tool = performance.now();
      toolRun = d.response_id ?? d.run_id ?? current?.run ?? 'unknown';
      console.log(ts(), `🛠 tool ${d.name}(${d.arguments}) input_turn=${d.input_turn}`);
      setTimeout(() => ws.send(JSON.stringify({ action: 'conversation.item.create', item: { type: 'function_call_output', call_id: d.call_id, output: JSON.stringify({ city: '上海', date: '明天', weather: '多云转晴', high: 19, low: 11, aqi: 42, wind: '东北风2级' }) } })), 300);
      break;
    case 'conversation.item.created': ws.send(JSON.stringify({ action: 'response.create', response: { call_ids: [d.item.call_id] } })); break;
    case 'session.delegation.created': console.log(ts(), `📤 delegation ${d.delegation.id}: ${d.objective}`); break;
    case 'error': console.log(ts(), '❌ error', JSON.stringify(d.error)); break;
    case 'pong': case 'response.done': case 'output.transcript.updated': case 'input.speech.stopped': break;
    default: console.log(ts(), ev.action, JSON.stringify(d).slice(0, 160));
  }
});

async function stream(pcm: Buffer, label: string) {
  console.log(ts(), `▶ user says: ${label}`);
  for (let i = 0; i < pcm.length; i += 640) {
    const f = Buffer.alloc(640); pcm.copy(f, 0, i, Math.min(i + 640, pcm.length));
    ws.send(f); await sleep(20);
  }
}
async function silence(ms: number) { for (let i = 0; i < ms / 20; i++) { ws.send(Buffer.alloc(640)); await sleep(20); } }
const waitFor = async (pred: () => boolean, ms: number) => { const end = performance.now() + ms; while (!pred() && performance.now() < end) await sleep(20); };

ws.on('open', async () => {
  // E2E_ASR=deepseek / E2E_VOICE=stella switch to DeepSeek speech
  ws.send(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: process.env.E2E_ASR || undefined }));
  await sleep(300);
  if (process.env.E2E_VOICE) ws.send(JSON.stringify({ action: 'change_voice', voice_name: process.env.E2E_VOICE }));
  ws.send(JSON.stringify({ action: 'session.update', session: {
    persona: { name: 'Vivic', prompt: '你是 Vivic，用户的私人助理，说话简短温暖。' },
    tools: [{ type: 'function', name: 'get_weather', description: '查询某个城市某天的天气', parameters: { type: 'object', properties: { city: { type: 'string' }, date: { type: 'string' } }, required: ['city'] }, read_only: true }],
  } }));
  await waitFor(() => !!marks.ready, 5000);
  await silence(800);
  // Turn 1: question that needs a tool
  await stream(ask, '帮我查一下明天上海的天气，然后说说适不适合跑步');
  speechEndAt = performance.now();
  await silence(400);
  // wait for the spoken answer after the tool result (second audio.started), then 2 s into it
  const start = performance.now();
  while (performance.now() - start < 20000 && !(marks.answerAudio && performance.now() - marks.answerAudio > 2000) && !(marks.tool && current && performance.now() - marks.tool > 5000)) await silence(100);
  // Backchannel while it speaks: should NOT interrupt
  if (current) { await stream(backch, '嗯（附和，不应打断）'); await silence(1200); }
  // Real barge-in
  if (current) {
    bargeStartAt = performance.now();
    await stream(barge, '等一下，我想问的是杭州');
    speechEndAt = performance.now();
  } else console.log(ts(), '(answer already finished, barge-in skipped)');
  const toolDone = !!marks.answerAudio || (!!marks.tool && audioMs > 4000);
  await silence(9000);
  ws.send(JSON.stringify({ action: 'ping', timestamp: Date.now() }));
  await sleep(300);
  console.log(ts(), `done. downlink audio ${Math.round(audioMs)}ms, toolDone=${toolDone}`);
  const failures = [
    !marks.tool && 'tool was never called',
    !toolDone && 'no spoken answer after the tool result',
    !marks.stop && 'barge-in never stopped playback',
  ].filter(Boolean);
  if (failures.length) { console.log('FAILED:', failures.join('; ')); process.exitCode = 1; }
  ws.close();
});
ws.on('unexpected-response', (_q, r) => { console.log('HTTP', r.statusCode); process.exit(1); });
ws.on('close', () => process.exit(process.exitCode ?? 0));
