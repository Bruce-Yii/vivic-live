/**
 * Automated local-stack E2E benchmark for Vivic Live (duplex-live).
 * Measures exact latency, recognition accuracy, tool & card invocation,
 * backchannel ("嗯") immunity, and mid-sentence barge-in interruption,
 * while saving downlink audio to WAV files for human/ASR verification.
 *
 * Usage:
 *   LIVE_API_KEYS=testkey node probes/bench-local.ts [ws-url] [out-dir] [speaker-id]
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { WebSocket } from 'ws';

const url = process.argv[2] || 'ws://127.0.0.1:18790/v1/realtime';
const outDir = process.argv[3] || 'bench-out';
const speakerId = process.argv[4] || '0';
mkdirSync(outDir, { recursive: true });

const key = process.env.LIVE_API_KEYS?.split(',')[0]?.trim() || '';
const ask = readFileSync('test/fixtures/ask_weather.pcm');
const backch = readFileSync('test/fixtures/backchannel.pcm');
const barge = readFileSync('test/fixtures/barge.pcm');

function writeWav(filePath: string, pcm48kMono: Buffer, sampleRate = 48000) {
  const header = Buffer.alloc(44);
  const dataLen = pcm48kMono.length;
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + dataLen, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // Mono
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(dataLen, 40);
  writeFileSync(filePath, Buffer.concat([header, pcm48kMono]));
}

const t0 = performance.now();
const nowMs = () => Math.round(performance.now() - t0);
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));

interface RunCapture {
  id: string;
  turnId: string;
  startedAt: number;
  afterSpeechEndMs?: number;
  text: string;
  interruptedText?: string;
  chunks: Buffer[];
}

const report: Record<string, any> = {
  speakerId,
  events: [] as any[],
  transcripts: [] as any[],
  cards: [] as any[],
  tools: [] as any[],
  runs: [] as any[],
  metrics: {} as Record<string, any>,
};

let ready = false;
let speechEndAt = 0;
let bargeStartAt = 0;
let backchannelStartAt = 0;
let backchannelStoppedPlayback = false;
let currentRun: RunCapture | null = null;
const runsMap = new Map<string, RunCapture>();
let playing: { run: string; turn: string; until: number } | null = null;
let pendingCtx: any = null;
let firstToolRun = '';
let answerAudioAt = 0;

const ws = new WebSocket(`${url}?model=duplex-live-1`, {
  headers: key ? { Authorization: 'Bearer ' + key } : {},
});

ws.on('message', (raw, binary) => {
  if (binary) {
    const buf = Buffer.from(raw as Buffer);
    if (pendingCtx) {
      const r = runsMap.get(pendingCtx.run_id);
      if (r) r.chunks.push(buf);
    }
    const ms = (buf.length / 96000) * 1000;
    if (pendingCtx && playing && pendingCtx.run_id === playing.run) {
      const start = Math.max(performance.now(), playing.until);
      playing.until = start + ms;
      const c = pendingCtx;
      setTimeout(() => {
        if (playing?.run === c.run_id && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ action: 'playback.chunk.completed', run_id: c.run_id, turn_id: c.turn_id, chunk_id: c.chunk_id }));
        }
      }, Math.max(0, playing.until - performance.now()));
    }
    return;
  }

  const ev = JSON.parse(raw.toString());
  const d = ev.data ?? {};
  const rel = nowMs();

  switch (ev.action) {
    case 'session_attached':
      report.session = d;
      break;
    case 'session.updated':
      ready = !d.error;
      if (d.error) report.setupError = d.error;
      break;
    case 'input.speech.started':
      if (bargeStartAt && !report.metrics.bargeVadMs) {
        report.metrics.bargeVadMs = Math.round(performance.now() - bargeStartAt);
      }
      break;
    case 'input.transcript.updated':
      if (bargeStartAt && !report.metrics.bargeFirstPartialMs) {
        report.metrics.bargeFirstPartialMs = Math.round(performance.now() - bargeStartAt);
        report.metrics.bargeFirstPartialText = d.text;
      }
      if ( speechEndAt && !report.metrics.turn1LastPartial ) {
        // track latest partial
      }
      break;
    case 'input.transcript.done': {
      const afterEnd = speechEndAt ? Math.round(performance.now() - speechEndAt) : null;
      report.transcripts.push({ t: rel, turn: d.turn, text: d.text, afterSpeechEndMs: afterEnd });
      if (!report.metrics.asrFinalMs && afterEnd !== null) {
        report.metrics.asrFinalMs = afterEnd;
        report.metrics.asrTurn1Text = d.text;
      } else if (bargeStartAt && !report.metrics.bargeAsrFinalMs && afterEnd !== null) {
        report.metrics.bargeAsrFinalMs = afterEnd;
        report.metrics.asrTurn2Text = d.text;
      }
      console.log(`[${rel}ms] USER (${afterEnd}ms after speech end): ${d.text}`);
      break;
    }
    case 'response.audio.started': {
      const afterEnd = speechEndAt ? Math.round(performance.now() - speechEndAt) : undefined;
      const rc: RunCapture = { id: d.run_id, turnId: d.turn_id, startedAt: rel, afterSpeechEndMs: afterEnd, text: '', chunks: [] };
      runsMap.set(d.run_id, rc);
      currentRun = rc;
      playing = { run: d.run_id, turn: d.turn_id, until: performance.now() };
      if (!report.metrics.firstAckAudioMs && afterEnd !== undefined) {
        report.metrics.firstAckAudioMs = afterEnd;
      } else if (bargeStartAt && !report.metrics.postBargeFirstAudioMs && afterEnd !== undefined) {
        report.metrics.postBargeFirstAudioMs = afterEnd;
      }
      if (firstToolRun && d.run_id !== firstToolRun && !answerAudioAt) {
        answerAudioAt = performance.now();
        report.metrics.toolResultToAudioMs = Math.round(performance.now() - (report.metrics._toolReplySentAt || performance.now()));
      }
      console.log(`[${rel}ms] AI AUDIO STARTED run=${d.run_id} (afterSpeechEnd=${afterEnd ?? '-'}ms)`);
      speechEndAt = 0;
      break;
    }
    case 'response.audio.context':
      pendingCtx = d;
      break;
    case 'output.transcript.updated':
    case 'output.transcript.done': {
      const r = runsMap.get(d.run_id);
      if (r) r.text = d.text;
      if (ev.action === 'output.transcript.done') {
        console.log(`[${rel}ms] AI TEXT DONE run=${d.run_id}: ${d.text}`);
      }
      break;
    }
    case 'response.card':
      report.cards.push({ t: rel, card: d.card });
      console.log(`[${rel}ms] CARD PUSHED: ${d.card?.title}`);
      break;
    case 'response.audio.done':
      if (playing?.run === d.run_id) {
        const p = playing;
        setTimeout(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ action: 'playback.completed', run_id: p.run, turn_id: p.turn }));
          }
        }, Math.max(0, p.until - performance.now()));
      }
      break;
    case 'response.audio.stop':
      if (backchannelStartAt && !bargeStartAt) {
        backchannelStoppedPlayback = true;
      }
      if (bargeStartAt && !report.metrics.bargeStopMs) {
        report.metrics.bargeStopMs = Math.round(performance.now() - bargeStartAt);
      }
      if (playing && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ action: 'playback.stopped', run_id: playing.run, turn_id: playing.turn, played_audio_ms: 0 }));
      }
      playing = null;
      console.log(`[${rel}ms] AUDIO STOP reason=${d.reason} bargeStopMs=${report.metrics.bargeStopMs ?? '-'}`);
      break;
    case 'response.interrupted': {
      const r = runsMap.get(d.run_id);
      if (r) r.interruptedText = d.text;
      report.metrics.interruptedHeardText = d.text;
      console.log(`[${rel}ms] INTERRUPTED heard="${d.text}"`);
      break;
    }
    case 'response.ended':
      if (currentRun?.id === d.run_id) currentRun = null;
      break;
    case 'response.function_call_arguments.done':
      report.tools.push({ t: rel, name: d.name, arguments: d.arguments, input_turn: d.input_turn });
      if (!firstToolRun) firstToolRun = d.response_id ?? d.run_id ?? currentRun?.id ?? 'unknown';
      console.log(`[${rel}ms] TOOL CALL: ${d.name}(${d.arguments})`);
      setTimeout(() => {
        report.metrics._toolReplySentAt = performance.now();
        ws.send(JSON.stringify({
          action: 'conversation.item.create',
          item: {
            type: 'function_call_output',
            call_id: d.call_id,
            output: JSON.stringify({
              city: d.arguments?.includes('杭州') ? '杭州' : '上海',
              date: '明天',
              weather: d.arguments?.includes('杭州') ? '晴转多云' : '多云转晴',
              high: d.arguments?.includes('杭州') ? 21 : 19,
              low: d.arguments?.includes('杭州') ? 12 : 11,
              aqi: 38,
              wind: '微风2级',
            }),
          },
        }));
      }, 200);
      break;
    case 'conversation.item.created':
      ws.send(JSON.stringify({ action: 'response.create', response: { call_ids: [d.item.call_id] } }));
      break;
    case 'error':
      report.events.push({ t: rel, error: d.error });
      console.error(`[${rel}ms] ERROR:`, d.error);
      break;
  }
});

async function streamPcm(pcm: Buffer, label: string) {
  console.log(`[${nowMs()}ms] >>> STREAM USER AUDIO: ${label} (${Math.round(pcm.length / 32)}ms)`);
  for (let i = 0; i < pcm.length; i += 640) {
    const f = Buffer.alloc(640);
    pcm.copy(f, 0, i, Math.min(i + 640, pcm.length));
    ws.send(f);
    await sleep(20);
  }
}

async function silence(ms: number) {
  for (let i = 0; i < ms / 20; i++) {
    ws.send(Buffer.alloc(640));
    await sleep(20);
  }
}

const waitUntil = async (pred: () => boolean, timeoutMs: number) => {
  const end = performance.now() + timeoutMs;
  while (!pred() && performance.now() < end) await silence(40);
  return pred();
};

ws.on('open', async () => {
  ws.send(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: 'local' }));
  await sleep(200);
  ws.send(JSON.stringify({ action: 'change_voice', voice_name: speakerId }));
  ws.send(JSON.stringify({
    action: 'session.update',
    session: {
      cards: true,
      persona: { name: 'Vivic', prompt: '你是 Vivic，温暖利落的语音助手，有数字和天气对比时顺手调用 show_card 推卡片，口头回答控制在两三句话。' },
      tools: [{
        type: 'function',
        name: 'get_weather',
        description: '查询某个城市某天的天气',
        parameters: { type: 'object', properties: { city: { type: 'string' }, date: { type: 'string' } }, required: ['city'] },
        read_only: true,
      }],
    },
  }));

  await waitUntil(() => ready, 5000);
  await silence(600);

  // 1. User asks about Shanghai weather & running
  await streamPcm(ask, '帮我查一下明天上海的天气，然后说说适不适合跑步');
  speechEndAt = performance.now();

  // Wait until spoken answer after tool result has been playing for ~1.6s (or any long speech if model answered directly)
  await waitUntil(() => (answerAudioAt > 0 && performance.now() - answerAudioAt > 1600), 25000);

  // 2. Backchannel "嗯" while assistant is speaking -> should NOT stop playback
  if (playing) {
    backchannelStartAt = performance.now();
    await streamPcm(backch, '嗯（轻声附和，不应打断）');
    await silence(900);
    report.metrics.backchannelIgnored = !backchannelStoppedPlayback;
  }

  // 3. Real barge-in while assistant is speaking (or right after)
  bargeStartAt = performance.now();
  await streamPcm(barge, '等一下，我想问的是杭州');
  speechEndAt = performance.now();

  // Let post-barge tool call + spoken answer finish
  await silence(14000);

  // Save WAV files and summary JSON
  let idx = 0;
  for (const r of runsMap.values()) {
    const pcm = Buffer.concat(r.chunks);
    const wavName = `run_${++idx}_${r.id}.wav`;
    if (pcm.length > 0) writeWav(join(outDir, wavName), pcm, 48000);
    report.runs.push({
      index: idx,
      id: r.id,
      afterSpeechEndMs: r.afterSpeechEndMs,
      audioDurationMs: Math.round((pcm.length / 96000) * 1000),
      text: r.text,
      interruptedText: r.interruptedText,
      wavFile: pcm.length > 0 ? wavName : null,
    });
  }
  delete report.metrics._toolReplySentAt;
  writeFileSync(join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log('\n=== BENCHMARK SUMMARY ===');
  console.log(JSON.stringify(report.metrics, null, 2));
  ws.close();
});

ws.on('close', () => process.exit(0));
