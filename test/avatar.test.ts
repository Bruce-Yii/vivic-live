import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { spawn } from 'node:child_process';
import { WebSocket } from 'ws';
import {
  MarkExtractor,
  isExprMark,
  parseExprMark,
  formatCue,
  peekVisibleHead,
  stripMarks,
  unpackMarkedSegment,
} from '../src/text.ts';
import {
  AvatarHub,
  downsamplePcm16,
  encodeAvatarFrame,
  decodeAvatarFrame,
  type AvatarSidecarSocketLike,
  type AvatarClientSocketLike,
} from '../src/avatar.ts';
import { harness, llmText } from './helpers.ts';

const realFetch = globalThis.fetch;

class FakeSocket extends EventEmitter implements AvatarSidecarSocketLike, AvatarClientSocketLike {
  readyState = 1; // OPEN
  sent: Array<string | Buffer> = [];
  closed = false;

  send(data: string | Buffer, cb?: (err?: Error | null) => void): void {
    this.sent.push(data);
    cb?.(null);
  }
  close(): void {
    this.closed = true;
    this.readyState = 3;
    this.emit('close');
  }
}

test('MarkExtractor extracts [expr:...] and full-width 【expr：...】, drops invalid tags, keeps [[SILENT]]', () => {
  const ex = new MarkExtractor();
  const masked = ex.push('欸等等[expr:surprise]！你刚才') + ex.push('【expr：eye_roll】别管我[expr:not_real]啦') + ex.flush();
  const { text, marks } = unpackMarkedSegment(masked, ex.marks, []);
  assert.equal(text, '欸等等！你刚才别管我啦');
  assert.deepEqual(marks.map(m => m.mark), ['expr:surprise', 'expr:eye_roll']);
  assert.equal(isExprMark('expr:surprise'), true);
  assert.equal(parseExprMark('expr:eye_roll'), 'eye_roll');
  assert.equal(isExprMark('board_1'), false);
  // formatCue strips expr marks so LLM history never gets polluted
  assert.equal(formatCue('expr:smile'), '');
  assert.equal(formatCue('board_1'), '[cue:board_1]');

  // [[SILENT]] preceded by [expr:eye_roll] must still be detected cleanly; removed [expr:pout] drops silently
  const peek = peekVisibleHead('[expr:eye_roll][expr:pout][[SILENT]]');
  assert.equal(peek.head, '[[SILENT]]');
  assert.deepEqual(peek.marks, ['expr:eye_roll']);
  assert.equal(stripMarks('你好【expr：laugh】世界[expr:nod]'), '你好世界');
});

test('downsamplePcm16 converts 48k and 24k mono PCM16 to 16k and rejects unsupported rates', () => {
  const mkTone = (samples: number) => {
    const b = Buffer.alloc(samples * 2);
    for (let i = 0; i < samples; i++) b.writeInt16LE(Math.round(Math.sin(i / 5) * 10000), i * 2);
    return b;
  };
  assert.equal(downsamplePcm16(mkTone(480), 48_000).length, 160 * 2);
  assert.equal(downsamplePcm16(mkTone(240), 24_000).length, 160 * 2);
  assert.equal(downsamplePcm16(mkTone(160), 16_000).length, 160 * 2);
  assert.throws(() => downsamplePcm16(mkTone(100), 11_025));
});

test('encodeAvatarFrame and decodeAvatarFrame round-trip AVF1 binary frames and reject malformed input', () => {
  const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9]);
  const encoded = encodeAvatarFrame({ run_id: 'run_1', seq: 7, audio_ms: 280, mime: 'image/jpeg' }, jpeg);
  const { meta, payload } = decodeAvatarFrame(encoded);
  assert.deepEqual(meta, { run_id: 'run_1', seq: 7, audio_ms: 280, mime: 'image/jpeg' });
  assert.deepEqual(payload, jpeg);
  assert.throws(() => decodeAvatarFrame(Buffer.from('NOPE1234')));
});

test('AvatarHub enforces single-use session-bound tokens for /v1/avatar', () => {
  const hub = new AvatarHub({ enabled: true, url: '', gateTimeoutMs: 1000, maxActiveRuns: 1 });
  const tok = hub.issueToken('sess_a');
  assert.ok(tok.length >= 24);
  assert.equal(hub.consumeToken('sess_b', tok), false);
  assert.equal(hub.consumeToken('sess_a', 'wrong_token'), false);
  assert.equal(hub.consumeToken('sess_a', tok), true);
  // Replay must be rejected
  assert.equal(hub.consumeToken('sess_a', tok), false);
  hub.close();
});

test('AvatarHub enforces per-run GPU admission, frees on flush, relays AVF1 frames, and degrades on gate timeout', () => {
  let sidecar: FakeSocket | null = null;
  const hub = new AvatarHub(
    { enabled: true, url: 'ws://127.0.0.1:8765/ws', gateTimeoutMs: 500, maxActiveRuns: 1 },
    () => {
      sidecar = new FakeSocket();
      queueMicrotask(() => sidecar!.emit('open'));
      return sidecar;
    },
  );
  hub.connect();
  assert.ok(sidecar);
  // Trigger open synchronously for deterministic test
  (sidecar as FakeSocket).emit('open');

  const clientA = new FakeSocket();
  const clientB = new FakeSocket();
  const bridgeA = hub.bridgeFor('sess_a');
  const bridgeB = hub.bridgeFor('sess_b');
  bridgeA.bindClient(clientA);
  bridgeB.bindClient(clientB);

  // First run acquires the single GPU slot
  assert.equal(bridgeA.startRun('run_1', 'gta2_yujie'), true);
  // Second concurrent run must degrade cleanly without blocking audio
  assert.equal(bridgeB.startRun('run_2', 'gta2_yujie'), false);
  assert.equal(bridgeB.isDegraded('run_2'), true);
  assert.ok(clientB.sent.some(m => typeof m === 'string' && m.includes('concurrency_busy')));

  // Gate waits until frame arrives, resets gateStartedAt on ready, then degrades only if a single wait exceeds timeout
  assert.equal(bridgeA.waitOrDegrade('run_1', 200, 1000), 'wait');
  const avf = encodeAvatarFrame({ run_id: 'run_1', seq: 5, audio_ms: 240, pts_ms: 200, mime: 'image/jpeg' }, Buffer.from([1, 2, 3]));
  (sidecar as FakeSocket).emit('message', avf, true);
  assert.equal(bridgeA.waitOrDegrade('run_1', 200, 1100), 'ready');
  assert.ok(clientA.sent.some(m => Buffer.isBuffer(m) && m.subarray(0, 4).toString('ascii') === 'AVF1'));

  // Later wait (>gateTimeoutMs after the first wait at t=1000) must start a fresh timer instead of instantly degrading
  assert.equal(bridgeA.waitOrDegrade('run_1', 800, 3000), 'wait');
  assert.equal(bridgeA.waitOrDegrade('run_1', 800, 3600), 'degraded');
  assert.equal(bridgeA.isDegraded('run_1'), true);
  assert.equal(bridgeA.waitOrDegrade('run_1', 9999, 3700), 'ready'); // never gates again

  // Now slot is free -> run_3 succeeds, and flushRun frees it immediately
  assert.equal(bridgeB.startRun('run_3', 'gta2_yujie'), true);
  bridgeB.flushRun('run_3');
  assert.equal(bridgeB.isActive('run_3'), false);
  assert.ok(clientB.sent.some(m => typeof m === 'string' && m.includes('"flush"')));
  assert.ok((sidecar as FakeSocket).sent.some(m => typeof m === 'string' && m.includes('"abort_run"')));

  hub.close();
});

test('RealtimeSession wires [expr:...] prompt, emits response.avatar.expr without leaking to TTS/cue/history', async t => {
  const hub = new AvatarHub({ enabled: true, url: '', gateTimeoutMs: 500, maxActiveRuns: 1 });
  t.after(() => {
    hub.close();
    globalThis.fetch = realFetch;
  });
  let turnCount = 0;
  const h = harness({
    llm: () => {
      turnCount++;
      if (turnCount === 1) return llmText('[expr:surprise]欸等等，【expr：eye_roll】你真的要这么点呀！');
      return llmText('好的没问题。');
    },
  }, {
    env: { LIVE_AVATAR_ENABLED: '1' },
    avatarHub: hub,
  });
  t.after(() => h.session.close());

  // session_attached must announce avatar.available=true, enabled=false before opt-in, and a one-time token
  const attached = h.events.find(e => e.action === 'session_attached');
  assert.equal(attached?.data.avatar?.available, true);
  assert.equal(attached?.data.avatar?.enabled, false);
  assert.equal(typeof attached?.data.avatar?.token, 'string');

  // Enable avatar even with cues: false; verify session.updated succeeds without error and reflects enabled=true
  h.session.onText(JSON.stringify({
    action: 'session.update',
    session: { cues: false, avatar: { enabled: true, character: 'gta2_yujie' } },
  }));
  const updated = h.events.findLast(e => e.action === 'session.updated');
  assert.equal(updated?.data.error, '');
  assert.equal(updated?.data.avatar?.enabled, true);

  // Turn 1: user speech (via loud mic frames) triggers listen_focus, then LLM emits surprise + eye_roll
  const loud = Buffer.alloc(640);
  for (let i = 0; i < 320; i++) loud.writeInt16LE(i % 2 === 0 ? 12000 : -12000, i * 2);
  for (let k = 0; k < 6; k++) h.session.onBinary(loud);
  h.asr.say('我点了一杯全糖加双倍浓缩的冰拿铁', true);
  await h.waitFor('response.audio.done');

  const stateEvents = h.events.filter(e => e.action === 'response.avatar.state').map(e => e.data.state);
  assert.ok(stateEvents.includes('listen_focus'), `expected listen_focus in ${JSON.stringify(stateEvents)}`);

  const sysMsg = String(h.requests[0]?.messages?.[0]?.content ?? '');
  assert.match(sysMsg, /\[expr:/, 'systemPrompt should instruct LLM on [expr:...] when avatar is enabled');
  assert.doesNotMatch(sysMsg, /直接调用 change_voice/, 'avatar mode binds voice to character and must not tell LLM to call change_voice');
  const toolNames = (h.requests[0]?.tools ?? []).map((tool: any) => tool?.function?.name);
  assert.equal(toolNames.includes('change_voice'), false, 'avatar mode must not expose change_voice tool to LLM');

  const exprEvents = h.events.filter(e => e.action === 'response.avatar.expr').map(e => e.data.expr);
  assert.deepEqual(exprEvents, ['surprise', 'eye_roll']);
  assert.equal(h.events.filter(e => e.action === 'response.cue').length, 0, 'expr must never leak into response.cue');

  const spokenTts = h.ttsRequests.map(r => r.text).join('');
  assert.ok(!/expr|【|\[/.test(spokenTts), `TTS must not speak expr tags, got: ${spokenTts}`);

  // Turn 2: verify LLM history does NOT contain [expr:...] from turn 1
  h.asr.say('行吧那换成半糖', true);
  await h.waitFor('response.audio.done', 2);
  const historyStr = JSON.stringify(h.requests[1]?.messages?.slice(1) ?? []);
  assert.ok(!/expr:/.test(historyStr), `LLM history must strip expr tags, got: ${historyStr}`);
});

test('server exposes /video, /avatar-assets (with traversal guard) and enforces single-use /v1/avatar WS auth', async t => {
  const port = 18978 + Math.floor(Math.random() * 400);
  const srv = spawn('node', ['src/server.ts'], {
    cwd: process.cwd(),
    env: {
      ...process.env,
      HOST: '127.0.0.1',
      PORT: String(port),
      LIVE_DEV_OPEN: '1',
      LIVE_ASR_PROVIDER: 'local',
      LIVE_TTS_PROVIDER: 'local',
      LIVE_LLM_BASE_URL: 'http://127.0.0.1:11434/v1',
      LIVE_AVATAR_ENABLED: '1',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  t.after(() => srv.kill('SIGTERM'));

  // Wait for /healthz
  let ready = false;
  for (let i = 0; i < 40; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/healthz`);
      if (r.ok) { ready = true; break; }
    } catch { /* retry */ }
    await new Promise(r => setTimeout(r, 150));
  }
  assert.equal(ready, true, 'server should start cleanly');

  const videoRes = await fetch(`http://127.0.0.1:${port}/video`);
  assert.equal(videoRes.status, 200);
  const videoHtml = await videoRes.text();
  assert.match(videoHtml, /id="stage"\s+width="576"\s+height="1024"/, 'stage canvas must be 576x1024 (9:16) for seamless Flow+FlashHead alignment');
  assert.doesNotMatch(videoHtml, /id="voiceSelect"/, 'voice must be bound to character with no dropdown');
  assert.doesNotMatch(videoHtml, /id="optVisionUpload"[^>]*checked/, 'camera AI vision upload must default OFF');
  assert.doesNotMatch(videoHtml, /导出聊天记录/, 'chat export must be removed');
  assert.match(videoHtml, /id="recMode"/, 'local recording mode selector must exist');

  const charsRes = await fetch(`http://127.0.0.1:${port}/avatar-assets/characters.json`);
  assert.equal(charsRes.status, 200);
  const manifestRes = await fetch(`http://127.0.0.1:${port}/avatar-assets/gta2_yujie/manifest.json`);
  assert.equal(manifestRes.status, 200);
  const manifest = await manifestRes.json() as {
    size?: number;
    clips: Record<string, { file: string; width?: number; height?: number; source?: string }>;
  };
  assert.equal('size' in manifest, false, 'manifest must not retain stale top-level square size field');
  assert.equal('expr_pout' in manifest.clips, false, 'removed expr_pout must not appear in manifest');
  assert.equal(Object.keys(manifest.clips).length, 9, 'gta2_yujie manifest must include all 9 approved clips');
  const flowKeys = ['think_glance', 'expr_laugh', 'expr_surprise', 'expr_eyeroll', 'expr_note_down'];
  for (const [k, spec] of Object.entries(manifest.clips)) {
    assert.ok(spec.width && spec.height && spec.source, `clip ${k} must declare width/height/source`);
    if (flowKeys.includes(k)) {
      assert.equal(spec.width, 576, `Flow clip ${k} width must be 576`);
      assert.equal(spec.height, 1024, `Flow clip ${k} height must be 1024`);
      assert.equal(spec.source, 'gflow_omni_1_2_flash', `Flow clip ${k} source must be gflow_omni_1_2_flash`);
    }
    const clipRes = await fetch(`http://127.0.0.1:${port}/avatar-assets/gta2_yujie/${spec.file}`, { method: 'HEAD' });
    assert.equal(clipRes.status, 200, `clip ${k} (${spec.file}) must be served`);
    assert.equal(clipRes.headers.get('accept-ranges'), 'bytes', `clip ${k} must advertise Accept-Ranges`);
    assert.ok(Number(clipRes.headers.get('content-length') || 0) > 1024, `clip ${k} must be non-empty`);
  }
  // Verify HTTP 206 Partial Content Range support (required by iOS Safari <video>) and 416 guard
  const rangeRes = await fetch(`http://127.0.0.1:${port}/avatar-assets/gta2_yujie/expr_laugh.mp4`, {
    headers: { Range: 'bytes=0-1023' },
  });
  assert.equal(rangeRes.status, 206, 'MP4 Range request must return 206 Partial Content');
  assert.match(rangeRes.headers.get('content-range') || '', /^bytes 0-1023\/\d+$/);
  const rangeBuf = Buffer.from(await rangeRes.arrayBuffer());
  assert.equal(rangeBuf.length, 1024);
  const badRangeRes = await fetch(`http://127.0.0.1:${port}/avatar-assets/gta2_yujie/expr_laugh.mp4`, {
    headers: { Range: 'bytes=99999999-' },
  });
  assert.equal(badRangeRes.status, 416, 'out-of-bounds Range request must return 416');

  const travRes = await fetch(`http://127.0.0.1:${port}/avatar-assets/..%2Fpackage.json`);
  assert.equal(travRes.status, 403);

  // Connect /v1/realtime -> attach_session -> get one-time avatar.token
  const rt = new WebSocket(`ws://127.0.0.1:${port}/v1/realtime?model=duplex-live-1`, ['realtime']);
  t.after(() => rt.terminate());
  const attached: any = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timeout waiting for session_attached')), 5000);
    rt.on('open', () => rt.send(JSON.stringify({ action: 'attach_session' })));
    rt.on('message', raw => {
      const ev = JSON.parse(String(raw));
      if (ev.action === 'session_attached') { clearTimeout(timer); resolve(ev.data); }
    });
    rt.on('error', err => { clearTimeout(timer); reject(err); });
  });
  assert.equal(attached.avatar?.available, true);
  assert.equal(attached.avatar?.enabled, false);
  assert.ok(attached.session_id && attached.avatar?.token);

  // First /v1/avatar upgrade with valid token must succeed
  const av1 = new WebSocket(`ws://127.0.0.1:${port}/v1/avatar?session=${encodeURIComponent(attached.session_id)}&token=${encodeURIComponent(attached.avatar.token)}`);
  t.after(() => av1.terminate());
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timeout opening /v1/avatar')), 5000);
    av1.on('open', () => { clearTimeout(timer); resolve(); });
    av1.on('error', err => { clearTimeout(timer); reject(err); });
  });

  // Replaying the exact same single-use token must fail with 401
  const av2 = new WebSocket(`ws://127.0.0.1:${port}/v1/avatar?session=${encodeURIComponent(attached.session_id)}&token=${encodeURIComponent(attached.avatar.token)}`);
  t.after(() => av2.terminate());
  const status2 = await new Promise<number>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timeout waiting for 401 replay rejection')), 5000);
    av2.on('unexpected-response', (_req, res) => { clearTimeout(timer); resolve(res.statusCode ?? 0); });
    av2.on('open', () => { clearTimeout(timer); reject(new Error('replayed token should not open')); });
    av2.on('error', () => { /* expected after unexpected-response */ });
  });
  assert.equal(status2, 401);

  // Closing a /v1/realtime session must purge its unused one-time token (must return 401)
  const rt2 = new WebSocket(`ws://127.0.0.1:${port}/v1/realtime?model=duplex-live-1`, ['realtime']);
  t.after(() => rt2.terminate());
  const attached2: any = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timeout waiting for session_attached #2')), 5000);
    rt2.on('open', () => rt2.send(JSON.stringify({ action: 'attach_session' })));
    rt2.on('message', raw => {
      const ev = JSON.parse(String(raw));
      if (ev.action === 'session_attached') { clearTimeout(timer); resolve(ev.data); }
    });
    rt2.on('error', err => { clearTimeout(timer); reject(err); });
  });
  await new Promise<void>(resolve => {
    rt2.once('close', () => resolve());
    rt2.close();
  });
  await new Promise(r => setTimeout(r, 80));
  const avClosed = new WebSocket(`ws://127.0.0.1:${port}/v1/avatar?session=${encodeURIComponent(attached2.session_id)}&token=${encodeURIComponent(attached2.avatar.token)}`);
  t.after(() => avClosed.terminate());
  const statusClosed = await new Promise<number>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timeout waiting for 401 after close')), 5000);
    avClosed.on('unexpected-response', (_req, res) => { clearTimeout(timer); resolve(res.statusCode ?? 0); });
    avClosed.on('open', () => { clearTimeout(timer); reject(new Error('closed session token should not open')); });
    avClosed.on('error', () => { /* expected */ });
  });
  assert.equal(statusClosed, 401);
});

test('default server (LIVE_AVATAR_ENABLED=0) omits avatar field and never emits response.avatar.expr even with cues enabled', async t => {
  t.after(() => { globalThis.fetch = realFetch; });
  const h = harness({
    llm: () => llmText('[expr:smile]你好呀'),
  });
  t.after(() => h.session.close());

  const attached = h.events.find(e => e.action === 'session_attached');
  assert.equal('avatar' in (attached?.data ?? {}), false);

  h.session.onText(JSON.stringify({ action: 'session.update', session: { cues: true } }));
  h.asr.say('你好', true);
  await h.waitFor('response.audio.done');

  assert.equal(h.events.filter(e => e.action === 'response.avatar.expr').length, 0);
  assert.equal(h.events.filter(e => e.action === 'response.avatar.state').length, 0);
});

test('RealtimeSession sends end_run on ttsDone so short (<640ms) replies never deadlock the video gate', async t => {
  let sidecar: FakeSocket | null = null;
  let bufferedAudioBytes = 0;
  let activeRunId = '';
  let sawEndRun = false;
  let seq = 0;
  const emitFramesUpTo = (totalMs: number) => {
    if (!sidecar || !activeRunId) return;
    const frames = Math.ceil(totalMs / 40);
    for (let i = seq; i < frames; i++) {
      const audioMs = (i + 1) * 40;
      const avf = encodeAvatarFrame({ run_id: activeRunId, seq: i, audio_ms: audioMs, pts_ms: i * 40, mime: 'image/jpeg' }, Buffer.from([0xff, 0xd8, 0xff, 0xd9]));
      sidecar.emit('message', avf, true);
    }
    seq = Math.max(seq, frames);
  };
  const hub = new AvatarHub(
    { enabled: true, url: 'ws://127.0.0.1:8765/ws', gateTimeoutMs: 400, maxActiveRuns: 1 },
    () => {
      const sock = new FakeSocket();
      const origSend = sock.send.bind(sock);
      sock.send = (data: string | Buffer, cb?: (err?: Error | null) => void) => {
        origSend(data, cb);
        if (typeof data === 'string') {
          const msg = JSON.parse(data);
          if (msg.type === 'start_run') { activeRunId = msg.run_id; bufferedAudioBytes = 0; seq = 0; }
          else if (msg.type === 'end_run' && msg.run_id === activeRunId) {
            sawEndRun = true;
            // Sidecar flushes remaining <640ms tail only after receiving end_run
            const totalMs = Math.ceil((bufferedAudioBytes / 32) + 40);
            queueMicrotask(() => emitFramesUpTo(totalMs));
          }
        } else if (Buffer.isBuffer(data)) {
          bufferedAudioBytes += data.length;
          // Simulate FlashHead 640ms (20480 bytes @ 16kHz PCM16) chunk threshold
          const fullChunks = Math.floor(bufferedAudioBytes / 20480);
          if (fullChunks > 0) queueMicrotask(() => emitFramesUpTo(fullChunks * 640));
        }
      };
      sidecar = sock;
      return sock;
    },
  );
  hub.connect();
  (sidecar as unknown as FakeSocket).emit('open');
  t.after(() => {
    hub.close();
    globalThis.fetch = realFetch;
  });

  // 3 * 100ms = 300ms (< 640ms chunk threshold) — previously deadlocked until gateTimeoutMs!
  const h = harness({
    llm: () => llmText('好的！'),
    ttsChunks: 3,
  }, {
    env: { LIVE_AVATAR_ENABLED: '1', LIVE_AVATAR_URL: 'ws://127.0.0.1:8765/ws', LIVE_AVATAR_GATE_TIMEOUT_MS: '400' },
    avatarHub: hub,
  });
  t.after(() => h.session.close());

  const clientSock = new FakeSocket();
  const attached = h.events.find(e => e.action === 'session_attached');
  hub.bridgeFor(attached.data.session_id).bindClient(clientSock);
  h.session.onText(JSON.stringify({ action: 'session.update', session: { avatar: { enabled: true, character: 'gta2_yujie' } } }));

  const t0 = Date.now();
  h.asr.say('收到吗', true);
  const doneEvents = await h.waitFor('response.audio.done', 1, 2000);
  const elapsedMs = Date.now() - t0;
  assert.equal(doneEvents.length, 1, 'short reply must finish cleanly without deadlocking');
  assert.ok(elapsedMs < 400, `short reply must finish well before gateTimeoutMs=400, took ${elapsedMs}ms`);
  assert.equal(sawEndRun, true, 'sidecar must receive end_run as soon as ttsDone is set');
  assert.equal(
    clientSock.sent.some(m => typeof m === 'string' && m.includes('gate_timeout')),
    false,
    'short reply must NOT hit gate_timeout degradation',
  );
});

test('avatar mode strictly binds character voice and blocks both client change_voice and local auto-remediation', async t => {
  const hub = new AvatarHub({ enabled: true, url: '', gateTimeoutMs: 500, maxActiveRuns: 1 });
  t.after(() => {
    hub.close();
    globalThis.fetch = realFetch;
  });

  // 1) Volc mode: session.update with character binds 5号思思 automatically; client change_voice is rejected
  const hv = harness({ llm: () => llmText('我一直是这个声音哦。') }, {
    env: { LIVE_AVATAR_ENABLED: '1' },
    avatarHub: hub,
  });
  t.after(() => hv.session.close());
  hv.session.onText(JSON.stringify({ action: 'session.update', session: { avatar: { enabled: true, character: 'gta2_yujie' } } }));
  const boundEv = hv.events.find(e => e.action === 'voice_changed');
  assert.equal(boundEv?.data.name, 'multi_female_shuangkuaisisi_v3_uranus_bigtts');

  hv.session.onText(JSON.stringify({ action: 'change_voice', voice_name: 'multi_female_vv_v3_uranus_bigtts' }));
  const errEv = hv.events.findLast(e => e.action === 'error');
  assert.equal(errEv?.data?.error?.code, 'invalid_public_request');

  // 2) Local TTS + full mode: LLM claiming "已换成男声" must NOT trigger auto-remediation voice switch
  const origLocalFetch = globalThis.fetch;
  const hl = harness({ llm: () => llmText('好的，已换成男声。') }, {
    env: { LIVE_AVATAR_ENABLED: '1', LIVE_TTS_PROVIDER: 'local', LIVE_TTS_LOCAL_URL: 'http://127.0.0.1:18100' },
    avatarHub: hub,
  });
  const hlHarnessFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string, init: any) => {
    if (String(url).includes('127.0.0.1:18100')) {
      const pcm = Buffer.alloc(9600, 1);
      return new Response(pcm, { status: 200, headers: { 'Content-Type': 'application/octet-stream' } });
    }
    return hlHarnessFetch(url, init);
  }) as typeof fetch;
  t.after(() => { hl.session.close(); globalThis.fetch = origLocalFetch; });

  hl.session.onText(JSON.stringify({ action: 'session.update', session: { avatar: { enabled: true, character: 'gta2_yujie' } } }));
  hl.asr.say('帮我换成男声', true);
  await hl.waitFor('response.audio.done');

  const localSys = String(hl.requests[0]?.messages?.[0]?.content ?? '');
  assert.doesNotMatch(localSys, /立即调用 change_voice/);
  const localTools = (hl.requests[0]?.tools ?? []).map((tool: any) => tool?.function?.name);
  assert.equal(localTools.includes('change_voice'), false);
  assert.equal(hl.events.filter(e => e.action === 'voice_changed').length, 0, 'local auto-remediation must NOT switch voice in avatar mode');
});
