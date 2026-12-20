import assert from 'node:assert/strict';
import { on, once } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { createServer, Server, type IncomingMessage } from 'node:http';
import net from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { duplexPair } from 'node:stream';
import { test, type TestContext } from 'node:test';
import tls from 'node:tls';
import { setImmediate as nextTick } from 'node:timers/promises';
import { WebSocketServer, WebSocket } from 'ws';
import { benchmark, decodeWav } from '../scripts/asr-bench.ts';
import { loadConfig } from '../src/config.ts';
import { InstallTrials } from '../src/installTrial.ts';
import { BailianStreamingAsr } from '../src/providers/bailianAsr.ts';
import { wavFromPcm } from '../src/providers/deepseekAsr.ts';
import type { AsrUtterance } from '../src/providers/volcAsr.ts';
import { RealtimeSession } from '../src/session.ts';

// Real HTTP upgrade and ws framing over an in-process socket pair. No ports or credentials needed.
function connectInMemory(server: Server) {
  const [client, peer] = duplexPair();
  peer.on('close', () => client.destroy());
  client.on('close', () => peer.destroy());
  server.emit('connection', peer);
  return client;
}

function fakeDashScope(t: TestContext) {
  const http = createServer();
  const server = new WebSocketServer({ server: http });
  t.mock.method(tls, 'connect', (options: tls.ConnectionOptions) => {
    assert.equal(options.host, 'dashscope.aliyuncs.com');
    return connectInMemory(http);
  });
  t.after(() => { for (const ws of server.clients) ws.terminate(); server.close(); });
  return new Promise<ReturnType<typeof observePeer>>(resolve => {
    server.once('connection', (ws, req) => resolve(observePeer(ws, req)));
  });
}

function observePeer(ws: WebSocket, req: IncomingMessage) {
  assert.equal(req.url, '/api-ws/v1/inference');
  assert.equal(req.headers.authorization, 'bearer test');
  const messages = on(ws, 'message');
  let received = 0;
  ws.on('message', () => received++);
  const frame = async () => {
    const { value } = await messages.next();
    assert.ok(value, 'expected a WebSocket frame');
    return { data: value[0] as Buffer, binary: value[1] as boolean };
  };
  const command = async () => {
    const { data, binary } = await frame();
    assert.equal(binary, false);
    return JSON.parse(data.toString());
  };
  const event = (id: string, name: string, payload = {}, extraHeader = {}) => ws.send(JSON.stringify({
    header: { task_id: id, event: name, ...extraHeader }, payload,
  }));
  return { ws, frame, command, event, get received() { return received; } };
}

const cfg = (env = {}) => loadConfig({ DASHSCOPE_API_KEY: 'test', LIVE_TTS_PROVIDER: 'local', ...env });

test('百炼在 task-started 后分帧发送，返回 partial 和 final，收到 task-finished 后才关闭', { timeout: 3000 }, async t => {
  const connect = fakeDashScope(t);
  const asr = new BailianStreamingAsr(cfg().bailian);
  const utterances: AsrUtterance[] = [];
  asr.on('utterance', u => utterances.push(u));
  const audio = Buffer.alloc(6800, 7);
  asr.start();
  asr.push(audio.subarray(0, 600));
  asr.push(audio.subarray(600));
  const peer = await connect;
  const run = await peer.command();
  const id = run.header.task_id;
  assert.match(id, /^[a-f0-9]{32}$/);
  assert.deepEqual(run, {
    header: { action: 'run-task', task_id: id, streaming: 'duplex' },
    payload: {
      task_group: 'audio', task: 'asr', function: 'recognition', model: 'fun-asr-realtime',
      parameters: { format: 'pcm', sample_rate: 16000, heartbeat: true }, input: {},
    },
  });
  await nextTick();
  assert.equal(peer.received, 1);
  assert.equal(asr.audioMs, 0);
  peer.event(id, 'task-started');
  for (let i = 0; i < 2; i++) {
    const { data, binary } = await peer.frame();
    assert.equal(binary, true);
    assert.deepEqual(data, audio.subarray(i * 3200, (i + 1) * 3200));
  }
  const sentence = (text: string, end: boolean) => ({ output: { sentence: {
    text, sentence_id: 2, sentence_end: end, begin_time: 10, end_time: end ? 180 : null,
  } } });
  peer.event(id, 'result-generated', sentence('你', false));
  peer.event(id, 'result-generated', sentence('你好', true));
  asr.finish();
  asr.finish();
  asr.push(Buffer.alloc(3200));
  const tail = await peer.frame();
  assert.equal(tail.binary, true);
  assert.deepEqual(tail.data, audio.subarray(6400));
  assert.equal(asr.audioMs, 212.5);
  assert.deepEqual(await peer.command(), {
    header: { action: 'finish-task', task_id: id, streaming: 'duplex' }, payload: { input: {} },
  });
  assert.equal(asr.isClosed, false);
  const closed = once(asr, 'close');
  peer.event(id, 'task-finished');
  await closed;
  assert.equal(asr.isClosed, true);
  assert.deepEqual(utterances.map(u => [u.key, u.text, u.definite, u.startMs]), [
    ['2', '你', false, 10], ['2', '你好', true, 10],
  ]);
  assert.equal(utterances[1].endMs, 180);
  assert.equal(peer.received, 5);
});

test('握手期间结束输入仍发送尾帧，模型和热词沿用配置', { timeout: 3000 }, async t => {
  const connect = fakeDashScope(t);
  const asr = new BailianStreamingAsr(cfg({
    LIVE_BAILIAN_ASR_MODEL: 'paraformer-realtime-v2',
    LIVE_BAILIAN_VOCABULARY_ID: 'words',
    LIVE_BAILIAN_MAX_SENTENCE_SILENCE: '350',
  }).bailian);
  asr.start();
  asr.push(Buffer.alloc(640, 42));
  asr.finish();
  const peer = await connect;
  const run = await peer.command();
  assert.equal(run.payload.model, 'paraformer-realtime-v2');
  assert.equal(run.payload.parameters.vocabulary_id, 'words');
  assert.equal(run.payload.parameters.semantic_punctuation_enabled, false);
  assert.equal(run.payload.parameters.max_sentence_silence, 350);
  peer.event(run.header.task_id, 'task-started');
  assert.deepEqual((await peer.frame()).data, Buffer.alloc(640, 42));
  assert.equal((await peer.command()).header.action, 'finish-task');
  const closed = once(asr, 'close');
  peer.event(run.header.task_id, 'task-finished');
  await closed;
});

test('密钥在上游握手期间停用时，已缓冲的麦克风帧也不发送', { timeout: 3000 }, async t => {
  const connect = fakeDashScope(t);
  let active = true;
  const asr = new BailianStreamingAsr(cfg().bailian, () => {
    if (!active) asr.cancel();
    return active;
  });
  asr.start();
  asr.push(Buffer.alloc(6400));
  const peer = await connect;
  const { header } = await peer.command();
  const closed = once(asr, 'close');
  active = false;
  peer.event(header.task_id, 'task-started');
  await closed;
  await nextTick();
  assert.equal(asr.audioMs, 0);
  assert.equal(peer.received, 1);
});

test('会话在握手期间关闭，已提交的任务正常结束，结算后不再发送音频', { timeout: 3000 }, async t => {
  const connect = fakeDashScope(t);
  const asr = new BailianStreamingAsr(cfg().bailian);
  asr.start();
  asr.push(Buffer.alloc(3200));
  const peer = await connect;
  const { header } = await peer.command();
  asr.close();
  peer.event(header.task_id, 'task-started');
  assert.equal((await peer.command()).header.action, 'finish-task');
  const closed = once(asr, 'close');
  peer.event(header.task_id, 'task-finished');
  await closed;
  assert.equal(asr.audioMs, 0);
});

for (const failure of ['task-failed', '断线']) {
  test('百炼报告' + failure + '并只关闭一次', { timeout: 3000 }, async t => {
    const connect = fakeDashScope(t);
    const asr = new BailianStreamingAsr(cfg().bailian);
    const errors: Error[] = [];
    let closes = 0;
    asr.on('error', err => errors.push(err));
    const closed = new Promise<void>(resolve => asr.on('close', () => { closes++; resolve(); }));
    asr.start();
    const peer = await connect;
    const { header } = await peer.command();
    if (failure === 'task-failed') {
      peer.event(header.task_id, failure, {}, { error_code: 'BadVocabulary', error_message: 'missing vocabulary' });
    } else {
      const ready = once(asr, 'ready');
      peer.event(header.task_id, 'task-started');
      await ready;
      peer.ws.terminate();
    }
    await closed;
    asr.push(Buffer.alloc(640)); asr.finish(); asr.close();
    await nextTick();
    assert.equal(asr.isClosed, true);
    assert.equal(closes, 1);
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, failure === 'task-failed' ? /百炼.*BadVocabulary.*missing vocabulary/ : /百炼.*中断/);
  });
}

test('缺少百炼密钥时启动和会话选择均给出中文提示，离线档案只允许本地识别', () => {
  const missing = /百炼.*缺少密钥.*DASHSCOPE_API_KEY/;
  assert.throws(() => loadConfig({ LIVE_ASR_PROVIDER: 'bailian', DASHSCOPE_API_KEY: ' ' }), missing);
  assert.throws(() => new BailianStreamingAsr(loadConfig({}).bailian).start(), missing);
  assert.throws(() => cfg({ LIVE_LLM_PROFILE: 'sglang', LIVE_ASR_PROVIDER: 'bailian' }), /离线本地模式/);
  assert.equal(cfg({ LIVE_LLM_PROFILE: 'sglang' }).bailian.apiKey, '');
  assert.equal(cfg({ LIVE_ASR_PROVIDER: 'deepseek' }).asr.provider, 'deepseek');
  const messages: any[] = [];
  const session = new RealtimeSession(loadConfig({}), {
    sendJson: msg => messages.push(msg), sendBinary() {}, close() {},
  });
  session.onText(JSON.stringify({ action: 'attach_session', asr_provider: 'bailian' }));
  assert.match(messages[0].data.error.message, missing);
});

test('启用百炼时，缺省、空串和纯空白型号均使用默认型号，非空型号按白名单校验', () => {
  const env = { LIVE_ASR_PROVIDER: 'bailian' };
  for (const model of [undefined, '', ' \t\n ']) {
    assert.equal(cfg({ ...env, LIVE_BAILIAN_ASR_MODEL: model }).bailian.model, 'fun-asr-realtime');
  }
  assert.equal(cfg({ ...env, LIVE_BAILIAN_ASR_MODEL: 'paraformer-realtime-v2' }).bailian.model, 'paraformer-realtime-v2');
  for (const model of ['unknown', 'constructor']) {
    assert.throws(() => cfg({ ...env, LIVE_BAILIAN_ASR_MODEL: model }), /LIVE_BAILIAN_ASR_MODEL 仅支持 fun-asr-realtime、paraformer-realtime-v2/);
  }
});

test('sglang 和其他 ASR 均可在百炼型号留空或填错时启动', () => {
  for (const model of ['', ' \t ', 'unknown']) {
    const offline = loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_BAILIAN_ASR_MODEL: model });
    assert.equal(offline.asr.provider, 'local');
    const other = loadConfig({ LIVE_ASR_PROVIDER: 'deepseek', LIVE_BAILIAN_ASR_MODEL: model });
    assert.equal(other.asr.provider, 'deepseek');
  }
});

test('其他 ASR 不受百炼未知型号影响，会话实际选择百炼时才报错', () => {
  const messages: any[] = [];
  const session = new RealtimeSession(cfg({ LIVE_ASR_PROVIDER: 'deepseek', LIVE_BAILIAN_ASR_MODEL: 'unknown' }), {
    sendJson: msg => messages.push(msg), sendBinary() {}, close() {},
  });
  assert.equal(session.settledCost(), 0);
  session.onText(JSON.stringify({ action: 'attach_session', asr_provider: 'bailian' }));
  assert.match(messages[0].data.error.message, /LIVE_BAILIAN_ASR_MODEL 仅支持/);
});

test('长静音期间忽略心跳和空结果，恢复说话后同一任务仍返回识别结果', { timeout: 3000 }, async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const connect = fakeDashScope(t);
  const asr = new BailianStreamingAsr(cfg().bailian);
  const utterances: AsrUtterance[] = [];
  asr.on('utterance', u => utterances.push(u));
  asr.start();
  const peer = await connect;
  const run = await peer.command();
  const id = run.header.task_id;
  assert.equal(run.payload.parameters.heartbeat, true);
  const result = (sentence: object) => peer.event(id, 'result-generated', { output: { sentence } });
  const ready = once(asr, 'ready');
  peer.event(id, 'task-started');
  await ready;
  const speech = Buffer.alloc(3200, 7);
  asr.push(speech);
  assert.deepEqual((await peer.frame()).data, speech);
  result({ text: '你好', sentence_end: true });

  const silence = Buffer.alloc(3200);
  for (let frame = 1; frame <= 300; frame++) {
    t.mock.timers.tick(100);
    asr.push(silence);
    assert.deepEqual((await peer.frame()).data, silence);
    if (frame % 100 === 0) result({ heartbeat: true, sentence_end: true, text: '占位' });
  }
  peer.event(id, 'result-generated', {});
  result({ text: '', sentence_end: true });
  result({ text: '  ', sentence_end: true });
  asr.push(speech);
  assert.deepEqual((await peer.frame()).data, speech);
  result({ text: '我回来了', sentence_end: true });
  asr.finish();
  assert.equal((await peer.command()).header.action, 'finish-task');
  const closed = once(asr, 'close');
  peer.event(id, 'task-finished');
  await closed;
  assert.deepEqual(utterances.map(u => [u.key, u.text]), [['0', '你好'], ['1', '我回来了']]);
});

test('会话可从 DeepSeek 切至百炼，关闭时按实际发送秒数结算尾帧', { timeout: 3000 }, async t => {
  const connect = fakeDashScope(t);
  const messages: any[] = [];
  const session = new RealtimeSession(cfg({ LIVE_ASR_PROVIDER: 'deepseek', LIVE_USAGE_LOG: '/dev/null' }), {
    sendJson: msg => messages.push(msg), sendBinary() {}, close() {},
  });
  t.after(() => session.close());
  session.onText(JSON.stringify({ action: 'attach_session', asr_provider: 'bailian' }));
  assert.equal(messages[0].data.asr_provider, 'bailian');
  const peer = await connect;
  const { header } = await peer.command();
  session.onBinary(Buffer.alloc(3200 + 640));
  peer.event(header.task_id, 'task-started');
  await peer.frame();
  assert.ok(Math.abs(session.settledCost() - 0.000033) < 1e-12);
  session.close();
  assert.ok(Math.abs(session.settledCost() - 0.00033 * 0.12) < 1e-12);
  assert.equal((await peer.frame()).data.length, 640);
  assert.equal((await peer.command()).header.action, 'finish-task');
  const closed = once(peer.ws, 'close');
  peer.event(header.task_id, 'task-finished');
  await closed;
  assert.ok(Math.abs(session.settledCost() - 0.00033 * 0.12) < 1e-12);
});

test('安装试用到时发完尾帧，按 Paraformer 费率结清一次，断线时金额不变', { timeout: 4000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-bailian-trial-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  t.mock.property(process, 'env', {
    LIVE_DATA_DIR: dir, LIVE_USAGE_LOG: join(dir, 'usage.jsonl'),
    LIVE_ASR_PROVIDER: 'bailian', LIVE_BAILIAN_ASR_MODEL: 'paraformer-realtime-v2', DASHSCOPE_API_KEY: 'test',
    LIVE_TTS_PROVIDER: 'local', LIVE_LLM_API_KEY: 'test',
    INSTALL_TRIAL_ENABLED: '1', INSTALL_TRIAL_MAX_SESSION_SECONDS: '2', INSTALL_TRIAL_MAX_COST_YUAN: '0.000029',
  });
  t.mock.timers.enable({ apis: ['Date', 'setTimeout', 'setInterval'], now: Date.UTC(2026, 1, 1) });
  let live!: Server;
  t.mock.method(Server.prototype, 'listen', function (this: Server) { live = this; return this; });
  await import('../src/server.ts');
  t.mock.method(net, 'connect', () => connectInMemory(live));
  const db = new DatabaseSync(join(dir, 'duplex-live.db'));
  t.after(() => db.close());
  const trials = new InstallTrials(db);
  let ip = 0;
  for (const startup of ['到时前就绪', '到时后就绪', '启动超时']) {
    await t.test(startup, async sub => {
      const address = '192.0.2.' + ++ip;
      const issued = trials.issue(address);
      assert.ok('api_key' in issued.body);
      const settlements: (number | undefined)[] = [];
      const acquire = InstallTrials.prototype.acquire;
      sub.mock.method(InstallTrials.prototype, 'acquire', function (this: InstallTrials, ...args: Parameters<typeof acquire>) {
        const lease = acquire.call(this, ...args);
        assert.ok(!('code' in lease));
        const release = lease.release;
        lease.release = cost => { settlements.push(cost); return release(cost); };
        return lease;
      });
      const connect = fakeDashScope(sub);
      const client = new WebSocket('ws://localhost/v1/realtime?model=duplex-live-1', {
        headers: { authorization: 'Bearer ' + issued.body.api_key },
      });
      const events: any[] = [];
      const pong = Promise.withResolvers<void>();
      client.on('message', raw => {
        const event = JSON.parse(raw.toString());
        events.push(event);
        if (event.action === 'pong') pong.resolve();
      });
      const disconnected = once(client, 'close');
      await once(client, 'open');
      client.send(JSON.stringify({ action: 'attach_session' }));
      const peer = await connect;
      const upstreamClosed = once(peer.ws, 'close');
      const run = await peer.command();
      assert.equal(run.payload.model, 'paraformer-realtime-v2');
      const startTask = () => peer.event(run.header.task_id, 'task-started');
      const full = Buffer.alloc(3200, 7), tail = Buffer.alloc(800, 7);
      if (startup === '到时前就绪') startTask();
      client.send(Buffer.concat([full, tail]));
      client.send(JSON.stringify({ action: 'ping' }));
      await pong.promise;
      if (startup === '到时前就绪') assert.deepEqual((await peer.frame()).data, full);
      assert.equal(settlements.length, 0);
      t.mock.timers.tick(2000);
      if (startup !== '到时前就绪') {
        assert.equal(settlements.length, 0);
        client.send(full); // 已过截止时间，这一帧应被忽略。
        await nextTick();
      }
      if (startup === '启动超时') {
        t.mock.timers.tick(8000);
      } else {
        if (startup === '到时后就绪') {
          startTask();
          assert.deepEqual((await peer.frame()).data, full);
        }
        assert.deepEqual((await peer.frame()).data, tail);
        assert.equal((await peer.command()).header.action, 'finish-task');
        assert.equal(settlements.length, 1);
        peer.event(run.header.task_id, 'task-finished');
      }
      await Promise.all([disconnected, upstreamClosed]);
      const row = db.prepare(`SELECT t.cost_yuan, u.asr_ms, u.ended_at-u.started_at AS call_ms FROM install_trials t
        JOIN usage u ON u.tenant=t.id WHERE t.issued_ip=?`).get(address)!;
      const ms = startup === '启动超时' ? 0 : 125;
      assert.equal(row.call_ms, 2000);
      assert.equal(row.asr_ms, ms);
      assert.ok(Math.abs(Number(row.cost_yuan) - ms / 1000 * 0.00024) < 1e-12);
      assert.deepEqual(settlements, [row.cost_yuan]);
      const code = ms ? 'trial_exhausted' : 'trial_session_limit';
      assert.deepEqual(events.filter(e => e.action === 'session.closing').map(e => e.data.code), [code]);
    });
  }
});

test('基准按实时速度推流，用有声帧而非 WAV 尾部静音计时', { timeout: 4000 }, async t => {
  t.mock.property(process, 'env', { DASHSCOPE_API_KEY: 'test' });
  const connect = fakeDashScope(t);
  const audio = Buffer.concat([Buffer.alloc(3200, 8), Buffer.alloc(3200)]);
  const pcm = decodeWav(wavFromPcm(audio));
  assert.deepEqual(pcm, audio);
  const result = benchmark(pcm, 'bailian');
  const peer = await connect;
  const { header } = await peer.command();
  peer.event(header.task_id, 'task-started');
  await peer.frame();
  peer.event(header.task_id, 'result-generated', { output: { sentence: { text: '你' } } });
  await peer.frame();
  assert.equal((await peer.command()).header.action, 'finish-task');
  peer.event(header.task_id, 'result-generated', { output: { sentence: { text: '你好', sentence_end: true } } });
  peer.event(header.task_id, 'task-finished');
  const { text, firstPartialMs, speechEndToFinalMs } = await result;
  assert.equal(text, '你好');
  assert.ok(firstPartialMs !== null && firstPartialMs >= 90);
  assert.ok(speechEndToFinalMs !== null && speechEndToFinalMs >= 90);
});

test('基准等齐 DeepSeek 乱序返回的多句定稿，短句没有 partial 时延迟为空', { timeout: 4000 }, async t => {
  t.mock.property(process, 'env', { DEEPSEEK_API_KEY: 'test', LIVE_ASR_END_WINDOW_MS: '80' });
  let calls = 0;
  const second = Promise.withResolvers<void>();
  t.mock.method(globalThis, 'fetch', async () => {
    if (++calls === 1) {
      await second.promise;
      await nextTick();
      return Response.json({ text: '第一句。' });
    }
    second.resolve();
    return Response.json({ text: '第二句。' });
  });
  const speech = Buffer.alloc(32 * 300, 8);
  const result = await benchmark(Buffer.concat([speech, Buffer.alloc(32 * 100), speech]), 'deepseek');
  assert.equal(calls, 2);
  assert.equal(result.text, '第一句。第二句。');
  assert.equal(result.firstPartialMs, null);
  assert.ok(result.speechEndToFinalMs !== null && result.speechEndToFinalMs >= 0);
});
