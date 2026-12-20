import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { promisify } from 'node:util';
import { execFile, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readdirSync, rmSync, statSync } from 'node:fs';
import { Server, type IncomingHttpHeaders } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Duplex, Readable } from 'node:stream';
import { setImmediate as immediate, setTimeout as sleep } from 'node:timers/promises';
import test from 'node:test';
import { WebSocketServer, type WebSocket } from 'ws';
import { DeepSeekChunkedAsr } from '../src/providers/deepseekAsr.ts';
import { InstallTrials } from '../src/installTrial.ts';
import { day } from '../src/trial.ts';
import { Store } from '../src/store.ts';
import { llmText, llmTool } from './helpers.ts';

const hash = (value: string) => createHash('sha256').update(value).digest('hex');
function keyOf(trials: InstallTrials, ip: string, id?: string) {
  const result = trials.issue(ip, id);
  assert.equal(result.status, 200);
  assert.ok('api_key' in result.body && result.body.api_key);
  return result.body.api_key;
}
function issueError(trials: InstallTrials, ip: string) {
  const { body } = trials.issue(ip);
  assert.ok('error' in body);
  return body.error.code;
}
function leaseOf(trials: InstallTrials, key: string) {
  const lease = trials.acquire(key, false);
  assert.ok(!('code' in lease));
  return lease;
}

test('签发只保存摘要，未使用的设备可换发同一张券，北京日及滚动三十天限额独立', () => {
  const db = new DatabaseSync(':memory:');
  let now = Date.UTC(2026, 1, 1, 15, 59, 59);
  const first = now;
  const trials = new InstallTrials(db, { issuesPerIpDay: 1, issuesPerIpMonth: 2 }, () => now);
  const id = 'machine_number_123';
  const key = keyOf(trials, 'a', id);
  assert.match(key, /^vt_[0-9a-f]{48}$/);
  const row = db.prepare('SELECT * FROM install_trials').get()!;
  assert.match(String(row.id), /^itr_[0-9a-f]{16}$/);
  assert.equal(row.key_hash, hash(key));
  assert.equal(row.install_id_hash, hash(id));
  assert.ok(!JSON.stringify(row).includes(key));
  assert.equal(issueError(trials, 'a'), 'ip_quota_exhausted');
  // Losing the issuance response rotates only the hash, even at the IP cap.
  const replacement = keyOf(trials, 'a', id);
  assert.notEqual(replacement, key);
  assert.equal(trials.status(key), undefined);
  assert.deepEqual({ ...db.prepare('SELECT * FROM install_trials').get() }, { ...row, key_hash: hash(replacement) });
  assert.deepEqual(db.prepare('SELECT value FROM install_trial_daily').all().map(r => r.value), [1, 1]);
  const pending = leaseOf(trials, replacement);
  assert.equal(trials.issue('other', id).status, 409);
  pending.release();
  assert.deepEqual(trials.issue('other', id), { status: 409, body: {
    error: { code: 'already_issued', message: '该设备已领取过免费语音试用' }, status: 'active',
    expires_at: first + 14 * 86_400_000, remaining_seconds: 900,
  } });
  now += 1000;
  keyOf(trials, 'a');
  now = first + 30 * 86_400_000 - 1;
  assert.equal(issueError(trials, 'a'), 'ip_quota_exhausted');
  now++;
  keyOf(trials, 'a');
  const duplicate = trials.issue('a', id).body;
  assert.ok('status' in duplicate && duplicate.status === 'expired');
  assert.equal(issueError(new InstallTrials(db, { siteIssuesPerDay: 1 }, () => now), 'b'), 'site_quota_exhausted');
  db.close();
});

test('预占、增量存盘、跨北京时间零点、短连最低计时和每小时建连边界', () => {
  let now = Date.UTC(2026, 1, 1, 15, 59, 55);
  const db = new DatabaseSync(':memory:');
  const trials = new InstallTrials(db, { siteMinutes: 1, maxSessionSeconds: 60, hourlyConnects: 1, maxSearches: 1 }, () => now);
  const key = keyOf(trials, 'a');
  const other = keyOf(trials, 'b');
  const lease = leaseOf(trials, key);
  const overlapping = leaseOf(trials, other);
  assert.equal(overlapping.sessionLimitMs, 10_000); // 5s today, tomorrow already has 55s reserved.
  overlapping.release();
  assert.equal(lease.sessionLimitMs, 60_000);
  assert.equal(trials.issue('b').status, 429);
  lease.start();
  assert.equal(lease.search(), true);
  assert.equal(lease.search(), false);
  now += 15_000;
  lease.checkpoint(0.5);
  assert.equal(trials.issue('b').status, 429);
  now += 1000;
  lease.checkpoint(0.6);
  lease.release(0.75);
  lease.release(1);
  const account = db.prepare('SELECT used_ms,search_calls,cost_yuan FROM install_trials').get()!;
  assert.deepEqual({ ...account }, { used_ms: 16_000, search_calls: 1, cost_yuan: 0.75 });
  assert.deepEqual(trials.stats().filter(r => r.subject === 'site_ms').map(r => r.value), [11_000, 5000]);
  now += 3600_000 - 16_001;
  assert.deepEqual(trials.acquire(key, false), { status: '429 Too Many Requests', code: 'trial_rate_limited' });
  now++;
  const next = leaseOf(trials, key);
  next.start();
  next.release();
  assert.equal(trials.status(key)?.used_seconds, 19);
  for (let i = 0; i < 5; i++) assert.ok(trials.allowRequest('a'));
  assert.equal(trials.allowRequest('a'), false);
  now += 60_000;
  assert.ok(trials.allowRequest('a'));
  for (const options of [{ quotaMinutes: 0 }, { validDays: NaN }, { siteMinutes: Infinity }, { maxSearches: -1 }, { hourlyConnects: 0.5 }]) {
    assert.throws(() => new InstallTrials(db, options), /invalid INSTALL_TRIAL_/);
  }
  db.close();
});

test('凌晨前的预占只扣当日重叠部分，最低三秒拆分到两天且不重复扣', () => {
  const midnight = Date.UTC(2026, 1, 1, 16);
  let now = midnight - 100;
  const db = new DatabaseSync(':memory:');
  const trials = new InstallTrials(db, { siteMinutes: 2, maxSessionSeconds: 90 }, () => now);
  const first = leaseOf(trials, keyOf(trials, 'a'));
  first.start();
  const key = keyOf(trials, 'b'); // 今天只预占 100ms，仍可发券。
  const second = leaseOf(trials, key);
  assert.equal(second.sessionLimitMs, 30_200); // 两通各占今天 100ms，明天合计 120 秒。
  now += 50;
  first.checkpoint(0);
  first.release();
  first.release();
  assert.deepEqual(trials.stats().filter(r => r.subject === 'site_ms').map(r => r.value), [2900, 100]);
  now = midnight;
  second.start();
  const third = leaseOf(trials, keyOf(trials, 'c'));
  assert.equal(third.sessionLimitMs, 87_000); // 减去明天已入账的 2900 和第二通预占的 30100。
  now += 30_100;
  second.release();
  assert.equal(trials.stats().find(r => r.day === day(now) && r.subject === 'site_ms')?.value, 33_000);
  third.release();
  db.close();
});

test('老库补列可重复执行，有历史用量或账单的券不换发', () => {
  const db = new DatabaseSync(':memory:');
  const initial = new InstallTrials(db);
  for (const ip of ['clean', 'timed', 'searched', 'cost', 'billed', 'disabled', 'expired']) keyOf(initial, ip, ip);
  db.exec(`ALTER TABLE install_trials DROP COLUMN redeemed;
    UPDATE install_trials SET used_ms=500 WHERE issued_ip='timed';
    UPDATE install_trials SET search_calls=1 WHERE issued_ip='searched';
    UPDATE install_trials SET cost_yuan=0.2 WHERE issued_ip='cost';
    UPDATE install_trials SET disabled=1 WHERE issued_ip='disabled';
    UPDATE install_trials SET expires_at=1 WHERE issued_ip='expired';
    CREATE TABLE usage (tenant TEXT);
    INSERT INTO usage SELECT id FROM install_trials WHERE issued_ip='billed';`);
  const upgraded = new InstallTrials(db);
  new InstallTrials(db);
  assert.equal(upgraded.issue('c', 'clean').status, 200);
  for (const ip of ['timed', 'searched', 'cost', 'billed', 'disabled', 'expired']) assert.equal(upgraded.issue('c', ip).status, 409);
  db.close();
});

class Wire extends Duplex {
  chunks: Buffer[] = [];
  ws?: WebSocket;
  _read() {}
  _write(chunk: Buffer, _encoding: string, cb: () => void) { this.chunks.push(Buffer.from(chunk)); cb(); }
  text() { return Buffer.concat(this.chunks).toString(); }
  send(action: string, fields = {}) { this.ws!.emit('message', Buffer.from(JSON.stringify({ action, ...fields })), false); }
  async disconnect() { const closed = once(this, 'close'); this.destroy(); await closed; await immediate(); }
}

// Exercise the actual HTTP handlers, ws upgrade parser, close listeners and timers
// over memory streams. No port, provider credential or external service is needed.
test('安装试用公开接口、握手、通话与后台管理', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-install-trial-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  Object.assign(process.env, { PUBLIC_BASE_URL: 'https://example.org/duplex/', TRIAL_ORIGINS: 'https://vivic.example.org', LIVE_DATA_DIR: dir, LIVE_USAGE_LOG: join(dir, 'usage.jsonl'),
    LIVE_ASR_PROVIDER: 'deepseek', LIVE_TTS_PROVIDER: 'volc', VOLC_API_KEY: 'test',
    LIVE_LLM_API_KEY: 'test', LIVE_LLM_BASE_URL: 'https://llm.test', DEEPSEEK_API_KEY: 'test',
    LIVE_API_KEYS: 'paid', INSTALL_TRIAL_ENABLED: '1', LIVE_LLM_MODEL: 'deepseek-flash', LIVE_MAX_SESSIONS: '2', INSTALL_TRIAL_MAX_CONCURRENT: '1',
    INSTALL_TRIAL_HOURLY_CONNECTS: '2', INSTALL_TRIAL_MAX_SESSION_SECONDS: '90',
    INSTALL_TRIAL_MAX_SEARCHES: '1', INSTALL_TRIAL_MAX_COST_YUAN: '3',
  });
  const start = Date.UTC(2026, 11, 1, 2); // Tuesday 10:00 in Beijing (peak pricing).
  t.mock.timers.enable({ apis: ['Date', 'setInterval', 'setTimeout'], now: start });
  let server!: Server;
  t.mock.method(Server.prototype, 'listen', function (this: Server) { server = this; return this; });
  await import('../src/server.ts');
  const db = new DatabaseSync(join(dir, 'duplex-live.db'));
  t.after(() => db.close());
  const path = '/v1/trial/install';
  const http = (method: string, url: string, headers: IncomingHttpHeaders = {}, text = '', remote = '127.0.0.1') =>
    new Promise<{ status: number; body: any }>(resolve => {
      const req = Object.assign(Readable.from(text ? [Buffer.from(text)] : []), { method, url, headers, socket: { remoteAddress: remote } });
      let status: number;
      const res = { writeHead(n: number) { status = n; return this; }, end(s: string) { resolve({ status, body: JSON.parse(s) }); } };
      server.emit('request', req, res);
    });
  const getStatus = (token: string) => http('GET', path + '/status', { authorization: 'Bearer ' + token });
  let ipSeq = 0;
  const issue = async () => {
    const issued = await http('POST', path, { 'x-real-ip': '192.0.2.' + ++ipSeq });
    assert.equal(issued.status, 200);
    return issued.body.api_key as string;
  };
  const sql = (key: string, changes: string) => db.prepare('UPDATE install_trials SET ' + changes + ' WHERE key_hash=?').run(hash(key));
  const upgradeImpl = WebSocketServer.prototype.handleUpgrade;
  let fault: 'reset' | 'throw' | undefined;
  t.mock.method(WebSocketServer.prototype, 'handleUpgrade', function (this: WebSocketServer, ...args: Parameters<typeof upgradeImpl>) {
    const [req, sock, head, cb] = args;
    if (fault === 'reset') { sock.destroy(); return; }
    if (fault === 'throw') throw Error('upgrade interrupted');
    upgradeImpl.call(this, req, sock, head, (ws, request) => { (sock as Wire).ws = ws; cb(ws, request); });
  });
  const dial = (key: string, headers: IncomingHttpHeaders = {}) => {
    const wire = new Wire();
    const req = { method: 'GET', url: '/v1/realtime?model=duplex-live-1&user=owner', headers: {
      authorization: 'Bearer ' + key, upgrade: 'websocket', 'sec-websocket-version': '13',
      'sec-websocket-key': Buffer.alloc(16).toString('base64'), ...headers,
    } };
    server.emit('upgrade', req, wire, Buffer.alloc(0));
    return wire;
  };
  const reject = (key: string, status: number, code: string, headers = {}) => {
    const wire = dial(key, headers);
    assert.match(wire.text(), new RegExp('^HTTP/1.1 ' + status + ' '));
    assert.ok(wire.text().includes('X-Vivic-Error-Code: ' + code + '\r\n'));
    wire.destroy();
  };
  const checkClosing = (wire: Wire, code: string) => {
    assert.match(wire.text(), /"action":"session.closing"/);
    assert.ok(wire.text().includes('"code":"' + code + '"'), wire.text());
    assert.match(wire.text(), /"reconnect":false/);
    assert.equal(wire.ws?.readyState, 2);
  };
  let llmReply = () => llmText('[[SILENT]]');
  let streamReply: (() => Response | Promise<Response>) | undefined;
  const prompts: any[] = [];
  let searches = 0;
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    if (init.method === 'HEAD') return new Response(null);
    if (url.endsWith('/tools/asr')) return Response.json({ text: '' });
    if (url.includes('/text-to-speech/')) return new Response('{"event":"final","is_final":true,"reason":"TTS_STREAM_FINAL_REASON_CLOSED"}\n');
    if (url.includes('/tts/')) return new Response('data: {"code":20000000}\n\n');
    if (url.endsWith('/tools/search')) { searches++; return Response.json({ results: [] }); }
    if (url.endsWith('/chat/completions')) {
      prompts.push(JSON.parse(String(init.body)));
      return streamReply?.() ?? new Response(llmReply().join(''));
    }
    throw Error('unexpected upstream request');
  });

  await t.test('租户停用立即终止全部会话，跨进程停用在新请求或两秒巡检时生效', async sub => {
    const admin = new Store(dir);
    sub.after(() => admin.db.close());
    const lookup = sub.mock.method(Store.prototype, 'keyActive');
    for (const via of ['same-store', 'poll', 'next-request', 'config']) {
      const { id, key } = via === 'config' ? { id: '', key: 'paid' } : admin.createKey('owner');
      const wires = [dial(key), dial(key)];
      const closeCalls = wires.map(wire => sub.mock.method(wire.ws!, 'close'));
      for (const wire of wires) wire.send('ping');
      assert.ok(wires.every(w => w.text().includes('"pong"')));
      const serving = lookup.mock.calls.at(-1)!.this as Store;
      if (via === 'config') process.env.LIVE_API_KEYS = '';
      else assert.equal((via === 'same-store' ? serving : admin).disableKey(id), true);
      if (via === 'next-request') for (const wire of wires) wire.send('ping');
      if (via === 'poll' || via === 'config') t.mock.timers.tick(2000);
      for (const [i, wire] of wires.entries()) {
        assert.deepEqual(closeCalls[i].mock.calls[0].arguments, [4003, 'key_disabled']);
        assert.equal(wire.text().match(/"pong"/g)?.length, 1);
        await wire.disconnect();
      }
      assert.match(dial(key).text(), /^HTTP\/1.1 401 /);
      assert.equal((await http('GET', '/v1/models', { authorization: 'Bearer ' + key })).status, 401);
      if (via === 'config') process.env.LIVE_API_KEYS = 'paid';
    }
  });

  await t.test('数据库停用后的下一帧立即被拒绝，管理命令等待所有连接关闭才确认', async sub => {
    const admin = new Store(dir);
    sub.after(() => admin.db.close());
    const { id, key } = admin.createKey('on a call');
    const frame = Buffer.alloc(320);
    const push = sub.mock.method(DeepSeekChunkedAsr.prototype, 'push');
    const dbOnly = admin.createKey('database revocation');
    const direct = dial(dbOnly.key);
    direct.send('attach_session');
    direct.ws!.emit('message', frame, true);
    assert.equal(push.mock.callCount(), 1);
    // No control notification or watchdog tick between commit and this frame.
    admin.disableKey(dbOnly.id);
    direct.ws!.emit('message', frame, true);
    assert.equal(direct.ws!.readyState, 2);
    assert.match(direct.text(), /key_disabled/);
    assert.equal(push.mock.callCount(), 1);
    await direct.disconnect();

    const first = dial(key), second = dial(key);
    for (const wire of [first, second]) {
      wire.send('attach_session');
      wire.ws!.emit('message', frame, true);
    }
    assert.equal(push.mock.callCount(), 3);
    let signal!: AbortSignal;
    sub.mock.method(globalThis, 'fetch', (_url: string, init: RequestInit) => {
      signal = init.signal!;
      return new Promise<Response>((_, reject) => signal.addEventListener('abort', () => reject(signal.reason), { once: true }));
    });
    second.send('session.commentary.append', { content: '稍等处理' });
    t.mock.timers.tick(1);
    await immediate();
    assert.equal(signal.aborted, false);

    assert.equal(admin.isKeyActive(id), true);
    let returned = false;
    const command = promisify(execFile)(process.execPath, ['src/admin.ts', 'keys', 'disable', id], {
      cwd: new URL('..', import.meta.url), env: { LIVE_DATA_DIR: dir }, timeout: 5000,
    }).then(result => { returned = true; return result; });
    try {
      // A silent client receives the control notification without sending another frame.
      for (let i = 0; i < 100 && !signal.aborted; i++) await sleep(10);
      assert.equal(signal.aborted, true);
      assert.equal(admin.isKeyActive(id), false);
      assert.match(first.text(), /key_disabled/);
      assert.match(second.text(), /key_disabled/);
      await first.disconnect();
      await sleep(80);
      assert.equal(returned, false);
      const mailbox = join(dir, readdirSync(dir).find(name => name.startsWith('.key-control-'))!);
      const request = readdirSync(mailbox).find(name => name.startsWith(id + '.'))!;
      assert.equal(statSync(mailbox).mode & 0o777, 0o700);
      assert.equal(statSync(join(mailbox, request)).mode & 0o777, 0o600);
      second.ws!.emit('message', frame, true);
      await second.disconnect();
      assert.match((await command).stdout, /网关已确认/);
      assert.ok([first, second].every(w => w.ws!.readyState === 3));
      first.ws!.emit('message', frame, true);
      assert.equal(push.mock.callCount(), 3);
    } finally {
      first.destroy(); second.destroy();
      await command;
    }
  });

  await t.test('巡检停用密钥时同时中止前台推理、语音合成及委派推理', async sub => {
    const admin = new Store(dir);
    sub.after(() => admin.db.close());
    const tenant = admin.createKey('active tasks');
    const active = new Map<string, AbortSignal>();
    let foreground = 0;
    sub.mock.method(globalThis, 'fetch', (url: string, init: RequestInit) => {
      if (init.method === 'HEAD') return Promise.resolve(new Response(null));
      let kind = 'tts';
      if (url.endsWith('/chat/completions')) {
        const body = JSON.parse(String(init.body));
        kind = body.max_tokens === 8000 ? 'agent' : 'foreground';
        if (kind === 'foreground' && ++foreground === 1) {
          return Promise.resolve(new Response(llmTool('delegate', 'delegate_task', '{"objective":"整理文件"}', '我来整理。').join('')));
        }
      }
      const signal = init.signal!;
      active.set(kind, signal);
      return new Promise<Response>((_, reject) => signal.addEventListener('abort', () => reject(signal.reason), { once: true }));
    });
    const wires = [dial(tenant.key), dial(tenant.key)];
    try {
      for (const wire of wires) {
        wire.send('attach_session', { delegation: { type: 'server' } });
        wire.send('session.commentary.append', { content: '请整理。' });
        t.mock.timers.tick(1);
        await immediate();
      }
      assert.deepEqual([...active.keys()].sort(), ['agent', 'foreground', 'tts']);
      assert.ok([...active.values()].every(signal => !signal.aborted));
      admin.disableKey(tenant.id);
      t.mock.timers.tick(2000);
      assert.ok([...active.values()].every(signal => signal.aborted));
      assert.ok(wires.every(w => w.ws!.readyState === 2 && w.text().includes('key_disabled')));
    } finally { for (const wire of wires) await wire.disconnect(); }
  });

  await t.test('挂断后提炼记忆时仍可撤权，保留已发生的用量', async sub => {
    const admin = new Store(dir);
    sub.after(() => admin.db.close());
    const tenant = admin.createKey('memory owner');
    const lookup = sub.mock.method(Store.prototype, 'keyActive');
    const asr = sub.mock.method(DeepSeekChunkedAsr.prototype, 'start');
    let memorySignal: AbortSignal | undefined;
    sub.mock.method(globalThis, 'fetch', (url: string, init: RequestInit) => {
      if (init.method === 'HEAD') return new Response(null);
      assert.ok(url.endsWith('/chat/completions'));
      const body = JSON.parse(String(init.body));
      if (!body.messages[0].content.includes('你负责维护')) return new Response(
        ['data: {"usage":{"prompt_tokens":100,"completion_tokens":1}}\n\n', ...llmText('[[SILENT]]')].join(''));
      memorySignal = init.signal!;
      return new Response(new ReadableStream({ start(c) {
        c.enqueue(Buffer.from('data: {"usage":{"prompt_tokens":50,"prompt_cache_hit_tokens":20,"completion_tokens":3}}\n\n'));
        init.signal!.addEventListener('abort', () => c.error(init.signal!.reason), { once: true });
      } }));
    });
    const wire = dial(tenant.key);
    wire.send('attach_session', { memory_scope: 'user' });
    const serving = lookup.mock.calls.at(-1)!.this as Store;
    (asr.mock.calls[0].this as DeepSeekChunkedAsr).emit('utterance',
      { text: '我住在成都', key: '0', definite: true, startMs: 0, endMs: 1000 });
    await immediate();
    await wire.disconnect();
    assert.equal(memorySignal?.aborted, false);
    assert.equal((await http('GET', '/healthz')).body.sessions, 0);
    serving.disableKey(tenant.id);
    assert.equal(memorySignal?.aborted, true);
    await immediate();
    assert.deepEqual(admin.getMemory(tenant.id, 'owner'), []);
    const bill = db.prepare('SELECT llm_prompt,llm_cached,llm_completion,cost_yuan FROM usage WHERE tenant=?').get(tenant.id);
    assert.deepEqual({ ...bill }, { llm_prompt: 150, llm_cached: 20, llm_completion: 4, cost_yuan: 0.00029 });
  });

  await t.test('领券校验、地址选择与请求限流', async () => {
    for (const [method, url] of [['GET', path + '/status'], ['POST', path]]) {
      assert.deepEqual(await http(method, url, { origin: '' }), { status: 403, body: {
        error: { code: 'forbidden_origin', message: '不支持从网页直接领取' },
      } });
    }
    for (const body of ['{', 'null', '[]', '{"install_id":"short"}', '{"install_id":42}']) {
      assert.equal((await http('POST', path, { 'x-real-ip': '192.0.2.100' }, body)).body.error.code, 'invalid_request');
    }
    assert.equal((await http('POST', path, { 'x-real-ip': '192.0.2.100' })).body.error.code, 'rate_limited');
    assert.equal((await http('POST', path, { 'x-real-ip': '192.0.2.101' }, ' '.repeat(4097))).status, 413);
    for (const [real, forwarded, remote, expected] of [
      [' ', '203.0.113.1, 198.51.100.8, 0:0:0:0:0:0:0:1', '127.0.0.1', '198.51.100.8'],
      ['192.0.2.2', '203.0.113.1, 192.0.2.3', '::ffff:127.0.0.1', '192.0.2.2'],
      ['192.0.2.2', '203.0.113.1', '192.0.2.4', '192.0.2.4'],
    ]) {
      const headers = { 'x-real-ip': real, 'x-forwarded-for': forwarded };
      const body = JSON.stringify({ install_id: expected.padEnd(24, '0').replaceAll('.', '_') });
      const issued = await http('POST', path, headers, body, remote);
      assert.equal(issued.status, 200);
      assert.equal(db.prepare('SELECT issued_ip FROM install_trials WHERE key_hash=?').get(hash(issued.body.api_key))!.issued_ip, expected);
      assert.equal(issued.body.url, 'wss://example.org/duplex/v1/realtime');
      const retry = await http('POST', path, headers, body, remote);
      assert.equal(retry.status, 200);
      assert.notEqual(retry.body.api_key, issued.body.api_key);
      assert.equal((await getStatus(issued.body.api_key)).status, 401);
      await dial(retry.body.api_key).disconnect();
      const duplicate = await http('POST', path, headers, body, remote);
      assert.equal(duplicate.status, 409);
      assert.equal(duplicate.body.status, 'active');
      assert.equal(duplicate.body.api_key, undefined);
    }
  });

  await t.test('状态优先级、鉴权和不足一秒的握手边界', async () => {
    const key = await issue();
    const auth = { authorization: 'Bearer ' + key };
    assert.deepEqual((await getStatus(key)).body, { status: 'active', active: true, remaining_seconds: 900,
      quota_seconds: 900, used_seconds: 0, expires_at: Date.now() + 14 * 86_400_000, max_session_seconds: 90 });
    for (const token of ['', 'paid', 'trial.other', 'vt_missing']) assert.equal((await getStatus(token)).status, 401);
    for (const resource of ['files', 'models', 'usage']) assert.equal((await http('GET', '/v1/' + resource, auth)).status, 401);
    assert.equal((await http('POST', '/v1/files', auth)).status, 401);
    reject(key, 403, 'forbidden_origin', { origin: 'https://vivic.example.org' });
    reject('vt_missing', 401, 'trial_invalid');
    sql(key, 'used_ms=quota_ms-1000');
    assert.equal((await getStatus(key)).body.status, 'active');
    sql(key, 'used_ms=quota_ms-999');
    assert.equal((await getStatus(key)).body.status, 'exhausted');
    reject(key, 402, 'trial_exhausted');
    sql(key, 'used_ms=quota_ms');
    assert.equal((await getStatus(key)).body.status, 'exhausted');
    sql(key, 'used_ms=0,cost_yuan=3');
    assert.equal((await getStatus(key)).body.status, 'exhausted');
    reject(key, 402, 'trial_exhausted');
    sql(key, 'used_ms=0,cost_yuan=0,expires_at=' + (Date.now() + 1000));
    assert.equal((await getStatus(key)).body.status, 'active');
    sql(key, 'expires_at=' + (Date.now() + 500));
    assert.equal((await getStatus(key)).body.status, 'expired');
    reject(key, 402, 'trial_expired');
    sql(key, 'expires_at=' + Date.now());
    assert.equal((await getStatus(key)).body.status, 'expired');
    sql(key, 'disabled=1');
    assert.equal((await getStatus(key)).body.status, 'disabled');
    reject(key, 401, 'trial_invalid');
  });

  await t.test('首次占位遇到数据库写锁可以安全重试', async () => {
    const key = await issue();
    db.exec('BEGIN IMMEDIATE');
    try {
      const failed = dial(key);
      assert.match(failed.text(), /^HTTP\/1\.1 500 /);
      assert.equal(failed.ws, undefined);
      failed.destroy();
      assert.equal(db.prepare('SELECT redeemed FROM install_trials WHERE key_hash=?').get(hash(key))?.redeemed, 0);
    } finally { db.exec('ROLLBACK'); }
    const live = dial(key);
    assert.match(live.text(), /101 Switching Protocols/);
    await live.disconnect();
  });

  await t.test('升级途中断开或抛错都释放预占，成功短连只扣一次', async () => {
    const key = await issue();
    for (const error of ['reset', 'throw'] as const) {
      fault = error;
      const wire = dial(key);
      await once(wire, 'close');
      assert.equal((await getStatus(key)).body.used_seconds, 0);
    }
    fault = undefined;
    const live = dial(key);
    assert.match(live.text(), /101 Switching Protocols/);
    reject(key, 429, 'trial_concurrent_limit');
    const another = await issue();
    reject(another, 429, 'trial_busy');
    await live.disconnect();
    assert.equal((await getStatus(key)).body.used_seconds, 3);
    await dial(key).disconnect();
    reject(key, 429, 'trial_rate_limited');
    const paid1 = dial('paid'), paid2 = dial('paid');
    reject(another, 429, 'trial_busy');
    await paid1.disconnect();
    await paid2.disconnect();
  });

  await t.test('每十五秒进度、关闭时限、有效期和全站预占分别结算', async () => {
    const key = await issue();
    const live = dial(key);
    t.mock.timers.tick(15_000);
    assert.equal((await getStatus(key)).body.used_seconds, 15);
    t.mock.timers.tick(30_000);
    live.send('ping');
    t.mock.timers.tick(45_000);
    checkClosing(live, 'trial_session_limit');
    await live.disconnect();
    assert.equal((await getStatus(key)).body.used_seconds, 90);
    for (const [changes, reason] of [
      ['quota_ms=4000', 'trial_exhausted'], ['expires_at=' + (Date.now() + 8000), 'trial_expired'],
    ]) {
      const limited = await issue();
      sql(limited, changes);
      const wire = dial(limited);
      t.mock.timers.tick(4000);
      checkClosing(wire, reason);
      await wire.disconnect();
    }
    const site = await issue(), other = await issue();
    db.prepare("UPDATE install_trial_daily SET value=? WHERE day=? AND subject='site_ms'").run(300 * 60_000 - 6000, day(Date.now()));
    const wire = dial(site);
    reject(other, 429, 'trial_site_exhausted');
    assert.equal((await http('POST', path, { 'x-real-ip': '192.0.2.251' })).body.error.code, 'site_quota_exhausted');
    t.mock.timers.tick(6000);
    checkClosing(wire, 'trial_site_exhausted');
    await wire.disconnect();
    db.prepare("UPDATE install_trial_daily SET value=0 WHERE subject='site_ms'").run();
  });

  await t.test('安装试用空闲六十秒挂断，后台停用在下一次记账时挂断', async () => {
    const idle = dial(await issue());
    t.mock.timers.tick(59_999);
    assert.equal(idle.ws?.readyState, 1);
    t.mock.timers.tick(1);
    assert.equal(idle.ws?.readyState, 2);
    assert.ok(idle.text().includes('idle'));
    await idle.disconnect();
    const key = await issue();
    const disabled = dial(key);
    sql(key, 'disabled=1');
    t.mock.timers.tick(15_000);
    checkClosing(disabled, 'trial_invalid');
    await disabled.disconnect();
  });

  await t.test('识别和合成单独触发成本熔断，短连最多扣到券内剩余毫秒数', async () => {
    for (const provider of ['asr', 'tts']) {
      const key = await issue();
      sql(key, 'cost_yuan=' + (provider === 'asr' ? 2.99999 : 2.94) + ',quota_ms=2500');
      const wire = dial(key);
      wire.send('attach_session', {});
      if (provider === 'asr') {
        wire.ws!.emit('message', Buffer.alloc(8000, 30), true);
        wire.ws!.emit('message', Buffer.alloc(32000), true);
      } else {
        llmReply = () => llmText('请查收今日天气。'.repeat(48));
        wire.send('session.commentary.append', { content: '请播报天气' });
        t.mock.timers.tick(1);
        await immediate();
      }
      checkClosing(wire, 'trial_exhausted');
      assert.ok(Number(db.prepare('SELECT cost_yuan FROM install_trials WHERE key_hash=?').get(hash(key))!.cost_yuan) >= 3);
      assert.equal((await getStatus(key)).body.used_seconds, 2.5);
      await wire.disconnect();
    }
  });

  await t.test('流式回复中途挂断保留估算，再拨时实时输出触发三元熔断', async () => {
    const key = await issue();
    let upstream!: ReadableStreamDefaultController<Uint8Array>;
    streamReply = () => new Response(new ReadableStream<Uint8Array>({ start(c) { upstream = c; } }));
    const append = (payload: unknown) => upstream.enqueue(Buffer.from('data: ' + JSON.stringify(payload) + '\n\n'));
    const text = '[[SILENT]]测试输出';
    const openStream = async () => {
      const wire = dial(key);
      wire.send('attach_session');
      wire.send('session.commentary.append', { content: '请简短回答。' });
      t.mock.timers.tick(1);
      await immediate();
      return wire;
    };
    const row = () => db.prepare('SELECT id,cost_yuan FROM install_trials WHERE key_hash=?').get(hash(key))!;
    const usage = () => db.prepare('SELECT llm_prompt,llm_completion,cost_yuan FROM usage WHERE tenant=? ORDER BY started_at DESC').get(row().id)!;
    try {
      const first = await openStream();
      append({ choices: [{ delta: { content: text } }] });
      await immediate();
      await first.disconnect(); // No upstream usage or stream terminator.
      const billed = usage();
      assert.ok(Number(billed.llm_prompt) >= Buffer.byteLength(JSON.stringify(prompts.at(-1).messages)));
      assert.equal(billed.llm_completion, Buffer.byteLength(text));
      const firstCost = Number(row().cost_yuan);
      assert.ok(Math.abs(firstCost - (Number(billed.llm_prompt) * 2 + Buffer.byteLength(text) * 8) / 1e6) < 1e-9);

      // Model an existing voucher with just enough left to start the same
      // request. Only the streamed output takes it across the actual cap.
      sql(key, 'cost_yuan=' + (3 - firstCost + 0.000001));
      const second = await openStream();
      assert.equal(second.ws?.readyState, 1);
      append({ choices: [{ delta: { content: text } }] });
      await immediate();
      checkClosing(second, 'trial_exhausted');
      assert.equal(usage().llm_completion, Buffer.byteLength(text));
      assert.ok(Number(row().cost_yuan) >= 3);
      await second.disconnect();
      reject(key, 402, 'trial_exhausted');
    } finally { streamReply = undefined; }
  });

  await t.test('等待上游接受、网络连接失败或 HTTP 拒绝，均不预扣最后的成本余额', async () => {
    for (const rejection of ['network', 'http', 'jsonError', 'streamError', 'disconnect']) {
      const key = await issue();
      const pending = Promise.withResolvers<Response>();
      streamReply = () => pending.promise;
      sql(key, 'cost_yuan=2.999999');
      const row = () => db.prepare('SELECT id,cost_yuan FROM install_trials WHERE key_hash=?').get(hash(key))!;
      const wire = dial(key);
      try {
        const before = prompts.length;
        wire.send('attach_session');
        wire.send('session.commentary.append', { content: '请回答' });
        t.mock.timers.tick(1);
        await immediate();
        assert.equal(prompts.length, before + 1);
        t.mock.timers.tick(15_000);
        assert.equal(wire.ws!.readyState, 1);
        assert.equal(row().cost_yuan, 2.999999);
        if (rejection === 'disconnect') await wire.disconnect();
        if (rejection === 'http') pending.resolve(new Response('', { status: 429 }));
        else if (rejection === 'jsonError') pending.resolve(Response.json({ error: { code: 'quota' } }));
        else if (rejection === 'streamError') pending.resolve(new Response('data: {"error":{"code":"quota"}}\n\n'));
        else pending.reject(new Error('connection refused'));
        await immediate();
        if (rejection !== 'disconnect') await wire.disconnect();
        assert.equal(row().cost_yuan, 2.999999);
        assert.equal((await getStatus(key)).body.status, 'active');
        const bill = db.prepare('SELECT llm_prompt,llm_completion,cost_yuan FROM usage WHERE tenant=?').get(row().id);
        assert.deepEqual({ ...bill }, { llm_prompt: 0, llm_completion: 0, cost_yuan: 0 });
      } finally { streamReply = undefined; }
    }
  });

  await t.test('模型排队保活时语音识别和每十五秒巡检只结算识别费用', async () => {
    const key = await issue();
    const prior = 2.999;
    sql(key, 'cost_yuan=' + prior);
    let upstream!: ReadableStreamDefaultController<Uint8Array>;
    streamReply = () => new Response(new ReadableStream<Uint8Array>({ start(c) { upstream = c; } }));
    const wire = dial(key);
    try {
      wire.send('attach_session');
      wire.send('session.commentary.append', { content: '排队时挂断' });
      t.mock.timers.tick(1);
      await immediate();
      assert.ok(prior + Buffer.byteLength(JSON.stringify(prompts.at(-1))) * 2 / 1e6 > 3);
      upstream.enqueue(Buffer.from(': keep-alive\n\n\n'));
      await immediate();
      wire.ws!.emit('message', Buffer.alloc(8000, 30), true);
      wire.ws!.emit('message', Buffer.alloc(32000), true);
      await immediate();
      assert.equal(wire.ws!.readyState, 1);
      for (let i = 0; i < 2; i++) {
        upstream.enqueue(Buffer.from(': keep-alive\n\ndata: {"choices":[]}\n\n'));
        await immediate();
        t.mock.timers.tick(15_000);
        assert.equal(wire.ws!.readyState, 1);
        assert.equal((await getStatus(key)).body.status, 'active');
      }
      assert.ok((await getStatus(key)).body.used_seconds >= 30);
      await wire.disconnect();
      const row = db.prepare(`SELECT u.llm_prompt,u.llm_completion,u.asr_ms,u.cost_yuan AS billed,t.cost_yuan AS cost
        FROM usage u JOIN install_trials t ON u.tenant=t.id WHERE t.key_hash=?`).get(hash(key))!;
      assert.equal(row.llm_prompt, 0);
      assert.equal(row.llm_completion, 0);
      const asr = Number(row.asr_ms) * 0.78 / 3600000;
      assert.ok(asr > 0 && prior + asr < 3);
      assert.equal(row.billed, +asr.toFixed(5));
      assert.ok(Math.abs(Number(row.cost) - prior - asr) < 1e-9);
      assert.equal((await getStatus(key)).body.status, 'active');
    } finally { streamReply = undefined; }
  });

  await t.test('排队后只收到 assistant 角色也立即开始计量并触发成本上限', async () => {
    const key = await issue();
    const prior = 2.999999;
    sql(key, 'cost_yuan=' + prior);
    let upstream!: ReadableStreamDefaultController<Uint8Array>;
    streamReply = () => new Response(new ReadableStream<Uint8Array>({ start(c) { upstream = c; } }));
    const wire = dial(key);
    try {
      wire.send('attach_session');
      wire.send('session.commentary.append', { content: '开始推理' });
      t.mock.timers.tick(1);
      await immediate();
      upstream.enqueue(Buffer.from(': keep-alive\n\ndata: {"choices":[]}\n\n'));
      await immediate();
      t.mock.timers.tick(15_000);
      assert.equal(wire.ws!.readyState, 1);
      assert.equal(db.prepare('SELECT cost_yuan FROM install_trials WHERE key_hash=?').get(hash(key))?.cost_yuan, prior);
      upstream.enqueue(Buffer.from('data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'));
      await immediate();
      checkClosing(wire, 'trial_exhausted');
      await wire.disconnect();
      const row = db.prepare(`SELECT u.llm_prompt,u.llm_completion,t.cost_yuan FROM usage u
        JOIN install_trials t ON u.tenant=t.id WHERE t.key_hash=?`).get(hash(key))!;
      const input = Buffer.byteLength(JSON.stringify(prompts.at(-1)));
      assert.equal(row.llm_prompt, input);
      assert.equal(row.llm_completion, 0);
      assert.ok(Math.abs(Number(row.cost_yuan) - prior - input * 2 / 1e6) < 1e-9);
      assert.equal((await getStatus(key)).body.status, 'exhausted');
    } finally { streamReply = undefined; }
  });

  await t.test('排队后首个有效包内已有用量报告，角色首包或空 choices 均按实计费', async () => {
    for (const choices of [[], [{ delta: { role: 'assistant' } }]]) {
      const key = await issue();
      const prior = 2.9999;
      sql(key, 'cost_yuan=' + prior);
      streamReply = () => new Response(': keep-alive\n\ndata: ' + JSON.stringify({ choices }) +
        '\n\ndata: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":1}}');
      const wire = dial(key);
      try {
        wire.send('attach_session');
        wire.send('session.commentary.append', { content: '核对排队后的首个账单' });
        t.mock.timers.tick(1);
        await immediate();
        assert.ok(prior + Buffer.byteLength(JSON.stringify(prompts.at(-1))) * 2 / 1e6 > 3);
        assert.equal(wire.ws!.readyState, 1);
        await wire.disconnect();
        const row = db.prepare(`SELECT u.llm_prompt,u.llm_completion,t.cost_yuan FROM usage u
          JOIN install_trials t ON u.tenant=t.id WHERE t.key_hash=?`).get(hash(key))!;
        assert.equal(row.llm_prompt, 7);
        assert.equal(row.llm_completion, 1);
        assert.ok(Math.abs(Number(row.cost_yuan) - prior - (7 * 2 + 8) / 1e6) < 1e-9);
        assert.equal((await getStatus(key)).body.status, 'active');
      } finally { streamReply = undefined; }
    }
  });

  await t.test('上游流读取失败保留当轮已发生的输入和输出费用', async () => {
    const key = await issue();
    let upstream!: ReadableStreamDefaultController<Uint8Array>;
    streamReply = () => new Response(new ReadableStream<Uint8Array>({ start(c) { upstream = c; } }));
    const wire = dial(key);
    try {
      wire.send('attach_session');
      wire.send('session.commentary.append', { content: '流式回复' });
      t.mock.timers.tick(1);
      await immediate();
      const content = '[[SILENT]]输出';
      upstream.enqueue(Buffer.from('data: ' + JSON.stringify({ choices: [{ delta: { content } }] }) + '\n\n'));
      await immediate();
      upstream.error(new Error('test stream interrupted'));
      await immediate();
      await wire.disconnect();
      const bill = db.prepare(`SELECT llm_prompt,llm_completion,u.cost_yuan AS billed,t.cost_yuan AS cost
        FROM install_trials t JOIN usage u ON u.tenant=t.id WHERE key_hash=?`).get(hash(key))!;
      assert.ok(Number(bill.llm_prompt) >= Buffer.byteLength(JSON.stringify(prompts.at(-1).messages)));
      assert.equal(bill.llm_completion, Buffer.byteLength(content));
      assert.ok(Number(bill.cost) > 0);
      assert.equal(bill.billed, +Number(bill.cost).toFixed(5));
    } finally { streamReply = undefined; }
  });

  await t.test('在途估算不落盘，收到真实用量后才结算', async () => {
    const key = await issue();
    sql(key, 'cost_yuan=0.5');
    let upstream!: ReadableStreamDefaultController<Uint8Array>;
    streamReply = () => new Response(new ReadableStream<Uint8Array>({ start(c) { upstream = c; } }));
    const cost = () => Number(db.prepare('SELECT cost_yuan FROM install_trials WHERE key_hash=?').get(hash(key))!.cost_yuan);
    try {
      const wire = dial(key);
      wire.send('attach_session');
      wire.send('session.commentary.append', { content: '核对计量' });
      t.mock.timers.tick(1);
      await immediate();
      upstream.enqueue(Buffer.from('data: {"choices":[{"delta":{"content":"[[SILENT]]"}}]}\n\n'));
      await immediate();
      t.mock.timers.tick(15_000);
      assert.equal(cost(), 0.5);
      const actual = { prompt_tokens: 100, prompt_cache_hit_tokens: 30, completion_tokens: 10 };
      upstream.enqueue(Buffer.from('data: ' + JSON.stringify({ usage: actual }) + '\n\ndata: [DONE]\n\n'));
      upstream.close();
      await immediate();
      await wire.disconnect();
      const actualCost = (70 * 2 + 30 * 0.04 + 10 * 8) / 1e6;
      assert.ok(Math.abs(cost() - 0.5 - actualCost) < 1e-9);

      const usage = db.prepare('SELECT llm_prompt,llm_cached,llm_completion,cost_yuan FROM usage WHERE tenant=(SELECT id FROM install_trials WHERE key_hash=?)').get(hash(key));
      assert.deepEqual({ ...usage }, { llm_prompt: 100, llm_cached: 30, llm_completion: 10, cost_yuan: +actualCost.toFixed(5) });
    } finally { streamReply = undefined; }
  });

  await t.test('同包末段输出与真实用量按真实金额判定熔断，含末行无换行', async () => {
    for (const overLimit of [false, true]) {
      const key = await issue();
      const prior = 2.97;
      sql(key, 'cost_yuan=' + prior);
      const completion = overLimit ? 4000 : 2;
      const delta = { choices: [{ delta: { content: '[[SILENT]]' + '字'.repeat(1500) } }] };
      const usage = { usage: { prompt_tokens: 10, completion_tokens: completion } };
      const wire = dial(key);
      let upstream!: ReadableStreamDefaultController<Uint8Array>;
      streamReply = () => new Response(new ReadableStream<Uint8Array>({ start(c) { upstream = c; } }));
      try {
        wire.send('attach_session');
        wire.send('session.commentary.append', { content: '同包计量' });
        t.mock.timers.tick(1);
        await immediate();
        upstream.enqueue(Buffer.from(': keep-alive\n\n'));
        await immediate();
        upstream.enqueue(Buffer.from('data: ' + JSON.stringify(delta) + '\n\ndata: ' + JSON.stringify(usage) +
          (overLimit ? '\n\ndata: [DONE]\n\n' : '')));
        upstream.close();
        await immediate();
        const inputEstimate = Buffer.byteLength(JSON.stringify(prompts.at(-1))) * 2 / 1e6;
        const outputEstimate = Buffer.byteLength(delta.choices[0].delta.content) * 8 / 1e6;
        assert.ok(prior + inputEstimate < 3 && prior + inputEstimate + outputEstimate > 3);
        if (overLimit) checkClosing(wire, 'trial_exhausted');
        else assert.equal(wire.ws!.readyState, 1);
        await wire.disconnect();
        const row = db.prepare(`SELECT u.llm_prompt,u.llm_completion,t.cost_yuan FROM install_trials t
          JOIN usage u ON t.id=u.tenant WHERE key_hash=?`).get(hash(key))!;
        assert.equal(row.llm_prompt, 10);
        assert.equal(row.llm_completion, completion);
        assert.ok(Math.abs(Number(row.cost_yuan) - prior - (10 * 2 + completion * 8) / 1e6) < 1e-9);
        assert.equal((await getStatus(key)).body.status, overLimit ? 'exhausted' : 'active');
      } finally { streamReply = undefined; }
    }
  });

  await t.test('搜索限额、本地工具、卡片、文件、记忆与成本触顶立即停话', async () => {
    const key = await issue();
    const trialId = String(db.prepare('SELECT id FROM install_trials WHERE key_hash=?').get(hash(key))!.id);
    const memoryRead = t.mock.method(Store.prototype, 'getMemory');
    const memoryWrite = t.mock.method(Store.prototype, 'setMemory');
    const wire = dial(key);
    wire.send('attach_session', { memory_scope: 'user', delegation: { type: 'client' }, asr_provider: 'local' });
    assert.match(wire.text(), /"memory_scope":"session","delegation":"client","asr_provider":"deepseek"/);
    wire.send('session.update', { session: { cards: true, tools: [{ name: 'consult', description: '本地助手' }] } });
    assert.match(wire.text(), /"tools":\["consult"\]/);
    wire.send('session.files.attach', { file_ids: ['a'] });
    assert.match(wire.text(), /"code":"invalid_public_request","message":"试用会话不支持挂载服务端文件"/);
    wire.send('change_voice', { voice_name: 'private-speaker' });
    assert.match(wire.text(), /当前会话不支持这个音色/);
    let round = 0;
    llmReply = () => ++round <= 2 ? llmTool('search' + round, 'web_search', '{"query":"天气"}') : llmText('[[SILENT]]');
    const speak = () => wire.send('session.commentary.append', { content: '查一下天气' });
    speak();
    for (let i = 0; i < 15; i++) { t.mock.timers.tick(200); await immediate(); }
    speak();
    for (let i = 0; i < 15; i++) { t.mock.timers.tick(200); await immediate(); }
    assert.equal(searches, 1);
    assert.ok(prompts.some(p => p.tools.some((x: any) => x.function.name === 'consult') && p.tools.some((x: any) => x.function.name === 'show_card')));
    assert.ok(JSON.stringify(prompts).includes('免费试用的联网搜索次数已用完'));
    llmReply = () => ['data: {"usage":{"prompt_tokens":2000000,"completion_tokens":1}}\n\n', ...llmText('[[SILENT]]')];
    speak();
    t.mock.timers.tick(200);
    await immediate();
    checkClosing(wire, 'trial_exhausted');
    const usage = db.prepare('SELECT * FROM usage WHERE tenant=?').get(trialId)!;
    assert.equal(usage.search_calls, 1);
    assert.ok(Number(usage.cost_yuan) >= 3);
    assert.equal((await getStatus(key)).body.status, 'exhausted');
    await wire.disconnect();
    const second = dial(await issue());
    second.send('attach_session', { delegation: { type: 'server' }, memory_scope: 'user' });
    assert.match(second.text(), /"delegation":"none"/);
    await second.disconnect();
    assert.equal(db.prepare('SELECT count(*) n FROM memories').get()!.n, 0);
    assert.equal(memoryRead.mock.callCount(), 0);
    assert.equal(memoryWrite.mock.callCount(), 0);
  });

  await t.test('Pro 高峰两次千词输入按 0.018 元结算并结束一分上限试用', async () => {
    process.env.INSTALL_TRIAL_MAX_COST_YUAN = '0.01';
    process.env.LIVE_LLM_MODEL = 'deepseek-v4-pro';
    const previous = server;
    await import(new URL('../src/server.ts?pro-pricing', import.meta.url).href);
    try {
      const key = await issue();
      const wire = dial(key);
      wire.send('attach_session');
      llmReply = () => ['data: {"usage":{"prompt_tokens":1000,"completion_tokens":0}}\n\n', ...llmText('[[SILENT]]')];
      for (let i = 0; i < 2; i++) {
        assert.equal(wire.ws!.readyState, 1);
        wire.send('session.commentary.append', { content: '核对报价' });
        t.mock.timers.tick(1);
        await immediate();
      }
      checkClosing(wire, 'trial_exhausted');
      await wire.disconnect();
      const row = db.prepare(`SELECT u.llm_prompt, u.cost_yuan AS usage_cost, t.cost_yuan FROM usage u
        JOIN install_trials t ON t.id=u.tenant WHERE t.key_hash=?`).get(hash(key));
      assert.deepEqual({ ...row }, { llm_prompt: 2000, usage_cost: 0.018, cost_yuan: 0.018 });
      assert.equal((await getStatus(key)).body.status, 'exhausted');
    } finally {
      server.emit('close');
      server = previous;
      process.env.INSTALL_TRIAL_MAX_COST_YUAN = '3';
      process.env.LIVE_LLM_MODEL = 'deepseek-flash';
    }
  });
});

test('后台查看、每日统计和停用试用券', t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-trial-admin-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const store = new Store(dir);
  const trials = new InstallTrials(store.db);
  const key = keyOf(trials, '192.0.2.1');
  const id = String(trials.list()[0].id);
  for (const [args, expected] of [[['list'], id], [['stats'], 'site_issues'], [['disable', id], 'disabled']] as const) {
    const res = spawnSync(process.execPath, ['src/admin.ts', 'trials', ...args], {
      cwd: new URL('..', import.meta.url), env: { LIVE_DATA_DIR: dir }, encoding: 'utf8',
    });
    assert.equal(res.status, 0, res.stderr);
    assert.ok(res.stdout.includes(expected));
    assert.ok(!res.stdout.includes(key));
  }
  assert.equal(trials.status(key)?.status, 'disabled');
  store.db.close();
});
