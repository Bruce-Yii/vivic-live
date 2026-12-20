import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { EventEmitter } from 'node:events';
import { runInNewContext } from 'node:vm';
import { InstallTrials } from '../src/installTrial.ts';
import { Store } from '../src/store.ts';
import { harness, llmText } from './helpers.ts';

test('startup allows a keyless loopback LLM and requires the key for other URLs', t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-startup-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  // Exercise startup validation up to listen() without opening a socket.
  const startup = `
    import { Server } from 'node:http';
    Server.prototype.listen = function () { console.log('ready to listen'); return this; };
    await import('./src/server.ts');
  `;
  for (const [url, local] of [
    ['http://[::1]:11434/v1', true], ['http://127.0.0.1:11434/v1', true], ['https://LOCALHOST/v1', true],
    ['http://localhost.example/v1', false], ['http://127.0.0.1@llm.example/v1', false], ['invalid URL', false],
  ] as const) {
    const result = spawnSync(process.execPath, ['--input-type=module', '-e', startup], {
      cwd: new URL('..', import.meta.url), encoding: 'utf8', timeout: 5000,
      env: { LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local', LIVE_DATA_DIR: dir, LIVE_LLM_BASE_URL: url },
    });
    assert.equal(result.status, local ? 0 : 1, url + ': ' + result.stderr);
    if (local) assert.match(result.stdout, /ready to listen/);
    else assert.match(result.stderr, /missing LLM key/);
  }
});

test('未知费率的远程模型启用有金额上限的安装试用时拒绝监听和发券', t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-trial-rates-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const startup = `
    import { Server } from 'node:http';
    Server.prototype.listen = function () { console.log('listening'); return this; };
    await import('./src/server.ts');
  `;
  for (const cap of ['0.01', undefined]) {
    const result = spawnSync(process.execPath, ['--input-type=module', '-e', startup], {
      cwd: new URL('..', import.meta.url), encoding: 'utf8', timeout: 5000,
      env: { LIVE_DATA_DIR: dir, LIVE_LLM_PROFILE: 'openai-compatible', LIVE_LLM_BASE_URL: 'https://gateway.example.org/v1',
        LIVE_LLM_MODEL: 'custom-cloud', LIVE_LLM_API_KEY: 'mock', LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local',
        INSTALL_TRIAL_ENABLED: '1', ...(cap && { INSTALL_TRIAL_MAX_COST_YUAN: cap }) },
    });
    assert.equal(result.status, 1);
    assert.match(result.stderr, /安装试用.*没有已登记费率/);
    assert.doesNotMatch(result.stdout, /listening/);
  }
  const store = new Store(dir);
  t.after(() => store.db.close());
  assert.deepEqual(new InstallTrials(store.db).list(), []);
  const { id } = store.createKey('offline');
  const disabled = spawnSync(process.execPath, ['src/admin.ts', 'keys', 'disable', id], { encoding: 'utf8', env: { LIVE_DATA_DIR: dir } });
  assert.equal(disabled.status, 0);
  assert.match(disabled.stdout, /网关未运行/);
  assert.equal(store.isKeyActive(id), false);
});

test('debug console, desk and assets are served alongside health and the website trial while install trials default to disabled', async t => {
  const { Server } = await import('node:http');
  const { Readable } = await import('node:stream');
  const dir = mkdtempSync(join(tmpdir(), 'vivic-web-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  Object.assign(process.env, {
    LIVE_LLM_BASE_URL: 'http://127.0.0.1:11434/v1', LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local',
    LIVE_DATA_DIR: dir, TRIAL_ORIGINS: 'https://desk.example.org', PUBLIC_BASE_URL: 'https://voice.example.org/proxy/',
  });
  delete process.env.INSTALL_TRIAL_ENABLED;
  process.env.LIVE_API_KEYS = 'paid-key';
  const store = new Store(dir);
  t.after(() => store.db.close());
  const issued = new InstallTrials(store.db).issue('192.0.2.1');
  assert.ok('api_key' in issued.body);
  const auth = { authorization: 'Bearer ' + issued.body.api_key };
  let server!: InstanceType<typeof Server>;
  t.mock.method(Server.prototype, 'listen', function (this: InstanceType<typeof Server>) { server = this; return this; });
  await import('../src/server.ts');

  const get = (url: string, method = 'GET', headers: Record<string, string> = {}) =>
    new Promise<{ status: number; type: string; body: Buffer }>(resolve => {
      const req = Object.assign(Readable.from([]), { url, method, headers, socket: { remoteAddress: '127.0.0.1' } });
      let status: number, type: string;
      server.emit('request', req, {
        writeHead(n: number, h = {} as Record<string, string>) { status = n; type = h['Content-Type']; return this; },
        end(body = '') { resolve({ status, type, body: Buffer.from(body) }); },
      });
    });
  for (const path of ['/', '/index.html', '/demo', '/demo/']) {
    const page = await get(path);
    assert.equal(page.status, 200);
    assert.match(page.type, /text\/html/);
    assert.match(page.body.toString(), /id="endpoint"/);
    assert.equal(page.body.includes('id="desk"'), path.startsWith('/demo'));
    if (path.startsWith('/demo')) {
      const base = page.body.toString().match(/<base href="([^"]+)"/)?.[1];
      assert.ok(base);
      const documentBase = new URL(base, 'https://voice.example.org/proxy' + path);
      assert.equal(new URL('desk.js', documentBase).pathname, '/proxy/desk.js');
    }
  }
  for (const [path, type] of [['/desk.css', 'text/css'], ['/desk.js', 'text/javascript'], ['/img/song-ship.jpg', 'image/jpeg']]) {
    const res = await get(path);
    assert.equal(res.status, 200);
    assert.equal(res.type.split(';')[0], type);
    assert.ok(res.body.length > 0);
  }
  for (const path of ['/img/missing.jpg', '/img/../src/config.ts', '/.env']) assert.equal((await get(path)).status, 404);
  assert.equal(JSON.parse((await get('/healthz')).body.toString()).ok, true);
  assert.equal((await get('/v1/trial/token', 'POST', { origin: 'https://other.example.org' })).status, 403);
  const claimed = await get('/v1/trial/token', 'POST', { origin: 'https://desk.example.org', host: 'untrusted.example.org' });
  assert.equal(claimed.status, 200);
  assert.equal(JSON.parse(claimed.body.toString()).url, 'wss://voice.example.org/proxy/v1/realtime?model=duplex-live-1');
  assert.equal((await get('/v1/trial/install', 'POST')).status, 403);
  assert.equal((await get('/v1/trial/install/status', 'GET', auth)).status, 403);
  assert.equal((await get('/v1/models', 'GET', auth)).status, 403);
  for (const headers of [auth, { 'sec-websocket-protocol': 'realtime, bearer.' + issued.body.api_key }]) {
    let response = '';
    server.emit('upgrade', { url: '/v1/realtime?model=test', headers },
      Object.assign(new EventEmitter(), { end(message: string) { response = message; } }), Buffer.alloc(0));
    assert.match(response, /^HTTP\/1.1 403 Forbidden/);
  }
});

test('调试台握手默认采用云端配置，只有手动选本地才覆盖', t => {
  const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
  const first = html.match(/<select id="optAsr">\s*<option value="([^"]*)"/)![1];
  assert.equal(first, '');
  const onOpen = html.match(/sock\.onopen = (\(\) => \{[\s\S]*?\n  \});/)![1];
  for (const selected of [first, 'local']) {
    const sock = {}, sent: any[] = [];
    runInNewContext('(' + onOpen + ')()', { sock, ws: sock, deskMode: false, send: (msg: any) => sent.push(JSON.parse(JSON.stringify(msg))),
      $: (id: string) => ({ value: id === 'optAsr' ? selected : 'none' }) });
    const [attach] = sent;
    assert.equal(attach.action, 'attach_session');
    assert.equal(Object.hasOwn(attach, 'asr_provider'), selected !== '');
    const h = harness({ llm: () => llmText('') }, { env: { LIVE_ASR_PROVIDER: 'volc' }, attach });
    t.after(() => h.session.close());
    assert.equal(h.find('session_attached')[0].data.asr_provider, selected || 'volc');
  }
});

test('三份文档的离线启动命令覆盖 .env 的第三方模型地址、云端语音与搜索', t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-env-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const envFile = join(dir, '.env');
  writeFileSync(envFile, [
    'LIVE_LLM_PROFILE=openai-compatible', 'LIVE_LLM_BASE_URL=https://gateway.example.org/v1', 'LIVE_LLM_MODEL=custom-cloud',
    'LIVE_ASR_PROVIDER=volc', 'LIVE_TTS_PROVIDER=volc', 'LIVE_TTS_SPEAKER=stella', 'LIVE_SEARCH_PROVIDER=tavily', 'LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS=3456',
  ].join('\n'));
  for (const file of ['README.md', 'README_ZH.md', 'docs/local-inference.md']) {
    const guide = readFileSync(new URL('../' + file, import.meta.url), 'utf8').replace(/\\\r?\n/g, ' ');
    const command = guide.split('\n').find(line => line.startsWith('LIVE_LLM_PROFILE=sglang ') && line.endsWith(' npm start'));
    assert.ok(command, file + ' 缺少离线启动命令');
    const env = Object.fromEntries(Array.from(command.matchAll(/(?:^|\s)([A-Z_]+)=(\S*)/g), m => [m[1], m[2]]));
    for (const [name, value] of Object.entries({
      LIVE_LLM_BASE_URL: 'http://127.0.0.1:30000/v1', LIVE_LLM_MODEL: '', LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local', LIVE_TTS_SPEAKER: '0', LIVE_SEARCH_PROVIDER: 'off',
    })) assert.equal(env[name], value, file + ' 未显式覆盖 ' + name);
    const config = new URL('../src/config.ts', import.meta.url).href;
    const result = spawnSync(process.execPath, ['--env-file', envFile, '--input-type=module', '-e',
      `import { loadConfig } from ${JSON.stringify(config)}; const { llm, asr, tts, search } = loadConfig();
       console.log(JSON.stringify([llm.profile, llm.offline, llm.baseUrl, llm.model, asr.provider, tts.provider, tts.defaultSpeaker, search.provider, llm.firstTokenTimeoutMs]));`],
      { encoding: 'utf8', env });
    assert.equal(result.status, 0, file + ': ' + result.stderr);
    assert.deepEqual(JSON.parse(result.stdout), ['sglang', true, 'http://127.0.0.1:30000/v1', '', 'local', 'local', '0', 'off', 3456], file);
  }
});

test('DeepSeek 官方旧名及本机代理转发的 deepseek 档案均正确计费', async () => {
  const { llmRates } = await import('../src/llmPricing.ts');
  const { loadConfig } = await import('../src/config.ts');
  for (const model of ['deepseek-v4-flash', 'deepseek-v4-flash-vision-exp']) {
    const cfg = loadConfig({ LIVE_LLM_PROFILE: 'deepseek', DEEPSEEK_API_KEY: 'k', LIVE_LLM_MODEL: model, LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local' });
    assert.deepEqual(llmRates(cfg.llm), { hit: 0.04, miss: 2, output: 8 }, model);
  }
  const proxiedPro = loadConfig({
    LIVE_LLM_PROFILE: 'deepseek', LIVE_LLM_BASE_URL: 'http://127.0.0.1:8080/v1', DEEPSEEK_API_KEY: 'k',
    LIVE_LLM_MODEL: 'deepseek-v4-pro', LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local',
  });
  assert.deepEqual(llmRates(proxiedPro.llm), { hit: 0.30, miss: 9, output: 27 });
});
