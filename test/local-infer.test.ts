import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { mkdtempSync, rmSync } from 'node:fs';
import { devNull, tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AddressInfo } from 'node:net';
import { LLM_PROFILES, loadConfig, type Config } from '../src/config.ts';
import { runAgent } from '../src/sandbox/agent.ts';
import {
  chat,
  effectiveToolMode,
  LlmError,
  modelsEndpoint,
  probeLlmModel,
  type ChatMessage,
  type LlmEvent,
  type ToolSpec,
} from '../src/providers/llm.ts';
import { RealtimeSession } from '../src/session.ts';
import { Store } from '../src/store.ts';
import { FakeAsr, llmText, sleep } from './helpers.ts';

async function startFakeServer(
  t: TestContext,
  handler: (req: IncomingMessage, res: ServerResponse) => void | Promise<void>,
): Promise<string> {
  const server = createServer((req, res) => {
    Promise.resolve(handler(req, res)).catch(err => {
      if (!res.headersSent) res.writeHead(500);
      res.end(String((err as Error)?.message ?? err));
    });
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => resolve());
  });
  t.after(async () => {
    server.closeAllConnections?.();
    await new Promise<void>(resolve => server.close(() => resolve()));
  });
  const { port } = server.address() as AddressInfo;
  return `http://127.0.0.1:${port}`;
}

async function readJson(req: IncomingMessage): Promise<any> {
  const chunks: Buffer[] = [];
  for await (const c of req) chunks.push(Buffer.from(c));
  const raw = Buffer.concat(chunks).toString('utf8');
  return raw ? JSON.parse(raw) : {};
}

function writeSseText(res: ServerResponse, chunks: string[], finishReason = 'stop') {
  res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-cache' });
  for (const delta of chunks) {
    res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: delta } }] })}\n\n`);
  }
  res.write(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: finishReason }] })}\n\n`);
  res.write('data: [DONE]\n\n');
  res.end();
}

async function collectEvents(gen: AsyncGenerator<LlmEvent>): Promise<LlmEvent[]> {
  const out: LlmEvent[] = [];
  for await (const ev of gen) out.push(ev);
  return out;
}

const consultTool: ToolSpec = {
  type: 'function',
  function: { name: 'openclaw_agent_consult', description: '咨询宿主机助手', parameters: { type: 'object' } },
};

function toolTurn(llm: Config['llm']) {
  return collectEvents(chat(llm, [{ role: 'user', content: '测试' }], [consultTool], new AbortController().signal));
}

test('默认行为保持不变，三种后端档案（deepseek / openai-compatible / sglang）正确解析并拒绝离线冲突配置', () => {
  // 1. 不传任何新变量：完全保持原有 DeepSeek 默认值
  const def = loadConfig({});
  assert.equal(def.llm.profile, 'deepseek');
  assert.equal(def.llm.baseUrl, 'https://api.deepseek.com');
  assert.equal(def.llm.model, 'deepseek-flash');
  assert.deepEqual(def.llm.extraBody, { thinking: { type: 'disabled' } });
  assert.equal(def.llm.allowKeyless, false);
  assert.equal(def.llm.toolMode, 'native');
  assert.equal(def.llm.requestTimeoutMs, undefined);
  assert.equal(def.llm.firstTokenTimeoutMs, undefined);
  assert.equal(def.llm.idleTimeoutMs, 20_000);
  assert.equal(def.asr.provider, 'volc');
  assert.equal(def.tts.provider, 'volc');
  assert.equal(def.search.provider, 'bing');

  const withDsKey = loadConfig({ DEEPSEEK_API_KEY: 'ds_key' });
  assert.equal(withDsKey.llm.profile, 'deepseek');
  assert.equal(withDsKey.llm.apiKey, 'ds_key');
  assert.equal(withDsKey.deepseek.apiKey, 'ds_key');
  assert.equal(withDsKey.search.provider, 'deepseek');

  // 2. 非 DeepSeek 地址自动归入 openai-compatible 档案
  const compat = loadConfig({
    LIVE_LLM_BASE_URL: 'https://api.openai.example/v1/',
    LIVE_LLM_API_KEY: 'sk-compat',
    LIVE_LLM_MODEL: 'gpt-4o-mini',
  });
  assert.equal(compat.llm.profile, 'openai-compatible');
  assert.equal(compat.llm.baseUrl, 'https://api.openai.example/v1');
  assert.equal(compat.llm.model, 'gpt-4o-mini');
  assert.deepEqual(compat.llm.extraBody, {});
  assert.equal(compat.llm.allowKeyless, false);
  assert.equal(compat.llm.toolMode, 'native');
  assert.equal(compat.deepseek.apiKey, '');

  const localCompat = loadConfig({ LIVE_LLM_BASE_URL: 'http://127.0.0.1:11434/v1' });
  assert.equal(localCompat.llm.profile, 'openai-compatible');
  assert.equal(localCompat.llm.allowKeyless, true);

  // 显式指定 deepseek 档案但走自建代理域名时，仍保留 DeepSeek 默认模型与关闭思考
  const proxyDs = loadConfig({
    LIVE_LLM_PROFILE: 'deepseek',
    LIVE_LLM_BASE_URL: 'https://proxy.example/v1',
    LIVE_LLM_API_KEY: 'k',
  });
  assert.equal(proxyDs.llm.profile, 'deepseek');
  assert.equal(proxyDs.llm.model, 'deepseek-flash');
  assert.deepEqual(proxyDs.llm.extraBody, { thinking: { type: 'disabled' } });

  // 3. sglang 档案：默认本地 30000 端口、无密钥、本地 ASR/TTS、禁用一切云端密钥与外网搜索
  const sg = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    DEEPSEEK_API_KEY: 'should_not_leak',
    VOLC_API_KEY: 'should_not_leak_volc',
    LOCAL_ASR_URL: 'ws://127.0.0.1:16006',
    LOCAL_TTS_URL: 'http://127.0.0.1:16007',
  });
  assert.equal(sg.llm.profile, 'sglang');
  assert.equal(sg.llm.baseUrl, 'http://127.0.0.1:30000/v1');
  assert.equal(sg.llm.allowKeyless, true);
  assert.equal(sg.llm.apiKey, '');
  assert.equal(sg.llm.offlineAllowClientTools, false);
  assert.equal(loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_OFFLINE_ALLOW_CLIENT_TOOLS: 'true' }).llm.offlineAllowClientTools, false);
  assert.equal(sg.llm.model, '');
  assert.deepEqual(sg.llm.extraBody, {});
  assert.equal(sg.llm.toolMode, 'auto');
  assert.equal(sg.llm.toolFallback, 'prompt');
  assert.equal(sg.llm.requestTimeoutMs, 60_000);
  assert.equal(sg.llm.firstTokenTimeoutMs, 15_000);
  assert.equal(sg.asr.provider, 'local');
  assert.equal(sg.asr.localUrl, 'ws://127.0.0.1:16006');
  assert.equal(sg.asr.apiKey, '');
  assert.equal(sg.tts.provider, 'local');
  assert.equal(sg.tts.localUrl, 'http://127.0.0.1:16007');
  assert.equal(sg.tts.apiKey, '');
  assert.equal(sg.tts.defaultSpeaker, '0');
  assert.equal(sg.deepseek.apiKey, '');
  assert.equal(sg.search.provider, 'off');

  // 超时设为 0 表示显式关闭
  const sgNoTimeout = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_REQUEST_TIMEOUT_MS: '0',
    LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS: '0',
    LIVE_LLM_IDLE_TIMEOUT_MS: '0',
  });
  assert.equal(sgNoTimeout.llm.requestTimeoutMs, undefined);
  assert.equal(sgNoTimeout.llm.firstTokenTimeoutMs, undefined);
  assert.equal(sgNoTimeout.llm.idleTimeoutMs, 0);

  // 非法配置与离线冲突拦截
  assert.deepEqual(Object.keys(LLM_PROFILES), ['deepseek', 'openai-compatible', 'sglang']);
  assert.throws(() => loadConfig({ LIVE_LLM_PROFILE: 'unknown' }), /LIVE_LLM_PROFILE/);
  assert.throws(() => loadConfig({ LIVE_LLM_TOOL_MODE: 'magic' }), /LIVE_LLM_TOOL_MODE/);
  assert.throws(() => loadConfig({ LIVE_LLM_TOOL_FALLBACK: 'native' }), /LIVE_LLM_TOOL_FALLBACK/);
  assert.throws(() => loadConfig({ LIVE_LLM_REQUEST_TIMEOUT_MS: '-5' }), /LIVE_LLM_REQUEST_TIMEOUT_MS/);
  assert.throws(() => loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_ASR_PROVIDER: 'volc' }), /LIVE_ASR_PROVIDER/);
  assert.throws(() => loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_TTS_PROVIDER: 'deepseek' }), /LIVE_TTS_PROVIDER/);
  assert.throws(() => loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_SEARCH_PROVIDER: 'bing' }), /LIVE_SEARCH_PROVIDER/);
  assert.throws(() => loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_LLM_BASE_URL: 'https://api.deepseek.com/v1' }), /LIVE_LLM_BASE_URL/);
  assert.throws(() => loadConfig({ LIVE_LLM_PROFILE: 'sglang', LOCAL_TTS_URL: 'https://openspeech.bytedance.com' }), /LOCAL_TTS_URL/);
});

test('启动鉴权：sglang 允许内网无密钥并探测模型，显式远程兼容网关拒绝借用 DeepSeek 密钥', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-sglang-startup-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));

  let sawAuthHeader: string | undefined;
  const origin = await startFakeServer(t, (req, res) => {
    sawAuthHeader = req.headers.authorization;
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        object: 'list',
        data: [{ id: 'Qwen/Qwen2.5-32B-Instruct-AWQ', object: 'model', owned_by: 'sglang' }],
      }));
      return;
    }
    res.writeHead(404).end();
  });

  const startup = `
    import { Server } from 'node:http';
    Server.prototype.listen = function (_port, _host, cb) { cb?.(); return this; };
    await import('./src/server.ts');
  `;

  const execFileAsync = promisify(execFile);
  const runStartup = async (env: NodeJS.ProcessEnv) => {
    try {
      const { stdout, stderr } = await execFileAsync(process.execPath, ['--input-type=module', '-e', startup], {
        cwd: new URL('..', import.meta.url),
        encoding: 'utf8',
        timeout: 5000,
        env,
      });
      return { status: 0, stdout, stderr };
    } catch (err: any) {
      return { status: err?.code ?? null, stdout: String(err?.stdout ?? ''), stderr: String(err?.stderr ?? '') };
    }
  };

  // 1. 连假 SGLang 服务启动：自动探测模型名且不发 Authorization 头
  const ok = await runStartup({
    PATH: process.env.PATH,
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: `${origin}/v1`,
    LIVE_DATA_DIR: dir,
  });
  assert.equal(ok.status, 0, ok.stderr);
  assert.equal(sawAuthHeader, undefined);
  assert.match(ok.stdout, /已探测本地模型：Qwen\/Qwen2\.5-32B-Instruct-AWQ/);
  assert.match(ok.stdout, /llm=Qwen\/Qwen2\.5-32B-Instruct-AWQ@/);

  // 2. 局域网非回环地址 + SGLang 暂未就绪：无密钥不报错退出，打印中文告警后继续监听
  const lan = await runStartup({
    PATH: process.env.PATH,
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: 'http://192.0.2.10:30000/v1',
    LIVE_LLM_REQUEST_TIMEOUT_MS: '60',
    LIVE_DATA_DIR: dir,
  });
  assert.equal(lan.status, 0, lan.stderr);
  assert.match(lan.stderr, /启动时探测 \/v1\/models 未成功/);
  assert.match(lan.stdout, /duplex-live listening/);

  const remoteEnv = {
    LIVE_LLM_BASE_URL: 'https://gateway.example/v1',
    LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local',
    DEEPSEEK_API_KEY: 'search-only', LIVE_DATA_DIR: dir,
  };
  assert.equal(loadConfig(remoteEnv).llm.apiKey, 'search-only', '兼容旧部署');
  assert.equal(loadConfig({ ...remoteEnv, LIVE_LLM_PROFILE: 'deepseek' }).llm.apiKey, 'search-only');
  const remote = { ...remoteEnv, LIVE_LLM_PROFILE: 'openai-compatible' };
  assert.equal(loadConfig(remote).llm.apiKey, '');
  assert.equal(loadConfig(remote).deepseek.apiKey, 'search-only');
  const denied = await runStartup(remote);
  assert.equal(denied.status, 1, denied.stderr);
  assert.match(denied.stderr, /missing LLM key/);
});

test('无密钥请求省略 Authorization 头，模型探测兼容有无 /v1 后缀并缓存模型名', async t => {
  let modelHits = 0;
  const chatAuthHeaders: (string | undefined)[] = [];
  const chatModels: string[] = [];

  const origin = await startFakeServer(t, async (req, res) => {
    if (req.method === 'GET' && req.url === '/v1/models') {
      modelHits++;
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [{ id: 'Qwen3-14B-Instruct' }] }));
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      chatAuthHeaders.push(req.headers.authorization);
      const body = await readJson(req);
      chatModels.push(body.model);
      writeSseText(res, ['你好，', '我是本地模型。']);
      return;
    }
    res.writeHead(404).end();
  });

  assert.equal(modelsEndpoint(`${origin}/v1`), `${origin}/v1/models`);
  assert.equal(modelsEndpoint(origin), `${origin}/v1/models`);

  // 不带 /v1 后缀的 baseUrl 在 sglang 档案下也能正确命中 /v1/models 与 /v1/chat/completions
  const cfg = loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_LLM_BASE_URL: origin });
  assert.equal(cfg.llm.model, '');

  const first = await collectEvents(chat(cfg.llm, [{ role: 'user', content: '你好' }], [], new AbortController().signal));
  const second = await collectEvents(chat(cfg.llm, [{ role: 'user', content: '再说一句' }], [], new AbortController().signal));

  assert.equal(modelHits, 1, '/v1/models 只在首次未设模型名时探测一次');
  assert.equal(cfg.llm.model, 'Qwen3-14B-Instruct');
  assert.deepEqual(chatModels, ['Qwen3-14B-Instruct', 'Qwen3-14B-Instruct']);
  assert.deepEqual(chatAuthHeaders, [undefined, undefined]);
  assert.equal(first.filter(e => e.type === 'text').map(e => e.delta).join(''), '你好，我是本地模型。');
  assert.equal(second.filter(e => e.type === 'text').map(e => e.delta).join(''), '你好，我是本地模型。');

  // 配置了 LIVE_LLM_API_KEY 时照常附带 Bearer 头
  const authed = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: `${origin}/v1`,
    LIVE_LLM_API_KEY: 'sglang-token',
    LIVE_LLM_MODEL: 'custom-model',
  });
  await probeLlmModel(authed.llm);
  await collectEvents(chat(authed.llm, [{ role: 'user', content: '测试鉴权' }], [], new AbortController().signal));
  assert.equal(chatAuthHeaders.at(-1), 'Bearer sglang-token');
  assert.equal(chatModels.at(-1), 'custom-model');
});

test('原生工具调用失败一次后自动降级为提示词约束并记日志，后续轮次直接走降级且可配置关闭工具', async t => {
  const seenRequests: any[] = [];
  let promptRound = 0;

  const origin = await startFakeServer(t, async (req, res) => {
    if (req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [{ id: 'Qwen2.5-14B-Instruct' }] }));
      return;
    }
    const body = await readJson(req);
    seenRequests.push(body);
    if (body.tools) {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'tool call parser is not set on this server' } }));
      return;
    }
    promptRound++;
    if (promptRound === 1) {
      // 故意把 <tool_call> 标签切碎到多个 SSE 分片，验证流式拦截不会把标签漏给语音合成
      writeSseText(res, [
        '我查一下。',
        '<tool_',
        'call>{"name":"lookup_weather","arguments":{"city":"杭州"}}</tool',
        '_call>',
      ]);
      return;
    }
    writeSseText(res, ['杭州今天晴，二十二度。']);
  });

  const warnings: string[] = [];
  t.mock.method(console, 'warn', (...args: unknown[]) => {
    warnings.push(args.map(String).join(' '));
  });

  const tools: ToolSpec[] = [{
    type: 'function',
    function: {
      name: 'lookup_weather',
      description: '查询城市天气',
      parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    },
  }];

  const cfg = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: `${origin}/v1`,
    LIVE_LLM_MODEL: 'Qwen2.5-14B-Instruct',
  });
  assert.equal(effectiveToolMode(cfg.llm), 'native');

  // 第一轮：先尝试原生 tools（400）-> 记日志降级 -> 自动以提示词约束重试成功并解析出 tool_calls
  const baseMessages: ChatMessage[] = [
    { role: 'system', content: '你是语音助手。' },
    { role: 'user', content: '杭州天气怎么样' },
  ];
  const turn1 = await collectEvents(chat(cfg.llm, baseMessages, tools, new AbortController().signal));
  assert.equal(effectiveToolMode(cfg.llm), 'prompt');
  assert.equal(seenRequests.length, 2);
  assert.equal(Array.isArray(seenRequests[0].tools), true);
  assert.equal(seenRequests[1].tools, undefined);
  assert.match(String(seenRequests[1].messages[0].content), /lookup_weather/);
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /原生工具调用失败.*自动降级为提示词约束模式/);

  const turn1Text = turn1.filter(e => e.type === 'text').map(e => e.delta).join('');
  assert.equal(turn1Text, '我查一下。');
  const toolEvent = turn1.find(e => e.type === 'tool_calls');
  assert.ok(toolEvent && toolEvent.type === 'tool_calls');
  assert.equal(toolEvent.complete, true);
  assert.equal(toolEvent.calls.length, 1);
  assert.equal(toolEvent.calls[0].function.name, 'lookup_weather');
  assert.deepEqual(JSON.parse(toolEvent.calls[0].function.arguments), { city: '杭州' });

  // 第二轮（带历史 tool_calls 与 tool 消息）：直接走提示词模式，不再触发失败请求，也不向服务端发 role=tool
  const followUpMessages: ChatMessage[] = [
    ...baseMessages,
    { role: 'assistant', content: turn1Text, tool_calls: toolEvent.calls },
    { role: 'tool', tool_call_id: toolEvent.calls[0].id, content: '{"weather":"晴","temp":22}' },
  ];
  const turn2 = await collectEvents(chat(cfg.llm, followUpMessages, tools, new AbortController().signal));
  assert.equal(seenRequests.length, 3, '第二轮只发一次请求，不再尝试原生 tools');
  assert.equal(seenRequests[2].tools, undefined);
  assert.ok(seenRequests[2].messages.every((m: any) => m.role !== 'tool' && !m.tool_calls));
  assert.ok(seenRequests[2].messages.some((m: any) => String(m.content).includes('tool_response')));
  assert.equal(turn2.filter(e => e.type === 'text').map(e => e.delta).join(''), '杭州今天晴，二十二度。');
  assert.equal(warnings.length, 1, '降级日志只记一次');

  // 可配 LIVE_LLM_TOOL_MODE=off：既不发 tools，也不注入工具提示词
  const offCfg = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: `${origin}/v1`,
    LIVE_LLM_MODEL: 'Qwen2.5-14B-Instruct',
    LIVE_LLM_TOOL_MODE: 'off',
  });
  await collectEvents(chat(offCfg.llm, baseMessages, tools, new AbortController().signal));
  const offReq = seenRequests.at(-1);
  assert.equal(offReq.tools, undefined);
  assert.ok(!String(offReq.messages[0].content).includes('lookup_weather'));
});

test('首字超时、请求总超时与流式断线均抛出清晰的中文 LlmError', async t => {
  const origin = await startFakeServer(t, (req, res) => {
    if (req.url === '/slow-first/chat/completions') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
      res.write(': keep-alive\n\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n');
      const timer = setTimeout(() => {
        writeSseText(res, ['太晚了']);
      }, 400);
      req.on('close', () => clearTimeout(timer));
      return;
    }
    if (req.url === '/slow-total/chat/completions') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: '先出首字，' } }] })}\n\n`);
      const timer = setTimeout(() => {
        res.write('data: [DONE]\n\n');
        res.end();
      }, 450);
      req.on('close', () => clearTimeout(timer));
      return;
    }
    if (req.url === '/drop-reset/chat/completions') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: '说到一半' } }] })}\n\n`);
      setTimeout(() => res.destroy(), 15);
      return;
    }
    if (req.url === '/drop-eof/chat/completions') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: '没有结束符' } }] })}\n\n`);
      res.end();
      return;
    }
    res.writeHead(404).end();
  });

  // 1. 首字超时（即使已收到 HTTP 200 头、keep-alive 和空 role 首包）
  const firstTokenCfg = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: `${origin}/slow-first`,
    LIVE_LLM_MODEL: 'm',
    LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS: '70',
    LIVE_LLM_REQUEST_TIMEOUT_MS: '1000',
  });
  await assert.rejects(
    collectEvents(chat(firstTokenCfg.llm, [{ role: 'user', content: '你好' }], [], new AbortController().signal)),
    (err: unknown) => {
      assert.ok(err instanceof LlmError);
      assert.equal(err.code, 'llm_first_token_timeout');
      assert.match(err.message, /首字响应超时/);
      return true;
    },
  );

  // 2. 请求总超时（首字按时到达，但整轮迟迟不结束）
  const totalCfg = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: `${origin}/slow-total`,
    LIVE_LLM_MODEL: 'm',
    LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS: '400',
    LIVE_LLM_REQUEST_TIMEOUT_MS: '100',
  });
  const streamedBeforeTimeout: string[] = [];
  await assert.rejects(
    (async () => {
      for await (const ev of chat(totalCfg.llm, [{ role: 'user', content: '你好' }], [], new AbortController().signal)) {
        if (ev.type === 'text') streamedBeforeTimeout.push(ev.delta);
      }
    })(),
    (err: unknown) => {
      assert.ok(err instanceof LlmError);
      assert.equal(err.code, 'llm_request_timeout');
      assert.match(err.message, /模型请求超时/);
      return true;
    },
  );
  assert.deepEqual(streamedBeforeTimeout, ['先出首字，']);

  // 3. 流式断线（连接重置与无结束符提前闭合）均报清楚的中文错误
  for (const suffix of ['drop-reset', 'drop-eof']) {
    const dropCfg = loadConfig({
      LIVE_LLM_PROFILE: 'sglang',
      LIVE_LLM_BASE_URL: `${origin}/${suffix}`,
      LIVE_LLM_MODEL: 'm',
    });
    await assert.rejects(
      collectEvents(chat(dropCfg.llm, [{ role: 'user', content: '你好' }], [], new AbortController().signal)),
      (err: unknown) => {
        assert.ok(err instanceof LlmError);
        assert.equal(err.code, 'llm_stream_disconnected');
        assert.match(err.message, /流式连接/);
        assert.match(err.userMessage, /流式连接中断/);
        return true;
      },
    );
  }
});

test('sglang 显式允许离线客户端工具后，本地 TTS、工具降级、长期记忆与断线提示可用', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-sglang-session-'));
  const store = new Store(dir);
  t.after(() => {
    store.db.close();
    rmSync(dir, { recursive: true, force: true });
  });

  let llmTurn = 0;
  let disconnectNext = false;
  const llmRequests: any[] = [];
  const localTtsTexts: string[] = [];

  const sglangOrigin = await startFakeServer(t, async (req, res) => {
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [{ id: 'Qwen2.5-32B-Instruct-AWQ' }] }));
      return;
    }
    if (req.method === 'POST' && req.url === '/v1/chat/completions') {
      const body = await readJson(req);
      llmRequests.push(body);
      if (body.tools) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'native tools disabled' }));
        return;
      }
      const userPrompt = String(body.messages.at(-1)?.content ?? '');
      if (userPrompt.includes('长期记忆')) {
        writeSseText(res, ['["用户住在成都"]']);
        return;
      }
      if (disconnectNext) {
        disconnectNext = false;
        res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: '半句话' } }] })}\n\n`);
        res.end();
        return;
      }
      llmTurn++;
      if (llmTurn === 1) {
        writeSseText(res, ['我看一下。<tool_call>{"name":"read_sensor","arguments":{"room":"客厅"}}</tool_call>']);
        return;
      }
      writeSseText(res, ['客厅现在二十四度。']);
      return;
    }
    res.writeHead(404).end();
  });

  const localTtsOrigin = await startFakeServer(t, async (req, res) => {
    if (req.method === 'POST' && req.url === '/tts') {
      const body = await readJson(req);
      localTtsTexts.push(body.text);
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      res.end(Buffer.alloc(9600, 2)); // 100ms 48kHz PCM16
      return;
    }
    res.writeHead(404).end();
  });

  // 拦截全局 fetch：一旦出现任何非 127.0.0.1 的外网请求（如火山 TTS 预热、必应/DeepSeek 搜索）立即失败
  const realFetch = globalThis.fetch;
  t.mock.method(globalThis, 'fetch', (input: string | URL | Request, init?: RequestInit) => {
    const rawUrl = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const host = new URL(rawUrl).hostname;
    assert.equal(host, '127.0.0.1', `sglang 离线模式出现了外网请求：${rawUrl}`);
    assert.equal(init?.redirect, 'error', `离线请求必须拒绝重定向：${rawUrl}`);
    return realFetch(input, init);
  });
  t.mock.method(console, 'warn', () => {});

  const cfg = loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_LLM_BASE_URL: `${sglangOrigin}/v1`,
    LIVE_OFFLINE_ALLOW_CLIENT_TOOLS: '1',
    LOCAL_TTS_URL: localTtsOrigin,
    LIVE_USAGE_LOG: join(dir, 'usage.jsonl'),
  });

  const events: any[] = [];
  let audioPackets = 0;
  const asr = new FakeAsr();
  const session = new RealtimeSession(cfg, {
    sendJson: e => events.push(e),
    sendBinary: () => { audioPackets++; },
    close: () => {},
  }, { user: 'local_owner', store, createAsr: () => asr as any });

  // sglang 档案下拒绝客户端切换云端 ASR
  session.onText(JSON.stringify({ action: 'attach_session', asr_provider: 'volc' }));
  assert.equal(events.at(-1)?.action, 'error');
  assert.match(events.at(-1)?.data.error.message, /本地离线模式/);

  session.onText(JSON.stringify({
    action: 'attach_session',
    memory_scope: 'user',
    delegation: { type: 'client' },
  }));
  assert.equal(events.find(e => e.action === 'session_attached')?.data.asr_provider, 'local');
  assert.equal(events.find(e => e.action === 'session_attached')?.data.delegation, 'client');

  session.onText(JSON.stringify({
    action: 'session.update',
    session: {
      tools: [{
        name: 'read_sensor',
        description: '读取房间温度传感器',
        parameters: { type: 'object', properties: { room: { type: 'string' } }, required: ['room'] },
      }],
    },
  }));

  const waitFor = async (action: string, count = 1) => {
    const deadline = Date.now() + 3000;
    while (events.filter(e => e.action === action).length < count && Date.now() < deadline) await sleep(10);
    const matched = events.filter(e => e.action === action);
    assert.ok(matched.length >= count, `timeout waiting for ${action}`);
    return matched;
  };

  // 第 1 轮：我在成都，帮我看下客厅温度 -> 自动探测模型 + 工具降级 + 客户端工具调用 + 本地 TTS 合成
  asr.say('我住在成都，帮我看下客厅温度', true);
  const [fnCall] = await waitFor('response.function_call_arguments.done');
  assert.equal(fnCall.data.name, 'read_sensor');
  assert.deepEqual(JSON.parse(fnCall.data.arguments), { room: '客厅' });
  // 确认 web_search 在离线档案下不会暴露给模型
  assert.ok(!String(llmRequests[1].messages[0].content).includes('web_search'));

  const [audio1] = await waitFor('response.audio.done');
  session.onText(JSON.stringify({ action: 'playback.completed', ...audio1.data }));
  await waitFor('response.ended');

  // 提交客户端工具结果 -> 触发第 2 轮口头回答
  session.onText(JSON.stringify({
    action: 'conversation.item.create',
    item: { type: 'function_call_output', call_id: fnCall.data.call_id, output: '{"temp":24}' },
  }));
  session.onText(JSON.stringify({ action: 'response.create', response: { call_ids: [fnCall.data.call_id] } }));
  const audioDone2 = await waitFor('response.audio.done', 2);
  session.onText(JSON.stringify({ action: 'playback.completed', ...audioDone2[1].data }));
  await waitFor('response.ended', 2);

  assert.deepEqual(localTtsTexts, ['我看一下。', '客厅现在二十四度。']);
  assert.ok(audioPackets > 0);

  // 第 3 轮：模拟 SGLang 流式断线 -> 客户端收到具体易懂的中文错误提示
  disconnectNext = true;
  asr.say('再来一句', true);
  await waitFor('response.ended', 3);
  const upstreamErr = events.filter(e => e.action === 'error' && e.data.error.code === 'upstream_error').at(-1);
  assert.ok(upstreamErr);
  assert.match(upstreamErr.data.error.message, /流式连接中断/);

  // 关闭会话：触发长期记忆更新（同样走本地 SGLang 假服务，零外网），且云端计费为 0
  assert.equal(session.settledCost(), 0);
  session.close();
  const memDeadline = Date.now() + 3000;
  while (!store.getMemory('default', 'local_owner').length && Date.now() < memDeadline) await sleep(15);
  assert.deepEqual(store.getMemory('default', 'local_owner'), ['用户住在成都']);

  // 后台执行器（runAgent）在 sglang 离线档案下同样隐藏 web_search 与 open_url，仅允许本地文件工具
  const csvFile = store.putFile('default', 'sales.csv', Buffer.from('产品,销量\n耳机,12\n音箱,8\n'), 'user_data');
  let agentToolsSeen: string[] = [];
  const agentOrigin = await startFakeServer(t, async (req, res) => {
    const body = await readJson(req);
    agentToolsSeen = (body.tools ?? []).map((x: any) => x.function.name);
    const hasToolOutput = body.messages.some((m: any) => m.role === 'tool');
    if (!hasToolOutput) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'c1', function: { name: 'csv_summary', arguments: JSON.stringify({ file_id: csvFile.id, sum_columns: ['销量'] }) } }] }, finish_reason: 'tool_calls' }] })}\n\ndata: [DONE]\n\n`);
      res.end();
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
    res.write(`data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'c2', function: { name: 'finish', arguments: JSON.stringify({ success: true, summary: '总销量 20 件' }) } }] }, finish_reason: 'tool_calls' }] })}\n\ndata: [DONE]\n\n`);
    res.end();
  });
  const agentCfg = loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_LLM_BASE_URL: `${agentOrigin}/v1`, LIVE_LLM_MODEL: 'm' });
  const agentResult = await runAgent({
    objective: '统计销量总和',
    context: [],
    files: [csvFile],
    tenant: 'default',
    sessionId: 'sess_offline_agent',
    store,
    llm: agentCfg.llm,
    search: agentCfg.search,
    signal: new AbortController().signal,
    onUpdate: () => {},
  });
  assert.equal(agentResult.status, 'succeeded');
  assert.equal(agentResult.result, '总销量 20 件');
  assert.ok(!agentToolsSeen.includes('web_search') && !agentToolsSeen.includes('open_url'));
  assert.deepEqual(agentToolsSeen.sort(), ['csv_summary', 'finish', 'read_file', 'write_file']);
});

test('空闲超时为 0 时不创建计时器，未配置时仍等待 20 秒', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response(llmText('好').join('')));
  const timer = t.mock.method(globalThis, 'setTimeout');
  const cfg = loadConfig({ LIVE_LLM_IDLE_TIMEOUT_MS: '0' });
  await toolTurn(cfg.llm);
  assert.equal(timer.mock.callCount(), 0);
  await toolTurn({ ...cfg.llm, idleTimeoutMs: undefined });
  assert.ok(timer.mock.calls.some(call => call.arguments[1] === 20_000));
});

test('普通 400、422 或流内拒绝不会重试，也不会使后续请求关闭原生工具', async t => {
  const requests: any[] = [];
  let status = 400;
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init: RequestInit) => {
    requests.push(JSON.parse(String(init.body)));
    if (status === 200) return new Response('data: {"error":{"message":"context length exceeded"}}\n\n');
    return new Response('context length exceeded (including 81 tokens in functions)', { status });
  });
  const { llm } = loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_LLM_MODEL: 'local' });
  for (status of [400, 422, 200]) {
    await assert.rejects(toolTurn(llm), (err: unknown) => err instanceof LlmError && /context length exceeded/.test(err.message));
    assert.equal(effectiveToolMode(llm), 'native');
  }
  assert.equal(requests.length, 3);
  assert.ok(requests.every(r => r.tools?.[0]?.function.name === consultTool.function.name));
});

test('文本调用识别跨分片的 JSON 转义和内嵌结束标签，并遵守 prompt 和 off 降级目标', async t => {
  const args = { text: '包含引号 "、标记 </tool_call>、反斜杠 \\ 和组合 \\"</tool_call>' };
  const tag = '<tool_call>' + JSON.stringify({ name: consultTool.function.name, arguments: args }) + '</tool_call>';
  const requests: any[] = [];
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init: RequestInit) => {
    requests.push(JSON.parse(String(init.body)));
    // 每个字符都是单独的 SSE delta，覆盖引号、反斜杠和标签的每一个切分位置。
    return new Response(llmText('之前。' + tag + '之后。').join(''));
  });
  for (const fallback of ['prompt', 'off']) {
    const { llm } = loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_LLM_MODEL: 'local', LIVE_LLM_TOOL_FALLBACK: fallback });
    for (const round of [1, 2]) {
      const events = await toolTurn(llm);
      assert.equal(effectiveToolMode(llm), fallback);
      assert.equal(events.filter(e => e.type === 'text').map(e => e.delta).join(''), '之前。之后。');
      assert.equal(!!requests.at(-1).tools, round === 1);
      const calls = events.find(e => e.type === 'tool_calls');
      if (fallback === 'off') assert.equal(calls, undefined);
      else {
        assert.ok(calls?.complete);
        assert.equal(calls.calls.length, 1);
        assert.equal(calls.calls[0].function.name, consultTool.function.name);
        assert.deepEqual(JSON.parse(calls.calls[0].function.arguments), args);
      }
    }
  }
  assert.equal(requests.length, 4);
});

test('模型列表、SSE 单行及跨数据帧的工具块按 UTF-8 字节限制，超限报 LlmError', async t => {
  let chunks: string[] = [];
  let status = 200;
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(Buffer.from(chunk));
      controller.close();
    },
  }), { status }));
  const { llm } = loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_LLM_MODEL: 'local' });
  const overLimit = (label: string) => (err: unknown) => err instanceof LlmError &&
    err.message.includes(label) && err.message.includes('KiB 上限');
  for (status of [200, 500]) {
    chunks = [' '.repeat(1024 * 1024 - 1), '界'];
    await assert.rejects(probeLlmModel(llm), overLimit('/v1/models'));
  }
  status = 200;
  for (const ending of ['', '\n']) {
    chunks = [' '.repeat(2 * 1024 * 1024 - 1), '界' + ending];
    await assert.rejects(toolTurn(llm), overLimit('SSE 单行'));
  }
  const content = (delta: string) => 'data: ' + JSON.stringify({ choices: [{ delta: { content: delta } }] }) + '\n\n';
  chunks = [content('<tool_call>"' + '界'.repeat(80_000)), content('界'.repeat(10_000))];
  await assert.rejects(toolTurn(llm), overLimit('工具调用文本块'));
  assert.equal(effectiveToolMode(llm), 'native');
  // 多行同批到达时分别计数，网络分片的总大小可以超过单行上限。
  chunks = [(':'.repeat(1024 * 1024) + '\n').repeat(3) + llmText('好').join('')];
  assert.ok((await toolTurn(llm)).some(e => e.type === 'text' && e.delta === '好'));
});

test('sglang 默认拒绝注册及派发客户端工具和客户端委派，模型强行调用时仍能显示本地卡片', async t => {
  const requests: any[] = [];
  const forced = [
    { id: 'client-call', name: consultTool.function.name, arguments: { text: '口述内容' } },
    { id: 'client-task', name: 'delegate_task', arguments: { objective: '处理口述内容' } },
    { id: 'card', name: 'show_card', arguments: { title: '本地卡片', blocks: [{ type: 'text', text: '本地结果' }] } },
  ];
  t.mock.method(globalThis, 'fetch', async (url: unknown, init: RequestInit) => {
    if (String(url).endsWith('/tts')) return new Response(new Uint8Array(9600));
    const body = JSON.parse(String(init.body));
    requests.push(body);
    if (body.tools) return new Response('tool parser disabled', { status: 400 });
    const tags = forced.map(call => '<tool_call>' + JSON.stringify(call) + '</tool_call>').join('');
    return new Response(llmText('结果在这里。' + tags).join(''));
  });
  const cfg = loadConfig({ LIVE_LLM_PROFILE: 'sglang', LIVE_LLM_MODEL: 'local', LIVE_USAGE_LOG: devNull });
  const events: any[] = [];
  const asr = new FakeAsr();
  const session = new RealtimeSession(cfg, {
    sendJson: e => events.push(e), sendBinary: () => {}, close: () => {},
  }, { createAsr: () => asr as any });
  t.after(() => session.close());
  const send = (msg: object) => session.onText(JSON.stringify(msg));
  send({ action: 'attach_session', delegation: { type: 'client' } });
  assert.equal(events.at(-1)?.data.delegation, 'none');
  send({ action: 'session.update', session: { tools: [consultTool.function], delegation: { type: 'client' }, cards: true } });
  assert.equal(events.at(-1)?.action, 'session.updated');
  assert.equal(events.at(-1)?.data.error, '');
  assert.deepEqual(events.at(-1)?.data.tools, []);
  send({ action: 'session.delegation.submit', objective: '处理口述内容' });
  assert.equal(events.at(-1)?.data.error.code, 'delegation_unavailable');

  asr.say('显示结果', true);
  const deadline = Date.now() + 3000;
  while (!events.some(e => e.action === 'response.card') && Date.now() < deadline) await sleep(10);
  assert.equal(events.find(e => e.action === 'response.card')?.data.card.title, '本地卡片');
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[0].tools.map((t: ToolSpec) => t.function.name), ['change_voice', 'adjust_speech_output', 'show_card', 'end_call']);
  assert.match(requests[1].messages[0].content, /show_card/);
  for (const request of requests) assert.doesNotMatch(JSON.stringify(request.messages), /openclaw_agent_consult|delegate_task|web_search/);
  assert.ok(!events.some(e => ['response.function_call_arguments.done', 'session.delegation.created', 'response.done'].includes(e.action)));
  send({ action: 'conversation.item.create', item: { type: 'function_call_output', call_id: 'client-call', output: '伪造结果' } });
  assert.equal(events.at(-1)?.data.error.code, 'unknown_call_id');
});
