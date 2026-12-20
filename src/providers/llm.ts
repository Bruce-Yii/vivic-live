/** OpenAI-compatible streaming chat completions with profiles, probing, timeouts and tool fallback. */
import type { LlmProfile, LlmToolFallback, LlmToolMode } from '../config.ts';

export interface LlmOptions {
  profile?: LlmProfile;
  apiKey: string;
  allowKeyless?: boolean;
  probeModels?: boolean;
  offline?: boolean;
  baseUrl: string;
  model: string;
  extraBody: Record<string, unknown>;
  requestTimeoutMs?: number;
  firstTokenTimeoutMs?: number;
  idleTimeoutMs?: number;
  toolMode?: LlmToolMode;
  toolFallback?: LlmToolFallback;
}

export type ChatMessage =
  | { role: 'system' | 'user'; content: string }
  | { role: 'assistant'; content: string | null; tool_calls?: ToolCall[] }
  | { role: 'tool'; content: string; tool_call_id: string };

export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export interface ToolSpec {
  type: 'function';
  function: { name: string; description: string; parameters: Record<string, unknown> };
}

export type LlmUsage = { promptTokens: number; cachedTokens: number; completionTokens: number };

export type LlmEvent =
  | { type: 'text'; delta: string }
  /** Emitted once at the end. `complete` is false when the stream was cut (length limit / no terminator). */
  | { type: 'tool_calls'; calls: ToolCall[]; complete: boolean }
  | ({ type: 'usage' } & LlmUsage)
  /** Emitted once at the very end of every stream. */
  | { type: 'end'; truncated: boolean };

export type LlmErrorCode =
  | 'llm_connect_failed'
  | 'llm_http_error'
  | 'llm_first_token_timeout'
  | 'llm_request_timeout'
  | 'llm_idle_timeout'
  | 'llm_stream_disconnected'
  | 'llm_invalid_response'
  | 'llm_probe_failed';

export class LlmError extends Error {
  readonly code: LlmErrorCode;
  readonly userMessage: string;
  readonly status?: number;

  constructor(code: LlmErrorCode, message: string, userMessage: string, options?: { status?: number; cause?: unknown }) {
    super(message, options?.cause !== undefined ? { cause: options.cause } : undefined);
    this.name = 'LlmError';
    this.code = code;
    this.userMessage = userMessage;
    this.status = options?.status;
  }
}

const degradedModes = new WeakMap<LlmOptions, LlmToolFallback>();
const inflightProbes = new WeakMap<LlmOptions, Promise<string>>();
const MAX_MODELS_BYTES = 1024 * 1024;
const MAX_SSE_LINE_BYTES = 2 * 1024 * 1024;
const MAX_TOOL_BYTES = 256 * 1024;

function checkByteLimit(size: number, limit: number, label: string) {
  if (size > limit) {
    const message = `${label}超过 ${limit / 1024} KiB 上限`;
    throw new LlmError('llm_invalid_response', message, message);
  }
}

async function readLimitedText(response: Response, signal: AbortSignal, limit: number, label: string): Promise<string> {
  if (!response.body) return '';
  const chunks: Uint8Array[] = [];
  let bytes = 0;
  for await (const chunk of withIdleTimeout(response.body, 0, signal)) {
    bytes += chunk.byteLength;
    checkByteLimit(bytes, limit, label);
    chunks.push(chunk);
  }
  return new TextDecoder().decode(Buffer.concat(chunks, bytes));
}

export function effectiveToolMode(options: LlmOptions): 'native' | 'prompt' | 'off' {
  const mode = options.toolMode ?? (options.profile === 'sglang' ? 'auto' : 'native');
  if (mode === 'auto') return degradedModes.get(options) ?? 'native';
  return mode;
}

export function modelsEndpoint(baseUrl: string): string {
  const clean = baseUrl.replace(/\/+$/, '');
  return /\/v\d+$/i.test(clean) ? `${clean}/models` : `${clean}/v1/models`;
}

export function chatEndpoint(options: LlmOptions): string {
  const clean = options.baseUrl.replace(/\/+$/, '');
  if (options.profile === 'sglang') {
    const pathname = URL.parse(clean)?.pathname ?? '';
    if (!pathname || pathname === '/') return `${clean}/v1/chat/completions`;
  }
  return `${clean}/chat/completions`;
}

function authHeaders(apiKey: string): Record<string, string> {
  return apiKey ? { Authorization: 'Bearer ' + apiKey } : {};
}

function formatMs(ms: number): string {
  return ms >= 1000 && ms % 1000 === 0 ? `${ms / 1000} 秒` : `${ms} 毫秒`;
}

function firstTokenTimeoutError(ms: number): LlmError {
  const text = `模型首字响应超时（超过 ${formatMs(ms)}未收到首个字）`;
  return new LlmError('llm_first_token_timeout', text, text);
}

function requestTimeoutError(ms: number): LlmError {
  const text = `模型请求超时（超过 ${formatMs(ms)}未完成回复）`;
  return new LlmError('llm_request_timeout', text, text);
}

function httpError(status: number, detail: string): LlmError {
  const trimmed = detail.trim().slice(0, 300);
  const userMessage = status === 401 || status === 403
    ? `模型服务鉴权失败（HTTP ${status}），请检查密钥配置`
    : status === 404
      ? '模型接口地址或模型名称不存在（HTTP 404）'
      : `模型服务返回错误（HTTP ${status}）`;
  return new LlmError(
    'llm_http_error',
    `llm_http_${status}（${userMessage}）${trimmed ? ': ' + trimmed : ''}`,
    userMessage,
    { status },
  );
}

/** Probe GET /v1/models and populate `options.model` when unset. */
export async function probeLlmModel(options: LlmOptions, signal?: AbortSignal): Promise<string> {
  signal?.throwIfAborted();
  const existing = inflightProbes.get(options);
  if (existing) return existing;
  const runProbe = async () => {
    const url = modelsEndpoint(options.baseUrl);
    const timeoutMs = options.requestTimeoutMs && options.requestTimeoutMs > 0
      ? Math.min(options.requestTimeoutMs, 5_000)
      : 5_000;
    const probeAbort = new AbortController();
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      probeAbort.abort(new Error('llm_probe_timeout'));
    }, timeoutMs);
    const combined = signal ? AbortSignal.any([signal, probeAbort.signal]) : probeAbort.signal;

    try {
      const response = await fetch(url, {
        method: 'GET', headers: authHeaders(options.apiKey), signal: combined,
        redirect: options.offline ? 'error' : 'follow',
      });
      const detail = await readLimitedText(response, combined, MAX_MODELS_BYTES, '/v1/models 响应体');
      if (!response.ok) {
        throw new LlmError(
          'llm_probe_failed',
          `探测模型列表失败（HTTP ${response.status}）：${detail.slice(0, 200)}`,
          `探测模型服务失败（HTTP ${response.status}）`,
          { status: response.status },
        );
      }
      let payload: any;
      try {
        payload = JSON.parse(detail);
      } catch (err) {
        throw new LlmError(
          'llm_probe_failed',
          `解析 /v1/models 响应失败：${(err as Error).message}`,
          '模型服务返回的模型列表格式无效',
          { cause: err },
        );
      }
      const ids: string[] = (Array.isArray(payload?.data) ? payload.data : [])
        .map((item: any) => (typeof item?.id === 'string' ? item.id.trim() : ''))
        .filter(Boolean);
      if (!ids.length) {
        throw new LlmError('llm_probe_failed', `模型服务（${url}）返回的模型列表为空`, '本地模型服务尚未加载可用模型');
      }
      if (!options.model) {
        options.model = ids[0];
      } else if (!ids.includes(options.model)) {
        console.warn(`[llm] 配置的模型 ${options.model} 不在 /v1/models 列表中（当前服务提供：${ids.join(', ')}）`);
      }
      return options.model;
    } catch (err) {
      if (signal?.aborted) throw signal.reason ?? err;
      if (err instanceof LlmError) throw err;
      if (timedOut) {
        throw new LlmError(
          'llm_probe_failed',
          `探测本地模型超时（${url} 超过 ${formatMs(timeoutMs)}未响应）`,
          '连接本地模型服务超时，请确认推理服务已启动',
          { cause: err },
        );
      }
      throw new LlmError(
        'llm_probe_failed',
        `无法连接模型服务（${url}）：${(err as Error).message}`,
        '连不上本地模型服务，请确认推理服务已启动',
        { cause: err },
      );
    } finally {
      clearTimeout(timer);
    }
  };
  const pending = runProbe();
  inflightProbes.set(options, pending);
  try {
    return await pending;
  } finally {
    inflightProbes.delete(options);
  }
}

const TOOL_OPEN = '<tool_call>';
const TOOL_CLOSE = '</tool_call>';

function trailingPrefixLen(s: string, prefix: string): number {
  const max = Math.min(s.length, prefix.length - 1);
  for (let len = max; len > 0; len--) {
    if (s.endsWith(prefix.slice(0, len))) return len;
  }
  return 0;
}

class PromptToolExtractor {
  readonly calls: { id: string; name: string; arguments: string }[] = [];
  truncated = false;
  sawTag = false;
  private inTag = false;
  private buf = '';
  private payload = '';
  private payloadBytes = 0;
  private inString = false;
  private escaped = false;
  private readonly collectCalls: boolean;

  constructor(collectCalls: boolean) { this.collectCalls = collectCalls; }

  push(delta: string): string {
    this.buf += delta;
    let visible = '';
    for (;;) {
      if (!this.inTag) {
        const idx = this.buf.indexOf(TOOL_OPEN);
        if (idx >= 0) {
          visible += this.buf.slice(0, idx);
          this.buf = this.buf.slice(idx + TOOL_OPEN.length);
          this.inTag = true;
          this.sawTag = true;
          continue;
        }
        const keep = trailingPrefixLen(this.buf, TOOL_OPEN);
        if (keep < this.buf.length) {
          visible += this.buf.slice(0, this.buf.length - keep);
          this.buf = this.buf.slice(this.buf.length - keep);
        }
        break;
      }
      // Retain only a possible split closing tag in buf. Quote and escape state
      // carries across deltas, so literal closing tags in arguments stay in the JSON.
      let i = 0;
      for (; i < this.buf.length; i++) {
        const ch = this.buf[i];
        if (this.inString) {
          if (this.escaped) this.escaped = false;
          else if (ch === '\\') this.escaped = true;
          else if (ch === '"') this.inString = false;
        } else if (ch === '"') {
          this.inString = true;
        } else if (ch === '<' && (this.buf.startsWith(TOOL_CLOSE, i) ||
          (this.buf.length - i < TOOL_CLOSE.length && TOOL_CLOSE.startsWith(this.buf.slice(i))))) {
          break;
        }
      }
      const part = this.buf.slice(0, i);
      this.payloadBytes += Buffer.byteLength(part);
      checkByteLimit(this.payloadBytes, MAX_TOOL_BYTES, '模型工具调用文本块');
      if (this.collectCalls) this.payload += part;
      this.buf = this.buf.slice(i);
      if (!this.buf.startsWith(TOOL_CLOSE)) break;
      this.buf = this.buf.slice(TOOL_CLOSE.length);
      this.inTag = false;
      if (this.collectCalls) this.parsePayload(this.payload.trim());
      this.payload = '';
      this.payloadBytes = 0;
    }
    return visible;
  }

  flush(): string {
    if (this.inTag) {
      this.truncated = true;
      this.buf = '';
      return '';
    }
    const rest = this.buf;
    this.buf = '';
    return rest;
  }

  private parsePayload(raw: string) {
    const cleaned = raw.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/i, '').trim();
    if (!cleaned) return;
    let parsed: any;
    try {
      parsed = JSON.parse(cleaned);
    } catch {
      return;
    }
    const items = Array.isArray(parsed) ? parsed : [parsed];
    for (const item of items) {
      if (!item || typeof item !== 'object') continue;
      const name = typeof item.name === 'string'
        ? item.name.trim()
        : typeof item.function?.name === 'string'
          ? item.function.name.trim()
          : '';
      if (!name) continue;
      const rawArgs = item.arguments ?? item.parameters ?? item.function?.arguments ?? {};
      const argsStr = typeof rawArgs === 'string' ? rawArgs : JSON.stringify(rawArgs);
      const id = typeof item.id === 'string' && item.id.trim() ? item.id.trim() : '';
      this.calls.push({ id, name, arguments: argsStr });
    }
  }
}

function parseJsonOrKeep(raw: string): unknown {
  try { return JSON.parse(raw); } catch { return raw; }
}

function buildToolPrompt(tools: ToolSpec[]): string {
  const specs = tools.map(t => JSON.stringify({
    name: t.function.name,
    description: t.function.description,
    parameters: t.function.parameters,
  }));
  return [
    '工具调用规则：',
    '需要调用工具时，请把调用指令包裹在 <tool_call> 与 </tool_call> 标签之间，里面只写合法的 JSON 对象（可先说半句简短口头提示，严禁把标签或 JSON 念出来；不需要工具时直接正常回复，不要输出标签）：',
    '<tool_call>{"name":"工具名","arguments":{}}</tool_call>',
    '可用工具定义：',
    ...specs,
  ].join('\n');
}

function preparePromptOrOffMessages(messages: ChatMessage[], tools: ToolSpec[], mode: 'prompt' | 'off'): ChatMessage[] {
  const out: ChatMessage[] = [];
  const pushUser = (content: string) => {
    const prev = out.at(-1);
    if (prev?.role === 'user') prev.content += '\n\n' + content;
    else out.push({ role: 'user', content });
  };
  for (const m of messages) {
    if (m.role === 'system') {
      out.push({ role: 'system', content: m.content });
      continue;
    }
    if (m.role === 'user') {
      pushUser(m.content);
      continue;
    }
    if (m.role === 'assistant') {
      if (!m.tool_calls?.length) {
        out.push({ role: 'assistant', content: m.content ?? '' });
        continue;
      }
      if (mode === 'prompt') {
        const tags = m.tool_calls.map(c =>
          `<tool_call>${JSON.stringify({ name: c.function.name, arguments: parseJsonOrKeep(c.function.arguments) })}</tool_call>`);
        out.push({ role: 'assistant', content: [m.content, ...tags].filter(Boolean).join('\n') });
      } else {
        out.push({ role: 'assistant', content: m.content || `（已执行工具：${m.tool_calls.map(c => c.function.name).join('、')}）` });
      }
      continue;
    }
    if (m.role === 'tool') {
      const formatted = mode === 'prompt'
        ? `<tool_response id="${m.tool_call_id}">\n${m.content}\n</tool_response>`
        : `[工具结果 ${m.tool_call_id}] ${m.content}`;
      pushUser(formatted);
    }
  }
  if (mode === 'prompt' && tools.length > 0) {
    const instruction = buildToolPrompt(tools);
    const sysIdx = out.findIndex(m => m.role === 'system');
    if (sysIdx >= 0) {
      const prev = out[sysIdx] as { role: 'system'; content: string };
      out[sysIdx] = { role: 'system', content: prev.content + '\n\n' + instruction };
    } else {
      out.unshift({ role: 'system', content: instruction });
    }
  }
  return out;
}

function isToolUnsupportedError(err: unknown): boolean {
  if (!(err instanceof LlmError)) return false;
  if (err.code === 'llm_http_error' && err.status === 501) return true;
  // Token budget diagnostics may include the number of tokens spent on functions.
  if (/context[ _-]+(?:length|window)|上下文(?:长度|窗口)/i.test(err.message)) return false;
  const toolDetail = /tool|function|parser|template|jinja|choice|schema|工具|函数|解析器|模板/i.test(err.message);
  if (err.code === 'llm_http_error') {
    if (err.status === 400 || err.status === 422 || err.status === 500) return toolDetail;
    if (err.status === 404 && /tool|function/i.test(err.message)) return true;
  }
  return err.code === 'llm_invalid_response' && err.message.startsWith('llm_request_rejected:') && toolDetail;
}

/** Iterate a byte stream, aborting if no data arrives for `idleMs`. */
export async function* withIdleTimeout(body: ReadableStream<Uint8Array>, idleMs: number, signal?: AbortSignal): AsyncGenerator<Uint8Array> {
  const reader = body.getReader();
  const cancel = () => { void reader.cancel().catch(() => {}); };
  signal?.addEventListener('abort', cancel, { once: true });
  try {
    for (;;) {
      signal?.throwIfAborted();
      let timedOut = false;
      const timer = idleMs > 0 ? setTimeout(() => { timedOut = true; cancel(); }, idleMs) : undefined;
      let result: ReadableStreamReadResult<Uint8Array>;
      try {
        result = await reader.read();
      } finally { clearTimeout(timer); }
      signal?.throwIfAborted();
      if (timedOut) throw new Error('upstream_idle_timeout');
      if (result.done) return;
      yield result.value;
    }
  } finally {
    signal?.removeEventListener('abort', cancel);
    cancel();
  }
}

// Preserve each network read as a batch: a final usage row can follow an
// expensive text delta in the same read. Flush the final line even without LF.
async function* dataLines(body: ReadableStream<Uint8Array>, signal: AbortSignal, jsonEnvelope: boolean, idleMs: number) {
  const decoder = new TextDecoder();
  let tail = '';
  let lineBytes = 0;
  for await (const chunk of withIdleTimeout(body, idleMs, signal)) {
    const lines: string[] = [];
    for (let start = 0; start < chunk.length;) {
      const newline = jsonEnvelope ? -1 : chunk.indexOf(10, start);
      const end = newline < 0 ? chunk.length : newline;
      lineBytes += end - start;
      checkByteLimit(lineBytes, MAX_SSE_LINE_BYTES, jsonEnvelope ? '模型 JSON 响应体' : '模型 SSE 单行');
      tail += decoder.decode(chunk.subarray(start, end), { stream: newline < 0 });
      if (newline < 0) break;
      lines.push(tail);
      tail = '';
      lineBytes = 0;
      start = newline + 1;
    }
    if (jsonEnvelope) continue;
    // A complete trailing JSON object may be awaiting only its line ending.
    // Include it now so a cutoff cannot discard an already received report.
    if (tail.startsWith('data:') && tail.trimEnd().endsWith('}')) {
      const data = tail.slice(5).trim();
      try { JSON.parse(data); lines.push(tail); tail = ''; }
      catch { /* a nested object can end before the outer SSE payload */ }
    }
    if (lines.length) yield lines;
  }
  tail += decoder.decode();
  if (tail) yield [jsonEnvelope ? 'data: ' + tail : tail];
}

async function* chatOnce(
  options: LlmOptions,
  messages: ChatMessage[],
  tools: ToolSpec[],
  mode: 'native' | 'prompt' | 'off',
  signal: AbortSignal,
  maxTokens: number,
  onUsage: ((usage: LlmUsage) => void) | undefined,
  watchPromptTagsInNative: boolean,
  onFirstToken?: () => void,
): AsyncGenerator<LlmEvent> {
  signal.throwIfAborted();
  const outboundMessages = mode === 'native' ? messages : preparePromptOrOffMessages(messages, tools, mode);
  const outboundTools = mode === 'native' ? tools : [];
  const body = JSON.stringify({
    model: options.model,
    stream: true,
    stream_options: { include_usage: true },
    temperature: 0.7,
    max_tokens: maxTokens,
    messages: outboundMessages,
    ...(outboundTools.length ? { tools: outboundTools } : {}),
    ...options.extraBody,
  });

  const internalAbort = new AbortController();
  const combinedSignal = AbortSignal.any([signal, internalAbort.signal]);
  let timedOut: 'first_token' | 'request' | null = null;
  let reqTimer: NodeJS.Timeout | undefined;
  let sawToken = false;
  let firstTokenTimer: NodeJS.Timeout | undefined;

  const clearFirstTokenTimer = () => {
    if (firstTokenTimer !== undefined) {
      clearTimeout(firstTokenTimer);
      firstTokenTimer = undefined;
    }
  };
  if (options.requestTimeoutMs && options.requestTimeoutMs > 0) {
    reqTimer = setTimeout(() => {
      timedOut = 'request';
      internalAbort.abort(new Error('llm_request_timeout'));
    }, options.requestTimeoutMs);
  }
  if (options.firstTokenTimeoutMs && options.firstTokenTimeoutMs > 0) {
    firstTokenTimer = setTimeout(() => {
      timedOut = 'first_token';
      internalAbort.abort(new Error('llm_first_token_timeout'));
    }, options.firstTokenTimeoutMs);
  }

  const idleMs = options.idleTimeoutMs ?? 20_000;
  const stripOnly = mode === 'off' || (watchPromptTagsInNative && options.toolFallback === 'off');
  const extractCalls = !stripOnly && (mode === 'prompt' || watchPromptTagsInNative) && tools.length > 0;
  const promptExtractor = stripOnly || extractCalls ? new PromptToolExtractor(extractCalls) : null;

  try {
    let response: Response;
    try {
      response = await fetch(chatEndpoint(options), {
        method: 'POST',
        signal: combinedSignal,
        redirect: options.offline ? 'error' : 'follow',
        headers: { 'Content-Type': 'application/json', ...authHeaders(options.apiKey) },
        body,
      });
    } catch (err) {
      if (signal.aborted) throw signal.reason ?? err;
      if (timedOut === 'first_token') throw firstTokenTimeoutError(options.firstTokenTimeoutMs!);
      if (timedOut === 'request') throw requestTimeoutError(options.requestTimeoutMs!);
      throw new LlmError(
        'llm_connect_failed',
        `无法连接模型服务（${options.baseUrl}）：${(err as Error).message}`,
        '连不上模型服务，请确认推理服务已启动',
        { cause: err },
      );
    }

    if (!response.ok || !response.body) {
      const detail = await readLimitedText(response, combinedSignal, MAX_SSE_LINE_BYTES, '模型错误响应体').catch(err => {
        if (err instanceof LlmError) throw err;
        return '';
      });
      if (signal.aborted) signal.throwIfAborted();
      if (timedOut === 'first_token') throw firstTokenTimeoutError(options.firstTokenTimeoutMs!);
      if (timedOut === 'request') throw requestTimeoutError(options.requestTimeoutMs!);
      throw httpError(response.status, detail);
    }

    const estimate = { promptTokens: Buffer.byteLength(body), cachedTokens: 0, completionTokens: 0 };
    let actual: LlmUsage | undefined;
    const jsonEnvelope = /\b(?:application\/json|[\w.-]+\+json)\b/i.test(response.headers.get('content-type') ?? '');
    const calls: { id: string; name: string; arguments: string; bytes: number }[] = [];
    let finish: string | null = null;
    let terminated = false;

    try {
      for await (const lines of dataLines(response.body, combinedSignal, jsonEnvelope, idleMs)) {
        signal.throwIfAborted();
        if (timedOut === 'first_token') throw firstTokenTimeoutError(options.firstTokenTimeoutMs!);
        if (timedOut === 'request') throw requestTimeoutError(options.requestTimeoutMs!);

        const events: LlmEvent[] = [];
        let invalid: unknown;
        let rejected: string | null = null;
        let modelProgress = false;

        for (const line of lines) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data) continue;
          if (data === '[DONE]') {
            terminated = true;
            clearFirstTokenTimer();
            continue;
          }
          let event: any;
          try { event = JSON.parse(data); } catch (err) { invalid = err; continue; }
          if (event?.error) {
            rejected = typeof event.error === 'string' ? event.error : String(event.error?.message ?? event.error?.code ?? 'rejected');
          }
          if (Number.isSafeInteger(event?.usage?.prompt_tokens) && event.usage.prompt_tokens >= 0 &&
              Number.isSafeInteger(event?.usage?.completion_tokens) && event.usage.completion_tokens >= 0) {
            const cached = event.usage.prompt_cache_hit_tokens ?? event.usage.prompt_tokens_details?.cached_tokens;
            actual = {
              promptTokens: event.usage.prompt_tokens,
              cachedTokens: Number.isSafeInteger(cached) ? Math.max(0, Math.min(event.usage.prompt_tokens, cached)) : 0,
              completionTokens: event.usage.completion_tokens,
            };
            events.push({ type: 'usage', ...actual });
            modelProgress = true;
          }
          const choice = event?.choices?.[0];
          if (choice && typeof choice === 'object' && !Array.isArray(choice)) modelProgress = true;
          if (choice?.finish_reason) {
            finish = choice.finish_reason;
            clearFirstTokenTimer();
          }
          const delta = choice?.delta;
          if (!delta) continue;
          if (
            (typeof delta.content === 'string' && delta.content.length > 0) ||
            (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length > 0) ||
            (Array.isArray(delta.tool_calls) && delta.tool_calls.length > 0)
          ) {
            if (!sawToken) { sawToken = true; onFirstToken?.(); }
            clearFirstTokenTimer();
          }
          if (onUsage && !actual) {
            const parts = [delta.content, delta.reasoning_content];
            for (const call of delta.tool_calls ?? []) parts.push(call.function?.name, call.function?.arguments);
            for (const part of parts) if (typeof part === 'string') estimate.completionTokens += Buffer.byteLength(part);
          }
          if (typeof delta.content === 'string' && delta.content) {
            const visible = promptExtractor ? promptExtractor.push(delta.content) : delta.content;
            if (visible) events.push({ type: 'text', delta: visible });
          }
          if (mode === 'off') continue;
          for (const tc of delta.tool_calls ?? []) {
            const slot = (calls[tc.index ?? 0] ??= { id: '', name: '', arguments: '', bytes: 0 });
            slot.bytes += Buffer.byteLength(tc.function?.name ?? '') + Buffer.byteLength(tc.function?.arguments ?? '');
            checkByteLimit(slot.bytes, MAX_TOOL_BYTES, '模型工具调用参数');
            if (tc.id) slot.id = tc.id;
            if (tc.function?.name) slot.name += tc.function.name;
            if (tc.function?.arguments) slot.arguments += tc.function.arguments;
          }
        }
        // Queued requests can receive headers and keep-alives before inference.
        // From the first choice, meter request/output bytes until actual usage arrives.
        if (modelProgress) onUsage?.(actual ?? estimate);
        signal.throwIfAborted();
        if (rejected !== null) {
          throw new LlmError('llm_invalid_response', `llm_request_rejected: ${rejected}`, '模型服务拒绝了本次请求');
        }
        if (invalid) {
          if (!terminated && finish === null) {
            throw new LlmError(
              'llm_stream_disconnected',
              `模型流式连接中断，收到不完整的数据帧：${(invalid as Error).message}`,
              '模型流式连接中断，回复没有传完',
              { cause: invalid },
            );
          }
          throw new LlmError(
            'llm_invalid_response',
            `模型流式响应 JSON 解析失败：${(invalid as Error).message}`,
            '模型返回的数据格式异常',
            { cause: invalid },
          );
        }
        yield* events;
        if (terminated) break;
      }
    } catch (err) {
      if (signal.aborted) throw signal.reason ?? err;
      if (timedOut === 'first_token') throw firstTokenTimeoutError(options.firstTokenTimeoutMs!);
      if (timedOut === 'request') throw requestTimeoutError(options.requestTimeoutMs!);
      if (err instanceof LlmError) throw err;
      if ((err as Error)?.message === 'upstream_idle_timeout') {
        throw new LlmError(
          'llm_idle_timeout',
          `模型流式传输超时（超过 ${formatMs(idleMs)}未收到新数据）`,
          '模型流式连接超时，回复没有传完',
          { cause: err },
        );
      }
      throw new LlmError(
        'llm_stream_disconnected',
        `模型流式连接中断：${(err as Error).message}`,
        '模型流式连接中断，回复没有传完',
        { cause: err },
      );
    }

    if (!jsonEnvelope && !terminated && finish === null && !actual) {
      throw new LlmError(
        'llm_stream_disconnected',
        '模型流式连接意外断开（未收到结束标记 [DONE] 或 finish_reason）',
        '模型流式连接中断，回复没有传完',
      );
    }

    if (promptExtractor) {
      const tailText = promptExtractor.flush();
      if (tailText) yield { type: 'text', delta: tailText };
    }

    const complete = (terminated || finish !== null) && finish !== 'length' && !promptExtractor?.truncated;
    const named = calls.filter(c => c && c.name);
    const extracted = !named.length && promptExtractor?.calls.length ? promptExtractor.calls : [];
    let finalCalls = named.length ? named : extracted;
    if (watchPromptTagsInNative && stripOnly && promptExtractor?.sawTag) {
      finalCalls = [];
      degradedModes.set(options, 'off');
      console.warn('[llm] 检测到模型以文本标签输出工具调用，已关闭工具');
    } else if (watchPromptTagsInNative && extracted.length) {
      degradedModes.set(options, 'prompt');
      console.warn('[llm] 检测到模型以文本标签输出工具调用，后续自动切换为提示词约束模式');
    }
    if (finalCalls.length) {
      yield {
        type: 'tool_calls',
        complete,
        calls: finalCalls.map((c, i) => ({
          id: c.id || `call_${Date.now()}_${i}`,
          type: 'function',
          function: { name: c.name, arguments: c.arguments || '{}' },
        })),
      };
    }
    yield { type: 'end', truncated: finish === 'length' };
  } finally {
    clearFirstTokenTimer();
    if (reqTimer !== undefined) clearTimeout(reqTimer);
  }
}

export async function* chat(
  options: LlmOptions,
  messages: ChatMessage[],
  tools: ToolSpec[],
  signal: AbortSignal,
  maxTokens = 800,
  onUsage?: (usage: LlmUsage) => void,
  onFirstToken?: () => void,
): AsyncGenerator<LlmEvent> {
  signal.throwIfAborted();
  if ((options.probeModels ?? options.profile === 'sglang') && !options.model) {
    await probeLlmModel(options, signal);
  }
  const configuredMode = options.toolMode ?? (options.profile === 'sglang' ? 'auto' : 'native');
  const activeMode = effectiveToolMode(options);
  const watchNative = configuredMode === 'auto' && activeMode === 'native';
  let yielded = false;
  try {
    for await (const ev of chatOnce(options, messages, tools, activeMode, signal, maxTokens, onUsage, watchNative, onFirstToken)) {
      yielded = true;
      yield ev;
    }
  } catch (err) {
    if (!watchNative || !tools.length || yielded || signal.aborted || !isToolUnsupportedError(err)) throw err;
    const fallback = options.toolFallback ?? 'prompt';
    degradedModes.set(options, fallback);
    console.warn(`[llm] 原生工具调用失败（${(err as Error).message}），已自动降级为${fallback === 'prompt' ? '提示词约束模式' : '关闭工具模式'}`);
    yield* chatOnce(options, messages, tools, fallback, signal, maxTokens, onUsage, false, onFirstToken);
  }
}
