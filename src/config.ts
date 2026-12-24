/** Runtime configuration. Secrets come from the environment only and are never logged. */
import { isIP } from 'node:net';
import { bailianAsrModel, BAILIAN_KEY_ERROR, type BailianAsrOptions } from './providers/bailianAsr.ts';
import {
  DEFAULT_VOLC_TTS_V3_MODEL,
  DEFAULT_VOLC_TTS_V3_URL,
  isLegacyVolcResource,
  isLegacyVolcUrl,
  isV3VolcUrl,
  LEGACY_VOLC_TTS_V2_RESOURCE,
  LEGACY_VOLC_TTS_V2_URL,
} from './providers/volcTts.ts';
import { canonicalVoiceId, DEFAULT_VOICE, isUnmappedLegacyVolcVoiceId, isUnmappedV3VolcVoiceId, legacyVoiceId } from './tools/voice.ts';
import type { FastControlMode } from './controls.ts';
import type { VisionConfig } from './vision.ts';

export type LlmProfile = 'deepseek' | 'openai-compatible' | 'sglang';
export type LlmToolMode = 'native' | 'auto' | 'prompt' | 'off';
export type LlmToolFallback = 'prompt' | 'off';
export type SpeculativeMode = 'off' | 'prefill' | 'gated';

const SPEECH_PROVIDERS = ['volc', 'deepseek', 'local'] as const;
const TTS_PROVIDERS = [...SPEECH_PROVIDERS, 'stepfun'] as const;
export const ASR_PROVIDERS = [...SPEECH_PROVIDERS, 'bailian'] as const;
export type AsrProvider = typeof ASR_PROVIDERS[number];

export interface LlmProfileSpec {
  profile: LlmProfile;
  defaultBaseUrl: string;
  defaultModel: string;
  allowKeyless: boolean;
  probeModels: boolean;
  offline: boolean;
  defaultExtraBody: Record<string, unknown>;
  defaultRequestTimeoutMs?: number;
  defaultFirstTokenTimeoutMs?: number;
  defaultIdleTimeoutMs: number;
  defaultToolMode: LlmToolMode;
  defaultToolFallback: LlmToolFallback;
}

export const LLM_PROFILES: Record<LlmProfile, LlmProfileSpec> = {
  deepseek: {
    profile: 'deepseek',
    defaultBaseUrl: 'https://api.deepseek.com',
    defaultModel: 'deepseek-flash',
    allowKeyless: false,
    probeModels: false,
    offline: false,
    defaultExtraBody: { thinking: { type: 'disabled' } },
    defaultRequestTimeoutMs: undefined,
    defaultFirstTokenTimeoutMs: undefined,
    defaultIdleTimeoutMs: 20_000,
    defaultToolMode: 'native',
    defaultToolFallback: 'prompt',
  },
  'openai-compatible': {
    profile: 'openai-compatible',
    defaultBaseUrl: 'http://127.0.0.1:8000/v1',
    defaultModel: '',
    allowKeyless: false,
    probeModels: false,
    offline: false,
    defaultExtraBody: {},
    defaultRequestTimeoutMs: undefined,
    defaultFirstTokenTimeoutMs: undefined,
    defaultIdleTimeoutMs: 20_000,
    defaultToolMode: 'native',
    defaultToolFallback: 'prompt',
  },
  sglang: {
    profile: 'sglang',
    defaultBaseUrl: 'http://127.0.0.1:30000/v1',
    defaultModel: '',
    allowKeyless: true,
    probeModels: true,
    offline: true,
    defaultExtraBody: {},
    defaultRequestTimeoutMs: 60_000,
    defaultFirstTokenTimeoutMs: 15_000,
    defaultIdleTimeoutMs: 20_000,
    defaultToolMode: 'auto',
    defaultToolFallback: 'prompt',
  },
};

export interface Config {
  meetingSummaryChunkChars: number;
  extraDeepSeekHolidays: ReadonlySet<string>;
  port: number;
  host: string;
  /** Accepted API keys for our own /v1/realtime endpoint. Empty = auth disabled (dev only, localhost bind). */
  apiKeys: string[];
  /** Speech providers. "deepseek" = DeepSeek tool APIs (same key as the LLM). */
  asr: {
    provider: AsrProvider;
    /** local provider: ws URL of local/asr_server.py */
    localUrl: string;
    apiKey: string;
    resourceId: string;
    url: string;
    /** Silence (ms) after which Volcengine finalises an utterance. Lower = snappier turns, more mid-sentence cuts. */
    endWindowMs: number;
  };
  tts: {
    provider: typeof TTS_PROVIDERS[number];
    streaming?: boolean;
    earlyTts?: boolean;
    trace?: boolean;
    /** local provider: http URL of local/tts_server.py */
    localUrl: string;
    apiKey: string;
    resourceId: string;
    url: string;
    defaultSpeaker: string;
  };
  /** DeepSeek tool APIs (ASR / TTS / Search / Fetch); empty key = unavailable. */
  deepseek: { apiKey: string; baseUrl: string };
  bailian: BailianAsrOptions;
  llm: {
    profile: LlmProfile;
    apiKey: string;
    allowKeyless: boolean;
    probeModels: boolean;
    offline: boolean;
    offlineAllowClientTools?: boolean;
    baseUrl: string;
    model: string;
    /** Extra JSON merged into every chat request, e.g. {"thinking":{"type":"disabled"}}. */
    extraBody: Record<string, unknown>;
    /** Overall request timeout in ms; undefined disables it. */
    requestTimeoutMs?: number;
    /** Time-to-first-token timeout in ms; undefined disables it. */
    firstTokenTimeoutMs?: number;
    /** Idle timeout between stream reads in ms (default 20000, zero disables it). */
    idleTimeoutMs?: number;
    /** Tool calling mode: native, auto (try native once then degrade), prompt, or off. */
    toolMode: LlmToolMode;
    /** Target mode when toolMode='auto' degrades after a native tool failure. */
    toolFallback: LlmToolFallback;
    /** When true, preheat static prompt prefix + connection on cloud profiles too. */
    cloudPreheat: boolean;
  };
  /** Zero-LLM full-utterance fast controls (off | standard | all). */
  fastControls: FastControlMode;
  /** Pause-window speculative execution settings (off | prefill | gated). */
  speculative: {
    mode: SpeculativeMode;
    stableMs: number;
    maxAttempts: number;
  };
  /** Optional independent multimodal endpoint for on-demand read-only look_screen tool. */
  vision?: VisionConfig;
  /** Bypass digital-human video channel (FlashHead GPU sidecar). Disabled by default so MOSS clients see zero change. */
  avatar: {
    enabled: boolean;
    /** WebSocket URL of the FlashHead GPU sidecar, e.g. ws://127.0.0.1:8765/ws. */
    url: string;
    /** Max wait for video frames before a run permanently degrades to audio-only (ms). */
    gateTimeoutMs: number;
    /** Per-process cap of concurrently speaking runs; a single L4 only sustains one. */
    maxActiveRuns: number;
  };
  usageLog: string;
  /** Web search for the realtime model and the background agent ('off' in air-gapped local mode). */
  search: { provider: 'deepseek' | 'bing' | 'bocha' | 'tavily' | 'off'; key?: string };
  /** Directory for the SQLite database and stored files. */
  dataDir: string;
  /** Short buffer (ms) after farewell audio is sent before closing WebSocket on end_call (default 2500). */
  farewellCloseDelayMs: number;
  /** Debug only: append conversation events (with text) to this file. Off unless LIVE_TRANSCRIPT_LOG is set. */
  transcriptLog?: string;
}

function parseProfile(raw: string | undefined, inferredDeepSeek: boolean): LlmProfile {
  const v = raw?.trim().toLowerCase();
  if (!v) return inferredDeepSeek ? 'deepseek' : 'openai-compatible';
  if (v === 'deepseek' || v === 'openai-compatible' || v === 'sglang') return v;
  throw new Error(`LIVE_LLM_PROFILE 只能是 deepseek、openai-compatible 或 sglang（当前值：${raw}）`);
}

function parseToolMode(raw: string | undefined, fallback: LlmToolMode): LlmToolMode {
  const v = raw?.trim().toLowerCase();
  if (!v) return fallback;
  if (v === 'none') return 'off';
  if (v === 'native' || v === 'auto' || v === 'prompt' || v === 'off') return v;
  throw new Error(`LIVE_LLM_TOOL_MODE 只能是 native、auto、prompt 或 off（当前值：${raw}）`);
}

function parseToolFallback(raw: string | undefined, fallback: LlmToolFallback): LlmToolFallback {
  const v = raw?.trim().toLowerCase();
  if (!v) return fallback;
  if (v === 'none') return 'off';
  if (v === 'prompt' || v === 'off') return v;
  throw new Error(`LIVE_LLM_TOOL_FALLBACK 只能是 prompt 或 off（当前值：${raw}）`);
}

function parseFastControls(raw: string | undefined): FastControlMode {
  const v = raw?.trim().toLowerCase();
  if (!v || v === '1' || v === 'true' || v === 'standard') return 'standard';
  if (v === '0' || v === 'false' || v === 'off' || v === 'none') return 'off';
  if (v === 'all') return 'all';
  throw new Error(`LIVE_FAST_CONTROLS 只能是 off、standard 或 all（当前值：${raw}）`);
}

function parseSpeculativeMode(raw: string | undefined): SpeculativeMode {
  const v = raw?.trim().toLowerCase();
  if (!v || v === '0' || v === 'false' || v === 'off' || v === 'none') return 'off';
  if (v === 'prefill' || v === 'gated') return v;
  throw new Error(`LIVE_SPECULATIVE_MODE 只能是 off、prefill 或 gated（当前值：${raw}）`);
}

function loadVisionConfig(env: NodeJS.ProcessEnv, offline: boolean, dsKey: string, dsBaseUrl: string): VisionConfig | undefined {
  const provider = env.LIVE_VISION_PROVIDER?.trim().toLowerCase() || '';
  const useDeepSeekShortcut = provider === 'deepseek';
  if (provider && provider !== 'deepseek' && provider !== 'openai-compatible' && provider !== 'off' && provider !== 'none') {
    throw new Error(`LIVE_VISION_PROVIDER 只能是 deepseek、openai-compatible 或 off（当前值：${env.LIVE_VISION_PROVIDER}）`);
  }
  if (provider === 'off' || provider === 'none') return undefined;
  const baseUrl = (env.LIVE_VISION_BASE_URL?.trim() || (useDeepSeekShortcut ? dsBaseUrl : '')).replace(/\/+$/, '');
  const model = env.LIVE_VISION_MODEL?.trim() || (useDeepSeekShortcut ? 'deepseek-flash' : '');
  if (!baseUrl && !model) return undefined;
  if (useDeepSeekShortcut && offline) {
    throw new Error('离线模式下不允许启用云端 DeepSeek 看屏（LIVE_VISION_PROVIDER=deepseek）');
  }
  if (!baseUrl || !model) {
    throw new Error('启用按需看屏需同时设置 LIVE_VISION_BASE_URL 和 LIVE_VISION_MODEL（或设置 LIVE_VISION_PROVIDER=deepseek）');
  }
  const parsed = URL.parse(baseUrl);
  if (!parsed || (parsed.protocol !== 'https:' && parsed.protocol !== 'http:')) {
    throw new Error(`LIVE_VISION_BASE_URL 不是合法的 HTTP(S) 地址（当前值：${baseUrl}）`);
  }
  if (parsed.protocol === 'http:' && !isLocalOrPrivateUrl(baseUrl)) {
    throw new Error(`LIVE_VISION_BASE_URL 使用明文 http 时仅允许本机或内网地址（当前值：${baseUrl}）`);
  }
  if (offline && !isLocalOrPrivateUrl(baseUrl)) {
    throw new Error(`离线模式下 LIVE_VISION_BASE_URL 不允许指向外网地址（当前值：${baseUrl}）`);
  }
  const isDeepSeekVision = useDeepSeekShortcut || /deepseek/i.test(baseUrl) || /^deepseek-/i.test(model);
  const apiKey = offline ? '' : (env.LIVE_VISION_API_KEY?.trim() || (isDeepSeekVision ? dsKey : ''));
  if (useDeepSeekShortcut && !apiKey) {
    throw new Error('启用 LIVE_VISION_PROVIDER=deepseek 需要配置 DEEPSEEK_API_KEY 或 LIVE_VISION_API_KEY');
  }
  const timeoutMs = nonNegativeMs(env.LIVE_VISION_TIMEOUT_MS, 6000, 'LIVE_VISION_TIMEOUT_MS') || 6000;
  const maxFrameAgeMs = nonNegativeMs(env.LIVE_VISION_MAX_FRAME_AGE_MS, 30_000, 'LIVE_VISION_MAX_FRAME_AGE_MS') || 30_000;
  const minIntervalMs = nonNegativeMs(env.LIVE_VISION_MIN_INTERVAL_MS, 0, 'LIVE_VISION_MIN_INTERVAL_MS');
  const maxPerMinute = Number(env.LIVE_VISION_MAX_PER_MINUTE ?? 20);
  if (!Number.isSafeInteger(maxPerMinute) || maxPerMinute < 0) {
    throw new Error('LIVE_VISION_MAX_PER_MINUTE 必须是非负整数');
  }
  const rawCost = env.LIVE_VISION_COST_YUAN_PER_CALL?.trim();
  let costYuanPerCall: number | undefined;
  if (rawCost) {
    const n = Number(rawCost);
    if (!Number.isFinite(n) || n < 0) throw new Error('LIVE_VISION_COST_YUAN_PER_CALL 必须是非负数字');
    costYuanPerCall = n;
  } else if (offline || isLocalOrPrivateUrl(baseUrl)) {
    costYuanPerCall = 0;
  } else if (isDeepSeekVision) {
    // DeepSeek-V4.1-Flash caps each image at 384 tokens (~0.002 yuan/call peak incl. JSON output).
    costYuanPerCall = 0.002;
  }
  return {
    baseUrl,
    apiKey,
    model,
    timeoutMs,
    maxFrameAgeMs,
    minIntervalMs,
    maxPerMinute,
    costYuanPerCall,
  };
}

function nonNegativeMs(raw: string | undefined, fallback: number, name: string): number {
  if (raw === undefined || raw.trim() === '') return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 0) throw new Error(`${name} 必须是非负毫秒数`);
  return Math.round(n);
}

function optionalMs(raw: string | undefined, fallback: number | undefined, name: string): number | undefined {
  if (raw === undefined || raw.trim() === '') return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 0) throw new Error(`${name} 必须是非负毫秒数`);
  return n === 0 ? undefined : Math.round(n);
}

function loadAvatarConfig(env: NodeJS.ProcessEnv): Config['avatar'] {
  const enabled = env.LIVE_AVATAR_ENABLED === '1';
  const url = env.LIVE_AVATAR_URL?.trim() ?? '';
  if (url) {
    const parsed = URL.parse(url);
    if (!parsed || (parsed.protocol !== 'ws:' && parsed.protocol !== 'wss:')) {
      throw new Error(`LIVE_AVATAR_URL 必须是 ws/wss 地址（当前值：${url}）`);
    }
  }
  // An enabled avatar without a configured URL stays a healthy audio-only process:
  // every startRun degrades at runtime instead of failing startup or blocking audio.
  const gateRaw = env.LIVE_AVATAR_GATE_TIMEOUT_MS?.trim();
  let gateTimeoutMs = 2500;
  if (gateRaw) {
    const n = Number(gateRaw);
    if (!Number.isFinite(n) || !Number.isSafeInteger(n) || n < 300 || n > 10_000) {
      throw new Error('LIVE_AVATAR_GATE_TIMEOUT_MS 必须是 300 至 10000 的整数毫秒数');
    }
    gateTimeoutMs = n;
  }
  let maxActiveRuns = 1;
  const runsRaw = env.LIVE_AVATAR_MAX_ACTIVE_RUNS?.trim();
  if (runsRaw) {
    const n = Number(runsRaw);
    if (!Number.isFinite(n) || !Number.isSafeInteger(n) || n < 1 || n > 8) {
      throw new Error('LIVE_AVATAR_MAX_ACTIVE_RUNS 必须是 1 至 8 的整数');
    }
    maxActiveRuns = n;
  }
  return { enabled, url, gateTimeoutMs, maxActiveRuns };
}

function pickSpeechProvider<T extends string>(raw: string | undefined, profile: LlmProfile, name: string, choices: readonly T[]) {
  const v = raw?.trim().toLowerCase();
  if (profile === 'sglang') {
    if (!v || v === 'local') return 'local';
    throw new Error(`sglang 档案为离线本地模式，${name} 只能设为 local（当前值：${raw}）`);
  }
  return choices.find(provider => provider === v) ?? 'volc';
}

function pickSearch(env: NodeJS.ProcessEnv, dsKey: string, profile: LlmProfile): Config['search'] {
  const want = env.LIVE_SEARCH_PROVIDER?.trim().toLowerCase();
  if (profile === 'sglang') {
    if (!want || want === 'off' || want === 'none') return { provider: 'off' };
    throw new Error(`sglang 档案为离线本地模式，不支持启用外网搜索 LIVE_SEARCH_PROVIDER=${env.LIVE_SEARCH_PROVIDER}`);
  }
  if (want === 'off' || want === 'none') return { provider: 'off' };
  if ((want === 'bocha' || (!want && !dsKey)) && env.BOCHA_API_KEY) return { provider: 'bocha', key: env.BOCHA_API_KEY };
  if ((want === 'tavily' || (!want && !dsKey)) && env.TAVILY_API_KEY) return { provider: 'tavily', key: env.TAVILY_API_KEY };
  if (want !== 'bing' && dsKey) return { provider: 'deepseek', key: dsKey };
  return { provider: 'bing' };
}

export function list(value: string | undefined) {
  return (value ?? '').split(',').map(s => s.trim()).filter(Boolean);
}

/** Public proxy prefix used in both trial credentials. Never infer it from a request header. */
export function publicRealtimeUrl(env = process.env): string {
  const base = new URL(env.PUBLIC_BASE_URL || `http://127.0.0.1:${env.PORT || 18790}`);
  if (!['http:', 'https:'].includes(base.protocol) || base.username || base.password || base.search || base.hash) {
    throw new Error('PUBLIC_BASE_URL must be an HTTP(S) base URL without credentials, query or fragment');
  }
  base.protocol = base.protocol === 'https:' ? 'wss:' : 'ws:';
  base.pathname = base.pathname.replace(/\/+$/, '') + '/v1/realtime';
  return base.href;
}

export function isLoopbackUrl(urlStr: string): boolean {
  const hostname = URL.parse(urlStr)?.hostname ?? '';
  return ['127.0.0.1', 'localhost', '::1', '[::1]'].includes(hostname);
}

/** True for loopback, RFC1918/CGNAT/ULA/link-local/RFC5737 LAN & test IPs, single-label Docker hosts, or .local/.lan/.internal/.test names. */
export function isLocalOrPrivateUrl(urlStr: string): boolean {
  const parsed = URL.parse(urlStr);
  if (!parsed || !['http:', 'https:', 'ws:', 'wss:'].includes(parsed.protocol)) return false;
  if (isLoopbackUrl(urlStr)) return true;
  const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
  if (!host) return false;
  const kind = isIP(host);
  if (kind === 4) {
    const [a, b, c] = host.split('.').map(Number);
    return a === 10 || a === 127
      || (a === 100 && b >= 64 && b <= 127)
      || (a === 169 && b === 254)
      || (a === 172 && b >= 16 && b <= 31)
      || (a === 192 && b === 168)
      || (a === 192 && b === 0 && c === 2)
      || (a === 198 && (b === 18 || b === 19 || (b === 51 && c === 100)))
      || (a === 203 && b === 0 && c === 113);
  }
  if (kind === 6) {
    return host === '::1' || host.startsWith('fc') || host.startsWith('fd') || host.startsWith('fe80:') || host.startsWith('2001:db8:')
      || host.startsWith('::ffff:127.') || host.startsWith('::ffff:10.') || host.startsWith('::ffff:192.168.')
      || /^::ffff:172\.(1[6-9]|2\d|3[01])\./.test(host);
  }
  if (!host.includes('.')) return true;
  return /\.(?:local|lan|internal|home\.arpa|localhost|test)$/.test(host);
}

function parseBool(raw: string | undefined, fallback: boolean): boolean {
  const v = raw?.trim().toLowerCase();
  if (!v) return fallback;
  if (v === '1' || v === 'true' || v === 'yes') return true;
  if (v === '0' || v === 'false' || v === 'no') return false;
  return fallback;
}

function json(value: string | undefined, fallback: Record<string, unknown>) {
  if (!value) return fallback;
  try { return JSON.parse(value) as Record<string, unknown>; } catch { throw new Error('LIVE_LLM_EXTRA_BODY must be JSON'); }
}

export function loadConfig(env = process.env): Config {
  const rawBase = (env.LIVE_LLM_BASE_URL || env.DEEPSEEK_BASE_URL || LLM_PROFILES.deepseek.defaultBaseUrl).replace(/\/+$/, '');
  const profile = parseProfile(env.LIVE_LLM_PROFILE, /deepseek/i.test(rawBase));
  const spec = LLM_PROFILES[profile];
  const isSglang = profile === 'sglang';
  const isDeepSeek = profile === 'deepseek';
  const allowDeepSeekKey = isDeepSeek || !env.LIVE_LLM_PROFILE?.trim();
  const llmBase = (isSglang
    ? (env.LIVE_LLM_BASE_URL || spec.defaultBaseUrl)
    : isDeepSeek
      ? rawBase
      : (env.LIVE_LLM_BASE_URL || env.DEEPSEEK_BASE_URL || spec.defaultBaseUrl)
  ).replace(/\/+$/, '');
  const localAsrUrl = env.LOCAL_ASR_URL || 'ws://127.0.0.1:6006';
  const localTtsUrl = env.LOCAL_TTS_URL || 'http://127.0.0.1:6007';

  if (spec.offline) {
    for (const [label, target] of [
      ['LIVE_LLM_BASE_URL', llmBase],
      ['LOCAL_ASR_URL', localAsrUrl],
      ['LOCAL_TTS_URL', localTtsUrl],
    ] as const) {
      if (!isLocalOrPrivateUrl(target)) {
        throw new Error(`sglang 档案为离线本地模式，不允许配置外网或非法地址（${label}=${target}）`);
      }
    }
  }

  const volcKey = spec.offline ? '' : (env.VOLC_API_KEY || env.VOLC_TTS_API_KEY || '');
  const dsKey = spec.offline ? '' : (env.DEEPSEEK_API_KEY || (isDeepSeek ? env.LIVE_LLM_API_KEY || '' : ''));
  const asrProvider = pickSpeechProvider(env.LIVE_ASR_PROVIDER, profile, 'LIVE_ASR_PROVIDER', ASR_PROVIDERS);
  const ttsProvider = pickSpeechProvider(env.LIVE_TTS_PROVIDER, profile, 'LIVE_TTS_PROVIDER', TTS_PROVIDERS);
  const bailianKey = spec.offline ? '' : (env.DASHSCOPE_API_KEY?.trim() ?? '');
  const rawBailianModel = spec.offline ? undefined : env.LIVE_BAILIAN_ASR_MODEL?.trim() || undefined;
  const vocabularyId = env.LIVE_BAILIAN_VOCABULARY_ID?.trim() || undefined;
  const rawBailianSilence = env.LIVE_BAILIAN_MAX_SENTENCE_SILENCE?.trim();
  let maxSentenceSilence: number | undefined;
  if (rawBailianSilence) {
    const n = Number(rawBailianSilence);
    if (!Number.isSafeInteger(n) || n < 200 || n > 6000) {
      throw new Error('LIVE_BAILIAN_MAX_SENTENCE_SILENCE 必须是 200 至 6000 的整数毫秒数');
    }
    maxSentenceSilence = n;
  }
  const rawBailianNoise = env.LIVE_BAILIAN_SPEECH_NOISE_THRESHOLD?.trim();
  let speechNoiseThreshold: number | undefined;
  if (rawBailianNoise) {
    const n = Number(rawBailianNoise);
    if (!Number.isFinite(n) || n < -1 || n > 1) {
      throw new Error('LIVE_BAILIAN_SPEECH_NOISE_THRESHOLD 必须是 -1 至 1 之间的数字');
    }
    speechNoiseThreshold = n;
  }
  const rawBailianDisfluency = env.LIVE_BAILIAN_DISFLUENCY_REMOVAL?.trim().toLowerCase();
  let disfluencyRemovalEnabled: boolean | undefined;
  if (rawBailianDisfluency === '1' || rawBailianDisfluency === 'true') disfluencyRemovalEnabled = true;
  else if (rawBailianDisfluency === '0' || rawBailianDisfluency === 'false') disfluencyRemovalEnabled = false;
  else if (rawBailianDisfluency) {
    throw new Error('LIVE_BAILIAN_DISFLUENCY_REMOVAL 仅支持 1/0/true/false');
  }
  const resolveBailian = () => ({
    apiKey: bailianKey,
    model: bailianAsrModel(rawBailianModel),
    vocabularyId,
    ...(maxSentenceSilence !== undefined && { maxSentenceSilence }),
    ...(speechNoiseThreshold !== undefined && { speechNoiseThreshold }),
    ...(disfluencyRemovalEnabled !== undefined && { disfluencyRemovalEnabled }),
  });
  // A session can select Bailian even when the server defaults to another recogniser.
  let bailian = asrProvider === 'bailian' ? resolveBailian() : undefined;
  if (bailian && !bailian.apiKey) throw new Error(BAILIAN_KEY_ERROR);
  const rawTtsUrl = ttsProvider === 'stepfun' ? undefined : env.VOLC_TTS_URL?.trim();
  const rawTtsModel = ttsProvider === 'stepfun' ? undefined : env.VOLC_TTS_MODEL_ID?.trim();
  const rawTtsResource = ttsProvider === 'stepfun' ? undefined : env.VOLC_TTS_RESOURCE_ID?.trim();
  if (rawTtsModel && rawTtsResource && isLegacyVolcResource(rawTtsModel) !== isLegacyVolcResource(rawTtsResource)) {
    throw new Error(`VOLC_TTS_MODEL_ID (${rawTtsModel}) 与 VOLC_TTS_RESOURCE_ID (${rawTtsResource}) 版本冲突`);
  }
  const explicitTtsResource = rawTtsModel || rawTtsResource;
  const urlIsLegacy = rawTtsUrl ? isLegacyVolcUrl(rawTtsUrl) : false;
  const urlIsV3 = rawTtsUrl ? isV3VolcUrl(rawTtsUrl) : false;
  const resourceIsLegacy = explicitTtsResource ? isLegacyVolcResource(explicitTtsResource) : false;
  const resourceIsV3 = explicitTtsResource ? !resourceIsLegacy : false;
  if (urlIsLegacy && resourceIsV3) {
    throw new Error(`VOLC_TTS_URL (${rawTtsUrl}) 为旧版 SSE 地址，不能搭配 3.0 模型 (${explicitTtsResource})`);
  }
  if (urlIsV3 && resourceIsLegacy) {
    throw new Error(`VOLC_TTS_URL (${rawTtsUrl}) 为 3.0 地址，不能搭配旧版资源 (${explicitTtsResource})`);
  }
  const rawSpeaker = env.LIVE_TTS_SPEAKER?.trim();
  if (rawSpeaker && ttsProvider === 'local' && !/^\d+$/.test(rawSpeaker)) {
    throw new Error('LIVE_TTS_SPEAKER must be a numeric preset for local TTS');
  }
  // Upgrades keep old configs alive: an unmapped 1.0/2.0 voice with no explicit endpoint stays on 2.0.
  const keepLegacyForSpeaker = Boolean(
    rawSpeaker && ttsProvider === 'volc' && !rawTtsUrl && !explicitTtsResource && isUnmappedLegacyVolcVoiceId(rawSpeaker),
  );
  const volcLegacyTts = urlIsLegacy || resourceIsLegacy || keepLegacyForSpeaker;
  const ttsResourceId = explicitTtsResource || (volcLegacyTts ? LEGACY_VOLC_TTS_V2_RESOURCE : DEFAULT_VOLC_TTS_V3_MODEL);
  const ttsUrl = rawTtsUrl || (volcLegacyTts ? LEGACY_VOLC_TTS_V2_URL : DEFAULT_VOLC_TTS_V3_URL);
  const defaultVolcSpeaker = volcLegacyTts ? legacyVoiceId(DEFAULT_VOICE.id) : DEFAULT_VOICE.id;
  if (rawSpeaker && ttsProvider === 'volc' && !volcLegacyTts && isUnmappedLegacyVolcVoiceId(rawSpeaker)) {
    throw new Error(`LIVE_TTS_SPEAKER (${rawSpeaker}) 为旧版 1.0/2.0 音色且无已核实的 3.0 映射，请改选 3.0 音色（如 ${DEFAULT_VOICE.id}）或显式设置 VOLC_TTS_RESOURCE_ID=seed-tts-2.0 保留旧版`);
  }
  if (rawSpeaker && ttsProvider === 'volc' && volcLegacyTts && isUnmappedV3VolcVoiceId(rawSpeaker)) {
    throw new Error(`LIVE_TTS_SPEAKER (${rawSpeaker}) 为 3.0 专属音色且无已核实的 2.0 映射，回退旧版时请改选 2.0 音色（如 ${legacyVoiceId(DEFAULT_VOICE.id)}）`);
  }
  const configuredSpeaker = rawSpeaker
    ? (ttsProvider === 'volc' ? (volcLegacyTts ? legacyVoiceId(rawSpeaker) : canonicalVoiceId(rawSpeaker)) : rawSpeaker)
    : undefined;

  const meetingSummaryChunkChars = Number(env.LIVE_MEETING_SUMMARY_CHUNK_CHARS || 6000);
  if (!Number.isSafeInteger(meetingSummaryChunkChars) || meetingSummaryChunkChars < 256) {
    throw new Error('LIVE_MEETING_SUMMARY_CHUNK_CHARS 必须是至少 256 的整数');
  }
  const extraDeepSeekHolidays = new Set(list(env.DEEPSEEK_EXTRA_HOLIDAYS));
  for (const date of extraDeepSeekHolidays) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !Number.isFinite(Date.parse(date)) ||
        new Date(date).toISOString().slice(0, 10) !== date) throw new Error('DEEPSEEK_EXTRA_HOLIDAYS 包含无效日期');
  }
  return {
    meetingSummaryChunkChars, extraDeepSeekHolidays,
    port: Number(env.PORT || 18790),
    host: env.HOST || '127.0.0.1',
    apiKeys: list(env.LIVE_API_KEYS),
    asr: {
      provider: asrProvider,
      localUrl: localAsrUrl,
      apiKey: spec.offline ? '' : (env.VOLC_ASR_API_KEY || volcKey),
      // volc.seedasr.sauc.duration = 豆包流式语音识别 2.0 (1 元/小时); volc.bigasr.sauc.duration = 上一代 (4.5 元/小时)
      resourceId: env.VOLC_ASR_RESOURCE_ID || 'volc.seedasr.sauc.duration',
      url: env.VOLC_ASR_URL || 'wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async',
      endWindowMs: Number(env.LIVE_ASR_END_WINDOW_MS || 500),
    },
    tts: {
      provider: ttsProvider,
      streaming: parseBool(env.LIVE_STREAMING_VOICE, false),
      earlyTts: parseBool(env.LIVE_EARLY_TTS, false),
      trace: parseBool(env.LIVE_VOICE_TIMING, false),
      localUrl: localTtsUrl,
      apiKey: spec.offline ? '' : ttsProvider === 'stepfun' ? env.STEPFUN_API_KEY?.trim() || '' : (env.VOLC_TTS_API_KEY || volcKey),
      resourceId: ttsProvider === 'stepfun' ? 'stepaudio-3-tts' : ttsResourceId,
      url: ttsProvider === 'stepfun' ? 'wss://api.stepfun.com/v1/realtime/audio?model=stepaudio-3-tts' : ttsUrl,
      defaultSpeaker: configuredSpeaker || (ttsProvider === 'stepfun' ? 'jingdiannvsheng' : ttsProvider === 'deepseek' ? 'stella' : ttsProvider === 'local' ? '0' : defaultVolcSpeaker),
    },
    deepseek: { apiKey: dsKey, baseUrl: spec.offline ? '' : (env.DEEPSEEK_TOOLS_BASE_URL || 'https://api.deepseek.com').replace(/\/+$/, '') },
    get bailian() { return bailian ??= resolveBailian(); },
    llm: {
      profile,
      apiKey: env.LIVE_LLM_API_KEY || (allowDeepSeekKey ? dsKey : ''),
      allowKeyless: spec.allowKeyless || isLoopbackUrl(llmBase),
      probeModels: parseBool(env.LIVE_LLM_PROBE_MODEL, spec.probeModels),
      offline: spec.offline,
      offlineAllowClientTools: env.LIVE_OFFLINE_ALLOW_CLIENT_TOOLS === '1',
      baseUrl: llmBase,
      model: env.LIVE_LLM_MODEL || (isSglang ? spec.defaultModel : isDeepSeek ? spec.defaultModel : env.DEEPSEEK_MODEL || spec.defaultModel),
      extraBody: json(env.LIVE_LLM_EXTRA_BODY, { ...spec.defaultExtraBody }),
      requestTimeoutMs: optionalMs(env.LIVE_LLM_REQUEST_TIMEOUT_MS, spec.defaultRequestTimeoutMs, 'LIVE_LLM_REQUEST_TIMEOUT_MS'),
      firstTokenTimeoutMs: optionalMs(env.LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS, spec.defaultFirstTokenTimeoutMs, 'LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS'),
      idleTimeoutMs: optionalMs(env.LIVE_LLM_IDLE_TIMEOUT_MS, spec.defaultIdleTimeoutMs, 'LIVE_LLM_IDLE_TIMEOUT_MS') ?? 0,
      toolMode: parseToolMode(env.LIVE_LLM_TOOL_MODE, spec.defaultToolMode),
      toolFallback: parseToolFallback(env.LIVE_LLM_TOOL_FALLBACK, spec.defaultToolFallback),
      cloudPreheat: parseBool(env.LIVE_CLOUD_PREHEAT, false),
    },
    fastControls: parseFastControls(env.LIVE_FAST_CONTROLS),
    speculative: {
      mode: parseSpeculativeMode(env.LIVE_SPECULATIVE_MODE),
      stableMs: nonNegativeMs(env.LIVE_SPECULATIVE_STABLE_MS, 260, 'LIVE_SPECULATIVE_STABLE_MS') || 260,
      maxAttempts: Math.max(1, Math.min(4, Number(env.LIVE_SPECULATIVE_MAX_ATTEMPTS || 2) || 2)),
    },
    vision: loadVisionConfig(env, spec.offline, dsKey, (env.DEEPSEEK_BASE_URL || LLM_PROFILES.deepseek.defaultBaseUrl).replace(/\/+$/, '')),
    usageLog: env.LIVE_USAGE_LOG || 'logs/usage.jsonl',
    // DeepSeek Search (5 元/千次) when a DeepSeek key exists; LIVE_SEARCH_PROVIDER overrides. Off under sglang.
    search: pickSearch(env, dsKey, profile),
    dataDir: env.LIVE_DATA_DIR || 'data',
    farewellCloseDelayMs: nonNegativeMs(env.LIVE_FAREWELL_CLOSE_DELAY_MS, 2500, 'LIVE_FAREWELL_CLOSE_DELAY_MS'),
    transcriptLog: env.LIVE_TRANSCRIPT_LOG || undefined,
    avatar: loadAvatarConfig(env),
  };
}
