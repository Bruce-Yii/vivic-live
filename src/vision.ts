/**
 * On-demand read-only screen/camera vision support for Vivic Live.
 *
 * Key architectural invariants (verified via 3-model cross-review):
 *  - Main conversation LLM stays pure text so static KV prefix cache, pure-text models
 *    (DeepSeek / local 27B), and 0.05-0.07 yuan/min voice cost remain intact.
 *  - Video frames (`tagged-v1` 0x01 camera / 0x02 screen) are accepted ONLY when explicitly
 *    authorized via `video.state`, stored strictly in a single-slot in-memory cache,
 *    never written to disk, never inserted into chat history, and never logged.
 *  - Dual privacy gate: sensitive URLs, sensitive screen flags, or `manual_only` DOM/AX
 *    elements immediately purge the screen slot and refuse vision upload.
 *  - Strictly read-only / visual-only: outputs spoken summary + validated overlay annotations
 *    (snapped to authoritative client `elements[]` bounding boxes when referenced by id),
 *    NEVER invokes clicks, typing, or high-risk confirmations.
 */
import { createHash } from 'node:crypto';
import type { ToolSpec } from './providers/llm.ts';

export type VideoSource = 'camera' | 'screen';
export type VideoFocus = 'auto' | 'camera' | 'screen';
export type AnnotationKind = 'circle' | 'arrow' | 'callout' | 'highlight';

export interface ScreenElement {
  id: string;
  label: string;
  role: string;
  x: number;
  y: number;
  w: number;
  h: number;
  risk: 'read' | 'confirm' | 'manual_only';
}

export interface ScreenContext {
  url?: string;
  title?: string;
  sensitive?: boolean;
  pageState?: string;
  elements?: ScreenElement[];
}

export interface VisionFrame {
  source: VideoSource;
  seq: number;
  at: number;
  contextEpoch: number;
  jpeg: Buffer;
  sha256: string;
  bytes: number;
  changed: boolean;
}

export interface VisionAnnotation {
  id: string;
  kind: AnnotationKind;
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  ttlMs: number;
  elementId?: string;
  snapped?: boolean;
}

export interface VisionRequest {
  question: string;
  source: VideoSource;
  frameSeq: number;
  jpegBase64: string;
  url: string;
  title: string;
  elements: ScreenElement[];
  activeOverlays: VisionAnnotation[];
  annotate: boolean;
  signal: AbortSignal;
}

export interface VisionResult {
  summary: string;
  annotations: VisionAnnotation[];
}

export type VisionProviderFn = (req: VisionRequest) => Promise<{
  summary?: string;
  spokenSummary?: string;
  annotations?: unknown[];
  usage?: { promptTokens?: number; completionTokens?: number };
}>;

export interface VisionConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  timeoutMs: number;
  maxFrameAgeMs: number;
  minIntervalMs: number;
  maxPerMinute: number;
  /** Optional per-call cost (yuan) for billing non-local vision endpoints. */
  costYuanPerCall?: number;
}

export const MAX_FRAME_BYTES = 720 * 1024;
const MIN_INGEST_INTERVAL_MS = 150;
const SENSITIVE_URL_RE = /(?:^|[/?&._=-])(?:login|signin|sign-in|log-in|register|signup|sign-up|passport|oauth|oauth2|auth|sso|captcha|verify|2fa|mfa|otp|checkout|cashier|pay|payment|payments|billing|alipay|wechatpay|wxpay|paypal|stripe|password|passwd|reset-password|bank|banking|ebank|netbank|wallet|transfer|webmail|inbox|idcard|identity|medical|health)(?:$|[/?&._=-])/i;
const SENSITIVE_ROLE_RE = /\b(?:password|passwd|otp|one-time-code|pin|secret|cc-number|credit.?card)\b|password|passwd/i;
const ANNOTATION_KINDS = new Set<AnnotationKind>(['circle', 'arrow', 'callout', 'highlight']);
const inUnitRange = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;

export const LOOK_SCREEN_TOOL: ToolSpec = {
  type: 'function',
  function: {
    name: 'look_screen',
    description: '按需查看用户当前授权共享的屏幕或摄像头画面，回答画面里有什么或定位界面控件并输出只读画圈标注。仅在用户问及屏幕/眼前画面或需要画面定位时调用；日常闲聊不要调用。本工具只读看图与标注，绝不执行点击、输入或提交。',
    parameters: {
      type: 'object',
      properties: {
        question: { type: 'string', description: '想在画面里确认的问题或要定位的控件描述，200 字以内' },
        source: { type: 'string', enum: ['auto', 'screen', 'camera'], description: '画面来源，默认 auto' },
        annotate: { type: 'boolean', description: '是否需要返回画圈/箭头/高亮位置，默认 true' },
      },
      required: ['question'],
    },
  },
};

export function isJpegBuffer(buf: Buffer): boolean {
  return buf.length >= 4 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
}

export function sanitizeUrlForVision(rawUrl: string | undefined): string {
  if (!rawUrl) return '';
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '';
    // Strip query string and hash so OAuth codes, tokens, and signed URLs never leave the client boundary.
    return `${parsed.origin}${parsed.pathname}`.slice(0, 200);
  } catch {
    return '';
  }
}

export function normalizeScreenContext(raw: unknown): ScreenContext | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  const ctx: ScreenContext = {};
  if (typeof obj.url === 'string') ctx.url = obj.url.trim().slice(0, 512);
  if (typeof obj.title === 'string') ctx.title = obj.title.replace(/[\r\n\u0000-\u001F]+/g, ' ').trim().slice(0, 80);
  if (obj.sensitive === true || (typeof obj.sensitive === 'string' && obj.sensitive.trim().toLowerCase() === 'true')) {
    ctx.sensitive = true;
  } else if (obj.sensitive === false) {
    ctx.sensitive = false;
  }
  if (typeof obj.page_state === 'string') ctx.pageState = obj.page_state.trim().slice(0, 40);
  else if (typeof obj.pageState === 'string') ctx.pageState = obj.pageState.trim().slice(0, 40);
  if (Array.isArray(obj.elements)) {
    // Scan the ENTIRE raw element array BEFORE truncation or bounding-box filtering so a hidden,
    // offscreen, or >40th password/OTP field NEVER slips past the sensitive-page gate.
    for (const item of obj.elements) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      const el = item as Record<string, unknown>;
      const roleStr = typeof el.role === 'string' ? el.role : '';
      const autocomplete = typeof el.autocomplete === 'string' ? el.autocomplete : '';
      if (el.risk === 'manual_only' || SENSITIVE_ROLE_RE.test(roleStr) || SENSITIVE_ROLE_RE.test(autocomplete)) {
        ctx.sensitive = true;
        break;
      }
    }
    const clean: ScreenElement[] = [];
    for (const item of obj.elements.slice(0, 40)) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      const el = item as Record<string, unknown>;
      if (!inUnitRange(el.x) || !inUnitRange(el.y) || !inUnitRange(el.w) || !inUnitRange(el.h)) continue;
      if (el.w <= 0 || el.h <= 0 || el.x + el.w > 1.001 || el.y + el.h > 1.001) continue;
      const role = String(el.role ?? 'button').trim().slice(0, 24) || 'button';
      const risk = el.risk === 'manual_only' || SENSITIVE_ROLE_RE.test(role)
        ? 'manual_only'
        : el.risk === 'confirm' ? 'confirm' : 'read';
      const id = typeof el.id === 'string' && el.id.trim() ? el.id.trim().slice(0, 48) : `el-${clean.length}`;
      const label = risk === 'manual_only'
        ? ''
        : String(el.label ?? '').replace(/[\r\n\u0000-\u001F]+/g, ' ').trim().slice(0, 48);
      clean.push({ id, label, role, x: el.x, y: el.y, w: Math.min(el.w, 1 - el.x), h: Math.min(el.h, 1 - el.y), risk });
    }
    ctx.elements = clean;
  }
  return ctx;
}

export function isSensitiveScreenContext(ctx: ScreenContext | null): boolean {
  if (!ctx) return false;
  if (ctx.sensitive === true) return true;
  if (ctx.pageState === 'login_required' || ctx.pageState === 'sensitive') return true;
  if (ctx.url && SENSITIVE_URL_RE.test(ctx.url)) return true;
  if (ctx.elements?.some(el => el.risk === 'manual_only')) return true;
  return false;
}

/**
 * In-memory single-slot frame cache per video source (`camera` / `screen`).
 * Enforces explicit opt-in via `video.state`, JPEG/size checks, change deduplication,
 * and automatic purge on disable, sensitive screen context, or session close.
 */
export class VisionFrameStore {
  private enabled: Record<VideoSource, boolean> = { camera: false, screen: false };
  private focus: VideoFocus = 'auto';
  private slots: Partial<Record<VideoSource, VisionFrame>> = {};
  private lastIngestAt: Partial<Record<VideoSource, number>> = {};
  private seq = 0;
  private screenContext: ScreenContext | null = null;
  private screenContextEpoch = 0;
  private activeOverlays: VisionAnnotation[] = [];
  private callTimestamps: number[] = [];

  setEnabled(source: VideoSource, on: boolean) {
    this.enabled[source] = on;
    if (!on) {
      delete this.slots[source];
      delete this.lastIngestAt[source];
      if (source === 'screen') this.activeOverlays = [];
    }
  }

  isEnabled(source: VideoSource): boolean {
    return this.enabled[source];
  }

  hasAnyEnabled(): boolean {
    return this.enabled.screen || this.enabled.camera;
  }

  setFocus(focus: VideoFocus) {
    this.focus = focus;
  }

  getFocus(): VideoFocus {
    return this.focus;
  }

  getScreenContextEpoch(): number {
    return this.screenContextEpoch;
  }

  updateScreenContext(ctx: ScreenContext | null) {
    const prevUrl = this.screenContext?.url;
    this.screenContextEpoch++;
    this.screenContext = ctx;
    if (!ctx || prevUrl !== ctx.url || isSensitiveScreenContext(ctx)) {
      delete this.slots.screen;
      delete this.lastIngestAt.screen;
      this.activeOverlays = [];
    }
  }

  getScreenContext(): ScreenContext | null {
    return this.screenContext;
  }

  getActiveOverlays(): VisionAnnotation[] {
    return [...this.activeOverlays];
  }

  setActiveOverlays(items: VisionAnnotation[]) {
    this.activeOverlays = items.slice(0, 6);
  }

  clearOverlays() {
    this.activeOverlays = [];
  }

  /** Accept a tagged JPEG frame (`0x01` camera or `0x02` screen). Returns accepted frame or null if dropped. */
  ingest(source: VideoSource, jpeg: Buffer, now = Date.now()): VisionFrame | null {
    if (!this.enabled[source]) return null;
    if (source === 'screen') {
      // Fail-closed: screen frames require an explicit, non-sensitive screen context first.
      if (!this.screenContext || isSensitiveScreenContext(this.screenContext)) {
        delete this.slots.screen;
        return null;
      }
    }
    const prevIngest = this.lastIngestAt[source];
    if (prevIngest !== undefined && now - prevIngest < MIN_INGEST_INTERVAL_MS) return null;
    if (jpeg.length === 0 || jpeg.length > MAX_FRAME_BYTES || !isJpegBuffer(jpeg)) return null;
    this.lastIngestAt[source] = now;
    const sha256 = createHash('sha256').update(jpeg).digest('hex');
    const prev = this.slots[source];
    const ctxEpoch = source === 'screen' ? this.screenContextEpoch : 0;
    const changed = !prev || prev.sha256 !== sha256 || prev.contextEpoch !== ctxEpoch;
    if (!changed && prev) {
      // Refresh timestamp without churning seq or allocating a duplicate buffer.
      prev.at = now;
      prev.changed = false;
      return prev;
    }
    const frame: VisionFrame = {
      source,
      seq: ++this.seq,
      at: now,
      contextEpoch: ctxEpoch,
      jpeg: Buffer.from(jpeg),
      sha256,
      bytes: jpeg.length,
      changed: true,
    };
    this.slots[source] = frame;
    if (source === 'screen') this.activeOverlays = [];
    return frame;
  }

  pickFrame(preferred: VideoFocus = 'auto'): VisionFrame | null {
    const order: VideoSource[] = preferred === 'screen'
      ? ['screen']
      : preferred === 'camera'
        ? ['camera']
        : this.focus === 'screen'
          ? ['screen', 'camera']
          : this.focus === 'camera'
            ? ['camera', 'screen']
            : ['screen', 'camera'];
    for (const src of order) {
      if (!this.enabled[src]) continue;
      if (src === 'screen' && (!this.screenContext || isSensitiveScreenContext(this.screenContext))) continue;
      const frame = this.slots[src];
      if (!frame) continue;
      if (src === 'screen' && frame.contextEpoch !== this.screenContextEpoch) continue;
      return frame;
    }
    return null;
  }

  checkRateLimit(minIntervalMs: number, maxPerMinute: number, now = Date.now()): string {
    if (minIntervalMs <= 0 && maxPerMinute <= 0) return '';
    this.callTimestamps = this.callTimestamps.filter(ts => ts > now - 60_000);
    if (minIntervalMs > 0 && this.callTimestamps.length > 0 && now - this.callTimestamps.at(-1)! < minIntervalMs) {
      return '看图请求过于频繁，请稍等片刻再试。';
    }
    if (maxPerMinute > 0 && this.callTimestamps.length >= maxPerMinute) {
      return '本分钟看图次数已达上限，请稍后再试。';
    }
    this.callTimestamps.push(now);
    return '';
  }

  clearAll() {
    this.enabled = { camera: false, screen: false };
    this.slots = {};
    this.lastIngestAt = {};
    this.screenContext = null;
    this.screenContextEpoch++;
    this.activeOverlays = [];
    this.callTimestamps = [];
  }
}

export function validateAndSnapAnnotations(raw: unknown, elements: readonly ScreenElement[] = []): VisionAnnotation[] {
  if (!Array.isArray(raw) || raw.length === 0) return [];
  const byId = new Map(elements.filter(e => e.risk !== 'manual_only').map(e => [e.id, e]));
  const out: VisionAnnotation[] = [];
  for (let i = 0; i < raw.length && out.length < 3; i++) {
    const item = raw[i];
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    const obj = item as Record<string, unknown>;
    const kind = (typeof obj.kind === 'string' && ANNOTATION_KINDS.has(obj.kind as AnnotationKind))
      ? (obj.kind as AnnotationKind)
      : 'circle';
    const elementId = typeof obj.elementId === 'string' && obj.elementId.trim()
      ? obj.elementId.trim().slice(0, 48)
      : typeof obj.element_id === 'string' && obj.element_id.trim()
        ? obj.element_id.trim().slice(0, 48)
        : undefined;
    const snappedEl = elementId ? byId.get(elementId) : undefined;
    let x: number, y: number, w: number, h: number, snapped = false;
    if (snappedEl) {
      x = snappedEl.x;
      y = snappedEl.y;
      w = snappedEl.w;
      h = snappedEl.h;
      snapped = true;
    } else {
      if (!inUnitRange(obj.x) || !inUnitRange(obj.y) || !inUnitRange(obj.w) || !inUnitRange(obj.h)) continue;
      if (obj.w <= 0 || obj.h <= 0 || obj.x + obj.w > 1.001 || obj.y + obj.h > 1.001) continue;
      x = obj.x;
      y = obj.y;
      w = Math.min(obj.w, 1 - obj.x);
      h = Math.min(obj.h, 1 - obj.y);
    }
    const id = typeof obj.id === 'string' && obj.id.trim() ? obj.id.trim().slice(0, 48) : `ov-${out.length + 1}`;
    const label = typeof obj.label === 'string'
      ? obj.label.replace(/[\r\n\u0000-\u001F]+/g, ' ').trim().slice(0, 32)
      : (snappedEl?.label.slice(0, 32) ?? '');
    const ttlRaw = typeof obj.ttlMs === 'number' ? obj.ttlMs : typeof obj.ttl_ms === 'number' ? obj.ttl_ms : 6000;
    const ttlMs = Number.isFinite(ttlRaw) ? Math.max(500, Math.min(15_000, Math.round(ttlRaw))) : 6000;
    out.push({ id, kind, x, y, w, h, label, ttlMs, ...(elementId ? { elementId } : {}), ...(snapped ? { snapped: true } : {}) });
  }
  return out;
}

function stripJsonFence(rawText: string): string {
  const trimmed = rawText.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : trimmed;
  const start = candidate.indexOf('{');
  const end = candidate.lastIndexOf('}');
  if (start >= 0 && end > start) return candidate.slice(start, end + 1);
  return candidate;
}

/**
 * Default OpenAI-compatible multimodal vision provider for on-demand single-frame `look_screen`.
 * Kept strictly isolated from the pure-text conversation LLM (`providers/llm.ts`).
 */
export function createOpenAiVisionProvider(cfg: VisionConfig, fetchImpl: typeof fetch = globalThis.fetch): VisionProviderFn {
  return async req => {
    const compactElements = req.elements
      .filter(el => el.risk !== 'manual_only')
      .slice(0, 24)
      .map(el => ({
        id: el.id,
        label: el.label,
        role: el.role,
        x: Number(el.x.toFixed(4)),
        y: Number(el.y.toFixed(4)),
        w: Number(el.w.toFixed(4)),
        h: Number(el.h.toFixed(4)),
        risk: el.risk,
      }));
    const systemPrompt = [
      '你是 Vivic Live 按需看屏只读视觉分析器。',
      '你的输出仅用于简短中文说明和只读画面标注，绝不执行任何点击、输入或提交。',
      '请只返回一个合法 JSON 对象，不要附加额外解释：',
      '{"summary":"<=80字中文结论","annotations":[{"id":"ov-1","kind":"circle","elementId":"#可选元素ID","x":0.1,"y":0.1,"w":0.1,"h":0.06,"label":"<=16字短标注","ttlMs":6000}]}',
      '规则：若匹配到 elements 中的控件，请务必填 elementId 以便精准吸附坐标；x/y/w/h 为 [0,1] 归一化坐标，最多 3 个标注；若不需要画圈或找不到目标，annotations 返回空数组并在 summary 如实说明。',
    ].join('\n');
    const userPayload = JSON.stringify({
      source: req.source,
      question: req.question.slice(0, 200),
      url: req.url,
      title: req.title,
      annotate: req.annotate,
      elements: compactElements,
      active_overlays: req.activeOverlays.map(o => ({ id: o.id, kind: o.kind, label: o.label, elementId: o.elementId })),
    });
    const headers: Record<string, string> = { 'content-type': 'application/json' };
    if (cfg.apiKey) headers.authorization = `Bearer ${cfg.apiKey}`;
    const cleanBase = cfg.baseUrl.replace(/\/+$/, '');
    const endpoint = /\/chat\/completions$/i.test(cleanBase) ? cleanBase : `${cleanBase}/chat/completions`;
    const isDeepSeek = /deepseek/i.test(cleanBase) || /^deepseek-/i.test(cfg.model);
    const resp = await fetchImpl(endpoint, {
      method: 'POST',
      headers,
      signal: req.signal,
      body: JSON.stringify({
        model: cfg.model,
        ...(isDeepSeek ? { thinking: { type: 'disabled' } } : {}),
        temperature: 0.1,
        max_tokens: 350,
        messages: [
          { role: 'system', content: systemPrompt },
          {
            role: 'user',
            content: [
              { type: 'text', text: userPayload },
              { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${req.jpegBase64}` } },
            ],
          },
        ],
      }),
    });
    if (!resp.ok) throw new Error(`vision_http_${resp.status}`);
    const payload = await resp.json() as any;
    const rawContent = payload?.choices?.[0]?.message?.content;
    const text = typeof rawContent === 'string'
      ? rawContent
      : Array.isArray(rawContent)
        ? rawContent.map((p: any) => (typeof p?.text === 'string' ? p.text : '')).join('\n')
        : '';
    const parsed = JSON.parse(stripJsonFence(text));
    const u = payload?.usage;
    const usage = u && typeof u === 'object'
      ? {
        promptTokens: typeof u.prompt_tokens === 'number' ? u.prompt_tokens : undefined,
        completionTokens: typeof u.completion_tokens === 'number' ? u.completion_tokens : undefined,
      }
      : undefined;
    return {
      summary: typeof parsed?.summary === 'string'
        ? parsed.summary
        : typeof parsed?.spokenSummary === 'string'
          ? parsed.spokenSummary
          : '',
      annotations: Array.isArray(parsed?.annotations) ? parsed.annotations : [],
      ...(usage && { usage }),
    };
  };
}
