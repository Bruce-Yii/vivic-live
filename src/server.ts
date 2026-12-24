/**
 * HTTP + WebSocket entry point (MOSS-Live compatible surface).
 *   WSS  /v1/realtime?model=...&user=...     realtime voice session
 *   POST /v1/files  (multipart: file, purpose=user_data)
 *   GET  /v1/files | /v1/files/:id | /v1/files/:id/content ; DELETE /v1/files/:id
 *   GET  /v1/models | /v1/usage
 *   GET  /            browser test console      GET /healthz
 * Auth: `Authorization: Bearer <key>`; browsers may use the WebSocket
 * subprotocol pair ["realtime", "bearer.<key>"]. Every key is a tenant.
 */
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { BlockList, isIP } from 'node:net';
import { InstallTrials, type InstallLease } from './installTrial.ts';
import { readFile } from 'node:fs/promises';
import { WebSocketServer, type WebSocket } from 'ws';
import { list, loadConfig, publicRealtimeUrl } from './config.ts';
import { AvatarHub } from './avatar.ts';
import { serveKeyControl } from './keyControl.ts';
import { llmRates } from './llmPricing.ts';
import { probeLlmModel } from './providers/llm.ts';
import { probeLocalTtsHealth } from './providers/localSpeech.ts';
import { RealtimeSession } from './session.ts';
import { Store, type Tenant } from './store.ts';
import { Trials, TRIAL_SECONDS } from './trial.ts';

const cfg = loadConfig();
const required: [string, string][] = [];
if (cfg.asr.provider === 'volc') required.push(['VOLC ASR key', cfg.asr.apiKey]);
if (cfg.tts.provider === 'stepfun') required.push(['STEPFUN_API_KEY', cfg.tts.apiKey]);
if (cfg.tts.provider === 'volc') required.push(['VOLC TTS key', cfg.tts.apiKey]);
if (!cfg.llm.allowKeyless) required.push(['LLM key', cfg.llm.apiKey]);
for (const [name, value] of required) {
  if (!value) { console.error(`missing ${name}`); process.exit(1); }
}
const store = new Store(cfg.dataDir);
const avatarHub = cfg.avatar.enabled ? new AvatarHub(cfg.avatar) : undefined;
avatarHub?.connect();
const loopback = ['127.0.0.1', 'localhost', '::1'].includes(cfg.host);
// Keyless mode only on explicit opt-in: a loopback bind can still be exposed through a reverse tunnel.
const openDev = process.env.LIVE_DEV_OPEN === '1' && !cfg.apiKeys.length && !(store.listKeys() as unknown[]).length;
if (openDev && !loopback) { console.error('API keys are required when binding to a non-loopback host'); process.exit(1); }

const previousKeys = list(process.env.LIVE_PREVIOUS_API_KEYS);
if (previousKeys.length) console.log('旧租户迁移', store.migrateLegacyDefault(previousKeys, cfg.apiKeys).mode);

const MAX_SESSIONS = Number(process.env.LIVE_MAX_SESSIONS || 10); // Volcengine ASR default concurrency
const MAX_PER_TENANT = Number(process.env.LIVE_MAX_SESSIONS_PER_KEY || 5);
const MAX_UPLOAD = 16 * 1024 * 1024;
const sessions = new Map<RealtimeSession, string>();
const keySessions = new Map<string, Map<RealtimeSession, Promise<void>>>();
const allowedOrigins = new Set((process.env.LIVE_ALLOWED_ORIGINS ?? '').split(',').map(s => s.trim()).filter(Boolean));
// Official website pages that may request trial tokens (and only these).
const trialOrigins = new Set(list(process.env.TRIAL_ORIGINS));
for (const o of trialOrigins) allowedOrigins.add(o);
const trials = new Trials(store.db);
const realtimeUrl = publicRealtimeUrl();
const installTrials = process.env.INSTALL_TRIAL_ENABLED === '1' ? new InstallTrials(store.db) : undefined;
if (installTrials && installTrials.limits.maxCostYuan > 0 && !llmRates(cfg.llm)) {
  throw new Error('安装试用设置了金额上限，当前对话模型没有已登记费率');
}
async function revokeTenant(id: string) {
  if (store.isKeyActive(id)) throw new Error('密钥仍然有效，不能确认撤销');
  const closed: Promise<void>[] = [];
  for (const [session, done] of keySessions.get(id) ?? []) {
    session.revokeKey();
    closed.push(done);
  }
  await Promise.all(closed);
}
store.on('keyDisabled', revokeTenant);

const loopbackAddresses = new BlockList();
loopbackAddresses.addSubnet('127.0.0.0', 8);
loopbackAddresses.addAddress('::1', 'ipv6');
const localAddress = (ip: string) => loopbackAddresses.check(ip, isIP(ip) === 6 ? 'ipv6' : 'ipv4');

/** Real client IP: trust X-Real-IP / X-Forwarded-For only when the request came through our own proxy (loopback). */
function clientIp(req: IncomingMessage) {
  const remote = req.socket.remoteAddress ?? '';
  if (localAddress(remote)) {
    const real = String(req.headers['x-real-ip'] ?? '').trim();
    if (real) return isIP(real) ? real : remote;
    const forwarded = String(req.headers['x-forwarded-for'] ?? '').split(',').map(ip => ip.trim());
    return forwarded.findLast(ip => isIP(ip) && !localAddress(ip)) ?? remote;
  }
  return remote;
}
function cookieOf(req: IncomingMessage, name: string) {
  return String(req.headers.cookie ?? '').split(';').map(c => c.trim().split('=')).find(([k]) => k === name)?.[1];
}

async function trialApi(req: IncomingMessage, res: ServerResponse, url: URL) {
  const origin = String(req.headers.origin ?? '');
  const readOnly = url.pathname === '/v1/trial/status' && req.method === 'GET' && !origin; // same-origin GET carries no Origin
  if (!readOnly && !trialOrigins.has(origin)) return apiError(res, 403, 'forbidden_origin', '只能从官网页面体验');
  const cors: Record<string, string> = origin ? { 'Access-Control-Allow-Origin': origin, 'Access-Control-Allow-Credentials': 'true', Vary: 'Origin' } : {};
  if (req.method === 'OPTIONS') { res.writeHead(204, { ...cors, 'Access-Control-Allow-Methods': 'GET, POST', 'Access-Control-Allow-Headers': 'Content-Type', 'Access-Control-Max-Age': '600' }); return res.end(); }
  let cookie = cookieOf(req, 'dl_trial');
  const headers: Record<string, string> = { ...cors, 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' };
  if (!cookie || !/^[A-Za-z0-9_-]{16,64}$/.test(cookie)) {
    cookie = (await import('node:crypto')).randomBytes(16).toString('base64url');
    headers['Set-Cookie'] = `dl_trial=${cookie}; Path=/; Max-Age=31536000; HttpOnly; Secure; SameSite=Lax`;
  }
  const ip = clientIp(req);
  const send = (status: number, body: unknown) => { res.writeHead(status, headers); res.end(JSON.stringify(body)); };
  if (url.pathname === '/v1/trial/status' && req.method === 'GET') return send(200, trials.status(ip, cookie));
  if (url.pathname === '/v1/trial/token' && req.method === 'POST') {
    const r = trials.issue(ip, cookie);
    if ('code' in r) return send(r.status, { error: { code: r.code, message: r.message }, ...trials.status(ip, cookie) });
    return send(200, { token: r.token, expires_in: 60, max_seconds: TRIAL_SECONDS, remaining_today: r.remaining_today,
      url: realtimeUrl + '?model=duplex-live-1', protocols: ['realtime', 'bearer.' + r.token] });
  }
  return send(404, { error: { code: 'not_found', message: '接口不存在' } });
}

/** Parse a request target without ever throwing (malformed targets must not crash the process). */
function target(raw: string | undefined) {
  try { return new URL(raw ?? '/', 'http://localhost'); } catch { return null; }
}

/** Browsers always send Origin; only same-host pages or explicitly allowed origins may use the API. */
function originOk(origin: string | undefined, host: string | undefined) {
  if (!origin) return true; // server-to-server clients authenticate with Bearer
  if (allowedOrigins.has(origin)) return true;
  try { const u = new URL(origin); return u.host === host && (u.protocol === 'https:' || ['127.0.0.1', 'localhost'].includes(u.hostname)); } catch { return false; }
}

function bearer(req: IncomingMessage) {
  const protocols = String(req.headers['sec-websocket-protocol'] ?? '').split(',').map(s => s.trim());
  return req.headers.authorization?.match(/^Bearer\s+(\S+)$/i)?.[1] ?? protocols.find(p => p.startsWith('bearer.'))?.slice(7);
}

function tenantOf(token: string | undefined): Tenant | null {
  if (token?.startsWith('vt_')) return null;
  if (openDev && loopback) return { id: 'default', name: 'default' };
  return store.tenantFor(token, list(process.env.LIVE_API_KEYS));
}

function json(res: ServerResponse, status: number, body: unknown) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(body));
}
const apiError = (res: ServerResponse, status: number, code: string, message: string) => json(res, status, { error: { code, message } });
const fileView = (f: { id: string; filename: string; bytes: number; purpose: string; created_at: number }) =>
  ({ id: f.id, object: 'file', filename: f.filename, bytes: f.bytes, purpose: f.purpose, created_at: Math.floor(f.created_at / 1000) });

async function readBody(req: IncomingMessage, limit: number) {
  const chunks: Buffer[] = []; let size = 0;
  for await (const c of req.iterator({ destroyOnReturn: false })) {
    size += c.length;
    if (size > limit) { req.resume(); throw new Error('too_large'); }
    chunks.push(c);
  }
  return Buffer.concat(chunks);
}

async function installApi(req: IncomingMessage, res: ServerResponse, url: URL) {
  if (!installTrials) return apiError(res, 403, 'install_trial_disabled', '安装试用未开启');
  if (req.headers.origin !== undefined) return apiError(res, 403, 'forbidden_origin', '不支持从网页直接领取');
  if (req.method === 'GET' && url.pathname === '/v1/trial/install/status') {
    const status = installTrials.status(req.headers.authorization?.match(/^Bearer\s+(\S+)$/i)?.[1]);
    return status ? json(res, 200, status) : apiError(res, 401, 'invalid_api_key', 'API Key 无效');
  }
  if (req.method !== 'POST' || url.pathname !== '/v1/trial/install') return apiError(res, 405, 'method_not_allowed', '不支持的方法');
  const ip = clientIp(req);
  if (!installTrials.allowRequest(ip)) return apiError(res, 429, 'rate_limited', '领取请求过于频繁');
  let body;
  try {
    const raw = await readBody(req, 4096);
    body = raw.length ? JSON.parse(raw.toString()) : {};
  } catch (err) {
    return apiError(res, (err as Error).message === 'too_large' ? 413 : 400, 'invalid_request', '请求体须为不超过 4 KiB 的 JSON 对象');
  }
  if (!body || typeof body !== 'object' || Array.isArray(body) ||
      ('install_id' in body && (typeof body.install_id !== 'string' || !/^[A-Za-z0-9_-]{16,128}$/.test(body.install_id)))) {
    return apiError(res, 400, 'invalid_request', 'install_id 格式无效');
  }
  const result = installTrials.issue(ip, body.install_id);
  return json(res, result.status, result.body);
}

async function api(req: IncomingMessage, res: ServerResponse, url: URL) {
  if (!originOk(req.headers.origin, req.headers.host)) return apiError(res, 403, 'forbidden_origin', '不允许的来源');
  const token = bearer(req);
  if (!installTrials && token?.startsWith('vt_')) return apiError(res, 403, 'install_trial_disabled', '安装试用未开启');
  const tenant = tenantOf(token);
  if (!tenant) return apiError(res, 401, 'invalid_api_key', 'API Key 无效');
  const parts = url.pathname.split('/').filter(Boolean); // ['v1', 'files', id?, 'content'?]
  if (parts[1] === 'models' && req.method === 'GET') {
    return json(res, 200, {
      object: 'list',
      data: [
        { id: 'duplex-live-1', object: 'model', owned_by: 'duplex-live', capabilities: ['realtime', 'tools', 'delegation', 'memory', 'web_search', 'files'] },
        { id: 'vivic-live-dive', object: 'model', owned_by: 'duplex-live', capabilities: ['realtime', 'tools', 'delegation', 'memory', 'web_search', 'files', 'silent_output'] },
      ],
    });
  }
  if (parts[1] === 'usage' && req.method === 'GET') return json(res, 200, { data: store.usageSummary(tenant.id) });
  if (parts[1] !== 'files') return apiError(res, 404, 'not_found', '接口不存在');
  const id = parts[2];
  if (!id && req.method === 'POST') {
    const type = req.headers['content-type'] ?? '';
    if (!type.startsWith('multipart/form-data')) return apiError(res, 400, 'invalid_request', '需要 multipart/form-data');
    let body: Buffer;
    try { body = await readBody(req, MAX_UPLOAD + 64 * 1024); } catch { return apiError(res, 413, 'file_too_large', '文件超过 16 MiB'); }
    const form = await new Response(new Uint8Array(body), { headers: { 'content-type': type } }).formData().catch(() => null);
    const file = form?.get('file');
    if (!form || !file || typeof file === 'string') return apiError(res, 400, 'invalid_request', '缺少 file 字段');
    const purpose = String(form.get('purpose') ?? 'user_data');
    if (purpose !== 'user_data') return apiError(res, 400, 'invalid_request', 'purpose 只支持 user_data');
    const data = Buffer.from(await file.arrayBuffer());
    if (data.length > MAX_UPLOAD) return apiError(res, 413, 'file_too_large', '文件超过 16 MiB');
    return json(res, 200, fileView(store.putFile(tenant.id, file.name || 'upload', data, purpose)));
  }
  if (!id && req.method === 'GET') return json(res, 200, { object: 'list', data: store.listFiles(tenant.id).map(fileView) });
  if (id && !parts[3] && req.method === 'GET') {
    const f = store.getFile(tenant.id, id);
    return f ? json(res, 200, fileView(f)) : apiError(res, 404, 'file_not_found', '文件不存在');
  }
  if (id && parts[3] === 'content' && req.method === 'GET') {
    const loaded = store.readFile(tenant.id, id);
    if (!loaded) return apiError(res, 404, 'file_not_found', '文件不存在');
    res.writeHead(200, {
      'Content-Type': 'application/octet-stream', 'Content-Length': loaded.data.length, 'Cache-Control': 'no-store',
      'Content-Disposition': `attachment; filename*=UTF-8''${encodeURIComponent(loaded.rec.filename)}`,
    });
    return res.end(loaded.data);
  }
  if (id && req.method === 'DELETE') {
    return store.deleteFile(tenant.id, id) ? json(res, 200, { id, object: 'file', deleted: true }) : apiError(res, 404, 'file_not_found', '文件不存在');
  }
  return apiError(res, 405, 'method_not_allowed', '不支持的方法');
}

const assetTypes: Record<string, string> = { '/desk.css': 'text/css; charset=utf-8', '/desk.js': 'text/javascript; charset=utf-8' };
const imageTypes: Record<string, string> = {
  jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp', gif: 'image/gif', avif: 'image/avif', svg: 'image/svg+xml',
};
const avatarAssetTypes: Record<string, string> = {
  '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp',
  '.gif': 'image/gif', '.avif': 'image/avif', '.mp4': 'video/mp4', '.json': 'application/json; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
};

/** Resolve a /avatar-assets/<...> request to a web/avatar-assets file, rejecting any path traversal. */
async function serveAvatarAsset(req: IncomingMessage, res: ServerResponse, url: URL) {
  const rel = decodeURIComponent(url.pathname.slice('/avatar-assets/'.length));
  // Reject absolute paths, any traversal segment, backslashes and NUL bytes before touching the filesystem.
  if (rel.includes('\0') || rel.includes('\\') || rel.startsWith('/') || rel.split('/').some(part => part === '..' || part === '.')) {
    return res.writeHead(403).end();
  }
  const lower = rel.toLowerCase();
  const ext = lower.slice(lower.lastIndexOf('.'));
  const type = avatarAssetTypes[ext];
  if (!type) return res.writeHead(404).end();
  const file = await readFile(new URL('../web/avatar-assets/' + rel, import.meta.url)).catch((err: NodeJS.ErrnoException) => {
    if (err.code !== 'ENOENT' && err.code !== 'ENOTDIR' && err.code !== 'EISDIR') throw err;
    return null;
  });
  if (!file) return res.writeHead(404).end();
  const total = file.length;
  const baseHeaders: Record<string, string> = {
    'Content-Type': type,
    'Accept-Ranges': 'bytes',
    'Cross-Origin-Resource-Policy': 'same-origin',
    'Cache-Control': 'no-store',
  };
  const rangeHeader = req.headers.range;
  if (rangeHeader && typeof rangeHeader === 'string') {
    const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
    if (!match || (!match[1] && !match[2])) {
      res.writeHead(416, { ...baseHeaders, 'Content-Range': `bytes */${total}` });
      return res.end();
    }
    let start: number;
    let end: number;
    if (!match[1]) {
      const suffix = Number(match[2]);
      if (!Number.isFinite(suffix) || suffix <= 0) {
        res.writeHead(416, { ...baseHeaders, 'Content-Range': `bytes */${total}` });
        return res.end();
      }
      start = Math.max(0, total - suffix);
      end = total - 1;
    } else {
      start = Number(match[1]);
      end = match[2] ? Math.min(Number(match[2]), total - 1) : total - 1;
    }
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= total || end < start) {
      res.writeHead(416, { ...baseHeaders, 'Content-Range': `bytes */${total}` });
      return res.end();
    }
    const slice = file.subarray(start, end + 1);
    res.writeHead(206, {
      ...baseHeaders,
      'Content-Range': `bytes ${start}-${end}/${total}`,
      'Content-Length': String(slice.length),
    });
    return req.method === 'HEAD' ? res.end() : res.end(slice);
  }
  res.writeHead(200, { ...baseHeaders, 'Content-Length': String(total) });
  return req.method === 'HEAD' ? res.end() : res.end(file);
}

/** Serve the digital-human test page bundle (web/video.*) when present. */
async function serveVideoFile(req: IncomingMessage, res: ServerResponse, pathname: string) {
  const name = pathname === '/video' ? 'video.html' : pathname.slice(1);
  const type = name.endsWith('.html') ? 'text/html; charset=utf-8'
    : name.endsWith('.css') ? 'text/css; charset=utf-8'
    : 'text/javascript; charset=utf-8';
  const file = await readFile(new URL('../web/' + name, import.meta.url)).catch((err: NodeJS.ErrnoException) => {
    if (err.code !== 'ENOENT' && err.code !== 'ENOTDIR') throw err;
    return null;
  });
  if (!file) return res.writeHead(404).end();
  res.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store', 'Cross-Origin-Resource-Policy': 'same-origin' });
  return res.end(file);
}

const server = createServer(async (req, res) => {
  const url = target(req.url);
  if (!url) return res.writeHead(400).end();
  try {
    if (url.pathname === '/healthz') return json(res, 200, { ok: true, sessions: sessions.size, max: MAX_SESSIONS });
    if (url.pathname === '/v1/trial/install' || url.pathname === '/v1/trial/install/status') return await installApi(req, res, url);
    if (url.pathname.startsWith('/v1/trial/')) return await trialApi(req, res, url);
    if (url.pathname.startsWith('/v1/')) return await api(req, res, url);
    if (req.method !== 'GET' && req.method !== 'HEAD') return res.writeHead(405, { Allow: 'GET, HEAD' }).end();
    if (url.pathname === '/video' || url.pathname === '/video.css' || url.pathname === '/video.js') {
      return await serveVideoFile(req, res, url.pathname);
    }
    if (url.pathname.startsWith('/avatar-assets/')) return await serveAvatarAsset(req, res, url);
    const image = /^\/img\/(?:[a-z0-9_-][a-z0-9_.-]*\/)*[a-z0-9_-][a-z0-9_.-]*\.(jpg|jpeg|png|webp|gif|avif|svg)$/i.exec(url.pathname);
    const type = image ? imageTypes[image[1].toLowerCase()] : assetTypes[url.pathname];
    if (type) {
      const file = await readFile(new URL('../web' + url.pathname, import.meta.url)).catch((err: NodeJS.ErrnoException) => {
        if (err.code !== 'ENOENT' && err.code !== 'ENOTDIR') throw err;
        return null;
      });
      if (!file) return res.writeHead(404).end();
      res.writeHead(200, { 'Content-Type': type, ...(image && { 'Cache-Control': 'max-age=86400' }) });
      return res.end(file);
    }
    if (url.pathname === '/demo' || url.pathname === '/demo/') {
      const [consoleHtml, desk] = await Promise.all(['index.html', 'desk.html'].map(name =>
        readFile(new URL('../web/' + name, import.meta.url), 'utf8')));
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
      const base = url.pathname.endsWith('/') ? '../' : './';
      return res.end(consoleHtml.replace('<title>Vivic Live</title>', `<base href="${base}"><title>Vivic 本地全双工交互台</title><link rel="stylesheet" href="desk.css">`)
        .replace('<body>', () => '<body class="desk">' + desk));
    }
    if (url.pathname === '/' || url.pathname === '/index.html') {
      const html = await readFile(new URL('../web/index.html', import.meta.url)).catch(() => null);
      if (!html) return res.writeHead(404).end();
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
      return res.end(html);
    }
    res.writeHead(404).end();
  } catch (err) {
    console.error('http handler error', err);
    if (!res.headersSent) apiError(res, 500, 'server_error', '服务器错误');
  }
});

const wss = new WebSocketServer({
  noServer: true,
  maxPayload: 1 << 20,
  perMessageDeflate: false,
  handleProtocols: protocols => (protocols.has('realtime') ? 'realtime' : false),
});

const avatarWss = new WebSocketServer({
  noServer: true,
  maxPayload: 4 * 1024 * 1024,
  perMessageDeflate: false,
});

function reject(socket: import('node:stream').Duplex, status: string, errorCode?: string) {
  const header = errorCode && /^[a-z0-9_]+$/.test(errorCode) ? `X-Vivic-Error-Code: ${errorCode}\r\n` : '';
  socket.end(`HTTP/1.1 ${status}\r\n${header}Content-Length: 0\r\n\r\n`);
}

server.on('upgrade', (req, socket, head) => {
  socket.on('error', () => socket.destroy());
  const url = target(req.url);
  if (!url) return reject(socket, '400 Bad Request');
  const token = bearer(req);
  if (token?.startsWith('vt_') && req.headers.origin !== undefined) return reject(socket, '403 Forbidden', 'forbidden_origin');
  if (!originOk(req.headers.origin, req.headers.host)) return reject(socket, '403 Forbidden');
  if (url.pathname === '/v1/avatar') {
    if (!avatarHub) return reject(socket, '404 Not Found', 'avatar_disabled');
    const sessionId = url.searchParams.get('session') ?? '';
    const avatarToken = url.searchParams.get('token') ?? '';
    if (!sessionId || !avatarToken || !avatarHub.consumeToken(sessionId, avatarToken)) {
      return reject(socket, '401 Unauthorized', 'invalid_avatar_token');
    }
    avatarWss.handleUpgrade(req, socket, head, ws => {
      const bridge = avatarHub.bridgeFor(sessionId);
      bridge.bindClient(ws);
      ws.on('close', () => bridge.unbindClient(ws));
      ws.on('error', () => ws.terminate());
    });
    return;
  }
  if (url.pathname !== '/v1/realtime') return reject(socket, '404 Not Found');
  if (!url.searchParams.get('model')) return reject(socket, '400 Bad Request');
  if (token?.startsWith('vt_')) {
    if (!installTrials) return reject(socket, '403 Forbidden', 'install_trial_disabled');
    const user = url.searchParams.get('user') || undefined;
    if (user && user.length > 128) return reject(socket, '400 Bad Request');
    let lease: ReturnType<InstallTrials['acquire']>;
    try { lease = installTrials.acquire(token, sessions.size >= MAX_SESSIONS); }
    catch (err) {
      console.error('trial admission failed', err);
      return reject(socket, '500 Internal Server Error');
    }
    if ('code' in lease) return reject(socket, lease.status, lease.code);
    const abandonUpgrade = () => {
      try { lease.release(); }
      catch (err) { console.error('trial settlement failed', err); }
    };
    socket.once('close', abandonUpgrade);
    try {
      wss.handleUpgrade(req, socket, head, ws => {
        lease.start();
        attach(ws, { id: lease.id, name: 'install trial' }, user, false, lease);
        socket.off('close', abandonUpgrade); // The attached session now owns final settlement.
      });
    } catch {
      socket.destroy();
    }
    return;
  }
  const protocols = String(req.headers['sec-websocket-protocol'] ?? '').split(',').map(s => s.trim());
  const trialToken = protocols.find(p => p.startsWith('bearer.trial.'))?.slice(7);
  if (trialToken) {
    // Website trial: single-use token, only from the official pages, short calls.
    if (!trialOrigins.has(String(req.headers.origin ?? ''))) return reject(socket, '401 Unauthorized');
    if (sessions.size >= MAX_SESSIONS) return reject(socket, '429 Too Many Requests'); // token stays valid
    if (!trials.redeem(trialToken)) return reject(socket, '401 Unauthorized');
    return wss.handleUpgrade(req, socket, head, ws => { trials.active++; attach(ws, { id: 'trial', name: 'website trial' }, undefined, true); });
  }
  let tenant: Tenant | null;
  try { tenant = tenantOf(token); }
  catch (err) {
    console.error('tenant lookup failed', err);
    return reject(socket, '500 Internal Server Error');
  }
  if (!tenant) return reject(socket, '401 Unauthorized');
  const user = url.searchParams.get('user') || undefined;
  if (user && user.length > 128) return reject(socket, '400 Bad Request');
  const model = (url.searchParams.get('model') || 'duplex-live-1').trim().toLowerCase();
  const defaultProfile = model === 'vivic-live-dive' ? 'dive' as const : 'standard' as const;
  if (sessions.size >= MAX_SESSIONS || [...sessions.values()].filter(t => t === tenant.id).length >= MAX_PER_TENANT) return reject(socket, '429 Too Many Requests');
  wss.handleUpgrade(req, socket, head, ws => attach(ws, tenant, user, false, undefined, defaultProfile));
});

function attach(ws: WebSocket, tenant: Tenant, user: string | undefined, trial = false, lease?: InstallLease, defaultProfile: 'standard' | 'dive' = 'standard') {
  // A client that stops reading must not make us buffer without bound.
  const slow = () => {
    if (ws.bufferedAmount < 2_000_000) return false;
    ws.close(1008, 'slow client');
    setTimeout(() => ws.terminate(), 1000).unref();
    return true;
  };
  const keyActive = !trial && !lease && !openDev ? () => store.keyActive(tenant.id, list(process.env.LIVE_API_KEYS)) : undefined;
  const session = new RealtimeSession(cfg, {
    sendJson: event => { if (ws.readyState === ws.OPEN && !slow()) ws.send(JSON.stringify(event)); },
    sendBinary: data => { if (ws.readyState === ws.OPEN && !slow()) ws.send(data, { binary: true }); },
    close: (code, reason) => {
      ws.close(code, reason);
      if (reason === 'key_disabled' && ws.readyState === ws.CLOSING) setTimeout(() => ws.terminate(), 500).unref();
    },
  }, { tenant: tenant.id, user, store: trial ? undefined : store,
    mode: lease ? 'install_trial' : trial ? 'website_trial' : 'full',
    defaultProfile,
    keyActive,
    avatarHub,
    allowSearch: lease?.search,
    settleUsage: lease && (cost => {
      try { return lease.release(cost); }
      catch (err) { console.error('trial settlement failed', err); ws.terminate(); }
    }),
    onMeter: lease && (() => {
      if (lease.costReached(session.inFlightCost())) closeInstall();
    }),
  });
  let closing = false;
  async function closeInstall(idle = false) {
    if (!lease || closing) return;
    closing = true;
    let code = idle ? 'idle' : 'trial_session_limit';
    try {
      const settled = session.close(code, Date.now() >= lease.deadline);
      code = (settled instanceof Promise ? await settled : settled) ?? code;
      if (code !== 'idle' && ws.readyState === ws.OPEN) ws.send(JSON.stringify({ action: 'session.closing', data: { code, reason: '本次语音试用通话已结束', reconnect: false } }));
    } catch (err) {
      console.error('trial close failed', err);
      ws.terminate();
    } finally {
      ws.close(1000, code);
      setTimeout(() => ws.terminate(), 1500).unref();
    }
  }
  sessions.set(session, tenant.id);
  const disconnected = Promise.withResolvers<void>();
  if (keyActive) {
    const group = keySessions.get(tenant.id) ?? new Map<RealtimeSession, Promise<void>>();
    group.set(session, disconnected.promise);
    keySessions.set(tenant.id, group);
  }
  const openedAt = Date.now();
  const checkpoint = lease && setInterval(() => {
    try {
      if (!closing && (lease.checkpoint(session.settledCost()) || lease.costReached(session.inFlightCost()))) closeInstall();
    } catch (err) {
      console.error('trial checkpoint failed', err);
      session.close();
      ws.terminate();
    }
  }, 15_000);
  function expire() {
    if (lease) {
      const left = lease.deadline - Date.now();
      if (left > 0) { maxTimer = setTimeout(expire, left); return; }
      return closeInstall();
    }
    ws.send(JSON.stringify({ action: 'session.closing', data: trial
      ? { code: 'trial_limit', reason: `体验时长 ${TRIAL_SECONDS % 60 ? TRIAL_SECONDS + " 秒" : TRIAL_SECONDS / 60 + " 分钟"}已到`, reconnect: false }
      : { code: 'max_duration', reason: '单场会话已达 1 小时上限', reconnect: false } }));
    ws.close(1000, trial ? 'trial limit' : 'max duration');
    if (trial) { session.close(); setTimeout(() => ws.terminate(), 1500).unref(); } // stop billing now, do not wait for the peer
  }
  let maxTimer = setTimeout(expire, lease ? lease.deadline - Date.now() : trial ? TRIAL_SECONDS * 1000 : 3_600_000);
  const idle = setTimeout(() => lease ? closeInstall(true) : ws.close(1000, 'idle'), lease ? 60_000 : 90_000);
  let budgetStart = Date.now(), budgetBytes = 0;
  ws.on('message', (data, isBinary) => {
    if (closing || ws.readyState !== ws.OPEN) return;
    idle.refresh();
    // Uplink faster than ~2x real time (16 kHz PCM16 = 32 kB/s) is abuse.
    budgetBytes += (data as Buffer).length;
    if (Date.now() - budgetStart > 5000) { budgetStart = Date.now(); budgetBytes = 0; }
    else if (budgetBytes > 400_000) { ws.close(1008, 'uplink rate exceeded'); return; }
    try {
      if (isBinary) session.onBinary(data as Buffer);
      else session.onText(data.toString());
    } catch (err) {
      console.error(`[${session.id}] handler error`, err);
    }
  });
  ws.on('close', () => {
    clearTimeout(maxTimer); clearTimeout(idle); clearInterval(checkpoint);
    sessions.delete(session);
    // Keep post-call memory work revocable without occupying a live connection slot.
    const release = () => {
      const group = keySessions.get(tenant.id);
      disconnected.resolve();
      group?.delete(session);
      if (group?.size === 0) keySessions.delete(tenant.id);
    };
    try {
      const settled = session.close();
      if (settled instanceof Promise) void settled.catch(err => console.error('session close failed', err)).finally(release);
      else release();
    } catch (err) { release(); console.error('session close failed', err); }
    if (trial) {
      trials.active = Math.max(0, trials.active - 1);
      try { trials.record(Math.min(Date.now() - openedAt, TRIAL_SECONDS * 1000)); } catch (err) { console.error('trial accounting failed', err); }
    }
  });
  ws.on('error', () => ws.terminate());
}

const keyPoll = setInterval(() => {
  for (const group of keySessions.values()) for (const session of group.keys()) session.checkAccess();
}, 2000);
keyPoll.unref();
server.on('close', () => clearInterval(keyPoll));

if (cfg.llm.probeModels) {
  try {
    const model = await probeLlmModel(cfg.llm);
    console.log(`[${cfg.llm.profile}] 已探测本地模型：${model} (${cfg.llm.baseUrl})`);
  } catch (err) {
    console.warn(`[${cfg.llm.profile}] 启动时探测 /v1/models 未成功（${(err as Error).message}），将在首次对话时重试`);
  }
}
if (cfg.tts.provider === 'local') {
  const ttsHealth = await probeLocalTtsHealth(cfg.tts.localUrl, cfg.llm.offline);
  if (ttsHealth) {
    console.log(`[local-tts] 已探测本地语音合成：${ttsHealth.model || ttsHealth.engine || 'local'}${ttsHealth.gpu ? ` @ ${ttsHealth.gpu}` : ''}`);
  }
}

const stopControl = serveKeyControl(cfg.dataDir, revokeTenant);
server.once('close', stopControl);
server.listen(cfg.port, cfg.host, () => {
  console.log(`duplex-live listening on http://${cfg.host}:${cfg.port}  (profile=${cfg.llm.profile}, asr=${cfg.asr.provider === 'volc' ? cfg.asr.resourceId : cfg.asr.provider}, tts=${cfg.tts.provider === 'volc' ? cfg.tts.resourceId : cfg.tts.provider}, llm=${cfg.llm.model || '(auto)'}@${cfg.llm.baseUrl}, search=${cfg.search.provider})`);
});
