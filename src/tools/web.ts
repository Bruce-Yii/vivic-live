/**
 * Web search + page reading for the realtime model and the background agent.
 * Search providers: Bocha / Tavily when a key is configured, otherwise a keyless
 * Bing HTML fallback (fine for testing; use a paid API for commercial traffic).
 * Page fetching is SSRF-guarded: public http(s) only, every redirect re-checked.
 */
import { lookup } from 'node:dns/promises';
import { isIP } from 'node:net';

export interface SearchResult { title: string; url: string; snippet: string }

const UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36';

const decodeEntities = (s: string) => s
  .replace(/&nbsp;|&ensp;|&emsp;|&thinsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;|&#x27;/g, "'")
  .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n))).replace(/&#x([0-9a-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16)));
const stripTags = (s: string) => decodeEntities(s.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim();

function unwrapBing(href: string) {
  try {
    const u = new URL(decodeEntities(href));
    if (u.hostname.endsWith('bing.com') && u.pathname.startsWith('/ck/')) {
      const enc = u.searchParams.get('u');
      if (enc?.startsWith('a1')) return Buffer.from(enc.slice(2).replace(/-/g, '+').replace(/_/g, '/'), 'base64').toString('utf8');
    }
    return u.href;
  } catch { return href; }
}

async function bing(query: string, signal?: AbortSignal): Promise<SearchResult[]> {
  const r = await fetch(`https://cn.bing.com/search?q=${encodeURIComponent(query)}&ensearch=0`, {
    headers: { 'User-Agent': UA, 'Accept-Language': 'zh-CN,zh;q=0.9' }, signal: signal ?? AbortSignal.timeout(10_000),
  });
  const html = await r.text();
  const out: SearchResult[] = [];
  for (const block of html.split('<li class="b_algo"').slice(1)) {
    const a = block.match(/<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/);
    if (!a) continue;
    const snippet = block.match(/<p[^>]*>([\s\S]*?)<\/p>/)?.[1] ?? block.match(/class="b_lineclamp\d*"[^>]*>([\s\S]*?)<\/div>/)?.[1] ?? '';
    out.push({ title: stripTags(a[2]), url: unwrapBing(a[1]), snippet: stripTags(snippet).slice(0, 300) });
    if (out.length >= 8) break;
  }
  return out;
}

async function bocha(query: string, key: string, signal?: AbortSignal): Promise<SearchResult[]> {
  const r = await fetch('https://api.bochaai.com/v1/web-search', {
    method: 'POST', signal: signal ?? AbortSignal.timeout(10_000),
    headers: { Authorization: 'Bearer ' + key, 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, summary: true, count: 8 }),
  });
  if (!r.ok) throw new Error('search_http_' + r.status);
  const j: any = await r.json();
  return (j?.data?.webPages?.value ?? []).map((v: any) => ({ title: v.name, url: v.url, snippet: String(v.summary ?? v.snippet ?? '').slice(0, 300) }));
}

async function tavily(query: string, key: string, signal?: AbortSignal): Promise<SearchResult[]> {
  const r = await fetch('https://api.tavily.com/search', {
    method: 'POST', signal: signal ?? AbortSignal.timeout(10_000), headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ api_key: key, query, max_results: 8 }),
  });
  if (!r.ok) throw new Error('search_http_' + r.status);
  const j: any = await r.json();
  return (j?.results ?? []).map((v: any) => ({ title: v.title, url: v.url, snippet: String(v.content ?? '').slice(0, 300) }));
}

async function deepseek(query: string, key: string, signal?: AbortSignal): Promise<SearchResult[]> {
  const r = await fetch('https://api.deepseek.com/v1/tools/search', {
    method: 'POST', signal: signal ?? AbortSignal.timeout(10_000),
    headers: { Authorization: 'Bearer ' + key, 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: query.slice(0, 128), count: 8 }),
  });
  if (!r.ok) throw new Error('search_http_' + r.status);
  const j: any = await r.json();
  // summary (600-800 chars) is written for models; trim it to keep the voice context small.
  return (j?.results ?? []).map((v: any) => ({
    title: String(v.title ?? ''), url: String(v.url ?? ''),
    snippet: String(v.summary || v.snippet || '').replace(/\s+/g, ' ').slice(0, 400) + (v.date ? `（${String(v.date).slice(0, 10)}）` : ''),
  }));
}

export interface SearchConfig { provider: 'deepseek' | 'bing' | 'bocha' | 'tavily' | 'off'; key?: string }

export async function webSearch(cfg: SearchConfig, query: string, signal?: AbortSignal) {
  if (cfg.provider === 'off') return [];
  const q = query.trim().slice(0, 200);
  if (!q) return [];
  if (cfg.provider === 'deepseek' && cfg.key) return deepseek(q, cfg.key, signal);
  if (cfg.provider === 'bocha' && cfg.key) return bocha(q, cfg.key, signal);
  if (cfg.provider === 'tavily' && cfg.key) return tavily(q, cfg.key, signal);
  return bing(q, signal);
}

// ---------------------------------------------------------------- page fetch (SSRF-guarded)

function privateAddress(ip: string) {
  if (isIP(ip) === 4) {
    const [a, b] = ip.split('.').map(Number);
    return a === 10 || a === 127 || a === 0 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127) || a >= 224 || (a === 198 && (b === 18 || b === 19));
  }
  const v = ip.toLowerCase();
  return v === '::1' || v === '::' || v.startsWith('fc') || v.startsWith('fd') || v.startsWith('fe80') || v.startsWith('::ffff:127.') || v.startsWith('::ffff:10.') || v.startsWith('::ffff:192.168.');
}

async function assertPublic(url: URL) {
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error('only http(s) URLs are allowed');
  if (url.port && !['80', '443'].includes(url.port)) throw new Error('non-standard ports are not allowed');
  const host = url.hostname.replace(/^\[|\]$/g, '');
  const addrs = isIP(host) ? [{ address: host }] : await lookup(host, { all: true });
  // Clash/TUN fake-ip (198.18/15) means the real address is unknown: allow only for hostnames, never literal IPs.
  for (const { address } of addrs) {
    if (privateAddress(address) && !(address.startsWith('198.18.') || address.startsWith('198.19.')) ) throw new Error('private address');
    if (isIP(host) && privateAddress(address)) throw new Error('private address');
  }
  if (/^(localhost|.*\.local|.*\.internal)$/i.test(host)) throw new Error('private host');
}

export function htmlToText(html: string) {
  const title = stripTags(html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1] ?? '');
  const body = html
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<(script|style|noscript|svg|nav|footer|header|form)[^>]*>[\s\S]*?<\/\1>/gi, ' ')
    .replace(/<br\s*\/?>|<\/(p|div|li|h[1-6]|tr|section|article)>/gi, '\n')
    .replace(/<[^>]+>/g, ' ');
  const text = decodeEntities(body).split('\n').map(l => l.replace(/\s+/g, ' ').trim()).filter(l => l.length > 1).join('\n');
  return { title, text };
}

/** DeepSeek Fetch: the page is fetched on DeepSeek's side and returned as Markdown (no SSRF exposure here). */
async function deepseekFetch(rawUrl: string, key: string, signal?: AbortSignal, maxChars = 8000) {
  const url = new URL(rawUrl);
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password) throw new Error('only plain http(s) URLs are allowed');
  const r = await fetch('https://api.deepseek.com/v1/tools/fetch', {
    method: 'POST', signal: signal ?? AbortSignal.timeout(20_000),
    headers: { Authorization: 'Bearer ' + key, 'Content-Type': 'application/json' }, body: JSON.stringify({ url: url.href }),
  });
  if (!r.ok) throw new Error('fetch_http_' + r.status);
  const j: any = await r.json();
  return { url: url.href, title: String(j?.title ?? ''), text: String(j?.content ?? '').slice(0, maxChars) };
}

export async function fetchPage(rawUrl: string, signal?: AbortSignal, maxChars = 8000, deepseekKey?: string) {
  if (deepseekKey) {
    try { return await deepseekFetch(rawUrl, deepseekKey, signal, maxChars); } catch (err) { if (signal?.aborted) throw err; /* fall back to direct fetch */ }
  }
  let url = new URL(rawUrl);
  for (let hop = 0; hop < 4; hop++) {
    await assertPublic(url);
    const r = await fetch(url, { redirect: 'manual', headers: { 'User-Agent': UA, 'Accept-Language': 'zh-CN,zh;q=0.9' }, signal: signal ?? AbortSignal.timeout(12_000) });
    if (r.status >= 300 && r.status < 400 && r.headers.get('location')) { await r.body?.cancel(); url = new URL(r.headers.get('location')!, url); continue; }
    const type = r.headers.get('content-type') ?? '';
    if (!/text\/|html|json|xml/.test(type)) { await r.body?.cancel(); return { url: url.href, title: '', text: `（不支持的内容类型：${type}）` }; }
    const reader = r.body!.getReader();
    const chunks: Uint8Array[] = []; let size = 0;
    for (;;) { const { value, done } = await reader.read(); if (done) break; chunks.push(value); size += value.length; if (size > 2_000_000) { await reader.cancel(); break; } }
    const raw = Buffer.concat(chunks).toString('utf8');
    const { title, text } = /html/.test(type) ? htmlToText(raw) : { title: '', text: raw };
    return { url: url.href, title, text: text.slice(0, maxChars) };
  }
  throw new Error('too many redirects');
}
