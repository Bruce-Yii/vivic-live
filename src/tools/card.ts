/** Voice uses the answer-block inputs from plugins/space/lib/tools.js, with a smaller card budget. */
import { isIP } from 'node:net';

const blockTypes = ['text', 'sentence', 'stats', 'countdown', 'progress', 'stages', 'list', 'table', 'links'] as const;
const string = { type: 'string' };
const boolean = { type: 'boolean' };
const cells = { type: 'array', maxItems: 4, items: string };

export const cardParameters = {
  type: 'object', additionalProperties: false, required: ['title', 'blocks'],
  properties: {
    title: { type: 'string', minLength: 1, maxLength: 40 },
    icon: { type: 'string', maxLength: 32, description: '图标短名称' },
    blocks: {
      type: 'array', minItems: 1, maxItems: 4,
      items: {
        type: 'object', required: ['type'], additionalProperties: false,
        properties: {
          type: { type: 'string', enum: blockTypes }, title: string, text: { ...string, description: 'text 的正文' },
          runs: { type: 'array', minItems: 1, maxItems: 12, items: {
            type: 'object', required: ['text'], properties: { text: string, secondary: boolean }, additionalProperties: false,
          } },
          aside: { ...string, description: 'sentence 的小字备注' },
          id: { ...string, description: '清单块的稳定编号' }, ordered: boolean, empty: { ...string, description: '空清单的提示文字' },
          items: {
            type: 'array', maxItems: 12, items: { type: 'object' },
            description: 'stats 最多 3 项，填 label/value，可加 unit/suffix。countdown 最多 4 项，填 label/date，日期用 YYYY-MM-DD 或 YYYY-MM-DD HH:mm。progress 最多 6 项，填 label/value（0～100）。stages 最多 6 项，填 label/state（done/current/todo/blocked）。list 最多 12 项，填 title，可加 done、value、lines（副行文字数组）、day（YYYY-MM-DD）、url。links 最多 6 项（主动推荐场景建议精选 1～3 项），填 title/url，可加 note（简短说明）和 cta（最多 12 字按钮文案，如“立即查看”“打开页面”），网址用完整的公网 HTTP(S) 链接。',
          },
          columns: cells, rows: { type: 'array', maxItems: 12, items: { anyOf: [
            cells, { type: 'object', required: ['cells'], properties: { cells, tone: string }, additionalProperties: false },
          ] } },
        },
      },
    },
  },
};

type Reader = (value: unknown, path: string) => unknown;
type Fields = Record<string, Reader>;

function object(value: unknown, path: string) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${path} 应为对象`);
  return value as Record<string, unknown>;
}

// Read only named fields, including inside list items and table rows.
function fields(required: Fields, optional: Fields = {}) {
  return (value: unknown, path: string) => {
    const source = object(value, path);
    const result: Record<string, unknown> = {};
    for (const [key, read] of Object.entries(required)) result[key] = read(source[key], `${path}.${key}`);
    for (const [key, read] of Object.entries(optional)) {
      if (source[key] !== undefined) result[key] = read(source[key], `${path}.${key}`);
    }
    return result;
  };
}

function arrayOf<T>(read: (v: unknown, path: string) => T, max: number, min = 1) {
  return (value: unknown, path: string) => {
    if (!Array.isArray(value) || value.length < min || value.length > max) throw new Error(`${path} 需要 ${min}～${max} 项`);
    return value.map((v, i) => read(v, `${path}[${i}]`));
  };
}

function text(max: number, preserveSpaces = false) {
  return (value: unknown, path: string) => {
    const source = typeof value === 'string' ? value : '';
    const content = preserveSpaces ? source : source.trim();
    // Space limits block fields in UTF-16 units. Mark truncation (including numeric labels).
    const clipped = content.length > max;
    const part = clipped ? content.slice(0, max - 1).replace(/[\uD800-\uDBFF]$/u, '') : content;
    if (!part.trim()) throw new Error(`${path} 需要非空文字`);
    return clipped ? part + '…' : part;
  };
}

const flag: Reader = (v, path) => {
  if (typeof v !== 'boolean') throw new Error(`${path} 需要布尔值`);
  return v;
};
const choice = (...values: string[]): Reader => (v, path) => {
  if (typeof v !== 'string' || !values.includes(v)) throw new Error(`${path} 只支持 ${values.join('/')}`);
  return v;
};
const tone = choice('neutral', 'accent', 'green', 'orange', 'red', 'blue');
const id: Reader = (v, path) => {
  if (typeof v !== 'string' || !/^[A-Za-z0-9_-]{1,64}$/.test(v)) throw new Error(`${path} 需要 1～64 个字母、数字、下划线或短横线`);
  return v;
};
function isNonPublicIpv4(ip: string): boolean {
  const [a, b, c] = ip.split('.').map(Number);
  return a === 0 || a === 10 || a === 127
    || (a === 100 && b >= 64 && b <= 127)
    || (a === 169 && b === 254)
    || (a === 172 && b >= 16 && b <= 31)
    || (a === 192 && b === 0 && (c === 0 || c === 2))
    || (a === 192 && b === 168)
    || (a === 198 && (b === 18 || b === 19 || (b === 51 && c === 100)))
    || (a === 203 && b === 0 && c === 113)
    || a >= 224;
}

function parseIpv6Words(ip: string): number[] | null {
  if (ip.includes('%')) return null;
  let normalized = ip;
  const lastColon = normalized.lastIndexOf(':');
  if (lastColon >= 0 && normalized.slice(lastColon + 1).includes('.')) {
    const parts = normalized.slice(lastColon + 1).split('.');
    if (parts.length !== 4 || parts.some(p => !/^\d{1,3}$/.test(p) || Number(p) > 255)) return null;
    const [a, b, c, d] = parts.map(Number);
    normalized = `${normalized.slice(0, lastColon)}:${((a << 8) | b).toString(16)}:${((c << 8) | d).toString(16)}`;
  }
  const halves = normalized.split('::');
  if (halves.length > 2) return null;
  const parseSide = (s: string) => s ? s.split(':').map(g => /^[0-9a-f]{1,4}$/i.test(g) ? parseInt(g, 16) : NaN) : [];
  const left = parseSide(halves[0]);
  const right = halves.length === 2 ? parseSide(halves[1]) : [];
  if (left.some(Number.isNaN) || right.some(Number.isNaN)) return null;
  if (halves.length === 1) return left.length === 8 ? left : null;
  const fill = 8 - left.length - right.length;
  if (fill < 1) return null;
  return [...left, ...Array<number>(fill).fill(0), ...right];
}

function isNonPublicIpv6(ip: string): boolean {
  const w = parseIpv6Words(ip);
  if (!w) return true;
  if (w[0] === 0 && w[1] === 0 && w[2] === 0 && w[3] === 0 && w[4] === 0 && w[5] === 0xffff) {
    return isNonPublicIpv4(`${w[6] >> 8}.${w[6] & 255}.${w[7] >> 8}.${w[7] & 255}`);
  }
  // Only 2000::/3 is Global Unicast; everything outside (::/8, 100::/64, fc00::/7, fe80::/10, fec0::/10 site-local, ff00::/8, reserved) is non-public.
  if ((w[0] & 0xe000) !== 0x2000) return true;
  // 2001::/23 protocol assignments (Teredo 2001::/32, Benchmarking 2001:2::/48, ORCHID, etc.)
  if (w[0] === 0x2001 && w[1] < 0x0200) return true;
  // 2001:db8::/32 (RFC 3849) & 3fff::/20 (RFC 9637) documentation prefixes
  if (w[0] === 0x2001 && w[1] === 0x0db8) return true;
  if (w[0] === 0x3fff && (w[1] & 0xf000) === 0x0000) return true;
  // 2002::/16 6to4 (deprecated RFC 7526)
  if (w[0] === 0x2002) return true;
  return false;
}

function isNonPublicUrl(parsed: URL): boolean {
  if (parsed.username || parsed.password) return true;
  const rawHost = parsed.hostname.toLowerCase().replace(/\.$/, '');
  if (!rawHost) return true;
  if (rawHost.startsWith('[') && rawHost.endsWith(']')) {
    return isNonPublicIpv6(rawHost.slice(1, -1));
  }
  if (isIP(rawHost) === 4) return isNonPublicIpv4(rawHost);
  if (!rawHost.includes('.')) return true;
  return /(?:^|\.)(?:localhost|local|lan|internal|home\.arpa|localdomain|intranet)$/i.test(rawHost);
}

function parseHttpUrl(v: unknown): { clean: string; parsed: URL } | null {
  const clean = typeof v === 'string' ? v.trim() : '';
  if (!clean || clean.length > 500 || /[\s\u0000-\u001f\u007f]/u.test(clean) || !/^https?:\/\//i.test(clean)) return null;
  const parsed = URL.parse(clean);
  if (!parsed || !['http:', 'https:'].includes(parsed.protocol)) return null;
  return { clean, parsed };
}

/** Standard HTTP(S) check for personal list items (allows LAN/local device links, rejects javascript:/data:). */
const httpUrl: Reader = (v, path) => {
  const res = parseHttpUrl(v);
  if (!res) throw new Error(`${path} 需要 500 字以内的完整 HTTP(S) 网址`);
  return res.clean;
};

/** Strict public HTTP(S) check for links blocks (additionally rejects loopback, LAN, site-local/documentation IPv6, etc.). */
const publicUrl: Reader = (v, path) => {
  const res = parseHttpUrl(v);
  if (!res || isNonPublicUrl(res.parsed)) {
    throw new Error(`${path} 需要 500 字以内的完整公网 HTTP(S) 网址`);
  }
  return res.clean;
};
function date(allowTime: boolean): Reader {
  return (v, path) => {
    const match = typeof v === 'string' && /^(\d{4}-\d{2}-\d{2})(?: ([01]\d|2[0-3]):[0-5]\d)?$/.exec(v);
    const day = match ? Date.parse(match[1] + 'T00:00:00Z') : NaN;
    if (!match || (!allowTime && match[2]) || !Number.isFinite(day) || new Date(day).toISOString().slice(0, 10) !== match[1]) {
      throw new Error(`${path} 需要有效日期 YYYY-MM-DD${allowTime ? ' 或 YYYY-MM-DD HH:mm' : ''}`);
    }
    return v;
  };
}

const statValue: Reader = (v, path) => text(10)(typeof v === 'number' && Number.isFinite(v) ? String(v) : v, path);
const percent: Reader = (v, path) => {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 100) throw new Error(`${path} 需要 0～100 的数字`);
  return Math.round(v);
};
const heading = { title: text(24) };
const stat = fields({ label: text(12), value: statValue }, { unit: text(6), note: text(20), suffix: text(20), tone });
const stage = fields({ label: text(10), state: choice('done', 'current', 'todo', 'blocked') }, { date: date(true), note: text(30) });
const listItem = fields({ title: text(40) }, {
  id, done: flag, value: text(80), lines: arrayOf(text(120), 6, 0), day: date(false), url: httpUrl,
  note: text(80), tag: text(8), tone, date: date(true),
});

function uniqueIds(items: Record<string, unknown>[], path: string) {
  const ids = items.map(item => item.id).filter(id => id !== undefined);
  if (new Set(ids).size !== ids.length) throw new Error(`${path} 的 id 不能重复`);
}

function table(value: unknown, path: string) {
  const b = object(value, path);
  const columns = arrayOf(text(10), 4)(b.columns, path + '.columns');
  const rows = arrayOf((row, name) => {
    const r = Array.isArray(row) ? { cells: row } : object(row, name);
    const cells = arrayOf((v, key) => v === '' ? '' : text(24)(v, key), 4, 0)(r.cells, name + '.cells');
    return { ...fields({}, { tone })(r, name), cells: columns.map((_, i) => cells[i] ?? '') };
  }, 12)(b.rows, path + '.rows');
  return { columns, rows, ...fields({}, heading)(b, path) };
}

const blockReaders = {
  text: fields({ text: text(300) }),
  sentence: fields({ runs: arrayOf(fields({ text: text(240, true) }, { secondary: flag }), 12) }, { aside: text(120) }),
  stats: fields({ items: arrayOf(stat, 3) }),
  countdown: fields({ items: arrayOf(fields({ label: text(20), date: date(true) }, { note: text(30) }), 4) }, heading),
  progress: fields({ items: arrayOf(fields({ label: text(20), value: percent }, { tone, note: text(24) }), 6) }, heading),
  stages: fields({ items: arrayOf(stage, 6) }, heading),
  list: (value: unknown, path: string) => {
    const b = object(value, path);
    const items = arrayOf(listItem, 12, 0)(b.items, path + '.items');
    uniqueIds(items, path + '.items');
    const options = fields({}, { ...heading, id, ordered: flag, empty: text(80) })(b, path);
    if (options.ordered === false) delete options.ordered;
    return { ...options, items };
  },
  table,
  links: fields({ items: arrayOf(fields({ title: text(30), url: publicUrl }, { note: text(30), cta: text(12) }), 6) }, heading),
} satisfies Record<typeof blockTypes[number], Reader>;

export function readCard(args: Record<string, unknown>) {
  if (typeof args.title !== 'string' || !args.title.trim()) throw new Error('title 需要非空标题');
  const title = [...args.title.trim()].slice(0, 40).join('');
  const blocks = arrayOf((raw, path) => {
    const { type } = object(raw, path);
    if (typeof type !== 'string' || !Object.hasOwn(blockReaders, type)) throw new Error(`${path}.type 不支持，只能用 ${blockTypes.join('/')}`);
    return { type, ...blockReaders[type as keyof typeof blockReaders](raw, path) };
  }, 4)(args.blocks, 'blocks');
  uniqueIds(blocks, 'blocks');
  const card = { title, ...fields({}, { icon: text(32) })(args, 'card'), blocks };
  if (Buffer.byteLength(JSON.stringify(card)) > 6 * 1024) throw new Error('整张卡片超过 6 KB，请精简内容');
  return card;
}
