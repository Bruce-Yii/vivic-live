import { publicRealtimeUrl } from './config.ts';
import { createHash, randomBytes } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';
import { day } from './trial.ts';

const DAY = 86_400_000;
const hash = (s: string) => createHash('sha256').update(s).digest('hex');
const defaults = {
  quotaMinutes: 15, validDays: 14, maxSessionSeconds: 300, maxCostYuan: 3, maxSearches: 15,
  issuesPerIpDay: 2, issuesPerIpMonth: 5, siteIssuesPerDay: 100, siteMinutes: 300,
  maxConcurrent: 3, hourlyConnects: 20,
};
type Limits = typeof defaults;
type Trial = { id: string; created_at: number; search_calls: number; redeemed: number; expires_at: number; quota_ms: number; used_ms: number; cost_yuan: number; disabled: number };
type Status = 'disabled' | 'expired' | 'exhausted' | 'active';
function limits(overrides: Partial<Limits>): Limits {
  const result = { ...defaults };
  for (const key of Object.keys(defaults) as (keyof Limits)[]) {
    const name = 'INSTALL_TRIAL_' + key.replace(/[A-Z]/g, c => '_' + c).toUpperCase();
    const raw = overrides[key] ?? process.env[name] ?? defaults[key];
    const n = Number(raw);
    const duration = ['quotaMinutes', 'validDays', 'maxSessionSeconds'].includes(key);
    const count = !duration && key !== 'siteMinutes' && key !== 'maxCostYuan';
    if (String(raw).trim() === '' || !Number.isFinite(n) || n < 0 || (duration && n === 0) || (count && !Number.isSafeInteger(n))) {
      throw new Error('invalid ' + name);
    }
    result[key] = n;
  }
  return result;
}

// Bound both request history and the lifetime of inactive entries.
class SlidingWindow {
  private hits = new Map<string, number[]>();
  private nextSweep = 0;
  recent(key: string, now: number, span: number) {
    if (now >= this.nextSweep) {
      for (const [k, times] of this.hits) if (times.at(-1)! <= now - span) this.hits.delete(k);
      this.nextSweep = now + span;
    }
    return (this.hits.get(key) ?? []).filter(t => t > now - span);
  }
  record(key: string, times: number[], now: number) { this.hits.set(key, [...times, now]); }
}

export interface InstallLease {
  id: string;
  sessionLimitMs: number;
  deadline: number;
  start(): void;
  search(): boolean;
  costReached(sessionCost: number): boolean;
  checkpoint(settledCost: number): string | undefined;
  release(settledCost?: number): string | undefined;
}

const denied = (status: number, code: string, message: string) => ({ status, body: { error: { code, message } } });
const refusal = (status: string, code: string) => ({ status, code });
const boundary = (now: number) => Math.floor((now + 8 * 3600_000) / DAY) * DAY - 8 * 3600_000;

export class InstallTrials {
  readonly realtimeUrl = publicRealtimeUrl();
  readonly db: DatabaseSync;
  readonly limits: Limits;
  private readonly now: () => number;
  private readonly leases = new Map<string, { start: number; reserved: number; posted: number }>();
  private readonly requests = new SlidingWindow();
  private readonly connects = new SlidingWindow();

  constructor(db: DatabaseSync, overrides: Partial<Limits> = {}, now = Date.now) {
    this.db = db;
    this.now = now;
    this.limits = limits(overrides);
    db.exec(`CREATE TABLE IF NOT EXISTS install_trials (
      id TEXT PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, issued_ip TEXT NOT NULL, install_id_hash TEXT UNIQUE,
      created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, quota_ms INTEGER NOT NULL,
      used_ms INTEGER NOT NULL DEFAULT 0, search_calls INTEGER NOT NULL DEFAULT 0,
      cost_yuan REAL NOT NULL DEFAULT 0, disabled INTEGER NOT NULL DEFAULT 0, redeemed INTEGER NOT NULL DEFAULT 0);
      CREATE INDEX IF NOT EXISTS install_trial_ip_time ON install_trials (issued_ip, created_at);
      CREATE TABLE IF NOT EXISTS install_trial_daily (
      day TEXT NOT NULL, subject TEXT NOT NULL, value INTEGER NOT NULL, PRIMARY KEY (day, subject));`);
    this.transaction(() => {
      if (db.prepare('PRAGMA table_info(install_trials)').all().some(column => column.name === 'redeemed')) return;
      db.exec('ALTER TABLE install_trials ADD COLUMN redeemed INTEGER NOT NULL DEFAULT 0');
      db.exec('UPDATE install_trials SET redeemed=1 WHERE used_ms>0 OR search_calls>0 OR cost_yuan>0');
      if (db.prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='usage'").get()) {
        db.exec('UPDATE install_trials SET redeemed=1 WHERE id IN (SELECT tenant FROM usage)');
      }
    });
  }

  private transaction<T>(fn: () => T) {
    this.db.exec('BEGIN IMMEDIATE');
    try { const result = fn(); this.db.exec('COMMIT'); return result; }
    catch (error) { this.db.exec('ROLLBACK'); throw error; }
  }

  allowRequest(ip: string) {
    const now = this.now();
    const times = this.requests.recent(ip, now, 60_000);
    if (times.length >= 5) return false;
    this.requests.record(ip, times, now);
    return true;
  }

  private count(now: number, subject: string) {
    return Number(this.db.prepare('SELECT value FROM install_trial_daily WHERE day=? AND subject=?').get(day(now), subject)?.value ?? 0);
  }
  private add(now: number, subject: string, value: number) {
    this.db.prepare(`INSERT INTO install_trial_daily VALUES (?,?,?)
      ON CONFLICT(day,subject) DO UPDATE SET value=value+excluded.value`).run(day(now), subject, value);
  }
  private siteLeft(now: number) {
    const midnight = boundary(now);
    let reserved = 0;
    for (const lease of this.leases.values()) {
      const end = Math.min(midnight + DAY, lease.start + lease.reserved);
      reserved += Math.max(0, end - Math.max(midnight, lease.start + lease.posted));
    }
    return Math.floor(this.limits.siteMinutes * 60_000) - this.count(now, 'site_ms') - reserved;
  }

  // Reserve a contiguous interval, stopping at the first day that cannot
  // cover its slice. Another call can already have reserved time tomorrow.
  private reservableMs(start: number, wanted: number) {
    let reserved = 0;
    while (reserved < wanted) {
      const at = start + reserved;
      const slice = Math.min(wanted - reserved, boundary(at) + DAY - at);
      const available = Math.max(0, this.siteLeft(at));
      reserved += Math.min(available, slice);
      if (available < slice) break;
    }
    return reserved;
  }

  private state(row: Trial, now: number): Status {
    if (row.disabled) return 'disabled';
    if (row.expires_at - now < 1000) return 'expired';
    if (row.quota_ms - row.used_ms < 1000 || row.cost_yuan >= this.limits.maxCostYuan) return 'exhausted';
    return 'active';
  }
  private describe(row: Trial, now: number) {
    const status = this.state(row, now);
    return { status, active: status === 'active', remaining_seconds: Math.max(0, Math.floor((row.quota_ms - row.used_ms) / 1000)),
      quota_seconds: row.quota_ms / 1000, used_seconds: row.used_ms / 1000, expires_at: row.expires_at,
      max_session_seconds: this.limits.maxSessionSeconds };
  }
  private lookup(key?: string) {
    if (!key || !/^vt_[0-9a-f]{48}$/.test(key)) return;
    return this.db.prepare('SELECT * FROM install_trials WHERE key_hash=?').get(hash(key)) as Trial | undefined;
  }
  status(key?: string) {
    const row = this.lookup(key);
    return row && this.describe(row, this.now());
  }
  private issued(key: string, quota: number, created: number, expires: number) {
    return { status: 200, body: { api_key: key, quota_minutes: quota / 60_000, quota_seconds: quota / 1000,
      valid_days: (expires - created) / DAY, expires_at: expires, max_session_seconds: this.limits.maxSessionSeconds,
      url: this.realtimeUrl } } as const;
  }

  issue(ip: string, installId?: string) {
    const l = this.limits;
    return this.transaction(() => {
      const now = this.now();
      const installHash = installId ? hash(installId) : null;
      const previous = installHash && this.db.prepare('SELECT * FROM install_trials WHERE install_id_hash=?').get(installHash) as Trial | undefined;
      if (previous) {
        const { status, expires_at, remaining_seconds } = this.describe(previous, now);
        if (status === 'active' && !previous.redeemed && !this.leases.has(previous.id) &&
            previous.used_ms === 0 && previous.search_calls === 0 && previous.cost_yuan === 0) {
          const key = 'vt_' + randomBytes(24).toString('hex');
          this.db.prepare('UPDATE install_trials SET key_hash=? WHERE id=?').run(hash(key), previous.id);
          return this.issued(key, previous.quota_ms, previous.created_at, expires_at);
        }
        return { status: 409, body: { error: { code: 'already_issued', message: '该设备已领取过免费语音试用' }, status, expires_at, remaining_seconds } };
      }
      if (this.siteLeft(now) < 60_000 || this.count(now, 'site_issues') >= l.siteIssuesPerDay) {
        return denied(429, 'site_quota_exhausted', '今天的免费语音试用名额已领完');
      }
      const monthly = this.db.prepare('SELECT count(*) AS n FROM install_trials WHERE issued_ip=? AND created_at>?').get(ip, now - 30 * DAY)!;
      if (this.count(now, 'ip_issues:' + ip) >= l.issuesPerIpDay || Number(monthly.n) >= l.issuesPerIpMonth) {
        return denied(429, 'ip_quota_exhausted', '当前网络领取次数已达上限');
      }
      const api_key = 'vt_' + randomBytes(24).toString('hex');
      const expires_at = now + Math.floor(l.validDays * DAY);
      const quota = Math.floor(l.quotaMinutes * 60_000);
      this.db.prepare(`INSERT INTO install_trials (id,key_hash,issued_ip,install_id_hash,created_at,expires_at,quota_ms)
        VALUES (?,?,?,?,?,?,?)`).run('itr_' + randomBytes(8).toString('hex'), hash(api_key), ip, installHash, now, expires_at, quota);
      this.add(now, 'site_issues', 1);
      this.add(now, 'ip_issues:' + ip, 1);
      return this.issued(api_key, quota, now, expires_at);
    });
  }

  acquire(key: string, serverFull: boolean): InstallLease | { status: string; code: string } {
    const row = this.lookup(key);
    const start = this.now();
    const state = row && this.state(row, start);
    if (!row || state === 'disabled') return refusal('401 Unauthorized', 'trial_invalid');
    if (state === 'expired' || state === 'exhausted') return refusal('402 Payment Required', 'trial_' + state);
    const lifetime = row.expires_at - start;
    const quota = row.quota_ms - row.used_ms;
    const id = row.id;
    if (this.leases.has(id)) return refusal('429 Too Many Requests', 'trial_concurrent_limit');
    const times = this.connects.recent(id, start, 3600_000);
    if (times.length >= this.limits.hourlyConnects) return refusal('429 Too Many Requests', 'trial_rate_limited');
    const requested = Math.max(1000, Math.min(quota, Math.floor(this.limits.maxSessionSeconds * 1000), lifetime));
    // Include the short-call billing floor and one extra millisecond to tell
    // a site cutoff apart from a coincident session deadline.
    const site = this.reservableMs(start, Math.min(quota, Math.max(3000, requested)) + 1);
    if (site < 1000) return refusal('429 Too Many Requests', 'trial_site_exhausted');
    if (serverFull || this.leases.size >= this.limits.maxConcurrent) return refusal('429 Too Many Requests', 'trial_busy');
    const sessionLimitMs = Math.min(requested, site);
    // Mark at admission, before the WebSocket upgrade. A retry that raced
    // this lookup may already have replaced the hash on another connection.
    if (!row.redeemed && !this.db.prepare('UPDATE install_trials SET redeemed=1 WHERE id=? AND key_hash=? AND disabled=0')
      .run(id, hash(key)).changes) return refusal('401 Unauthorized', 'trial_invalid');
    const reservation = { start, reserved: Math.min(site, quota, Math.max(3000, sessionLimitMs)), posted: 0 };
    this.leases.set(id, reservation);
    let started = false, released = false, postedMs = 0, postedCost = 0;
    // The voucher minimum can exceed today's last available site milliseconds.
    // Daily accounting never charges beyond the site's reservation.
    const checkpoint = (settledCost: number, final = false) => {
      if (released || !started) return;
      const now = this.now();
      const ms = Math.min(quota, Math.max(final ? 3000 : 0, postedMs, Math.min(now - start, sessionLimitMs)));
      const siteMs = Math.min(ms, reservation.reserved);
      const latest = this.transaction(() => {
        this.db.prepare('UPDATE install_trials SET used_ms=used_ms+?, cost_yuan=MAX(0,cost_yuan+?) WHERE id=?')
          .run(ms - postedMs, settledCost - postedCost, id);
        for (let t = start + reservation.posted; t < start + siteMs;) {
          const end = Math.min(start + siteMs, boundary(t) + DAY);
          this.add(t, 'site_ms', end - t);
          t = end;
        }
        return this.db.prepare('SELECT * FROM install_trials WHERE id=?').get(id) as Trial;
      });
      postedMs = ms;
      reservation.posted = siteMs;
      postedCost = settledCost;
      const state = this.state(latest, now);
      if (state !== 'active') return state === 'disabled' ? 'trial_invalid' : 'trial_' + state;
      if (now - start >= sessionLimitMs) return site === sessionLimitMs ? 'trial_site_exhausted' : 'trial_session_limit';
    };
    return {
      id, sessionLimitMs, deadline: start + sessionLimitMs,
      start: () => {
        if (released || started) return;
        started = true;
        this.connects.record(id, times, start);
      },
      search: () => started && !released && !!this.db.prepare(`UPDATE install_trials SET search_calls=search_calls+1
        WHERE id=? AND disabled=0 AND search_calls<?`).run(id, this.limits.maxSearches).changes,
      costReached: cost => row.cost_yuan + cost >= this.limits.maxCostYuan,
      checkpoint,
      release: (settledCost = postedCost) => {
        if (released) return;
        try { return checkpoint(settledCost, true); }
        finally { released = true; this.leases.delete(id); }
      },
    };
  }

  list() { return this.db.prepare('SELECT id,issued_ip,created_at,expires_at,quota_ms,used_ms,search_calls,cost_yuan,disabled FROM install_trials ORDER BY created_at DESC').all(); }
  stats() { return this.db.prepare("SELECT day,subject,value FROM install_trial_daily WHERE subject IN ('site_issues','site_ms') ORDER BY day DESC,subject").all(); }
  disable(id: string) { return !!this.db.prepare('UPDATE install_trials SET disabled=1 WHERE id=?').run(id).changes; }
}
