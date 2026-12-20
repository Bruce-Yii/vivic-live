/**
 * Website voice trial: short-lived, single-use tokens issued only to the official
 * website pages, with server-enforced limits (see docs/website-trial.md).
 *   - each trial call lasts at most TRIAL_SECONDS
 *   - optional per-person cap (IP and browser cookie, counted separately); 0 = no cap (default)
 *   - the whole site gets SITE_MINUTES of trial audio per day
 * Days are Beijing calendar days. Counters live in SQLite so restarts do not reset them.
 */
import { randomBytes } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';

export const TRIAL_SECONDS = Number(process.env.TRIAL_SECONDS || 180);
export const PER_PERSON = Number(process.env.TRIAL_PER_PERSON || 0); // 0 = unlimited
export const SITE_MINUTES = Number(process.env.TRIAL_SITE_MINUTES || 300);
export const MAX_CONCURRENT = Number(process.env.TRIAL_MAX_CONCURRENT || 4);
const TOKEN_TTL_MS = 60_000;
if (!Number.isFinite(PER_PERSON) || PER_PERSON < 0) { console.error('invalid TRIAL_PER_PERSON'); process.exit(1); }
for (const [k, v] of Object.entries({ TRIAL_SECONDS, TRIAL_SITE_MINUTES: SITE_MINUTES, TRIAL_MAX_CONCURRENT: MAX_CONCURRENT })) {
  if (!Number.isFinite(v) || v <= 0) { console.error(`invalid ${k}`); process.exit(1); }
}

export const day = (t = Date.now()) => new Date(t + 8 * 3600_000).toISOString().slice(0, 10);

export type TrialDenied = { status: number; code: string; message: string };

export class Trials {
  private readonly db: DatabaseSync;
  private tokens = new Map<string, { ip: string; cookie: string; exp: number }>();
  active = 0;

  constructor(db: DatabaseSync) {
    this.db = db;
    db.exec(`CREATE TABLE IF NOT EXISTS trial_counts (day TEXT NOT NULL, subject TEXT NOT NULL, n INTEGER NOT NULL, PRIMARY KEY (day, subject));
             CREATE TABLE IF NOT EXISTS trial_site (day TEXT PRIMARY KEY, ms INTEGER NOT NULL);`);
  }

  private count(subject: string) {
    return (this.db.prepare('SELECT n FROM trial_counts WHERE day = ? AND subject = ?').get(day(), subject) as { n: number } | undefined)?.n ?? 0;
  }
  private siteMs() { return (this.db.prepare('SELECT ms FROM trial_site WHERE day = ?').get(day()) as { ms: number } | undefined)?.ms ?? 0; }

  /** Site minutes already used plus a full allowance for every call still running or about to start. */
  private siteCommittedMs() { return this.siteMs() + (this.active + this.tokens.size) * TRIAL_SECONDS * 1000; }

  private prune() { const now = Date.now(); for (const [k, v] of this.tokens) if (v.exp < now) this.tokens.delete(k); }

  status(ip: string, cookie: string) {
    this.prune();
    const used = Math.max(this.count('ip:' + ip), cookie ? this.count('c:' + cookie) : 0);
    return {
      remaining_today: PER_PERSON ? Math.max(0, PER_PERSON - used) : null,
      site_minutes_left: Math.max(0, Math.floor((SITE_MINUTES * 60_000 - this.siteCommittedMs()) / 60_000)),
      max_seconds: TRIAL_SECONDS,
    };
  }

  issue(ip: string, cookie: string): { token: string; remaining_today: number | null } | TrialDenied {
    const now = Date.now();
    for (const [k, v] of this.tokens) if (v.exp < now) this.tokens.delete(k);
    if (this.siteCommittedMs() + TRIAL_SECONDS * 1000 > SITE_MINUTES * 60_000) return { status: 429, code: 'site_quota_exhausted', message: '今天的体验名额满了' };
    const used = Math.max(this.count('ip:' + ip), this.count('c:' + cookie));
    if (PER_PERSON && used >= PER_PERSON) return { status: 429, code: 'daily_limit', message: `每人每天可体验 ${PER_PERSON} 次，明天再来吧` };
    if (this.active + this.tokens.size >= MAX_CONCURRENT) return { status: 429, code: 'busy', message: '体验的人有点多，请稍后再试' };
    const bump = this.db.prepare('INSERT INTO trial_counts (day, subject, n) VALUES (?, ?, 1) ON CONFLICT(day, subject) DO UPDATE SET n = n + 1');
    bump.run(day(), 'ip:' + ip); bump.run(day(), 'c:' + cookie);
    const token = 'trial.' + randomBytes(18).toString('base64url');
    this.tokens.set(token, { ip, cookie, exp: now + TOKEN_TTL_MS });
    return { token, remaining_today: PER_PERSON ? PER_PERSON - used - 1 : null };
  }

  /** Single use: the token is gone after the first upgrade attempt. */
  redeem(token: string | undefined) {
    if (!token?.startsWith('trial.')) return false;
    const t = this.tokens.get(token);
    this.tokens.delete(token);
    return !!t && t.exp >= Date.now();
  }

  record(ms: number) {
    this.db.prepare('INSERT INTO trial_site (day, ms) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET ms = ms + excluded.ms').run(day(), Math.round(ms));
  }
}
