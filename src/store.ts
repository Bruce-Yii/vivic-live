/**
 * Persistent state on SQLite (node:sqlite): tenant API keys, usage metering,
 * long-term user memory, and uploaded / generated files.
 * Each tenant (API key) only ever sees its own rows.
 */
import { EventEmitter } from 'node:events';
import { DatabaseSync } from 'node:sqlite';
import { createHash, randomBytes, randomUUID } from 'node:crypto';
import { mkdirSync, writeFileSync, readFileSync, rmSync, existsSync, linkSync } from 'node:fs';
import { join } from 'node:path';

export interface Tenant { id: string; name: string }
export interface FileRecord { id: string; tenant: string; filename: string; bytes: number; purpose: string; created_at: number; session_id: string | null }

const hash = (key: string) => createHash('sha256').update(key).digest('hex');
function envTenant(key: string): Tenant {
  if (!key.trim()) throw new Error('目标密钥为空');
  const keyHash = hash(key);
  return { id: 'env_' + keyHash.slice(0, 16), name: 'env:' + keyHash.slice(0, 8) };
}
type LegacyState = { mode: 'migrated'; to: string } | { mode: 'quarantined_multi_key' };
type MemoryResolution = 'merge' | 'keep-target' | 'use-legacy';

function mergeMemoryFacts(target: unknown, legacy: unknown) {
  const merged = new Set<string>();
  for (const raw of [target, legacy]) {
    const facts: unknown = JSON.parse(String(raw));
    if (!Array.isArray(facts)) throw new Error('记忆格式错误，无法合并');
    for (const fact of facts) {
      if (typeof fact === 'string' && fact.trim()) merged.add(fact.trim());
    }
  }
  return JSON.stringify([...merged].slice(0, 100));
}

const hasLegacyDefault = `EXISTS (SELECT 1 FROM files WHERE tenant = 'default')
  OR EXISTS (SELECT 1 FROM memories WHERE tenant = 'default')
  OR EXISTS (SELECT 1 FROM usage WHERE tenant = 'default')`;

export class Store extends EventEmitter<{ keyDisabled: [id: string] }> {
  readonly db: DatabaseSync;
  readonly dir: string;
  private readonly legacyBackupPath: string;

  private readonly activeKeyQuery: import('node:sqlite').StatementSync;

  constructor(dir: string) {
    super();
    this.dir = dir;
    this.legacyBackupPath = join(dir, 'duplex-live.pre-tenant-migration.db');
    mkdirSync(join(dir, 'files'), { recursive: true });
    this.db = new DatabaseSync(join(dir, 'duplex-live.db'));
    this.db.function('merge_memory_facts', { deterministic: true, directOnly: true }, mergeMemoryFacts);
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS api_keys (id TEXT PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, name TEXT NOT NULL, created_at INTEGER NOT NULL, disabled INTEGER NOT NULL DEFAULT 0);
      CREATE TABLE IF NOT EXISTS usage (session_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, model TEXT, started_at INTEGER, ended_at INTEGER, minutes REAL,
        asr_ms INTEGER, tts_chars INTEGER, llm_prompt INTEGER, llm_cached INTEGER, llm_completion INTEGER, search_calls INTEGER, cost_yuan REAL);
      CREATE TABLE IF NOT EXISTS memories (tenant TEXT NOT NULL, user TEXT NOT NULL, facts TEXT NOT NULL, updated_at INTEGER NOT NULL, PRIMARY KEY (tenant, user));
      CREATE TABLE IF NOT EXISTS files (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, filename TEXT NOT NULL, bytes INTEGER NOT NULL, purpose TEXT NOT NULL,
        created_at INTEGER NOT NULL, session_id TEXT);
      CREATE INDEX IF NOT EXISTS files_legacy_default ON files(tenant) WHERE tenant = 'default';
      CREATE INDEX IF NOT EXISTS usage_legacy_default ON usage(tenant) WHERE tenant = 'default';
    `);
    this.activeKeyQuery = this.db.prepare('SELECT 1 FROM api_keys WHERE id = ? AND disabled = 0');
  }

  // ---------------------------------------------------------------- tenants

  createKey(name: string) {
    const key = 'dl_' + randomBytes(24).toString('hex');
    const id = 'ten_' + randomUUID().replace(/-/g, '').slice(0, 16);
    this.db.prepare('INSERT INTO api_keys (id, key_hash, name, created_at) VALUES (?, ?, ?, ?)').run(id, hash(key), name, Date.now());
    return { id, key, name };
  }

  /** Environment keys derive a stable tenant from the same hash used for stored keys. */
  tenantFor(key: string | undefined, envKeys: string[]): Tenant | null {
    if (!key?.trim()) return null;
    if (envKeys.includes(key)) {
      if (!existsSync(this.legacyBackupPath) && this.hasLegacyRows()) {
        this.transaction(() => {
          if (this.hasLegacyRows()) this.backupLegacyDefault();
        });
      }
      return envTenant(key);
    }
    const row = this.db.prepare('SELECT id, name FROM api_keys WHERE key_hash = ? AND disabled = 0').get(hash(key)) as Tenant | undefined;
    return row ?? null;
  }

  private transaction<T>(work: () => T): T {
    this.db.exec('BEGIN IMMEDIATE');
    try {
      const result = work();
      this.db.exec('COMMIT');
      return result;
    } catch (err) {
      if (this.db.isTransaction) this.db.exec('ROLLBACK');
      throw err;
    }
  }

  private hasLegacyRows() {
    return !!this.db.prepare(`SELECT 1 WHERE ${hasLegacyDefault}`).get();
  }

  private legacyState(): LegacyState | undefined {
    const row = this.db.prepare("SELECT value FROM meta WHERE key = 'legacy_default_handled'").get();
    if (!row) return;
    const state = JSON.parse(String(row.value));
    if (state?.mode === 'quarantined_multi_key' || (state?.mode === 'migrated' && typeof state.to === 'string')) return state;
    throw new Error('无法识别旧租户迁移标记');
  }

  migrateLegacyDefault(previousEnvKeys: string[], currentEnvKeys: string[]): { mode: LegacyState['mode'] | 'unverified'; memoryConflicts: string[] } {
    const previous = [...new Set(previousEnvKeys.map(key => key.trim()).filter(Boolean))];
    return this.transaction(() => {
      const state = this.legacyState();
      if (state?.mode === 'quarantined_multi_key') return { mode: state.mode, memoryConflicts: [] };
      if (!previous.length) return { mode: 'unverified', memoryConflicts: [] };
      const single = previous.length === 1;
      const outcome: LegacyState = single ? { mode: 'migrated', to: envTenant(previous[0]).id } : { mode: 'quarantined_multi_key' };
      if (state?.mode === 'migrated') {
        if (outcome.mode !== 'migrated' || state.to !== outcome.to) {
          throw new Error('升级前密钥记录与已执行的迁移冲突。请先对原迁移目标执行 legacy rollback，再核实归属。');
        }
      } else {
        if (single && !currentEnvKeys.some(key => key.trim() === previous[0])) return { mode: 'unverified', memoryConflicts: [] };
        this.backupLegacyDefault();
        if (outcome.mode === 'migrated') this.moveTenantData('default', outcome.to);
        this.db.prepare("INSERT INTO meta (key, value) VALUES ('legacy_default_handled', ?)")
          .run(JSON.stringify({ ...outcome, at: Date.now() }));
      }
      const memoryConflicts = outcome.mode === 'migrated' ? this.db.prepare(`SELECT legacy.user FROM memories legacy
        JOIN memories target USING (user) WHERE legacy.tenant = 'default' AND target.tenant = ? ORDER BY legacy.user`)
        .all(outcome.to).map(row => String(row.user)) : [];
      return { mode: outcome.mode, memoryConflicts };
    });
  }

  rollbackLegacyDefault(targetKey: string, currentEnvKeys: string[]) {
    const current = new Set((currentEnvKeys ?? []).map(key => key.trim()).filter(Boolean));
    if (current.size !== 1 || !current.has(targetKey)) {
      throw new Error('回退旧版前必须先从 LIVE_API_KEYS 移除其他密钥，只保留原唯一密钥，否则旧版会让所有环境密钥共享访问回退数据。');
    }
    const tenant = envTenant(targetKey).id;
    this.transaction(() => {
      const state = this.legacyState();
      if (state?.mode === 'migrated' && state.to !== tenant) throw new Error('回退密钥与迁移目标不一致');
      this.moveTenantData(tenant, 'default');
      if (state?.mode === 'migrated') this.db.exec("DELETE FROM meta WHERE key = 'legacy_default_handled'");
    });
  }

  assignLegacyFile(fileId: string, targetKey: string) {
    const tenant = envTenant(targetKey).id;
    return this.transaction(() => {
      if (!this.getFile('default', fileId)) return false;
      this.backupLegacyDefault();
      return this.db.prepare("UPDATE files SET tenant = ? WHERE tenant = 'default' AND id = ?").run(tenant, fileId).changes > 0;
    });
  }

  assignLegacyMemory(user: string, targetKey: string, resolution?: MemoryResolution) {
    const tenant = envTenant(targetKey).id;
    return this.transaction(() => {
      if (!this.db.prepare("SELECT 1 FROM memories WHERE tenant = 'default' AND user = ?").get(user)) return false;
      if (resolution === undefined && this.db.prepare('SELECT 1 FROM memories WHERE tenant = ? AND user = ?').get(tenant, user)) {
        throw new Error('目标租户已有同名用户的记忆，两份记录均已保留。请选择 --merge、--keep-target 或 --use-legacy。');
      }
      this.backupLegacyDefault();
      this.moveMemories('default', tenant, resolution ?? 'merge', user);
      return true;
    });
  }

  private moveTenantData(from: string, to: string) {
    this.db.prepare('UPDATE files SET tenant = ? WHERE tenant = ?').run(to, from);
    this.db.prepare('UPDATE usage SET tenant = ? WHERE tenant = ?').run(to, from);
    if (to === 'default') this.moveMemories(from, to, 'latest');
    else this.db.prepare('UPDATE OR IGNORE memories SET tenant = ? WHERE tenant = ?').run(to, from);
  }

  private moveMemories(from: string, to: string, resolution: MemoryResolution | 'latest', user?: string) {
    const where = user === undefined ? 'tenant = ?' : 'tenant = ? AND user = ?';
    const args = user === undefined ? [from] : [from, user];
    const useSource = 'DO UPDATE SET facts = excluded.facts, updated_at = excluded.updated_at';
    const conflict = {
      'keep-target': 'DO NOTHING',
      'use-legacy': useSource,
      latest: useSource + ' WHERE COALESCE(excluded.updated_at, 0) >= COALESCE(memories.updated_at, 0)',
      merge: `DO UPDATE SET facts = merge_memory_facts(memories.facts, excluded.facts),
        updated_at = MAX(COALESCE(memories.updated_at, 0), COALESCE(excluded.updated_at, 0))`,
    }[resolution];
    this.db.prepare(`INSERT INTO memories (tenant, user, facts, updated_at)
      SELECT ?, user, facts, updated_at FROM memories WHERE ${where} ON CONFLICT (tenant, user) ${conflict}`).run(to, ...args);
    this.db.prepare('DELETE FROM memories WHERE ' + where).run(...args);
  }

  private backupLegacyDefault() {
    const backup = this.legacyBackupPath;
    if (existsSync(backup)) {
      const previous = new DatabaseSync(backup, { readOnly: true });
      try {
        const tables = previous.prepare("SELECT count(*) AS n FROM sqlite_schema WHERE type = 'table' AND name IN ('files','memories','usage')").get();
        if (tables?.n !== 3 || previous.prepare('PRAGMA quick_check').get()?.quick_check !== 'ok') {
          throw new Error('Existing tenant migration backup is incomplete');
        }
      } finally { previous.close(); }
      return;
    }

    // VACUUM INTO needs its own connection. The write lock keeps its snapshot current until commit.
    const temporary = backup + '.' + randomUUID() + '.tmp';
    writeFileSync(temporary, '', { flag: 'wx', mode: 0o600 });
    try {
      const reader = new DatabaseSync(join(this.dir, 'duplex-live.db'), { readOnly: true });
      try { reader.prepare('VACUUM INTO ?').run(temporary); }
      finally { reader.close(); }
      linkSync(temporary, backup); // Publish only a complete snapshot, without overwriting an existing one.
    } finally {
      rmSync(temporary, { force: true });
    }
  }

  listKeys() { return this.db.prepare('SELECT id, name, created_at, disabled FROM api_keys ORDER BY created_at').all(); }
  keyActive(id: string, envKeys: string[]) {
    if (id.startsWith('env_')) return envKeys.some(key => envTenant(key).id === id);
    return this.isKeyActive(id);
  }

  isKeyActive(id: string) {
    return !!this.activeKeyQuery.get(id);
  }

  disableKey(id: string) {
    const disabled = this.db.prepare('UPDATE api_keys SET disabled = 1 WHERE id = ?').run(id).changes > 0;
    if (disabled) this.emit('keyDisabled', id);
    return disabled;
  }

  // ---------------------------------------------------------------- usage

  recordUsage(row: { session_id: string; tenant: string; model: string; started_at: number; ended_at: number; minutes: number; asr_ms: number; tts_chars: number;
    llm_prompt: number; llm_cached: number; llm_completion: number; search_calls: number; cost_yuan: number | null }) {
    this.db.prepare(`INSERT OR REPLACE INTO usage VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)`).run(
      row.session_id, row.tenant, row.model, row.started_at, row.ended_at, row.minutes, row.asr_ms, row.tts_chars,
      row.llm_prompt, row.llm_cached, row.llm_completion, row.search_calls, row.cost_yuan);
  }

  usageSummary(tenant?: string) {
    const where = tenant ? 'WHERE tenant = ?' : '';
    const args = tenant ? [tenant] : [];
    return this.db.prepare(`SELECT tenant, COUNT(*) sessions, ROUND(SUM(minutes),2) minutes, SUM(search_calls) searches, CASE WHEN COUNT(cost_yuan) = COUNT(*) THEN ROUND(SUM(cost_yuan),4) END cost_yuan FROM usage ${where} GROUP BY tenant`).all(...args);
  }

  // ---------------------------------------------------------------- memory

  getMemory(tenant: string, user: string): string[] {
    const row = this.db.prepare('SELECT facts FROM memories WHERE tenant = ? AND user = ?').get(tenant, user) as { facts: string } | undefined;
    try { return row ? JSON.parse(row.facts) : []; } catch { return []; }
  }

  setMemory(tenant: string, user: string, facts: string[]) {
    this.db.prepare('INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?)').run(tenant, user, JSON.stringify(facts.slice(0, 100)), Date.now());
  }

  // ---------------------------------------------------------------- files

  private filePath(id: string) { return join(this.dir, 'files', id); }

  putFile(tenant: string, filename: string, data: Buffer, purpose: string, sessionId: string | null = null): FileRecord {
    const id = 'file_' + randomUUID().replace(/-/g, '').slice(0, 24);
    writeFileSync(this.filePath(id), data);
    const rec: FileRecord = { id, tenant, filename: filename.slice(0, 200), bytes: data.length, purpose, created_at: Date.now(), session_id: sessionId };
    this.db.prepare('INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?)').run(rec.id, rec.tenant, rec.filename, rec.bytes, rec.purpose, rec.created_at, rec.session_id);
    return rec;
  }

  getFile(tenant: string, id: string) {
    return (this.db.prepare('SELECT * FROM files WHERE id = ? AND tenant = ?').get(id, tenant) as FileRecord | undefined) ?? null;
  }

  readFile(tenant: string, id: string) {
    const rec = this.getFile(tenant, id);
    if (!rec || !existsSync(this.filePath(id))) return null;
    return { rec, data: readFileSync(this.filePath(id)) };
  }

  listFiles(tenant: string) {
    return this.db.prepare('SELECT * FROM files WHERE tenant = ? ORDER BY created_at DESC LIMIT 100').all(tenant) as unknown as FileRecord[];
  }

  deleteFile(tenant: string, id: string) {
    const ok = this.db.prepare('DELETE FROM files WHERE id = ? AND tenant = ?').run(id, tenant).changes > 0;
    if (ok) rmSync(this.filePath(id), { force: true });
    return ok;
  }
}
