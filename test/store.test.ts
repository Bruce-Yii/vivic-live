import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Store } from '../src/store.ts';

function testStore(t: TestContext) {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-store-'));
  const store = new Store(dir);
  t.after(() => {
    store.db.close();
    rmSync(dir, { recursive: true, force: true });
  });
  return store;
}

test('environment keys resolve to stable tenants with isolated files, memory and usage', t => {
  const store = testStore(t);
  const keys = ['test-key-a', 'test-key-b'];
  const tenants = keys.map(key => {
    const tenant = store.tenantFor(key, keys);
    assert.ok(tenant);
    assert.match(tenant.id, /^env_[0-9a-f]{16}$/);
    assert.match(tenant.name, /^env:[0-9a-f]{8}$/);
    assert.deepEqual(store.tenantFor(key, [key]), tenant);
    return tenant.id;
  });
  assert.notEqual(tenants[0], tenants[1]);
  assert.equal(store.tenantFor(undefined, keys), null);
  assert.equal(store.tenantFor('unknown', keys), null);

  const files = tenants.map((tenant, i) => {
    store.setMemory(tenant, 'same-user', [`fact ${i}`]);
    store.recordUsage({ tenant, session_id: `session-${i}`, model: 'test', started_at: 0, ended_at: 60_000, minutes: 1,
      asr_ms: 0, tts_chars: 0, llm_prompt: 0, llm_cached: 0, llm_completion: 0, search_calls: 0, cost_yuan: i + 1 });
    return ['user_data', 'agent_output'].map(purpose =>
      store.putFile(tenant, 'notes.txt', Buffer.from(`content ${i}`), purpose));
  });
  for (const [i, tenant] of tenants.entries()) {
    assert.deepEqual(store.getMemory(tenant, 'same-user'), [`fact ${i}`]);
    assert.deepEqual(store.usageSummary(tenant).map(r => [r.tenant, r.sessions, r.cost_yuan]), [[tenant, 1, i + 1]]);
    assert.deepEqual(store.listFiles(tenant).map(f => f.id).sort(), files[i].map(f => f.id).sort());
    for (const f of files[i]) assert.equal(store.readFile(tenant, f.id)?.data.toString(), `content ${i}`);
    for (const f of files[1 - i]) {
      assert.equal(store.getFile(tenant, f.id), null);
      assert.equal(store.readFile(tenant, f.id), null);
      assert.equal(store.deleteFile(tenant, f.id), false);
    }
  }
});

const backupName = 'duplex-live.pre-tenant-migration.db';
const markerSql = "SELECT value FROM meta WHERE key = 'legacy_default_handled'";

function seedLegacy(store: Store) {
  const file = store.putFile('default', 'old.txt', Buffer.from('legacy file content'), 'user_data');
  store.setMemory('default', 'user', ['legacy memory']);
  store.recordUsage({ tenant: 'default', session_id: 'old-session', model: 'test', started_at: 0, ended_at: 60_000, minutes: 1,
    asr_ms: 0, tts_chars: 0, llm_prompt: 0, llm_cached: 0, llm_completion: 0, search_calls: 1, cost_yuan: 2 });
  return file.id;
}

function checkBackup(store: Store, fileId: string) {
  const backup = new DatabaseSync(join(store.dir, backupName), { readOnly: true });
  try {
    assert.equal(backup.prepare('PRAGMA quick_check').get()?.quick_check, 'ok');
    assert.equal(backup.prepare('SELECT tenant FROM files WHERE id = ?').get(fileId)?.tenant, 'default');
    assert.equal(backup.prepare("SELECT facts FROM memories WHERE tenant = 'default' AND user = 'user'").get()?.facts, '["legacy memory"]');
    assert.equal(backup.prepare("SELECT tenant FROM usage WHERE session_id = 'old-session'").get()?.tenant, 'default');
    assert.equal(backup.prepare(markerSql).get(), undefined);
  } finally { backup.close(); }
}

test('an upgraded single environment key retains legacy file IDs, memory and usage and keeps a backup', t => {
  const original = testStore(t);
  const key = 'single-upgrade-key';
  const tenant = original.tenantFor(key, [key])!.id;
  const file = seedLegacy(original);
  original.setMemory('default', 'conflict', ['现住上海']);
  original.setMemory(tenant, 'conflict', ['现住杭州']);
  original.setMemory('default', 'second-conflict', ['old fact']);
  original.setMemory(tenant, 'second-conflict', []);
  const conflictingRows = original.db.prepare("SELECT * FROM memories WHERE user IN ('conflict', 'second-conflict') ORDER BY user, tenant");
  const before = conflictingRows.all();
  original.db.exec('DROP TABLE IF EXISTS meta'); // Reopen with the legacy schema and committed data in the WAL.
  const store = new Store(original.dir);
  try {
    const keys = ['', key, '   ', key];
    assert.equal(store.tenantFor('unknown', keys), null);
    const issued = store.createKey('separate tenant');
    assert.equal(store.tenantFor(issued.key, keys)?.id, issued.id);
    assert.equal(existsSync(join(store.dir, backupName)), false);
    assert.equal(store.db.prepare(markerSql).get(), undefined);

    assert.equal(store.tenantFor(key, keys)?.id, tenant);
    assert.equal(store.getFile(tenant, file), null);
    checkBackup(store, file);
    const result = store.migrateLegacyDefault(keys, [key, 'another-active-key']);
    assert.deepEqual(result, { mode: 'migrated', memoryConflicts: ['conflict', 'second-conflict'] });
    assert.equal(store.readFile(tenant, file)?.data.toString(), 'legacy file content');
    assert.deepEqual(store.getMemory(tenant, 'user'), ['legacy memory']);
    assert.deepEqual(conflictingRows.all(), before);
    assert.deepEqual(store.usageSummary(tenant).map(r => [r.sessions, r.cost_yuan]), [[1, 2]]);
    assert.deepEqual(store.listFiles('default'), []);
    assert.deepEqual(store.usageSummary('default'), []);
    assert.equal(store.db.prepare("SELECT 1 FROM memories WHERE tenant = 'default' AND user = 'user'").get(), undefined);
    checkBackup(store, file);
    const marker = String(store.db.prepare(markerSql).get()?.value);
    const { at, ...ownership } = JSON.parse(marker);
    assert.equal(typeof at, 'number');
    assert.deepEqual(ownership, { mode: 'migrated', to: tenant });
    assert.deepEqual(store.migrateLegacyDefault(keys, [key]), result);
    assert.equal(store.assignLegacyMemory('conflict', key, 'keep-target'), true);
    assert.deepEqual(store.getMemory(tenant, 'conflict'), ['现住杭州']);
    assert.deepEqual(store.migrateLegacyDefault(keys, [key]).memoryConflicts, ['second-conflict']);

    store.setMemory('default', 'later', ['new local data']);
    assert.notEqual(original.tenantFor('another-key', ['another-key'])?.id, tenant);
    assert.deepEqual(original.getMemory('default', 'later'), ['new local data']);
    assert.equal(original.db.prepare(markerSql).get()?.value, marker);
  } finally { store.db.close(); }
});

test('retiring one of two historical keys never gives the survivor access to shared legacy data', t => {
  const store = testStore(t);
  const file = seedLegacy(store);
  const survivor = 'second-key';
  const keys = [survivor];
  const tenant = store.tenantFor(survivor, keys)!.id;
  assert.equal(store.readFile(tenant, file), null);
  assert.deepEqual(store.getMemory(tenant, 'user'), []);
  assert.deepEqual(store.usageSummary(tenant), []);
  assert.equal(store.db.prepare(markerSql).get(), undefined);
  checkBackup(store, file);
  store.migrateLegacyDefault(['first-key', '', survivor, 'first-key'], keys);
  const marker = String(store.db.prepare(markerSql).get()?.value);
  const { at, ...ownership } = JSON.parse(marker);
  assert.equal(typeof at, 'number');
  assert.deepEqual(ownership, { mode: 'quarantined_multi_key' });
  checkBackup(store, file);
  const reopened = new Store(store.dir);
  try {
    reopened.migrateLegacyDefault([survivor], keys);
    assert.equal(reopened.getFile(tenant, file), null);
    assert.equal(reopened.readFile('default', file)?.data.toString(), 'legacy file content');
    assert.deepEqual(reopened.getMemory('default', 'user'), ['legacy memory']);
    assert.equal(reopened.usageSummary('default')[0]?.cost_yuan, 2);
    assert.equal(reopened.db.prepare(markerSql).get()?.value, marker);
    const confirmed = reopened.putFile('default', 'confirmed.txt', Buffer.from('belongs to survivor'), 'user_data');
    assert.equal(reopened.assignLegacyFile(confirmed.id, survivor), true);
    assert.equal(reopened.assignLegacyMemory('user', survivor), true);
    assert.equal(reopened.readFile(tenant, confirmed.id)?.data.toString(), 'belongs to survivor');
    assert.deepEqual(reopened.getMemory(tenant, 'user'), ['legacy memory']);
    assert.equal(reopened.getFile('default', confirmed.id), null);
    assert.deepEqual(reopened.getMemory('default', 'user'), []);
    assert.equal(reopened.getFile(tenant, file), null);
    assert.deepEqual(reopened.usageSummary(tenant), []);
    assert.equal(reopened.assignLegacyFile(confirmed.id, 'first-key'), false);
    assert.equal(reopened.assignLegacyMemory('user', 'first-key'), false);
    assert.equal(reopened.db.prepare(markerSql).get()?.value, marker);
  } finally { reopened.db.close(); }
});

test('a failed migration rolls back all tables and retries with the original backup', t => {
  const store = testStore(t);
  const file = seedLegacy(store);
  store.db.exec(`CREATE TRIGGER fail_marker BEFORE INSERT ON meta
    BEGIN SELECT RAISE(ABORT, 'test marker failure'); END`);
  assert.throws(() => store.migrateLegacyDefault(['key'], ['key']), /test marker failure/);
  assert.ok(store.getFile('default', file));
  assert.deepEqual(store.getMemory('default', 'user'), ['legacy memory']);
  assert.equal(store.usageSummary('default')[0]?.cost_yuan, 2);
  assert.equal(store.db.prepare(markerSql).get(), undefined);
  checkBackup(store, file);
  const path = join(store.dir, backupName);
  const original = readFileSync(path);
  store.db.exec('DROP TRIGGER fail_marker');
  store.migrateLegacyDefault(['key'], ['key']);
  const tenant = store.tenantFor('key', ['key'])!.id;
  assert.ok(store.getFile(tenant, file));
  assert.deepEqual(readFileSync(path), original);
});

test('legacy rows in any one table trigger only a runtime backup until ownership is verified', t => {
  const tables = ['files', 'memories', 'usage'];
  for (const onlyTable of tables) {
    const store = testStore(t);
    const tenant = store.tenantFor('key', ['key'])!.id;
    assert.equal(store.db.prepare(markerSql).get(), undefined);
    assert.equal(existsSync(join(store.dir, backupName)), false);
    seedLegacy(store);
    for (const table of tables) if (table !== onlyTable) store.db.exec('DELETE FROM ' + table);
    store.tenantFor('key', ['key']);
    assert.equal(store.db.prepare('SELECT tenant FROM ' + onlyTable).get()?.tenant, 'default');
    assert.equal(existsSync(join(store.dir, backupName)), true);
    store.migrateLegacyDefault(['key'], ['key']);
    assert.equal(store.db.prepare('SELECT tenant FROM ' + onlyTable).get()?.tenant, tenant);
    assert.equal(existsSync(join(store.dir, backupName)), true);
  }
});

test('an incomplete existing backup is preserved and prevents any ownership change', t => {
  const store = testStore(t);
  const file = seedLegacy(store);
  const path = join(store.dir, backupName);
  writeFileSync(path, 'incomplete');
  assert.throws(() => store.migrateLegacyDefault(['key'], ['key']));
  assert.equal(readFileSync(path, 'utf8'), 'incomplete');
  assert.equal(store.readFile('default', file)?.data.toString(), 'legacy file content');
  assert.deepEqual(store.getMemory('default', 'user'), ['legacy memory']);
  assert.equal(store.usageSummary('default')[0]?.cost_yuan, 2);
  assert.equal(store.db.prepare(markerSql).get(), undefined);
});

test('missing history or a retired sole historical key leaves default isolated', t => {
  const store = testStore(t);
  const fileId = seedLegacy(store);
  const tenant = store.tenantFor('new-key', ['new-key'])!.id;
  for (const previous of [[], ['old-key']]) {
    store.migrateLegacyDefault(previous, ['new-key']);
    assert.equal(store.getFile(tenant, fileId), null);
    assert.ok(store.getFile('default', fileId));
    assert.equal(store.db.prepare(markerSql).get(), undefined);
  }
});

test('a conflicting earlier migration can be rolled back before quarantining shared history', t => {
  const store = testStore(t);
  const file = seedLegacy(store);
  const key = 'earlier-target', retired = 'retired-key';
  store.migrateLegacyDefault([key], [key]);
  const tenant = store.tenantFor(key, [key])!.id;
  const newer = store.putFile(tenant, 'new.txt', Buffer.from('after the earlier migration'), 'user_data');
  assert.throws(() => store.migrateLegacyDefault([retired], [key]), /legacy rollback/);
  assert.throws(() => store.migrateLegacyDefault([retired, key], [key]), /legacy rollback/);
  assert.throws(() => store.rollbackLegacyDefault(retired, [retired]), /回退密钥/);
  store.rollbackLegacyDefault(key, [key]);
  store.migrateLegacyDefault([retired, key], [key]);
  assert.equal(store.getFile(tenant, file), null);
  assert.ok(store.getFile('default', file));
  assert.equal(store.assignLegacyFile(newer.id, key), true);
  assert.equal(store.readFile(tenant, newer.id)?.data.toString(), 'after the earlier migration');
  store.rollbackLegacyDefault(key, [key]);
  assert.deepEqual(store.migrateLegacyDefault([key], [key]), { mode: 'quarantined_multi_key', memoryConflicts: [] });
  assert.equal(store.getFile(tenant, file), null);
});

test('rolling back the live database restores old and new records without replacing file contents', t => {
  const store = testStore(t);
  const key = 'verified-owner';
  const keys = [key, 'other-key'];
  const oldFile = seedLegacy(store);
  store.migrateLegacyDefault([key], keys);
  const tenant = store.tenantFor(key, keys)!.id;
  const otherTenant = store.createKey('database tenant').id;
  const upload = store.putFile(tenant, 'new.txt', Buffer.from('new upload'), 'user_data');
  const output = store.putFile(tenant, 'output.txt', Buffer.from('new result'), 'agent_output', 'new-session');
  const otherFile = store.putFile(otherTenant, 'other.txt', Buffer.from('other tenant'), 'user_data');
  store.recordUsage({ tenant, session_id: 'new-session', model: 'test', started_at: 60_000, ended_at: 120_000, minutes: 1,
    asr_ms: 0, tts_chars: 0, llm_prompt: 0, llm_cached: 0, llm_completion: 0, search_calls: 2, cost_yuan: 3 });
  store.setMemory(tenant, 'after-upgrade', ['new memory']);
  store.setMemory(otherTenant, 'user', ['separate tenant']);
  for (const user of ['tenant-newer', 'default-newer', 'same-time']) {
    store.setMemory(tenant, user, ['tenant']);
    store.setMemory('default', user, ['default']);
  }
  store.db.exec(`UPDATE memories SET updated_at = 100;
    UPDATE memories SET updated_at = 200 WHERE (tenant = 'default' AND user = 'default-newer')
      OR (tenant <> 'default' AND user = 'tenant-newer')`);
  const backup = readFileSync(join(store.dir, backupName));
  store.migrateLegacyDefault([key], keys); // A repeated startup must leave newer default rows alone.

  store.db.exec("CREATE TRIGGER fail_rollback BEFORE DELETE ON meta BEGIN SELECT RAISE(ABORT, 'rollback failure'); END");
  assert.throws(() => store.rollbackLegacyDefault(key, [key]), /rollback failure/);
  assert.ok(store.getFile(tenant, oldFile));
  assert.ok(store.getFile(tenant, upload.id));
  assert.deepEqual(store.getMemory(tenant, 'after-upgrade'), ['new memory']);
  assert.equal(store.usageSummary(tenant)[0]?.sessions, 2);
  assert.ok(store.db.prepare(markerSql).get());
  store.db.exec('DROP TRIGGER fail_rollback');
  store.rollbackLegacyDefault(key, [key, '', key]);
  store.rollbackLegacyDefault(key, [key]); // Retrying has no effect on restored rows.

  const oldView = new Store(store.dir);
  try {
    assert.deepEqual(oldView.listFiles('default').map(f => f.id).sort(), [oldFile, upload.id, output.id].sort());
    for (const [id, contents] of [[oldFile, 'legacy file content'], [upload.id, 'new upload'], [output.id, 'new result']]) {
      assert.equal(oldView.readFile('default', id)?.data.toString(), contents);
    }
    assert.deepEqual(oldView.usageSummary('default').map(r => [r.sessions, r.cost_yuan, r.searches]), [[2, 5, 3]]);
    assert.deepEqual(oldView.getMemory('default', 'user'), ['legacy memory']);
    assert.deepEqual(oldView.getMemory('default', 'after-upgrade'), ['new memory']);
    assert.deepEqual(oldView.getMemory('default', 'tenant-newer'), ['tenant']);
    assert.deepEqual(oldView.getMemory('default', 'default-newer'), ['default']);
    assert.deepEqual(oldView.getMemory('default', 'same-time'), ['tenant']);
    assert.deepEqual(oldView.getMemory(tenant, 'after-upgrade'), []);
    assert.deepEqual(oldView.listFiles(tenant), []);
    assert.deepEqual(oldView.usageSummary(tenant), []);
    assert.ok(oldView.getFile(otherTenant, otherFile.id));
    assert.deepEqual(oldView.getMemory(otherTenant, 'user'), ['separate tenant']);
    assert.equal(oldView.db.prepare(markerSql).get(), undefined);
    assert.deepEqual(readFileSync(join(store.dir, backupName)), backup);
  } finally { oldView.db.close(); }
});

test('rollback requires the sole configured target and leaves retired tenant records in place', t => {
  const key = 'original-key', other = 'second-key';
  const store = testStore(t);
  const oldFile = seedLegacy(store);
  store.migrateLegacyDefault([key], [key, other]);
  const second = store.tenantFor(other, [key, other])!.id;
  const file = store.putFile(second, 'other.txt', Buffer.from('private file'), 'user_data');
  store.setMemory(second, 'user', ['private memory']);
  store.db.prepare('INSERT INTO usage (session_id, tenant, cost_yuan) VALUES (?, ?, ?)').run('other-session', second, 7);
  for (const configured of [[], [other], [key, other]]) {
    assert.throws(() => store.rollbackLegacyDefault(key, configured), /只保留原唯一密钥/);
    assert.equal(store.getFile('default', oldFile), null);
  }
  store.rollbackLegacyDefault(key, [key]);
  assert.deepEqual(store.listFiles('default').map(f => f.id), [oldFile]);
  assert.deepEqual(store.getMemory('default', 'user'), ['legacy memory']);
  assert.equal(store.usageSummary('default')[0]?.cost_yuan, 2);
  assert.equal(store.readFile(second, file.id)?.data.toString(), 'private file');
  assert.deepEqual(store.getMemory(second, 'user'), ['private memory']);
  assert.equal(store.usageSummary(second)[0]?.cost_yuan, 7);
  assert.equal(store.db.prepare(markerSql).get(), undefined);
});

test('assigning conflicting memory preserves both records until an explicit resolution', t => {
  const store = testStore(t);
  const key = 'confirmed-key', tenant = store.tenantFor(key, [key])!.id;
  for (const resolution of ['merge', 'keep-target', 'use-legacy'] as const) {
    const legacy = ['shared', 'legacy'], target = ['current', 'shared'];
    store.setMemory('default', 'user', legacy);
    store.setMemory(tenant, 'user', target);
    const before = store.db.prepare("SELECT * FROM memories WHERE user = 'user' ORDER BY tenant").all();
    assert.throws(() => store.assignLegacyMemory('user', key), /--merge.*--keep-target.*--use-legacy/);
    assert.deepEqual(store.db.prepare("SELECT * FROM memories WHERE user = 'user' ORDER BY tenant").all(), before);
    assert.equal(store.assignLegacyMemory('user', key, resolution), true);
    assert.deepEqual(store.getMemory(tenant, 'user'), resolution === 'merge' ? ['current', 'shared', 'legacy']
      : resolution === 'keep-target' ? target : legacy);
    assert.deepEqual(store.getMemory('default', 'user'), []);
    assert.equal(store.assignLegacyMemory('user', key, resolution), false);
  }
});

test('explicit merge keeps at most 100 distinct nonblank facts, target first', t => {
  const store = testStore(t);
  const key = 'confirmed-key', tenant = store.tenantFor(key, [key])!.id;
  const target = Array.from({ length: 98 }, (_, i) => 'fact ' + i);
  store.setMemory(tenant, 'user', [...target, target[0]]);
  store.db.prepare('INSERT INTO memories VALUES (?, ?, ?, ?)').run('default', 'user',
    JSON.stringify([target[0], null, 7, '', '   ', 'extra one', 'extra one', 'extra two', 'extra three']), 1);
  store.assignLegacyMemory('user', key, 'merge');
  assert.deepEqual(store.getMemory(tenant, 'user'), [...target, 'extra one', 'extra two']);
  assert.deepEqual(store.getMemory('default', 'user'), []);
});
