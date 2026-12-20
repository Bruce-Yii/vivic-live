import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Store } from '../src/store.ts';

// Run the real startup and requests through the registered HTTP handler without binding a socket.
const serve = `
  import { Server } from 'node:http';
  import { readFileSync } from 'node:fs';
  import { Store } from './src/store.ts';
  if (process.env.TEST_LEGACY_ENV_TENANT === '1') {
    // Keep real key validation; the old server maps an authenticated environment key to default.
    const authenticate = Store.prototype.tenantFor;
    Store.prototype.tenantFor = function (key, keys) {
      const tenant = authenticate.call(this, key, keys);
      return tenant && keys.includes(key) ? { id: 'default', name: 'default' } : tenant;
    };
  }
  let server;
  Server.prototype.listen = function () { server = this; return this; };
  await import('./src/server.ts');
  const responses = [];
  const headers = process.env.TEST_CLIENT_KEY ? { authorization: 'Bearer ' + process.env.TEST_CLIENT_KEY } : {};
  for (const url of JSON.parse(readFileSync(0, 'utf8'))) {
    responses.push(await new Promise(resolve => {
      let status;
      server.emit('request', { method: 'GET', url, headers }, {
        writeHead(code) { status = code; return this; },
        end(body) { resolve({ status, body: String(body) }); },
      });
    }));
  }
  console.log(JSON.stringify(responses));
`;

function fixture(t: TestContext) {
  const dir = mkdtempSync(join(tmpdir(), 'vivic-legacy-admin-'));
  const store = new Store(dir);
  t.after(() => { store.db.close(); rmSync(dir, { recursive: true, force: true }); });
  function run(args: string[], env: NodeJS.ProcessEnv, status = 0, input = '') {
    const result = spawnSync(process.execPath, args, {
      cwd: new URL('..', import.meta.url), encoding: 'utf8', timeout: 5000, input,
      env: { LIVE_DATA_DIR: dir, LIVE_LLM_BASE_URL: 'http://localhost/v1', LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local', ...env },
    });
    for (const [name, value] of Object.entries(env)) {
      if (name.endsWith('KEY') || name.endsWith('KEYS')) {
        for (const key of (value ?? '').split(',').filter(Boolean)) assert.ok(!(result.stdout + result.stderr).includes(key));
      }
    }
    assert.equal(result.status, status, result.stderr);
    return (status === 0 ? result.stdout : result.stderr).trim();
  }
  return {
    store,
    admin: (args: string[], env: NodeJS.ProcessEnv, status = 0) => run(['src/admin.ts', 'legacy', ...args], env, status),
    get: (urls: string[], env: NodeJS.ProcessEnv): { status: number; body: string }[] =>
      JSON.parse(run(['--input-type=module', '-e', serve], env, 0, JSON.stringify(urls)).split('\n').at(-1)!),
  };
}

test('startup quarantines shared history and admin restores only individually verified records', t => {
  const { store, admin, get } = fixture(t);
  const retired = 'retired-test-secret', active = 'survivor-test-secret', other = 'separate-test-secret';
  const before = [retired, active].join(',');
  const env = { LIVE_API_KEYS: active, TEST_CLIENT_KEY: active };
  const a = store.putFile('default', 'a.txt', Buffer.from('private A'), 'user_data');
  const b = store.putFile('default', 'b.txt', Buffer.from('verified B'), 'user_data');
  store.setMemory('default', 'shared-user', ['verified memory']);
  const urls = [a, b].map(f => '/v1/files/' + f.id + '/content');
  assert.deepEqual(get(urls, env).map(r => r.status), [404, 404]);
  assert.deepEqual(get(urls, { ...env, LIVE_PREVIOUS_API_KEYS: before }).map(r => r.status), [404, 404]);
  assert.equal(admin(['migrate'], { ...env, LIVE_PREVIOUS_API_KEYS: active }), 'quarantined_multi_key');
  const several = { LIVE_API_KEYS: [active, other].join(',') };
  admin(['assign-file', b.id], several, 1);
  admin(['assign-file', b.id, active], env, 1);
  assert.ok(store.getFile('default', b.id));
  admin(['assign-file', b.id], { ...several, LIVE_TARGET_API_KEY: active });
  admin(['assign-memory', 'shared-user'], env);
  const responses = get(urls, env);
  assert.equal(responses[0].status, 404);
  assert.deepEqual(responses[1], { status: 200, body: 'verified B' });
  assert.deepEqual(get(urls, { ...several, TEST_CLIENT_KEY: other }).map(r => r.status), [404, 404]);
  assert.deepEqual(store.getMemory(store.tenantFor(active, [active])!.id, 'shared-user'), ['verified memory']);
});

test('admin migration and rollback preserve downloads in the default tenant used by the old server', t => {
  const { store, admin, get } = fixture(t);
  const key = 'verified-test-secret', other = 'other-test-secret';
  const keys = { LIVE_API_KEYS: key };
  const verified = { ...keys, LIVE_PREVIOUS_API_KEYS: key };
  const old = store.putFile('default', 'original.dat', Buffer.from('before upgrade'), 'user_data');
  const oldUrl = '/v1/files/' + old.id + '/content';
  admin(['migrate'], keys, 1);
  assert.deepEqual(get([oldUrl], { ...verified, TEST_CLIENT_KEY: key }), [{ status: 200, body: 'before upgrade' }]);
  assert.equal(admin(['migrate'], verified), 'migrated');
  const tenant = store.tenantFor(key, [key])!.id;
  const next = store.putFile(tenant, 'new.dat', Buffer.from('after upgrade'), 'user_data');
  const several = { LIVE_API_KEYS: [key, other].join(',') };
  const second = store.tenantFor(other, [key, other])!.id;
  const otherFile = store.putFile(second, 'other.dat', Buffer.from('belongs to B'), 'user_data');
  for (const env of [several, { ...several, LIVE_ROLLBACK_API_KEY: key }, { LIVE_ROLLBACK_API_KEY: key }]) {
    assert.match(admin(['rollback'], env, 1), /只保留原唯一密钥/);
  }
  admin(['rollback', key], keys, 1);
  assert.ok(store.getFile(tenant, next.id));
  assert.ok(store.getFile(tenant, old.id));
  assert.equal(store.getFile('default', old.id), null);
  admin(['rollback'], { ...keys, LIVE_ROLLBACK_API_KEY: key });
  admin(['rollback'], keys);
  const oldServer = { ...keys, TEST_LEGACY_ENV_TENANT: '1' };
  const urls = ['/v1/files', oldUrl, '/v1/files/' + next.id + '/content', '/v1/files/' + otherFile.id + '/content'];
  const [list, oldDownload, newDownload, otherDownload] = get(urls, { ...oldServer, TEST_CLIENT_KEY: key });
  assert.equal(list.status, 200);
  assert.deepEqual(JSON.parse(list.body).data.map((f: { id: string }) => f.id).sort(), [old.id, next.id].sort());
  assert.deepEqual(oldDownload, { status: 200, body: 'before upgrade' });
  assert.deepEqual(newDownload, { status: 200, body: 'after upgrade' });
  assert.equal(otherDownload.status, 404);
  assert.equal(store.readFile(second, otherFile.id)?.data.toString(), 'belongs to B');
  for (const response of get(urls, { ...oldServer, TEST_CLIENT_KEY: other })) {
    assert.equal(response.status, 401);
    assert.equal(JSON.parse(response.body).error.code, 'invalid_api_key');
  }
});

test('admin requires an explicit memory conflict option and accepts each resolution', t => {
  const { store, admin } = fixture(t);
  const key = 'assignment-test-secret', env = { LIVE_API_KEYS: key };
  const tenant = store.tenantFor(key, [key])!.id;
  for (const [flag, expected] of [
    ['--merge', ['target', 'common', 'legacy']],
    ['--keep-target', ['target', 'common']],
    ['--use-legacy', ['common', 'legacy']],
  ] as const) {
    store.setMemory('default', 'same-user', ['common', 'legacy']);
    store.setMemory(tenant, 'same-user', ['target', 'common']);
    const verified = { ...env, LIVE_PREVIOUS_API_KEYS: key };
    const report = admin(['migrate'], verified);
    assert.match(report, /same-user/);
    assert.match(report, /assign-memory.*--keep-target.*--use-legacy.*--merge/);
    const args = ['assign-memory', 'same-user'];
    assert.match(admin(args, env, 1), /--merge.*--keep-target.*--use-legacy/);
    admin([...args, '--unknown'], env, 1);
    assert.deepEqual(store.getMemory('default', 'same-user'), ['common', 'legacy']);
    assert.deepEqual(store.getMemory(tenant, 'same-user'), ['target', 'common']);
    admin([...args, flag], env);
    assert.deepEqual(store.getMemory(tenant, 'same-user'), expected);
    assert.deepEqual(store.getMemory('default', 'same-user'), []);
    assert.equal(admin(['migrate'], verified), 'migrated');
  }
});
