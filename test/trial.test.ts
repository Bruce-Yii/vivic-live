import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { Trials, PER_PERSON, TRIAL_SECONDS, SITE_MINUTES } from '../src/trial.ts';

test('defaults: 3-minute calls, no per-person cap, tokens single use', () => {
  assert.equal(TRIAL_SECONDS, 180);
  assert.equal(PER_PERSON, 0);
  const t = new Trials(new DatabaseSync(':memory:'));
  for (let i = 0; i < 30; i++) {
    const r = t.issue('1.1.1.1', 'sameBrowser');
    assert.ok('token' in r, `issue ${i}`);
    assert.equal(r.remaining_today, null);
    assert.equal(t.redeem(r.token), true);
    assert.equal(t.redeem(r.token), false, 'second use rejected');
  }
});

test('site minutes include in-flight reservations and stop issuing at the cap', () => {
  const t = new Trials(new DatabaseSync(':memory:'));
  t.record(SITE_MINUTES * 60_000 - (TRIAL_SECONDS - 10) * 1000); // less than one full call left
  const r = t.issue('3.3.3.3', 'x');
  assert.ok('code' in r && r.code === 'site_quota_exhausted' && r.message === '今天的体验名额满了');
});

test('a running call reserves its full length', () => {
  const t = new Trials(new DatabaseSync(':memory:'));
  t.record(SITE_MINUTES * 60_000 - 2 * TRIAL_SECONDS * 1000); // room for exactly two calls
  const a = t.issue('a', 'a'); assert.ok('token' in a); t.redeem(a.token); t.active++;
  const b = t.issue('b', 'b'); assert.ok('token' in b);
  const c = t.issue('c', 'c'); assert.ok('code' in c && c.code === 'site_quota_exhausted');
});
