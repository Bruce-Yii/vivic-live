import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { harness, llmText, llmTool, sleep, type Script } from './helpers.ts';

const settings = {
  LIVE_STREAMING_VOICE: '1', LIVE_EARLY_TTS: '1', LIVE_SPECULATIVE_MODE: 'gated',
  LIVE_SPECULATIVE_STABLE_MS: '35', LIVE_CLOUD_PREHEAT: '0',
};

function setup(t: TestContext, script: Script, env: NodeJS.ProcessEnv = settings) {
  const original = globalThis.fetch;
  const h = harness(script, { env });
  t.after(async () => { await h.session.close(); globalThis.fetch = original; });
  return h;
}

async function until(check: () => boolean) {
  for (let i = 0; i < 150 && !check(); i++) await sleep(10);
  assert.ok(check());
}

function quiet(h: ReturnType<typeof harness>) {
  assert.equal(h.binaries, 0);
  for (const action of ['response.audio.started', 'output.transcript.updated', 'response.audio.first', 'session.delegation.created']) {
    assert.equal(h.find(action).length, 0, action);
  }
}

test('streaming and paid previews are separate opt-ins', async t => {
  for (const env of [{ ...settings, LIVE_STREAMING_VOICE: '0' }, { ...settings, LIVE_EARLY_TTS: '0' }]) {
    await t.test(env.LIVE_STREAMING_VOICE === '0' ? 'streaming disabled' : 'previews disabled', async sub => {
      const h = setup(sub, { llm: () => llmText('好的。') }, env);
      h.send({ action: 'media.configure', audio_hold: true });
      assert.equal(!!h.find('media.configured')[0].data.audio_hold, env.LIVE_STREAMING_VOICE === '1');
      h.asr.say('今天怎么样', false);
      await until(() => h.requests.length === 1);
      await sleep(50);
      quiet(h);
      assert.equal(h.ttsRequests.length, 0);
    });
  }
});

test('only the first clause is primed and reused after a matching final', async t => {
  const h = setup(t, { llm: () => llmText('窗外下雨了，我们一起看。') });
  h.asr.say('今天怎么样', false);
  await until(() => h.ttsRequests.length === 1);
  await sleep(30);
  quiet(h);
  assert.equal(h.ttsRequests[0].text, '窗外下雨了，');
  h.asr.say('今天怎么样？', true);
  assert.equal((await h.waitFor('response.audio.done')).length, 1);
  assert.equal(h.requests.length, 1);
  assert.deepEqual(h.ttsRequests.map(q => q.text), ['窗外下雨了，', '我们一起看。']);
  assert.ok(h.find('response.audio.first')[0].data.earlyPcmLeadMs >= 0);
});

test('a matching final reuses an in-flight request even before the first packet', async t => {
  const h = setup(t, { llm: () => llmText('七天'), ttsDelayMs: 60 });
  h.asr.say('一周几天', false);
  await until(() => h.ttsRequests.length === 1);
  quiet(h);
  h.asr.say('一周几天', true);
  const first = await h.waitFor('response.audio.first');
  assert.ok(first[0].data.earlyPcmLeadMs < 0);
  assert.equal(h.ttsRequests.length, 1);
});

test('mismatched ASR final never plays the speculative answer', async t => {
  let turn = 0;
  const h = setup(t, { llm: () => llmText(++turn === 1 ? '旧的回答。' : '新的回答。') });
  h.asr.say('请读第一页', false);
  await until(() => h.ttsRequests.length === 1);
  quiet(h);
  h.asr.say('请读第二页', true);
  assert.equal((await h.waitFor('response.audio.done')).length, 1);
  assert.deepEqual(h.find('output.transcript.updated').map(e => e.data.text), ['新的回答。']);
  assert.equal(h.find('response.audio.first')[0].data.earlyPcmLeadMs, undefined);
});

test('a change to the output format invalidates primed PCM', async t => {
  const h = setup(t, { llm: () => llmText('下雨了。') });
  h.asr.say('天气怎么样', false);
  await until(() => h.ttsRequests.length === 1);
  h.send({ action: 'media.configure', output_audio: { sample_rate: 24000 } });
  h.asr.say('天气怎么样', true);
  assert.equal((await h.waitFor('response.audio.first')).length, 1);
  assert.equal(h.ttsRequests.length, 2);
  assert.equal(h.find('response.audio.first')[0].data.earlyPcmLeadMs, undefined);
});

test('a silent or tool-only draft cannot trigger speech or client actions', async t => {
  for (const [name, llm] of [
    ['silent', () => llmText('[[SILENT]]')],
    ['tool', () => llmTool('call', 'delegate', '{}')],
  ] as const) {
    await t.test(name, async sub => {
      const h = setup(sub, { llm });
      h.asr.say('帮我看看明天的天气', false);
      await until(() => h.requests.length === 1);
      await sleep(30);
      quiet(h);
      assert.equal(h.ttsRequests.length, 0);
      assert.equal(h.find('response.function_call_arguments.done').length, 0);
    });
  }
});

test('continued speech suppresses paid preview without losing the matching text draft', async t => {
  const h = setup(t, { llm: () => {
    for (let i = 0; i < 2; i++) h.session.onBinary(Buffer.alloc(640, 6));
    return llmText('窗外下雨了。');
  } });
  h.asr.say('现在的天气', false);
  await until(() => h.requests.length === 1);
  await sleep(60);
  assert.equal(h.ttsRequests.length, 0);
  quiet(h);
  h.session.onBinary(Buffer.alloc(640));
  h.asr.say('现在的天气', true);
  assert.equal((await h.waitFor('response.audio.first')).length, 1);
  assert.equal(h.requests.length, 1);
  assert.equal(h.ttsRequests.length, 1);
});

async function duringPlayback(t: TestContext, opts: Record<string, unknown>) {
  const h = setup(t, { llm: () => llmText('慢慢说给我听。'), ttsChunks: 25 });
  h.send({ action: 'media.configure', ...opts });
  h.asr.say('我的故事', true);
  assert.equal((await h.waitFor('response.audio.first')).length, 1);
  // The first few mic frames are weaker than the barge-in threshold.
  for (const level of [3, 3, 3, 6, 6, 6, 6]) h.session.onBinary(Buffer.alloc(640, level));
  return h;
}

test('a backchannel resumes held playback exactly once', async t => {
  const h = await duringPlayback(t, { audio_hold: true });
  const count = h.binaries;
  assert.equal(h.find('response.audio.hold').length, 1);
  await sleep(100);
  assert.equal(h.binaries, count);
  h.asr.say('嗯', true);
  assert.equal(h.find('response.audio.release').length, 1);
  await until(() => h.binaries > count);
  assert.equal(h.find('response.audio.stop').length, 0);
});

test('a confirmed interruption never releases the cancelled run', async t => {
  const h = await duringPlayback(t, { audio_hold: true });
  h.asr.say('换一个话题吧', false);
  assert.equal(h.find('response.audio.hold').length, 1);
  assert.equal(h.find('response.audio.stop').length, 1);
  assert.equal(h.find('response.audio.release').length, 0);
  assert.equal(h.find('response.interrupted').length, 1);
});

test('legacy clients, malformed capabilities and server playback get no hold events', async t => {
  for (const opts of [{}, { audio_hold: 'true' }, { audio_hold: true, playback: 'server' }]) {
    await t.test(JSON.stringify(opts), async sub => {
      const h = await duringPlayback(sub, opts);
      assert.equal(h.find('media.configured')[0].data.audio_hold, false);
      assert.equal(h.find('response.audio.hold').length, 0);
      assert.ok(h.binaries <= 3);
    });
  }
});

test('while draining, a held last chunk can resume and still complete exactly once', async t => {
  const h = setup(t, { llm: () => llmText('请慢慢说。'), ttsChunks: 2 });
  h.send({ action: 'media.configure', audio_hold: true });
  h.asr.say('说个故事吧', true);
  const [done] = await h.waitFor('response.audio.done');
  for (let i = 0; i < 5; i++) h.session.onBinary(Buffer.alloc(640, 6));
  assert.equal(h.find('response.audio.hold').length, 1);
  h.asr.say('嗯', true);
  assert.equal(h.find('response.audio.release').length, 1);
  for (let i = 0; i < 2; i++) h.send({ action: 'playback.completed', ...done.data });
  assert.equal(h.find('response.ended').length, 1);
});

test('an expired preview cannot supply the first packet of a new synthesis', { timeout: 6000 }, async t => {
  const h = setup(t, { llm: () => llmText('七天。') });
  h.asr.say('一周几天', false);
  await until(() => h.ttsRequests.length === 1);
  await sleep(2600);
  quiet(h);
  h.asr.say('一周几天', true);
  assert.equal((await h.waitFor('response.audio.done')).length, 1);
  assert.equal(h.ttsRequests.length, 2);
  assert.equal(h.find('response.audio.first')[0].data.earlyPcmLeadMs, undefined);
});
