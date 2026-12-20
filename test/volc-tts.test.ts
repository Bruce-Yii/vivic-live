import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadConfig } from '../src/config.ts';
import {
  DEFAULT_VOLC_TTS_V3_MODEL,
  DEFAULT_VOLC_TTS_V3_URL,
  isLegacyVolcTts,
  isValidVolcSpeaker,
  LEGACY_VOLC_TTS_V2_RESOURCE,
  LEGACY_VOLC_TTS_V2_URL,
  synthesize,
  volcTtsBillingChars,
  volcTtsYuanPer10k,
} from '../src/providers/volcTts.ts';
import { canonicalVoiceId, DEFAULT_VOICE, voiceById } from '../src/tools/voice.ts';
import { harness, llmText } from './helpers.ts';

test('default config uses Volcengine Seed-TTS 3.0, infers legacy 2.0 from legacy URL, and rejects version conflicts', () => {
  const cfg = loadConfig({ VOLC_API_KEY: 'test-key' });
  assert.equal(cfg.tts.provider, 'volc');
  assert.equal(cfg.tts.resourceId, DEFAULT_VOLC_TTS_V3_MODEL);
  assert.equal(cfg.tts.url, DEFAULT_VOLC_TTS_V3_URL);
  assert.equal(cfg.tts.defaultSpeaker, DEFAULT_VOICE.id);
  assert.equal(cfg.tts.defaultSpeaker, 'multi_female_vv_v3_uranus_bigtts');
  assert.equal(isLegacyVolcTts(cfg.tts), false);

  // Legacy 2.0 speaker env var (including non-website official voices like 小天/Mariano) is transparently mapped to 3.0
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', LIVE_TTS_SPEAKER: 'zh_male_m191_uranus_bigtts' }).tts.defaultSpeaker, 'multi_male_m191_v3_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', LIVE_TTS_SPEAKER: 'zh_male_taocheng_uranus_bigtts' }).tts.defaultSpeaker, 'multi_male_taocheng_v3_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', LIVE_TTS_SPEAKER: 'zh_female_xiaohe_uranus_bigtts' }).tts.defaultSpeaker, 'multi_female_xiaohe_taiwan_v3_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', LIVE_TTS_SPEAKER: 'en_male_tim_uranus_bigtts' }).tts.defaultSpeaker, 'multi_male_tim_v3_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', LIVE_TTS_SPEAKER: 'es_male_mariano_uranus_bigtts' }).tts.defaultSpeaker, 'multi_male_mariano_v3_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', LIVE_TTS_SPEAKER: 'zh_male_xuanyijieshuo_uranus_bigtts' }).tts.defaultSpeaker, 'multi_male_xuanyijieshuo_v3_uranus_bigtts');

  // Unmapped legacy 1.0/2.0 speaker with no explicit endpoint keeps running on 2.0 after upgrade
  for (const speaker of ['pt_male_unmapped_uranus_bigtts', 'zh_female_legacy_moon_bigtts']) {
    const kept = loadConfig({ VOLC_API_KEY: 'test-key', LIVE_TTS_SPEAKER: speaker });
    assert.equal(isLegacyVolcTts(kept.tts), true);
    assert.equal(kept.tts.url, LEGACY_VOLC_TTS_V2_URL);
    assert.equal(kept.tts.resourceId, LEGACY_VOLC_TTS_V2_RESOURCE);
    assert.equal(kept.tts.defaultSpeaker, speaker);
  }
  // An explicit 3.0 choice with an unmapped legacy speaker still fails fast with guidance
  assert.throws(() => loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_URL: DEFAULT_VOLC_TTS_V3_URL, LIVE_TTS_SPEAKER: 'pt_male_unmapped_uranus_bigtts' }), /VOLC_TTS_RESOURCE_ID=seed-tts-2\.0/);

  // Existing deployment pinning ONLY legacy SSE URL infers seed-tts-2.0 and legacy speaker
  const pinnedLegacyUrl = loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_URL: LEGACY_VOLC_TTS_V2_URL });
  assert.equal(isLegacyVolcTts(pinnedLegacyUrl.tts), true);
  assert.equal(pinnedLegacyUrl.tts.url, LEGACY_VOLC_TTS_V2_URL);
  assert.equal(pinnedLegacyUrl.tts.resourceId, LEGACY_VOLC_TTS_V2_RESOURCE);
  assert.equal(pinnedLegacyUrl.tts.defaultSpeaker, 'zh_female_vv_uranus_bigtts');

  // Legacy voice-cloning resources (seed-icl-2.0 / seed-icl-1.0) work both with resource-only and pinned SSE URL
  for (const env of [
    { VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-icl-2.0', LIVE_TTS_SPEAKER: 'S_clone_123' },
    { VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-icl-2.0', VOLC_TTS_URL: LEGACY_VOLC_TTS_V2_URL, LIVE_TTS_SPEAKER: 'S_clone_123' },
    { VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-icl-1.0-concurr' },
  ]) {
    const icl = loadConfig(env);
    assert.equal(isLegacyVolcTts(icl.tts), true);
    assert.equal(icl.tts.url, LEGACY_VOLC_TTS_V2_URL);
    assert.equal(icl.tts.resourceId, env.VOLC_TTS_RESOURCE_ID);
  }

  // Explicit 2.0 resource opt-in still routes to 2.0 SSE URL and maps 3.0 speakers back to 2.0
  const legacy = loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0' });
  assert.equal(isLegacyVolcTts(legacy.tts), true);
  assert.equal(legacy.tts.url, LEGACY_VOLC_TTS_V2_URL);
  assert.equal(legacy.tts.defaultSpeaker, 'zh_female_vv_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0', LIVE_TTS_SPEAKER: 'multi_male_taocheng_v3_uranus_bigtts' }).tts.defaultSpeaker, 'zh_male_taocheng_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0', LIVE_TTS_SPEAKER: 'multi_male_tim_v3_uranus_bigtts' }).tts.defaultSpeaker, 'en_male_tim_uranus_bigtts');
  assert.equal(loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0', LIVE_TTS_SPEAKER: 'multi_male_mariano_v3_uranus_bigtts' }).tts.defaultSpeaker, 'es_male_mariano_uranus_bigtts');
  assert.throws(() => loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0', LIVE_TTS_SPEAKER: 'multi_female_unmapped_only_v3_uranus_bigtts' }), /3\.0 专属音色/);
  assert.throws(() => loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0', LIVE_TTS_SPEAKER: 'multi_female_changshadialectfemalevoicedb_1_v3_uranus_bigtts' }), /3\.0 专属音色/);

  // Conflicting URL and resource/model IDs fail fast at startup
  assert.throws(() => loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_URL: LEGACY_VOLC_TTS_V2_URL, VOLC_TTS_MODEL_ID: 'doubao-seed-tts-3.0' }), /旧版 SSE 地址/);
  assert.throws(() => loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_URL: DEFAULT_VOLC_TTS_V3_URL, VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0' }), /3\.0 地址/);
  assert.throws(() => loadConfig({ VOLC_API_KEY: 'test-key', VOLC_TTS_MODEL_ID: 'doubao-seed-tts-3.0', VOLC_TTS_RESOURCE_ID: 'seed-tts-2.0' }), /版本冲突/);
});

test('Seed-TTS 3.0 billing counts Hanzi as 2 and other chars as 1 at 1.5 yuan per 10k chars', async t => {
  assert.equal(volcTtsBillingChars('你好。', false), 5);
  assert.equal(volcTtsBillingChars('你好，world!', false), 11);
  assert.equal(volcTtsBillingChars('日本のアニメ', false), 8);
  assert.equal(volcTtsBillingChars('你好。', true), 3);

  const dir = await mkdtemp(join(tmpdir(), 'vivic-tts3-bill-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const usageLog = join(dir, 'usage.jsonl');
  const h = harness({ llm: () => llmText('你好。') }, {
    env: { LIVE_LLM_BASE_URL: 'http://127.0.0.1:8000/v1', LIVE_USAGE_LOG: usageLog },
  });
  t.after(() => h.session.close());
  h.asr.say('打个招呼', true);
  const [audio] = await h.waitFor('response.audio.done');
  h.send({ action: 'playback.completed', ...audio.data });
  await h.waitFor('response.ended');
  // 5 billing chars * 1.5 / 10000 = 0.00075 yuan
  assert.ok(Math.abs(h.session.settledCost() - 0.00075) < 1e-9);
  h.session.close();
  const record = await t.waitFor(async () => {
    const lines = (await readFile(usageLog, 'utf8')).trim().split('\n');
    const entry = JSON.parse(lines.at(-1)!);
    assert.equal(entry.session, h.session.id);
    return entry;
  });
  assert.equal(record.ttsChars, 5);
  assert.equal(record.costYuan.tts, 0.0008);
});

test('legacy character-billed vs concurrency-billed Volcengine TTS/ICL resources apply distinct official rates', async t => {
  assert.equal(volcTtsYuanPer10k({ url: DEFAULT_VOLC_TTS_V3_URL, resourceId: DEFAULT_VOLC_TTS_V3_MODEL }), 1.5);
  assert.equal(volcTtsYuanPer10k({ url: LEGACY_VOLC_TTS_V2_URL, resourceId: 'seed-tts-2.0' }), 3);
  assert.equal(volcTtsYuanPer10k({ url: LEGACY_VOLC_TTS_V2_URL, resourceId: 'seed-icl-2.0' }), 3);
  assert.equal(volcTtsYuanPer10k({ url: LEGACY_VOLC_TTS_V2_URL, resourceId: 'seed-tts-1.0' }), 5);
  assert.equal(volcTtsYuanPer10k({ url: LEGACY_VOLC_TTS_V2_URL, resourceId: 'seed-icl-1.0' }), 8);
  assert.equal(volcTtsYuanPer10k({ url: LEGACY_VOLC_TTS_V2_URL, resourceId: 'seed-icl-1.0-concurr' }), 0);
  assert.equal(volcTtsYuanPer10k({ url: LEGACY_VOLC_TTS_V2_URL, resourceId: 'seed-tts-1.0-concurr' }), 0);

  for (const [resourceId, speaker, expectedSpeaker, expectedCost] of [
    ['seed-icl-1.0-concurr', 'S_clone_123', 'S_clone_123', 0],
    ['seed-icl-1.0', 'S_clone_123', 'S_clone_123', 0.0024], // 3 chars * 8 / 10000
    ['seed-tts-1.0', 'zh_female_cancan_mars_bigtts', 'zh_female_cancan_mars_bigtts', 0.0015], // 3 chars * 5 / 10000
    ['seed-tts-2.0', 'multi_male_taocheng_v3_uranus_bigtts', 'zh_male_taocheng_uranus_bigtts', 0.0009], // rollback 3.0 -> 2.0
  ] as const) {
    await t.test(resourceId, async t => {
      const h = harness({ llm: () => llmText('你好。') }, {
        env: {
          LIVE_LLM_BASE_URL: 'http://127.0.0.1:8000/v1',
          VOLC_TTS_RESOURCE_ID: resourceId,
          LIVE_TTS_SPEAKER: speaker,
        },
      });
      t.after(() => h.session.close());
      h.asr.say('测试旧版计费与回退音色', true);
      const [audio] = await h.waitFor('response.audio.done');
      h.send({ action: 'playback.completed', ...audio.data });
      await h.waitFor('response.ended');
      assert.equal(h.ttsRequests[0].speaker, expectedSpeaker);
      assert.ok(Math.abs(h.session.settledCost() - expectedCost) < 1e-9);
    });
  }
});

test('Seed-TTS 3.0 streams JSONL audio chunks, handles split lines, odd-byte PCM carry, and voice_settings', async t => {
  const calls: { url: string; headers: Record<string, string>; body: any }[] = [];
  const origFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = origFetch; });

  const raw1 = Buffer.from([1, 2, 3]); // 3 bytes -> yields 2, carries 1
  const raw2 = Buffer.from([4, 5, 6]); // +1 carry = 4 bytes -> yields 4
  const jsonl = [
    JSON.stringify({ event: 'ready', session_id: 'sess-1' }),
    JSON.stringify({ event: 'audio', audio: raw1.toString('base64') }),
    JSON.stringify({ event: 'alignment', text: '你好', words: [] }),
    JSON.stringify({ event: 'audio', audio: raw2.toString('base64') }),
    JSON.stringify({ event: 'final', is_final: true, reason: 'TTS_STREAM_FINAL_REASON_CLOSED' }),
  ].join('\r\n'); // no trailing newline on purpose

  globalThis.fetch = (async (url: string, init: any) => {
    calls.push({ url: String(url), headers: init.headers, body: JSON.parse(init.body) });
    const enc = new TextEncoder();
    const mid = Math.floor(jsonl.length / 2);
    return new Response(new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(enc.encode(jsonl.slice(0, mid)));
        c.enqueue(enc.encode(jsonl.slice(mid)));
        c.close();
      },
    }), { status: 200, headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
  }) as typeof fetch;

  const chunks: Buffer[] = [];
  for await (const pcm of synthesize(
    { url: DEFAULT_VOLC_TTS_V3_URL, apiKey: 'secret-3', resourceId: 'seed-tts-3.0' },
    { text: '你好，测试三点零。', speaker: 'zh_female_xiaohe_uranus_bigtts', sampleRate: 48000, speechRate: 25, loudnessRate: -20 },
  )) {
    chunks.push(pcm);
  }

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'https://voice.cn-beijing.volces.com/api/v3/text-to-speech/multi_female_xiaohe_taiwan_v3_uranus_bigtts/streaming');
  assert.equal(calls[0].headers['X-Api-Key'], 'secret-3');
  assert.equal('X-Api-Resource-Id' in calls[0].headers, false);
  assert.deepEqual(calls[0].body, {
    text: '你好，测试三点零。',
    model_id: 'doubao-seed-tts-3.0',
    output_format: { format: 'pcm', sample_rate: 48000 },
    voice_settings: { speed: 1.25, volume: 0.8 },
    enable_subtitle: false,
  });
  assert.deepEqual(Buffer.concat(chunks), Buffer.from([1, 2, 3, 4, 5, 6]));
});

test('Seed-TTS 3.0 rejects incomplete streams, trailing unaligned PCM bytes, error events, and path-traversal speakers', async t => {
  assert.equal(isValidVolcSpeaker('multi_female_vv_v3_uranus_bigtts'), true);
  assert.equal(isValidVolcSpeaker('../evil'), false);
  assert.equal(isValidVolcSpeaker('foo/bar'), false);
  assert.equal(isValidVolcSpeaker('..'), false);
  assert.equal(isValidVolcSpeaker('a?b=c'), false);

  await assert.rejects(async () => {
    for await (const _ of synthesize(
      { url: DEFAULT_VOLC_TTS_V3_URL, apiKey: 'k', resourceId: DEFAULT_VOLC_TTS_V3_MODEL },
      { text: 'hi', speaker: '../admin', sampleRate: 24000 },
    )) { /* no-op */ }
  }, /tts_invalid_speaker/);

  const origFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = origFetch; });

  // Mid-stream JSONL error event
  globalThis.fetch = (async () => new Response(
    JSON.stringify({ event: 'error', error: { type: 'auth_error', code: 'unauthorized', message: 'invalid api key' } }) + '\n',
    { status: 200 },
  )) as typeof fetch;
  await assert.rejects(async () => {
    for await (const _ of synthesize(
      { url: DEFAULT_VOLC_TTS_V3_URL, apiKey: 'bad', resourceId: DEFAULT_VOLC_TTS_V3_MODEL },
      { text: 'hi', speaker: DEFAULT_VOICE.id, sampleRate: 24000 },
    )) { /* no-op */ }
  }, /tts_error_unauthorized: invalid api key/);

  // Stream truncated before final event
  globalThis.fetch = (async () => new Response(
    JSON.stringify({ event: 'ready', session_id: 's1' }) + '\n'
    + JSON.stringify({ event: 'audio', audio: Buffer.from([1, 2, 3, 4]).toString('base64') }) + '\n',
    { status: 200 },
  )) as typeof fetch;
  await assert.rejects(async () => {
    for await (const _ of synthesize(
      { url: DEFAULT_VOLC_TTS_V3_URL, apiKey: 'k', resourceId: DEFAULT_VOLC_TTS_V3_MODEL },
      { text: 'hi', speaker: DEFAULT_VOICE.id, sampleRate: 24000 },
    )) { /* no-op */ }
  }, /tts_incomplete_stream/);

  // Final event with trailing unaligned odd PCM byte
  globalThis.fetch = (async () => new Response(
    JSON.stringify({ event: 'audio', audio: Buffer.from([1, 2, 3]).toString('base64') }) + '\n'
    + JSON.stringify({ event: 'final', is_final: true, reason: 'TTS_STREAM_FINAL_REASON_CLOSED' }) + '\n',
    { status: 200 },
  )) as typeof fetch;
  await assert.rejects(async () => {
    for await (const _ of synthesize(
      { url: DEFAULT_VOLC_TTS_V3_URL, apiKey: 'k', resourceId: DEFAULT_VOLC_TTS_V3_MODEL },
      { text: 'hi', speaker: DEFAULT_VOICE.id, sampleRate: 24000 },
    )) { /* no-op */ }
  }, /tts_unaligned_pcm/);
});

test('session maps legacy 2.0 voice IDs to 3.0 for synthesis while echoing legacy ID back to legacy clients', async t => {
  assert.equal(voiceById('zh_female_vv_uranus_bigtts')?.id, 'multi_female_vv_v3_uranus_bigtts');
  assert.equal(canonicalVoiceId('zh_female_xiaohe_uranus_bigtts'), 'multi_female_xiaohe_taiwan_v3_uranus_bigtts');
  assert.equal(canonicalVoiceId('zh_male_taocheng_uranus_bigtts'), 'multi_male_taocheng_v3_uranus_bigtts');

  const h = harness({ llm: () => llmText('你好。') }, { voiceOnly: true });
  t.after(() => h.session.close());

  h.send({ action: 'change_voice', voice_name: 'zh_female_xiaohe_uranus_bigtts' });
  assert.deepEqual(h.find('voice_changed').at(-1)?.data, {
    name: 'zh_female_xiaohe_uranus_bigtts',
    label: '小何',
    source: 'client',
  });

  h.send({ action: 'change_voice', voice_name: '../escape' });
  assert.equal(h.find('error').at(-1)?.data.error.code, 'invalid_public_request');

  h.asr.say('测试', true);
  await h.waitFor('response.audio.done');
  assert.equal(h.ttsRequests[0].speaker, 'multi_female_xiaohe_taiwan_v3_uranus_bigtts');
  assert.equal(h.ttsRequests[0].model_id, 'doubao-seed-tts-3.0');

  const full = harness({ llm: () => llmText('你好。') });
  t.after(() => full.session.close());
  full.send({ action: 'change_voice', voice_name: 'pt_male_unmapped_uranus_bigtts' });
  assert.equal(full.find('error').at(-1)?.data.error.code, 'invalid_public_request');
});
