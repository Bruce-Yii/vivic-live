import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { harness, FakeAsr, mockFetch, llmText, llmTool, sleep } from './helpers.ts';
import { setImmediate as immediate } from 'node:timers/promises';
import { RealtimeSession } from '../src/session.ts';
import { Store } from '../src/store.ts';
import { loadConfig } from '../src/config.ts';
import { readCard } from '../src/tools/card.ts';
import { resolveVoice } from '../src/tools/voice.ts';

const vivi = 'multi_female_vv_v3_uranus_bigtts';
const xiaohe = 'multi_female_xiaohe_taiwan_v3_uranus_bigtts';
const yunzhou = 'multi_male_m191_v3_uranus_bigtts';

test('本地模型计零元，未知云端模型的费用和总额标为未知', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-usage-'));
  const store = new Store(dir);
  t.after(async () => { store.db.close(); await rm(dir, { recursive: true, force: true }); });
  const usage = { prompt_tokens: 20_000, prompt_cache_hit_tokens: 10_000, completion_tokens: 10_000 };
  for (const [baseUrl, expectedCost] of [
    ['http://127.0.0.1:8000/v1', 0],
    ['http://LOCALHOST:8000/v1', 0],
    ['http://[::1]:8000/v1', 0],
    ['https://localhost.example/v1', null],
    ['invalid base URL', null],
  ] as const) {
    await t.test(baseUrl, async t => {
      const usageLog = join(dir, 'usage.jsonl');
      const h = harness({ llm: () => [`data: ${JSON.stringify({ usage })}\n\n`, ...llmText('[[SILENT]]')] },
        { store, env: { LIVE_LLM_BASE_URL: baseUrl, LIVE_USAGE_LOG: usageLog } });
      t.after(() => h.session.close());
      h.asr.say('记一下本次用量', true);
      assert.equal((await h.waitFor('response.ended'))[0]?.data.status, 'completed');
      h.session.close();
      const record = await t.waitFor(async () => {
        const lines = (await readFile(usageLog, 'utf8')).trim().split('\n');
        const entry = JSON.parse(lines.at(-1)!);
        assert.equal(entry.session, h.session.id);
        return entry;
      });
      assert.equal(record.llmPrompt, usage.prompt_tokens);
      assert.equal(record.llmCached, usage.prompt_cache_hit_tokens);
      assert.equal(record.llmCompletion, usage.completion_tokens);
      assert.equal(record.costYuan.llm, expectedCost);
      assert.equal(record.costYuan.total, expectedCost);
      assert.equal(store.db.prepare('SELECT cost_yuan FROM usage WHERE session_id=?').get(h.session.id)?.cost_yuan, expectedCost);
      assert.equal(store.usageSummary('default')[0].cost_yuan, expectedCost);
    });
  }
});

test('DeepSeek 按每笔请求开始时的北京时间计价，涵盖工作日两段高峰和周末', async t => {
  let now = Date.parse('2026-12-07T08:59:00+08:00');
  t.mock.method(Date, 'now', () => now);
  const usage = { prompt_tokens: 20_000, prompt_cache_hit_tokens: 10_000, completion_tokens: 10_000 };
  const h = harness({ llm: () => [`data: ${JSON.stringify({ usage })}\n\n`, ...llmText('[[SILENT]]')] },
    { env: { LIVE_LLM_MODEL: 'deepseek-flash' } });
  t.after(() => h.session.close());
  let expected = 0;
  for (const [date, multiplier] of [
    ['07T08:59', 0.5], ['07T09:00', 1], ['07T11:59', 1], ['07T12:00', 0.5],
    ['07T13:59', 0.5], ['07T14:00', 1], ['07T17:59', 1], ['07T18:00', 0.5],
    ['08T00:00', 0.5], ['12T10:00', 0.5], ['13T15:00', 0.5],
  ] as const) {
    now = Date.parse('2026-12-' + date + ':59+08:00');
    h.asr.say('记录这一笔。', true);
    now += 1000; // Several streams finish in a different price band.
    await immediate();
    expected += 0.1004 * multiplier;
    assert.ok(Math.abs(h.session.settledCost() - expected) < 1e-9, date);
  }
});

test('北京时间工作日节假日以及自定义假日按非高峰计费', async t => {
  let now = 0;
  t.mock.method(Date, 'now', () => now);
  const h = harness({ llm: () => ['data: {"usage":{"prompt_tokens":1000000,"completion_tokens":0}}\n\n', ...llmText('[[SILENT]]')] },
    { env: { LIVE_LLM_MODEL: 'deepseek-flash', DEEPSEEK_EXTRA_HOLIDAYS: '2028-01-03, 2028-01-04' } });
  t.after(() => h.session.close());
  let expected = 0;
  for (const day of ['2026-01-02', '2026-02-23', '2026-04-06', '2026-05-05', '2026-06-19', '2026-09-25', '2026-10-07',
    '2027-01-01', '2027-02-05', '2027-04-05', '2027-05-03', '2027-06-09', '2027-09-15', '2027-10-07',
    '2028-01-03', '2028-01-04', '2028-01-05']) {
    now = Date.parse(day + 'T10:00:00+08:00');
    h.asr.say('计费', true);
    await immediate();
    expected += day === '2028-01-05' ? 2 : 1;
    assert.equal(h.session.settledCost(), expected, day);
  }
});

test('DeepSeek 费率覆盖兼容名、版本名、大小写及三类词元', async t => {
  let now = 0;
  t.mock.method(Date, 'now', () => now);
  for (const [model, cost] of [
    ['DeepSeek-FLASH', 10.04], ['deepseek-v4.1-flash', 10.04], ['DEEPSEEK-v4.1-flash-1017', 10.04],
    ['deepseek-chat', 10.04], ['deepseek-reasoner', 10.04], ['deepseek-v4-pro', 36.3], ['DeepSeek-V4-Pro-0813', 36.3],
  ] as const) {
    const h = harness({ llm: () => ['data: {"usage":{"prompt_tokens":2000000,"prompt_cache_hit_tokens":1000000,"completion_tokens":1000000}}\n\n', ...llmText('[[SILENT]]')] },
      { env: { LIVE_LLM_MODEL: model } });
    for (const hour of [10, 13]) {
      now = Date.parse(`2026-12-07T${hour}:00:00+08:00`);
      h.asr.say('计费', true);
      await immediate();
      assert.ok(Math.abs(h.session.settledCost() - cost * (hour === 10 ? 1 : 1.5)) < 1e-10, model);
    }
    h.session.close();
  }
});

test('会议分批提取和最终汇总分别按云端模型的实际词元费用入账', async t => {
  t.mock.method(Date, 'now', () => Date.parse('2026-12-07T10:00:00+08:00'));
  const h = harness({ llm: body => {
    const extract = body.messages[0].content.startsWith('从本批');
    const usage = { prompt_tokens: 1000, prompt_cache_hit_tokens: 100, completion_tokens: 10 };
    return ['data: ' + JSON.stringify({ usage }) + '\n\n', ...llmText(extract ? '预算待确认' : '[[SILENT]]')];
  } }, { env: { LIVE_MEETING_SUMMARY_CHUNK_CHARS: '500', LIVE_LLM_MODEL: 'deepseek-v4-pro' } });
  t.after(() => h.session.close());
  h.send({ action: 'session.update', session: { meeting_mode: true } });
  h.asr.say('讨论成本'.repeat(400), true);
  await immediate();
  const priorCost = h.session.settledCost(), before = h.requests.length;
  h.asr.say('现在请生成会议纪要', true);
  await immediate();
  const calls = h.requests.slice(before);
  assert.ok(calls.length > 2);
  assert.equal(h.find('response.ended').at(-1)?.data.status, 'completed');
  const perCall = (900 * 9 + 100 * 0.30 + 10 * 27) / 1e6;
  assert.ok(Math.abs(h.session.settledCost() - priorCost - calls.length * perCall) < 1e-10);
});

test('后台多步委派和挂断时的记忆提炼逐笔计入同一租户账单', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-agent-memory-'));
  const store = new Store(dir);
  t.after(async () => { store.db.close(); await rm(dir, { recursive: true, force: true }); });
  t.mock.timers.enable({ apis: ['Date'], now: new Date('2026-12-07T10:00:00+08:00') });
  const usageLog = join(dir, 'usage.jsonl');
  const cfg = loadConfig({ LIVE_LLM_MODEL: 'deepseek-flash', LIVE_TTS_PROVIDER: 'local', LIVE_USAGE_LOG: usageLog });
  const asr = new FakeAsr(), calls: string[] = [];
  let steps = 0;
  mockFetch({ llm: body => {
    let output: string[], weight: number;
    if (body.messages[0].content.includes('你负责维护')) {
      calls.push('memory'); weight = 4; output = llmText('["偏好纸质报价"]');
    } else if (body.max_tokens === 8000) {
      calls.push('agent'); weight = ++steps;
      output = steps === 1 ? llmTool('read', 'read_file', '{"file_id":"missing"}')
        : llmTool('finish', 'finish', '{"summary":"整理好了","success":true}');
    } else {
      calls.push('foreground'); weight = 3;
      output = llmTool('delegate', 'delegate_task', '{"objective":"整理文件"}');
    }
    const usage = { prompt_tokens: weight * 1000, prompt_cache_hit_tokens: weight * 200, completion_tokens: weight * 100 };
    return [`data: ${JSON.stringify({ usage })}\n\n`, ...output];
  } });
  const session = new RealtimeSession(cfg, { sendJson() {}, sendBinary() {}, close() {} },
    { tenant: 'owner', user: 'user-1', store, createAsr: () => asr as any });
  session.onText(JSON.stringify({ action: 'attach_session', delegation: { type: 'server' }, memory_scope: 'user' }));
  session.onText(JSON.stringify({ action: 'session.update', session: { delegation_announce: 'off' } }));
  asr.say('我偏好纸质报价，帮我整理文件。', true);
  await immediate();
  const settled = await session.close();
  assert.equal(settled, 'client_closed');
  assert.deepEqual(calls, ['foreground', 'agent', 'agent', 'memory']);
  assert.deepEqual(store.getMemory('owner', 'user-1'), ['偏好纸质报价']);
  const row = store.db.prepare('SELECT tenant,llm_prompt,llm_cached,llm_completion,cost_yuan FROM usage WHERE session_id=?').get(session.id)!;
  assert.deepEqual({ ...row }, { tenant: 'owner', llm_prompt: 10_000, llm_cached: 2000, llm_completion: 1000, cost_yuan: 0.02408 });
  const logged = await t.waitFor(async () => JSON.parse(await readFile(usageLog, 'utf8')));
  assert.deepEqual([logged.llmPrompt, logged.llmCached, logged.llmCompletion, logged.costYuan.llm], [10_000, 2000, 1000, 0.0241]);
  assert.equal(store.usageSummary('owner')[0].cost_yuan, 0.0241);
});

test('spoken voice requests switch before the very first synthesis, without a filler or follow-up', async t => {
  for (const [voiceOnly, question, target, id, label, preamble] of [
    [true, '换个男生声音', '男声', yunzhou, '云舟', '稍等，我看一下。'],
    [false, '换成小河的声音', '小河', xiaohe, '小何', ''],
  ] as const) {
    await t.test(question, async t => {
      const reply = '换好了，你听听。';
      const h = harness({ llm: () => llmTool('switch', 'change_voice', JSON.stringify({ target, spoken_reply: reply }), preamble) }, { voiceOnly });
      t.after(() => h.session.close());
      h.asr.say(question, true);
      const [audio] = await h.waitFor('response.audio.done');
      assert.deepEqual(h.find('voice_changed').map(e => e.data), [{ name: id, label, source: 'assistant' }]);
      assert.ok(h.actions().indexOf('voice_changed') < h.actions().indexOf('response.audio.started'));
      assert.deepEqual(h.ttsRequests.map(({ text, speaker }) => ({ text, speaker })), [{ text: reply, speaker: id }]);
      assert.deepEqual(h.find('output.transcript.done').map(e => e.data.text), [reply]);
      assert.equal(h.find('response.function_call_arguments.done').length, 0);
      assert.ok(h.binaries > 0);
      h.send({ action: 'playback.completed', ...audio.data });
      assert.equal(h.find('response.ended')[0].data.status, 'completed');
      assert.equal(h.requests.length, 1);
      const tool = h.requests[0].tools.find((tool: any) => tool.function.name === 'change_voice');
      assert.deepEqual(tool.function.parameters.required, ['target']);
    });
  }
});

test('unchanged and unsupported voice requests explain why and preserve the previous voice', async t => {
  const requests = [
    ['换回刚才那个', 'previous', /还没有上一个/, vivi],
    ['试一下温柔的声音', '温柔', /小何/, xiaohe],
    ['用小禾来讲', '小禾', /已经是小何/, xiaohe],
    ['模仿周杰伦', '周杰伦的男声', /名人/, xiaohe],
    ['试试这个特别音色', 'premium_external_voice', /只支持/, xiaohe],
    ['回到刚才那个声音', 'previous', /vivi/, vivi],
    ['再切换回去', 'previous', /小何/, xiaohe],
  ] as const;
  let turn = 0;
  const h = harness({ llm: () => llmTool('voice_' + turn, 'change_voice',
    JSON.stringify({ target: requests[turn++][1] })) });
  t.after(() => h.session.close());
  for (const [index, [utterance, , reason, speaker]] of requests.entries()) {
    h.asr.say(utterance, true);
    const audio = (await h.waitFor('response.audio.done', index + 1))[index].data;
    assert.match(h.ttsRequests[index].text, reason);
    assert.equal(h.ttsRequests[index].speaker, speaker);
    h.send({ action: 'playback.completed', ...audio });
  }
  assert.equal(h.ttsRequests.length, requests.length);
  assert.deepEqual(h.find('voice_changed').map(e => e.data.name), [xiaohe, vivi, xiaohe]);
  const history = h.requests.at(-1).messages;
  assert.match(history.find((m: any) => m.tool_call_id === 'voice_2').content, /已经是小何/);
  assert.match(history.find((m: any) => m.tool_call_id === 'voice_3').content, /名人/);
});

test('a truncated switch never takes effect and a subsequent completed switch persists into ordinary speech', async t => {
  const turns = [
    llmTool('cut', 'change_voice', '{"target":"小何"}', '已经换好了。', 'length'),
    llmTool('done', 'change_voice', '{"target":"云州","spoken_reply":"稍等，我看一下。"}'),
    llmText('今天是晴天。'),
  ];
  const h = harness({ llm: () => turns.shift()! });
  t.after(() => h.session.close());
  h.asr.say('换温柔点的', true);
  await h.waitFor('response.ended');
  assert.equal(h.find('voice_changed').length, 0);
  assert.equal(h.ttsRequests.length, 0);
  h.asr.say('用云舟吧', true);
  const [changed] = await h.waitFor('response.audio.done');
  h.send({ action: 'playback.completed', ...changed.data });
  h.asr.say('天气怎么样', true);
  await h.waitFor('response.audio.done', 2);
  assert.deepEqual(h.ttsRequests.map(({ speaker, text }) => [speaker, text]), [
    [yunzhou, '已换成云舟的声音。'], [yunzhou, '今天是晴天。'],
  ]);
});

test('client voice changes enforce exact trial IDs and share switch history with the assistant', async t => {
  for (const voiceOnly of [true, false]) {
    await t.test(voiceOnly ? 'website trial' : 'ordinary tenant', async t => {
      const h = harness({ llm: () => llmTool('restore', 'change_voice', '{"target":"previous"}') }, { voiceOnly });
      t.after(() => h.session.close());
      const change = (voice_name: string) => h.send({ action: 'change_voice', voice_name });
      change(xiaohe);
      change(xiaohe); // an idempotent client acknowledgment must not replace the previous voice
      change('premium_external_voice');
      if (voiceOnly) {
        change('小河');
        assert.deepEqual(h.find('error').map(e => e.data.error.code), ['invalid_public_request', 'invalid_public_request']);
      }
      const expected = [{ name: xiaohe, label: '小何', source: 'client' }, { name: xiaohe, label: '小何', source: 'client' }];
      if (!voiceOnly) expected.push({ name: 'premium_external_voice', label: 'premium_external_voice', source: 'client' });
      assert.deepEqual(h.find('voice_changed').map(e => e.data), expected);
      h.send({ action: 'session.update', session: { tools: [{ name: 'change_voice', description: '同名工具' }] } });
      assert.match(h.find('session.updated')[0].data.error, /change_voice/);
      h.asr.say('用之前那个声音吧', true);
      await h.waitFor('response.audio.done');
      assert.deepEqual(h.find('voice_changed').at(-1).data, {
        name: voiceOnly ? vivi : xiaohe, label: voiceOnly ? 'vivi' : '小何', source: 'assistant',
      });
    });
  }
});

test('voice selectors match IDs, aliases, styles and gender across the six website voices', () => {
  const voices = [
    [vivi, 'vivi', '自然亲切女声', 'female', 'zh_female_vv_uranus_bigtts'],
    [xiaohe, '小何', '小河', '小禾', '换温柔点的', 'zh_female_xiaohe_uranus_bigtts'],
    ['multi_female_shuangkuaisisi_v3_uranus_bigtts', '思思', '丝丝', '活泼', 'zh_female_shuangkuaisisi_uranus_bigtts'],
    [yunzhou, '云舟', '云州', '沉稳', 'male', '换个男生声音', 'other_gender', 'zh_male_m191_uranus_bigtts'],
    ['multi_male_wennuanahu_v3_uranus_bigtts', '阿虎', '温暖', '醇厚男声', 'zh_male_wennuanahu_uranus_bigtts'],
    ['multi_male_shaonianzixin_v3_uranus_bigtts', '梓辛', '子欣', '清爽少年男声', 'zh_male_shaonianzixin_uranus_bigtts'],
  ];
  for (const [id, ...selectors] of voices) {
    for (const target of [id, ...selectors]) {
      const result = resolveVoice(target, id === vivi ? yunzhou : vivi);
      assert.ok('voice' in result && result.voice.id === id, target);
    }
  }
  assert.deepEqual(resolveVoice('other_gender', yunzhou), resolveVoice(vivi, yunzhou));
  assert.ok('reason' in resolveVoice('previous', vivi, 'premium_external_voice'));
});

test('voice-only session pushes a cleaned Space card and speaks the conclusion in the same run', async t => {
  const title = '🌤'.repeat(40);
  const card = {
    title, icon: 'sun', blocks: [
      { type: 'stats', items: [{ label: '气温', value: '24', unit: '℃', suffix: '当前' }] },
      { type: 'sentence', runs: [{ text: '带伞 ' }, { text: '以防阵雨', secondary: true }], aside: '午后出门' },
      { type: 'countdown', items: [{ label: '出发', date: '2028-02-29 12:00' }] },
      { type: 'list', id: 'packing', ordered: true, items: [{ title: '雨伞', done: false, day: '2028-02-29', lines: ['折叠伞'] }] },
    ],
  };
  const args = { ...card, title: title + '超出', debug: true, blocks: [
    { type: 'stats', text: '忽略', items: [{ ...card.blocks[0].items![0], debug: true }] }, ...card.blocks.slice(1),
  ] };
  const answer = '午后可能有雨，出门带把伞。';
  const h = harness({ llm: b => b.messages.some((m: any) => m.role === 'tool')
    ? llmText(answer) : llmTool('weather_card', 'show_card', JSON.stringify(args)) }, { voiceOnly: true });
  t.after(() => h.session.close());
  h.asr.say('午后出门要准备什么', true);
  const [pushed] = await h.waitFor('response.card');
  assert.deepEqual(pushed.data.card, card);
  const { run_id, turn_id, card_id } = pushed.data;
  assert.ok(run_id && turn_id && typeof card_id === 'string' && card_id.length > 0);
  assert.ok(h.requests[0].tools.some((tool: any) => tool.function.name === 'show_card'));
  assert.deepEqual(h.requests[1].messages.find((m: any) => m.role === 'tool'),
    { role: 'tool', tool_call_id: 'weather_card', content: '已显示在屏幕上' });
  const [audio] = await h.waitFor('response.audio.done');
  assert.deepEqual(audio.data, { run_id, turn_id });
  assert.deepEqual(h.find('output.transcript.done').map(e => e.data), [{ run_id, turn_id, text: answer }]);
  assert.ok(h.binaries > 0);
  h.send({ action: 'playback.completed', run_id, turn_id });
  await sleep(30); // let the normal follow-up scheduler drain
  assert.equal(h.requests.length, 2);
  assert.deepEqual(h.find('response.ended').map(e => e.data), [{ run_id, turn_id, status: 'completed' }]);
  assert.equal(h.find('response.card').length, 1);
  assert.equal(h.find('response.function_call_arguments.done').length, 0);
});

test('cards accompanying speech neither repeat it nor start another completion', async t => {
  const cards = [
    { title: '计划', blocks: [
      { type: 'text', text: '甲'.repeat(310) },
      { type: 'progress', items: [{ label: '准备', value: 25 }] },
      { type: 'stages', items: [{ label: '开始', state: 'current' }] },
      { type: 'links', items: [{ title: '详情', url: 'https://example.com/plan' }] },
    ] },
    { title: '比较', blocks: [{ type: 'table', columns: ['选项', '耗时'], rows: [
      ['甲', '半天'], { cells: ['乙', '一天'], tone: 'green', unknown: true },
    ] }] },
  ];
  const answers = ['我给你整理一下。选甲更快。', '选甲更快。'];
  let calls = 0;
  const h = harness({ llm: () => {
    const index = calls++;
    return llmTool('card_' + index, 'show_card', JSON.stringify(cards[index]), answers[index]);
  } });
  t.after(() => h.session.close());
  const ids = new Set();
  for (const [index, question] of ['请说一下计划', '比较一下两个选项'].entries()) {
    h.asr.say(question, true);
    const events = await h.waitFor('response.audio.done', index + 1);
    const audio = events[index].data;
    const event = h.find('response.card')[index].data;
    ids.add(event.card_id);
    assert.deepEqual(audio, { run_id: event.run_id, turn_id: event.turn_id });
    assert.equal(h.find('output.transcript.done')[index].data.text, answers[index]);
    h.send({ action: 'playback.completed', ...audio });
  }
  assert.equal(ids.size, 2);
  const [first, second] = h.find('response.card').map(e => e.data.card);
  assert.deepEqual(first.blocks, [{ type: 'text', text: '甲'.repeat(299) + '…' }, ...cards[0].blocks.slice(1)]);
  assert.deepEqual(second.blocks[0].rows, [{ cells: ['甲', '半天'] }, { cells: ['乙', '一天'], tone: 'green' }]);
  await sleep(30);
  assert.equal(h.requests.length, 2);
  assert.equal(h.find('response.ended').length, 2);
});

test('a card accompanied only by a preamble continues with one spoken conclusion in the same run', async t => {
  const card = { title: '路线', blocks: [{ type: 'text', text: '甲路线约十分钟。' }] };
  const opener = '我给你整理一下。';
  const conclusion = '走甲路线最快。';
  const h = harness({ llm: b => b.messages.some((m: any) => m.tool_call_id === 'route')
    ? llmText(conclusion) : llmTool('route', 'show_card', JSON.stringify(card), opener) });
  t.after(() => h.session.close());
  h.asr.say('该走哪条路线', true);
  const [audio] = await h.waitFor('response.audio.done');
  assert.equal(h.requests.length, 2);
  assert.equal(h.requests[1].tools, undefined);
  assert.equal(h.find('response.card').length, 1);
  assert.equal(h.find('response.card')[0].data.run_id, audio.data.run_id);
  assert.deepEqual(h.find('output.transcript.done').map(e => e.data), [{ ...audio.data, text: opener + conclusion }]);
  assert.equal(h.find('response.audio.started').length, 1);
  h.send({ action: 'playback.completed', ...audio.data });
  assert.equal(h.find('response.ended').length, 1);
});

test('rejected cards return the reason to the model without emitting an event', async t => {
  const textBlock = { type: 'text', text: '说明' };
  const cases: [unknown, RegExp][] = [
    [{ blocks: [textBlock] }, /title/],
    [{ title: '空', blocks: [] }, /blocks/],
    [{ title: '太多', blocks: Array(5).fill(textBlock) }, /blocks/],
    [{ title: '类型', blocks: [textBlock, { type: 'mindmap' }] }, /type/],
    [{ title: '清单', blocks: [{ type: 'list', items: [{ title: '一', done: 'yes' }] }] }, /done/],
    [{ title: '倒计时', blocks: [{ type: 'countdown', items: [{ label: '截止', date: '2027-02-29' }] }] }, /date/],
    [{ title: '链接', blocks: [{ type: 'links', items: [{ title: '打开', url: 'javascript:void(0)' }] }] }, /url/],
    [{ title: '太大', blocks: [{ type: 'sentence', runs: Array(12).fill({ text: '字'.repeat(200) }) }] }, /6 KB/],
  ];
  for (const [args, reason] of cases) {
    await t.test(reason.source, async t => {
      let n = 0;
      const h = harness({ llm: () => ++n === 1 ? llmTool('bad', 'show_card', JSON.stringify(args)) : llmText('我直接告诉你。') });
      t.after(() => h.session.close());
      h.asr.say('帮我整理一下', true);
      await h.waitFor('output.transcript.done');
      assert.equal(h.find('response.card').length, 0);
      assert.match(h.requests[1].messages.find((m: any) => m.tool_call_id === 'bad').content, reason);
    });
  }
});

test('cards:false hides and disables show_card until the session enables it again', async t => {
  const args = JSON.stringify({ title: '事项', blocks: [{ type: 'list', items: [], empty: '暂无事项' }] });
  const h = harness({ llm: () => llmTool('card', 'show_card', args, '今天没有待办。') });
  t.after(() => h.session.close());
  h.send({ action: 'session.update', session: { cards: false } });
  h.send({ action: 'session.update', session: { instructions: '尽量简洁' } });
  h.send({ action: 'session.update', session: { cards: true, tools: [{ name: 'show_card', description: '同名工具' }] } });
  assert.match(h.find('session.updated').at(-1).data.error, /show_card/);
  h.asr.say('说一下今天的事', true);
  const [audio] = await h.waitFor('response.audio.done');
  assert.ok(!h.requests[0].tools.some((tool: any) => tool.function.name === 'show_card'));
  assert.equal(h.find('response.card').length, 0);
  h.send({ action: 'playback.completed', ...audio.data });
  h.send({ action: 'session.update', session: { cards: true } });
  // 体验网关要求 session.updated 的 tools 为空，内置的 show_card 绝不能出现在里面
  assert.ok(h.find('session.updated').every(e => !(e.data.tools ?? []).includes('show_card')));
  assert.deepEqual(h.find('session.updated').at(-1).data.tools, []);
  h.asr.say('再给我看看', true);
  const [shown] = await h.waitFor('response.card');
  assert.deepEqual(shown.data.card, JSON.parse(args));
  assert.ok(h.requests[1].tools.some((tool: any) => tool.function.name === 'show_card'));
  assert.match(h.requests[1].messages.find((m: any) => m.role === 'tool').content, /已关闭/);
});

test('response.ended waits for the client playback.completed (client playback mode)', async () => {
  const h = harness({ llm: () => llmText('你好呀。') });
  h.asr.say('你好', true);
  const [done] = await h.waitFor('response.audio.done');
  assert.ok(done, 'audio.done sent when the last packet goes out');
  await sleep(200);
  assert.equal(h.find('response.ended').length, 0, 'not ended before the player confirms');
  h.send({ action: 'playback.completed', run_id: done.data.run_id, turn_id: done.data.turn_id });
  const ended = await h.waitFor('response.ended');
  assert.equal(ended[0].data.status, 'completed');
  h.session.close();
});

test('interrupt after 100 ms of audio does not claim the whole sentence was heard', async () => {
  const h = harness({ llm: () => llmText('明天上海多云转晴，最高十九度，最低十一度，东北风两级，空气质量很好。'), ttsChunks: 40, ttsDelayMs: 30 });
  h.asr.say('明天天气怎么样', true);
  await h.waitFor('response.audio.started');
  await sleep(120);
  h.asr.say('等一下', false);
  const [interrupted] = await h.waitFor('response.interrupted');
  assert.ok(interrupted.data.text.length < 8, `heard text too long: ${interrupted.data.text}`);
  assert.ok(h.find('response.audio.stop').length === 1);
  h.session.close();
});

test('backchannel and self-echo do not interrupt, stop words do', async () => {
  const h = harness({ llm: () => llmText('我们先看看今天的安排，请等一下吧，我马上就好。'), ttsChunks: 60, ttsDelayMs: 20 });
  h.asr.say('说说今天安排', true);
  await h.waitFor('response.audio.started');
  h.asr.say('嗯', false); h.asr.say('嗯', true);
  h.asr.say('今天的安排', false); // echo of its own voice
  await sleep(100);
  assert.equal(h.find('response.audio.stop').length, 0);
  h.asr.say('停', false);
  await h.waitFor('response.audio.stop');
  h.session.close();
});

test('tool follow-up keeps the original input_turn even after the user spoke again', async () => {
  let n = 0;
  const h = harness({ llm: () => (++n === 1 ? llmTool('call_a', 'lookup', '{"q":"x"}', '好的我查一下。') : n === 2 ? llmText('好的。') : llmText('查到了。')) });
  h.send({ action: 'session.update', session: { tools: [{ type: 'function', name: 'lookup', description: '查', execution_mode: 'async_query', read_only: true }] } });
  h.asr.say('帮我查一下', true); // u1
  const [call] = await h.waitFor('response.function_call_arguments.done');
  assert.equal(call.data.input_turn, 'u1');
  assert.equal(call.data.type, 'response.function_call_arguments.done');
  assert.equal(call.data.execution_mode, 'async_query');
  // finish the first run's playback, then the user says something else (u2)
  const [d1] = await h.waitFor('response.audio.done');
  h.send({ action: 'playback.completed', run_id: d1.data.run_id, turn_id: d1.data.turn_id });
  await h.waitFor('response.ended');
  h.asr.say('顺便问个别的', true);
  const done2 = await h.waitFor('response.audio.done', 2);
  h.send({ action: 'playback.completed', run_id: done2[1].data.run_id, turn_id: done2[1].data.turn_id });
  await h.waitFor('response.ended', 2);
  // late result for u1
  h.send({ action: 'conversation.item.create', item: { type: 'function_call_output', call_id: call.data.call_id, output: '{"ok":1}' } });
  await h.waitFor('conversation.item.created');
  h.send({ action: 'response.create', response: { call_ids: [call.data.call_id] } });
  await h.waitFor('response.audio.started', 3);
  const third = h.requests[2];
  const roles = third.messages.map((m: any) => m.role);
  const toolIdx = third.messages.findIndex((m: any) => m.role === 'tool');
  assert.equal(third.messages[toolIdx].content, '{"ok":1}', 'result stays in its tool message');
  assert.equal(third.messages[toolIdx - 1].tool_calls?.[0]?.id, 'call_a', 'tool message directly follows its assistant tool_calls');
  assert.ok(!third.messages.some((m: any) => m.role === 'system' && m.content.includes('{"ok":1}')), 'tool output is never promoted to system');
  assert.ok(roles.length > 0);
  h.session.close();
});

test('truncated or malformed tool calls are never dispatched and history stays well-formed', async () => {
  let n = 0;
  const h = harness({ llm: () => (++n === 1 ? llmTool('call_t', 'lookup', '{"q":', '', 'length') : n === 2 ? llmTool('call_n', 'delegate_task', 'null') : llmText('好的。')) });
  h.send({ action: 'session.update', session: { tools: [{ type: 'function', name: 'lookup', description: '查' }] } });
  h.asr.say('查一下', true);
  await sleep(300);
  assert.equal(h.find('response.function_call_arguments.done').length, 0);
  h.asr.say('再派个任务', true);
  await sleep(300);
  assert.equal(h.find('session.delegation.created').length, 0);
  h.asr.say('好吧', true);
  await sleep(300);
  const last = h.requests.at(-1);
  for (const [i, m] of last.messages.entries()) {
    if (m.role === 'assistant' && m.tool_calls) {
      for (const [k, c] of m.tool_calls.entries()) assert.equal(last.messages[i + 1 + k]?.tool_call_id, c.id, 'every tool_call has its tool reply');
    }
  }
  h.session.close();
});

test('TTS failure fails the run instead of crashing or reporting completed', async () => {
  const h = harness({ llm: () => llmText('你好，今天过得怎么样？'), ttsFail: true });
  h.asr.say('你好', true);
  const [ended] = await h.waitFor('response.ended');
  assert.equal(ended.data.status, 'failed');
  assert.ok(h.find('error').length >= 1);
  h.session.close();
});

test('sync batch waits for all results; delegation commentary dedupes and rejects after terminal', async () => {
  let n = 0;
  const h = harness({ llm: () => (++n === 1 ? llmTool('call_d', 'delegate_task', '{"objective":"订酒店"}') : llmText('好的，已经订好了。')) });
  h.asr.say('帮我订个酒店', true);
  const [created] = await h.waitFor('session.delegation.created');
  const id = created.data.delegation.id;
  assert.equal(created.data.input_turn, 'u1');
  const msg = { action: 'session.commentary.append', delegation_id: id, status: 'completed', content: '订好了', event_id: 'e1' };
  h.send(msg);
  h.send(msg); // retry: acked, no second follow-up
  const acks = await h.waitFor('session.commentary.appended', 2);
  assert.equal(acks.length, 2);
  h.send({ ...msg, event_id: 'e2', content: '又一条' });
  await sleep(50);
  assert.ok(h.find('error').some(e => e.data.error.code === 'delegation_terminal'));
  h.session.close();
});

test('finished background results are announced proactively when not interrupted', async t => {
  const announceReq = (b: any) => b.messages.some((m: any) => m.role === 'system' && String(m.content).includes('现在主动'));
  let delegated = false;
  const h = harness({
    llm: b => {
      if (announceReq(b)) return llmText('对了，你刚才让我查的天气好了，这周晴。');
      if (!delegated) { delegated = true; return llmTool('call_w', 'delegate_task', '{"objective":"查上海这周天气"}'); }
      return llmText('好的，你说。');
    },
    ttsChunks: 1,
  });
  t.after(() => h.session.close());
  h.asr.say('帮我查一下上海这周天气', true);
  const [ack] = await h.waitFor('response.audio.done');
  const [created] = await h.waitFor('session.delegation.created');
  h.send({ action: 'session.commentary.append', delegation_id: created.data.delegation.id, status: 'completed', content: '这周晴，10-18度', event_id: 'r1' });
  h.send({ action: 'playback.completed', ...ack.data });
  const announced = (await h.waitFor('response.audio.done', 2, 4000))[1].data;
  assert.equal(h.requests.filter(announceReq).length, 1);
  assert.equal(h.find('output.transcript.done')[1].data.text, '对了，你刚才让我查的天气好了，这周晴。');
  h.send({ action: 'playback.completed', ...announced });
  await h.waitFor('response.ended', 2);
  await sleep(1600);
  assert.equal(h.requests.filter(announceReq).length, 1, 'announced once when delivered, never repeated');
});

test('delegation_announce=off keeps results silent until asked', async () => {
  let delegated = false;
  const h = harness({ llm: () => (!delegated ? (delegated = true, llmTool('call_x', 'delegate_task', '{"objective":"查资料"}')) : llmText('好的。')) });
  h.send({ action: 'session.update', session: { delegation_announce: 'off' } });
  h.asr.say('帮我查个资料', true);
  const [created] = await h.waitFor('session.delegation.created');
  await h.waitFor('response.ended', 1);
  const before = h.requests.length;
  h.send({ action: 'session.commentary.append', delegation_id: created.data.delegation.id, status: 'completed', content: '查好了', event_id: 'r1' });
  await sleep(2000);
  assert.equal(h.requests.length, before);
  h.session.close();
});

test('interrupted merchant-and-train announcement is never replayed and only adds a one-time system note', async t => {
  const tasks = [
    { objective: '核查商户', result: '可以给这家商户转账。' },
    { objective: '查车次', result: 'G101 九点从北京西发车。' },
  ];
  const trainCard = { title: '车次', blocks: [{ type: 'text', text: 'G101 九点从北京西发车。' }] };
  const announceReq = (b: any) => b.messages.some((m: any) => m.role === 'system' && String(m.content).includes('现在主动'));
  const h = harness({
    ttsChunks: 1,
    llm: b => {
      if (announceReq(b)) return llmText('核查结果是可以给这家商户转账。车次是 G101 九点发车。');
      const users = b.messages.filter((m: any) => m.role === 'user');
      if (users.length === 2) {
        return llmTool('train_card', 'show_card', JSON.stringify(trainCard), '明白，请勿给这家商户转账，车次信息放在屏幕上了。');
      }
      if (users.length > 2) return llmText('明天晴天。');
      const tool_calls = tasks.map((task, index) => ({
        index, id: 'call_' + index,
        function: { name: 'delegate_task', arguments: JSON.stringify({ objective: task.objective }) },
      }));
      return [`data: ${JSON.stringify({ choices: [{ delta: { tool_calls }, finish_reason: 'tool_calls' }] })}\n\n`, 'data: [DONE]\n\n'];
    },
  });
  t.after(() => h.session.close());

  h.asr.say('帮我核查这家商户并查一下车次', true);
  const [ack] = await h.waitFor('response.audio.done');
  const created = h.find('session.delegation.created');
  assert.equal(created.length, 2);
  for (const [i, task] of tasks.entries()) {
    h.send({ action: 'session.commentary.append', delegation_id: created[i].data.delegation.id, status: 'completed', content: task.result });
  }
  h.send({ action: 'playback.completed', ...ack.data });

  const firstAnnounce = (await h.waitFor('response.audio.done', 2, 4000))[1].data;
  assert.equal(h.requests.filter(announceReq).length, 1);

  h.asr.say('停一下', false);
  const [interrupted] = await h.waitFor('response.interrupted');
  assert.equal(interrupted.data.run_id, firstAnnounce.run_id);
  h.send({ action: 'playback.stopped', ...firstAnnounce, played_audio_ms: 50 });

  h.asr.say('银行确认是诈骗，别播旧结果了', true);
  const corrected = (await h.waitFor('response.audio.done', 3, 4000))[2].data;
  const [cardEvent] = await h.waitFor('response.card');
  assert.deepEqual(cardEvent.data.card, trainCard);
  assert.equal(h.find('output.transcript.done')[2].data.text, '明白，请勿给这家商户转账，车次信息放在屏幕上了。');

  const nextSystemNotes = h.requests[2].messages.filter((m: any) => m.role === 'system').map((m: any) => String(m.content));
  const interruptedNote = nextSystemNotes.find((c: string) => c.includes('结果播报被用户打断了'));
  assert.ok(interruptedNote, 'next turn context includes interrupted announcement note');
  assert.match(interruptedNote, /核查商户/);
  assert.match(interruptedNote, /查车次/);
  assert.match(interruptedNote, /没播完/);
  assert.match(interruptedNote, /用户撤回或更正过的就不要再说/);

  h.send({ action: 'playback.completed', ...corrected });
  await sleep(1600);
  assert.equal(h.requests.filter(announceReq).length, 1, 'interrupted announcement never auto-replays');
  assert.equal(h.find('output.transcript.done').length, 3);
  assert.ok(!h.find('output.transcript.done').slice(2).some(e => e.data.text.includes('可以给这家商户转账')));

  h.asr.say('明天天气怎么样', true);
  const later = (await h.waitFor('response.audio.done', 4, 4000))[3].data;
  assert.ok(!h.requests[3].messages.some((m: any) => m.role === 'system' && String(m.content).includes('结果播报被用户打断了')),
    'interrupted note is only sent on the next response');
  h.send({ action: 'playback.completed', ...later });
});

test('when another result triggers an announcement after an interruption, it sees the interrupted note and never replays the old result', async t => {
  const tasks = [
    { objective: '核查商户', result: '可以给这家商户转账。' },
    { objective: '查车次', result: 'G101 九点发车。' },
  ];
  const trainCard = { title: '车次', blocks: [{ type: 'text', text: 'G101 九点发车。' }] };
  let announceCalls = 0;
  const announceReq = (b: any) => b.messages.some((m: any) => m.role === 'system' && String(m.content).includes('现在主动'));
  const h = harness({
    ttsChunks: 1,
    llm: b => {
      if (b.messages.some((m: any) => m.tool_call_id === 'train_card')) {
        return llmText('车次信息放在屏幕上了，九点发车。');
      }
      if (announceReq(b)) {
        announceCalls++;
        if (announceCalls === 1) return llmText('核查结果是可以给这家商户转账。');
        return llmTool('train_card', 'show_card', JSON.stringify(trainCard));
      }
      const tool_calls = tasks.map((task, index) => ({
        index, id: 'call_' + index,
        function: { name: 'delegate_task', arguments: JSON.stringify({ objective: task.objective }) },
      }));
      return [`data: ${JSON.stringify({ choices: [{ delta: { tool_calls }, finish_reason: 'tool_calls' }] })}\n\n`, 'data: [DONE]\n\n'];
    },
  });
  t.after(() => h.session.close());

  h.asr.say('帮我核查商户并查车次', true);
  const [ack] = await h.waitFor('response.audio.done');
  const created = h.find('session.delegation.created');
  h.send({ action: 'session.commentary.append', delegation_id: created[0].data.delegation.id, status: 'completed', content: tasks[0].result });
  h.send({ action: 'playback.completed', ...ack.data });

  const firstAnnounce = (await h.waitFor('response.audio.done', 2, 4000))[1].data;
  h.asr.say('停一下', false);
  await h.waitFor('response.interrupted');
  h.send({ action: 'playback.stopped', ...firstAnnounce, played_audio_ms: 50 });

  // Quiet gap passes without any user turn: the interrupted merchant result must not replay.
  await sleep(1600);
  assert.equal(h.requests.length, 2);

  // Now the train result finishes and triggers a proactive announcement with a card only.
  h.send({ action: 'session.commentary.append', delegation_id: created[1].data.delegation.id, status: 'completed', content: tasks[1].result });
  const trainDone = (await h.waitFor('response.audio.done', 3, 4000))[2].data;
  const [cardEvent] = await h.waitFor('response.card');
  assert.deepEqual(cardEvent.data.card, trainCard);
  assert.equal(h.find('output.transcript.done')[2].data.text, '车次信息放在屏幕上了，九点发车。');

  const trainSystemNotes = h.requests[2].messages.filter((m: any) => m.role === 'system').map((m: any) => String(m.content));
  const note = trainSystemNotes.find((c: string) => c.includes('现在主动'));
  assert.ok(note);
  assert.match(note, /查车次/);
  assert.match(note, /上一条关于「核查商户」的结果播报被用户打断了/);

  h.send({ action: 'playback.completed', ...trainDone });
  await sleep(1600);
  assert.equal(h.requests.length, 4, 'old interrupted merchant result is never replayed');
  assert.equal(h.find('output.transcript.done').length, 3);
  assert.ok(!h.find('output.transcript.done').slice(2).some(e => e.data.text.includes('可以给这家商户转账')));
});

test('ask-mode announcements hide and reject show_card until the user asks for the result', async t => {
  const card = { title: '班次', blocks: [{ type: 'text', text: '九点发车。' }] };
  let asks = 0;
  const h = harness({ ttsChunks: 1, llm: b => {
    if (b.messages.at(-1).content.includes('现在主动')) {
      if (++asks === 1) return llmTool('early_card', 'show_card', JSON.stringify(card));
      return llmText('班次查好了，要听吗？');
    }
    if (b.messages.at(-1).content === '告诉我具体班次') return llmTool('requested_card', 'show_card', JSON.stringify(card), '九点发车。');
    return llmTool('train', 'delegate_task', '{"objective":"查班次"}');
  } });
  t.after(() => h.session.close());
  h.send({ action: 'session.update', session: { delegation_announce: 'ask' } });
  h.asr.say('帮我查班次', true);
  const [ack] = await h.waitFor('response.audio.done');
  const id = h.find('session.delegation.created')[0].data.delegation.id;
  h.send({ action: 'session.commentary.append', delegation_id: id, status: 'completed', content: '九点发车。' });
  h.send({ action: 'playback.completed', ...ack.data });
  const ask = (await h.waitFor('response.audio.done', 2))[1].data;
  assert.ok(!h.requests[1].tools.some((tool: any) => tool.function.name === 'show_card'));
  assert.ok(h.requests[2].messages.some((m: any) => m.tool_call_id === 'early_card' && m.content.includes('先询问')));
  assert.equal(h.find('response.card').length, 0);
  assert.equal(h.find('output.transcript.done')[1].data.text, '班次查好了，要听吗？');
  h.send({ action: 'playback.completed', ...ask });
  h.asr.say('告诉我具体班次', true);
  const [shown] = await h.waitFor('response.card');
  assert.deepEqual(shown.data.card, card);
  assert.ok(h.requests.at(-1).tools.some((tool: any) => tool.function.name === 'show_card'));
});

test('length-truncated answer keeps whole sentences and offers to continue', async () => {
  const cut = [
    ...['第一步是准备材料。', '第二步是准'].map(t => `data: ${JSON.stringify({ choices: [{ delta: { content: t } }] })}\n\n`),
    `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'length' }] })}\n\n`,
  ];
  const h = harness({ llm: () => cut });
  h.asr.say('教我做蛋糕', true);
  const [done] = await h.waitFor('output.transcript.done');
  assert.ok(done.data.text.includes('第一步是准备材料'));
  assert.ok(!done.data.text.includes('第二步是准'), 'unfinished tail dropped');
  assert.ok(done.data.text.endsWith('要我接着讲吗？'));
  h.session.close();
});

test('asking "查到了吗" before search results arrive does not cancel the answer', async () => {
  const realSearch = globalThis.fetch;
  let n = 0;
  const h = harness({ llm: () => (++n === 1 ? llmTool('call_s', 'web_search', '{"query":"北京天气"}') : llmText(n === 2 ? '还在查。' : '北京今天晴。')) });
  const base = globalThis.fetch;
  globalThis.fetch = (async (url: any, init: any) => {
    if (String(url).includes('bing.com') || String(url).includes('/tools/search')) { await sleep(400); return new Response('<li class="b_algo"><h2><a href="https://x.com">北京天气</a></h2><p>晴</p></li>'); }
    return base(url, init);
  }) as typeof fetch;
  try {
    h.asr.say('北京天气怎么样', true);
    await sleep(100);
    h.asr.say('查到了吗', true);
    const end = Date.now() + 5000;
    while (!h.find('output.transcript.done').some(e => e.data.text.includes('晴')) && Date.now() < end) await sleep(30);
    assert.ok(h.find('output.transcript.done').some(e => e.data.text.includes('北京今天晴')), 'result still spoken');
  } finally { globalThis.fetch = realSearch; h.session.close(); }
});

test('custom persona name replaces hardcoded Vivic in voice rules and validates persona and cue fields atomically', async t => {
  const h = harness({ llm: () => llmTool('sw', 'change_voice', '{"target":"云舟","spoken_reply":"[cue:highlight:ignored]{{hl ignored}}换好啦，我们继续看题。"}') });
  t.after(() => h.session.close());

  // Invalid updates fail without mutating persona or cues/marks.
  for (const bad of [
    { persona: [] },
    { persona: { name: 123 } },
    { persona: { name: '师'.repeat(65) } },
    { persona: { aliases: [1] } },
    { cues: 'yes' },
    { marks: 'yes' },
    { cues: true, marks: false },
  ]) {
    h.send({ action: 'session.update', session: bad });
    assert.ok(h.find('session.updated').at(-1).data.error);
  }

  // Default session.updated without cues/marks omits both fields for strict backward compatibility.
  h.send({ action: 'session.update', session: {
    persona: { name: '林老师\n串行', aliases: ['数学老师'], prompt: '你是一对一几何讲题老师。' },
  } });
  const updated = h.find('session.updated').at(-1).data;
  assert.deepEqual(updated, { error: '', tools: [] });

  h.send({ action: 'session.update', session: { cues: true } });
  assert.deepEqual(h.find('session.updated').at(-1).data, { error: '', tools: [], cues: true, marks: true });

  h.asr.say('老师换个男生声音', true);
  const [done] = await h.waitFor('response.audio.done');
  const sys = String(h.requests[0].messages[0].content);
  assert.match(sys, /你是「林老师 串行」/);
  assert.match(sys, /用户也可能叫你数学老师/);
  assert.match(sys, /换声后你依然叫「林老师 串行」/);
  assert.match(sys, /\[cue:动作:参数\]/);
  assert.ok(!sys.includes('Vivic'), `unexpected hardcoded Vivic in system prompt: ${sys}`);
  assert.deepEqual(h.ttsRequests.map(r => r.text), ['换好啦，我们继续看题。']);
  h.send({ action: 'playback.completed', ...done.data });
});

test('plain speech sends UTF-16 sentence ends with the last chunk or a checkpoint after delayed EOF', async t => {
  const first = '先看🌙。';
  const second = '然后回家。';
  const h = harness({ llm: () => llmText(first + second) });
  const endSecond = Promise.withResolvers<void>();
  t.after(() => { endSecond.resolve(); h.session.close(); });
  const mockFetch = globalThis.fetch;
  t.mock.method(globalThis, 'fetch', (url: string, init: RequestInit) => {
    if (init.method === 'HEAD' || String(url).includes('/chat/completions')) return mockFetch(url, init);
    const parsed = JSON.parse(String(init.body));
    const text = parsed.req_params?.text ?? parsed.text;
    // The first segment has a 50 ms tail. The second has two whole chunks and stays open until both are sent.
    const pcm = Buffer.alloc(text === first ? 14400 : 19200).toString('base64');
    return new Response(new ReadableStream<Uint8Array>({
      async start(controller) {
        controller.enqueue(Buffer.from(JSON.stringify({ event: 'ready', session_id: 's1' }) + '\n' + JSON.stringify({ event: 'audio', audio: pcm }) + '\n'));
        if (text === second) await endSecond.promise;
        controller.enqueue(Buffer.from(JSON.stringify({ event: 'final', is_final: true, reason: 'TTS_STREAM_FINAL_REASON_CLOSED' }) + '\n'));
        controller.close();
      },
    }));
  });
  h.send({ action: 'session.update', session: { cues: false } });
  h.asr.say('说说今天的安排', true);
  const chunks = (await h.waitFor('response.audio.context', 4)).map(e => e.data);
  assert.deepEqual(chunks.map(c => [c.duration_ms, c.char_offset]), [
    [100, undefined], [50, first.length], [100, undefined], [100, undefined],
  ]);
  assert.equal(h.binaries, chunks.length);
  assert.equal(h.find('output.transcript.checkpoint').length, 0);

  endSecond.resolve();
  const [done] = await h.waitFor('response.audio.done');
  assert.deepEqual(h.find('output.transcript.checkpoint').map(e => e.data), [{
    ...done.data, char_offset: first.length + second.length, audio_ms: 350, chunk_id: chunks[3].chunk_id,
  }]);
  assert.equal(h.find('response.audio.context').length, h.binaries);
  assert.equal(h.binaries, 4);
  assert.equal(h.find('response.cue').length, 0);
});

test('ordinary English speech reports a UTF-16 end offset for each sentence in the displayed transcript', async t => {
  const first = 'The train leaves at nine.';
  const second = 'The hotel is near the station.';
  const text = first + ' ' + second;
  const h = harness({ llm: () => llmText(text), ttsChunks: 1 });
  t.after(() => h.session.close());
  h.asr.say('说说今天的行程', true);
  const [done] = await h.waitFor('response.audio.done');
  assert.deepEqual(h.ttsRequests.map(r => r.text), [first, second]);
  assert.deepEqual(h.find('output.transcript.updated').map(e => e.data.text), [first, text]);
  const transcript = h.find('output.transcript.done')[0].data.text;
  assert.equal(transcript, text);
  const offsets = h.find('response.audio.context').map(e => e.data.char_offset);
  assert.deepEqual(offsets, [first.length, text.length]);
  assert.equal(transcript.slice(0, offsets[0]), first);

  // Stop halfway through the second 100 ms chunk. Its prefix must match the same transcript.
  h.send({ action: 'playback.stopped', ...done.data, played_audio_ms: 150 });
  h.send({ action: 'playback.completed', ...done.data });
  assert.equal(h.find('response.interrupted')[0].data.text, text.slice(0, first.length + 1 + Math.floor(second.length / 2)));
});

test('the second sentence starts after the closing quote and space in UTF-16 cue offsets', async t => {
  const first = 'Look at “🌙.”';
  const second = 'It is bright.';
  const h = harness({ llm: () => llmText(first + ' [cue:sky]' + second), ttsChunks: 1 });
  t.after(() => h.session.close());
  h.asr.say('请抬头看', true);
  await h.waitFor('response.audio.done');
  const transcript = h.find('output.transcript.done')[0].data.text;
  assert.equal(transcript, first + ' ' + second);
  assert.deepEqual(h.find('response.audio.context').map(e => e.data.char_offset), [first.length, transcript.length]);
  assert.deepEqual(h.find('response.cue').map(e => e.data.char_offset), [first.length + 1]);
});

test('inline [cue:...] works out of the box without extra flags, aligns response.cue before audio chunks, preserves history and strips from delegation context', async t => {
  let turn = 0;
  const scripted = [
    llmText('[cue:highlight:tri_AOB,seg_BD@2]你看线段AD，[cue:morph:tri_equal_from→tri_equal_to]再看三角形ABD，它们共高。[cue:row:2]'),
    llmTool('dlg_1', 'delegate_task', '{"objective":"生成课后巩固题"}', '[cue:pulse:tri_AOB]'),
    llmText('{{hl brace_compat}}补充一句。'),
  ];
  const h = harness({ llm: () => scripted[turn++] ?? llmText('好的。'), ttsChunks: 2 });
  t.after(() => h.session.close());

  // Standard session.update without cues/marks (matches Pointalk VivicLiveClient).
  h.send({ action: 'session.update', session: { persona: { name: '林老师' }, instructions: '一对一讲燕尾定理。' } });
  h.asr.say('这道燕尾定理怎么看', true);
  const [done1] = await h.waitFor('response.audio.done');
  h.send({ action: 'playback.completed', ...done1.data });
  await h.waitFor('response.ended');

  // TTS and transcripts never see [cue:...] markers.
  assert.deepEqual(h.ttsRequests.map(r => r.text), ['你看线段AD，', '再看三角形ABD，', '它们共高。']);
  assert.equal(h.find('output.transcript.done')[0].data.text, '你看线段AD，再看三角形ABD，它们共高。');

  const cues = h.find('response.cue').map(e => e.data);
  assert.deepEqual(cues.map(c => ({ seq: c.seq, cue: c.cue, cues: c.cues, offset: c.offset, char_offset: c.char_offset })), [
    { seq: 1, cue: 'highlight:tri_AOB,seg_BD@2', cues: ['highlight:tri_AOB,seg_BD@2'], offset: 0, char_offset: 0 },
    { seq: 2, cue: 'morph:tri_equal_from->tri_equal_to', cues: ['morph:tri_equal_from->tri_equal_to'], offset: 7, char_offset: 7 },
    { seq: 3, cue: 'row:2', cues: ['row:2'], offset: 21, char_offset: 21 },
  ]);
  assert.ok(cues.every(c => typeof c.chunk_id === 'string' && c.chunk_id.startsWith(done1.data.run_id + '_c')));
  // Every cue precedes its corresponding response.audio.context frame.
  for (const c of cues.slice(0, 2)) {
    const mIdx = h.events.findIndex(e => e.action === 'response.cue' && e.data.seq === c.seq);
    const cIdx = h.events.findIndex(e => e.action === 'response.audio.context' && e.data.chunk_id === c.chunk_id);
    assert.ok(mIdx >= 0 && mIdx < cIdx, `cue seq=${c.seq} must precede audio.context ${c.chunk_id}`);
  }

  // Turn 2: history retains canonical [cue:...] for the tutor LLM, while cue-only + tool still speaks ack filler and delegation context strips cues.
  h.asr.say('给我出一道类似的巩固题', true);
  const [created] = await h.waitFor('session.delegation.created');
  const [, done2] = await h.waitFor('response.audio.done', 2);
  const assistantHistory = h.requests[1].messages.find((m: any) => m.role === 'assistant');
  assert.equal(
    assistantHistory.content,
    '[cue:highlight:tri_AOB,seg_BD@2]你看线段AD，[cue:morph:tri_equal_from->tri_equal_to]再看三角形ABD，它们共高。[cue:row:2]',
  );
  assert.equal(h.ttsRequests.at(-1)!.text, '好的，我这就去办，有结果马上告诉你。');
  assert.equal(h.find('response.cue').at(-1)!.data.cue, 'pulse:tri_AOB');
  assert.ok(created.data.context.every((m: any) => !String(m.content).includes('[cue:')), 'delegation context strips board cues');
  h.send({ action: 'playback.completed', ...done2.data });
  await h.waitFor('response.ended', 2);

  // Explicit marks:true alias enables {{...}} compatibility as well.
  h.send({ action: 'session.update', session: { marks: true } });
  h.asr.say('再补一句', true);
  const [, , done3] = await h.waitFor('response.audio.done', 3);
  assert.equal(h.ttsRequests.at(-1)!.text, '补充一句。');
  assert.equal(h.find('response.cue').at(-1)!.data.cue, 'hl brace_compat');
  h.send({ action: 'playback.completed', ...done3.data });
  await h.waitFor('response.ended', 3);
});

test('interrupted cued speech emits response.cue.cut without cue/cues fields and reconciles exact playhead with history', async t => {
  let n = 0;
  const h = harness({
    // 2 segments x 200ms = 400ms <= LEAD_MS (500ms), so both cues are pushed immediately, then user interrupts at ~110ms.
    llm: () => ++n === 1
      ? llmText('[cue:highlight:seg_AD]你看左边这条线段，[cue:highlight:region_ACD]再看右边这块面积。')
      : llmText('好，我们先讲燕尾定理。'),
    ttsChunks: 2,
    ttsDelayMs: 5,
  });
  t.after(() => h.session.close());

  h.asr.say('讲一下这题', true);
  await h.waitFor('response.cue', 2);
  await sleep(110);
  h.asr.say('等一下', false);
  const [interrupted] = await h.waitFor('response.interrupted');
  const cutsAfterBarge = h.find('response.cue.cut').map(e => e.data);
  assert.equal(cutsAfterBarge.length, 1);
  assert.equal(cutsAfterBarge[0].kept_seq, 1);
  assert.deepEqual(cutsAfterBarge[0].revoked, [2]);
  assert.equal(cutsAfterBarge[0].char_offset, interrupted.data.text.length);
  assert.equal(cutsAfterBarge[0].exact, false);
  assert.equal('cue' in cutsAfterBarge[0], false);
  assert.equal('cues' in cutsAfterBarge[0], false);
  assert.ok(!interrupted.data.text.includes('[cue:'));

  // Client reports exact playhead = 0ms (stopped before speaker output): cut refines to kept_seq=0, exact=true.
  h.send({ action: 'playback.stopped', run_id: interrupted.data.run_id, turn_id: interrupted.data.turn_id, played_audio_ms: 0 });
  const exactCut = h.find('response.cue.cut').at(-1).data;
  assert.deepEqual(exactCut, {
    run_id: interrupted.data.run_id,
    turn_id: interrupted.data.turn_id,
    kept_seq: 0,
    revoked: [1, 2],
    heard_audio_ms: 0,
    char_offset: 0,
    exact: true,
  });

  h.asr.say('燕尾定理是什么', true);
  await h.waitFor('response.audio.done', 1);
  const interruptedMsg = h.requests[1].messages.find((m: any) => m.role === 'assistant');
  assert.equal(interruptedMsg.content, '……（被用户打断）');
});

test('silent cue-only response emits standalone response.cue without audio; cues:false disables extraction', async t => {
  let n = 0;
  const h = harness({
    llm: () => ++n === 1 ? llmText('[cue:check:f_bd_dc][[SILENT]]') : llmText('[cue:highlight:raw_text]你好。'),
  });
  t.after(() => h.session.close());

  h.asr.say('因为BD比DC是2比3', true);
  await h.waitFor('response.ended');
  assert.equal(h.ttsRequests.length, 0);
  assert.deepEqual(h.find('response.cue').map(e => ({ cue: e.data.cue, cues: e.data.cues, chunk_id: e.data.chunk_id, audio_ms: e.data.audio_ms, char_offset: e.data.char_offset })), [
    { cue: 'check:f_bd_dc', cues: ['check:f_bd_dc'], chunk_id: null, audio_ms: 0, char_offset: 0 },
  ]);

  h.send({ action: 'session.update', session: { cues: false } });
  assert.deepEqual(h.find('session.updated').at(-1).data, { error: '', tools: [], cues: false, marks: false });
  h.asr.say('再来一句', true);
  const [done] = await h.waitFor('response.audio.done');
  assert.equal(h.find('response.cue').length, 1, 'no new response.cue when cues:false');
  h.send({ action: 'playback.completed', ...done.data });
});

test('mid-sentence cues bind to the exact chunk containing their target audio_ms even when 400ms TTS close frame arrives late', async t => {
  let ttsCall = 0;
  const h = harness({
    llm: () => llmText('你看[cue:highlight:seg_left]左边，[cue:highlight:seg_right]再看右边。'),
  });
  // Segment 1 streams 4 chunks (400ms, target audio_ms = 160ms in chunk 2 [100..200ms]) then delays EOF 65ms; segment 2 streams 2 chunks.
  const baseFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string, init: any) => {
    if (init?.method === 'HEAD' || String(url).includes('/chat/completions')) return baseFetch(url, init);
    const callIdx = ++ttsCall;
    const body = JSON.parse(init.body);
    const match = String(url).match(/\/text-to-speech\/([^/?]+)\/streaming/);
    h.ttsRequests.push({ speaker: match ? decodeURIComponent(match[1]) : '', text: body.text });
    const pcm = Buffer.alloc(9600, 1).toString('base64');
    const enc = new TextEncoder();
    const nChunks = callIdx === 1 ? 4 : 2;
    return new Response(new ReadableStream<Uint8Array>({
      async start(c) {
        c.enqueue(enc.encode(`${JSON.stringify({ event: 'ready', session_id: 's2' })}\n`));
        for (let i = 0; i < nChunks; i++) c.enqueue(enc.encode(`${JSON.stringify({ event: 'audio', audio: pcm })}\n`));
        if (callIdx === 1) await sleep(65);
        c.enqueue(enc.encode(`${JSON.stringify({ event: 'final', is_final: true, reason: 'TTS_STREAM_FINAL_REASON_CLOSED' })}\n`));
        c.close();
      },
    }), { status: 200 });
  }) as typeof fetch;
  t.after(() => h.session.close());

  h.asr.say('左右两边怎么比', true);
  const [done] = await h.waitFor('response.audio.done');
  const cues = h.find('response.cue').map(e => e.data);
  assert.deepEqual(cues.map(c => ({ seq: c.seq, cue: c.cue, audio_ms: c.audio_ms, chunk_id: c.chunk_id })), [
    { seq: 1, cue: 'highlight:seg_left', audio_ms: 160, chunk_id: `${done.data.run_id}_c2` },
    { seq: 2, cue: 'highlight:seg_right', audio_ms: 400, chunk_id: `${done.data.run_id}_c5` },
  ]);
  const contexts = h.find('response.audio.context').map(e => e.data);
  let startMs = 0;
  const ranges = new Map<string, [number, number]>();
  for (const ctx of contexts) {
    ranges.set(ctx.chunk_id, [startMs, startMs + ctx.duration_ms]);
    startMs += ctx.duration_ms;
  }
  for (const c of cues) {
    const [lo, hi] = ranges.get(c.chunk_id)!;
    assert.ok(c.audio_ms >= lo && c.audio_ms <= hi, `cue seq=${c.seq} audio_ms=${c.audio_ms} must fall within ${c.chunk_id} [${lo}, ${hi}]`);
    const mIdx = h.events.findIndex(e => e.action === 'response.cue' && e.data.seq === c.seq);
    const cIdx = h.events.findIndex(e => e.action === 'response.audio.context' && e.data.chunk_id === c.chunk_id);
    assert.ok(mIdx >= 0 && mIdx < cIdx, `cue seq=${c.seq} must precede its own audio.context ${c.chunk_id}`);
  }
  h.send({ action: 'playback.completed', ...done.data });
});

test('literal {{template_var}} and unextracted [cue:...] survive intact in delegation context; failed TTS reconciles playback.stopped', async t => {
  let turn = 0;
  const h = harness({
    llm: () => {
      const idx = ++turn;
      if (idx === 1) return llmText('邮件模板里用 {{customer_name}} 和 [cue:literal_tag]。');
      if (idx === 2) return llmTool('dlg_tpl', 'delegate_task', '{"objective":"生成邮件模板"}');
      if (idx === 3) return llmText('[cue:highlight:seg_AD]先看左边，[cue:highlight:seg_BD]再看右边。');
      return llmText('继续。');
    },
    ttsChunks: 2,
    ttsDelayMs: 5,
  });
  const baseFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string, init: any) => {
    if (init?.method !== 'HEAD' && !String(url).includes('/chat/completions')) {
      const body = JSON.parse(init.body);
      if (String(body.req_params?.text ?? body.text).includes('再看右边')) return new Response('tts_down', { status: 500 });
    }
    return baseFetch(url, init);
  }) as typeof fetch;
  t.after(() => h.session.close());

  h.send({ action: 'session.update', session: { cues: false } });
  h.asr.say('变量名用什么', true);
  const [done1] = await h.waitFor('response.audio.done', 1);
  h.send({ action: 'playback.completed', ...done1.data });
  await h.waitFor('response.ended', 1);

  h.asr.say('按刚才的变量生成邮件模板，保留 {{order_id}}', true);
  const [created] = await h.waitFor('session.delegation.created');
  const [, done2] = await h.waitFor('response.audio.done', 2);
  assert.deepEqual(created.data.context.slice(0, 3), [
    { role: 'user', content: '变量名用什么' },
    { role: 'assistant', content: '邮件模板里用 {{customer_name}} 和 [cue:literal_tag]。' },
    { role: 'user', content: '按刚才的变量生成邮件模板，保留 {{order_id}}' },
  ]);
  h.send({ action: 'playback.completed', ...done2.data });
  await h.waitFor('response.ended', 2);

  // Re-enable cues: turn 3 synthesizes segment 1 and fails on segment 2, then client reports played_audio_ms: 0.
  h.send({ action: 'session.update', session: { cues: true } });
  h.asr.say('讲一下图形', true);
  const [stopped] = await h.waitFor('response.audio.stop');
  await h.waitFor('response.ended', 3);
  h.send({ action: 'playback.stopped', run_id: stopped.data.run_id, turn_id: stopped.data.turn_id, played_audio_ms: 0 });
  const exactCut = h.find('response.cue.cut').at(-1)!.data;
  assert.equal(exactCut.kept_seq, 0);
  assert.equal(exactCut.exact, true);

  h.asr.say('重来', true);
  await h.waitFor('response.audio.done', 3);
  const failedAssistant = h.requests[3].messages.filter((m: any) => m.role === 'assistant').at(-1);
  assert.equal(failedAssistant.content, '……（语音中断）');
});

test('end_call waits for playback.completed (or remaining-duration fallback) before starting farewellCloseDelayMs and gently closing', async t => {
  await t.test('normal spoken farewell waits for playback.completed before counting down farewellCloseDelayMs', async t => {
    const farewell = '好的，今天先聊到这，拜拜！';
    const h = harness({
      llm: () => llmTool('bye_1', 'end_call', JSON.stringify({ reason: 'user_farewell' }), farewell),
      ttsChunks: 8, // 800 ms per segment x 2 segments = 1600 ms > LEAD_MS (500 ms)
      ttsDelayMs: 5,
    }, { farewellCloseDelayMs: 80 });
    t.after(() => h.session.close());

    h.asr.say('今天先聊到这，拜拜', true);
    const [ending] = await h.waitFor('session.ending');
    assert.equal(ending.data.reason, 'user_farewell');
    assert.ok(ending.data.run_id && ending.data.turn_id);
    assert.equal(h.closes.length, 0);
    assert.equal(h.find('response.audio.done').length, 0);

    const sys = String(h.requests[0].messages[0].content);
    assert.match(sys, /end_call/);
    assert.match(sys, /排除转述或故事/);
    const endTool = h.requests[0].tools.find((x: any) => x.function.name === 'end_call');
    assert.ok(endTool);
    assert.deepEqual(endTool.function.parameters.properties.reason.enum, ['user_farewell', 'completed']);
    assert.equal(endTool.function.parameters.required, undefined);

    const [audioDone] = await h.waitFor('response.audio.done');
    assert.equal(audioDone.data.run_id, ending.data.run_id);
    assert.equal(h.ttsRequests.length, 2);
    assert.equal(h.binaries, 16, 'all farewell audio chunks across both segments sent');
    assert.equal(h.find('output.transcript.done')[0].data.text, farewell);
    assert.equal(h.find('response.function_call_arguments.done').length, 0, 'end_call stays server-internal');

    // Hold longer than farewellCloseDelayMs (80 ms) BEFORE sending playback.completed: must NOT close yet.
    await sleep(180);
    assert.equal(h.closes.length, 0, 'countdown must not start before playback.completed');
    assert.equal(h.find('response.ended').length, 0);

    // Client reports playback.completed -> response.ended fires, then farewellCloseDelayMs (80 ms) closes gently.
    h.send({ action: 'playback.completed', ...audioDone.data });
    assert.deepEqual(h.find('response.ended').map(e => e.data), [
      { run_id: ending.data.run_id, turn_id: ending.data.turn_id, status: 'completed' },
    ]);
    assert.equal(h.closes.length, 0, 'still in farewellCloseDelayMs buffer right after playback.completed');

    const closeDeadline = Date.now() + 1000;
    while (!h.closes.length && Date.now() < closeDeadline) await sleep(10);
    assert.deepEqual(h.closes, [{ code: 1000, reason: 'user_farewell' }]);
  });

  await t.test('missing playback.completed falls back after remaining estimated playback duration, then enters farewell buffer', async t => {
    const h = harness({
      llm: () => llmTool('bye_fallback', 'end_call', JSON.stringify({ reason: 'completed' })),
      ttsChunks: 4, // 400 ms estimated playback duration
    }, { farewellCloseDelayMs: 90 });
    t.after(() => h.session.close());

    // Use server playback mode (fallback = remaining ~400 ms + 50 ms) and also verify textless fallback speech.
    h.send({ action: 'media.configure', playback: 'server' });
    h.asr.say('没别的事了，挂了吧', true);
    const [ending] = await h.waitFor('session.ending');
    assert.equal(ending.data.reason, 'completed');
    await h.waitFor('response.audio.done');
    assert.deepEqual(h.ttsRequests.map(r => r.text), ['好的，再见！']);

    // At 200 ms (< ~450 ms remaining playback fallback), neither response.ended nor close has happened.
    await sleep(200);
    assert.equal(h.find('response.ended').length, 0, 'waits for remaining estimated audio duration');
    assert.equal(h.closes.length, 0);

    // Once remaining audio fallback fires response.ended, it enters the 90 ms farewell buffer before closing.
    await h.waitFor('response.ended');
    assert.equal(h.closes.length, 0, 'enters farewell buffer after fallback completion');
    const closeDeadline = Date.now() + 1000;
    while (!h.closes.length && Date.now() < closeDeadline) await sleep(10);
    assert.deepEqual(h.closes, [{ code: 1000, reason: 'user_farewell' }]);
  });
});

test('user barge-in and VAD speech windows during farewell speech or farewellCloseDelayMs pause, cancel or resume hangup accurately', async t => {
  const speechOnsetPcm = Buffer.alloc(120 * 32, 0x20); // 120 ms loud PCM16 -> input.speech.started
  const silenceHangoverPcm = Buffer.alloc(400 * 32, 0); // 400 ms silent PCM16 -> input.speech.stopped

  await t.test('barge-in while farewell audio is streaming cancels hangup', async t => {
    let turn = 0;
    const h = harness({
      llm: () => ++turn === 1
        ? llmTool('bye_mid', 'end_call', '{}', '好的，祝你今天一切顺利，我们下次再接着聊，再见！')
        : llmText('还在呢，你说。'),
      ttsChunks: 30,
      ttsDelayMs: 20,
    }, { farewellCloseDelayMs: 100 });
    t.after(() => h.session.close());

    h.asr.say('先这样，拜拜', true);
    await h.waitFor('session.ending');
    await h.waitFor('response.audio.started');
    await sleep(60);

    h.asr.say('等等，还有个事想问', true);
    await h.waitFor('response.interrupted');
    const [, done2] = await h.waitFor('response.audio.done', 1);
    const secondDone = done2 ?? h.find('response.audio.done')[0];
    assert.equal(h.find('output.transcript.done')[0].data.text, '还在呢，你说。');
    h.send({ action: 'playback.completed', ...secondDone.data });
    await sleep(220);
    assert.equal(h.closes.length, 0, 'hangup cancelled after mid-speech barge-in');
  });

  await t.test('VAD speech.started + speech.stopped pauses farewell countdown for ASR final; valid speech cancels hangup', async t => {
    let turn = 0;
    const h = harness({
      llm: () => {
        const idx = ++turn;
        if (idx === 1) return llmTool('bye_buf_1', 'end_call', '{"reason":"user_farewell"}', '好的，再见！');
        if (idx === 2) return llmText('明天上午九点营业。');
        return llmTool('bye_buf_2', 'end_call', '{"reason":"user_farewell"}', '不客气，拜拜！');
      },
      ttsChunks: 1,
    }, { farewellCloseDelayMs: 100, farewellAsrWaitMs: 600 });
    t.after(() => h.session.close());

    h.asr.say('拜拜', true);
    await h.waitFor('session.ending', 1);
    const [done1] = await h.waitFor('response.audio.done', 1);
    h.send({ action: 'playback.completed', ...done1.data });
    await h.waitFor('response.ended', 1);

    // 30 ms into the 100 ms buffer: user opens mouth -> speech.started, then finishes speaking -> speech.stopped.
    await sleep(30);
    h.session.onBinary(speechOnsetPcm);
    assert.equal(h.find('input.speech.started').length, 1);
    h.session.onBinary(silenceHangoverPcm);
    assert.equal(h.find('input.speech.stopped').length, 1);

    // Wait 180 ms (> original 100 ms farewellCloseDelayMs) while ASR is still finalizing: must stay open!
    await sleep(180);
    assert.equal(h.closes.length, 0, 'farewell countdown stays paused after speech.stopped while awaiting ASR final');

    // Delayed ASR final transcript arrives -> cancels hangup and answers new question.
    h.asr.say('慢着，明天几点营业', true);
    const [, done2] = await h.waitFor('response.audio.done', 2);
    assert.equal(h.find('output.transcript.done')[1].data.text, '明天上午九点营业。');
    h.send({ action: 'playback.completed', ...done2.data });
    await sleep(200);
    assert.equal(h.closes.length, 0);

    // User says goodbye again -> playback.completed -> closes cleanly.
    h.asr.say('好嘞谢谢，再见', true);
    await h.waitFor('session.ending', 2);
    const [, , done3] = await h.waitFor('response.audio.done', 3);
    h.send({ action: 'playback.completed', ...done3.data });
    const closeDeadline = Date.now() + 1000;
    while (!h.closes.length && Date.now() < closeDeadline) await sleep(10);
    assert.deepEqual(h.closes, [{ code: 1000, reason: 'user_farewell' }]);
  });

  await t.test('false trigger / empty recognition or bounded ASR timeout resumes farewell hangup', async t => {
    // Subcase 1: empty recognition ("") after speech.stopped immediately resumes remaining buffer.
    const hEmpty = harness({
      llm: () => llmTool('bye_empty', 'end_call', '{}', '再见！'),
      ttsChunks: 1,
    }, { farewellCloseDelayMs: 90, farewellAsrWaitMs: 2000 });
    t.after(() => hEmpty.session.close());

    hEmpty.asr.say('拜拜', true);
    const [d1] = await hEmpty.waitFor('response.audio.done');
    hEmpty.send({ action: 'playback.completed', ...d1.data });
    await sleep(25);
    hEmpty.session.onBinary(speechOnsetPcm);
    hEmpty.session.onBinary(silenceHangoverPcm);
    await sleep(120);
    assert.equal(hEmpty.closes.length, 0, 'still waiting for ASR final before empty transcript');

    hEmpty.asr.say('   ', true); // empty ASR final -> resumes remaining ~65 ms buffer without waiting 2000 ms
    const emptyDeadline = Date.now() + 400;
    while (!hEmpty.closes.length && Date.now() < emptyDeadline) await sleep(10);
    assert.deepEqual(hEmpty.closes, [{ code: 1000, reason: 'user_farewell' }]);

    // Subcase 2: pure VAD false trigger with zero ASR events resumes after bounded farewellAsrWaitMs.
    const hNoise = harness({
      llm: () => llmTool('bye_noise', 'end_call', '{}', '再见！'),
      ttsChunks: 1,
    }, { farewellCloseDelayMs: 60, farewellAsrWaitMs: 160 });
    t.after(() => hNoise.session.close());

    hNoise.asr.say('再见', true);
    const [d2] = await hNoise.waitFor('response.audio.done');
    hNoise.send({ action: 'playback.completed', ...d2.data });
    await sleep(20);
    hNoise.session.onBinary(speechOnsetPcm); // continuous noise holds VAD speaking=true, ASR emits nothing
    await sleep(90);
    assert.equal(hNoise.closes.length, 0, 'paused while within farewellAsrWaitMs');
    const noiseDeadline = Date.now() + 600;
    while (!hNoise.closes.length && Date.now() < noiseDeadline) await sleep(10);
    assert.deepEqual(hNoise.closes, [{ code: 1000, reason: 'user_farewell' }]);
  });
});

test('auto_end_call=false disables end_call, preserves reserved name check, and resumes queued tool follow-ups when cancelling farewell', async t => {
  await t.test('validation, disable/enable toggle, and reserved name enforcement', async t => {
    const h = harness({
      llm: () => llmTool('forced_end', 'end_call', '{"reason":"user_farewell"}', '好的，拜拜！'),
      ttsChunks: 1,
    }, { farewellCloseDelayMs: 60 });
    t.after(() => h.session.close());

    h.send({ action: 'session.update', session: { auto_end_call: 'false' } });
    assert.match(h.find('session.updated').at(-1).data.error, /auto_end_call/);

    h.send({ action: 'session.update', session: { tools: [{ name: 'end_call', description: '客户端自定义挂断' }] } });
    assert.match(h.find('session.updated').at(-1).data.error, /end_call/);

    h.send({ action: 'session.update', session: { auto_end_call: false, tools: [{ name: 'end_call', description: '仍不可覆盖保留名' }] } });
    assert.match(h.find('session.updated').at(-1).data.error, /end_call/);

    h.send({ action: 'session.update', session: { auto_end_call: false } });
    assert.deepEqual(h.find('session.updated').at(-1).data, { error: '', tools: [] });

    h.asr.say('拜拜', true);
    const [done1] = await h.waitFor('response.audio.done', 1);
    assert.ok(!h.requests[0].tools.some((x: any) => x.function.name === 'end_call'));
    assert.ok(!String(h.requests[0].messages[0].content).includes('end_call'));
    assert.equal(h.find('session.ending').length, 0);
    h.send({ action: 'playback.completed', ...done1.data });
    await sleep(140);
    assert.equal(h.closes.length, 0);

    h.send({ action: 'session.update', session: { auto_end_call: true } });
    h.asr.say('再见啦', true);
    await h.waitFor('session.ending', 1);
    assert.ok(h.requests[1].tools.some((x: any) => x.function.name === 'end_call'));
    assert.match(h.requests[1].messages.find((m: any) => m.tool_call_id === 'forced_end').content, /已关闭自动挂断/);
    const [, done2] = await h.waitFor('response.audio.done', 2);
    h.send({ action: 'playback.completed', ...done2.data });
    const closeDeadline = Date.now() + 1000;
    while (!h.closes.length && Date.now() < closeDeadline) await sleep(10);
    assert.deepEqual(h.closes, [{ code: 1000, reason: 'user_farewell' }]);
  });

  await t.test('disabling auto_end_call during pending farewell reschedules queued async tool follow-up unless session is closed', async t => {
    let step = 0;
    const h = harness({
      llm: () => {
        const idx = ++step;
        if (idx === 1) return llmTool('async_q', 'lookup_order', '{"id":"101"}', '我帮你查一下订单。');
        if (idx === 2) return llmTool('bye_q', 'end_call', '{"reason":"user_farewell"}', '好的，再见！');
        return llmText('订单已经发货了。');
      },
      ttsChunks: 1,
    }, { farewellCloseDelayMs: 400 });
    t.after(() => h.session.close());

    h.send({
      action: 'session.update',
      session: { tools: [{ name: 'lookup_order', description: '查订单', execution_mode: 'async_query', read_only: true }] },
    });
    h.asr.say('查下101订单', true);
    const [call] = await h.waitFor('response.function_call_arguments.done');
    const [done1] = await h.waitFor('response.audio.done', 1);
    h.send({ action: 'playback.completed', ...done1.data });
    await h.waitFor('response.ended', 1);

    // User says goodbye before async tool finishes -> enters farewell buffer.
    h.asr.say('不等了先拜拜', true);
    await h.waitFor('session.ending', 1);
    const [, done2] = await h.waitFor('response.audio.done', 2);
    h.send({ action: 'playback.completed', ...done2.data });
    await h.waitFor('response.ended', 2);

    // Async tool result arrives while pendingFarewell is suppressing drain().
    h.send({ action: 'conversation.item.create', item: { type: 'function_call_output', call_id: call.data.call_id, output: '{"status":"shipped"}' } });
    h.send({ action: 'response.create', response: { call_ids: [call.data.call_id] } });
    await sleep(60);
    assert.equal(h.requests.length, 2, 'follow-up suppressed while farewell hangup is still pending');

    // Client disables auto_end_call -> cancels farewell AND immediately resumes queued tool follow-up!
    h.send({ action: 'session.update', session: { auto_end_call: false } });
    const [, , done3] = await h.waitFor('response.audio.done', 3);
    assert.equal(h.find('output.transcript.done')[2].data.text, '订单已经发货了。');
    h.send({ action: 'playback.completed', ...done3.data });
    await sleep(450);
    assert.equal(h.closes.length, 0);

    // Once session is closed, subsequent updates never schedule new LLM requests.
    h.session.close();
    const reqCountAfterClose = h.requests.length;
    h.send({ action: 'session.update', session: { auto_end_call: false } });
    await sleep(50);
    assert.equal(h.requests.length, reqCountAfterClose);
  });
});

test('links cards support optional cta up to 12 chars, enforce strict public URLs (incl. fec0::/10 & doc IPv6) on links while keeping LAN URLs on list items', async t => {
  // 1. Backward compatibility (no cta) + optional cta trimming & 12-char truncation + public IPv6 allowed.
  const cleaned = readCard({
    title: '推荐入口',
    blocks: [{
      type: 'links',
      items: [
        { title: '产品主页', url: 'https://vivic.example.org/live', extra: 'ignored' },
        { title: '在线体验', url: 'https://vivic.example.org/try', note: '免安装试用', cta: '  立即体验  ' },
        { title: '开发文档', url: 'https://vivic.example.org/docs', cta: '立即点击打开完整开发文档查看' },
        { title: '公网IPv6节点', url: 'https://[2606:4700:4700::1111]/dns', cta: '查看节点' },
      ],
    }],
  });
  assert.deepEqual(cleaned, {
    title: '推荐入口',
    blocks: [{
      type: 'links',
      items: [
        { title: '产品主页', url: 'https://vivic.example.org/live' },
        { title: '在线体验', url: 'https://vivic.example.org/try', note: '免安装试用', cta: '立即体验' },
        { title: '开发文档', url: 'https://vivic.example.org/docs', cta: '立即点击打开完整开发文…' },
        { title: '公网IPv6节点', url: 'https://[2606:4700:4700::1111]/dns', cta: '查看节点' },
      ],
    }],
  });
  assert.equal((cleaned.blocks[0] as any).items[2].cta.length, 12);
  assert.equal('cta' in (cleaned.blocks[0] as any).items[0], false);

  // 2. links block strictly rejects empty/invalid cta, dangerous schemes, private/loopback/site-local/doc/reserved IPs & internal hosts.
  for (const badItem of [
    { title: '空按钮', url: 'https://example.com', cta: '   ' },
    { title: '非文字按钮', url: 'https://example.com', cta: 123 },
    { title: '脚本', url: 'javascript:alert(1)', cta: '打开' },
    { title: '数据协议', url: 'data:text/html,<script>alert(1)</script>', cta: '打开' },
    { title: '本机名', url: 'http://localhost:3000/admin', cta: '打开' },
    { title: '本机回环', url: 'http://127.0.0.1:18790/v1/usage', cta: '打开' },
    { title: '内网A类', url: 'http://10.0.0.8/secret', cta: '打开' },
    { title: '内网B类', url: 'http://172.16.10.2/panel', cta: '打开' },
    { title: '内网C类', url: 'http://192.168.1.1/login', cta: '打开' },
    { title: '文档网段v4', url: 'http://192.0.2.10/doc', cta: '打开' },
    { title: '基准测试v4', url: 'http://198.18.0.1/bench', cta: '打开' },
    { title: '云元数据', url: 'http://169.254.169.254/latest/meta-data/', cta: '打开' },
    { title: 'IPv6未指定', url: 'http://[::]/', cta: '打开' },
    { title: 'IPv6回环', url: 'http://[::1]:8080/', cta: '打开' },
    { title: 'IPv4映射回环', url: 'http://[::ffff:127.0.0.1]/', cta: '打开' },
    { title: 'IPv6唯一本地', url: 'http://[fd12:3456::1]/', cta: '打开' },
    { title: 'IPv6链路本地', url: 'http://[fe80::1]/', cta: '打开' },
    { title: 'IPv6站点本地fec0', url: 'http://[fec0::1]/', cta: '打开' },
    { title: 'IPv6站点本地feff', url: 'http://[feff::1]/', cta: '打开' },
    { title: 'IPv6文档段2001:db8', url: 'http://[2001:db8::1]/', cta: '打开' },
    { title: 'IPv6新文档段3fff', url: 'http://[3fff::1]/', cta: '打开' },
    { title: 'IPv6黑洞段100::', url: 'http://[100::1]/', cta: '打开' },
    { title: 'IPv6协议保留2001:2::', url: 'http://[2001:2::1]/', cta: '打开' },
    { title: 'IPv6保留6to4', url: 'http://[2002:c0a8:101::1]/', cta: '打开' },
    { title: 'IPv6保留段0200::', url: 'http://[0200::1]/', cta: '打开' },
    { title: '单标签内网名', url: 'http://intranet/dashboard', cta: '打开' },
    { title: '内网域名后缀', url: 'https://metadata.google.internal/v1', cta: '打开' },
    { title: '账密网址', url: 'https://admin:pass@example.com/console', cta: '打开' },
  ]) {
    assert.throws(() => readCard({ title: '测试', blocks: [{ type: 'links', items: [badItem] }] }), badItem.title);
  }

  // 3. Personal list items keep compliant LAN/local HTTP(S) device URLs without rejecting the card, while still rejecting javascript:/data:.
  const lanChecklist = readCard({
    title: '家庭设备巡检',
    blocks: [{
      type: 'list',
      items: [
        { title: '登录主路由器后台', done: false, url: 'http://192.168.1.1/' },
        { title: '检查家里 NAS 存储池', done: false, url: 'http://nas.local:5000/' },
        { title: '查看本机面板', done: true, url: 'http://localhost:8080/status' },
      ],
    }],
  });
  assert.equal((lanChecklist.blocks[0] as any).items.length, 3);
  assert.equal((lanChecklist.blocks[0] as any).items[0].url, 'http://192.168.1.1/');
  assert.equal((lanChecklist.blocks[0] as any).items[1].url, 'http://nas.local:5000/');
  assert.equal((lanChecklist.blocks[0] as any).items[2].url, 'http://localhost:8080/status');
  assert.throws(() => readCard({
    title: '危险清单',
    blocks: [{ type: 'list', items: [{ title: '恶意脚本', url: 'javascript:alert(1)' }] }],
  }));

  // 4. Proactive minimalist links card in session when instructions contain recommendable links.
  const linkCard = {
    title: '在线体验与文档',
    blocks: [{
      type: 'links',
      items: [
        { title: '免费语音体验', url: 'https://vivic.example.org/try', cta: '立即查看' },
        { title: '快速接入指南', url: 'https://vivic.example.org/docs', cta: '打开页面' },
      ],
    }],
  };
  const spoken = '体验入口和接入指南我放到屏幕上了，你点开就能直接看。';
  const h = harness({
    llm: () => llmTool('push_links', 'show_card', JSON.stringify(linkCard), spoken),
    ttsChunks: 1,
  });
  t.after(() => h.session.close());

  h.send({
    action: 'session.update',
    session: {
      instructions: '可推荐链接：免费语音体验 https://vivic.example.org/try ；快速接入指南 https://vivic.example.org/docs',
    },
  });
  h.asr.say('怎么在线体验和接入', true);
  const [cardEvent] = await h.waitFor('response.card');
  const [audioDone] = await h.waitFor('response.audio.done');
  assert.deepEqual(cardEvent.data.card, linkCard);
  assert.equal(h.find('output.transcript.done')[0].data.text, spoken);
  assert.equal(h.requests.length, 1, 'natural spoken guidance + link card completes in a single LLM turn');

  const sys = String(h.requests[0].messages[0].content);
  assert.match(sys, /1 个 links 块/);
  assert.match(sys, /1～3 条/);
  assert.match(sys, /不逐字念网址/);
  const showCardTool = h.requests[0].tools.find((x: any) => x.function.name === 'show_card');
  assert.match(showCardTool.function.description, /links 卡片/);
  assert.match(showCardTool.function.description, /cta/);
  h.send({ action: 'playback.completed', ...audioDone.data });
});
