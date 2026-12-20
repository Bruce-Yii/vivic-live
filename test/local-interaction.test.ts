import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadConfig } from '../src/config.ts';
import { RealtimeSession } from '../src/session.ts';
import { FakeAsr, llmText, llmTool } from './helpers.ts';

const stream = (lines: string[]) => new Response(lines.join(''));
async function localDesk(t: TestContext, complete: (body: any) => Response | Promise<Response>, env: NodeJS.ProcessEnv = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-local-interaction-'));
  const usageLog = join(dir, 'usage.jsonl');
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local', LIVE_TTS_PROVIDER: 'local', LIVE_LLM_BASE_URL: 'http://localhost:11434/v1',
    LIVE_USAGE_LOG: usageLog, LIVE_LLM_EXTRA_BODY: '{"max_tokens":512}', LIVE_LLM_MODEL: 'test', ...env,
  });
  const events: any[] = [], requests: any[] = [], enroll: any[] = [], tts: any[] = [], cleared: string[] = [];
  const original = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const body = JSON.parse(String(init?.body));
    if (String(url).endsWith('/chat/completions')) { requests.push(body); return complete(body); }
    if (String(url).endsWith('/tts')) { tts.push(body); return new Response(new Uint8Array(9600)); }
    if (String(url).endsWith('/clone/enroll')) { enroll.push(body); return Response.json({ ok: true, duration_ms: 5200 }); }
    if (String(url).endsWith('/clone/clear')) { cleared.push(body.profile_id); return Response.json({ ok: true }); }
    throw new Error('unexpected request');
  };
  const asr = new FakeAsr();
  const session = new RealtimeSession(cfg, { sendJson: e => events.push(e), sendBinary() {}, close() {} }, { createAsr: () => asr as any });
  t.after(async () => {
    session.close(); globalThis.fetch = original;
    await t.waitFor(() => readFile(usageLog));
    await rm(dir, { recursive: true });
  });
  const send = (action: string, data = {}) => session.onText(JSON.stringify({ action, ...data }));
  const seen = (action: string) => events.filter(e => e.action === action);
  send('attach_session', { local_only: true });
  return { session, send, seen, asr, requests, enroll, tts, cleared, usageLog };
}

test('长会议生成纪要时仍包含开场待办，切回普通场景恢复对话滑窗', async t => {
  const h = await localDesk(t, () => stream(llmText('[[SILENT]]')));
  h.send('session.update', { session: { meeting_mode: true } });
  const discuss = async (text: string) => {
    const n = h.seen('response.ended').length;
    h.send('input.text', { text });
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(h.seen('response.ended').length, n + 1);
  };
  await discuss('小王负责报价，周五前发给陈女士。');
  for (let i = 1; i <= 25; i++) await discuss('讨论议题 ' + i);
  const summarize = async () => {
    await discuss('会议结束，请生成会议纪要。');
    assert.ok(h.requests.at(-1).messages.some((m: any) => m.role === 'user' && m.content.includes('小王负责报价，周五前发给陈女士。')));
  };
  await summarize();
  // Exceed even the separate 400-message storage window.
  for (let i = 26; i <= 205; i++) await discuss('讨论议题 ' + i);
  await summarize();
  h.send('session.update', { session: { meeting_mode: false } });
  await discuss('普通问答。');
  assert.ok(!JSON.stringify(h.requests.at(-1).messages).includes('小王负责报价'));
});

test('长会议逐批提炼和递归合并，在预算内保留首尾待办并记录每批用量', async t => {
  const budget = 600, first = '小王负责报价', last = '小陈负责复核';
  const longItem = '请在周五前按照采购方案逐项核实人工费、材料费以及运输费用，并把签字版提交给财务复查，负责人是小陈。';
  const usage = 'data: {"usage":{"prompt_tokens":100,"prompt_cache_hit_tokens":10,"completion_tokens":5}}\n\n';
  const modelReply = (text: string) => stream([usage, ...llmText(text)]);
  const h = await localDesk(t, body => {
    const [system, input] = body.messages;
    if (system.content.startsWith('从本批')) return modelReply([first, last].filter(task => input.content.includes(task))
      .concat('与会者确认本周进度。'.repeat(3)).join('\n'));
    if (system.content.startsWith('合并本批')) return modelReply([first, last].filter(task => input.content.includes(task)).concat('进度已核实').join('\n'));
    if (system.content.startsWith('根据会议记录')) return modelReply('已经确定报价和复核的分工。\n' + first + '\n' + longItem);
    return modelReply('[[SILENT]]');
  }, { LIVE_MEETING_SUMMARY_CHUNK_CHARS: String(budget) });
  h.send('session.update', { session: { meeting_mode: true, cards: true } });
  const discuss = async (text: string) => {
    h.send('input.text', { text });
    await new Promise<void>(resolve => setImmediate(resolve));
  };
  const remarks = [first];
  // Cross the former 60,000-character cap, including a single utterance larger than a batch.
  for (let i = 0; i < 34; i++) remarks.push('议题' + i + '：' + '讨论细节'.repeat(453) + '。');
  remarks.push(last);
  for (const line of remarks) await discuss(line);
  const before = h.requests.length;
  await discuss('会议结束，请生成纪要。');
  await t.waitFor(() => assert.equal(h.seen('response.card').length, 2));
  assert.ok(JSON.stringify(h.seen('response.card')).includes(longItem));
  const calls = h.requests.slice(before);
  for (const { messages, tools } of calls) {
    assert.ok(JSON.stringify(messages).length <= budget);
    assert.equal(tools, undefined);
  }
  const batches = calls.filter(c => c.messages[0].content.startsWith('从本批'));
  assert.ok(batches.length > 2);
  assert.ok(calls.some(c => c.messages[0].content.startsWith('合并本批')));
  const extracted = batches.map(c => c.messages[1].content).join('');
  for (const line of remarks) assert.ok(extracted.includes(line));
  for (const task of [first, last]) assert.ok(calls.at(-1).messages[1].content.includes(task));
  assert.ok(JSON.stringify(h.seen('response.card')[0]).includes(first));
  h.session.close();
  const record = await t.waitFor(async () => JSON.parse(await readFile(h.usageLog, 'utf8')));
  const billed = h.requests.filter(body => body.max_tokens !== 1).length;
  assert.deepEqual([record.llmPrompt, record.llmCached, record.llmCompletion], [100 * billed, 10 * billed, 5 * billed]);
});

test('scene preheat matches the real prefix across minutes, client voice switches and clone readiness', async t => {
  t.mock.timers.enable({ apis: ['Date'], now: new Date('2026-12-07T01:31:00Z') });
  const warm = Promise.withResolvers<Response>();
  const h = await localDesk(t, body => body.max_tokens === 1 ? warm.promise : stream(['data: {"usage":{"prompt_tokens":0,"completion_tokens":0}}\n\n', ...llmText('[[SILENT]]')]));
  h.send('session.update', { session: { cards: true, instructions: '后渚港出土，十三个水密隔舱。' } });
  assert.equal(h.seen('session.updated')[0].data.error, '');
  const [preheat] = h.requests;
  assert.equal(preheat.max_tokens, 1);
  assert.equal(preheat.messages.length, 2);
  assert.equal(preheat.messages[1].role, 'user');
  assert.match(preheat.messages[0].content, /后渚港/);
  assert.doesNotMatch(preheat.messages[0].content, /09:31|当前正在使用的声音/);
  assert.ok(preheat.tools.some((tool: any) => tool.function.name === 'show_card'));
  assert.ok(!preheat.tools.some((tool: any) => tool.function.name === 'web_search'));
  h.send('change_voice', { voice_name: '3' });
  h.asr.say('记录这一条', true);
  await t.waitFor(() => assert.equal(h.seen('response.ended').length, 1)); // real turn needn't wait for warmup
  warm.resolve(stream(['data: {"usage":{"prompt_tokens":900,"completion_tokens":1}}\n\n', ...llmText('甲')]));
  t.mock.timers.tick(70_000);
  const feedSpeech = () => {
    const pcm = Buffer.alloc(640, 20);
    for (let i = 0; i < 260; i++) h.session.onBinary(pcm);
    h.asr.say('这里有一段五秒钟的清晰语音', true);
    for (let i = 0; i < 25; i++) h.session.onBinary(Buffer.alloc(640));
  };
  feedSpeech();
  assert.equal(h.seen('voice_clone.progress').length, 0);
  assert.equal(h.enroll.length, 0);
  h.send('session.update', { session: { voice_clone_consent: true } });
  feedSpeech();
  await t.waitFor(() => assert.equal(h.seen('voice_clone.ready').length, 1));
  h.send('change_voice', { voice_name: 'clone' });
  assert.equal(h.seen('voice_changed').at(-1)?.data.name, 'clone:' + h.session.id);
  h.send('session.thinking.append', { content: '动态提示' });
  h.asr.say('继续本轮记录', true);
  for (const request of h.requests) {
    assert.equal(request.messages[0].content, preheat.messages[0].content);
    assert.deepEqual(request.tools, preheat.tools);
  }
  assert.ok(h.requests.at(-1).messages.some((m: any) => m.content?.includes('动态提示')));
  h.send('session.update', { session: { voice_clone_consent: false } });
  assert.equal(h.cleared.at(-1), h.session.id);
  assert.equal(h.seen('voice_changed').at(-1)?.data.name, '3');
  h.send('change_voice', { voice_name: 'clone' });
  assert.equal(h.seen('error').at(-1)?.data.error.code, 'invalid_public_request');
  h.session.close();
  const usage = await t.waitFor(async () => JSON.parse(await readFile(h.usageLog, 'utf8')));
  assert.equal(usage.llmPrompt, 0);
  assert.equal(usage.turns, 4);
});

test('a compound switch streams first audio in the new voice before the follow-up finishes', async t => {
  const enc = new TextEncoder();
  let followup!: ReadableStreamDefaultController<Uint8Array>;
  let finishTool!: () => void;
  const h = await localDesk(t, body => {
    if (body.messages.some((m: any) => m.role === 'tool')) {
      return new Response(new ReadableStream({ start(c) {
        followup = c;
        c.enqueue(enc.encode('data: {"choices":[{"delta":{"content":"隔板可以限制水流，"}}]}\n\n'));
      } }));
    }
    const lines = llmTool('switch', 'change_voice', '{"target":"3","spoken_reply":"模型放在参数里的长答案。"}', '请稍等。');
    return new Response(new ReadableStream({ start(c) {
      for (const line of lines.slice(0, -2)) c.enqueue(enc.encode(line));
      finishTool = () => { for (const line of lines.slice(-2)) c.enqueue(enc.encode(line)); c.close(); };
    } }));
  });
  h.asr.say('换成男声，讲讲水密隔舱。', true);
  await new Promise(resolve => setTimeout(resolve, 35));
  assert.equal(h.tts.length, 0);
  finishTool();
  await t.waitFor(() => assert.equal(h.seen('response.audio.first').length, 1));
  assert.equal(h.seen('voice_changed')[0].data.name, '3');
  assert.deepEqual(h.tts.map(r => [r.speaker, r.text]), [['3', '隔板可以限制水流，']]);
  assert.equal(h.seen('response.audio.done').length, 0);
  const first = h.seen('response.audio.first')[0].data;
  assert.ok(first.asrFinalToLlmFirstTokenMs >= 0);
  assert.ok(first.llmFirstTokenToFirstAudioMs >= 25);
  assert.equal(first.firstAudioFromAsrFinalMs, first.asrFinalToLlmFirstTokenMs + first.llmFirstTokenToFirstAudioMs);
  for (const line of llmText('不会进入其他舱室。')) followup.enqueue(enc.encode(line));
  followup.close();
  await t.waitFor(() => assert.equal(h.seen('response.audio.done').length, 1));
  assert.equal(h.tts.map(r => r.text).join(''), '隔板可以限制水流，不会进入其他舱室。');
  h.session.close();
  const usage = await t.waitFor(async () => JSON.parse(await readFile(h.usageLog, 'utf8')));
  assert.deepEqual(usage.firstPackets, [first]);
});

test('a target-only local preset change streams a confirmation in the selected voice', async t => {
  const h = await localDesk(t, body => body.messages.at(-1).role === 'tool'
    ? stream(llmText('换好了，听听这个声音。'))
    : stream(llmTool('voice', 'change_voice', '{"target":"3"}')));
  h.send('input.text', { text: '换成沉稳男声。' });
  await t.waitFor(() => assert.equal(h.seen('response.audio.done').length, 1));
  assert.equal(h.requests.length, 2);
  assert.deepEqual(h.seen('voice_changed').map(e => e.data.name), ['3']);
  assert.ok(h.tts.every(r => r.speaker === '3'));
  assert.equal(h.tts.map(r => r.text).join(''), '换好了，听听这个声音。');
  assert.equal(h.seen('response.audio.first')[0].data.firstAudioFromAsrFinalMs, undefined);
});

test('streaming TTS omits stage directions that span punctuation and keeps ordinary parentheses', async t => {
  const answer = '请看这里。（展示卡片，再调用工具。）这条船（宋代）有隔舱。';
  const h = await localDesk(t, () => stream(llmText(answer)));
  h.send('input.text', { text: '这是什么船？' });
  await t.waitFor(() => assert.equal(h.seen('response.audio.done').length, 1));
  assert.equal(h.tts.map(r => r.text).join(''), '请看这里。这条船（宋代）有隔舱。');
});
