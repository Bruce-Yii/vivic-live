import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadConfig } from '../src/config.ts';
import { DEEPSEEK_VOICES } from '../src/providers/deepseekTts.ts';
import { setProbedLocalTtsHealth } from '../src/providers/localSpeech.ts';
import { RealtimeSession } from '../src/session.ts';
import { authorizeLocalVoiceSwitch, localVoiceById } from '../src/tools/voice.ts';
import { FakeAsr, llmText } from './helpers.ts';

const stream = (lines: string[]) => new Response(lines.join(''));

async function localControlHarness(
  t: TestContext,
  complete: (body: any) => Response | Promise<Response>,
  ttsChunkBytes = 9600,
) {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-local-ctrl-'));
  const usageLog = join(dir, 'usage.jsonl');
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local',
    LIVE_TTS_PROVIDER: 'local',
    LIVE_LLM_BASE_URL: 'http://localhost:11434/v1',
    LIVE_USAGE_LOG: usageLog,
    LIVE_LLM_MODEL: 'test',
  });
  const events: any[] = [];
  const requests: any[] = [];
  const tts: any[] = [];
  const original = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const body = JSON.parse(String(init?.body));
    if (String(url).endsWith('/chat/completions')) {
      requests.push(body);
      return complete(body);
    }
    if (String(url).endsWith('/tts')) {
      tts.push(body);
      return new Response(new Uint8Array(ttsChunkBytes));
    }
    throw new Error('unexpected request: ' + String(url));
  };
  const asr = new FakeAsr();
  const session = new RealtimeSession(
    cfg,
    { sendJson: e => events.push(e), sendBinary() {}, close() {} },
    { createAsr: () => asr as any },
  );
  t.after(async () => {
    session.close();
    globalThis.fetch = original;
    await t.waitFor(() => readFile(usageLog));
    await rm(dir, { recursive: true });
  });
  const send = (action: string, data = {}) => session.onText(JSON.stringify({ action, ...data }));
  const seen = (action: string) => events.filter(e => e.action === action);
  send('attach_session', { local_only: true });
  return { session, send, seen, asr, requests, tts };
}

test('本地模式支持 2.0x 语速与 volume_db 透传给本地 /tts', async t => {
  const h = await localControlHarness(t, () => stream(llmText('泉州湾宋代海船有十三个水密隔舱。')));
  h.send('media.output.configure', { speed: 2.0, volume_db: 6 });
  const cfg = h.seen('media.output.configured').at(-1);
  assert.equal(cfg?.data?.speed, 2.0);
  assert.equal(cfg?.data?.volume_db, 6);

  h.send('input.text', { text: '介绍一下这艘船' });
  await t.waitFor(() => {
    assert.ok(h.tts.length >= 1);
  });
  assert.equal(h.tts[0].speed, 2);
  assert.equal(h.tts[0].volume_db, 6);
});

test('本地模式支持客户端 playback.pause 与 playback.resume 零大模型续播', async t => {
  const longReply = '这艘南宋海船残长二十四米多，船舱分为十三个水密隔舱。船上出土了两千三百多公斤降真香和乳香，还有九十六件木牌货签。';
  // Use 48000*2*3 = 288000 bytes (3s audio) so playback is still active when paused.
  const h = await localControlHarness(t, () => stream(llmText(longReply)), 288000);
  h.send('input.text', { text: '详细介绍一下' });
  await t.waitFor(() => {
    assert.ok(h.seen('response.audio.started').length >= 1);
  });
  const llmCallsBeforePause = h.requests.length;

  h.send('playback.pause');
  await t.waitFor(() => {
    assert.ok(h.seen('control.executed').some(e => e.data?.intent === 'pause_output' && e.data?.source === 'client'));
  });
  const stopEv = h.seen('response.audio.stop').at(-1);
  assert.equal(stopEv?.data?.reason, 'paused');
  const pauseEv = h.seen('control.executed').at(-1);
  assert.ok((pauseEv?.data?.buffered_chars ?? 0) > 5, 'should keep unheard remainder text');

  const ttsBeforeResume = h.tts.length;
  h.send('playback.resume');
  await t.waitFor(() => {
    assert.ok(h.seen('control.executed').some(e => e.data?.intent === 'resume_output' && e.data?.source === 'client'));
    assert.ok(h.tts.length > ttsBeforeResume);
  });
  assert.equal(h.requests.length, llmCallsBeforePause, 'resume must not invoke LLM');
});

test('本地模式语音快控加速/慢一点/大声点/暂停/继续全部可用', async t => {
  const h = await localControlHarness(
    t,
    () => stream(llmText('第一句介绍泉州湾宋代海船的隔舱结构。第二句介绍船上满载的香料与青白瓷器。')),
    288000,
  );
  // 1) Start speaking
  h.asr.say('讲讲这艘海船', true, 'u1');
  await t.waitFor(() => assert.ok(h.seen('response.audio.started').length >= 1));

  // 2) Voice speed up
  h.asr.say('说快一点', true, 'u2');
  await t.waitFor(() => assert.ok(h.seen('media.output.configured').some(e => e.data?.speed > 1.0)));

  // 3) Voice volume up
  const startedBeforeVol = h.seen('response.audio.started').length;
  h.asr.say('大声点', true, 'u3');
  await t.waitFor(() => assert.ok(h.seen('media.output.configured').some(e => e.data?.volume_db > 0)));
  await t.waitFor(() => assert.ok(h.seen('response.audio.started').length > startedBeforeVol));

  // 4) Voice pause then resume
  h.asr.say('暂停一下', true, 'u4');
  await t.waitFor(() => assert.ok(h.seen('control.executed').some(e => e.data?.intent === 'pause_output')));
  const llmCountBeforeResume = h.requests.length;
  h.asr.say('继续说', true, 'u5');
  await t.waitFor(() => assert.ok(h.seen('control.executed').some(e => e.data?.intent === 'resume_output')));
  assert.equal(h.requests.length, llmCountBeforeResume);
});

test('无标点本地识别换声加提问句可正常授权，非换声普通提问不误放行', () => {
  const xiaoLang = localVoiceById('3')!;
  const res = authorizeLocalVoiceSwitch('请换成严肃专业的男生讲解员给我讲讲水密隔舱', xiaoLang, { current: '0' });
  assert.deepEqual(res, { ok: true });
  const res2 = authorizeLocalVoiceSwitch('换成四川话跟我聊聊泉州湾', localVoiceById('4')!, { current: '0' });
  assert.deepEqual(res2, { ok: true });
  // Negative cases: ordinary questions or topic switches must NOT be authorized as voice switches
  assert.equal(authorizeLocalVoiceSwitch('给我讲讲水密隔舱是怎么工作的', xiaoLang, { current: '0' }).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('换个话题给我讲讲泉州湾宋代海船', xiaoLang, { current: '0' }).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('那船上还出土了哪些宝贝', xiaoLang, { current: '0' }).ok, false);
});

test('播报中点按钮调速调音量（immediate: true）当场重新合成剩余文本，且暂停附带已播前缀', async t => {
  const longReply = '这艘南宋海船残长二十四米多，船舱分为十三个水密隔舱。船上出土了两千三百多公斤降真香和乳香，还有九十六件木牌货签。';
  const h = await localControlHarness(t, () => stream(llmText(longReply)), 288000);
  // Idle pause must be a noop (never emit fake paused stop)
  h.send('playback.pause');
  assert.equal(h.seen('control.executed').at(-1)?.data?.noop, true);
  assert.equal(h.seen('response.audio.stop').length, 0);

  // Start speaking
  h.send('input.text', { text: '详细介绍一下' });
  await t.waitFor(() => assert.ok(h.seen('response.audio.started').length >= 1));
  const ttsBefore = h.tts.length;

  // Immediate UI speed + volume click mid-speech must stop old run & re-synthesize remainder with new speed
  h.send('media.output.configure', { speed: 1.5, volume_db: 6, immediate: true });
  await t.waitFor(() => {
    assert.ok(h.seen('response.audio.stop').some(e => e.data?.reason === 'reconfigured'));
    assert.ok(h.tts.length > ttsBefore);
  });
  const latestTts = h.tts.at(-1);
  assert.equal(latestTts.speed, 1.5);
  assert.equal(latestTts.volume_db, 6);

  // Pause mid-speech must include heard text in response.audio.stop so UI truncates bubble cleanly
  await t.waitFor(() => assert.ok(h.seen('response.audio.started').length >= 2));
  h.send('playback.pause');
  await t.waitFor(() => assert.ok(h.seen('response.audio.stop').some(e => e.data?.reason === 'paused')));
  const pauseStop = h.seen('response.audio.stop').findLast(e => e.data?.reason === 'paused');
  assert.equal(typeof pauseStop?.data?.text, 'string');

  // Next user turn must NOT have any blank user message injected into LLM history
  const reqsBeforeNext = h.requests.length;
  h.send('input.text', { text: '还有什么出土文物？' });
  await t.waitFor(() => assert.ok(h.requests.length > reqsBeforeNext));
  const lastMessages: Array<{ role: string; content: string }> = h.requests.at(-1).messages;
  assert.ok(!lastMessages.some(m => m.role === 'user' && m.content === ''), 'button reconfigure must not push empty user message');
});

test('DeepSeek 音色在按钮、语音快控与火山混配场景下均明确提示不支持且不伪造成功', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-ds-ctrl-'));
  const usageLog = join(dir, 'usage.jsonl');
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'deepseek',
    LIVE_TTS_PROVIDER: 'deepseek',
    LIVE_LLM_BASE_URL: 'http://localhost:11434/v1',
    LIVE_LLM_MODEL: 'test',
    DEEPSEEK_API_KEY: 'sk-test',
    LIVE_USAGE_LOG: usageLog,
  });
  const events: any[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (String(url).includes('/audio/speech') || String(url).includes('/tts')) {
      return new Response(new Uint8Array(9600));
    }
    return new Response(llmText('你好。').join(''));
  };
  const asr = new FakeAsr();
  const session = new RealtimeSession(
    cfg,
    { sendJson: e => events.push(e), sendBinary() {}, close() {} },
    { createAsr: () => asr as any },
  );
  t.after(async () => {
    session.close();
    globalThis.fetch = originalFetch;
    await t.waitFor(() => readFile(usageLog));
    await rm(dir, { recursive: true });
  });
  session.onText(JSON.stringify({ action: 'attach_session' }));
  // 1) Button click
  session.onText(JSON.stringify({ action: 'media.output.configure', speed: 1.5 }));
  assert.ok(events.some(e => e.action === 'error' && e.data?.error?.code === 'unsupported_output_control'));
  // 2) Voice command must NOT emit fake control.executed or fake "已经是最快语速"
  const ctrlBefore = events.filter(e => e.action === 'control.executed').length;
  asr.say('说快一点', true, 'u_ds_1');
  await t.waitFor(() => assert.ok(events.some(e => e.action === 'output.transcript.done' && String(e.data?.text).includes('暂不支持调节语速或音量'))));
  assert.equal(events.filter(e => e.action === 'control.executed').length, ctrlBefore);
});

test('火山引擎下切换到 DeepSeek 音色时同样拒绝语速调节', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-volc-ds-ctrl-'));
  const usageLog = join(dir, 'usage.jsonl');
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'volc',
    LIVE_TTS_PROVIDER: 'volc',
    VOLC_APP_ID: 'app',
    VOLC_ACCESS_KEY: 'ak',
    DEEPSEEK_API_KEY: 'sk-test',
    LIVE_LLM_BASE_URL: 'http://localhost:11434/v1',
    LIVE_LLM_MODEL: 'test',
    LIVE_USAGE_LOG: usageLog,
  });
  const events: any[] = [];
  const asr = new FakeAsr();
  const session = new RealtimeSession(
    cfg,
    { sendJson: e => events.push(e), sendBinary() {}, close() {} },
    { createAsr: () => asr as any },
  );
  t.after(async () => {
    session.close();
    await t.waitFor(() => readFile(usageLog));
    await rm(dir, { recursive: true });
  });
  session.onText(JSON.stringify({ action: 'attach_session' }));
  session.onText(JSON.stringify({ action: 'change_voice', voice_name: DEEPSEEK_VOICES[0] }));
  session.onText(JSON.stringify({ action: 'media.output.configure', speed: 1.5 }));
  assert.ok(events.some(e => e.action === 'error' && e.data?.error?.code === 'unsupported_output_control'));
});

test('本地模式 session_attached 仅展示真实探测或显式声明的本地配置，绝不猜测伪造', async t => {
  const prevGpu = process.env.LIVE_LOCAL_GPU_NAME;
  const prevTts = process.env.LIVE_LOCAL_TTS_NAME;
  const prevAsr = process.env.LIVE_LOCAL_ASR_ENGINE;
  delete process.env.LIVE_LOCAL_GPU_NAME;
  delete process.env.LIVE_LOCAL_TTS_NAME;
  delete process.env.LIVE_LOCAL_ASR_ENGINE;
  setProbedLocalTtsHealth('http://127.0.0.1:6007', null);
  t.after(() => {
    setProbedLocalTtsHealth('http://127.0.0.1:6007', null);
    if (prevGpu === undefined) delete process.env.LIVE_LOCAL_GPU_NAME;
    else process.env.LIVE_LOCAL_GPU_NAME = prevGpu;
    if (prevTts === undefined) delete process.env.LIVE_LOCAL_TTS_NAME;
    else process.env.LIVE_LOCAL_TTS_NAME = prevTts;
    if (prevAsr === undefined) delete process.env.LIVE_LOCAL_ASR_ENGINE;
    else process.env.LIVE_LOCAL_ASR_ENGINE = prevAsr;
  });

  // 1) Unprobed & no env overrides: must NOT fabricate GPU, Qwen3-TTS, or Sherpa-ONNX
  const hEmpty = await localControlHarness(t, () => stream(llmText('你好。')));
  const sEmpty = hEmpty.seen('session_attached').at(-1)?.data?.local_stack;
  assert.equal(sEmpty?.gpu, undefined);
  assert.equal(sEmpty?.tts, undefined);
  assert.equal(sEmpty?.asr, undefined);
  assert.equal(sEmpty?.llm_brand, undefined);

  // 2) Probed Kokoro TTS must show Kokoro TTS without Qwen icon
  setProbedLocalTtsHealth('http://127.0.0.1:6007', { engine: 'Kokoro TTS', model: 'kokoro-multi-lang-v1_1', volumeControl: true });
  const hKokoro = await localControlHarness(t, () => stream(llmText('你好。')));
  const sKokoro = hKokoro.seen('session_attached').at(-1)?.data?.local_stack;
  assert.equal(sKokoro?.tts, 'Kokoro TTS');
  assert.equal(sKokoro?.tts_brand, undefined);

  // 3) Probed Qwen3-TTS + GPU from /health + explicit Sherpa ASR (plain text, NO fake onnx brand)
  setProbedLocalTtsHealth('http://127.0.0.1:6007', {
    engine: 'faster_qwen3_tts',
    model: 'Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice',
    gpu: 'NVIDIA L4',
    volumeControl: true,
  });
  process.env.LIVE_LOCAL_ASR_ENGINE = 'Sherpa-ONNX · Paraformer';
  const hQwen = await localControlHarness(t, () => stream(llmText('你好。')));
  const sQwen = hQwen.seen('session_attached').at(-1)?.data?.local_stack;
  assert.equal(sQwen?.gpu, 'NVIDIA L4');
  assert.equal(sQwen?.gpu_brand, 'nvidia');
  assert.equal(sQwen?.tts, 'Qwen3-TTS');
  assert.equal(sQwen?.tts_brand, 'qwen');
  assert.equal(sQwen?.asr, 'Sherpa-ONNX · Paraformer');
  assert.equal(sQwen?.asr_brand, undefined);

  // 4) Local TTS reporting volumeControl: false must reject volume_db instead of faking success
  setProbedLocalTtsHealth('http://127.0.0.1:6007', { engine: 'Custom TTS', volumeControl: false });
  const hNoVol = await localControlHarness(t, () => stream(llmText('你好。')));
  hNoVol.send('media.output.configure', { volume_db: 6 });
  assert.ok(hNoVol.seen('error').some(e => e.data?.error?.code === 'unsupported_output_control'));
});

test('句尾只剩标点时 immediate 调速不误打断也不向 TTS 喂单标点', async t => {
  const h = await localControlHarness(t, () => stream(llmText('这艘古船保存十分完好。')));
  h.send('input.text', { text: '古船保存如何？' });
  await t.waitFor(() => assert.ok(h.tts.length >= 1));
  const run = (h.session as any).current;
  assert.ok(run, 'run should be active');
  // Simulate listener having already heard all words except the trailing period "。"
  const seg = run.segments[0];
  const segDur = (h.session as any).segmentMs(seg);
  run.ackedMs = Math.max(0, segDur - 1);
  const ttsBefore = h.tts.length;
  h.send('media.output.configure', { speed: 1.5, immediate: true });
  await new Promise(r => setTimeout(r, 40));
  assert.equal(h.tts.length, ttsBefore, 'must not re-synthesize punctuation-only tail');
  assert.ok(
    !h.seen('response.audio.stop').some(e => e.data?.reason === 'reconfigured'),
    'must not abort nearly-completed run on punctuation-only tail',
  );
});

test('换声追问答复不在 8 字处硬切词中，避免本地 TTS 断顿变调', async t => {
  let reqCount = 0;
  const h = await localControlHarness(t, () => {
    reqCount++;
    if (reqCount === 1) {
      return stream([
        `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_v1', type: 'function', function: { name: 'change_voice', arguments: '{"target":"3"}' } }] } }] })}\n\n`,
        'data: [DONE]\n\n',
      ]);
    }
    return stream(llmText('水密隔舱是这艘宋代海船最关键的结构之一，能防止整船进水。'));
  });
  h.send('input.text', { text: '请换成严肃专业的男声讲解员给我讲讲水密隔舱' });
  await t.waitFor(() => assert.ok(h.tts.length >= 1));
  const firstSpoken = String(h.tts[0]?.text ?? '');
  assert.ok(firstSpoken.includes('宋代海船'), `first TTS segment must not split mid-word: got ${JSON.stringify(firstSpoken)}`);
});

test('本地模式通过尾置上下文注入当前音色与性别，换声后刷新且不破坏前缀缓存', async t => {
  let reqCount = 0;
  const h = await localControlHarness(t, () => {
    reqCount++;
    if (reqCount === 1) {
      return stream([
        `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_v2', type: 'function', function: { name: 'change_voice', arguments: '{"target":"3"}' } }] } }] })}\n\n`,
        'data: [DONE]\n\n',
      ]);
    }
    return stream(llmText('好的，已经换成男声了。'));
  });
  h.send('input.text', { text: '换成男声' });
  await t.waitFor(() => assert.ok(h.requests.length >= 2));
  const prefix1 = String(h.requests[0]?.messages?.[0]?.content ?? '');
  const ctx1 = (h.requests[0]?.messages ?? []).map((m: any) => String(m.content ?? '')).join('\n');
  assert.ok(ctx1.includes('当前正在使用的音色：小V（ID=0，女声）'), 'missing current female voice in context');

  // Next turn after change_voice must inject updated male voice while keeping static system prefix byte-identical
  h.send('input.text', { text: '你现在是什么声音' });
  await t.waitFor(() => assert.ok(h.requests.length >= 3));
  const prefix3 = String(h.requests[2]?.messages?.[0]?.content ?? '');
  const ctx3 = (h.requests[2]?.messages ?? []).map((m: any) => String(m.content ?? '')).join('\n');
  assert.equal(prefix3, prefix1, 'static system prefix must remain byte-identical for KV cache hit');
  assert.ok(ctx3.includes('当前正在使用的音色：小朗（ID=3，男声）'), 'missing updated male voice in context');
  assert.ok(h.tts.every(t => typeof t.session_id === 'string' && t.session_id.startsWith('sess_')), 'every /tts call must forward session_id for per-session cancel isolation');
});

test('本地模式本人声音复刻上下文不注入写死性别，避免女用户被误判为男声', async t => {
  const h = await localControlHarness(t, () => stream(llmText('好的，正在用你的声音说话。')));
  (h.session as any).speaker = `clone:${(h.session as any).id}`;
  h.send('input.text', { text: '你现在用的是谁的声音' });
  await t.waitFor(() => assert.ok(h.requests.length >= 1));
  const ctx = (h.requests[0]?.messages ?? []).map((m: any) => String(m.content ?? '')).join('\n');
  assert.ok(ctx.includes('当前正在使用的音色：用户本人声音复刻'), 'cloned voice context missing');
  assert.ok(!/当前正在使用的音色：[^。\n]*男声/.test(ctx), 'cloned voice must never leak hardcoded male gender');
});
