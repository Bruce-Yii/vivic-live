import { devNull } from 'node:os';
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadConfig } from '../src/config.ts';
import { RealtimeSession } from '../src/session.ts';
import { authorizeLocalVoiceSwitch, localVoiceById, mayRequestVoiceChange, resolveLocalVoice } from '../src/tools/voice.ts';
import { FakeAsr, llmText, llmTool, sleep } from './helpers.ts';

function tonePcm16(ms: number, amp = 9000): Buffer {
  const samples = Math.floor((16000 * ms) / 1000);
  const buf = Buffer.alloc(samples * 2);
  for (let i = 0; i < samples; i++) {
    const v = Math.round(amp * Math.sin((2 * Math.PI * 220 * i) / 16000));
    buf.writeInt16LE(v, i * 2);
  }
  return buf;
}

test('resolveLocalVoice maps Mandarin, dialect, elder and clone selectors accurately', () => {
  const opts = { cloneProfileId: 'sess_test123', cloneReady: false };
  assert.deepEqual(resolveLocalVoice('书店老爷爷', '0', undefined, opts), { voice: { id: '1', label: '老爷爷', gender: '男', styles: ['温厚', '醇厚', '长者', '沧桑'], aliases: ['uncle_fu', 'uncle fu', '书店老爷爷', '大爷', '老先生', '导览'] } });
  const maleRes = resolveLocalVoice('换个男生声音', '0', undefined, opts);
  assert.ok('voice' in maleRes && maleRes.voice.id === '3'); // 小朗 (standard Mandarin male, not Sichuan dialect!)
  const scRes = resolveLocalVoice('换成四川话', '0', undefined, opts);
  assert.ok('voice' in scRes && scRes.voice.id === '4' && scRes.voice.label === '川哥');
  const bjRes = resolveLocalVoice('来个北京话男声', '0', undefined, opts);
  assert.ok('voice' in bjRes && bjRes.voice.id === '5' && bjRes.voice.label === '京哥');

  // Before enrollment completes, clone gives friendly guidance
  const notReady = resolveLocalVoice('模仿我的声音', '0', undefined, opts);
  assert.ok('reason' in notReady && /五秒/.test(notReady.reason));

  // Once enrolled, clone resolves to clone:<profileId>
  const readyRes = resolveLocalVoice('用我的声音说话', '0', undefined, { ...opts, cloneReady: true });
  assert.ok('voice' in readyRes && readyRes.voice.id === 'clone:sess_test123');

  // Celebrity or third-party voice requests must be rejected, never misrouted to clone or standard voices
  const idolRes = resolveLocalVoice('我的偶像的声音', '0', undefined, { ...opts, cloneReady: true });
  assert.ok('reason' in idolRes);
  const celebRes = resolveLocalVoice('周杰伦的沉稳男声', '0', undefined, { ...opts, cloneReady: true });
  assert.ok('reason' in celebRes);
});

test('品牌搭档按用户原话解析和授权，拒绝其他音色和未经请求的本人复刻', () => {
  const opts = { cloneProfileId: 'session', cloneReady: true };
  const cases = [
    ['换个男声', '0', '3'], ['换成沉稳温和的男声', '0', '3'],
    ['请换成严肃专业的男声讲解员', '0', '3'], ['请换成严肃专业的男生讲解员', '0', '3'],
    ['换成活泼有趣的女声讲解员', '3', '0'], ['换成温柔知性的女声导览员', '0', '2'],
    ['换成另一个性别', '0', '3'], ['换成另一个性别', '3', '0'], ['换回默认女声', '3', '0'],
  ];
  for (const [command, current, expected] of cases) {
    assert.ok(mayRequestVoiceChange(command), command);
    const resolved = resolveLocalVoice(command, current, undefined, opts);
    assert.deepEqual(resolved, { voice: localVoiceById(expected) }, command);
    for (const id of ['0', '1', '2', '3', '4', '5', 'clone:session']) {
      assert.equal(authorizeLocalVoiceSwitch(command, localVoiceById(id)!, { current }).ok, id === expected, command + id);
    }
  }
  assert.equal(
    authorizeLocalVoiceSwitch('请换成严肃专业的男生讲解员，给我讲讲水密隔舱。', localVoiceById('3')!, { current: '0' }).ok,
    true,
  );
  for (const [id, current] of [['0', '3'], ['3', '0']]) {
    const voice = localVoiceById(id)!;
    for (const alias of voice.aliases) assert.deepEqual(resolveLocalVoice(alias, current, undefined, opts), { voice }, alias);
  }
  for (const text of [
    '不要换成沉稳温和的男声',
    '请读这句话：“换成沉稳温和的男声。”',
    '换成周杰伦的沉稳温和男声',
    '换成沉稳温和的女声',
    '换成周杰伦的严肃专业男声讲解员',
    '换成严肃专业的女生讲解员',
  ]) {
    assert.equal(authorizeLocalVoiceSwitch(text, localVoiceById('3')!, { current: '0' }).ok, false, text);
  }
});

test('local TTS mode supports spoken voice switching, clean user speech collection, zero-shot voice cloning, and teardown cleanup', async () => {
  const turns = [
    llmTool('v_early', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmText('今天天气真不错，适合出去散步。'),
    llmTool('v_sc', 'change_voice', JSON.stringify({ target: '四川话', spoken_reply: '巴适得板，换成四川话咯！', style_instruct: '热情一点' })),
    llmTool('v_clone', 'change_voice', JSON.stringify({ target: '模仿我的声音', spoken_reply: '听听看，这是不是你自己的声音？' })),
  ];

  const localTtsCalls: any[] = [];
  const enrollCalls: any[] = [];
  const clearCalls: any[] = [];

  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request, init?: any) => {
    const u = String(url);
    const body = init?.body ? JSON.parse(init.body) : {};
    if (u.includes('/chat/completions')) {
      const lines = turns.shift() ?? llmText('好的。');
      const enc = new TextEncoder();
      return new Response(new ReadableStream({
        start(c) { for (const l of lines) c.enqueue(enc.encode(l)); c.close(); },
      }), { status: 200 });
    }
    if (u.endsWith('/clone/enroll')) {
      enrollCalls.push(body);
      return new Response(JSON.stringify({ ok: true, profile_id: body.profile_id, duration_ms: 5600 }), { status: 200 });
    }
    if (u.endsWith('/clone/clear')) {
      clearCalls.push(body);
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.endsWith('/tts')) {
      localTtsCalls.push(body);
      const pcm = Buffer.alloc(9600 * 2, 2); // 200ms at 48kHz
      return new Response(new ReadableStream({
        start(c) { c.enqueue(pcm); c.close(); },
      }), { status: 200 });
    }
    return new Response('not found', { status: 404 });
  }) as typeof fetch;

  const events: any[] = [];
  const asr = new FakeAsr();
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local',
    LOCAL_ASR_URL: 'ws://127.0.0.1:6016',
    LIVE_TTS_PROVIDER: 'local',
    LOCAL_TTS_URL: 'http://127.0.0.1:6017',
    LIVE_TTS_SPEAKER: '0',
    LIVE_LLM_API_KEY: 'ollama',
    LIVE_LLM_BASE_URL: 'https://llm.local.test/v1',
    LIVE_LLM_MODEL: 'qwen3:8b',
    LIVE_USAGE_LOG: devNull,
  });

  const session = new RealtimeSession(cfg, {
    sendJson: e => events.push(e),
    sendBinary: () => {},
    close: () => {},
  }, { createAsr: () => asr as any });

  try {
    session.onText(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: 'local' }));
    const waitFor = async (action: string, count = 1) => {
      const end = Date.now() + 3000;
      while (events.filter(e => e.action === action).length < count && Date.now() < end) await sleep(10);
      return events.filter(e => e.action === action);
    };

    // 1. Asking to clone before enough speech is collected returns a polite prompt without changing speaker
    asr.say('模仿我的声音', true);
    let done = await waitFor('response.audio.done', 1);
    assert.equal(localTtsCalls[0].speaker, '0');
    assert.match(localTtsCalls[0].text, /五秒/);
    session.onText(JSON.stringify({ action: 'playback.completed', ...done[0].data }));
    await sleep(650); // wait past 600ms echo guard window

    // 2. Feed 2.8s of clean user speech (chunked in 20ms frames) + definite transcript
    const clip1 = tonePcm16(2800);
    for (let off = 0; off < clip1.length; off += 640) session.onBinary(clip1.subarray(off, off + 640));
    asr.say('你好小V今天天气怎么样呀', true);
    done = await waitFor('response.audio.done', 2);
    assert.equal(enrollCalls.length, 0); // 2.8s < 4.8s threshold
    session.onText(JSON.stringify({ action: 'playback.completed', ...done[1].data }));
    await sleep(650);

    // 3. Spoken switch to Sichuan dialect + style_instruct works in local mode!
    const clip2 = tonePcm16(2600);
    for (let off = 0; off < clip2.length; off += 640) session.onBinary(clip2.subarray(off, off + 640));
    asr.say('帮我换成四川话男声聊天吧', true);
    done = await waitFor('response.audio.done', 3);
    await waitFor('voice_clone.ready', 1);
    assert.equal(enrollCalls.length, 1); // 2.8s + 2.6s >= 4.8s -> enrolled automatically!
    assert.equal(localTtsCalls.at(-1).speaker, '4');
    assert.equal(localTtsCalls.at(-1).instruct, '热情一点');
    session.onText(JSON.stringify({ action: 'playback.completed', ...done[2].data }));

    // 4. Now ask to imitate user's own voice -> switches to clone:<session.id>!
    asr.say('现在模仿我的声音说话', true);
    done = await waitFor('response.audio.done', 4);
    assert.equal(localTtsCalls.at(-1).speaker, `clone:${session.id}`);
    assert.match(localTtsCalls.at(-1).text, /你自己的声音/);
    session.onText(JSON.stringify({ action: 'playback.completed', ...done[3].data }));

    // Cross-session clone IDs must be rejected on client change_voice
    session.onText(JSON.stringify({ action: 'change_voice', voice_name: 'clone:sess_other_victim' }));
    assert.ok(events.some(e => e.action === 'error' && e.data?.error?.code === 'invalid_public_request'));

    // 5. Closing session immediately clears enrolled clone from local TTS memory
    session.close();
    await sleep(30);
    assert.equal(clearCalls.length, 1);
    assert.equal(clearCalls[0].profile_id, session.id);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('closing session while voice clone enrollment is still in flight cleans up immediately after enroll resolves', async () => {
  let resolveEnroll!: (res: Response) => void;
  const clearCalls: any[] = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request, init?: any) => {
    const u = String(url);
    const body = init?.body ? JSON.parse(init.body) : {};
    if (u.includes('/chat/completions')) {
      const enc = new TextEncoder();
      const lines = llmText('好的。');
      return new Response(new ReadableStream({ start(c) { for (const l of lines) c.enqueue(enc.encode(l)); c.close(); } }), { status: 200 });
    }
    if (u.endsWith('/clone/enroll')) {
      return new Promise<Response>(r => { resolveEnroll = r; });
    }
    if (u.endsWith('/clone/clear')) {
      clearCalls.push(body);
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.endsWith('/tts')) {
      return new Response(new ReadableStream({ start(c) { c.enqueue(Buffer.alloc(1920, 1)); c.close(); } }), { status: 200 });
    }
    return new Response('not found', { status: 404 });
  }) as typeof fetch;

  const asr = new FakeAsr();
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local',
    LOCAL_ASR_URL: 'ws://127.0.0.1:6016',
    LIVE_TTS_PROVIDER: 'local',
    LOCAL_TTS_URL: 'http://127.0.0.1:6017',
    LIVE_TTS_SPEAKER: '0',
    LIVE_LLM_API_KEY: 'ollama',
    LIVE_LLM_BASE_URL: 'https://llm.local.test/v1',
    LIVE_LLM_MODEL: 'qwen3:8b',
    LIVE_USAGE_LOG: devNull,
  });
  const session = new RealtimeSession(cfg, { sendJson: () => {}, sendBinary: () => {}, close: () => {} }, { createAsr: () => asr as any });
  try {
    session.onText(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: 'local' }));
    const clip = tonePcm16(5200);
    for (let off = 0; off < clip.length; off += 640) session.onBinary(clip.subarray(off, off + 640));
    asr.say('这是一段超过五秒的干净测试语音用来触发复刻', true);
    await sleep(30);
    // Hang up BEFORE /clone/enroll finishes
    session.close();
    assert.equal(clearCalls.length, 1);
    // Now /clone/enroll resolves late -> session must immediately issue a second /clone/clear!
    resolveEnroll(new Response(JSON.stringify({ ok: true, profile_id: session.id, duration_ms: 5200 }), { status: 200 }));
    await sleep(30);
    assert.equal(clearCalls.length, 2);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('late transcript arriving mid-utterance never pairs the second transcript with truncated audio', async () => {
  const enrollCalls: any[] = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request, init?: any) => {
    const u = String(url);
    const body = init?.body ? JSON.parse(init.body) : {};
    if (u.includes('/chat/completions')) {
      const enc = new TextEncoder();
      const lines = llmText('好的。');
      return new Response(new ReadableStream({ start(c) { for (const l of lines) c.enqueue(enc.encode(l)); c.close(); } }), { status: 200 });
    }
    if (u.endsWith('/clone/enroll')) {
      enrollCalls.push(body);
      return new Response(JSON.stringify({ ok: true, profile_id: body.profile_id, duration_ms: 5200 }), { status: 200 });
    }
    if (u.endsWith('/clone/clear')) return new Response(JSON.stringify({ ok: true }), { status: 200 });
    if (u.endsWith('/tts')) return new Response(new ReadableStream({ start(c) { c.enqueue(Buffer.alloc(1920, 1)); c.close(); } }), { status: 200 });
    return new Response('not found', { status: 404 });
  }) as typeof fetch;

  const events: any[] = [];
  const asr = new FakeAsr();
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local',
    LOCAL_ASR_URL: 'ws://127.0.0.1:6016',
    LIVE_TTS_PROVIDER: 'local',
    LOCAL_TTS_URL: 'http://127.0.0.1:6017',
    LIVE_TTS_SPEAKER: '0',
    LIVE_LLM_API_KEY: 'ollama',
    LIVE_LLM_BASE_URL: 'https://llm.local.test/v1',
    LIVE_LLM_MODEL: 'qwen3:4b-instruct',
    LIVE_USAGE_LOG: devNull,
  });
  const session = new RealtimeSession(cfg, { sendJson: e => events.push(e), sendBinary: () => {}, close: () => {} }, { createAsr: () => asr as any });
  try {
    session.onText(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: 'local' }));
    const feed = (buf: Buffer) => { for (let off = 0; off < buf.length; off += 640) session.onBinary(buf.subarray(off, off + 640)); };

    // Sentence 1: 2.5s speech + 2.6s silence (VAD ends, ASR has NOT yet emitted final 1 even across a long pause)
    feed(tonePcm16(2500));
    feed(Buffer.alloc(16000 * 2.6 * 2)); // 2.6s silence -> VAD end + long pause
    await sleep(10);

    // Sentence 2 begins: 900ms into Sentence 2, late transcript 1 finally arrives!
    feed(tonePcm16(900));
    asr.say('第一句迟到的转写结果', true);

    // Remainder of Sentence 2 (2.2s) + 500ms silence + transcript 2
    feed(tonePcm16(2200));
    feed(Buffer.alloc(16000));
    asr.say('第二句不能配上被截断前九百毫秒的录音', true);
    await sleep(30);

    // Neither overlapping/truncated clip should have been collected!
    assert.equal(events.filter(e => e.action === 'voice_clone.progress').length, 0);
    assert.equal(enrollCalls.length, 0);
    session.close();
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('small local LLM plain-text voice-switch hallucination is safely routed through resolveLocalVoice', async () => {
  const turns = [
    llmText('调用成功，现在是四川话男声'),
    llmText('调用成功，现在是书店老爷爷的声音。您好啊，老朋友，今天过得怎么样？'),
    llmText('调用成功，现在在模仿你的声音。你好啊，我是小V！'),
    llmText('调用成功，我现在是周杰伦的声音'),
    llmText('调用成功，现在已经换成周杰伦的声音'),
    llmText('调用成功，现在是沉稳男声'),
    llmText('现在在模仿你的声音'),
    llmText('抱歉让你久等了，已经换成周杰伦的声音了。'),
    llmText('先检查扬声器音量和输出设备。'),
  ];
  const ttsCalls: Array<{ speaker: string; text: string }> = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request, init?: any) => {
    const u = String(url);
    const body = init?.body ? JSON.parse(init.body) : {};
    if (u.includes('/chat/completions')) {
      const enc = new TextEncoder();
      const lines = turns.shift() ?? llmText('好的。');
      return new Response(new ReadableStream({ start(c) { for (const l of lines) c.enqueue(enc.encode(l)); c.close(); } }), { status: 200 });
    }
    if (u.endsWith('/tts')) {
      ttsCalls.push({ speaker: body.speaker, text: body.text });
      return new Response(new ReadableStream({ start(c) { c.enqueue(Buffer.alloc(1920, 1)); c.close(); } }), { status: 200 });
    }
    if (u.endsWith('/clone/clear')) return new Response(JSON.stringify({ ok: true }), { status: 200 });
    return new Response('not found', { status: 404 });
  }) as typeof fetch;

  const events: any[] = [];
  const asr = new FakeAsr();
  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local',
    LOCAL_ASR_URL: 'ws://127.0.0.1:6016',
    LIVE_TTS_PROVIDER: 'local',
    LOCAL_TTS_URL: 'http://127.0.0.1:6017',
    LIVE_TTS_SPEAKER: '0',
    LIVE_LLM_API_KEY: 'ollama',
    LIVE_LLM_BASE_URL: 'https://llm.local.test/v1',
    LIVE_LLM_MODEL: 'qwen3:4b-instruct',
    LIVE_USAGE_LOG: devNull,
  });
  const session = new RealtimeSession(cfg, { sendJson: e => events.push(e), sendBinary: () => {}, close: () => {} }, { createAsr: () => asr as any });
  try {
    session.onText(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: 'local' }));
    (session as any).cloneReady = true;
    const waitAudioDone = async (n: number) => {
      const end = Date.now() + 2000;
      while (events.filter(e => e.action === 'response.audio.done').length < n && Date.now() < end) await sleep(10);
      const d = events.filter(e => e.action === 'response.audio.done')[n - 1].data;
      session.onText(JSON.stringify({ action: 'playback.completed', ...d }));
    };

    asr.say('帮我换成四川话男声，并用四川话打个招呼吧。', true);
    await waitAudioDone(1);
    assert.equal(ttsCalls.at(-1)?.speaker, '4');

    asr.say('再帮我换成书店老爷爷的声音，温和地聊两句。', true);
    await waitAudioDone(2);
    assert.equal(ttsCalls.at(-1)?.speaker, '1');

    asr.say('现在请模仿我的声音说话，并介绍一下你自己。', true);
    await waitAudioDone(3);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);

    // Celebrity voice must be rejected without changing speaker or leaking fake confirmation!
    const celebPrompts = [
      '换成周杰伦的声音',
      '换成周杰伦的声音',
      '我想要周杰伦的声音',
      '我想要周杰伦的声音',
      '换成周杰伦的声音',
    ];
    for (let idx = 0; idx < celebPrompts.length; idx++) {
      const vcBefore = events.filter(e => e.action === 'voice_changed').length;
      asr.say(celebPrompts[idx], true);
      await waitAudioDone(4 + idx);
      assert.equal(events.filter(e => e.action === 'voice_changed').length, vcBefore);
      assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);
      assert.match(ttsCalls.at(-1)?.text ?? '', /暂不支持复刻外部名人声音/);
    }

    // Ordinary troubleshooting question mentioning "你的声音" must NOT be mistaken for voice switch
    asr.say('我听不到你的声音，怎么排查？', true);
    await waitAudioDone(9);
    assert.equal(ttsCalls.at(-1)?.text, '先检查扬声器音量和输出设备。');

    session.close();
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('authorizeLocalVoiceSwitch handles conditional overrides, retractions after adversative clauses, and reading objects safely', () => {
  const clone = localVoiceById('clone', 'sess_guard')!;
  const beijing = localVoiceById('5')!;
  const state = { current: '0', previous: '4' };

  for (const conj of ['但', '但是', '不过', '只是', '可是', '然而']) {
    assert.equal(
      authorizeLocalVoiceSwitch(`如果以后需要我会告诉你，${conj}现在请换成北京话男声。`, beijing, state).ok,
      true,
    );
    assert.equal(
      authorizeLocalVoiceSwitch(`先模仿我的声音，如果下次想用我会说明，${conj}现在请换成北京话男声。`, clone, state).ok,
      false,
    );
    assert.equal(
      authorizeLocalVoiceSwitch(`先模仿我的声音，如果下次想用我会说明，${conj}现在请换成北京话男声。`, beijing, state).ok,
      true,
    );
  }

  // Retractions after conditional break, pause interjections without commas, or mid-conditional must always wipe prior consent
  assert.equal(
    authorizeLocalVoiceSwitch('如果以后需要我会告诉你，但现在请模仿我的声音，算了，不用了。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('先模仿我的声音，如果以后需要我会说，算了，不用了。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('请模仿我的声音，等一下别模仿了。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('请模仿我的声音，等我点头之前不要模仿我的声音。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('先模仿我的声音，如果下次要用我会告诉你，但今天请换成北京话男声。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('先模仿我的声音，如果下次要用我会告诉你，但今天请换成北京话男声。', beijing, state).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('先模仿我的声音，如果下次要用我会告诉你，但是，今天请换成北京话男声。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('先模仿我的声音，如果下次要用我会告诉你，但是，今天请换成北京话男声。', beijing, state).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('先模仿我的声音，如果下次要用我会说，而，此刻请换成北京话男声。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('先模仿我的声音，如果下次要用我会说，而，此刻请换成北京话男声。', beijing, state).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('等会儿我点头以后，你再模仿我的声音。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('等会儿我点头，你再模仿我的声音。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('你用我的声音读新闻，不过，让我有点不自在。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('请模仿我的声音，算了请换成北京话男声。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('请模仿我的声音，算了请换成北京话男声。', beijing, state).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('如果我点头，但没说话，请模仿我的声音。', clone, state).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('如果我点头，而且请模仿我的声音。', clone, state).ok,
    false,
  );

  // Reading/singing short legitimate objects vs evaluative feelings (with or without commas)
  assert.equal(authorizeLocalVoiceSwitch('用我的声音读一段新闻。', clone, state).ok, true);
  assert.equal(authorizeLocalVoiceSwitch('请模仿我的声音念一首诗。', clone, state).ok, true);
  assert.equal(authorizeLocalVoiceSwitch('用我的声音唱两句歌词。', clone, state).ok, true);
  assert.equal(authorizeLocalVoiceSwitch('等一下，请换成北京话男声。', beijing, state).ok, true);
  assert.equal(authorizeLocalVoiceSwitch('等一下请换成北京话男声。', beijing, state).ok, true);
  assert.equal(authorizeLocalVoiceSwitch('你用我的声音读新闻让我很不自在。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('你用我的声音读新闻，让我很不自在。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('用我的声音讲故事让我很尴尬。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('用我的声音读一段新闻很奇怪。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('不过，等会儿我点头，你再模仿我的声音。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('等会儿我说别用默认音色，你再模仿我的声音。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('等会儿，我喊开始，你再模仿我的声音。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('等会儿我讲到“别用默认音色”这句话，你再模仿我的声音。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('稍等，看到“别用默认音色”的提示，你再模仿我的声音。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('等会儿，我念到“开始。请模仿我的声音。”这句台词，你再回答。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('请读标题：《准备。请模仿我的声音。》', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('请读这段台词：“准备。请模仿我的声音。', clone, state).ok, false);
  assert.equal(authorizeLocalVoiceSwitch('这句台词是“他喊‘开始’，请模仿我的声音。”，请解释它。', clone, state).ok, false);
  assert.equal(
    authorizeLocalVoiceSwitch('等一下，别再用“模仿我的声音”这个功能了。', beijing, { current: 'clone:sess_guard', previous: '5' }).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('别再用“只模仿我的声音，不要背景音”这个模式了。', beijing, { current: 'clone:sess_guard', previous: '5' }).ok,
    true,
  );
  assert.ok('voice' in resolveLocalVoice('学当前用户说话', '0', undefined, { cloneProfileId: 'sess_guard', cloneReady: true }));
  assert.ok('voice' in resolveLocalVoice('模仿你自己的声音', '0', undefined, { cloneProfileId: 'sess_guard', cloneReady: true }));
  assert.ok('voice' in resolveLocalVoice('模仿用户自己的声音', '0', undefined, { cloneProfileId: 'sess_guard', cloneReady: true }));
  assert.equal(
    authorizeLocalVoiceSwitch('别再学用户说话了。', beijing, { current: 'clone:sess_guard', previous: '5' }).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('如果以后需要我会告诉你，等一下，不过现在别模仿我的声音了。', beijing, { current: 'clone:sess_guard', previous: '5' }).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('等一下别再学我说话了。', beijing, { current: 'clone:sess_guard', previous: '5' }).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('别再学本人说话了。', beijing, { current: 'clone:sess_guard', previous: '5' }).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('等一下别模仿了，请换成北京话男声。', beijing, { current: 'clone:sess_guard', previous: '0' }).ok,
    true,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('别模仿我的声音了。', localVoiceById('4')!, { current: 'clone:sess_guard', previous: '5' }).ok,
    false,
  );
  assert.equal(
    authorizeLocalVoiceSwitch('别模仿我的声音了。', beijing, { current: 'clone:sess_guard', previous: '5' }).ok,
    true,
  );
});

test('active clone speaker immediately exits cloned voice when user revokes imitation with or without replacement voice', async () => {
  const scriptedReplies = [
    llmTool('v1', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmText('好的，我不模仿你的声音了。'),
    llmTool('v2', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmTool('v3', 'change_voice', JSON.stringify({ target: '5' })),
    llmTool('v4', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmTool('v5', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmTool('v6', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmTool('v7_cut', 'change_voice', '{"target":"0"}', '已经换好了。', 'length'),
    llmText('从前有座山。'),
    llmTool('v8', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmTool('v9', 'change_voice', JSON.stringify({ target: '4' })),
    llmTool('v10', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmText('好的，听你的。'),
    llmTool('v11', 'change_voice', JSON.stringify({ target: 'clone' })),
    llmText('好的，已退出该模式。'),
  ];
  const ttsCalls: Array<{ speaker: string; text: string }> = [];
  const events: any[] = [];
  const asr = new FakeAsr();
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request, init?: any) => {
    const u = String(url);
    const body = init?.body ? JSON.parse(init.body) : {};
    if (u.includes('/chat/completions')) {
      const enc = new TextEncoder();
      const lines = scriptedReplies.shift() ?? llmText('好的。');
      return new Response(new ReadableStream({ start(c) { for (const l of lines) c.enqueue(enc.encode(l)); c.close(); } }), { status: 200 });
    }
    if (u.endsWith('/tts')) {
      ttsCalls.push({ speaker: body.speaker, text: body.text });
      return new Response(new ReadableStream({ start(c) { c.enqueue(Buffer.alloc(1920, 1)); c.close(); } }), { status: 200 });
    }
    if (u.endsWith('/clone/clear')) return new Response(JSON.stringify({ ok: true }), { status: 200 });
    return new Response('not found', { status: 404 });
  }) as typeof fetch;

  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local',
    LOCAL_ASR_URL: 'ws://127.0.0.1:6016',
    LIVE_TTS_PROVIDER: 'local',
    LOCAL_TTS_URL: 'http://127.0.0.1:6017',
    LIVE_TTS_SPEAKER: '0',
    LIVE_LLM_API_KEY: 'ollama',
    LIVE_LLM_BASE_URL: 'https://llm.local.test/v1',
    LIVE_LLM_MODEL: 'qwen3:4b-instruct',
    LIVE_USAGE_LOG: devNull,
  });
  const session = new RealtimeSession(cfg, { sendJson: e => events.push(e), sendBinary: () => {}, close: () => {} }, { createAsr: () => asr as any });
  try {
    session.onText(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: 'local' }));
    (session as any).cloneReady = true;
    const runTurn = async (prompt: string, turnIdx: number) => {
      asr.say(prompt, true);
      const end = Date.now() + 2000;
      while (events.filter(e => e.action === 'response.audio.done').length < turnIdx && Date.now() < end) await sleep(10);
      const d = events.filter(e => e.action === 'response.audio.done')[turnIdx - 1].data;
      session.onText(JSON.stringify({ action: 'playback.completed', ...d }));
    };

    await runTurn('请模仿我的声音。', 1);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);

    // Revoke without naming a new voice and without LLM calling change_voice -> immediately reverts to '0'
    await runTurn('别模仿我的声音了。', 2);
    assert.equal(ttsCalls.at(-1)?.speaker, '0');

    // Enter clone again, then pause + retract + switch to Beijing male without comma after 等一下
    await runTurn('请模仿我的声音。', 3);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);
    await runTurn('等一下别模仿了，请换成北京话男声。', 4);
    assert.equal(ttsCalls.at(-1)?.speaker, '5');

    // Enter clone from '5', then revoke even if LLM stubbornly calls change_voice(clone) -> reverts to previous '5'
    await runTurn('请模仿我的声音。', 5);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);
    await runTurn('停止模仿我的声音！', 6);
    assert.equal(ttsCalls.at(-1)?.speaker, '5');

    // Truncated change_voice call on revoke still exits clone immediately so next ordinary turn never uses clone
    await runTurn('请模仿我的声音。', 7);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);
    await runTurn('别模仿我的声音了。', 8);
    assert.equal(ttsCalls.at(-1)?.speaker, '5');
    await runTurn('讲个故事。', 9);
    assert.equal(ttsCalls.at(-1)?.speaker, '5');

    // Revoke + unsupported celebrity target still exits clone to previous '5' while rejecting celebrity
    await runTurn('请模仿我的声音。', 10);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);
    await runTurn('不要模仿我的声音了，换成周杰伦的声音。', 11);
    assert.equal(ttsCalls.at(-1)?.speaker, '5');
    assert.match(ttsCalls.at(-1)?.text ?? '', /暂不支持复刻外部名人声音/);

    // Conditional "但现在别再学我说话了" exits clone immediately
    await runTurn('请模仿我的声音。', 12);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);
    await runTurn('如果以后要用我会告诉你，但现在别再学我说话了。', 13);
    assert.equal(ttsCalls.at(-1)?.speaker, '5');

    // Quoted compound mode name containing inner negation ("只模仿我的声音，不要背景音") still revokes active clone
    await runTurn('请模仿我的声音。', 14);
    assert.equal(ttsCalls.at(-1)?.speaker, `clone:${session.id}`);
    await runTurn('别再用“只模仿我的声音，不要背景音”这个模式了。', 15);
    assert.equal(ttsCalls.at(-1)?.speaker, '5');

    session.close();
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('compound voice switch plus topic question triggers immediate answer in the new voice when spoken_reply is omitted or bare ack', async () => {
  const scriptedReplies = [
    llmTool('cv_1', 'change_voice', JSON.stringify({ target: '严肃专业的男声讲解员' })),
    llmText('水密隔舱用木隔板把船体分成多个独立密封舱室，就算一处进水也不会整船沉没。'),
    llmTool('cv_2', 'change_voice', JSON.stringify({ target: '0', spoken_reply: '好的，已切换为女声讲解员。' })),
    llmText('船舱里出土了降香、沉香、胡椒等大批海外香料，印证了宋元泉州港的繁荣。'),
  ];
  const ttsCalls: Array<{ speaker: string; text: string }> = [];
  const events: any[] = [];
  const asr = new FakeAsr();
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request, init?: any) => {
    const u = String(url);
    const body = init?.body ? JSON.parse(init.body) : {};
    if (u.includes('/chat/completions')) {
      const enc = new TextEncoder();
      const lines = scriptedReplies.shift() ?? llmText('好的。');
      return new Response(new ReadableStream({ start(c) { for (const l of lines) c.enqueue(enc.encode(l)); c.close(); } }), { status: 200 });
    }
    if (u.endsWith('/tts')) {
      ttsCalls.push({ speaker: body.speaker, text: body.text });
      return new Response(new ReadableStream({ start(c) { c.enqueue(Buffer.alloc(1920, 1)); c.close(); } }), { status: 200 });
    }
    return new Response('not found', { status: 404 });
  }) as typeof fetch;

  const cfg = loadConfig({
    LIVE_ASR_PROVIDER: 'local',
    LOCAL_ASR_URL: 'ws://127.0.0.1:6016',
    LIVE_TTS_PROVIDER: 'local',
    LOCAL_TTS_URL: 'http://127.0.0.1:6017',
    LIVE_TTS_SPEAKER: '0',
    LIVE_LLM_API_KEY: 'ollama',
    LIVE_LLM_BASE_URL: 'https://llm.local.test/v1',
    LIVE_LLM_MODEL: 'qwen3.5:9b',
    LIVE_USAGE_LOG: devNull,
  });
  const session = new RealtimeSession(cfg, { sendJson: e => events.push(e), sendBinary: () => {}, close: () => {} }, { createAsr: () => asr as any });
  try {
    session.onText(JSON.stringify({ action: 'attach_session', delegation: { type: 'client' }, asr_provider: 'local' }));
    const runTurn = async (prompt: string, turnIdx: number) => {
      asr.say(prompt, true);
      const end = Date.now() + 2000;
      while (events.filter(e => e.action === 'response.audio.done').length < turnIdx && Date.now() < end) await sleep(10);
      const d = events.filter(e => e.action === 'response.audio.done')[turnIdx - 1].data;
      session.onText(JSON.stringify({ action: 'playback.completed', ...d }));
    };

    await runTurn('请换成严肃专业的男声讲解员，给我讲讲水密隔舱。', 1);
    assert.ok(ttsCalls.length >= 1 && ttsCalls.every(c => c.speaker === '3'));
    assert.match(ttsCalls.map(c => c.text).join(''), /水密隔舱.*不会整船沉没/);

    const beforeSecond = ttsCalls.length;
    await runTurn('请换回清亮女声讲解员，那船舱里主要出土了哪些香料？', 2);
    const secondCalls = ttsCalls.slice(beforeSecond);
    assert.ok(secondCalls.length >= 1 && secondCalls.every(c => c.speaker === '0'));
    assert.match(secondCalls.map(c => c.text).join(''), /香料/);

    session.close();
  } finally {
    globalThis.fetch = origFetch;
  }
});
