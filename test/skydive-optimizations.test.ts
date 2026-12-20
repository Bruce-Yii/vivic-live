import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { devNull } from 'node:os';
import { classifyFastControl, isFastControlPrefix, isSpeculativeMatch } from '../src/controls.ts';
import { bargeIn, endsWithQuestion, isAffirmation, isNonverbal } from '../src/turn.ts';
import { loadConfig } from '../src/config.ts';
import { RealtimeSession } from '../src/session.ts';
import { createOpenAiVisionProvider, isSensitiveScreenContext, normalizeScreenContext, sanitizeUrlForVision, validateAndSnapAnnotations, VisionFrameStore } from '../src/vision.ts';
import { DeepSeekChunkedAsr } from '../src/providers/deepseekAsr.ts';
import { FakeAsr, harness, llmText, llmTool, mockFetch, sleep, type Script } from './helpers.ts';

const VALID_JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0xff, 0xd9]);
const VALID_JPEG_2 = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x02, 0xff, 0xd9]);

function loudPcm(ms: number): Buffer {
  const samples = Math.floor(ms * 16);
  const buf = Buffer.alloc(samples * 2);
  for (let i = 0; i < samples; i++) buf.writeInt16LE(i % 2 === 0 ? 8000 : -8000, i * 2);
  return buf;
}

function silentPcm(ms: number): Buffer {
  return Buffer.alloc(Math.floor(ms * 16) * 2);
}

test('classifyFastControl matches deterministic Chinese/English commands and strictly rejects task sentences and high-risk approvals', () => {
  const base = { speaking: false, paused: false, runningDelegations: 0, autoEndCall: true, personaNames: ['小V'] };
  assert.equal(classifyFastControl('大声点', base), 'volume_up');
  assert.equal(classifyFastControl('再大声一点儿', base), 'volume_up');
  assert.equal(classifyFastControl('声音再大一点', base), 'volume_up');
  assert.equal(classifyFastControl('你说话快一点', base), 'speed_up');
  assert.equal(classifyFastControl('再快点儿', base), 'speed_up');
  assert.equal(classifyFastControl('小V，大声点', base), 'volume_up');
  assert.equal(classifyFastControl('小V，不对', base), null);
  assert.equal(classifyFastControl('小V，大声点，然后查天气', base), null);
  assert.equal(classifyFastControl('麻烦小声一点。', base), 'volume_down');
  assert.equal(classifyFastControl('说快一点！', base), 'speed_up');
  assert.equal(classifyFastControl('语速慢点', base), 'speed_down');
  assert.equal(classifyFastControl('恢复正常语速', base), 'speed_reset');
  assert.equal(classifyFastControl('please speak louder', base), 'volume_up');

  // State-gated intents
  assert.equal(classifyFastControl('暂停一下', base), null);
  assert.equal(classifyFastControl('暂停一下', { ...base, speaking: true }), 'pause_output');
  assert.equal(classifyFastControl('暂停一会儿', { ...base, speaking: true }), 'pause_output');
  // Standard barge-in stop words must NOT be hijacked as soft pause_output
  for (const bargeWord of ['停一下', '等一下', '先别说', 'hold on', 'wait a sec']) {
    assert.equal(classifyFastControl(bargeWord, { ...base, speaking: true }, 'all'), null, bargeWord);
  }
  assert.equal(classifyFastControl('继续说', { ...base, paused: false }), null);
  assert.equal(classifyFastControl('继续说', { ...base, paused: true }), 'resume_output');
  assert.equal(classifyFastControl('继续往下讲', { ...base, paused: true }), 'resume_output');
  assert.equal(classifyFastControl('取消任务', base), null);
  assert.equal(classifyFastControl('取消任务', { ...base, runningDelegations: 1 }), 'cancel_task');
  assert.equal(classifyFastControl('取消任务', { ...base, runningDelegations: 2 }), null);

  // Instant farewell only in 'all' mode with no running delegations; ambiguous '先这样' must NOT hang up
  assert.equal(classifyFastControl('拜拜', base, 'standard'), null);
  assert.equal(classifyFastControl('拜拜', base, 'all'), 'farewell');
  assert.equal(classifyFastControl('先这样', base, 'all'), null);
  assert.equal(classifyFastControl('拜拜', { ...base, runningDelegations: 1 }, 'all'), null);

  // Task-like sentences & connectors must NEVER be swallowed
  for (const taskSentence of [
    '取消我下午三点的会议',
    '停止计时器',
    '大声点，然后查一下天气',
    '快点帮我查一下航班',
    '暂停一下并且保存记录',
    'cancel my 3pm meeting',
    'stop the timer',
  ]) {
    assert.equal(classifyFastControl(taskSentence, { ...base, speaking: true, runningDelegations: 1 }, 'all'), null, taskSentence);
  }

  // Hard redline: voice approval / confirmation words NEVER classify as a control
  for (const approval of ['确认', '发吧', '发送', '同意', '付款', '买吧', '删除', '提交', 'yes', 'send it', 'confirm', 'approve']) {
    assert.equal(classifyFastControl(approval, { ...base, speaking: true, runningDelegations: 1 }, 'all'), null, approval);
  }
});

test('isSpeculativeMatch tolerates trailing modal particles while rejecting semantic edits', () => {
  assert.equal(isSpeculativeMatch('明天北京天气怎么样', '明天北京天气怎么样？'), true);
  assert.equal(isSpeculativeMatch('明天北京天气怎么样', '明天北京天气怎么样啊'), true);
  assert.equal(isSpeculativeMatch('你是学生', '你是学生么'), false);
  assert.equal(isSpeculativeMatch('明天北京天气怎么样', '明天上海天气怎么样'), false);
  assert.equal(isSpeculativeMatch('帮我查一下', '帮我查一下明天去杭州的高铁'), false);
});

test('zero-LLM fast controls adjust volume/speed, pause/resume playback, cancel single delegation, and support opt-in instant farewell', async t => {
  const h = harness({
    llm: () => llmTool('d1', 'delegate_task', JSON.stringify({ objective: '调研竞品价格' }), '好的，我让后台先帮你仔细调研一下各家竞品的价格区间，有结果后马上汇报给你。'),
    ttsChunks: 8,
    ttsDelayMs: 5,
  });
  t.after(() => h.session.close());

  // 1. Volume up: 0 LLM calls, unmistakable +6 dB step!
  h.asr.say('大声一点', true);
  await h.waitFor('response.audio.done', 1);
  assert.equal(h.requests.length, 0, 'volume control must bypass LLM completely');
  const cfgEv = h.find('media.output.configured').at(-1);
  assert.equal(cfgEv.data.volume_db, 6);
  const ctrlEv = h.find('control.executed').at(-1);
  assert.equal(ctrlEv.data.intent, 'volume_up');
  assert.equal(h.find('response.audio.first').at(-1).data.fastControl, true);
  h.send({ action: 'playback.completed', ...h.find('response.audio.done').at(-1).data });

  // 2. Speed down: 0 LLM calls, unmistakable -0.25x step!
  h.asr.say('说慢点', true);
  await h.waitFor('response.audio.done', 2);
  assert.equal(h.requests.length, 0, 'speed control must bypass LLM completely');
  assert.equal(h.find('media.output.configured').at(-1).data.speed, 0.75);
  h.send({ action: 'playback.completed', ...h.find('response.audio.done').at(-1).data });

  // 3. Mid-speech volume reconfigure + pause (sends response.audio.stop) + resume (0 extra LLM calls!)
  h.asr.say('帮我查一下竞品价格', true); // triggers LLM + delegation d1 + long speech
  await h.waitFor('response.audio.started', 3);
  assert.equal(h.requests.length, 1);
  // Streaming mid-word partials ("暂停一", "大声一", "说快一") stay on soft-hold instead of prematurely killing the run!
  assert.equal(isFastControlPrefix('暂停一'), true);
  assert.equal(isFastControlPrefix('大声一'), true);
  assert.equal(isFastControlPrefix('你说话快一'), true);
  assert.equal(isFastControlPrefix('等一下'), false);
  assert.equal(isFastControlPrefix('暂停一下，我要问别的事'), false);

  // Mid-speech volume up with realistic streaming partial "再大声一" must NOT prematurely interrupt run!
  h.asr.say('再大声一', false);
  h.asr.say('再大声点', true);
  const inPlaceVol = h.find('control.executed').find(e => e.data.intent === 'volume_up' && e.data.in_place === true);
  assert.ok(inPlaceVol, 'volume adjustment during active speech must execute immediately');
  assert.equal(h.find('media.output.configured').at(-1).data.volume_db, 12);
  assert.ok(h.find('response.audio.stop').some(e => e.data.reason === 'reconfigured'), 'must flush old-volume browser buffer');
  assert.equal(h.find('response.interrupted').length, 0, 'reconfigure must not emit user_speech interruption');
  await h.waitFor('response.audio.started', 4);
  assert.equal(h.requests.length, 1, 're-speaking louder tail must bypass LLM');

  // Pause mid-speech with realistic streaming partial "暂停一" -> final "暂停一下":
  h.asr.say('暂停一', false);
  h.asr.say('暂停一下', true);
  await sleep(60);
  const pausedCtrl = h.find('control.executed').find(e => e.data.intent === 'pause_output');
  assert.ok(pausedCtrl, 'pause_output executed');
  assert.ok(h.find('response.audio.stop').some(e => e.data.reason === 'paused'), 'pause must send response.audio.stop to silence client immediately');
  const binsAtPause = h.binaries;
  await sleep(160);
  assert.equal(h.binaries, binsAtPause, 'pause must stay completely silent until user resumes');
  h.asr.say('继续说', true);
  await h.waitFor('response.audio.done', 3);
  assert.ok(h.binaries > binsAtPause, 'resume must continue speaking remaining text');
  assert.equal(h.requests.length, 1, 'resume must bypass LLM completely');
  assert.ok(h.find('control.executed').some(e => e.data.intent === 'resume_output'));
  h.send({ action: 'playback.completed', ...h.find('response.audio.done').at(-1).data });

  // 4. Cancel the single running delegation with 0 extra LLM calls
  h.asr.say('取消任务', true);
  await h.waitFor('session.delegation.cancelled', 1);
  assert.equal(h.requests.length, 1, 'cancel_task fast control must bypass LLM');
  assert.ok(h.find('control.executed').some(e => e.data.intent === 'cancel_task'));
  await h.waitFor('response.audio.done', 4);
  h.send({ action: 'playback.completed', ...h.find('response.audio.done').at(-1).data });

  // 5. Opt-in instant farewell with fast_controls='all'
  h.send({ action: 'session.update', session: { fast_controls: 'all' } });
  h.asr.say('拜拜', true);
  await h.waitFor('session.ending', 1);
  assert.equal(h.requests.length, 1, 'instant farewell in all mode must bypass LLM');
  assert.ok(h.find('control.executed').some(e => e.data.intent === 'farewell'));
});

test('six-clock telemetry captures vadEnd, llmTTFT, firstSegment, cloud TTS first byte, client chunk ack, and barge-in latency', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-clocks-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const usageLog = join(dir, 'usage.jsonl');
  const h = harness({
    llm: () => llmText('今天北京晴转多云，气温二十度，非常适合出门散步。'),
    ttsChunks: 6,
    ttsDelayMs: 10,
  }, { env: { LIVE_USAGE_LOG: usageLog } });
  t.after(() => h.session.close());

  // Simulate real VAD onset + hangover stop before ASR finalizes
  h.session.onBinary(loudPcm(160));
  h.session.onBinary(silentPcm(460));
  await sleep(30);
  h.asr.say('今天北京天气怎么样', true);

  const [first] = await h.waitFor('response.audio.first');
  assert.equal(typeof first.data.vadEndToAsrFinalMs, 'number');
  assert.ok(first.data.vadEndToAsrFinalMs >= 20, `expected vadEndToAsrFinalMs >= 20, got ${first.data.vadEndToAsrFinalMs}`);
  assert.equal(typeof first.data.asrFinalToLlmFirstTokenMs, 'number');
  assert.equal(typeof first.data.ttftToFirstSegmentMs, 'number');
  assert.equal(typeof first.data.segmentToTtsFirstByteMs, 'number');
  assert.equal(typeof first.data.firstAudioFromVadEndMs, 'number');
  assert.equal(first.data.firstAudioFromVadEndMs, first.data.vadEndToAsrFinalMs + first.data.firstAudioFromAsrFinalMs);

  const started = h.find('response.audio.started')[0];
  assert.equal(typeof started.data.tts_first_packet_ms, 'number', 'cloud TTS must also report tts_first_packet_ms');

  const firstCtx = h.find('response.audio.context')[0];
  await sleep(15);
  h.send({ action: 'playback.chunk.completed', run_id: firstCtx.data.run_id, chunk_id: firstCtx.data.chunk_id });
  const [acked] = await h.waitFor('response.audio.acked');
  assert.equal(acked.data.chunk_id, firstCtx.data.chunk_id);
  assert.ok(acked.data.sentToClientFirstAckMs >= 10);

  // Trigger barge-in and verify barge_in_ms
  h.session.onBinary(loudPcm(160));
  h.asr.say('停一下', false);
  const [stopped] = await h.waitFor('response.audio.stop');
  assert.equal(typeof stopped.data.barge_in_ms, 'number');

  h.session.close();
  const usage = await t.waitFor(async () => JSON.parse(await readFile(usageLog, 'utf8')));
  assert.deepEqual(usage.firstPackets, [first.data]);
  assert.equal(usage.clientPlaybackAcks.length, 1);
  assert.equal(usage.bargeInLatenciesMs.length, 1);
});

test('cloud prefix preheat warms connection/cache and separates preheatLlmPrompt from turn llmPrompt', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'vivic-preheat-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const usageLog = join(dir, 'usage.jsonl');
  const h = harness({
    llm: body => [
      `data: ${JSON.stringify({ usage: { prompt_tokens: 1200, prompt_cache_hit_tokens: body.max_tokens === 1 ? 0 : 1100, completion_tokens: body.max_tokens === 1 ? 1 : 8 } })}\n\n`,
      ...llmText('你好，我在。'),
    ],
  }, { env: { LIVE_CLOUD_PREHEAT: '1', LIVE_USAGE_LOG: usageLog } });
  t.after(() => h.session.close());

  await t.waitFor(() => assert.equal(h.requests.length, 1));
  assert.equal(h.requests[0].max_tokens, 1);

  h.asr.say('测试一下', true);
  await h.waitFor('response.audio.done');
  assert.equal(h.requests.length, 2);
  h.session.close();
  const usage = await t.waitFor(async () => JSON.parse(await readFile(usageLog, 'utf8')));
  assert.equal(usage.preheatLlmPrompt, 1200);
  assert.equal(usage.llmPrompt, 1200);
  assert.equal(usage.llmCached, 1100);
});

test('output-gated speculative run buffers text and tools strictly until final confirms match, and leaks zero side effects on mismatch', async t => {
  // Part A: HIT path with buffered show_card tool
  await t.test('hit promotes buffered text & tool call only after final', async t => {
    const h = harness({
      llm: () => llmTool('card_1', 'show_card', JSON.stringify({
        title: '北京天气',
        blocks: [{ type: 'stats', items: [{ label: '温度', value: '20', unit: '℃' }] }],
      }), '今天北京晴天二十度。'),
    }, { env: { LIVE_SPECULATIVE_MODE: 'gated', LIVE_SPECULATIVE_STABLE_MS: '40' } });
    t.after(() => h.session.close());

    h.asr.say('明天北京天气怎么样', false);
    await sleep(100); // speculative run starts & finishes completely inside buffer
    assert.equal(h.requests.length, 1, 'speculative request fired during pause window');
    assert.equal(h.find('response.audio.started').length, 0, 'ZERO audio before final');
    assert.equal(h.find('response.card').length, 0, 'ZERO cards before final');
    assert.equal(h.binaries, 0, 'ZERO binary audio before final');

    // Final arrives with trailing particle — should match and promote without a 2nd LLM call!
    h.asr.say('明天北京天气怎么样啊', true);
    const cards = await h.waitFor('response.card', 1);
    assert.equal(cards.length, 1, 'buffered show_card must emit once final confirms');
    const done = await h.waitFor('response.audio.done', 1);
    assert.equal(done.length, 1);
    assert.equal(h.requests.length, 1, 'promoted speculative run avoids duplicate LLM call');
    assert.equal(h.find('response.audio.first')[0].data.speculative, 'hit');
  });

  // Part B: MISMATCH path with dangerous/side-effect tools (delegate_task + end_call + show_card)
  await t.test('mismatch discards buffered text and tools with zero leaked side effects', async t => {
    let callIdx = 0;
    const h = harness({
      llm: () => {
        callIdx++;
        if (callIdx === 1) {
          return llmTool('dlg_spec', 'delegate_task', JSON.stringify({ objective: '错误草稿任务' }), '好的我这就去办。');
        }
        return llmText('好的，我帮你查上海的天气。');
      },
    }, { env: { LIVE_SPECULATIVE_MODE: 'gated', LIVE_SPECULATIVE_STABLE_MS: '40' } });
    t.after(() => h.session.close());

    h.asr.say('帮我查一下北京天气', false);
    await sleep(100);
    assert.equal(h.requests.length, 1);
    assert.equal(h.find('session.delegation.created').length, 0, 'speculative delegation must remain gated');
    assert.equal(h.binaries, 0);

    // User actually changed target city in final transcript
    h.asr.say('帮我查一下上海天气', true);
    await h.waitFor('response.audio.done', 1);
    assert.equal(h.requests.length, 2, 'mismatch triggers fresh LLM call');
    assert.equal(h.find('session.delegation.created').length, 0, 'discarded speculative delegation must never fire');
    assert.equal(h.find('output.transcript.done')[0].data.text, '好的，我帮你查上海的天气。');
  });

  // Part C: Prefill mode warms KV prefix without emitting output
  await t.test('prefill mode runs max_tokens=1 warmup on stable partial', async t => {
    const h = harness({
      llm: body => body.max_tokens === 1 ? llmText('好') : llmText('上海今天多云。'),
    }, { env: { LIVE_SPECULATIVE_MODE: 'prefill', LIVE_SPECULATIVE_STABLE_MS: '40' } });
    t.after(() => h.session.close());

    h.asr.say('上海今天天气怎么样', false);
    await sleep(100);
    assert.equal(h.requests.length, 1);
    assert.equal(h.requests[0].max_tokens, 1);
    assert.equal(h.binaries, 0);

    h.asr.say('上海今天天气怎么样', true);
    await h.waitFor('response.audio.done', 1);
    assert.equal(h.requests.length, 2);
    assert.equal(h.find('response.audio.first')[0].data.speculative, 'prefill');
  });
});

test('on-demand read-only look_screen keeps main LLM pure-text, enforces dual privacy gate, and snaps overlays to DOM elements', async t => {
  const visionCalls: any[] = [];
  const { requests } = mockFetch({
    llm: body => {
      if (body.messages.some((m: any) => m.role === 'tool')) {
        return llmText('搜索按钮在右上角，我已经帮你圈出来了。');
      }
      return llmTool('look_1', 'look_screen', JSON.stringify({ question: '搜索按钮在哪里', source: 'screen', annotate: true }));
    },
  });
  const events: any[] = [];
  const asr = new FakeAsr();
  const cfg = loadConfig({
    VOLC_API_KEY: 'k', LIVE_LLM_API_KEY: 'k', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm', LIVE_USAGE_LOG: devNull,
    LIVE_VISION_BASE_URL: 'http://127.0.0.1:11434/v1', LIVE_VISION_MODEL: 'qwen3-vl:4b',
  });
  const session = new RealtimeSession(cfg, {
    sendJson: e => events.push(e),
    sendBinary: () => {},
    close: () => {},
  }, {
    createAsr: () => asr as any,
    visionProvider: async req => {
      visionCalls.push(req);
      return {
        summary: '右上角有「搜索」按钮',
        annotations: [
          // Intentionally inaccurate raw coords (0.9, 0.9) — must snap cleanly to #search-btn!
          { id: 'ov-search', kind: 'circle', elementId: '#search-btn', x: 0.9, y: 0.9, w: 0.05, h: 0.05, label: '搜索按钮' },
        ],
      };
    },
  });
  t.after(() => session.close());

  session.onText(JSON.stringify({ action: 'attach_session' }));
  session.onText(JSON.stringify({ action: 'media.mode', binary_protocol: 'tagged-v1' }));

  // Frame sent BEFORE video.state enabled must be dropped!
  session.onBinary(Buffer.concat([Buffer.from([0x02]), VALID_JPEG]));
  assert.equal(events.filter(e => e.action === 'video.state.updated').length, 0);

  // Enable screen sharing & upload frame + non-secret DOM elements + URL with query token
  session.onText(JSON.stringify({ action: 'video.state', source: 'screen', enabled: true }));
  session.onText(JSON.stringify({
    action: 'client_context.update',
    context: {
      screen: {
        url: 'https://shop.example.com/catalog?utm_source=ad&session_sig=SECRET123#frag',
        title: '商品列表',
        elements: [
          { id: '#search-btn', label: '搜索', role: 'button', x: 0.72, y: 0.08, w: 0.12, h: 0.06, risk: 'read' },
        ],
      },
    },
  }));
  session.onBinary(Buffer.concat([Buffer.from([0x02]), VALID_JPEG]));

  asr.say('帮我看一下搜索按钮在哪里', true);
  await t.waitFor(() => assert.equal(events.filter(e => e.action === 'response.overlay').length, 1));
  await t.waitFor(() => assert.equal(events.filter(e => e.action === 'response.audio.done').length, 1));
  // Complete playback of the short ack ("我看看画面。") so the follow-up answer plays immediately.
  session.onText(JSON.stringify({ action: 'playback.completed', ...events.filter(e => e.action === 'response.audio.done')[0].data }));
  await t.waitFor(() => assert.equal(events.filter(e => e.action === 'response.audio.done').length, 2));

  // Verify main conversation LLM stays 100% pure text (zero image_url ever enters history!)
  for (const req of requests) {
    for (const m of req.messages) {
      assert.ok(m.content === null || typeof m.content === 'string', 'main LLM messages must stay pure text');
    }
  }
  // Verify URL query & hash were stripped before visionProvider saw it
  assert.equal(visionCalls.length, 1);
  assert.equal(visionCalls[0].url, 'https://shop.example.com/catalog');

  // Verify annotation snapped to #search-btn exact box (0.72, 0.08, 0.12, 0.06) instead of raw (0.9, 0.9)
  const overlay = events.find(e => e.action === 'response.overlay').data;
  assert.equal(overlay.visual_only, true);
  assert.equal(overlay.annotations[0].snapped, true);
  assert.equal(overlay.annotations[0].x, 0.72);
  assert.equal(overlay.annotations[0].y, 0.08);
  assert.equal(overlay.annotations[0].w, 0.12);
  assert.equal(overlay.annotations[0].h, 0.06);

  // Dual Privacy Gate: switching to a password/login page immediately purges frame & blocks visionProvider!
  session.onText(JSON.stringify({
    action: 'client_context.update',
    context: {
      screen: {
        url: 'https://shop.example.com/settings',
        title: '账户设置',
        elements: [
          { id: '#pwd', label: '密码', role: 'input:password', x: 0.2, y: 0.3, w: 0.3, h: 0.05, risk: 'manual_only' },
        ],
      },
    },
  }));
  assert.ok(events.some(e => e.action === 'response.overlay.clear' && e.data.reason === 'sensitive_page'));
  // Even pushing a new JPEG while sensitive must be rejected
  session.onBinary(Buffer.concat([Buffer.from([0x02]), VALID_JPEG_2]));

  // Ask look_screen again on sensitive page -> visionProvider must NOT be invoked a second time!
  const beforeCalls = visionCalls.length;
  asr.say('帮我看一下这个输入框', true);
  await sleep(100);
  assert.equal(visionCalls.length, beforeCalls, 'sensitive page must strictly block visionProvider upload');
});

test('vision privacy helpers, frame dedup, offline URL guard, quiet_actions, and mid-task steering note', async t => {
  // Offline SGLang rejects external vision URLs
  assert.throws(() => loadConfig({
    LIVE_LLM_PROFILE: 'sglang',
    LIVE_VISION_BASE_URL: 'https://api.external.example/v1',
    LIVE_VISION_MODEL: 'vl-model',
  }), /不允许指向外网地址/);

  // URL sanitization & sensitive detection (with boundary precision)
  assert.equal(sanitizeUrlForVision('https://a.com/x?code=123#tok'), 'https://a.com/x');
  assert.equal(sanitizeUrlForVision('javascript:alert(1)'), '');
  assert.equal(isSensitiveScreenContext({ url: 'https://bank.example/checkout' }), true);
  assert.equal(isSensitiveScreenContext({ url: 'https://shop.example.com/catalog?oauth_token=SECRET' }), true);
  assert.equal(isSensitiveScreenContext({ url: 'https://news.example/article' }), false);
  assert.equal(isSensitiveScreenContext({ url: 'https://blog.example.com/author/alice' }), false);
  assert.equal(isSensitiveScreenContext({ url: 'https://video.example.com/replay/match-1' }), false);

  // Frame store fail-closed, dedup, rate throttle & malformed JPEG drop
  const store = new VisionFrameStore();
  assert.equal(store.ingest('screen', VALID_JPEG, 1000), null, 'disabled source drops frames');
  store.setEnabled('screen', true);
  assert.equal(store.ingest('screen', VALID_JPEG, 1000), null, 'fail-closed: screen frame dropped before screen context');
  store.updateScreenContext({ url: 'https://news.example/article', title: '新闻' });
  assert.equal(store.ingest('screen', Buffer.from('not-a-jpeg'), 1000), null, 'non-JPEG rejected');
  const f1 = store.ingest('screen', VALID_JPEG, 1000);
  assert.equal(store.ingest('screen', VALID_JPEG_2, 1050), null, 'rapid burst within 150ms throttled');
  const f2 = store.ingest('screen', VALID_JPEG, 1500);
  assert.ok(f1 && f2);
  assert.equal(f1.seq, f2.seq, 'identical frame deduplicates without advancing seq');
  assert.equal(f2.changed, false);
  const f3 = store.ingest('screen', VALID_JPEG_2, 2000);
  assert.equal(f3?.seq, f1.seq + 1);
  assert.equal(f3?.changed, true);

  // Sensitive scan runs BEFORE element truncation or bounding-box filtering
  const manyEls = Array.from({ length: 42 }, (_, i) => ({
    id: `btn-${i}`, label: `按钮${i}`, role: 'button', x: 0.1, y: 0.1, w: 0.1, h: 0.05, risk: 'read',
  }));
  manyEls.push({ id: 'hidden-pwd', label: '密码', role: 'input:password', x: 0, y: 0, w: 0, h: 0, risk: 'manual_only' });
  const normalizedDeep = normalizeScreenContext({ url: 'https://safe.example/page', elements: manyEls });
  assert.equal(isSensitiveScreenContext(normalizedDeep), true, '>40th/zero-size manual_only element must still trigger sensitive gate');
  assert.equal(isSensitiveScreenContext(normalizeScreenContext({ url: 'https://safe.example/page', sensitive: 'true' })), true);
  // N2 regression: spinbutton & shipping must NOT false-trigger \bpin\b sensitive filter
  const spinCtx = normalizeScreenContext({
    url: 'https://shop.example/cart',
    elements: [{ id: '#qty', label: '数量', role: 'spinbutton', autocomplete: 'shipping', x: 0.1, y: 0.1, w: 0.1, h: 0.05, risk: 'read' }],
  });
  assert.equal(isSensitiveScreenContext(spinCtx), false, 'spinbutton/shipping must not false-trigger pin filter');

  // Annotation validation rejects out-of-bounds boxes without element match
  assert.deepEqual(validateAndSnapAnnotations([{ kind: 'circle', x: 1.5, y: 0.2, w: 0.1, h: 0.1 }]), []);

  // quiet_actions suppresses async_effect filler ack & running delegation injects steering note
  let turn = 0;
  const h = harness({
    llm: () => {
      turn++;
      if (turn === 1) return llmTool('d_quiet', 'delegate_task', JSON.stringify({ objective: '整理本周销售报表' }));
      return llmText('好的，我把报表范围改成华东区。');
    },
  });
  t.after(() => h.session.close());

  h.send({ action: 'session.update', session: { quiet_actions: true } });
  h.asr.say('帮我整理本周销售报表', true);
  await h.waitFor('session.delegation.created', 1);
  await h.waitFor('response.ended', 1);
  assert.equal(h.ttsRequests.length, 0, 'quiet_actions must suppress verbose async_effect filler ack');
  assert.match(String(h.requests[0].messages[0].content), /安静干活/);

  // User steers mid-task while delegation is still running -> system note exposes running task + revision guidance
  h.asr.say('不对，只统计华东区就行', true);
  await h.waitFor('response.audio.done', 1);
  const secondMsgs = h.requests[1].messages.map((m: any) => String(m.content ?? '')).join('\n');
  assert.match(secondMsgs, /当前正在执行的后台任务/);
  assert.match(secondMsgs, /整理本周销售报表/);
});

test('simulated latency comparison verifies fast-control bypass and gated speculative overlap', async t => {
  const prevFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = prevFetch; });

  const installSlowLlm = (llmDelayMs: number) => {
    const { requests, ttsRequests } = mockFetch({
      llm: () => llmText('明天北京多云转晴，最高二十二度。'),
      ttsChunks: 2,
      ttsDelayMs: 5,
    });
    const baseFetch = globalThis.fetch;
    globalThis.fetch = (async (url: any, init: any) => {
      if (String(url).includes('/chat/completions')) await sleep(llmDelayMs);
      return baseFetch(url, init);
    }) as typeof fetch;
    return { requests, ttsRequests };
  };

  // 1. Baseline normal LLM turn (simulated 220ms LLM TTFT)
  installSlowLlm(220);
  const baseAsr = new FakeAsr();
  const baseEvents: any[] = [];
  const baseSession = new RealtimeSession(
    loadConfig({ VOLC_API_KEY: 'k', LIVE_LLM_API_KEY: 'k', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm', LIVE_USAGE_LOG: devNull }),
    { sendJson: e => baseEvents.push(e), sendBinary: () => {}, close: () => {} },
    { createAsr: () => baseAsr as any },
  );
  t.after(() => baseSession.close());
  baseSession.onText(JSON.stringify({ action: 'attach_session' }));
  baseAsr.say('明天北京天气怎么样', true);
  await t.waitFor(() => assert.equal(baseEvents.filter(e => e.action === 'response.audio.done').length, 1));
  const baselineMs = baseEvents.find(e => e.action === 'response.audio.first').data.firstAudioFromAsrFinalMs;
  baseSession.onText(JSON.stringify({ action: 'playback.completed', ...baseEvents.find(e => e.action === 'response.audio.done').data }));

  // 2. Zero-LLM fast control under the same 220ms LLM latency
  baseAsr.say('大声一点', true);
  await t.waitFor(() => assert.equal(baseEvents.filter(e => e.action === 'response.audio.first').length, 2));
  const fastControlMs = baseEvents.filter(e => e.action === 'response.audio.first')[1].data.firstAudioFromAsrFinalMs;

  // 3. Output-gated speculative turn overlapping 220ms LLM TTFT with a 280ms ASR endpoint pause
  installSlowLlm(220);
  const specAsr = new FakeAsr();
  const specEvents: any[] = [];
  const specSession = new RealtimeSession(
    loadConfig({
      VOLC_API_KEY: 'k', LIVE_LLM_API_KEY: 'k', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm', LIVE_USAGE_LOG: devNull,
      LIVE_SPECULATIVE_MODE: 'gated', LIVE_SPECULATIVE_STABLE_MS: '40',
    }),
    { sendJson: e => specEvents.push(e), sendBinary: () => {}, close: () => {} },
    { createAsr: () => specAsr as any },
  );
  t.after(() => specSession.close());
  specSession.onText(JSON.stringify({ action: 'attach_session' }));
  specAsr.say('明天北京天气怎么样', false);
  await sleep(280); // simulates user pause before ASR endpoint finalises
  assert.equal(specEvents.filter(e => e.action === 'response.audio.first').length, 0, 'zero audio leaks before final');
  specAsr.say('明天北京天气怎么样', true);
  await t.waitFor(() => assert.equal(specEvents.filter(e => e.action === 'response.audio.first').length, 1));
  const specFirst = specEvents.find(e => e.action === 'response.audio.first').data;
  const specMs = specFirst.firstAudioFromAsrFinalMs;

  assert.equal(specFirst.speculative, 'hit');
  assert.ok(baselineMs >= 200, `expected baseline >= 200ms, got ${baselineMs}`);
  assert.ok(fastControlMs < 100, `expected fastControl (${fastControlMs}ms) < 100ms vs baseline (${baselineMs}ms)`);
  assert.ok(specMs < 100, `expected speculative hit (${specMs}ms) < 100ms vs baseline (${baselineMs}ms)`);
});

test('review regressions: partial pause never deadlocks, gated speculation yields to running delegations, vision aborts on page change & bills cost, and trial mode gates extensions', async t => {
  // 1. Partial "暂停" followed by empty final must NOT lock manualPaused permanently
  await t.test('partial pause soft-holds only and recovers automatically on empty final', async t => {
    const h = harness({ llm: () => llmText('这是一段用于验证局部暂停后自动恢复的测试语音内容。'), ttsChunks: 8, ttsDelayMs: 5 });
    t.after(() => h.session.close());
    h.asr.say('请开始讲', true);
    await h.waitFor('response.audio.started', 1);
    h.asr.say('暂停', false); // partial only
    h.asr.say('', true);      // empty final (false trigger)
    const done = await h.waitFor('response.audio.done', 1, 2500);
    assert.equal(done.length, 1, 'run must resume after temporary HOLD_MS instead of deadlocking forever');
  });

  // 2. Gated speculation does NOT drop steering note when a delegation is running, and promoted hit moves tokens to llmPrompt
  await t.test('gated speculation skips when delegation is running and promotes token accounting on hit', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'vivic-spec-meter-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const usageLog = join(dir, 'usage.jsonl');
    let reqIdx = 0;
    const h = harness({
      llm: () => {
        reqIdx++;
        if (reqIdx === 1) {
          return [
            `data: ${JSON.stringify({ usage: { prompt_tokens: 900, prompt_cache_hit_tokens: 500, completion_tokens: 18 } })}\n\n`,
            ...llmTool('d_spec', 'delegate_task', JSON.stringify({ objective: '查上海酒店' }), '好的，后台正在查上海酒店。'),
          ];
        }
        return [
          `data: ${JSON.stringify({ usage: { prompt_tokens: 1000, prompt_cache_hit_tokens: 800, completion_tokens: 15 } })}\n\n`,
          ...llmText('好的，我改为帮你查杭州酒店。'),
        ];
      },
    }, { env: { LIVE_SPECULATIVE_MODE: 'gated', LIVE_SPECULATIVE_STABLE_MS: '30', LIVE_USAGE_LOG: usageLog } });
    t.after(() => h.session.close());

    // Turn 1: gated hit -> promotes tokens into llmPrompt!
    h.asr.say('帮我查上海酒店', false);
    await sleep(80);
    h.asr.say('帮我查上海酒店', true);
    await h.waitFor('session.delegation.created', 1);
    await h.waitFor('response.audio.done', 1);
    h.send({ action: 'playback.completed', ...h.find('response.audio.done')[0].data });

    // Turn 2 while delegation is running: gated speculation must NOT run without steering note!
    h.asr.say('改查杭州的酒店', false);
    await sleep(80);
    assert.equal(h.requests.length, 1, 'must not launch gated speculation while delegation is running');
    h.asr.say('改查杭州的酒店', true);
    await h.waitFor('response.audio.done', 2);
    const secondPrompt = h.requests[1].messages.map((m: any) => String(m.content ?? '')).join('\n');
    assert.match(secondPrompt, /当前正在执行的后台任务/, 'steering note must remain intact');

    h.session.close();
    const usage = await t.waitFor(async () => JSON.parse(await readFile(usageLog, 'utf8')));
    assert.equal(usage.speculativeHits, 1);
    assert.equal(usage.llmPrompt, 1900, 'promoted speculative hit tokens must count in llmPrompt');
    assert.equal(usage.llmCached, 1300);
    assert.equal(usage.speculativeLlmPrompt, 0);
  });

  // 3. In-flight look_screen aborts on page change & cloud vision bills LIVE_VISION_COST_YUAN_PER_CALL
  await t.test('in-flight look_screen aborts on navigation and meters configured per-call vision cost', async t => {
    const dir = await mkdtemp(join(tmpdir(), 'vivic-vision-bill-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const usageLog = join(dir, 'usage.jsonl');
    mockFetch({
      llm: body => body.messages.some((m: any) => m.role === 'tool')
        ? llmText('好的。')
        : llmTool('look_abort', 'look_screen', JSON.stringify({ question: '按钮在哪', source: 'screen' })),
    });
    const events: any[] = [];
    const asr = new FakeAsr();
    let seenSignal: AbortSignal | undefined;
    const cfg = loadConfig({
      VOLC_API_KEY: 'k', LIVE_LLM_API_KEY: 'k', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm', LIVE_USAGE_LOG: usageLog,
      LIVE_VISION_BASE_URL: 'https://vision.example.com/v1', LIVE_VISION_MODEL: 'vl-fast', LIVE_VISION_COST_YUAN_PER_CALL: '0.015',
    });
    const session = new RealtimeSession(cfg, {
      sendJson: e => events.push(e), sendBinary: () => {}, close: () => {},
    }, {
      createAsr: () => asr as any,
      visionProvider: async req => {
        seenSignal = req.signal;
        await sleep(200);
        return { summary: '旧页面按钮', annotations: [{ kind: 'circle', x: 0.1, y: 0.1, w: 0.1, h: 0.1, label: '旧按钮' }] };
      },
    });
    t.after(() => session.close());

    session.onText(JSON.stringify({ action: 'attach_session' }));
    session.onText(JSON.stringify({ action: 'media.mode', binary_protocol: 'tagged-v1' }));
    session.onText(JSON.stringify({ action: 'video.state', source: 'screen', enabled: true }));
    session.onText(JSON.stringify({ action: 'client_context.update', context: { screen: { url: 'https://app.example/a', title: 'A' } } }));
    session.onBinary(Buffer.concat([Buffer.from([0x02]), VALID_JPEG]));

    asr.say('按钮在哪里', true);
    await t.waitFor(() => assert.ok(seenSignal));
    // User navigates to a different page while vision is still in flight -> must abort & emit zero stale overlays!
    session.onText(JSON.stringify({ action: 'client_context.update', context: { screen: { url: 'https://app.example/b', title: 'B' } } }));
    assert.equal(seenSignal!.aborted, true, 'page navigation must abort in-flight look_screen');
    await sleep(250);
    assert.equal(events.filter(e => e.action === 'response.overlay').length, 0, 'aborted look_screen must emit zero stale overlays');
    assert.ok(session.settledCost() >= 0.015, 'vision per-call cost must be included in settledCost');

    session.close();
    const usage = await t.waitFor(async () => JSON.parse(await readFile(usageLog, 'utf8')));
    assert.equal(usage.visionCalls, 1);
    assert.equal(usage.costYuan.vision, 0.015);
  });

  // 4. Trial mode rejects client-enabled speculative / preheat and custom volume tool yields fast control
  await t.test('trial mode gates speculative/preheat and client volume tool is not hijacked by fast controls', async t => {
    mockFetch({ llm: () => llmText('好的，我调用你的音量工具。') });
    const events: any[] = [];
    const asr = new FakeAsr();
    const cfg = loadConfig({ VOLC_API_KEY: 'k', LIVE_LLM_API_KEY: 'k', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm', LIVE_USAGE_LOG: devNull });
    const trialSession = new RealtimeSession(cfg, { sendJson: e => events.push(e), sendBinary: () => {}, close: () => {} }, { createAsr: () => asr as any, mode: 'website_trial' });
    t.after(() => trialSession.close());
    trialSession.onText(JSON.stringify({ action: 'attach_session' }));
    trialSession.onText(JSON.stringify({ action: 'session.update', session: { speculative: 'gated' } }));
    assert.ok(events.some(e => e.action === 'session.updated' && /full mode/.test(String(e.data.error))), 'trial mode must reject gated speculation');

    // Trial session rejects video.state and speculative
    trialSession.onText(JSON.stringify({ action: 'video.state', source: 'screen', enabled: true }));
    assert.ok(events.some(e => e.action === 'error' && e.data?.error?.code === 'invalid_public_request'), 'trial mode must reject video.state');

    // Full session with client-registered set_volume tool -> must route "大声点" to LLM instead of fast control,
    // while an unrelated `translate_text` tool must NOT disable speed fast controls!
    const h = harness({ llm: () => llmText('已调用自定义音量工具。') });
    t.after(() => h.session.close());
    h.send({
      action: 'session.update',
      session: {
        tools: [
          { name: 'set_volume', description: '调音量', parameters: { type: 'object', properties: {} } },
          { name: 'translate_text', description: '翻译', parameters: { type: 'object', properties: {} } },
        ],
      },
    });
    h.asr.say('大声点', true);
    await h.waitFor('response.audio.done', 1);
    assert.equal(h.requests.length, 1, 'client-registered set_volume tool must not be hijacked by built-in fast control');
    assert.equal(h.find('control.executed').length, 0);
    h.send({ action: 'playback.completed', ...h.find('response.audio.done')[0].data });
    h.asr.say('说快点', true);
    await h.waitFor('response.audio.done', 2);
    assert.equal(h.requests.length, 1, 'translate_text must not disable built-in speed fast control');
    assert.ok(h.find('control.executed').some(e => e.data.intent === 'speed_up'));
  });

  // 5. DeepSeek Flash vision shortcut reuses DEEPSEEK_API_KEY, disables thinking, and DeepSeek ASR emits partials when speculative is active
  await t.test('LIVE_VISION_PROVIDER=deepseek reuses DeepSeek key with thinking disabled, and DeepSeek ASR enables partials for speculation', async t => {
    const cfg = loadConfig({
      DEEPSEEK_API_KEY: 'ds-key', VOLC_API_KEY: 'v-key', LIVE_VISION_PROVIDER: 'deepseek', LIVE_USAGE_LOG: devNull,
    });
    assert.equal(cfg.vision?.baseUrl, 'https://api.deepseek.com');
    assert.equal(cfg.vision?.model, 'deepseek-flash');
    assert.equal(cfg.vision?.apiKey, 'ds-key');
    assert.equal(cfg.vision?.costYuanPerCall, 0.002);

    assert.throws(() => loadConfig({
      LIVE_LLM_PROFILE: 'sglang', LIVE_VISION_PROVIDER: 'deepseek',
    }), /离线模式下不允许/);

    let sentBody: any;
    const provider = createOpenAiVisionProvider(cfg.vision!, (async (_url: any, init: any) => {
      sentBody = JSON.parse(init.body);
      return new Response(JSON.stringify({
        choices: [{ message: { content: JSON.stringify({ summary: '首页顶部有搜索框', annotations: [] }) } }],
        usage: { prompt_tokens: 210, completion_tokens: 18 },
      }), { status: 200 });
    }) as typeof fetch);
    const out = await provider({
      question: '有什么内容', source: 'screen', frameSeq: 1, jpegBase64: VALID_JPEG.toString('base64'),
      url: 'https://example.com', title: '首页', elements: [], activeOverlays: [], annotate: true,
      signal: AbortSignal.timeout(5000),
    });
    assert.deepEqual(sentBody.thinking, { type: 'disabled' });
    assert.equal(out.summary, '首页顶部有搜索框');
    assert.equal(out.usage?.promptTokens, 210);

    // DeepSeekChunkedAsr enables interim partials when LIVE_SPECULATIVE_MODE=gated
    let capturedAsr: DeepSeekChunkedAsr | undefined;
    const asrCfg = loadConfig({
      DEEPSEEK_API_KEY: 'ds-key', VOLC_API_KEY: 'v-key', LIVE_ASR_PROVIDER: 'deepseek',
      LIVE_SPECULATIVE_MODE: 'gated', LIVE_USAGE_LOG: devNull,
    });
    const dsSession = new RealtimeSession(asrCfg, { sendJson: () => {}, sendBinary: () => {}, close: () => {} }, {
      createAsr: c => {
        capturedAsr = new DeepSeekChunkedAsr({ apiKey: 'ds-key', endWindowMs: c.endWindowMs });
        return capturedAsr;
      },
    });
    t.after(() => dsSession.close());
    dsSession.onText(JSON.stringify({ action: 'attach_session' }));
    assert.equal(capturedAsr?.partialsWanted(), true, 'DeepSeek ASR must emit partials when gated speculation is active');
    dsSession.onText(JSON.stringify({ action: 'session.update', session: { speculative: 'off' } }));
    assert.equal(capturedAsr?.partialsWanted(), false, 'DeepSeek ASR disables idle partials when speculation turns off');

    // Bailian max_sentence_silence config validation
    const bailianCfg = loadConfig({
      DASHSCOPE_API_KEY: 'dash-k', VOLC_API_KEY: 'v-key', LIVE_LLM_API_KEY: 'k',
      LIVE_ASR_PROVIDER: 'bailian', LIVE_BAILIAN_MAX_SENTENCE_SILENCE: '350', LIVE_USAGE_LOG: devNull,
    });
    assert.equal(bailianCfg.bailian.maxSentenceSilence, 350);
    assert.throws(() => loadConfig({
      DASHSCOPE_API_KEY: 'dash-k', VOLC_API_KEY: 'v-key', LIVE_LLM_API_KEY: 'k',
      LIVE_ASR_PROVIDER: 'bailian', LIVE_BAILIAN_MAX_SENTENCE_SILENCE: '100',
    }), /200 至 6000/);

    // Speculative quiet-pause guard: does NOT waste a call mid-syllable while loud audio keeps arriving,
    // then immediately fires once silence reaches stableMs / onSpeechStop!
    const qh = harness({ llm: () => llmText('明天上海多云。') }, {
      env: { LIVE_SPECULATIVE_MODE: 'gated', LIVE_SPECULATIVE_STABLE_MS: '60' },
    });
    t.after(() => qh.session.close());
    qh.session.onBinary(loudPcm(160)); // triggers userSpeaking = true
    qh.asr.say('明天上海', false);
    await sleep(30);
    qh.session.onBinary(loudPcm(40)); // still talking!
    await sleep(45);
    assert.equal(qh.requests.length, 0, 'must not fire mid-syllable while loud audio is still arriving');
    qh.asr.say('明天上海天气怎么样', false);
    qh.session.onBinary(silentPcm(460)); // triggers onSpeechStop -> immediate gated launch
    await sleep(30);
    assert.equal(qh.requests.length, 1, 'launches immediately once user stops speaking');
    qh.asr.say('明天上海天气怎么样', true);
    await qh.waitFor('response.audio.done', 1);
    assert.equal(qh.requests.length, 1, 'speculative hit reuses the draft cleanly');
    assert.equal(qh.find('response.audio.first')[0].data.speculative, 'hit');
  });

  // 6. Anti-noise barge-in & silent pause regressions (from real live mic testing)
  await t.test('phantom ASCII partials & faint room noise never falsely interrupt, and pause stays 100% silent even right after speech', async t => {
    // Phantom short ASCII syllables ("So", "You", "Two") and filler noises must NOT interrupt on partials
    for (const noise of ['So', 'You', 'Two', 'Oh', 'Ha', '呃', '咳', '哈哈']) {
      assert.equal(bargeIn(noise, '欢迎来到展厅', false), 'wait', `phantom partial "${noise}" must not interrupt`);
    }
    assert.equal(bargeIn('stop', '欢迎来到展厅', false), 'interrupt');
    assert.equal(bargeIn('等一下', '欢迎来到展厅', false), 'interrupt');

    const h = harness({ llm: () => llmText('欢迎来到泉州宋代海船博物馆，这艘宋代古船距今已有七百多年历史，保存非常完整。'), ttsChunks: 12, ttsDelayMs: 5 });
    t.after(() => h.session.close());
    h.asr.say('介绍一下海船', true);
    await h.waitFor('response.audio.started', 1);

    // Faint ambient noise (rms ~0.012) + phantom partial "You" or 2-char partial "这个" must NOT kill playback!
    const faintNoise = Buffer.alloc(640);
    for (let i = 0; i < 320; i++) faintNoise.writeInt16LE(i % 2 === 0 ? 400 : -400, i * 2);
    h.session.onBinary(faintNoise);
    h.asr.say('You', false);
    h.asr.say('这个', false);
    assert.equal(h.find('response.interrupted').length, 0, 'faint noise + phantom partial must not interrupt');

    // Even if a prior partial interrupted playback, final "暂停一下" must stay 100% SILENT (0 extra LLM calls!) and allow "继续说"
    h.session.onBinary(loudPcm(160));
    h.asr.say('我要说点别的', false); // interrupts run, saving remainder in recentInterrupted
    await h.waitFor('response.interrupted', 1);
    const reqsBeforePause = h.requests.length;
    h.asr.say('暂停一下', true);
    await sleep(60);
    assert.equal(h.requests.length, reqsBeforePause, '"暂停一下" must NEVER trigger an LLM reply');
    assert.ok(h.find('control.executed').some(e => e.data.intent === 'pause_output'));
    // Saying "继续说" resumes the saved remainder cleanly with 0 LLM calls!
    h.asr.say('继续说', true);
    await h.waitFor('response.audio.started', 2);
    assert.equal(h.requests.length, reqsBeforePause, '"继续说" after paused interruption must resume without LLM');
  });

  await t.test('brief 60ms / mid-low noise and 1-char thinking partials do not falsely interrupt, while sustained voice stop words still do', async t => {
    const pcmWithAmp = (ms: number, amp: number) => {
      const samples = Math.floor(ms * 16);
      const buf = Buffer.alloc(samples * 2);
      for (let i = 0; i < samples; i++) buf.writeInt16LE(i % 2 === 0 ? amp : -amp, i * 2);
      return buf;
    };

    // 1) Speaking phase: faint noise rms ~0.022 (amp 720, below 0.032) for 60ms must NOT allow barge-in
    const hSpeak = harness({ llm: () => llmText('这是一段用于测试防误打断阈值的较长语音播报内容。'), ttsChunks: 12, ttsDelayMs: 5 });
    t.after(() => hSpeak.session.close());
    hSpeak.asr.say('开始播报', true);
    await hSpeak.waitFor('response.audio.started', 1);
    hSpeak.session.onBinary(pcmWithAmp(60, 720));
    hSpeak.asr.say('我要打断你', false);
    assert.equal(hSpeak.find('response.interrupted').length, 0, 'rms ~0.022 must not open barge-in gate');
    // Sustained 120ms normal/loud voice immediately allows barge-in
    hSpeak.session.onBinary(loudPcm(120));
    hSpeak.asr.say('停一下', false);
    await hSpeak.waitFor('response.interrupted', 1);

    // 2) Thinking phase (before any LLM token/audio arrives): quiet-mic partial and 1-char noise partial must NOT interrupt,
    //    while a softly spoken stop word ("停") and a sustained 2-char correction still interrupt immediately.
    let releaseLlm!: () => void;
    const llmGate = new Promise<void>(r => { releaseLlm = r; });
    const hThink = harness({ llm: () => llmText('思考完成后正常回答。'), ttsChunks: 4, ttsDelayMs: 5 });
    const baseFetch = globalThis.fetch;
    globalThis.fetch = (async (url: any, init: any) => {
      if (String(url).includes('/chat/completions')) await llmGate;
      return baseFetch(url, init);
    }) as typeof fetch;
    t.after(() => { releaseLlm?.(); globalThis.fetch = baseFetch; hThink.session.close(); });
    hThink.asr.say('帮我查一下明天的天气', true);
    await hThink.waitFor('response.started', 1);
    // Dead-silent phantom stop partial (rms ~0.006 < 0.020) must NOT trigger softStop
    hThink.session.onBinary(pcmWithAmp(60, 200));
    hThink.asr.say('停', false);
    assert.equal(hThink.find('response.interrupted').length, 0, 'dead-silent phantom stop partial must not interrupt');
    // Feed faint noise (rms ~0.022, 60ms) so sawMicAudio is true while lastBargeVoiceAt stays stale
    hThink.session.onBinary(pcmWithAmp(60, 720));
    hThink.asr.say('改成上海吧', false);
    assert.equal(hThink.find('response.interrupted').length, 0, 'non-stop partial below 0.032 during thinking must wait');
    // Even with real loud voice, a 1-char non-STOP partial ("我") must wait instead of interrupting
    hThink.session.onBinary(loudPcm(120));
    hThink.asr.say('我', false);
    assert.equal(hThink.find('response.interrupted').length, 0, '1-char non-STOP partial during thinking must not interrupt');
    // A 2-char non-backchannel correction with real loud voice immediately interrupts thinking
    hThink.asr.say('改天', false);
    await hThink.waitFor('response.interrupted', 1);
    releaseLlm?.();

    // 3) Softly spoken explicit stop word ("停", rms ~0.024 >= 0.020) during thinking still interrupts via softStop
    let releaseLlm2!: () => void;
    const llmGate2 = new Promise<void>(r => { releaseLlm2 = r; });
    const hSoft = harness({ llm: () => llmText('第二段回复。'), ttsChunks: 4, ttsDelayMs: 5 });
    const baseFetch2 = globalThis.fetch;
    globalThis.fetch = (async (url: any, init: any) => {
      if (String(url).includes('/chat/completions')) await llmGate2;
      return baseFetch2(url, init);
    }) as typeof fetch;
    t.after(() => { releaseLlm2?.(); globalThis.fetch = baseFetch2; hSoft.session.close(); });
    hSoft.asr.say('继续讲讲', true);
    await hSoft.waitFor('response.started', 1);
    hSoft.session.onBinary(pcmWithAmp(60, 800)); // rms ~0.0244 (updates lastLoudAt, NOT lastBargeVoiceAt)
    hSoft.asr.say('停', false);
    await hSoft.waitFor('response.interrupted', 1);
    releaseLlm2?.();
  });

  await t.test('P0 upgrades: comma-repeated fast controls, 2.0x speed cap with honest boundary, LLM adjust_speech_output tool, and cough/nonverbal idle filtering', async t => {
    const base = { speaking: false, paused: false, runningDelegations: 0, autoEndCall: true, personaNames: ['小V'] };
    // 1) Repeated same-intent comma-separated & unpunctuated controls & colloquial phrases
    assert.equal(classifyFastControl('再快一点，再快一点', base), 'speed_up');
    assert.equal(classifyFastControl('嗯，再快一点，再快一点', base), 'speed_up');
    assert.equal(classifyFastControl('再快一点再快一点。', base), 'speed_up');
    assert.equal(classifyFastControl('快点快点快点', base), 'speed_up');
    assert.equal(classifyFastControl('快点，快点，快点！', base), 'speed_up');
    assert.equal(classifyFastControl('小V，大声点，大声点', base), 'volume_up');
    assert.equal(classifyFastControl('太慢了', base), 'speed_up');
    assert.equal(classifyFastControl('语速太快了', base), 'speed_down');
    assert.equal(classifyFastControl('声音太小了', base), 'volume_up');
    assert.equal(classifyFastControl('小V，大声点，然后查天气', base), null);
    assert.equal(classifyFastControl('大声点，快一点', base), null);

    // Streaming prefixes for comma-repeated & unpunctuated controls must soft-hold instead of interrupting
    assert.equal(isFastControlPrefix('再快一点，再快', ['小V']), true);
    assert.equal(isFastControlPrefix('再快一点，再', ['小V']), true);
    assert.equal(isFastControlPrefix('再快一点再快', ['小V']), true);
    assert.equal(isFastControlPrefix('再快一点，然后', ['小V']), false);
    assert.equal(isFastControlPrefix('大声点，快一', ['小V']), false);

    // 2) Volcengine speed scales up to 2.0x and replies honestly at max boundary
    const hSpeed = harness({ llm: () => llmText('不会走大模型。') });
    t.after(() => hSpeed.session.close());
    for (const expectedSpeed of [1.25, 1.5, 1.75, 2.0]) {
      hSpeed.asr.say('再快一点，再快一点', true);
      const idx = hSpeed.find('media.output.configured').length + 1;
      await hSpeed.waitFor('response.audio.done', idx - 1);
      assert.equal(hSpeed.find('media.output.configured').at(-1)?.data.speed, expectedSpeed);
      hSpeed.send({ action: 'playback.completed', ...hSpeed.find('response.audio.done').at(-1)!.data });
    }
    assert.equal(hSpeed.requests.length, 0, 'all repeated speed_up turns must bypass LLM');
    hSpeed.asr.say('再快一点，再快一点', true);
    await hSpeed.waitFor('response.audio.done', 5);
    assert.equal(hSpeed.find('media.output.configured').at(-1)?.data.speed, 2.0);
    assert.equal(hSpeed.find('output.transcript.done').at(-1)?.data.text, '已经是最快语速了。');

    // 3) LLM fallback tool adjust_speech_output changes real TTS speed without generic ack
    const hTool = harness({
      llm: () => llmTool('call_spd', 'adjust_speech_output', JSON.stringify({ speed_delta: 0.5, spoken_reply: '好的，我讲利索点。' })),
    });
    t.after(() => hTool.session.close());
    hTool.asr.say('说利索点', true);
    await hTool.waitFor('response.audio.done', 1);
    assert.equal(hTool.find('media.output.configured').at(-1)?.data.speed, 1.5);
    assert.equal(hTool.find('output.transcript.done').at(-1)?.data.text, '好的，我讲利索点。');
    assert.ok(hTool.find('control.executed').some(e => e.data.source === 'llm_tool' && e.data.speed === 1.5));

    // 4) Nonverbal / cough classifier vs affirmative question-window split
    for (const c of ['咳', '咳咳', '咳，咳', '咳嗽', '呃', '哈哈', '嘶']) {
      assert.equal(isNonverbal(c), true, `expected nonverbal: ${c}`);
    }
    assert.equal(isNonverbal('喂'), false, 'mic-check 喂 must not be unconditionally dropped');
    assert.equal(isNonverbal('啊？'), false, 'puzzled query 啊？ must not be dropped');
    assert.equal(isAffirmation('好的'), true);
    assert.equal(isAffirmation('嗯'), true);
    assert.equal(endsWithQuestion('想先听三大工程吗？'), true);
    assert.equal(endsWithQuestion('早餐在七点到九点半。'), false);

    // Idle loud coughs must NEVER reach LLM regardless of loudness or silence gap
    let turnNum = 0;
    const hCough = harness({
      llm: () => (++turnNum === 1 ? llmText('早餐在七点到九点半。') : llmText('想先听三大工程吗？')),
    });
    t.after(() => hCough.session.close());
    hCough.asr.say('早餐几点开始', true);
    await hCough.waitFor('response.audio.done', 1);
    hCough.send({ action: 'playback.completed', ...hCough.find('response.audio.done')[0].data });
    // Loud cough right after statement AND after statement ends -> 0 extra LLM calls
    hCough.session.onBinary(loudPcm(120));
    hCough.asr.say('咳，咳', true);
    hCough.asr.say('咳嗽', true);
    // "好的" after a non-question statement -> silently ignored
    hCough.asr.say('好的', true);
    await sleep(30);
    assert.equal(hCough.requests.length, 1, 'idle coughs and post-statement affirmations must not call LLM');

    // Now assistant asks a question -> "好的" within active window MUST reach LLM
    hCough.asr.say('讲一下景区吧', true);
    await hCough.waitFor('response.audio.done', 2);
    hCough.send({ action: 'playback.completed', ...hCough.find('response.audio.done')[1].data });
    hCough.session.onBinary(loudPcm(120));
    hCough.asr.say('好的', true);
    await hCough.waitFor('response.audio.done', 3);
    assert.equal(hCough.requests.length, 3, 'affirmation answering an assistant question must reach LLM');

    // 5) Bailian optional anti-noise parameters validate cleanly
    const cfgBailian = loadConfig({
      DEEPSEEK_API_KEY: 'ds-key', VOLC_API_KEY: 'v-key', DASHSCOPE_API_KEY: 'b-key',
      LIVE_ASR_PROVIDER: 'bailian',
      LIVE_BAILIAN_SPEECH_NOISE_THRESHOLD: '0.35',
      LIVE_BAILIAN_DISFLUENCY_REMOVAL: '1',
      LIVE_USAGE_LOG: devNull,
    });
    assert.equal(cfgBailian.bailian.speechNoiseThreshold, 0.35);
    assert.equal(cfgBailian.bailian.disfluencyRemovalEnabled, true);
    assert.throws(() => loadConfig({
      DEEPSEEK_API_KEY: 'ds-key', VOLC_API_KEY: 'v-key', DASHSCOPE_API_KEY: 'b-key',
      LIVE_ASR_PROVIDER: 'bailian',
      LIVE_BAILIAN_SPEECH_NOISE_THRESHOLD: '1.5',
      LIVE_USAGE_LOG: devNull,
    }), /LIVE_BAILIAN_SPEECH_NOISE_THRESHOLD/);
  });

  await t.test('P1 adaptive noise floor, standby bystander gate, llm_silent event, and Vivic Live-Dive silent action profile', async t => {
    const pcmWithAmp = (ms: number, amp: number) => {
      const samples = Math.floor(ms * 16);
      const buf = Buffer.alloc(samples * 2);
      for (let i = 0; i < samples; i++) buf.writeInt16LE(i % 2 === 0 ? amp : -amp, i * 2);
      return buf;
    };

    // 1) Quiet room ambient noise hallucination must be blocked by low_snr gate and emit input.transcript.ignored
    let llmTurn = 0;
    const hNoise = harness({
      llm: () => (++llmTurn === 1 ? llmText('早餐在七点到九点半。') : llmTurn === 2 ? llmText('好的，我帮你问问。') : llmText('[[SILENT]]')),
    });
    t.after(() => hNoise.session.close());
    // Establish quiet ambient floor (~0.009)
    for (let i = 0; i < 40; i++) hNoise.session.onBinary(pcmWithAmp(20, 300));
    // ASR hallucinates words without above-floor voice energy
    hNoise.session.onBinary(pcmWithAmp(60, 340));
    hNoise.asr.say('那个停车场', true);
    await sleep(30);
    assert.equal(hNoise.requests.length, 0, 'low-SNR ambient hallucination must not reach LLM');
    assert.ok(hNoise.find('input.transcript.ignored').some(e => e.data.reason === 'low_snr'));

    // Real user question with clear above-floor speech reaches LLM normally
    hNoise.session.onBinary(loudPcm(140));
    hNoise.asr.say('早餐几点开始？', true);
    await hNoise.waitFor('response.audio.done', 1);
    assert.equal(hNoise.requests.length, 1);
    hNoise.send({ action: 'playback.completed', ...hNoise.find('response.audio.done')[0].data });

    // Inside active 10s dialogue window, legitimate delegation ("你去问一下张三明天几点开会") is NOT dropped
    hNoise.session.onBinary(loudPcm(140));
    hNoise.asr.say('你去问一下张三明天几点开会', true);
    await hNoise.waitFor('response.audio.done', 2);
    assert.equal(hNoise.requests.length, 2, 'active-window delegation instruction must reach LLM');
    hNoise.send({ action: 'playback.completed', ...hNoise.find('response.audio.done')[1].data });

    // Simulate entering standby (>10s idle): third-party bystander command ("你去问一下，那个车是。") is blocked
    (hNoise.session as any).lastAudioEnd = Date.now() - 15_000;
    (hNoise.session as any).lastUserAcceptedAt = Date.now() - 15_000;
    hNoise.session.onBinary(loudPcm(140));
    hNoise.asr.say('你去问一下，那个车是。', true);
    await sleep(30);
    assert.equal(hNoise.requests.length, 2, 'standby third-party bystander imperative must be ignored');
    assert.ok(hNoise.find('input.transcript.ignored').some(e => e.data.reason === 'standby_bystander'));

    // LLM [[SILENT]] emits input.transcript.ignored with reason llm_silent
    hNoise.session.onBinary(loudPcm(140));
    hNoise.asr.say('外面好像下雨了', true);
    await hNoise.waitFor('response.ended', 3);
    assert.ok(hNoise.find('input.transcript.ignored').some(e => e.data.reason === 'llm_silent'));

    // 2) Vivic Live-Dive silent action profile (defaultProfile: 'dive') skips TTS completely across normal + fast-control paths (0 TTS cost!)
    mockFetch({ llm: () => llmText('已为你打开微信。') });
    const diveEvents: any[] = [];
    const diveAsr = new FakeAsr();
    const diveCfg = loadConfig({ VOLC_API_KEY: 'k', LIVE_LLM_API_KEY: 'k', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm', LIVE_USAGE_LOG: devNull });
    const diveSession = new RealtimeSession(diveCfg, {
      sendJson: e => diveEvents.push(e), sendBinary: () => {}, close: () => {},
    }, { createAsr: () => diveAsr as any, defaultProfile: 'dive' });
    t.after(() => diveSession.close());
    diveSession.onText(JSON.stringify({ action: 'attach_session' }));
    diveSession.onText(JSON.stringify({ action: 'session.update', session: { tools: [] } }));
    diveAsr.say('打开微信', true);
    const deadline = Date.now() + 2000;
    while (!diveEvents.some(e => e.action === 'response.ended') && Date.now() < deadline) await sleep(10);
    // Fast-control deterministic reply in dive silent mode must also produce 0 TTS!
    diveAsr.say('再快一点', true);
    const deadline2 = Date.now() + 2000;
    while (diveEvents.filter(e => e.action === 'response.ended').length < 2 && Date.now() < deadline2) await sleep(10);
    assert.equal(diveEvents.filter(e => e.action === 'response.audio.started').length, 0, 'dive silent profile must emit zero TTS audio');
    assert.ok(diveEvents.some(e => e.action === 'output.transcript.done' && e.data.silent_output === true && e.data.text.includes('打开微信')));
    assert.equal(diveSession.settledCost(), 0, 'zero TTS chars billed in dive silent mode');

    // 3) output_voice: 'brief' stays silent on routine text but speaks aloud on confirmation questions
    let briefTurn = 0;
    mockFetch({ llm: () => (++briefTurn === 1 ? llmText('已切到设置页。') : llmText('确定要发送这条消息吗？')) });
    diveSession.onText(JSON.stringify({ action: 'session.update', session: { output_voice: 'brief' } }));
    diveAsr.say('打开设置', true);
    const d1 = Date.now() + 2000;
    while (diveEvents.filter(e => e.action === 'response.ended').length < 3 && Date.now() < d1) await sleep(10);
    assert.equal(diveEvents.filter(e => e.action === 'response.audio.started').length, 0, 'brief mode stays silent on routine status');
    diveAsr.say('帮我发消息', true);
    const d2 = Date.now() + 2000;
    while (diveEvents.filter(e => e.action === 'response.audio.started').length < 1 && Date.now() < d2) await sleep(10);
    assert.equal(diveEvents.filter(e => e.action === 'response.audio.started').length, 1, 'brief mode speaks aloud on confirmation question');

    // 4) Dead-silent phantom ASR final during active playback must NOT interrupt, while normal voice DOES!
    const hBargeFinal = harness({
      llm: () => llmText('这是一段正在播报的长回复，用来测试播放期微弱环境杂音或残余回声不会误打断。'),
      ttsChunks: 12,
      ttsDelayMs: 5,
    });
    t.after(() => hBargeFinal.session.close());
    hBargeFinal.asr.say('介绍一下酒店吧', true);
    await hBargeFinal.waitFor('response.audio.started', 1);
    // Dead-silent room noise (~0.009) + ASR emits a garbled final -> MUST NOT interrupt!
    for (let i = 0; i < 12; i++) hBargeFinal.session.onBinary(pcmWithAmp(20, 300));
    hBargeFinal.asr.say('那个车好像', true);
    await sleep(30);
    assert.equal(hBargeFinal.find('response.interrupted').length, 0, 'dead-silent noise final during playback must NOT interrupt');
    assert.equal(hBargeFinal.requests.length, 1, 'dead-silent noise final during playback must NOT launch a new LLM turn');
    assert.ok(hBargeFinal.find('input.transcript.ignored').some(e => e.data.reason === 'low_snr'));
    // Real normal speaking voice (rms ~0.045, 80ms) + final DOES interrupt cleanly!
    hBargeFinal.session.onBinary(pcmWithAmp(80, 1500));
    hBargeFinal.asr.say('换个话题问早餐', true);
    await hBargeFinal.waitFor('response.interrupted', 1);

    // 5) Website trial rejects output_voice: 'off'
    const trialEvents: any[] = [];
    const trialSess = new RealtimeSession(diveCfg, {
      sendJson: e => trialEvents.push(e), sendBinary: () => {}, close: () => {},
    }, { createAsr: () => new FakeAsr() as any, mode: 'website_trial' });
    t.after(() => trialSess.close());
    trialSess.onText(JSON.stringify({ action: 'attach_session' }));
    trialSess.onText(JSON.stringify({ action: 'session.update', session: { output_voice: 'off' } }));
    assert.ok(trialEvents.some(e => e.action === 'session.updated' && /full mode/.test(String(e.data.error))));
  });
});
