import assert from 'node:assert/strict';
import { once } from 'node:events';
import { devNull } from 'node:os';
import test, { type TestContext } from 'node:test';
import { WebSocketServer, type WebSocket } from 'ws';
import { ASR_PROVIDERS, loadConfig } from '../src/config.ts';
import { StepTts, stepBillingChars, type StepTiming } from '../src/providers/stepTts.ts';
import { RealtimeSession } from '../src/session.ts';
import { FakeAsr, llmText, mockFetch } from './helpers.ts';

const settings = { LIVE_TTS_PROVIDER: 'stepfun', STEPFUN_API_KEY: 'example', LIVE_TTS_SPEAKER: 'test' };
const request = { speaker: 'test', sampleRate: 24000, text: '第一句。第二句。' };

test('StepAudio is TTS-only, keeps credentials separate and respects offline mode', () => {
  const cfg = loadConfig({ ...settings, VOLC_TTS_URL: 'https://example.org', VOLC_API_KEY: 'other' });
  assert.equal(new URL(cfg.tts.url).hostname, 'api.stepfun.com');
  assert.equal(cfg.tts.apiKey, 'example');
  assert.equal(cfg.tts.provider, 'stepfun');
  assert.equal(ASR_PROVIDERS.some(p => String(p) === 'stepfun'), false);
  assert.equal(loadConfig({ LIVE_TTS_PROVIDER: 'stepfun', VOLC_API_KEY: 'other' }).tts.apiKey, '');
  assert.throws(() => loadConfig({ ...settings, LIVE_LLM_PROFILE: 'sglang' }), /LIVE_TTS_PROVIDER/);
  assert.equal(stepBillingChars('A汉あ'), 6.5);
});

async function collect(stream: AsyncGenerator<Buffer>) {
  const pcm: Buffer[] = [];
  for await (const chunk of stream) pcm.push(chunk);
  return pcm;
}

function emit(ws: WebSocket, type: string, data = {}) {
  ws.send(JSON.stringify({ type: 'tts.' + type, data: { session_id: 'session', ...data } }));
}
function packet(ws: WebSocket, byte: number, status = 'finished') {
  emit(ws, 'response.audio.delta', { audio: Buffer.alloc(2, byte).toString('base64'), status });
}
function sentence(ws: WebSocket, id: string, text: string, byte: number, endId = id) {
  emit(ws, 'response.sentence.start', { request_id: id });
  packet(ws, byte);
  emit(ws, 'response.sentence.end', { request_id: endId, text });
}

async function provider(t: TestContext, respond: (ws: WebSocket, voice: string, text: string) => void) {
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  t.after(() => {
    for (const ws of server.clients) ws.terminate();
    server.close();
  });
  await once(server, 'listening');
  const address = server.address();
  assert.ok(address && typeof address !== 'string');
  const opts = { ...loadConfig(settings).tts, url: 'ws://127.0.0.1:' + address.port };
  const owner = new AbortController();
  t.after(() => owner.abort());
  const timings: StepTiming[] = [];
  const submissions: string[] = [];
  server.on('connection', (ws, req) => {
    assert.equal(req.headers.authorization, 'Bearer example');
    let voice = '', text = '';
    ws.on('message', raw => {
      const msg = JSON.parse(raw.toString());
      assert.equal(msg.data.session_id, 'session');
      if (msg.type === 'tts.create') {
        voice = msg.data.voice_id;
        assert.equal(msg.data.sample_rate, 24000);
        assert.equal(msg.data.response_format, 'pcm');
        emit(ws, 'response.created');
      } else if (msg.type === 'tts.text.delta') {
        text += msg.data.text;
      } else if (msg.type === 'tts.text.done') {
        submissions.push(text);
        respond(ws, voice, text);
      }
    });
    emit(ws, 'connection.done');
  });
  return { opts, server, owner, timings, submissions, adapter: new StepTts(opts, owner.signal, timings) };
}

test('only exact completion of all submitted sentences may bypass audio.done', async t => {
  const p = await provider(t, ws => {
    sentence(ws, 'a', '第一句。', 1);
    sentence(ws, 'b', '第二句。', 2);
  });
  const pcm = await collect(p.adapter.synthesize(request));
  assert.deepEqual(Buffer.concat(pcm), Buffer.from([1, 1, 2, 2]));
  assert.equal(p.timings[0].endedBy, 'sentence');
  assert.deepEqual(p.submissions, [request.text]);
});

test('ambiguous sentence boundaries wait for audio.done and retain trailing audio', async t => {
  for (const mismatch of ['id', 'text', 'status']) {
    await t.test(mismatch, async sub => {
      const p = await provider(sub, ws => {
        emit(ws, 'response.sentence.start', { request_id: 'a' });
        packet(ws, 1, mismatch === 'status' ? 'running' : 'finished');
        emit(ws, 'response.sentence.end', {
          request_id: mismatch === 'id' ? 'b' : 'a',
          text: mismatch === 'text' ? request.text.slice(0, -1) : request.text,
        });
        packet(ws, 2);
        emit(ws, 'response.audio.done');
      });
      const pcm = await collect(p.adapter.synthesize(request));
      assert.deepEqual(Buffer.concat(pcm), Buffer.from([1, 1, 2, 2]));
      assert.equal(p.timings[0].endedBy, 'done');
    });
  }
});

test('session-owned warm sockets are isolated, submit no text and close on cancellation', { timeout: 5000 }, async t => {
  const p = await provider(t, (ws, voice) => {
    packet(ws, voice === 'test' ? 1 : 2);
    if (voice !== 'test') emit(ws, 'response.audio.done');
  });
  const second = new AbortController();
  t.after(() => second.abort());
  const other = new StepTts({ ...p.opts, defaultSpeaker: 'other' }, second.signal);
  p.adapter.warm();
  p.adapter.warm();
  other.warm();
  while (p.server.clients.size < 2) await once(p.server, 'connection');
  assert.deepEqual(p.submissions, []);
  const stream = p.adapter.synthesize(request);
  assert.deepEqual((await stream.next()).value, Buffer.from([1, 1]));
  const waiting = stream.next();
  p.owner.abort();
  assert.equal((await waiting).done, true);
  assert.equal(p.timings[0].endedBy, 'aborted');
  const pcm = await collect(other.synthesize({ ...request, speaker: 'other' }));
  assert.deepEqual(Buffer.concat(pcm), Buffer.from([2, 2]));
  assert.equal(p.timings.length, 1);
  assert.equal(p.submissions.length, 2);
});

test('provider errors and empty streams fail without exposing payloads or retrying', async t => {
  for (const event of ['response.audio.done', 'error']) {
    await t.test(event, async sub => {
      const p = await provider(sub, ws => emit(ws, event, { message: 'private' }));
      await assert.rejects(p.adapter.synthesize(request).next(), /^Error: step_tts_(invalid_pcm|provider_error)$/);
      assert.equal(p.submissions.length, 1);
      assert.ok(!JSON.stringify(p.timings).includes('private'));
    });
  }
});

test('a full session routes a speculative clause through StepAudio once and keeps 48 kHz output', { timeout: 5000 }, async t => {
  const p = await provider(t, ws => {
    emit(ws, 'response.audio.delta', { audio: Buffer.alloc(4800, 5).toString('base64') });
    emit(ws, 'response.audio.done');
  });
  const cfg = loadConfig({ ...settings, LIVE_STREAMING_VOICE: '1', LIVE_SPECULATIVE_MODE: 'gated',
    LIVE_SPECULATIVE_STABLE_MS: '30', LIVE_EARLY_TTS: '1', LIVE_CLOUD_PREHEAT: '0', LIVE_USAGE_LOG: devNull,
    VOLC_API_KEY: 'test', LIVE_LLM_API_KEY: 'test', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm' });
  cfg.tts.url = p.opts.url;
  const original = globalThis.fetch;
  const { ttsRequests } = mockFetch({ llm: () => llmText('七天。') });
  t.after(() => { globalThis.fetch = original; });
  const asr = new FakeAsr();
  const audio: Buffer[] = [];
  const done = Promise.withResolvers<void>();
  const session = new RealtimeSession(cfg, {
    sendJson: e => { if (e.action === 'response.audio.done') done.resolve(); },
    sendBinary: pcm => audio.push(pcm), close: () => {},
  }, { createAsr: () => asr as any });
  t.after(() => session.close());
  session.onText(JSON.stringify({ action: 'attach_session' }));
  asr.say('一周有几天', false);
  while (!p.submissions.length && !t.signal.aborted) await new Promise(r => setTimeout(r, 10));
  assert.equal(audio.length, 0);
  asr.say('一周有几天', true);
  await done.promise;
  assert.deepEqual(p.submissions, ['七天。']);
  assert.equal(ttsRequests.length, 0);
  // The shared streaming resampler carries the final fractional sample.
  const samples = Buffer.concat(audio).length / 2;
  assert.ok(Math.abs(samples - 4800) <= 1, 'expected 100 ms at 48 kHz, got ' + samples + ' samples');
});
