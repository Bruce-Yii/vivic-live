import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createResampler, deepseekBillingChars } from '../src/providers/deepseekTts.ts';
import { DeepSeekChunkedAsr } from '../src/providers/deepseekAsr.ts';
import { sleep } from './helpers.ts';

const tone = (ms: number, amp = 8000) => {
  const n = ms * 16; const b = Buffer.alloc(n * 2);
  for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(amp * Math.sin(i / 3)), i * 2);
  return b;
};
const silence = (ms: number) => Buffer.alloc(ms * 32);

test('resampler 24k -> 48k doubles the sample count across chunk boundaries', () => {
  const r = createResampler(24000, 48000);
  const chunk = Buffer.alloc(2400 * 2); // 100 ms
  let total = 0;
  for (let i = 0; i < 10; i++) total += r(chunk).length / 2;
  assert.ok(Math.abs(total - 48000) <= 2, `got ${total}`);
  const down = createResampler(24000, 16000);
  let t2 = 0; for (let i = 0; i < 10; i++) t2 += down(chunk).length / 2;
  assert.ok(Math.abs(t2 - 16000) <= 2, `got ${t2}`);
});

test('DeepSeek billing counts Chinese characters twice', () => {
  assert.equal(deepseekBillingChars('你好，AI'), 2 + 2 + 2 + 1 + 1);
});

test('chunked ASR emits interim partials while speaking and one final after silence', async () => {
  const realFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = (async () => { calls++; await sleep(20); return new Response(JSON.stringify({ text: calls === 1 ? '帮我' : '帮我查天气' })); }) as typeof fetch;
  try {
    const asr = new DeepSeekChunkedAsr({ apiKey: 'k', endWindowMs: 400, interimMs: 500 });
    const got: any[] = [];
    asr.on('utterance', u => got.push(u));
    for (let i = 0; i < 60; i++) { asr.push(tone(20)); if (i % 10 === 0) await sleep(5); } // 1.2 s speech
    await sleep(60);
    for (let i = 0; i < 30; i++) asr.push(silence(20)); // 600 ms silence -> final
    await sleep(80);
    const finals = got.filter(u => u.definite);
    assert.equal(finals.length, 1);
    assert.equal(finals[0].text, '帮我查天气');
    assert.ok(got.some(u => !u.definite), 'expected at least one interim partial');
    assert.ok(got.every(u => u.key === finals[0].key), 'partials and final share the utterance key');
    assert.ok(asr.audioMs >= 1000);
    asr.close();
  } finally { globalThis.fetch = realFetch; }
});

test('two-character echo of recent playback is not a barge-in', async () => {
  const { bargeIn } = await import('../src/turn.ts');
  assert.equal(bargeIn('北京', '北京今天晴，气温十二度', false), 'ignore');
  assert.equal(bargeIn('停', '北京今天晴', false), 'interrupt');
  assert.equal(bargeIn('上海', '北京今天晴', false), 'interrupt');
});
