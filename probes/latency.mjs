// Measure first-byte latency of Volcengine Seed-TTS 3.0 (48k PCM) and DeepSeek streaming.
import { DEFAULT_VOLC_TTS_V3_MODEL, DEFAULT_VOLC_TTS_V3_URL, synthesize } from '../src/providers/volcTts.ts';

const apiKey = process.env.VOLC_TTS_API_KEY || process.env.VOLC_API_KEY || '';
if (!apiKey) throw new Error('missing VOLC_TTS_API_KEY or VOLC_API_KEY');
const t0 = performance.now();
let first = 0, bytes = 0;
for await (const pcm of synthesize(
  { url: DEFAULT_VOLC_TTS_V3_URL, apiKey, resourceId: DEFAULT_VOLC_TTS_V3_MODEL },
  { text: '好的，我这就帮你查一下明天上海的天气。', speaker: 'multi_female_vv_v3_uranus_bigtts', sampleRate: 48000 },
)) {
  if (!first) first = performance.now() - t0;
  bytes += pcm.length;
}
if (bytes === 0) throw new Error('TTS returned 0 audio bytes');
console.log(`TTS firstAudio=${first.toFixed(0)}ms total=${(performance.now() - t0).toFixed(0)}ms audio=${(bytes / 96).toFixed(0)}ms@48k`);

const dec = new TextDecoder();
for (const model of ['deepseek-flash']) {
  const t1 = performance.now();
  const r = await fetch('https://api.deepseek.com/chat/completions', {
    method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.DEEPSEEK_API_KEY },
    body: JSON.stringify({ model, stream: true, max_tokens: 60, messages: [{ role: 'system', content: '你是语音助手，回答简短口语化。' }, { role: 'user', content: '明天适合去爬山吗？' }] }),
  });
  if (!r.ok || !r.body) throw new Error(`LLM HTTP ${r.status}`);
  let ft = 0, text = '';
  for await (const chunk of r.body) {
    for (const l of dec.decode(chunk, { stream: true }).split('\n')) {
      if (!l.startsWith('data:') || l.includes('[DONE]')) continue;
      try { const d = JSON.parse(l.slice(5)).choices?.[0]?.delta?.content; if (d) { if (!ft) ft = performance.now() - t1; text += d; } } catch {}
    }
  }
  console.log(`LLM ${model} status=${r.status} firstToken=${ft.toFixed(0)}ms total=${(performance.now() - t1).toFixed(0)}ms text=${text.slice(0, 40)}`);
}
