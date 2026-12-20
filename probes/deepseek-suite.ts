/**
 * Probe DeepSeek's "全家桶" tool APIs: Search, Fetch, ASR, TTS (HTTP + WebSocket).
 *   node --env-file-if-exists=.env probes/deepseek-suite.ts [outDir]
 * Writes TTS samples to outDir so they can be compared by ear with Volcengine.
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import WebSocket from 'ws';

const key = process.env.DEEPSEEK_API_KEY || process.env.LIVE_LLM_API_KEY;
if (!key) { console.error('missing DEEPSEEK_API_KEY'); process.exit(1); }
const out = process.argv[2] || 'recordings/deepseek';
mkdirSync(out, { recursive: true });
const H = { Authorization: 'Bearer ' + key };
const ms = (t: number) => Math.round(performance.now() - t);

function wav(pcm: Buffer, rate: number) {
  const h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + pcm.length, 4); h.write('WAVE', 8); h.write('fmt ', 12);
  h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22); h.writeUInt32LE(rate, 24);
  h.writeUInt32LE(rate * 2, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34); h.write('data', 36); h.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([h, pcm]);
}

async function search() {
  const t = performance.now();
  const r = await fetch('https://api.deepseek.com/v1/tools/search', {
    method: 'POST', headers: { ...H, 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: '上海今天天气', count: 5, ori_question: '上海今天天气怎么样' }),
  });
  const j: any = await r.json().catch(() => ({}));
  console.log(`search  ${r.status} ${ms(t)}ms  results=${j.results?.length ?? 0}`, j.results?.[0] ? `| ${j.results[0].title} | ${String(j.results[0].summary).slice(0, 80)}` : JSON.stringify(j).slice(0, 200));
}

async function fetchUrl() {
  const t = performance.now();
  const r = await fetch('https://api.deepseek.com/v1/tools/fetch', {
    method: 'POST', headers: { ...H, 'Content-Type': 'application/json' }, body: JSON.stringify({ url: 'https://www.python.org/' }),
  });
  const j: any = await r.json().catch(() => ({}));
  console.log(`fetch   ${r.status} ${ms(t)}ms  title=${j.title ?? ''} chars=${j.content?.length ?? 0}`, r.ok ? '' : JSON.stringify(j).slice(0, 200));
}

async function asr(name: string) {
  const pcm = readFileSync(`test/fixtures/${name}.pcm`);
  const form = new FormData();
  form.append('file', new Blob([new Uint8Array(wav(pcm, 16000))], { type: 'audio/wav' }), name + '.wav');
  const t = performance.now();
  const r = await fetch('https://api.deepseek.com/v1/tools/asr', { method: 'POST', headers: H, body: form });
  const j: any = await r.json().catch(() => ({}));
  console.log(`asr     ${r.status} ${ms(t)}ms  audio=${Math.round(pcm.length / 32)}ms  text=${j.text ?? JSON.stringify(j).slice(0, 200)}`);
}

async function ttsHttp(text: string, voice: string) {
  const t = performance.now();
  const r = await fetch('https://api.deepseek.com/v1/tools/tts', {
    method: 'POST', headers: { ...H, 'Content-Type': 'application/json' }, body: JSON.stringify({ text, voice_id: voice, format: 'pcm' }),
  });
  if (!r.ok) { console.log(`ttsHTTP ${r.status} ${await r.text()}`); return; }
  let first = 0; const chunks: Buffer[] = [];
  for await (const c of r.body as any) { if (!first) first = ms(t); chunks.push(Buffer.from(c)); }
  const pcm = Buffer.concat(chunks);
  writeFileSync(`${out}/tts-http-${voice}.wav`, wav(pcm, 24000));
  console.log(`ttsHTTP ${voice} first=${first}ms total=${ms(t)}ms audio=${Math.round(pcm.length / 48)}ms`);
}

/** Streaming text in (like LLM tokens) → audio out: the mode a duplex pipeline would use. */
function ttsWs(parts: string[], voice: string) {
  return new Promise<void>(resolve => {
    const t = performance.now();
    const ws = new WebSocket(`wss://api.deepseek.com/v1/tools/tts?voice_id=${voice}&format=pcm`, { headers: H });
    let first = 0, sentAt = 0; const chunks: Buffer[] = [];
    ws.on('open', async () => {
      const open = ms(t);
      sentAt = performance.now();
      for (const p of parts) { ws.send(JSON.stringify({ event: 'text', text: p })); await new Promise(r => setTimeout(r, 60)); }
      ws.send(JSON.stringify({ event: 'finish_text' }));
      console.log(`ttsWS   connect=${open}ms`);
    });
    ws.on('message', (data, bin) => {
      if (bin) { if (!first) first = Math.round(performance.now() - sentAt); chunks.push(data as Buffer); return; }
      const msg = JSON.parse(data.toString());
      const pcm = Buffer.concat(chunks);
      writeFileSync(`${out}/tts-ws-${voice}.wav`, wav(pcm, 24000));
      console.log(`ttsWS   ${voice} ${msg.code} firstAudioAfterFirstText=${first}ms total=${ms(t)}ms audio=${Math.round(pcm.length / 48)}ms`);
      ws.close(); resolve();
    });
    ws.on('error', e => { console.log('ttsWS error', e.message); resolve(); });
    ws.on('unexpected-response', (_q, res) => { console.log('ttsWS HTTP', res.statusCode); resolve(); });
  });
}

const sample = '好的，我帮你查了一下，上海今天多云，气温十二到十八度，出门记得带件外套。';
await search().catch(e => console.log('search error', e.message));
await fetchUrl().catch(e => console.log('fetch error', e.message));
for (const f of ['ask_weather', 'utt0', 'utt1']) await asr(f).catch(e => console.log('asr error', e.message));
for (const v of ['stella', 'tide']) await ttsHttp(sample, v).catch(e => console.log('tts error', e.message));
await ttsWs(['好的，', '我帮你查了一下，', '上海今天多云，', '气温十二到十八度，', '出门记得带件外套。'], 'stella');
