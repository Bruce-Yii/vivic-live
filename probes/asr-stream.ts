import { writeFileSync, existsSync, readFileSync } from 'node:fs';
import { loadConfig } from '../src/config.ts';
import { synthesize } from '../src/providers/volcTts.ts';
import { VolcStreamingAsr } from '../src/providers/volcAsr.ts';
const cfg = loadConfig();
const phrases = ['帮我查一下明天上海的天气', '等一下，我想改成后天出发'];
const fixtures: Buffer[] = [];
for (const [i, text] of phrases.entries()) {
  const path = `test/fixtures/utt${i}.pcm`;
  if (!existsSync(path)) {
    const parts: Buffer[] = [];
    for await (const c of synthesize(cfg.tts, { text, speaker: 'multi_male_m191_v3_uranus_bigtts', sampleRate: 16000 })) parts.push(c);
    writeFileSync(path, Buffer.concat(parts));
  }
  fixtures.push(readFileSync(path));
}
const asr = new VolcStreamingAsr({ ...cfg.asr, resourceId: process.argv[2] || cfg.asr.resourceId });
const t0 = performance.now();
let speechEnd = 0;
asr.on('utterance', u => console.log(`${(performance.now() - t0).toFixed(0)}ms ${u.definite ? 'FINAL' : 'partial'} "${u.text}" ${u.definite && speechEnd ? `(+${(performance.now() - speechEnd).toFixed(0)}ms after speech end)` : ''}`));
asr.on('error', e => console.log('ERROR', e.message));
asr.start();
const silence = Buffer.alloc(640);
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));
for (const pcm of fixtures) {
  for (let i = 0; i < pcm.length; i += 640) { asr.push(pcm.subarray(i, i + 640)); await sleep(20); }
  speechEnd = performance.now();
  console.log(`${(speechEnd - t0).toFixed(0)}ms --- speech end`);
  for (let i = 0; i < 100; i++) { asr.push(silence); await sleep(20); }
}
asr.finish(); await sleep(1500); asr.close();
console.log('billed audio ms', asr.audioMs.toFixed(0));
