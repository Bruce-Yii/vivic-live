import { DEFAULT_VOLC_TTS_V3_MODEL, DEFAULT_VOLC_TTS_V3_URL, synthesize } from '../src/providers/volcTts.ts';

async function once(text, modelId = DEFAULT_VOLC_TTS_V3_MODEL, speaker = 'multi_female_vv_v3_uranus_bigtts') {
  const apiKey = process.env.VOLC_TTS_API_KEY || process.env.VOLC_API_KEY || '';
  if (!apiKey) throw new Error('missing VOLC_TTS_API_KEY or VOLC_API_KEY');
  const t0 = performance.now();
  let first = 0, bytes = 0;
  for await (const pcm of synthesize({ url: DEFAULT_VOLC_TTS_V3_URL, apiKey, resourceId: modelId }, { text, speaker, sampleRate: 48000 })) {
    if (!first) first = performance.now() - t0;
    bytes += pcm.length;
  }
  if (bytes === 0) throw new Error(`tts returned 0 audio bytes for "${text}"`);
  console.log(`${modelId} len=${text.length} firstAudio=${first.toFixed(0)}ms total=${(performance.now() - t0).toFixed(0)}ms audio=${(bytes / 96).toFixed(0)}ms`);
}

await once('好的。');
await once('好的，我这就帮你查一下。');
await once('明天上海多云转晴，最高二十度，适合出门。');
await once('好的，我这就帮你查一下。');
