import { devNull } from 'node:os';
import { EventEmitter } from 'node:events';
import { loadConfig } from '../src/config.ts';
import type { Store } from '../src/store.ts';
import type { AvatarHub } from '../src/avatar.ts';
import { RealtimeSession } from '../src/session.ts';

export const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));

/** Recogniser double: tests call say(text, definite). */
export class FakeAsr extends EventEmitter {
  audioMs = 0;
  start() {}
  push() {}
  finish() {}
  close() { this.emit('close'); }
  say(text: string, definite: boolean, key = '0') { this.emit('utterance', { key, text, definite, startMs: 0, endMs: 0 }); }
}

export interface Script { llm: (body: any) => string[]; ttsDelayMs?: number; ttsChunks?: number; ttsFail?: boolean }

function sse(lines: string[], delayMs = 0) {
  const enc = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    async start(c) {
      for (const l of lines) { if (delayMs) await sleep(delayMs); c.enqueue(enc.encode(l)); }
      c.close();
    },
  });
}

export const llmText = (text: string) => [
  ...[...text].map(ch => `data: ${JSON.stringify({ choices: [{ delta: { content: ch } }] })}\n\n`),
  `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }] })}\n\n`, 'data: [DONE]\n\n',
];
export const llmTool = (id: string, name: string, args: string, text = '', finish = 'tool_calls') => [
  ...(text ? [`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`] : []),
  `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id, function: { name, arguments: args } }] } }] })}\n\n`,
  `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: finish }] })}\n\n`,
  ...(finish === 'length' ? [] : ['data: [DONE]\n\n']),
];

export function mockFetch(script: Script) {
  const requests: any[] = [];
  const ttsRequests: { speaker: string; text: string; model_id?: string; output_format?: any; voice_settings?: any }[] = [];
  globalThis.fetch = (async (url: string, init: any) => {
    if (init?.method === 'HEAD') return new Response(null, { status: 200 });
    const body = JSON.parse(init.body);
    if (String(url).includes('/chat/completions')) {
      requests.push(body);
      return new Response(sse(script.llm(body)), { status: 200 });
    }
    const isLegacy = String(url).includes('/tts/unidirectional/sse');
    if (isLegacy) {
      ttsRequests.push(body.req_params);
      if (script.ttsFail) return new Response('boom', { status: 500 });
      const pcm = Buffer.alloc(9600, 1).toString('base64');
      const n = script.ttsChunks ?? 3;
      const lines = [...Array(n)].map(() => `data: ${JSON.stringify({ code: 0, data: pcm })}\n\n`).concat(`data: ${JSON.stringify({ code: 20000000 })}\n\n`);
      return new Response(sse(lines, script.ttsDelayMs ?? 0), { status: 200 });
    }
    const match = String(url).match(/\/text-to-speech\/([^/?]+)\/streaming/);
    const speaker = match ? decodeURIComponent(match[1]) : '';
    ttsRequests.push({ speaker, text: body.text, model_id: body.model_id, output_format: body.output_format, voice_settings: body.voice_settings });
    if (script.ttsFail) return new Response('boom', { status: 500 });
    // 100 ms of 48 kHz PCM per chunk
    const pcm = Buffer.alloc(9600, 1).toString('base64');
    const n = script.ttsChunks ?? 3;
    const lines = [
      `${JSON.stringify({ event: 'ready', session_id: 'mock_sess' })}\n`,
      ...[...Array(n)].map(() => `${JSON.stringify({ event: 'audio', audio: pcm })}\n`),
      `${JSON.stringify({ event: 'final', is_final: true, reason: 'TTS_STREAM_FINAL_REASON_CLOSED' })}\n`,
    ];
    return new Response(sse(lines, script.ttsDelayMs ?? 0), { status: 200, headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
  }) as typeof fetch;
  return { requests, ttsRequests };
}

export function harness(script: Script, options: { store?: Store; attach?: Record<string, unknown>; voiceOnly?: boolean; env?: NodeJS.ProcessEnv; farewellCloseDelayMs?: number; farewellAsrWaitMs?: number; avatarHub?: AvatarHub } = {}) {
  const { requests, ttsRequests } = mockFetch(script);
  const events: any[] = [];
  const closes: { code: number; reason: string }[] = [];
  let binaries = 0;
  const asr = new FakeAsr();
  const cfg = loadConfig({ VOLC_API_KEY: 'k', LIVE_LLM_API_KEY: 'k', LIVE_LLM_BASE_URL: 'https://llm.test', LIVE_LLM_MODEL: 'm', LIVE_USAGE_LOG: devNull, ...options.env });
  const session = new RealtimeSession(cfg, {
    sendJson: e => events.push(e),
    sendBinary: () => { binaries++; },
    close: (code, reason) => { closes.push({ code, reason }); },
  }, { store: options.store, voiceOnly: options.voiceOnly, farewellCloseDelayMs: options.farewellCloseDelayMs, farewellAsrWaitMs: options.farewellAsrWaitMs, avatarHub: options.avatarHub, createAsr: () => asr as any });
  session.onText(JSON.stringify(options.attach ?? { action: 'attach_session', delegation: { type: 'client' } }));
  return {
    session, asr, events, closes, requests, ttsRequests,
    get binaries() { return binaries; },
    send: (o: any) => session.onText(JSON.stringify(o)),
    actions: () => events.map(e => e.action),
    find: (a: string) => events.filter(e => e.action === a),
    waitFor: async (a: string, n = 1, ms = 3000) => {
      const end = Date.now() + ms;
      while (events.filter(e => e.action === a).length < n && Date.now() < end) await sleep(10);
      return events.filter(e => e.action === a);
    },
  };
}
