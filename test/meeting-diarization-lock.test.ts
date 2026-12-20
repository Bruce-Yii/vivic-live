import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import {
  buildRollingMinutesMessages,
  parseRollingMinutesJson,
  rollingMinutesCard,
} from '../src/meeting.ts';
import { pcm16ToWavBase64 } from '../src/providers/localSpeech.ts';
import { harness, llmText, sleep } from './helpers.ts';

class ControllableFakeAsr extends EventEmitter {
  audioMs = 0;
  isClosed = false;
  controls: Record<string, unknown>[] = [];
  start() {}
  push() {}
  finish() {}
  close() { this.isClosed = true; this.emit('close'); }
  sendControl(payload: Record<string, unknown>) { this.controls.push(payload); }
  emitControl(ev: Record<string, unknown>) { this.emit('control', ev); }
  saySpk(u: { text: string; definite?: boolean; key?: string; speakerId?: string; speakerLabel?: string; isPrimary?: boolean; speakerSim?: number; audioMs?: number }) {
    this.emit('utterance', {
      key: u.key ?? '0',
      text: u.text,
      definite: u.definite ?? true,
      startMs: 0,
      endMs: u.audioMs ?? 1500,
      speakerId: u.speakerId,
      speakerLabel: u.speakerLabel,
      isPrimary: u.isPrimary,
      speakerSim: u.speakerSim,
      audioMs: u.audioMs,
    });
  }
}

test('pcm16ToWavBase64 produces a valid 44-byte RIFF/WAVE header', () => {
  const pcm = Buffer.alloc(3200, 0x11);
  const b64 = pcm16ToWavBase64(pcm, 16000);
  const wav = Buffer.from(b64, 'base64');
  assert.equal(wav.subarray(0, 4).toString('ascii'), 'RIFF');
  assert.equal(wav.subarray(8, 12).toString('ascii'), 'WAVE');
  assert.equal(wav.readUInt32LE(24), 16000);
  assert.equal(wav.readUInt32LE(40), 3200);
  assert.equal(wav.length, 44 + 3200);
});

test('parseRollingMinutesJson and rollingMinutesCard dynamically apply renamed speakers', () => {
  const raw = '```json\n' + JSON.stringify({
    topic: '宋代海船展陈周会',
    brief: 'spk_A 与 spk_B 对齐了报价与布展排期。',
    decisions: [{ text: '周五前敲定最终展陈方案', speakerId: 'spk_A' }],
    actionItems: [{ text: '发出更新版客户报价单', owner: 'spk_A', due: '本周五', speakerId: 'spk_A' }],
    keyPoints: ['spk_B 负责核对灯光清单'],
  }) + '\n```';
  const parsed = parseRollingMinutesJson(raw, undefined, 4);
  assert.ok(parsed);
  assert.equal(parsed.topic, '宋代海船展陈周会');
  assert.equal(parsed.decisions.length, 1);
  assert.equal(parsed.actionItems.length, 1);

  const map: Record<string, string> = { spk_A: '小王', spk_B: '李经理' };
  const resolve = (s: string) => s.replace(/spk_A/g, map.spk_A).replace(/spk_B/g, map.spk_B);
  const card = rollingMinutesCard(parsed, resolve);
  const serialized = JSON.stringify(card);
  assert.ok(serialized.includes('小王'));
  assert.ok(serialized.includes('李经理'));
  assert.ok(!serialized.includes('spk_A'));
  assert.ok(!serialized.includes('spk_B'));

  const msgs = buildRollingMinutesMessages({ previous: parsed, newLines: ['[spk_A] 补充一条新待办'] });
  assert.equal(msgs.length, 2);
  assert.ok(String(msgs[1].content).includes('上一版实时纪要'));
});

test('meeting mode tracks speakers, instant raw preview, rolling minutes replace card, rename and merge', async () => {
  let llmCalls = 0;
  const h = harness({
    llm: (body) => {
      llmCalls++;
      const sys = String(body.messages?.[0]?.content ?? '');
      if (sys.includes('实时会议纪要增量整理助手')) {
        return llmText(JSON.stringify({
          topic: '项目报价周会',
          brief: 'spk_A 确认本周五发报价，spk_B 负责复核。',
          decisions: [{ text: '报价单采用标准三档结构', speakerId: 'spk_A' }],
          actionItems: [{ text: '发送正式报价给客户', owner: 'spk_A', due: '周五前', speakerId: 'spk_A' }],
          keyPoints: ['spk_B 周四前完成技术复核'],
        }));
      }
      return llmText('[[SILENT]]');
    },
  });
  const asr = new ControllableFakeAsr();
  (h.session as any).asr = asr;
  asr.on('utterance', (u: any) => (h.session as any).onUtterance(u));
  asr.on('control', (ev: any) => (h.session as any).onAsrControl(ev));

  h.send({ action: 'session.update', session: { meeting_mode: true, cards: true } });
  assert.ok(asr.controls.some(c => c.cmd === 'config' && c.mode === 'meeting'));

  // Speaker A speaks & emits a clean sample
  asr.saySpk({ key: '1', text: '报价单我周五前发给客户，采用标准三档结构。', speakerId: 'spk_A', speakerLabel: '说话人 A', audioMs: 2400 });
  asr.emitControl({
    event: 'speaker.sample',
    speaker_id: 'spk_A',
    speaker_label: '说话人 A',
    sample_rate: 16000,
    duration_ms: 2400,
    text: '报价单我周五前发给客户',
    pcm16_base64: Buffer.alloc(6400, 2).toString('base64'),
  });
  asr.saySpk({ key: '2', text: '好的，我周四前先把技术参数复核一遍。', speakerId: 'spk_B', speakerLabel: '说话人 B', audioMs: 2200 });
  await sleep(60);

  const doneEvents = h.events.filter(e => e.action === 'input.transcript.done');
  assert.equal(doneEvents.length, 2);
  assert.equal(doneEvents[0].data.speaker_id, 'spk_A');
  assert.equal(doneEvents[0].data.speaker_label, '说话人 A');
  assert.equal(doneEvents[1].data.speaker_id, 'spk_B');

  const spkEvent = [...h.events].reverse().find(e => e.action === 'meeting.speakers.updated');
  assert.ok(spkEvent);
  const spkA = spkEvent.data.speakers.find((s: any) => s.id === 'spk_A');
  assert.equal(spkA.preview_kind, 'raw');
  assert.ok(typeof spkA.preview_wav_b64 === 'string' && spkA.preview_wav_b64.length > 50);

  // Manual trigger rolling summary
  h.send({ action: 'meeting.summarize' });
  await sleep(80);
  const cardsBeforeRename = h.events.filter(e => e.action === 'response.card' && e.data.card_id === 'live-meeting-minutes');
  assert.equal(cardsBeforeRename.length, 1);
  assert.equal(cardsBeforeRename[0].data.replace, true);
  assert.ok(JSON.stringify(cardsBeforeRename[0].data.card).includes('说话人 A'));

  // Rename Speaker A -> 小王: MUST refresh card immediately WITHOUT an extra LLM call!
  const callsBeforeRename = llmCalls;
  h.send({ action: 'meeting.speaker.rename', speaker_id: 'spk_A', name: '小王' });
  assert.equal(llmCalls, callsBeforeRename);
  const cardsAfterRename = h.events.filter(e => e.action === 'response.card' && e.data.card_id === 'live-meeting-minutes');
  assert.equal(cardsAfterRename.length, 2);
  assert.ok(JSON.stringify(cardsAfterRename[1].data.card).includes('小王'));

  // Rename Speaker A a SECOND time (小王 -> 王总): zero stale "小王" left on the card!
  h.send({ action: 'meeting.speaker.rename', speaker_id: 'spk_A', name: '王总' });
  const cardsAfterSecondRename = h.events.filter(e => e.action === 'response.card' && e.data.card_id === 'live-meeting-minutes');
  assert.equal(cardsAfterSecondRename.length, 3);
  const secondCardJson = JSON.stringify(cardsAfterSecondRename[2].data.card);
  assert.ok(secondCardJson.includes('王总'));
  assert.ok(!secondCardJson.includes('小王'));

  // Merge Speaker B into Speaker A: emits aliases for transcript DOM rewrite & card has ZERO raw spk_B!
  h.send({ action: 'meeting.speaker.merge', from_id: 'spk_B', to_id: 'spk_A' });
  assert.ok(asr.controls.some(c => c.cmd === 'merge_speakers' && c.from_id === 'spk_B' && c.to_id === 'spk_A'));
  const latestSpk = [...h.events].reverse().find(e => e.action === 'meeting.speakers.updated');
  assert.equal(latestSpk.data.speakers.length, 1);
  assert.equal(latestSpk.data.speakers[0].id, 'spk_A');
  assert.equal(latestSpk.data.speakers[0].utterance_count, 2);
  assert.equal(latestSpk.data.aliases?.spk_B, 'spk_A');
  const cardsAfterMerge = h.events.filter(e => e.action === 'response.card' && e.data.card_id === 'live-meeting-minutes');
  assert.equal(cardsAfterMerge.length, 4);
  const mergedCardJson = JSON.stringify(cardsAfterMerge[3].data.card);
  assert.ok(!mergedCardJson.includes('spk_B'));
  assert.ok(!mergedCardJson.includes('说话人 B'));
  assert.ok(mergedCardJson.includes('王总'));

  // Trigger another rolling summary AFTER renaming: verify LLM prompt only receives stable IDs, NEVER custom names!
  h.send({ action: 'meeting.summarize' });
  await sleep(80);
  const rollingReq = [...h.requests].reverse().find(r => String(r.messages?.[0]?.content ?? '').includes('实时会议纪要增量整理助手'));
  assert.ok(rollingReq);
  const promptText = JSON.stringify(rollingReq.messages);
  assert.ok(promptText.includes('spk_A'));
  assert.ok(!promptText.includes('王总'));
  assert.ok(!promptText.includes('小王'));

  h.session.close();
});

test('single-user speaker_lock lights up on primary_speaker.ready and filters bystanders safely', async () => {
  let llmReplies = 0;
  const h = harness({
    llm: () => {
      llmReplies++;
      return llmText('收到啦，我继续给你讲。');
    },
  });
  const asr = new ControllableFakeAsr();
  (h.session as any).asr = asr;
  asr.on('utterance', (u: any) => (h.session as any).onUtterance(u));
  asr.on('control', (ev: any) => (h.session as any).onAsrControl(ev));

  h.send({ action: 'session.update', session: { persona: { name: 'Vivic' }, speaker_lock: false } });
  // Background primary speaker enrollment completes
  asr.emitControl({ event: 'primary_speaker.progress', collected_ms: 1600, target_ms: 3000 });
  asr.emitControl({ event: 'primary_speaker.ready', collected_ms: 3200, samples: 2 });
  assert.ok(h.events.some(e => e.action === 'speaker_lock.progress' && e.data.collected_ms === 1600));
  assert.ok(h.events.some(e => e.action === 'speaker_lock.ready'));

  // Enable "只听我说"
  h.send({ action: 'session.update', session: { speaker_lock: true } });
  assert.ok(asr.controls.some(c => c.cmd === 'config' && c.mode === 'single' && c.speaker_lock === true));

  // 1) Bystander long utterance (even starting with generic "你好") -> ignored as bystander_voiceprint, NO LLM call!
  asr.saySpk({ key: '1', text: '你好，旁边那个人在聊晚饭吃什么呀', isPrimary: false, speakerSim: 0.18, audioMs: 1900 });
  await sleep(50);
  assert.equal(llmReplies, 0);
  const ignored = h.events.find(e => e.action === 'input.transcript.ignored' && e.data.reason === 'bystander_voiceprint');
  assert.ok(ignored);
  assert.equal(ignored.data.speaker_sim, 0.18);

  // 2) Short phrase (< 0.75s) without speakerSim -> passes safely to avoid false rejection
  asr.saySpk({ key: '2', text: '继续讲吧', isPrimary: false, audioMs: 550 });
  await sleep(60);
  assert.equal(llmReplies, 1);

  // 3) Explicit wake word escape hatch -> passes even if isPrimary=false and long
  asr.saySpk({ key: '3', text: 'Vivic 你好，现在轮到我问个问题了', isPrimary: false, speakerSim: 0.21, audioMs: 2100 });
  await sleep(60);
  assert.equal(llmReplies, 2);

  // 4) Primary speaker utterance -> passes normally
  asr.saySpk({ key: '4', text: '这艘宋代海船当时运了哪些香料呢', isPrimary: true, speakerSim: 0.78, audioMs: 2000 });
  await sleep(60);
  assert.equal(llmReplies, 3);

  // 5) TV/bystander partial during an active response MUST NOT interrupt Vivic!
  asr.saySpk({ key: '5', text: '这艘船有什么特点', isPrimary: true, speakerSim: 0.76, audioMs: 1600 });
  await sleep(15);
  const interruptsBefore = h.events.filter(e => e.action === 'response.interrupted').length;
  asr.saySpk({ key: '6', definite: false, text: '上午演播室的监控录像', isPrimary: false, speakerSim: 0.12, audioMs: 1200 });
  asr.saySpk({ key: '6', definite: true, text: '上午演播室的监控录像显示现场', isPrimary: false, speakerSim: 0.12, audioMs: 1800 });
  await sleep(80);
  const interruptsAfter = h.events.filter(e => e.action === 'response.interrupted').length;
  assert.equal(interruptsAfter, interruptsBefore, 'TV bystander partial/final must NOT interrupt active reply');
  assert.equal(llmReplies, 4);

  h.session.close();
});

test('localOnly mode keeps compact system prompt and never injects UI voice subtitles (prevents voice-label parroting)', async () => {
  const h = harness(
    { llm: () => llmText('这艘海船复原长约三十四米。') },
    {
      env: {
        LIVE_LLM_PROFILE: 'openai-compatible',
        LIVE_LLM_BASE_URL: 'http://127.0.0.1:30000/v1',
        LIVE_ASR_PROVIDER: 'local',
        LOCAL_ASR_URL: 'ws://127.0.0.1:6016',
        LIVE_TTS_PROVIDER: 'local',
        LOCAL_TTS_URL: 'http://127.0.0.1:6017',
        LIVE_SEARCH_PROVIDER: 'off',
      },
      attach: { action: 'attach_session', local_only: true },
    },
  );
  h.send({ action: 'session.update', session: { persona: { name: 'Vivic' }, instructions: '泉州湾宋代海船。', cards: true } });
  h.send({ action: 'input.text', text: '这艘船有多大？' });
  await sleep(80);
  const req = h.requests.at(-1);
  assert.ok(req && Array.isArray(req.messages));
  assert.equal(req.messages[0].role, 'system');
  assert.ok(String(req.messages[0].content).length < 600, 'localOnly system prompt must stay lean for fast prefill');
  const allText = req.messages.map((m: any) => String(m.content ?? '')).join('\n');
  assert.ok(!allText.includes('清透女声'), 'UI voice menu subtitles must never leak into LLM prompt');
  assert.ok(!allText.includes('温厚男声'), 'UI voice menu subtitles must never leak into LLM prompt');
  h.session.close();
});
