/**
 * Zero-LLM full-utterance fast control classifier & speculative transcript matcher.
 *
 * Design rules (informed by Rikinshah787/open-skydive, Freefall, and Valen-Team):
 *  - Full-utterance exact matching only (unlike turn.ts prefix STOP for playback barge-in),
 *    so task sentences like "取消下午三点的会" or "停止计时器" always go to the LLM.
 *  - Inner clause punctuation and task connectors always route to the LLM.
 *  - Hard safety redline: NEVER classifies approval/confirmation words ("确认/发吧/yes/send it")
 *    as an action approval — irreversible actions always require physical human confirmation.
 */
import { normalize } from './turn.ts';

export type FastControlMode = 'off' | 'standard' | 'all';

export type FastControlIntent =
  | 'volume_up'
  | 'volume_down'
  | 'speed_up'
  | 'speed_down'
  | 'speed_reset'
  | 'pause_output'
  | 'resume_output'
  | 'cancel_task'
  | 'farewell';

export interface FastControlState {
  speaking: boolean;
  /** True when the assistant was speaking within the last few seconds (prevents "暂停一下" from talking back). */
  recentlySpoke?: boolean;
  paused: boolean;
  runningDelegations: number;
  autoEndCall: boolean;
  personaNames?: readonly string[];
}

// Task connectors disqualify a fast control match even when clauses are comma-separated.
const TASK_CONNECTOR_RE = /(?:然后|接着|再帮我|再给我|顺便|并且|而且|如果|但是|不过|还有|以及|\band\b|\bthen\b|\bwith\b|\bbut\b|\bif\b|\bfor\b)/iu;
const CLAUSE_SPLIT_RE = /[，,；;、\n]+/u;

const LEAD_FILLER_ZH = /^(?:嗯+|呃+|额+|啊+|哦+|好(?:的|嘞)?|行|请|麻烦|帮我|帮忙|给我|请你|麻烦你|你|能不能|能|可以|再|稍微|略微|把)\s*/u;
const TRAIL_FILLER_ZH = /\s*(?:吧|呀|啊|哦|嘛|呢|哈|啦|呗|儿|一下|一会|一会儿|一点儿|点儿|一点|一些|些|谢谢|好了|好吗|行吗)$/u;
const LEAD_FILLER_EN = /^(?:hey|ok|okay|please|um|uh|well|just|can you|could you)\s+/i;
const TRAIL_FILLER_EN = /\s+(?:please|thanks|thank you|now)$/i;

const VOLUME_UP = new Set([
  '大声', '大声点', '大声一点', '大声点儿', '大声一点儿', '大点声', '大一点声',
  '声音大', '声音大点', '声音大一点', '声音大点儿', '声音大一点儿', '声音调大', '声音调高', '声音再大点', '声音再大一点',
  '声音太小', '声音太小了', '音量太小', '音量太小了', '听不清',
  '调大音量', '调高音量', '音量调大', '音量调高', '音量大点', '音量大一点', '音量再大点', '音量再大一点',
  '放大声音', '响一点', '说话大声', '说话大声点', '说话大声一点', '说大声点', '说大声一点', '讲大声点', '讲大声一点',
  'louder', 'volume up', 'turn it up', 'speak louder', 'turn up the volume',
]);

const VOLUME_DOWN = new Set([
  '小声', '小声点', '小声一点', '小声点儿', '小声一点儿', '小点声', '小一点声',
  '声音小', '声音小点', '声音小一点', '声音小点儿', '声音小一点儿', '声音调小', '声音调低', '声音再小点', '声音再小一点',
  '声音太大', '声音太大了', '音量太大', '音量太大了', '太吵', '太吵了',
  '调小音量', '调低音量', '音量调小', '音量调低', '音量小点', '音量小一点', '音量再小点', '音量再小一点',
  '轻一点', '轻点', '轻点说', '说话小声', '说话小声点', '说话小声一点', '说小声点', '说小声一点', '讲小声点', '讲小声一点',
  'quieter', 'softer', 'volume down', 'turn it down', 'speak softer', 'turn down the volume',
]);

const SPEED_UP = new Set([
  '快点', '快一点', '快点儿', '快一点儿', '再快', '加快', '加速',
  '说快', '说快点', '说快一点', '说快点儿', '说快一点儿',
  '说话快', '说话快点', '说话快一点', '讲快点', '讲快一点', '讲快点儿', '讲快一点儿',
  '快点说', '快一点说', '快点讲', '快一点讲',
  '太慢', '太慢了', '语速太慢', '语速太慢了', '说太慢', '说太慢了', '讲太慢', '讲太慢了', '说话太慢', '说话太慢了',
  '语速快', '语速快点', '语速快一点', '语速再快点', '语速再快一点', '调快语速', '语速调快', '加快语速', '语速加快',
  'faster', 'speak faster', 'speed up', 'talk faster',
]);

const SPEED_DOWN = new Set([
  '慢点', '慢一点', '慢点儿', '慢一点儿', '放慢', '减速',
  '说慢', '说慢点', '说慢一点', '说慢点儿', '说慢一点儿',
  '说话慢', '说话慢点', '说话慢一点', '讲慢点', '讲慢一点', '讲慢点儿', '讲慢一点儿',
  '慢点说', '慢一点说', '慢点讲', '慢一点讲',
  '太快', '太快了', '语速太快', '语速太快了', '说太快', '说太快了', '讲太快', '讲太快了', '说话太快', '说话太快了',
  '语速慢', '语速慢点', '语速慢一点', '语速再慢点', '语速再慢一点', '调慢语速', '语速调慢', '放慢语速', '语速放慢',
  'slower', 'speak slower', 'slow down', 'talk slower',
]);

const SPEED_RESET = new Set([
  '正常语速', '恢复语速', '恢复正常语速', '语速正常', '语速恢复', '语速恢复正常',
  'normal speed', 'reset speed', 'default speed',
]);

const PAUSE_OUTPUT = new Set([
  '暂停', '暂停下', '暂停一下', '暂停一会', '暂停一会儿', '先暂停', '先暂停下', '先暂停一下', '暂停播放',
  '别说了', '别念了', '先别说了', '先别念了', '闭嘴', '安静', '先停一下',
  'pause', 'pause playback', 'be quiet', 'shut up',
]);

const RESUME_OUTPUT = new Set([
  '继续', '继续说', '继续讲', '接着说', '接着讲', '往下说', '往下讲', '继续往下说', '继续往下讲', '恢复播放', '继续播放', '可以继续了',
  'resume', 'continue', 'go on', 'keep going', 'carry on',
]);

const CANCEL_TASK = new Set([
  '取消任务', '取消这个任务', '取消后台任务', '别查了', '不用查了', '不用办了', '取消刚才的任务', '停止任务',
  'cancel task', 'cancel the task', 'stop task', 'stop the task', 'abort task',
]);

const FAREWELL = new Set([
  '拜拜', '再见', '再见啦', '拜拜啦', '先聊到这', '聊到这', '挂了吧', '挂断吧', '结束通话', '先挂了',
  'bye', 'goodbye', 'bye bye', 'see you', 'hang up', 'end call',
]);

// Trailing particles that frequently appear or disappear between streaming ASR partial & final.
const TRAILING_PARTICLE_RE = /(?:[啊呀呢哦啦哈吧]+|(?:uh|um|please|ok|okay))$/iu;

function stripLeadingPersona(raw: string, personaNames: readonly string[] = []): string {
  const lower = raw.toLowerCase();
  for (const name of personaNames) {
    const clean = name.trim().toLowerCase();
    if (!clean) continue;
    if (lower.startsWith(clean) && raw.length > clean.length) {
      const rest = raw.slice(clean.length).replace(/^[\s,，:：]+/u, '');
      if (rest) return rest;
    }
  }
  return raw;
}

function stripOuter(raw: string, personaNames: readonly string[] = []): string {
  // Trim outer punctuation only; inner punctuation was already rejected before calling this.
  let s = raw.trim().replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, '').toLowerCase();
  if (!s) return '';
  // Collapse whitespace and deduplicate consecutive identical space-separated words ("pause pause" -> "pause").
  const words = s.split(/\s+/).filter(Boolean);
  const dedup: string[] = [];
  for (const w of words) if (dedup.at(-1) !== w) dedup.push(w);
  s = dedup.join(' ');

  // Strip optional leading persona callout ("小V 大声点" -> "大声点").
  for (const name of personaNames) {
    const clean = name.trim().toLowerCase();
    if (!clean) continue;
    if (s.startsWith(clean) && s.length > clean.length) {
      s = s.slice(clean.length).replace(/^[\s,，]+/, '');
    }
  }

  // Strip up to 4 outer polite fillers without emptying a known command.
  const isKnown = (v: string) =>
    VOLUME_UP.has(v) || VOLUME_DOWN.has(v) || SPEED_UP.has(v) || SPEED_DOWN.has(v) || SPEED_RESET.has(v)
    || PAUSE_OUTPUT.has(v) || RESUME_OUTPUT.has(v) || CANCEL_TASK.has(v) || FAREWELL.has(v);

  const stripFillers = (input: string): string => {
    let cur = input;
    for (let i = 0; i < 4; i++) {
      if (isKnown(cur)) break;
      const next = cur
        .replace(LEAD_FILLER_ZH, '')
        .replace(LEAD_FILLER_EN, '')
        .trim();
      if (!next || next === cur) break;
      cur = next;
    }
    for (let i = 0; i < 3; i++) {
      if (isKnown(cur)) break;
      const next = cur
        .replace(TRAIL_FILLER_ZH, '')
        .replace(TRAIL_FILLER_EN, '')
        .trim();
      if (!next || next === cur) break;
      cur = next;
    }
    return cur;
  };

  // Collapse exact 2x/3x/4x unpunctuated repeats BEFORE stripping fillers
  // (e.g. "再快一点再快一点" -> "再快一点" -> "快一点", "快点快点快点" -> "快点").
  if (!isKnown(s)) {
    for (const k of [2, 3, 4]) {
      if (s.length >= 2 * k && s.length % k === 0) {
        const part = s.slice(0, s.length / k);
        if (part.repeat(k) === s) {
          const reduced = stripFillers(part);
          if (isKnown(reduced)) return reduced;
        }
      }
    }
  }

  s = stripFillers(s);
  // Collapse exact CJK single-word repeat after filler strip ("麻烦暂停暂停" -> "暂停").
  if (!isKnown(s)) {
    for (const k of [2, 3]) {
      if (s.length >= 2 * k && s.length % k === 0) {
        const part = s.slice(0, s.length / k);
        if (part.repeat(k) === s && isKnown(part)) return part;
      }
    }
  }
  return s;
}

function classifySingleClause(
  clause: string,
  state: FastControlState,
  mode: FastControlMode,
): FastControlIntent | null {
  const trimmed = clause.trim().replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, '');
  if (!trimmed) return null;
  const normLen = [...normalize(trimmed)].length;
  const hasCjk = /[\p{Script=Han}]/u.test(trimmed);
  if (normLen === 0 || normLen > (hasCjk ? 16 : 40)) return null;
  if (trimmed.split(/\s+/).length > (hasCjk ? 5 : 7)) return null;

  const cleaned = stripOuter(trimmed, state.personaNames);
  if (!cleaned) return null;

  if (VOLUME_UP.has(cleaned)) return 'volume_up';
  if (VOLUME_DOWN.has(cleaned)) return 'volume_down';
  if (SPEED_UP.has(cleaned)) return 'speed_up';
  if (SPEED_DOWN.has(cleaned)) return 'speed_down';
  if (SPEED_RESET.has(cleaned)) return 'speed_reset';

  if ((state.speaking || state.recentlySpoke) && PAUSE_OUTPUT.has(cleaned)) return 'pause_output';
  if (state.paused && RESUME_OUTPUT.has(cleaned)) return 'resume_output';
  if (state.runningDelegations === 1 && CANCEL_TASK.has(cleaned)) return 'cancel_task';
  if (mode === 'all' && state.autoEndCall && state.runningDelegations === 0 && FAREWELL.has(cleaned)) {
    return 'farewell';
  }
  return null;
}

const STANDALONE_LEAD_CLAUSE_RE = /^(?:嗯+|呃+|额+|啊+|哦+|好(?:的|嘞)?|行|请|麻烦|麻烦你|hey|ok|okay|please|um|uh|well)$/iu;

function dropLeadingFillerClause(clauses: string[]): string[] {
  if (clauses.length >= 2 && STANDALONE_LEAD_CLAUSE_RE.test(clauses[0].trim())) {
    return clauses.slice(1);
  }
  return clauses;
}

/**
 * Classifies a completed user utterance as a deterministic, zero-LLM control command.
 * Supports repeated same-intent clauses separated by commas (e.g. "再快一点，再快一点"),
 * while returning null for any task-like, mixed-intent, or non-control utterance.
 */
export function classifyFastControl(
  text: string,
  state: FastControlState,
  mode: FastControlMode = 'standard',
): FastControlIntent | null {
  if (mode === 'off') return null;
  const trimmed = text.trim();
  if (!trimmed) return null;
  // Strip optional leading persona callout ("小V，大声点" -> "大声点") BEFORE clause splitting,
  // while still rejecting multi-clause follow-ups ("小V，大声点，然后查天气").
  const withoutEdgePunct = stripLeadingPersona(
    trimmed.replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, ''),
    state.personaNames,
  );
  if (!withoutEdgePunct || TASK_CONNECTOR_RE.test(withoutEdgePunct)) return null;

  const rawClauses = withoutEdgePunct.split(CLAUSE_SPLIT_RE).map(c => c.trim()).filter(Boolean);
  const clauses = dropLeadingFillerClause(rawClauses);
  if (!clauses.length || clauses.length > 4) return null;

  let matched: FastControlIntent | null = null;
  for (const clause of clauses) {
    const intent = classifySingleClause(clause, state, mode);
    if (!intent) return null;
    if (matched === null) matched = intent;
    else if (matched !== intent) return null;
  }
  return matched;
}

type StreamHoldIntent = 'pause_output' | 'volume_up' | 'volume_down' | 'speed_up' | 'speed_down' | 'speed_reset';

const STREAM_HOLD_SETS: readonly (readonly [StreamHoldIntent, ReadonlySet<string>])[] = [
  ['pause_output', PAUSE_OUTPUT],
  ['volume_up', VOLUME_UP],
  ['volume_down', VOLUME_DOWN],
  ['speed_up', SPEED_UP],
  ['speed_down', SPEED_DOWN],
  ['speed_reset', SPEED_RESET],
];

function stripPrefixClause(raw: string, personaNames: readonly string[]): string {
  let s = stripLeadingPersona(raw.trim().replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, ''), personaNames)
    .toLowerCase()
    .replace(/\s+/g, ' ');
  for (let i = 0; i < 4; i++) {
    const next = s.replace(LEAD_FILLER_ZH, '').replace(LEAD_FILLER_EN, '').trim();
    if (!next || next === s) break;
    s = next;
  }
  return s;
}

function matchHoldClauseExact(raw: string, personaNames: readonly string[]): StreamHoldIntent | null {
  const cleaned = stripOuter(raw, personaNames);
  if (!cleaned) return null;
  for (const [intent, set] of STREAM_HOLD_SETS) {
    if (set.has(cleaned)) return intent;
  }
  return null;
}

function matchHoldClausePrefix(raw: string, personaNames: readonly string[], restrictTo?: StreamHoldIntent): boolean {
  const cleanedRaw = stripLeadingPersona(raw.trim().replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, ''), personaNames).toLowerCase();
  const s = stripPrefixClause(raw, personaNames);
  // After locking a prior clause (e.g. "再快一点，再"), a bare leading filler like "再" is still on-track.
  if (!s) return Boolean(restrictTo && cleanedRaw && cleanedRaw.length <= 4);
  if (s.length > 16) return false;
  for (const [intent, set] of STREAM_HOLD_SETS) {
    if (restrictTo && intent !== restrictTo) continue;
    for (const phrase of set) {
      if (phrase.startsWith(s)) return true;
    }
  }
  return false;
}

/**
 * True while a streaming ASR partial is still a valid prefix of a pause/volume/speed fast control
 * (including repeated comma-separated clauses like "再快一点，再快" or "大声点，大声一"),
 * so the session holds playback softly instead of prematurely destroying the active run.
 */
export function isFastControlPrefix(text: string, personaNames: readonly string[] = []): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  const withoutEdgePunct = stripLeadingPersona(
    trimmed.replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, ''),
    personaNames,
  );
  if (!withoutEdgePunct || TASK_CONNECTOR_RE.test(withoutEdgePunct)) return false;

  const rawClauses = withoutEdgePunct.split(CLAUSE_SPLIT_RE).map(c => c.trim()).filter(Boolean);
  const clauses = dropLeadingFillerClause(rawClauses);
  if (!clauses.length || clauses.length > 4) return false;
  if (clauses.length === 1) {
    if (matchHoldClausePrefix(clauses[0], personaNames)) return true;
    // Handle unpunctuated repeated prefixes like "再快一点再快" -> prefix "再快一点" + tail "再快".
    const single = clauses[0];
    for (let split = 2; split < single.length; split++) {
      const head = single.slice(0, split);
      const tail = single.slice(split);
      const headIntent = matchHoldClauseExact(head, personaNames);
      if (headIntent && (matchHoldClauseExact(tail, personaNames) === headIntent || matchHoldClausePrefix(tail, personaNames, headIntent))) {
        return true;
      }
    }
    return false;
  }
  let lockedIntent: StreamHoldIntent | null = null;
  for (let i = 0; i < clauses.length - 1; i++) {
    const intent = matchHoldClauseExact(clauses[i], personaNames);
    if (!intent) return false;
    if (lockedIntent === null) lockedIntent = intent;
    else if (lockedIntent !== intent) return false;
  }
  const last = clauses[clauses.length - 1];
  return matchHoldClauseExact(last, personaNames) === lockedIntent
    || matchHoldClausePrefix(last, personaNames, lockedIntent!);
}

/**
 * Checks whether an ASR final transcript is close enough to the speculative partial
 * to promote a gated speculative response without losing user intent.
 * Allows exact normalized equality or minor trailing modal particle additions/drops.
 */
export function isSpeculativeMatch(basisNorm: string, finalText: string): boolean {
  const finalNorm = normalize(finalText);
  if (!basisNorm || !finalNorm) return false;
  if (basisNorm === finalNorm) return true;
  const stripTail = (s: string) => s.replace(TRAILING_PARTICLE_RE, '');
  const a = stripTail(basisNorm);
  const b = stripTail(finalNorm);
  return a.length >= 2 && a === b;
}
