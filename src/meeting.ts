// Keep prompts bounded even for one long utterance, quotes, or non-BMP text.
import type { ChatMessage } from './providers/llm.ts';
import { readCard } from './tools/card.ts';

const extract = '从本批会议记录提取关键决议和每条待办，保留原文中的负责人、任务、期限、更正及对纪要的要求。一项一行，省略闲谈；没有事项只写“无”。';
const merge = '合并本批会议要点，去重压缩，保留每项决议、负责人、待办、期限及先后更正。一项一行。';
const messages = (instruction: string, content: string): ChatMessage[] =>
  [{ role: 'system', content: instruction }, { role: 'user', content }];

function chunks(text: string, instruction: string, budget: number) {
  const capacity = budget - JSON.stringify(messages(instruction, '')).length;
  if (capacity < 6) throw new Error('会议指令超出输入字符预算');
  const result: string[] = [];
  let start = 0, end = 0, size = 0, boundary = 0;
  while (end < text.length) {
    const ch = String.fromCodePoint(text.codePointAt(end)!);
    const cost = JSON.stringify(ch).length - 2;
    if (size + cost > capacity) {
      const cut = boundary > start ? boundary : end;
      result.push(text.slice(start, cut));
      start = end = cut;
      size = 0;
      continue;
    }
    end += ch.length;
    size += cost;
    if (ch === '\n' || '。！？'.includes(ch)) boundary = end;
  }
  if (start < end) result.push(text.slice(start));
  return result;
}

export async function meetingSummaryMessages(transcript: string, instruction: string, budget: number,
    summarize: (batch: ChatMessage[]) => Promise<string>, cache?: Map<string, string>, request = ''): Promise<ChatMessage[]> {
  const final = (notes: string) => messages(instruction, request ? notes + '\n本轮请求：' + request : notes);
  let notes = transcript, prompt = extract;
  while (JSON.stringify(final(notes)).length > budget) {
    const reduced: string[] = [];
    const batches = chunks(notes, prompt, budget);
    for (const [index, part] of batches.entries()) {
      // Full transcript chunks recur as the meeting grows. The open tail still changes.
      const key = cache && index < batches.length - 1 ? prompt + '\n' + part : undefined;
      const summary = (key && cache?.get(key)) || (await summarize(messages(prompt, part))).trim();
      if (!summary || summary === '[[SILENT]]') throw new Error('模型未返回会议要点');
      if (key) cache!.set(key, summary);
      if (!/^无[。.]?$/.test(summary)) reduced.push(summary);
    }
    const next = reduced.join('\n');
    // A model that echoes its input must not cause unbounded billable retries.
    if (JSON.stringify(next).length >= JSON.stringify(notes).length) throw new Error('会议要点未能压缩到字符预算内');
    notes = next;
    prompt = merge;
  }
  return final(notes);
}

// List titles are limited to 40 UTF-16 units. Use text blocks for longer rows so
// a deadline or assignee at the end of a decision is never clipped by readCard.
export function* minutesCards(rows: string[]) {
  const title = '会议总结';
  for (let i = 0; i < rows.length;) {
    if (rows[i].length <= 40) {
      const items = [];
      while (i < rows.length && rows[i].length <= 40 && items.length < 12) items.push({ title: rows[i++] });
      yield readCard({ title, blocks: [{ type: 'list', items }] });
    } else {
      let line = rows[i++];
      while (line) {
        const text = line.length <= 300 ? line : line.slice(0, 300).replace(/[\uD800-\uDBFF]$/u, '');
        line = line.slice(text.length);
        if (text.trim()) yield readCard({ title, blocks: [{ type: 'text', text }] });
      }
    }
  }
}

export interface RollingMinutesState {
  topic: string;
  brief: string;
  decisions: Array<{ text: string; speakerId?: string }>;
  actionItems: Array<{ text: string; owner?: string; due?: string; speakerId?: string }>;
  keyPoints: string[];
  updatedAt: number;
  segmentCount: number;
}

const ROLLING_SYSTEM_PROMPT = [
  '你是飞书妙记风格的实时会议纪要增量整理助手。请根据上一版实时纪要和最新发言，输出更新后的结构化会议纪要。',
  '要求：',
  '1. 只输出严格合法的 JSON 对象，不要输出 Markdown 代码块、注释或任何额外文字。',
  '2. 忠实于原话，绝不编造未提到的事实、人名、日期或待办；保留上一版已有有效结论和待办，只追加或根据后续原话修订。',
  '3. 若发言行带有发言人标识（如 spk_A、说话人 A 或具体姓名），在提炼决议和待办负责人（owner）时忠实沿用该标识，不要编造未出现的姓名。',
  '4. 如果内容还较少，没有明确结论或待办，对应数组返回空数组 []，绝不填“待确认以上要点”之类的废话。',
  '5. JSON 格式：',
  '{"topic":"6到20字中文主题","brief":"1到2句核心摘要（不超过100字）","decisions":[{"text":"明确拍板的结论","speakerId":"可选如spk_A"}],"actionItems":[{"text":"具体待办","owner":"负责人或发言人标签，没说留空","due":"期限，没说留空","speakerId":"可选"}],"keyPoints":["精炼讨论要点，最多6条"]}',
].join('\n');

export function buildRollingMinutesMessages(params: {
  previous?: RollingMinutesState;
  newLines: string[];
  speakerMapNote?: string;
}): ChatMessage[] {
  const parts: string[] = [];
  if (params.speakerMapNote) parts.push(`当前发言人列表：${params.speakerMapNote}`);
  if (params.previous) {
    parts.push('上一版实时纪要：\n' + JSON.stringify({
      topic: params.previous.topic,
      brief: params.previous.brief,
      decisions: params.previous.decisions,
      actionItems: params.previous.actionItems,
      keyPoints: params.previous.keyPoints,
    }));
  }
  parts.push('新增会议发言：\n' + params.newLines.join('\n'));
  return [
    { role: 'system', content: ROLLING_SYSTEM_PROMPT },
    { role: 'user', content: parts.join('\n\n') },
  ];
}

function cleanLine(value: unknown, max: number): string {
  if (typeof value !== 'string') return '';
  const cleaned = value.replace(/[\r\n\t]+/g, ' ').trim();
  if (!cleaned) return '';
  return cleaned.length > max ? cleaned.slice(0, max - 1) + '…' : cleaned;
}

export function parseRollingMinutesJson(
  raw: string,
  previous?: RollingMinutesState,
  segmentCount = 0,
): RollingMinutesState | null {
  const stripped = String(raw || '')
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const start = stripped.indexOf('{');
  const end = stripped.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  let obj: any;
  try {
    obj = JSON.parse(stripped.slice(start, end + 1));
  } catch {
    return null;
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;

  const topic = cleanLine(obj.topic, 32) || previous?.topic || '实时会议纪要';
  const brief = cleanLine(obj.brief, 180) || previous?.brief || '';
  const decisions: RollingMinutesState['decisions'] = [];
  if (Array.isArray(obj.decisions)) {
    for (const item of obj.decisions) {
      if (decisions.length >= 8) break;
      const text = typeof item === 'string' ? cleanLine(item, 140) : cleanLine(item?.text, 140);
      if (!text) continue;
      const speakerId = typeof item?.speakerId === 'string' ? cleanLine(item.speakerId, 24) : undefined;
      decisions.push(speakerId ? { text, speakerId } : { text });
    }
  }
  const actionItems: RollingMinutesState['actionItems'] = [];
  if (Array.isArray(obj.actionItems)) {
    for (const item of obj.actionItems) {
      if (actionItems.length >= 10) break;
      const text = typeof item === 'string' ? cleanLine(item, 140) : cleanLine(item?.text, 140);
      if (!text) continue;
      const owner = typeof item?.owner === 'string' ? cleanLine(item.owner, 32) : '';
      const due = typeof item?.due === 'string' ? cleanLine(item.due, 32) : '';
      const speakerId = typeof item?.speakerId === 'string' ? cleanLine(item.speakerId, 24) : undefined;
      actionItems.push({
        text,
        ...(owner ? { owner } : {}),
        ...(due ? { due } : {}),
        ...(speakerId ? { speakerId } : {}),
      });
    }
  }
  const keyPoints: string[] = [];
  if (Array.isArray(obj.keyPoints)) {
    for (const item of obj.keyPoints) {
      if (keyPoints.length >= 6) break;
      const text = cleanLine(item, 120);
      if (text) keyPoints.push(text);
    }
  }
  if (!brief && !decisions.length && !actionItems.length && !keyPoints.length) return null;
  return {
    topic,
    brief,
    decisions,
    actionItems,
    keyPoints,
    updatedAt: Date.now(),
    segmentCount,
  };
}

function splitTitleAndDetail(text: string): { title: string; lines?: string[] } {
  if (text.length <= 38) return { title: text };
  return { title: text.slice(0, 37) + '…', lines: [text] };
}

export function rollingMinutesCard(
  state: RollingMinutesState,
  resolveSpeaker: (idOrText: string) => string,
) {
  const blocks: Array<Record<string, unknown>> = [];
  if (state.brief) {
    blocks.push({ type: 'text', title: '实时摘要', text: resolveSpeaker(state.brief) });
  }
  if (state.decisions.length) {
    blocks.push({
      type: 'list',
      title: '已定结论',
      items: state.decisions.slice(0, 8).map(d => {
        const resolved = resolveSpeaker(d.text);
        const spk = d.speakerId ? resolveSpeaker(d.speakerId) : '';
        const { title, lines } = splitTitleAndDetail(resolved);
        return {
          title,
          ...(spk && !resolved.includes(spk) ? { tag: spk } : {}),
          ...(lines ? { lines } : {}),
        };
      }),
    });
  }
  if (state.actionItems.length) {
    blocks.push({
      type: 'list',
      title: '待办事项',
      items: state.actionItems.slice(0, 10).map(a => {
        const resolved = resolveSpeaker(a.text);
        const ownerRaw = a.owner || a.speakerId || '';
        const owner = ownerRaw ? resolveSpeaker(ownerRaw) : '';
        const due = a.due ? resolveSpeaker(a.due) : '';
        const { title, lines } = splitTitleAndDetail(resolved);
        const meta = [owner ? `负责：${owner}` : '', due ? `期限：${due}` : ''].filter(Boolean).join(' · ');
        const allLines = [...(lines ?? []), ...(meta ? [meta] : [])];
        return {
          title,
          done: false,
          ...(allLines.length ? { lines: allLines } : {}),
        };
      }),
    });
  }
  if (state.keyPoints.length && blocks.length < 4) {
    blocks.push({
      type: 'list',
      title: '讨论要点',
      items: state.keyPoints.slice(0, 6).map(p => splitTitleAndDetail(resolveSpeaker(p))),
    });
  }
  if (!blocks.length) {
    blocks.push({ type: 'text', text: '正在持续记录会议讨论，稍后自动补充要点。' });
  }
  return readCard({
    title: resolveSpeaker(state.topic || '实时会议纪要').slice(0, 38),
    blocks: blocks.slice(0, 4),
  });
}
