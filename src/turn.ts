/**
 * Turn-taking heuristics, adapted from vivic-team's measured policy
 * (apps/web/src/ai/turnTaking.ts): interrupt lexicon from 20 real Chinese
 * barge-in phrasings, backchannel list, and a text-level self-echo guard.
 */
export type BargeDecision = 'interrupt' | 'ignore' | 'wait';

const STOP = /^(停|停下|停一下|停止|别说了|别念了|闭嘴|安静|打住|慢着|等一下|等等|等会|先等|先别|先停|暂停|不对|不是|错了|shut up|stop|quiet|enough|hold on|pause|wait)/i;
// Pure non-verbal sounds / coughs / throat-clearing / sighs / laughter / stray vocalizations.
// Always dropped when idle regardless of energy or silence duration.
const NONVERBAL_CJK = /^(?:咳+|咳嗽|嘶+|哼+|唉+|哎+|呃+|额+|哈+|呵+|啊+|哦+|噢+|咦+|哇+|嘿+|诶+|欸+)+$/u;
const NONVERBAL_EN = /^(?:uh|um|ah|oh|eh|hmm+|ha+|haha|cough|ahem)$/i;
// Short affirmative / acknowledgement words: valid when answering a direct assistant question
// inside an active conversation window, ignored otherwise.
const AFFIRM = /^(嗯+|嗯嗯|嗯哼|好+|好的|行|对+|对对|是+|是的|没错|明白|了解|知道了|ok|okay|yes|yeah|uhhuh|mm+|mhm|right|sure|gotit)$/i;
const PURE_ASCII_NOISE = /^[a-z0-9]+$/i;

const PUNCT = /[\s\p{P}\p{S}]/gu;
export const normalize = (text: string) => text.toLowerCase().replace(PUNCT, '');

export function isNonverbal(text: string) {
  const t = normalize(text);
  if (!t || t.length > 10) return false;
  // Preserve explicit puzzled queries like "啊？" / "咦？" so users can ask the assistant to repeat.
  if (/[？?]\s*$/.test(text.trim()) && /^(?:啊+|哦+|咦+)$/u.test(t)) return false;
  return NONVERBAL_CJK.test(t) || NONVERBAL_EN.test(t);
}

export function isAffirmation(text: string) {
  const t = normalize(text);
  return !!t && AFFIRM.test(t);
}

export function isBackchannel(text: string) {
  const t = normalize(text);
  return !!t && (isNonverbal(text) || isAffirmation(text) || /^喂+$/u.test(t));
}

const QUESTION_TAIL_RE = /(?:[？?]|(?:吗|呢|对吧|好吗|行吗|可以吗|要不要|想先听|有什么能帮您|有什么需要|听哪|怎么帮|要不要听|接着讲吗|怎么样)[。！!.\s]*)$/u;

/** True when the assistant's last spoken utterance ended with a question inviting a brief reply. */
export function endsWithQuestion(text: string | null | undefined) {
  if (!text) return false;
  const trimmed = text.trim();
  if (!trimmed) return false;
  return QUESTION_TAIL_RE.test(trimmed);
}

const GREETING_RE = /^(?:你好|您好|嗨+|哈喽|hello|hi|hey|请问|在吗|在不在|打扰一下|你好呀|您好呀|喂+)/iu;
const BYSTANDER_RE = /^(?:你去问一下|你去问|你去看看|你去拿|你去叫|你去买|他去|她去|叫他|叫她|让他|让她|你问一下|你看看那个|你帮他|你帮她|那个谁|过来一下|等我一下我)/u;
const FRAGMENT_TAIL_RE = /(?:那个|这个|就是|然后|但是|所以|因为|车是|人是|的是|那是|这是)[。！!.\s]*$/u;

/** True when text starts with a greeting or explicit persona/wake callout. */
export function isGreetingOrWake(text: string, personaNames: readonly string[] = []) {
  const trimmed = text.trim();
  if (!trimmed) return false;
  if (GREETING_RE.test(trimmed)) return true;
  const lower = trimmed.toLowerCase();
  for (const name of personaNames) {
    const clean = name.trim().toLowerCase();
    if (clean && lower.startsWith(clean)) return true;
  }
  return false;
}

/** True when an utterance strongly resembles an instruction/remark spoken to a nearby third person. */
export function looksLikeThirdPartyBystander(text: string) {
  const trimmed = text.trim();
  if (!trimmed) return false;
  return BYSTANDER_RE.test(trimmed);
}

/** True when an utterance is a short, trailing incomplete fragment (not a question). */
export function looksLikeIncompleteFragment(text: string) {
  const trimmed = text.trim();
  if (!trimmed || /[？?]\s*$/.test(trimmed)) return false;
  const normLen = [...normalize(trimmed)].length;
  return normLen > 0 && normLen <= 12 && FRAGMENT_TAIL_RE.test(trimmed);
}

export function isStopWord(text: string) {
  return STOP.test(normalize(text));
}

function bigrams(s: string) {
  const out = new Set<string>();
  for (let i = 0; i < s.length - 1; i++) out.add(s.slice(i, i + 2));
  return out;
}

/** True when the transcript is most likely the assistant's own voice leaking into the mic. */
export function looksLikeSelfEcho(transcript: string, spoken: string | null | undefined) {
  if (!spoken) return false;
  const heard = normalize(transcript);
  const said = normalize(spoken);
  if (heard.length < 2 || said.length < 2) return false;
  if (said.includes(heard)) return true; // incl. two-character fragments like 「北京」
  if (heard.length < 3) return false;
  const a = bigrams(heard), b = bigrams(said);
  let hit = 0;
  for (const g of a) if (b.has(g)) hit++;
  return a.size > 0 && hit / a.size >= 0.6;
}

/**
 * Decide what a partial/final user transcript means while the assistant is speaking.
 * `recent` is the text the assistant played in the last few seconds (echo reference).
 * - 'interrupt': real barge-in (stop words not present in recent playback, or ≥ minChars of other content)
 * - 'ignore'   : backchannel ("嗯"/"对") or self-echo; keep talking
 * - 'wait'     : too little evidence yet
 */
export function bargeIn(text: string, recent: string | null, final: boolean, minChars = 2): BargeDecision {
  const t = normalize(text);
  if (!t) return final ? 'ignore' : 'wait';
  const echoed = !!recent && normalize(recent).includes(t);
  if (isStopWord(text) && !echoed) return 'interrupt';
  if (looksLikeSelfEcho(text, recent)) return 'ignore';
  if (isBackchannel(text)) return final ? 'ignore' : 'wait';
  // Streaming multilingual ASR (e.g. Bailian) often hallucinates short 2-4 letter ASCII syllables
  // ("So", "You", "Two", "It") on tiny breath/room noise. Never interrupt on non-STOP short ASCII partials.
  if (!final && PURE_ASCII_NOISE.test(t) && t.length < 6 && !/\s/.test(text.trim())) return 'wait';
  if (t.length >= minChars) return 'interrupt';
  return final ? 'ignore' : 'wait';
}
