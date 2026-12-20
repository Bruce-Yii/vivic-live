/**
 * Splits streaming LLM text into speakable segments. The first segment is cut
 * early (at the first comma once it has a few characters) so TTS can start
 * while the model is still writing; later segments wait for sentence ends.
 *
 * Inline board cues (`[cue:...]`, plus `{{...}}` when `cues`/`marks` is
 * explicitly enabled) are lifted into Private Use Area placeholders before
 * chunking so colons, commas, arrows or underscores inside a cue are never
 * split across segments or read aloud by TTS.
 */
const HARD = /[。！？!?；;\n]/;
const SOFT = /[，,、：:]/;
// Abbreviations that normally continue a sentence vs. ones that can end a sentence (e.g. "9 p.m. The hotel...").
const ABBREVIATION = /\b(?:[a-z]|mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|fig|dept|inc|ltd|approx)\.$/i;
const TERMINAL_ABBREVIATION = /(?:(?:a\.m|p\.m|u\.s|u\.k|u\.n)|\b(?:etc|inc|ltd))\.$/i;
const PERIOD_CLOSER = /["'”’)]/;
const MARK_BASE = 0xe000;
const MARK_LIMIT = 0xf900;
const PUA_RE = /[\uE000-\uF8FF]/g;
const MARK_BODY_SEQ = /^[A-Za-z0-9_ .:=,#+@\-/>]+$/;
const MARK_VALID = /^[A-Za-z][A-Za-z0-9_ .:=,#+@\-/>]{0,95}$/;
const CANONICAL_CUE_RE = /\[cue:[A-Za-z][A-Za-z0-9_ .:=,#+@\-/>]{0,95}\]/gi;
// Canonical expression tags in either half-width `[expr:...]` or full-width `\u3010expr\uFF1A...\u3011` spelling.
const CANONICAL_EXPR_RE = /[\[\u3010]expr[\uFF1A:][A-Za-z0-9_]{1,64}[\]\u3011]/gi;

export const MAX_MARKS_PER_RUN = 128;
const MAX_MARK_LEN = 96;
const MAX_DISCARD_LEN = 256;

/** Expression labels the FlashHead sidecar knows how to act out; anything else is silently dropped. */
export const EXPR_WHITELIST = new Set(['nod', 'smile', 'laugh', 'surprise', 'eye_roll', 'think', 'note_down']);
const EXPR_PREFIX = 'expr:';

/** Marks are stored as `expr:<label>` (lower-case) alongside legacy cue payloads. */
export function isExprMark(mark: string): boolean {
  return mark.startsWith(EXPR_PREFIX);
}

/** Return the whitelisted expression label for an expr mark, or null when it is a cue/unknown mark. */
export function parseExprMark(mark: string): string | null {
  if (!isExprMark(mark)) return null;
  const label = mark.slice(EXPR_PREFIX.length);
  return EXPR_WHITELIST.has(label) ? label : null;
}

export const isMarkToken = (code: number) => code >= MARK_BASE && code < MARK_LIMIT;
const hasMarkToken = (s: string) => /[\uE000-\uF8FF]/.test(s);
/**
 * Cue marks render back to canonical `[cue:...]` for LLM history. Expression marks
 * render to nothing: they must never be written into conversation history where the
 * model could imitate them and pollute the token stream.
 */
export const formatCue = (cue: string) => (isExprMark(cue) ? '' : `[cue:${cue}]`);

type ExtractorState =
  | 'normal'
  | 'cue_prefix'
  | 'expr_prefix'
  | 'in_cue'
  | 'in_expr'
  | 'cue_discard'
  | 'expr_discard'
  | 'brace_open1'
  | 'brace_in_mark'
  | 'brace_close1'
  | 'brace_discard'
  | 'brace_discard_close1'
  | 'brace_orphan_close1';

/**
 * Streaming state machine that extracts `[cue:...]` (always) and `{{...}}`
 * (when `allowBraces` is true) into PUA placeholder characters (`\uE000 + index`),
 * dropping malformed fragments without swallowing surrounding speech.
 */
export class MarkExtractor {
  readonly marks: string[] = [];
  private readonly maxMarks: number;
  private readonly allowBraces: boolean;
  private state: ExtractorState = 'normal';
  private prefix = '';
  private fromCueDiscard = false;
  /** Full-width `【expr：...】` uses `】` as its closing bracket. */
  private fullWidth = false;
  private dropNextCloseBracket = false;
  private buf = '';
  private discarded = 0;

  constructor(maxMarks = MAX_MARKS_PER_RUN, allowBraces = false) {
    this.maxMarks = Math.max(0, maxMarks);
    this.allowBraces = allowBraces;
  }

  push(delta: string): string {
    let out = '';
    for (const ch of delta) {
      // Strip any literal PUA codepoints so placeholders stay 1-to-1 with this.marks.
      if (ch.length === 1 && isMarkToken(ch.charCodeAt(0))) continue;
      out += this.step(ch);
    }
    return out;
  }

  flush(): string {
    let out = '';
    if (this.state === 'cue_prefix' && !this.fromCueDiscard) out = this.prefix;
    else if (this.state === 'expr_prefix' && !this.fromCueDiscard) out = this.prefix;
    else if (this.state === 'brace_open1') out = '{';
    else if (this.state === 'brace_orphan_close1') out = '}';
    // Unclosed `in_cue` / `in_expr` / discard / brace states at EOF are malformed: drop silently so TTS never reads them.
    this.state = 'normal';
    this.prefix = '';
    this.fromCueDiscard = false;
    this.fullWidth = false;
    this.dropNextCloseBracket = false;
    this.buf = '';
    this.discarded = 0;
    return out;
  }

  private normalizeCueChar(ch: string): string {
    if (ch === '，') return ',';
    if (ch === '：') return ':';
    if (ch === '→') return '->';
    return ch;
  }

  private commitPayload(): string {
    const payload = this.buf.trim().replace(/ +/g, ' ');
    this.buf = '';
    if (MARK_VALID.test(payload) && this.marks.length < this.maxMarks) {
      const idx = this.marks.push(payload) - 1;
      return String.fromCharCode(MARK_BASE + idx);
    }
    return '';
  }

  /** Validate and store an expr payload as the canonical `expr:<label>` mark; invalid labels vanish silently. */
  private commitExprPayload(): string {
    const payload = this.buf.trim().toLowerCase();
    this.buf = '';
    if (payload && EXPR_WHITELIST.has(payload) && this.marks.length < this.maxMarks) {
      const idx = this.marks.push(EXPR_PREFIX + payload) - 1;
      return String.fromCharCode(MARK_BASE + idx);
    }
    return '';
  }

  private appendCueBody(ch: string, onInvalid: (c: string) => string): string {
    const norm = this.normalizeCueChar(ch);
    const trimmed = this.buf.trimStart();
    if (!trimmed) {
      if (norm === ' ') {
        if (this.buf.length < MAX_MARK_LEN) { this.buf += ' '; return ''; }
        return onInvalid(ch);
      }
      if (/^[A-Za-z]$/.test(norm)) { this.buf += norm; return ''; }
      return onInvalid(ch);
    }
    if (MARK_BODY_SEQ.test(norm) && this.buf.length + norm.length <= MAX_MARK_LEN) {
      this.buf += norm;
      return '';
    }
    return onInvalid(ch);
  }

  /** Expr labels only allow [A-Za-z0-9_]; anything else invalidates the whole tag. */
  private appendExprBody(ch: string, onInvalid: (c: string) => string): string {
    if (/^[A-Za-z0-9_]$/.test(ch) && this.buf.length < 64) {
      this.buf += ch;
      return '';
    }
    return onInvalid(ch);
  }

  private step(ch: string): string {
    switch (this.state) {
      case 'normal':
        if (ch === '[' || ch === '【') {
          this.dropNextCloseBracket = false;
          this.fromCueDiscard = false;
          this.fullWidth = ch === '【';
          this.prefix = ch;
          this.state = 'cue_prefix';
          return '';
        }
        if (this.dropNextCloseBracket) {
          if (ch === ']' || ch === '】') { this.dropNextCloseBracket = false; return ''; }
          if (HARD.test(ch) || SOFT.test(ch) || ch === '(' || ch === '（') this.dropNextCloseBracket = false;
        }
        if (this.allowBraces) {
          if (ch === '{') { this.state = 'brace_open1'; return ''; }
          if (ch === '}') { this.state = 'brace_orphan_close1'; return ''; }
        }
        return ch;

      case 'cue_prefix':
      case 'expr_prefix': {
        // Prefix holds the opener plus the matched keyword letters; decide cue vs expr from the letters seen so far.
        const letters = this.prefix.slice(1).toLowerCase();
        if (ch === ':' || ch === '：') {
          if (letters === 'cue') {
            this.prefix = '';
            this.fromCueDiscard = false;
            this.buf = '';
            this.state = 'in_cue';
            return '';
          }
          if (letters === 'expr') {
            this.prefix = '';
            this.fromCueDiscard = false;
            this.buf = '';
            this.state = 'in_expr';
            return '';
          }
        } else if (/^[A-Za-z]$/.test(ch)) {
          const lower = ch.toLowerCase();
          const next = letters + lower;
          if ('cue'.startsWith(next) || 'expr'.startsWith(next)) {
            this.prefix += ch;
            this.state = next.startsWith('expr') && next !== 'e' ? 'expr_prefix' : 'cue_prefix';
            return '';
          }
        }
        const savedPrefix = this.prefix;
        const wasDiscard = this.fromCueDiscard;
        this.prefix = '';
        this.fromCueDiscard = false;
        this.fullWidth = false;
        if (wasDiscard) return this.enterCueDiscard(ch);
        this.state = 'normal';
        return savedPrefix + this.step(ch);
      }

      case 'in_cue':
        if (ch === '[' || ch === '【') {
          this.buf = '';
          this.prefix = ch;
          this.fullWidth = ch === '【';
          this.fromCueDiscard = true;
          this.state = 'cue_prefix';
          return '';
        }
        if (ch === ']' || (this.fullWidth && ch === '】')) {
          this.state = 'normal';
          return this.commitPayload();
        }
        return this.appendCueBody(ch, c => this.enterCueDiscard(c));

      case 'in_expr':
        if (ch === '[' || ch === '【') {
          this.buf = '';
          this.prefix = ch;
          this.fullWidth = ch === '【';
          this.fromCueDiscard = true;
          this.state = 'expr_prefix';
          return '';
        }
        // Both ] and 】 close an expr tag regardless of which opener started it.
        if (ch === ']' || ch === '】') {
          this.state = 'normal';
          return this.commitExprPayload();
        }
        return this.appendExprBody(ch, c => this.enterExprDiscard(c));

      case 'cue_discard':
        if (ch === '[' || ch === '【') {
          this.discarded = 0;
          this.prefix = ch;
          this.fullWidth = ch === '【';
          this.fromCueDiscard = true;
          this.state = 'cue_prefix';
          return '';
        }
        if (ch === ']' || ch === '】') {
          this.discarded = 0;
          this.state = 'normal';
          return '';
        }
        if (this.isDiscardableCueChar(ch) && ++this.discarded <= MAX_DISCARD_LEN) return '';
        this.discarded = 0;
        this.state = 'normal';
        if (ch !== '\r' && !HARD.test(ch) && !SOFT.test(ch)) this.dropNextCloseBracket = true;
        return this.step(ch);

      case 'expr_discard':
        if (ch === '[' || ch === '【') {
          this.discarded = 0;
          this.prefix = ch;
          this.fullWidth = ch === '【';
          this.fromCueDiscard = true;
          this.state = 'expr_prefix';
          return '';
        }
        if (ch === ']' || ch === '】') {
          this.discarded = 0;
          this.state = 'normal';
          return '';
        }
        if (this.isDiscardableCueChar(ch) && ++this.discarded <= MAX_DISCARD_LEN) return '';
        this.discarded = 0;
        this.state = 'normal';
        if (ch !== '\r' && !HARD.test(ch) && !SOFT.test(ch)) this.dropNextCloseBracket = true;
        return this.step(ch);

      case 'brace_orphan_close1':
        this.state = 'normal';
        if (ch === '}') return '';
        return '}' + this.step(ch);

      case 'brace_open1':
        if (ch === '{') { this.state = 'brace_in_mark'; this.buf = ''; return ''; }
        this.state = 'normal';
        return '{' + this.step(ch);

      case 'brace_in_mark':
        if (ch === '{') {
          if (!this.buf) return '';
          this.buf = '';
          this.state = 'brace_open1';
          return '';
        }
        if (ch === '[' || ch === '【') {
          this.buf = '';
          this.prefix = ch;
          this.fullWidth = ch === '【';
          this.fromCueDiscard = false;
          this.state = 'cue_prefix';
          return '';
        }
        if (ch === '}') { this.state = 'brace_close1'; return ''; }
        return this.appendCueBody(ch, c => this.enterBraceDiscard(c));

      case 'brace_close1':
        if (ch === '}') {
          this.state = 'normal';
          return this.commitPayload();
        }
        this.buf = '';
        return this.enterBraceDiscard(ch);

      case 'brace_discard':
        if (ch === '{') { this.state = 'brace_open1'; this.discarded = 0; return ''; }
        if (ch === '}') { this.state = 'brace_discard_close1'; return ''; }
        if (this.isDiscardableBraceChar(ch) && ++this.discarded <= MAX_DISCARD_LEN) return '';
        this.state = 'normal';
        this.discarded = 0;
        return this.step(ch);

      case 'brace_discard_close1':
        this.discarded = 0;
        if (ch === '}') { this.state = 'normal'; return ''; }
        this.state = 'brace_discard';
        return this.step(ch);
    }
  }

  private enterCueDiscard(ch: string): string {
    this.buf = '';
    this.discarded = 0;
    if (ch === '[' || ch === '【') {
      this.prefix = ch;
      this.fullWidth = ch === '【';
      this.fromCueDiscard = true;
      this.state = 'cue_prefix';
      return '';
    }
    if (ch === ']') {
      this.state = 'normal';
      return '';
    }
    if (this.isDiscardableCueChar(ch)) {
      this.state = 'cue_discard';
      this.discarded = 1;
      return '';
    }
    this.state = 'normal';
    if (ch !== '\r' && !HARD.test(ch) && !SOFT.test(ch)) this.dropNextCloseBracket = true;
    return this.step(ch);
  }

  private enterExprDiscard(ch: string): string {
    this.buf = '';
    this.discarded = 0;
    if (ch === '[' || ch === '【') {
      this.prefix = ch;
      this.fullWidth = ch === '【';
      this.fromCueDiscard = true;
      this.state = 'expr_prefix';
      return '';
    }
    if (ch === ']' || ch === '】') {
      this.state = 'normal';
      return '';
    }
    if (this.isDiscardableCueChar(ch)) {
      this.state = 'expr_discard';
      this.discarded = 1;
      return '';
    }
    this.state = 'normal';
    if (ch !== '\r' && !HARD.test(ch) && !SOFT.test(ch)) this.dropNextCloseBracket = true;
    return this.step(ch);
  }

  private enterBraceDiscard(ch: string): string {
    this.buf = '';
    this.discarded = 0;
    if (this.isDiscardableBraceChar(ch)) {
      this.state = 'brace_discard';
      this.discarded = 1;
      return '';
    }
    this.state = 'normal';
    return this.step(ch);
  }

  private isDiscardableCueChar(ch: string) {
    if (ch === '，' || ch === '：' || ch === '→') return true;
    if (ch.length !== 1) return false;
    const c = ch.charCodeAt(0);
    return c >= 0x20 && c <= 0x7e && ch !== '[' && ch !== ']';
  }

  private isDiscardableBraceChar(ch: string) {
    if (ch === '，' || ch === '：' || ch === '→') return true;
    if (ch.length !== 1) return false;
    const c = ch.charCodeAt(0);
    return c >= 0x20 && c <= 0x7e && ch !== '{' && ch !== '}';
  }
}

export function stripMarkTokens(text: string): string {
  return text.replace(PUA_RE, '').replace(/ {2,}/g, ' ').trim();
}

export function unmaskMarks(masked: string, marks: readonly string[]): string {
  let out = '';
  for (const ch of masked) {
    const code = ch.charCodeAt(0);
    if (ch.length === 1 && isMarkToken(code)) {
      const m = marks[code - MARK_BASE];
      if (m) out += formatCue(m);
    } else {
      out += ch;
    }
  }
  return out;
}

/** Inspect visible leading text while holding any still-open `[cue:...` / `{{...` prefix. */
export function peekVisibleHead(text: string, allowBraces = false): { head: string; marks: string[] } {
  const ext = new MarkExtractor(MAX_MARKS_PER_RUN, allowBraces);
  const head = ext.push(text).replace(PUA_RE, '').trimStart();
  return { head, marks: ext.marks };
}

/** Strip inline `[cue:...]` (and `{{...}}` when `allowBraces` is true), including malformed fragments, from a string. */
export function stripMarks(text: string, allowBraces = false): string {
  const ext = new MarkExtractor(MAX_MARKS_PER_RUN, allowBraces);
  return stripMarkTokens(ext.push(text) + ext.flush());
}

export function hasMarkTokens(text: string): boolean {
  return hasMarkToken(text);
}

/** Remove canonical `[cue:...]` and `[expr:...]` / `【expr：...】` markers stored in conversation history. */
export function stripCanonicalMarks(text: string): string {
  return text
    .replace(CANONICAL_CUE_RE, '')
    .replace(CANONICAL_EXPR_RE, '')
    .replace(/ {2,}/g, ' ')
    .trim();
}

/** Extract pure speakable text and UTF-16 `.length`-aligned marks from a cleaned chunker piece. */
export function unpackMarkedSegment(piece: string, marks: readonly string[], carry: string[]) {
  const segMarks: { mark: string; at: number }[] = carry.map(mark => ({ mark, at: 0 }));
  carry.length = 0;
  let out = '';
  for (const ch of piece) {
    const code = ch.charCodeAt(0);
    if (ch.length === 1 && isMarkToken(code)) {
      const m = marks[code - MARK_BASE];
      if (m) segMarks.push({ mark: m, at: out.length });
      continue;
    }
    if (ch === ' ') {
      if (!out.length || out.endsWith(' ')) continue;
      out += ' ';
    } else {
      out += ch;
    }
  }
  if (out.endsWith(' ')) {
    out = out.slice(0, -1);
    for (const m of segMarks) if (m.at > out.length) m.at = out.length;
  }
  return { text: out, marks: segMarks };
}

/** A period needs whitespace lookahead, even when the stream stops just after a quote. */
function sentenceEndAt(text: string, i: number) {
  if (HARD.test(text[i])) return i;
  if (text[i] !== '.' || i === 0 || /[.\\/\s]/.test(text[i - 1])) return -1;
  let end = i;
  while (end + 1 < text.length && PERIOD_CLOSER.test(text[end + 1])) end++;
  if (end + 1 === text.length || !/\s/.test(text[end + 1])) return -1;
  const before = text.slice(0, i + 1);
  if (!ABBREVIATION.test(before)) return end;
  if (!TERMINAL_ABBREVIATION.test(before)) return -1;
  // Sentence-ending abbreviations (e.g. "9 p.m. The hotel...") split once the next word clearly starts a new sentence.
  const rest = text.slice(end + 1).replace(/^\s+/, '');
  if (!rest) return -1;
  if (/^[\u4e00-\u9fff]/.test(rest)) return end;
  const match = rest.match(/^([A-Z][a-z]+)([\s,;:!?'"”’)\u4e00-\u9fff])/);
  return match ? end : -1;
}

/** Keep the other punctuation in a URL or path together with its periods. */
function isAddressPunctuation(text: string, i: number) {
  const ch = text[i];
  if (!/[:?,!;]/.test(ch)) return false;
  const next = text[i + 1];
  if (next && /\s/.test(next)) return false;
  const token = text.slice(0, i).match(/[^\s，。！？；]*$/u)![0];
  // The slash after a scheme or drive letter may still be in the next delta.
  if (ch === ':' && (!next || /[\\/]/.test(next)) && /\b(?:https?|ftps?|[a-z])$/i.test(token)) return true;
  const hasSchemeOrPath = /\b(?:https?|ftps?):\/\/|\b[a-z]:[\\/]|^(?:\.{0,2}|~)\//i.test(token);
  const isBareDomain = !hasSchemeOrPath && /\b[\w-]+\.[a-z]{2,}(?:[/?#:]|$)/i.test(token);
  if (isBareDomain) {
    // Only port (:8080) or query (?q=1) belong to a bare domain; never swallow sentence-ending ! , ; after a domain.
    if (ch === ':') return !next || /\d/.test(next);
    if (ch === '?') return !next || /[A-Za-z0-9_~%=-]/.test(next);
    return false;
  }
  if (!hasSchemeOrPath) return false;
  // Inside a URL with scheme/path, only protect punctuation when followed by URL continuation characters.
  return next ? /[A-Za-z0-9_~%=/&+\-#]/.test(next) : (ch === ':' || ch === '?');
}

export class SentenceChunker {
  private buffer = '';
  private emitted = 0;
  private sawMark = false;
  private readonly firstMin: number;
  private readonly softMax: number;
  private readonly cues: boolean;
  private readonly earlyChinesePhrase: boolean;
  constructor(firstMin = 4, softMax = 40, cues = false, earlyChinesePhrase = false) {
    this.earlyChinesePhrase = earlyChinesePhrase;
    this.firstMin = firstMin;
    this.softMax = softMax;
    this.cues = cues;
  }

  push(delta: string): string[] {
    if (!this.sawMark && hasMarkToken(delta)) this.sawMark = true;
    this.buffer += delta;
    const out: string[] = [];
    for (;;) {
      const cut = this.findCut();
      if (cut < 0) break;
      const piece = clean(this.buffer.slice(0, cut + 1));
      this.buffer = this.buffer.slice(cut + 1);
      if (piece) { out.push(piece); this.emitted++; }
    }
    return out;
  }

  flush(): string[] {
    const piece = clean(this.buffer);
    this.buffer = '';
    return piece ? [piece] : [];
  }

  private findCut() {
    const b = this.buffer;
    const activeMarks = this.cues || this.sawMark || hasMarkToken(b);
    // Keep parenthetical notes together so their internal punctuation cannot leak into speech.
    let parentheses = 0;
    for (let i = 0; i < b.length; i++) {
      const ch = b[i];
      if (ch === '(' || ch === '（') parentheses++;
      if (parentheses) {
        if (ch === ')' || ch === '）') parentheses--;
        continue;
      }
      if (isAddressPunctuation(b, i)) continue;
      const end = sentenceEndAt(b, i);
      if (end >= 0) return end;
      if (SOFT.test(ch)) {
        const after = b.slice(i + 1);
        if (i > 0 && /\d/.test(b[i - 1])) {
          if (ch === ',' && (after.length === 0 || /\d/.test(after[0]))) continue;
          if (ch === '，') {
            if (/^\d{0,3}$/.test(after) || /^\d{3}(?!\d)/.test(after)) continue;
            if (/^\d{1,2}(?!\d)/.test(after) && /\d\.\d{3}$/.test(b.slice(0, i))) continue;
          }
          if ((ch === ':' || ch === '：') && (/^\d{0,2}$/.test(after) || /^\d{2}(?!\d)/.test(after))) continue;
        }
        if (activeMarks && (ch === ':' || ch === '：') && i > 0 && /[A-Za-z0-9]/.test(b[i - 1]) && (after.length === 0 || /^[A-Za-z0-9]/.test(after))) {
          continue; // keep ratios like 2:3 or BD:DC intact in tutoring speech
        }
        const cleanedBefore = clean(b.slice(0, i));
        const len = activeMarks ? [...stripMarkTokens(cleanedBefore)].length : cleanedBefore.length;
        if ((this.emitted === 0 && len >= this.firstMin) || len >= this.softMax) return i;
        if (activeMarks && len >= 2 && (hasMarkToken(b.slice(0, i)) || this.nextClauseHasMark(b.slice(i + 1)))) return i;
      }
    }
    if (this.earlyChinesePhrase && !this.emitted && /^\p{Script=Han}{8}/u.test(b)) return [...b].slice(0, 8).join('').length - 1;
    return -1;
  }

  private nextClauseHasMark(after: string) {
    for (let j = 0; j < after.length; j++) {
      const code = after.charCodeAt(j);
      if (isMarkToken(code)) return true;
      const ch = after[j];
      if (!isAddressPunctuation(after, j) && (sentenceEndAt(after, j) >= 0 || SOFT.test(ch))) return false;
    }
    return false;
  }
}

/** Remove markdown and symbols TTS would read aloud. */
export function clean(text: string) {
  return text
    .replace(/```[\s\S]*?```/g, '')
    .replace(/[*#>`_~|]/g, '')
    .replace(/\[(.*?)\]\((.*?)\)/g, '$1')
    .replace(/^\s*(?:-\s+|•\s*)/gm, '')
    .replace(/\s+/g, ' ')
    .trim();
}
