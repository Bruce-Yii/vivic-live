import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  clean, MarkExtractor, SentenceChunker, stripCanonicalMarks,
  stripMarks, unmaskMarks, unpackMarkedSegment,
} from '../src/text.ts';

test('speech cleanup strips list markers and preserves negative amounts and percentages', () => {
  assert.equal(clean('-860元'), '-860元');
  assert.equal(clean('-3.5%'), '-3.5%');
  assert.equal(clean('- -860元'), '-860元');
  assert.equal(clean('- 苹果'), '苹果');
  assert.equal(clean('- 860元'), '860元');
  assert.equal(clean('  - 苹果\n  -3.5%\n•梨'), '苹果 -3.5% 梨');
});

test('character-by-character speech keeps numeric commas and time colons in the same segment', () => {
  for (const [input, segments] of [
    ['-123,456元，请核对。', ['-123,456元，', '请核对。']],
    ['-123，456元，请核对。', ['-123，456元，', '请核对。']],
    ['金额-1，234,567元。', ['金额-1，234,567元。']],
    ['14:30，出发。', ['14:30，', '出发。']],
    ['今天14:30，出发。', ['今天14:30，', '出发。']],
    ['14：30，出发。', ['14：30，', '出发。']],
    ['今天14：30，出发。', ['今天14：30，', '出发。']],
    ['今年2026，我们出发。', ['今年2026，', '我们出发。']],
    ['今年2026，2027年再见。', ['今年2026，', '2027年再见。']],
    ['数字1234,12元。', ['数字1234,12元。']],
    ['应退-1.234,56欧元。', ['应退-1.234,56欧元。']],
    ['金额为3,50欧元。', ['金额为3,50欧元。']],
    ['应退-1.234，56欧元。', ['应退-1.234，56欧元。']],
    ['应退-1.234，5欧元。', ['应退-1.234，5欧元。']],
    ['今年2026，12月出发。', ['今年2026，', '12月出发。']],
    ['数字1234：123人。', ['数字1234：', '123人。']],
  ] as const) {
    const chunker = new SentenceChunker();
    const emitted = [...input].flatMap(ch => chunker.push(ch));
    assert.deepEqual(emitted, segments);
    assert.deepEqual(chunker.flush(), []);
  }
});

test('a trailing numeric separator waits for the next character or flush', () => {
  for (const separator of [',', '，', ':', '：']) {
    const chunker = new SentenceChunker();
    assert.deepEqual(chunker.push('1234' + separator), []);
    assert.deepEqual(chunker.push('好'), ['1234' + separator]);
    assert.deepEqual(chunker.flush(), ['好']);
    const final = new SentenceChunker();
    assert.deepEqual(final.push('1234' + separator), []);
    assert.deepEqual(final.flush(), ['1234' + separator]);
  }
});

test('English sentence ends wait for whitespace past any closing quotes or parentheses', () => {
  for (const closing of ['', '"', "'", '”', '’', ')', '”)']) {
    for (const space of [' ', '\n', '\t']) {
      const chunker = new SentenceChunker();
      const first = 'The train leaves at nine.' + closing;
      const last = 'The hotel is near the station.';
      assert.deepEqual([...first].flatMap(ch => chunker.push(ch)), []);
      assert.deepEqual(chunker.push(space), [first]);
      assert.deepEqual(chunker.push(last), []);
      assert.deepEqual(chunker.flush(), [last]);
    }
  }
});

test('sentence-ending abbreviations and bare domains before punctuation still split sentences', () => {
  for (const [input, expected] of [
    ['The train leaves at 9 p.m. The hotel is near the station.', ['The train leaves at 9 p.m.', 'The hotel is near the station.']],
    ['The train leaves at 9 p.m. tonight.', ['The train leaves at 9 p.m. tonight.']],
    ['先打开 vivic.example.org!然后用手机扫码。', ['先打开 vivic.example.org!', '然后用手机扫码。']],
    ['Visit vivic.example.org!Then scan.', ['Visit vivic.example.org!', 'Then scan.']],
    ['先打开 https://vivic.example.org/install?lang=zh&v=1!然后扫码。', ['先打开 https://vivic.example.org/install?lang=zh&v=1!', '然后扫码。']],
  ] as const) {
    for (const deltas of [[input], [...input]]) {
      const chunker = new SentenceChunker();
      const out = [...deltas.flatMap(d => chunker.push(d)), ...chunker.flush()];
      assert.deepEqual(out, expected);
    }
  }
});

test('English periods inside numbers, addresses, paths, ellipses and abbreviations survive streaming', () => {
  for (const phrase of [
    '3.14 and v1.2 on 2026.11.10',
    'https://vivic.example.org/install and https://example.org:8080/file.pdf?q=1',
    'example.org and example.org?q=1 and a@b.com',
    '/opt/v1.2/setup.tar.gz and /opt/v1.2/. and C:\\notes\\day.one.txt',
    'maybe... later.. today',
    'Mr. Mrs. MS. Dr. Prof. Sr. Jr. St. vs. etc. No. Fig.',
    'e.g. i.e. A.M. p.m. U.S. and J. K. Rowling',
  ]) {
    const first = 'Check ' + phrase + ' before leaving.';
    const last = 'Then go home.';
    const input = first + ' ' + last;
    for (const deltas of [[input], [...input]]) {
      const chunker = new SentenceChunker();
      assert.deepEqual(deltas.flatMap(delta => chunker.push(delta)), [first]);
      assert.deepEqual(chunker.flush(), [last]);
    }
  }
});

test('cue lookahead stops at a confirmed English sentence end and passes an abbreviation', () => {
  const mark = '\uE000';
  const chunker = new SentenceChunker(40, 40, true);
  assert.deepEqual(chunker.push('Go, we finished.” ' + mark + 'Next.'), ['Go, we finished.”']);
  assert.deepEqual(chunker.flush(), [mark + 'Next.']);
  const abbreviated = new SentenceChunker(40, 40, true);
  assert.deepEqual(abbreviated.push('Go, Dr. ' + mark + 'Smith is here. Now.'), ['Go,', 'Dr. ' + mark + 'Smith is here.']);
  assert.deepEqual(abbreviated.flush(), ['Now.']);
});

test('default MarkExtractor extracts [cue:...] across 1-char deltas, normalizes fullwidth tokens and leaves non-cue text byte-for-byte intact', () => {
  const input = '[CUE:highlight：tri_AOB，seg_BD@2]你看线段AD，[cue:morph:tri_equal_from→tri_equal_to]再看三角形ABD。';
  const ext = new MarkExtractor();
  const chunker = new SentenceChunker();
  const carry: string[] = [];
  const unpacked: { text: string; marks: { mark: string; at: number }[] }[] = [];
  let masked = '';
  for (const ch of input) {
    const m = ext.push(ch);
    masked += m;
    for (const s of chunker.push(m)) unpacked.push(unpackMarkedSegment(s, ext.marks, carry));
  }
  const tail = ext.flush();
  masked += tail;
  for (const s of [...chunker.push(tail), ...chunker.flush()]) unpacked.push(unpackMarkedSegment(s, ext.marks, carry));

  assert.deepEqual(ext.marks, ['highlight:tri_AOB,seg_BD@2', 'morph:tri_equal_from->tri_equal_to']);
  assert.deepEqual(unpacked, [
    { text: '你看线段AD，', marks: [{ mark: 'highlight:tri_AOB,seg_BD@2', at: 0 }] },
    { text: '再看三角形ABD。', marks: [{ mark: 'morph:tri_equal_from->tri_equal_to', at: 0 }] },
  ]);
  assert.equal(unmaskMarks(masked, ext.marks), '[cue:highlight:tri_AOB,seg_BD@2]你看线段AD，[cue:morph:tri_equal_from->tri_equal_to]再看三角形ABD。');

  // Non-cue strings stay byte-for-byte identical in default mode.
  for (const plain of [
    '请看[详情](https://example.com/a?b=1)，以及[cue](https://example.com)。',
    '[[SILENT]]',
    '结论见[1]和[cute]以及集合{1, 2}、{{raw_template}}、}}。',
    '末尾半截括号[cu',
  ]) {
    const plainExt = new MarkExtractor();
    assert.equal(plainExt.push(plain) + plainExt.flush(), plain);
    assert.deepEqual(plainExt.marks, []);
  }

  // Malformed [cue:...] tags never swallow Chinese speech or leak ASCII fragments to TTS.
  assert.equal(stripMarks('[cue:highlight:tri_AOB你看三角形AOB。'), '你看三角形AOB。');
  assert.equal(stripMarks('你看这里。[cue:highlight:unclosed_eof'), '你看这里。');
  assert.equal(stripMarks('[cue:重点]你看这里。'), '重点你看这里。');
  assert.equal(stripMarks('[cue:highlight:三角形ABD]面积相等。'), '三角形ABD面积相等。');
  assert.equal(stripMarks('[cue:123，456]好'), '好');
  assert.equal(stripMarks('[cue:hl a;b]好'), '好');
  assert.equal(stripMarks('[cue:hl ' + 'x'.repeat(110) + ']好'), '好');
  assert.equal(stripMarks('[cue:broken [abc]好'), '好');
  assert.equal(stripMarks('[cue:broken [cue:row:1]好'), '好');

  // Literal PUA codepoints in raw LLM output cannot shift placeholder indices; UTF-16 offsets handle astral chars.
  const puaExt = new MarkExtractor();
  const puaMasked = puaExt.push('\uE000𠀀[cue:subboard:swallowtail-theorem]好') + puaExt.flush();
  assert.deepEqual(unpackMarkedSegment(puaMasked, puaExt.marks, []), {
    text: '𠀀好', marks: [{ mark: 'subboard:swallowtail-theorem', at: 2 }],
  });
});

test('explicit brace-enabled MarkExtractor accepts both {{...}} and [cue:...] and normalizes history marks', () => {
  const input = '{{hl seg_AD}}你看线段AD，[cue:move:tri_ABD dx=1,dy=-2:ratio=2/3]再看三角形ABD。';
  const ext = new MarkExtractor(128, true);
  const masked = [...input].map(ch => ext.push(ch)).join('') + ext.flush();
  assert.deepEqual(ext.marks, ['hl seg_AD', 'move:tri_ABD dx=1,dy=-2:ratio=2/3']);
  assert.equal(unmaskMarks(masked, ext.marks), '[cue:hl seg_AD]你看线段AD，[cue:move:tri_ABD dx=1,dy=-2:ratio=2/3]再看三角形ABD。');

  assert.equal(stripMarks('{{hl seg_AD你看三角形ABD。', true), '你看三角形ABD。');
  assert.equal(stripMarks('你看这里。{{hl unclosed_eof', true), '你看这里。');
  assert.equal(stripMarks('{{重点}}你看这里。', true), '重点你看这里。');
  assert.equal(stripMarks('{{hl 三角形ABD}}面积相等。', true), '三角形ABD面积相等。');
  assert.equal(stripMarks('{{123}}好', true), '好');
  assert.equal(stripMarks('{{hl a;b}}好', true), '好');
  assert.equal(stripMarks('集合{1, 2}里有元素。', true), '集合{1, 2}里有元素。');
  assert.equal(stripCanonicalMarks('[cue:highlight:seg_AD@2]你看{{customer_name}}线段AD。'), '你看{{customer_name}}线段AD。');
});

test('chunker splits cue-bearing half-sentences and protects geometry ratios automatically once a cue appears', () => {
  const feedMarked = (raw: string) => {
    const ext = new MarkExtractor();
    const chunker = new SentenceChunker();
    const carry: string[] = [];
    const segs: { text: string; marks: { mark: string; at: number }[] }[] = [];
    for (const ch of raw) {
      for (const s of chunker.push(ext.push(ch))) segs.push(unpackMarkedSegment(s, ext.marks, carry));
    }
    const tail = ext.flush();
    for (const s of [...chunker.push(tail), ...chunker.flush()]) segs.push(unpackMarkedSegment(s, ext.marks, carry));
    return segs;
  };

  // Second clause has a cue -> retroactively cuts after first clause comma even past segment 1.
  assert.deepEqual(
    feedMarked('我们先看底边。再看左边，[cue:highlight:tri_ABD]三角形ABD面积是六，它们等高。'),
    [
      { text: '我们先看底边。', marks: [] },
      { text: '再看左边，', marks: [] },
      { text: '三角形ABD面积是六，', marks: [{ mark: 'highlight:tri_ABD', at: 0 }] },
      { text: '它们等高。', marks: [] },
    ],
  );

  // Ratios like BD:DC and 2:3 / 2：3 stay intact across the whole marked turn while clause colons cut.
  assert.deepEqual(
    feedMarked('[cue:highlight:seg_BD]因为BD:DC等于2:3，[cue:pulse:tri_ABD]注意看：面积比也是2：3。'),
    [
      { text: '因为BD:DC等于2:3，', marks: [{ mark: 'highlight:seg_BD', at: 0 }] },
      { text: '注意看：', marks: [{ mark: 'pulse:tri_ABD', at: 0 }] },
      { text: '面积比也是2：3。', marks: [] },
    ],
  );
});
