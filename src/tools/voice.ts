import type { ToolSpec } from '../providers/llm.ts';

export interface Voice {
  dialect?: string;
  id: string;
  label: string;
  gender: '男' | '女';
  styles: string[];
  aliases: string[];
  legacyIds?: readonly string[];
}

export const VOICES: readonly Voice[] = [
  { id: 'multi_female_vv_v3_uranus_bigtts', label: 'vivi', gender: '女', styles: ['自然', '亲切'], aliases: [], legacyIds: ['zh_female_vv_uranus_bigtts'] },
  { id: 'multi_female_xiaohe_taiwan_v3_uranus_bigtts', label: '小何', gender: '女', styles: ['温柔'], aliases: ['小河', '小禾'], legacyIds: ['zh_female_xiaohe_uranus_bigtts', 'multi_female_xiaohe_v3_uranus_bigtts'] },
  { id: 'multi_female_shuangkuaisisi_v3_uranus_bigtts', label: '思思', gender: '女', styles: ['爽快', '活泼'], aliases: ['丝丝'], legacyIds: ['zh_female_shuangkuaisisi_uranus_bigtts'] },
  { id: 'multi_male_m191_v3_uranus_bigtts', label: '云舟', gender: '男', styles: ['沉稳'], aliases: ['云州'], legacyIds: ['zh_male_m191_uranus_bigtts'] },
  { id: 'multi_male_wennuanahu_v3_uranus_bigtts', label: '阿虎', gender: '男', styles: ['温暖', '醇厚'], aliases: [], legacyIds: ['zh_male_wennuanahu_uranus_bigtts'] },
  { id: 'multi_male_shaonianzixin_v3_uranus_bigtts', label: '梓辛', gender: '男', styles: ['清爽', '少年'], aliases: ['子欣'], legacyIds: ['zh_male_shaonianzixin_uranus_bigtts'] },
];

/**
 * Verified bidirectional 2.0 <-> 3.0 Volcengine voice ID pairs (beyond the 6
 * built-in website voices). Only pairs whose 2.0 IDs exist in the official 2.0
 * voice catalog belong here; 3.0-only voices (e.g. dialect *voicedb_* voices)
 * are intentionally omitted so rolling back to seed-tts-2.0 fails fast instead
 * of fabricating an invalid 2.0 speaker ID.
 */
const VERIFIED_LEGACY_TO_V3: Record<string, string> = {
  zh_male_taocheng_uranus_bigtts: 'multi_male_taocheng_v3_uranus_bigtts',
  zh_male_xuanyijieshuo_uranus_bigtts: 'multi_male_xuanyijieshuo_v3_uranus_bigtts',
  zh_male_ruyayichen_uranus_bigtts: 'multi_male_ruyayichen_v3_uranus_bigtts',
  zh_male_sunwukong_uranus_bigtts: 'multi_male_sunwukong_v3_uranus_bigtts',
  zh_male_shenyeboke_uranus_bigtts: 'multi_male_shenyeboke_v3_uranus_bigtts',
  zh_male_qingcang_uranus_bigtts: 'multi_male_qingcang_v3_uranus_bigtts',
  zh_male_yangguangqingnian_uranus_bigtts: 'multi_male_yangguangqingnian_v3_uranus_bigtts',
  zh_male_youyoujunzi_uranus_bigtts: 'multi_male_youyoujunzi_v3_uranus_bigtts',
  zh_male_kailangdidi_uranus_bigtts: 'multi_male_kailangdidi_v3_uranus_bigtts',
  zh_male_yizhipiannan_uranus_bigtts: 'multi_male_yizhipiannan_v3_uranus_bigtts',
  zh_male_liangsangmengzai_uranus_bigtts: 'multi_male_liangsangmengzai_v3_uranus_bigtts',
  zh_male_lanyinmianbao_uranus_bigtts: 'multi_male_lanyinmianbao_v3_uranus_bigtts',
  zh_female_xiaoxue_uranus_bigtts: 'multi_female_xiaoxue_v3_uranus_bigtts',
  zh_female_yingyujiaoxue_uranus_bigtts: 'multi_female_yingyujiaoxue_v3_uranus_bigtts',
  zh_female_qiaopinv_uranus_bigtts: 'multi_female_qiaopinv_v3_uranus_bigtts',
  zh_female_shaoergushi_uranus_bigtts: 'multi_female_shaoergushi_v3_uranus_bigtts',
  zh_female_wenrouxiaoya_uranus_bigtts: 'multi_female_wenrouxiaoya_v3_uranus_bigtts',
  zh_female_wenroushunv_uranus_bigtts: 'multi_female_wenroushunv_v3_uranus_bigtts',
  zh_female_zhixingnv_uranus_bigtts: 'multi_female_zhixingnv_v3_uranus_bigtts',
  zh_female_xinlingjitang_uranus_bigtts: 'multi_female_xinlingjitang_v3_uranus_bigtts',
  zh_female_kefunvsheng_uranus_bigtts: 'multi_female_kefunvsheng_v3_uranus_bigtts',
  zh_female_tvbnv_uranus_bigtts: 'multi_female_tvbnv_v3_uranus_bigtts',
  zh_female_peiqi_uranus_bigtts: 'multi_female_peiqi_v3_uranus_bigtts',
  zh_female_mizai_uranus_bigtts: 'multi_female_mizai_v3_uranus_bigtts',
  zh_female_liuchangnv_uranus_bigtts: 'multi_female_liuchangnv_v3_uranus_bigtts',
  zh_female_chunribu_uranus_bigtts: 'multi_female_chunribu_v3_uranus_bigtts',
  en_male_tim_uranus_bigtts: 'multi_male_tim_v3_uranus_bigtts',
  en_female_dacey_uranus_bigtts: 'multi_female_dacey_v3_uranus_bigtts',
  en_female_stokie_uranus_bigtts: 'multi_female_stokie_v3_uranus_bigtts',
  en_male_jamie_uranus_bigtts: 'multi_male_jamie_v3_uranus_bigtts',
  en_female_sarah_uranus_bigtts: 'multi_female_sarah_v3_uranus_bigtts',
  en_female_lisa_uranus_bigtts: 'multi_female_lisa_v3_uranus_bigtts',
  es_male_mariano_uranus_bigtts: 'multi_male_mariano_v3_uranus_bigtts',
};

const VERIFIED_V3_TO_LEGACY: Record<string, string> = Object.fromEntries(
  Object.entries(VERIFIED_LEGACY_TO_V3).map(([v2, v3]) => [v3, v2]),
);

const LEGACY_VOLC_SPEAKER_RE = /(?:_(?:uranus|moon|mars|saturn)_bigtts$|^BV\d+_)/i;

export const DEFAULT_VOICE = VOICES[0];
export const voiceMenu = VOICES.map(v =>
  `${v.label}（${[...v.aliases, v.styles.join('') + v.gender + '声'].join('、')}）`).join('、');
const unsupported = `目前只支持${VOICES.map(v => v.label).join('、')}这六个声音，无法使用其他音色或复刻名人声音。`;

export const changeVoiceTool: ToolSpec = {
  type: 'function',
  function: {
    name: 'change_voice',
    description: '用户要求换声音时立即调用。调用前不要输出文字。名人或指定的表外声音按原名传入，不要擅自换成相似音色。',
    parameters: {
      type: 'object',
      properties: {
        target: { type: 'string', description: '目标音色 ID、名称、别名、风格或性别。previous 换回上一个声音，other_gender 切换到另一性别。' },
        spoken_reply: { type: 'string', description: '可选，切换成功后用新声音说的一句简短确认。' },
      },
      required: ['target'],
    },
  },
};

/** The client protocol accepts exact IDs (including legacy 2.0 IDs mapped to 3.0). Only the assistant interprets names and descriptions. */
export function voiceById(id: string) {
  return VOICES.find(v => v.id === id || v.legacyIds?.includes(id));
}

export function isLegacyV2VoiceId(id: string): boolean {
  if (id.endsWith('_v3_uranus_bigtts')) return false;
  return LEGACY_VOLC_SPEAKER_RE.test(id);
}

export function canonicalVoiceId(id: string): string {
  const builtin = voiceById(id);
  if (builtin) return builtin.id;
  if (Object.hasOwn(VERIFIED_LEGACY_TO_V3, id)) return VERIFIED_LEGACY_TO_V3[id];
  return id;
}

/** True when `id` looks like a Volcengine 1.0/2.0 voice ID with no verified 3.0 counterpart. */
export function isUnmappedLegacyVolcVoiceId(id: string): boolean {
  if (!isLegacyV2VoiceId(id)) return false;
  return canonicalVoiceId(id) === id;
}

export function legacyVoiceId(id: string): string {
  const builtin = voiceById(id);
  if (builtin?.legacyIds?.[0]) return builtin.legacyIds[0];
  if (Object.hasOwn(VERIFIED_V3_TO_LEGACY, id)) return VERIFIED_V3_TO_LEGACY[id];
  return id;
}

/** True when `id` is a 3.0 voice ID with no verified 2.0 counterpart. */
export function isUnmappedV3VolcVoiceId(id: string): boolean {
  if (!id.endsWith('_v3_uranus_bigtts')) return false;
  return legacyVoiceId(id) === id;
}

type VoiceResult = { voice: Voice } | { reason: string };

export function resolveVoice(target: unknown, current: string, previous?: string): VoiceResult {
  const currentId = canonicalVoiceId(current);
  const key = typeof target === 'string' ? target.trim().toLowerCase() : '';
  let voice = voiceById(key);
  if (key === 'previous') {
    if (!previous) return { reason: '还没有上一个声音可以换回。' };
    voice = voiceById(previous);
  } else if (key === 'other_gender') {
    const active = voiceById(currentId);
    if (!active) return { reason: '当前音色的性别未知，请指定男声或女声。' };
    voice = VOICES.find(v => v.gender !== active.gender);
  } else if (!voice) {
    // Match the entire description. A celebrity name followed by “的男声” must still be rejected.
    const description = key.replace(/^(?:切换|换)(?:成|到|为|个)?/u, '')
      .replace(/(?:声音|音色|嗓音)$/u, '').replace(/的$/u, '')
      .replace(/^male$/, '男').replace(/^female$/, '女');
    const genderSuffix = description.match(/(男|女)(?:生|性|声)?$/u);
    const gender = genderSuffix?.[1];
    const styleOrName = description.slice(0, genderSuffix?.index ?? description.length).replace(/(?:一点|点)?的?$/u, '');
    const matches = VOICES.filter(v => {
      if (gender && gender !== v.gender) return false;
      if (!styleOrName) return !!gender;
      return v.label === styleOrName || v.aliases.includes(styleOrName) ||
        v.styles.includes(styleOrName) || v.styles.join('') === styleOrName;
    });
    voice = matches.find(v => v.id !== currentId) ?? matches[0];
  }
  if (!voice) return { reason: unsupported };
  if (voice.id === currentId) return { reason: `现在已经是${voice.label}的声音了。` };
  return { voice };
}

export const LOCAL_VOICES: readonly Voice[] = [
  { id: '0', label: '小V', gender: '女', styles: ['清透', '轻盈', '自然', '邻家', '默认'], aliases: ['vivian', '小v', '默认女声', '清透女声', '邻家女声'] },
  { id: '1', label: '老爷爷', gender: '男', styles: ['温厚', '醇厚', '长者', '沧桑'], aliases: ['uncle_fu', 'uncle fu', '书店老爷爷', '大爷', '老先生', '导览'] },
  { id: '2', label: '小柔', gender: '女', styles: ['温柔', '亲切', '柔和'], aliases: ['serena', '温柔女声'] },
  { id: '3', label: '小朗', gender: '男', styles: ['沉稳', '温和', '温润', '可靠', '普通话'], aliases: ['沉稳男声', '温和男声', '温润男声', '普通男声', '标准男声', '默认男声', 'ryan'] },
  { id: '4', label: '川哥', gender: '男', styles: ['四川话', '成都', '川味', '活泼'], aliases: ['eric', '四川', '成都话', '川渝'], dialect: '四川话' },
  { id: '5', label: '京哥', gender: '男', styles: ['北京话', '京味', '京腔', '爽快'], aliases: ['dylan', '北京', '儿化音'], dialect: '北京话' },
];

export const localVoiceTool: ToolSpec = {
  type: 'function',
  function: {
    ...changeVoiceTool.function,
    description: '用户要求切换本地音色、方言或模仿本人时调用。按用户原话指定目标。',
    parameters: {
      type: 'object',
      properties: {
        target: { type: 'string', description: '预设编号、音色描述、previous、other_gender 或 clone（本人声音）。' },
        style_instruct: { type: 'string', description: '可选，简短的语气或语速要求。' },
        spoken_reply: { type: 'string', description: '可省略，切换成功后可用新声音作简短确认。' },
      },
      required: ['target'],
    },
  },
};

export const localVoiceMenu = LOCAL_VOICES.map(v => `${v.label}（ID=${v.id}，${v.styles.slice(0, 2).join('')}${v.gender}声）`).join('、');

export function localVoiceById(id: string, cloneProfileId?: string): Voice | undefined {
  if (id === 'clone' || (cloneProfileId && id === `clone:${cloneProfileId}`) || (!cloneProfileId && id.startsWith('clone:'))) {
    const pid = cloneProfileId ?? (id.startsWith('clone:') ? id.slice(6) : 'session');
    return { id: `clone:${pid}`, label: '你的声音', gender: '男', styles: ['本人复刻'], aliases: ['clone', '模仿我的声音'] };
  }
  return LOCAL_VOICES.find(v => v.id === id);
}

const SELF_REF_SRC = '(?:我自己|我本人|用户自己|用户本人|当前用户(?:自己|本人)?|本人自己|我|本人|自己|用户)';
const CLONE_TARGET_REF_SRC = `(?:${SELF_REF_SRC}|(?:你|您)(?:自己|本人)?)`;
const ROLE_NOUN_SRC = '(?:讲解员|导览员|导游|解说员|解说|播音员|播音|主持人|主播|配音员|老师|讲师|教授|专家|学者|客服|助手|助理|管家|考官)';
const VOICE_HINT_RE = new RegExp(`声音|音色|嗓音|声线|男声|女声|男生|女生|换声|变声|换回|刚才那个|上一个|换一个|换个|讲解员|导览员|解说员|播音员|严肃|专业|严谨|稳重|正式|模仿|学(?:你|您|${SELF_REF_SRC})|(?:${SELF_REF_SRC}).*(?:声音|音色|嗓音|声线|说话)|复刻|克隆|老爷爷|长者|大爷|小朗|小柔|川哥|京哥|四川话|成都话|川味|北京话|京味|京腔|方言|vivi|vivian|serena|ryan|eric|dylan|uncle|小何|小河|小禾|思思|丝丝|云舟|云州|阿虎|梓辛|子欣|温柔|爽快|活泼|沉稳|醇厚|温厚|阳光|少年`, 'iu');

const EXTRA_LOCAL_VOICE_STYLES: Record<string, readonly string[]> = {
  '0': ['清亮', '明亮', '甜美', '元气', '灵动', '活泼', '有趣', '生动', '年轻', '清新', '欢快', '热情'],
  '1': ['慈祥', '睿智', '沉厚', '老成'],
  '2': ['知性', '细腻', '舒缓', '治愈', '体贴', '温婉'],
  '3': ['严肃', '专业', '严谨', '正式', '稳重', '庄重', '成熟', '磁性', '低沉', '大气', '理性', '干练', '权威', '深沉', '端庄', '标准'],
  '4': ['热情', '幽默', '接地气', '巴适'],
  '5': ['局气', '豪爽', '地道'],
};

function escapeRe(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function matchesVoiceStyle(candidate: string, styles: readonly string[]): boolean {
  if (!candidate || styles.length === 0) return false;
  const toks = styles.map(s => escapeRe(s.toLowerCase())).sort((a, b) => b.length - a.length);
  const tokAlt = `(?:${toks.join('|')})`;
  return new RegExp(`^${tokAlt}(?:(?:又|且|而|和|与|、|的|一点|点)*${tokAlt})*$`, 'u').test(candidate);
}

/** Only hold streaming TTS when the user's turn could plausibly ask for a voice switch. */
export function mayRequestVoiceChange(text: string) {
  return VOICE_HINT_RE.test(text) || /性别|异性|小v|清透|轻盈|邻家|温和|温润/iu.test(text);
}

function defaultLocalId(gender: string) {
  return gender === '男' ? '3' : '0';
}



const CLONE_QUERY_RE = new RegExp(
  `^(?:clone|user_voice|my_voice|(?:模仿|复刻|克隆)(?:${CLONE_TARGET_REF_SRC}(?:的?(?:声音|嗓音|声线|音色))?)?(?:说话|聊天)?|学${CLONE_TARGET_REF_SRC}(?:说话|聊天|的?(?:声音|嗓音|声线|音色))?|(?:用|换成?)?${CLONE_TARGET_REF_SRC}的?(?:声音|嗓音|声线|音色)(?:说话|聊天)?)$`,
  'iu',
);

export function resolveLocalVoice(
  target: unknown,
  current: string,
  previous: string | undefined,
  opts: { cloneProfileId: string; cloneReady: boolean; cloneConsent?: boolean },
): VoiceResult {
  const rawKey = typeof target === 'string' ? target.trim().toLowerCase() : '';
  const stripped = rawKey
    .replace(/^(?:请|麻烦|帮我|给我|现在|再)?(?:切换|换|改|变|用|来)(?:成|到|为|回)?(?:一个|个|一种|种)?/u, '')
    .replace(/[。！!？?，,\s]+$/gu, '')
    .trim();

  if (rawKey === 'clone' || rawKey === `clone:${opts.cloneProfileId.toLowerCase()}` || CLONE_QUERY_RE.test(rawKey) || CLONE_QUERY_RE.test(stripped)) {
    if (opts.cloneConsent === false) return { reason: '请先打开五秒声音复刻授权。' };
    if (!opts.cloneReady) {
      return { reason: '我还在认真记你的声音特征呢，再跟我自然聊两句攒够五秒清晰语音，就能模仿你的声音说话啦。' };
    }
    const cloneVoice = localVoiceById('clone', opts.cloneProfileId)!;
    if (current === cloneVoice.id) return { reason: '现在已经在用模仿你的声音说话啦。' };
    return { voice: cloneVoice };
  }

  const EN_VOICE_MAP: Record<string, string> = {
    sichuan: '4', sichuan_male: '4', chengdu: '4', chengdu_male: '4',
    beijing: '5', beijing_male: '5',
    grandpa: '1', bookstore_grandpa: '1', elder: '1', old_man: '1',
    mandarin_male: '3', male_default: '3',
    gentle_female: '2', female_default: '0',
  };
  const normStripped = stripped.replace(/(?:声音|音色|嗓音|声线)$/u, '').replace(/的$/u, '').trim();
  const isPrevious = rawKey === 'previous' || /^(?:上一个|刚才那个|刚才|原来|之前)$/u.test(normStripped);
  const isOtherGender = rawKey === 'other_gender' || /^(?:另一个性别|别的性别|其他性别|异性)$/u.test(normStripped);
  let voice = LOCAL_VOICES.find(v => v.id === rawKey || v.id === EN_VOICE_MAP[rawKey]);
  if (isPrevious) {
    if (!previous) return { reason: '还没有上一个声音可以换回。' };
    voice = localVoiceById(previous, opts.cloneProfileId);
    if (voice?.id.startsWith('clone:') && !opts.cloneReady) return { reason: '上一个复刻声音尚未就绪。' };
  } else if (isOtherGender) {
    if (current.startsWith('clone:')) return { reason: '当前正在模仿你的声音，请直接指定换成男声或女声。' };
    const active = LOCAL_VOICES.find(v => v.id === current);
    if (!active) return { reason: '当前音色的性别未知，请指定男声或女声。' };
    const wantGender = active.gender === '男' ? '女' : '男';
    voice = localVoiceById(defaultLocalId(wantGender));
  } else if (!voice) {
    const exactAlias = LOCAL_VOICES.find(v => v.aliases.some(a => a.toLowerCase() === stripped || a.toLowerCase() === normStripped));
    if (exactAlias) {
      voice = exactAlias;
    } else {
      const description = stripped
        .replace(/^(?:一个|个|一种|种|一位|位)(?=.+)/u, '')
        .replace(/^(?:地道|正宗|纯正)的?|^(?:标准|自然)的(?=.+)/u, '')
        .replace(/(?:的)?(?:声音|音色|嗓音|声线|口音|说话|聊天)$/u, '')
        .replace(new RegExp(`(?:的)?${ROLE_NOUN_SRC}$`, 'u'), '')
        .replace(/的$/u, '')
        .replace(/^male$/, '男').replace(/^female$/, '女');
      const genderSuffix = description.match(/(男|女)(?:生|性|声|人)?$/u);
      const gender = genderSuffix?.[1];
      const styleOrName = description
        .slice(0, genderSuffix?.index ?? description.length)
        .replace(new RegExp(`(?:的)?${ROLE_NOUN_SRC}$`, 'u'), '')
        .replace(/(?:一点|点)?的?$/u, '')
        .trim();

      if (!styleOrName && gender) {
        voice = localVoiceById(defaultLocalId(gender));
      } else if (styleOrName) {
        const matches = LOCAL_VOICES.filter(v => {
          if (gender && v.gender !== gender) return false;
          const lbl = v.label.toLowerCase();
          const dialectBase = v.dialect?.replace(/话$/, '').toLowerCase();
          const allStyles = [...v.styles, ...(EXTRA_LOCAL_VOICE_STYLES[v.id] ?? [])];
          return lbl === styleOrName
            || v.aliases.some(a => a.toLowerCase() === styleOrName || a.toLowerCase() === stripped)
            || matchesVoiceStyle(styleOrName, allStyles)
            || (!!v.dialect && (styleOrName === v.dialect.toLowerCase() || styleOrName === dialectBase));
        });
        voice = matches.find(v => v.id !== current) ?? matches[0];
      }
    }
  }

  if (!voice) {
    const names = LOCAL_VOICES.map(v => v.label + (v.dialect ? `（${v.dialect}）` : '')).join('、');
    return { reason: `目前本地支持${names}，以及聊满几秒后模仿你本人的声音，暂不支持复刻外部名人声音。` };
  }
  if (voice.id === current) return { reason: `现在已经是${voice.label}的声音了。` };
  return { voice };
}

/**
 * Extract a plain-text voice switch / imitation claim emitted by small local LLMs
 * when they forget to emit a structured `<tool_call>` (e.g. "调用成功，现在是四川话男声",
 * "抱歉让你久等了，已经换成周杰伦的声音了", "现在在模仿你的声音").
 */
export function extractClaimedLocalVoiceSwitch(fullText: string): { target: string; spokenReply?: string } | null {
  const trimmed = fullText.trim();
  if (!trimmed) return null;

  const patterns = [
    /^(?:工具)?调用成功[，,。！!：:\s]*(?:我?(?:现在)?(?:已经|已)?(?:为您|帮你|给你)?(?:(?:切换|换|改|变)(?:成|为|到)了?|是|用|在))?\s*([^，,。！!？?；;]+?)(?:的声音|的音色|的嗓音|的声线|说话|聊天|啦|了)*(?:[，,。！!？?；;]\s*(.*))?$/su,
    /(?:^|[，,。！!？?；;\s])(?:我?(?:现在)?(?:已经|已)(?:为您|帮你|给你)?(?:切换|换|改|变)(?:成|为|到)了?)\s*([^，,。！!？?；;]+?)(?:的声音|的音色|的嗓音|的声线|说话|聊天|啦|了)*(?:[，,。！!？?；;]\s*(.*))?$/su,
    /(?:^|[，,。！!？?；;\s])(?:(?:现在|目前)我?(?:已经|已)?在?|我(?:现在)?(?:已经|已)在)\s*((?:模仿|复刻|克隆)[^，,。！!？?；;]+?)(?:说话|聊天|啦|了)*(?:[，,。！!？?；;]\s*(.*))?$/su,
    /(?:^|[，,。！!？?；;\s])(?:我(?:现在)?是|现在我是|现在是)\s*([^，,。！!？?；;]+?)(?:的声音|的音色|的嗓音|的声线)[啦了]*(?:[，,。！!？?；;]\s*(.*))?$/su,
  ];

  for (const pat of patterns) {
    const m = trimmed.match(pat);
    if (m) {
      const target = m[1].trim();
      const reply = m[2]?.trim() || undefined;
      if (target) return { target, spokenReply: reply };
    }
  }
  return null;
}

const CONTRAST_CONJ_SRC = '(?:但是|但|不过|只是|可是|然而|而(?!且))';
const PAUSE_INTERJ_SRC = '(?:等一下|等一等|等等|等会儿|等会|等一会儿|等一会|稍等一下|稍等)';
const NOW_ADV_SRC = '(?:现在|目前|眼下|当前|此刻|这会儿|这会|今天|今日|今晚|今儿|这次|这回|这一轮|这轮|本轮|先|暂时|暂且|还是|立刻|马上|赶紧|直接)';

const NEGATED_CLAUSE_RE = /(?:(?<![能可好行要愿想])不\s*(?:希望|想|要|用|必|准|能|许|愿|喜欢|需要|应该|可以|行|让|该|再|去|换|切|改|变|模仿|复刻|克隆|使用)|没(?:让你|叫你|要你|有让你)|无须|无需|禁止|停止|取消|拒绝|切勿|请勿|未授权|(?<![性识告差特区级个类分判辨])别(?![的人]))/u;
const BARE_RETRACT_RE = new RegExp(
  `^(?:(?:${CONTRAST_CONJ_SRC}|${PAUSE_INTERJ_SRC}|${NOW_ADV_SRC}|那|那就|那么|干脆|要不)[，,\\s]*)*(?:(?:算了|算了吧|还是算了)\\s*(?:不用了|不要了|不换了|别换了|别模仿了|不模仿了)?|不用了|不要了|别用了|先不用|先不要|保持原样|保持不变|不换了|别换了|不用换了|不模仿了|别模仿了|不用模仿了|恢复原样)[吧啦呀啊嘛哦]*$`,
  'u',
);
const EVALUATIVE_COMMENT_RE = new RegExp(
  `^(?:(?:${CONTRAST_CONJ_SRC}|${PAUSE_INTERJ_SRC}|其实|说实话|老实说|坦白说|讲真|总|只是|就是|还是|却|倒|反而)[，,\\s]*)*(?:这|那|这样|那样|还|真的?|太|很|挺|好|有点|有些|非常|十分|实在|简直|真是|会|容易|是|我|让人)?\\s*(?:让我|使我|叫我|让人|使人|令人|叫人|(?:觉得|感到|感觉|听着|听起来)?\\s*(?:很|太|挺|好|有点|有些|非常|实在|不太|不)?\\s*(?:不舒服|不自在|不习惯|听不惯|受不了|尴尬|难受|讨厌|反感|别扭|奇怪|古怪|吓人|渗人|瘆人|假|生硬|违和)|吓到我|吓死我|不礼貌|不合适|不妥|违法|违规|侵权|挺像|真像|很像|太像|不像|一模一样)`,
  'u',
);
const BARE_PAUSE_RE = new RegExp(`^${PAUSE_INTERJ_SRC}$`, 'u');
const LEADING_CONJ_RE = new RegExp(`^(?:${CONTRAST_CONJ_SRC}[，,\\s]*)+`, 'u');
const PAUSE_PREFIX_RE = new RegExp(`^(?:${PAUSE_INTERJ_SRC}[，,\\s]*)+`, 'u');
const STANDALONE_CONJ_OR_PAUSE_PREFIX_RE = new RegExp(`^(?:${CONTRAST_CONJ_SRC}|${PAUSE_INTERJ_SRC})(?:\\s+(?:${CONTRAST_CONJ_SRC}|${PAUSE_INTERJ_SRC}))*$`, 'u');
const EXPLICIT_CONDITIONAL_RE = /(?:如果|假如|要是|倘若|万一|一旦|只要|只有|除非|假设|倘使|若是|^若|^(?:待|等到|直到|直至).+|当.*(?:时|后|的时候)|(?:的时候|之时|之前|之后|以前|以后)$|^(?:在|下次|以后|将来|日后|改天).*(?:时|后)$)/u;
const CONDITIONAL_BREAK_RE = new RegExp(`^(?:${PAUSE_INTERJ_SRC}[，,\\s]*)*${CONTRAST_CONJ_SRC}(?:[，,\\s]+(?:${CONTRAST_CONJ_SRC}|${PAUSE_INTERJ_SRC}))*\\s*(?:是\\s*)?${NOW_ADV_SRC}`, 'u');
const ADVERSATIVE_HEAD_RE = new RegExp(`^(?:${PAUSE_INTERJ_SRC}[，,\\s]*)*${CONTRAST_CONJ_SRC}\\s*`, 'u');
const CLONE_REVOKE_TOPIC_RE = new RegExp(`(?:模仿|复刻|克隆|学${SELF_REF_SRC}|${SELF_REF_SRC}的?(?:声音|音色|嗓音|声线))`, 'u');
const PAIRED_QUOTED_SPAN_RE = /“[^“”]*”|‘[^‘’]*’|「[^「」]*」|『[^『』]*』|《[^《》]*》|〈[^〈〉]*〉|【[^【】]*】|"[^"]*"|(?<![A-Za-z])'[^']*'(?![A-Za-z])/gu;
const UNCLOSED_QUOTED_SPAN_RE = /(?:[“‘「『《〈【]|(?<![A-Za-z])["']).*$/su;
const QUOTED_WAIT_SPEECH_RE = new RegExp(`^(?:(?:${CONTRAST_CONJ_SRC}|${PAUSE_INTERJ_SRC})[，,\\s]*)*(?:等|稍等|待|等到|直到|直至).*?(?<![学替帮给陪跟向对让叫使])(?:我|你|他|她|用户)\\s*(?:说(?!话)|讲.*?(?:句话|台词|口令|词|字)|讲到|说到|喊|念到|读到|提到|问|发口令|示意)`, 'u');
const AFTER_PAUSE_CONDITION_EVENT_RE = /^(?:(?:看到|听到|等到|念到|读到|说到|讲到)|(?:我|你|他|她|用户)\s*(?:说(?!话)|讲(?!个|一个|段|一段|故事|笑话|段子)|看到|听到|念到|读到|喊|提到|问|发口令|示意|点头|摇头|挥手|招手|举手|确认|同意|允许|授权|拍手|开口))/u;

function classifyQuotedInner(inner: string): string {
  if (!/[。！!？?；;\n]/u.test(inner)) {
    const parts = inner.split(/[，,、]+/u).map(s => s.trim()).filter(Boolean);
    if (parts.some(p => CLONE_REVOKE_TOPIC_RE.test(p) && !NEGATED_CLAUSE_RE.test(p))) {
      return '〖本人声纹复刻项〗';
    }
  }
  return '〖引语〗';
}

function maskQuotedSpans(text: string): string {
  let cur = text;
  for (let pass = 0; pass < 4; pass++) {
    const next = cur.replace(PAIRED_QUOTED_SPAN_RE, m => classifyQuotedInner(m.slice(1, -1)));
    if (next === cur) break;
    cur = next;
  }
  return cur.replace(UNCLOSED_QUOTED_SPAN_RE, m => classifyQuotedInner(m.slice(1)));
}
const NON_COMMAND_CLAUSE_RE = /(?:听不到|听不见|听不清|没听到|没有声音|没声音|声音太小|声音太大|声音很卡|回声|杂音|噪音|怎么排查|怎么回事|怎么调|为什么|为何|的时候|时为什么|好听吗|是谁|(?:刚才|上次|之前|刚刚|昨天|前天|上次你|那天)\s*(?:你)?\s*(?:模仿|复刻|克隆|换|切|用)|(?:很像|挺像|真像|不像|挺好听|很好玩|吓到|吓人|不舒服|不自在|不习惯|听不惯|受不了|尴尬|难受|讨厌|反感|奇怪|古怪|别扭|不好听|难听|不合适|不妥|不太好|让我|使我|叫我|让人|使人|令人|叫人|征得|同意|允许|授权|违法|违规|侵权|不礼貌|的原理|的方法|的技术|的原因)|听说)/u;
const CMD_PREFIX_SRC = `^(?:(?:${CONTRAST_CONJ_SRC}|${PAUSE_INTERJ_SRC}|${NOW_ADV_SRC}|算了吧|算了|还是算了|那|那就|那么|要不|不如|干脆|或者|另外|顺便|然后|接着|接下来|再)[，,\\s]*)*(?:(?:请|麻烦|劳驾|拜托)[，,\\s]*)*(?:(?:你|小v)[，,\\s]*)*(?:(?:${NOW_ADV_SRC}|再)[，,\\s]*)*(?:(?:能不能|可不可以|能否|可否|能|可以)[，,\\s]*)*(?:(?:请|麻烦|帮我|给我|替我|为我|把(?:你的|当前的)?(?:声音|音色|嗓音|声线)?)[，,\\s]*)*(?:我)?\\s*`;

const PERF_MOD_SRC = '(?:并|并且|然后|再|顺便|温和地|温柔地|开心地|热情地|沉稳地|自然地|慢点|慢慢地|大声点|小声点|好好)';
const PERF_ADDR_SRC = '(?:跟我|陪我|向我|给我|替我|为我们|给我们|给大家|向大家|对我)';
const PERF_VERB_SRC = '(?:说话|说说话|聊天|聊聊天|聊两句|聊几句|聊会儿?天?|说两句|说几句|来两句|来几句|打个招呼|打招呼|问个好|问候一下|介绍一下(?:你自己|自己)?|自我介绍(?:一下)?|做个自我介绍|回答(?:一下|我|问题|这个问题)?|回复(?:一下|我)?|讲解(?!员)|讲讲|讲(?!解|师)|说说|(?<!解)说(?!员)|聊聊|聊|唱唱|唱|哼|念念|念|读读|读|朗读|播报|(?<!主)播(?!音)|背诵|背|配音(?!员)|配(?!音)|来(?:一段|一首|一个|一篇|一条|两句|几句|个|段|首))';
const PERF_QUANT_SRC = '(?:一下|一下子|一点|点儿?|个|一个|段|一段|首|一首|篇|一篇|条|一条|句|一句|两句|几句|声|一声|支|一支|曲|一曲|则|一则|封|一封|本|一本|章|一章|节|一节|遍|一遍|这段|那段|这篇|那篇|这首|那首|这条|那条|这句|那句|这个|那个)';
const PERF_OBJ_SRC = '(?:故事|睡前故事|童话|寓言|笑话|冷笑话|段子|相声|评书|快板|顺口溜|绕口令|谜语|新闻|早报|晚报|快讯|简讯|消息|通知|公告|广播|天气|天气预报|文章|美文|散文|小说|文字|文本|课文|古文|文言文|诗词|古诗|唐诗|宋词|诗歌|诗|现代诗|歌词|歌|儿歌|民歌|山歌|歌曲|曲子|小曲|戏|京剧|台词|独白|旁白|对白|稿子|稿件|演讲稿|发言稿|主持词|祝福|祝福语|贺词|吉祥话|早安|晚安|早上好|晚上好|下午好|你好|谢谢|再见|生日快乐|新年快乐|句子|短句|名言|金句|话|普通话|方言|四川话|成都话|北京话|内容|重点|总结|摘要|书|信|日记|菜单|问题|招呼)';
const ALLOWED_CMD_TAIL_RE = new RegExp(
  `^(?:${PERF_MOD_SRC}?\\s*(?:用[^，,。！!？?；;\\s]{1,10})?\\s*${PERF_ADDR_SRC}?\\s*${PERF_VERB_SRC}\\s*(?:${PERF_QUANT_SRC}\\s*){0,2}${PERF_OBJ_SRC}?|${PERF_MOD_SRC}?\\s*${PERF_ADDR_SRC}\\s*${PERF_VERB_SRC}\\s*[^，,。！!？?；;\\s]{1,18}|就好|就行|就可以|好吗|好不好|行吗|可以吗|[吧啦呢呀啊哦嘛了])*$`,
  'u',
);

function splitMergedSubClauses(sentText: string): string[] {
  const rawSubClauses = sentText.split(/[，,]+/u).map(s => s.trim()).filter(Boolean);
  const subClauses: string[] = [];
  for (let i = 0; i < rawSubClauses.length; i++) {
    let cur = rawSubClauses[i];
    while (STANDALONE_CONJ_OR_PAUSE_PREFIX_RE.test(cur) && i + 1 < rawSubClauses.length) {
      cur = `${cur} ${rawSubClauses[++i]}`;
    }
    subClauses.push(cur);
  }
  return subClauses;
}

function isConditionalAntecedent(
  sub: string,
  isQ: boolean,
  previous: string | undefined,
  opts: { cloneProfileId: string; cloneReady: boolean },
): boolean {
  const core = sub.trim().replace(LEADING_CONJ_RE, '').trim();
  if (!core || BARE_PAUSE_RE.test(core)) return false;
  if (EXPLICIT_CONDITIONAL_RE.test(core)) return true;
  if (/^(?:等|稍等).+/u.test(core)) {
    if (PAUSE_PREFIX_RE.test(core)) {
      const afterPause = core.replace(PAUSE_PREFIX_RE, '').trim();
      if (!afterPause) return false;
      if (AFTER_PAUSE_CONDITION_EVENT_RE.test(afterPause)) return true;
      if (isCancelClause(afterPause)) return false;
      return parseClauseVoiceIntent({ text: afterPause, isQuestion: isQ }, previous, opts) === null;
    }
    return true;
  }
  return false;
}
function isCancelClause(clause: string): boolean {
  const trimmed = clause.trim();
  if (!trimmed) return false;
  if (QUOTED_WAIT_SPEECH_RE.test(trimmed)) return false;
  if (BARE_RETRACT_RE.test(trimmed)) return true;
  if (NEGATED_CLAUSE_RE.test(trimmed) && new RegExp(`(?:声音|音色|嗓音|声线|男声|女声|方言|四川话|成都话|北京话|老爷爷|川哥|京哥|小v|小柔|小朗|模仿|复刻|克隆|学${SELF_REF_SRC}|换|切|改|变)`, 'iu').test(trimmed)) {
    return true;
  }
  if (EVALUATIVE_COMMENT_RE.test(trimmed)) return true;
  return false;
}

type ClauseVoiceIntent =
  | { type: 'cancel' }
  | { type: 'unsupported'; reason: string }
  | { type: 'clone' }
  | { type: 'previous' }
  | { type: 'other_gender' }
  | { type: 'specific'; voiceIds: string[] }
  | { type: 'gender'; gender: '男' | '女' }
  | { type: 'dialect' }
  | { type: 'any_switch' };

function analyzeUtteranceVoiceIntents(
  text: string,
  previous: string | undefined,
  opts: { cloneProfileId: string; cloneReady: boolean },
): { intents: ClauseVoiceIntent[]; active: Exclude<ClauseVoiceIntent, { type: 'cancel' }>[]; cloneRevoked: boolean } {
  const intents: ClauseVoiceIntent[] = [];
  let cloneRevoked = false;
  const maskedText = maskQuotedSpans(text);
  const sentenceRe = /([^。！!？?；;\n]+)([。！!？?；;\n]*)/gu;
  let sm: RegExpExecArray | null;
  while ((sm = sentenceRe.exec(maskedText)) !== null) {
    const sentText = sm[1].trim();
    const sentPunct = sm[2] || '';
    if (!sentText) continue;
    const sentIsQuestion = /[？?]/u.test(sentPunct);
    const subClauses = splitMergedSubClauses(sentText);
    let inConditional = false;
    for (let idx = 0; idx < subClauses.length; idx++) {
      const sub = subClauses[idx];
      const isQ = (idx === subClauses.length - 1 && sentIsQuestion) || /(?:吗|么)$/u.test(sub);
      if (inConditional && CONDITIONAL_BREAK_RE.test(sub)) {
        inConditional = false;
      }
      if (isCancelClause(sub)) {
        const cond = isConditionalAntecedent(sub, isQ, previous, opts);
        const brokeConditional = !inConditional || ADVERSATIVE_HEAD_RE.test(sub);
        if (brokeConditional && !cond) {
          inConditional = false;
          if (CLONE_REVOKE_TOPIC_RE.test(sub) || (EVALUATIVE_COMMENT_RE.test(sub) && CLONE_REVOKE_TOPIC_RE.test(sentText))) {
            cloneRevoked = true;
          }
        }
        intents.push({ type: 'cancel' });
        if (cond) inConditional = true;
        continue;
      }
      if (isConditionalAntecedent(sub, isQ, previous, opts)) {
        inConditional = true;
        continue;
      }
      if (inConditional) {
        const probe = parseClauseVoiceIntent({ text: sub, isQuestion: isQ }, previous, opts);
        if (probe && ADVERSATIVE_HEAD_RE.test(sub)) {
          inConditional = false;
          intents.push(probe);
          if (probe.type === 'clone') cloneRevoked = false;
        }
        continue;
      }
      const parsed = parseClauseVoiceIntent({ text: sub, isQuestion: isQ }, previous, opts);
      if (parsed) {
        intents.push(parsed);
        if (parsed.type === 'clone') cloneRevoked = false;
      }
    }
  }
  let active: Exclude<ClauseVoiceIntent, { type: 'cancel' }>[] = [];
  for (const it of intents) {
    if (it.type === 'cancel') active = [];
    else active.push(it);
  }
  if (active.some(i => i.type === 'clone')) cloneRevoked = false;
  return { intents, active, cloneRevoked };
}

function parseClauseVoiceIntent(
  clauseObj: { text: string; isQuestion: boolean },
  previous: string | undefined,
  opts: { cloneProfileId: string; cloneReady: boolean },
): ClauseVoiceIntent | null {
  const clause = clauseObj.text.trim();
  if (!clause) return null;
  if (isCancelClause(clause)) return { type: 'cancel' };
  if (NON_COMMAND_CLAUSE_RE.test(clause)) return null;

  if (clauseObj.isQuestion) {
    if (/(?:是不是|是在|正在|有没有|会不会|你会|你支持)/u.test(clause)) return null;
    if (!/(?:帮我|请|麻烦|能不能|可不可以|能否|可否|能换成|可以换成|能切到|可以切到)/u.test(clause)) return null;
  }

  const isUnsupported = (res: VoiceResult): res is { reason: string } =>
    'reason' in res && res.reason.startsWith('目前本地支持');
  const hasMaskedQuote = (s: string) => s.includes('〖');
  const SELF_NOUN_RE = new RegExp(`^${SELF_REF_SRC}$`, 'u');
  const GENERIC_MOD_RE = /^(?:个|一个|别的|其他|另一|另一个|新|不同|普通话)(?:的)?$/u;

  // 1. Revert to previous ("换回上一个声音", "换回去", or "换回小V" -> delegates specific name)
  const mRevert = clause.match(new RegExp(CMD_PREFIX_SRC + '(?:换回|切回|改回|变回)\\s*([^，,。！!？?；;\\s]*)', 'iu'));
  if (mRevert) {
    const rest = mRevert[1].replace(/^(?:去|来)/u, '').replace(/[吧啦呢呀啊哦嘛了]+$/u, '').trim();
    if (!rest || /^(?:上一个|刚才那个|刚才的|原来的|之前的)?(?:声音|音色|嗓音|声线)?$/u.test(rest)) {
      return { type: 'previous' };
    }
    if (hasMaskedQuote(rest)) return null;
    const sub = resolveLocalVoice(rest, '__none__', previous, opts);
    if ('voice' in sub) return { type: 'specific', voiceIds: [sub.voice.id] };
    if (isUnsupported(sub)) return { type: 'unsupported', reason: sub.reason };
  }
  if (new RegExp(CMD_PREFIX_SRC + '(?:切换|换|改|变|调|回到)(?:成|到|为)?\\s*(?:上一个|刚才那个|刚才的|原来的|之前的)(?:声音|音色|嗓音|声线)?', 'iu').test(clause)) {
    return { type: 'previous' };
  }

  // 2. Switch to other gender
  if (new RegExp(CMD_PREFIX_SRC + '(?:(?:切换|换|改|变|调)(?:成|到|为|个|一个)?\\s*(?:另一个性别|别的性别|其他性别|异性)(?:的?(?:声音|音色|嗓音|声线))?|异性(?:声音|音色))', 'iu').test(clause)) {
    return { type: 'other_gender' };
  }

  // 3. Imitate / clone ("模仿我的声音", "模仿周杰伦说话") — must start with command prefix AND end with valid imperative tail!
  const mImitate = clause.match(new RegExp(`${CMD_PREFIX_SRC}(?:模仿|复刻|克隆|学)\\s*([^，,。！!？?；;\\s]{1,18}?)(?:的?(?:声音|音色|嗓音|声线))?(?=(?:${PERF_MOD_SRC}|${PERF_ADDR_SRC}|${PERF_VERB_SRC}|就好|就行|就可以|好吗|好不好|行吗|可以吗|[吧啦呢呀啊哦嘛了]|$))(.*)$`, 'iu'));
  if (mImitate && ALLOWED_CMD_TAIL_RE.test(mImitate[2].trim())) {
    const who = mImitate[1].replace(/[吧啦呢呀啊哦嘛了说话聊天唱歌]+$/u, '').trim();
    if (SELF_NOUN_RE.test(who)) return { type: 'clone' };
    if (hasMaskedQuote(who)) return null;
    if (who && !GENERIC_MOD_RE.test(who) && !/^(?:你|您)/u.test(who)) {
      const res = resolveLocalVoice(who, '__none__', previous, opts);
      if ('voice' in res) return { type: 'specific', voiceIds: [res.voice.id] };
      if (isUnsupported(res)) return { type: 'unsupported', reason: res.reason };
    }
  }

  // 4. "<Verb> + <Target> + 的(声音|音色|嗓音|声线|...男声/女声/男生/女生/讲解员)" — anchored at both ends!
  const mPoss = clause.match(new RegExp(CMD_PREFIX_SRC + `(?:(?:切换|换|改|变|调)(?:成|到|为|个|一个)?|(?:想要|想听|要听|想用|要用|换成|切到|改成|变成|来个|来一个|来段|来一段|用))\\s*([^，,。！!？?；;\\s]{1,16}?)((?:的(?:[^，,。！!？?；;\\s]{0,6}?(?:(?:男|女)(?:声|生|性|人)?(?:${ROLE_NOUN_SRC})?|${ROLE_NOUN_SRC})(?:的?(?:声音|音色|嗓音|声线))?|声音|音色|嗓音|声线)))(.*)$`, 'iu'));
  if (mPoss && ALLOWED_CMD_TAIL_RE.test(mPoss[3].trim())) {
    const target = mPoss[1].trim();
    const suffix = mPoss[2];
    if (target && !/关于/u.test(target) && !hasMaskedQuote(target)) {
      if (SELF_NOUN_RE.test(target)) return { type: 'clone' };
      if (/^(?:你|您|自己默认)$/u.test(target)) return { type: 'specific', voiceIds: ['0'] };
      if (GENERIC_MOD_RE.test(target)) {
        if (/男/u.test(suffix)) return { type: 'gender', gender: '男' };
        if (/女/u.test(suffix)) return { type: 'gender', gender: '女' };
        return { type: 'any_switch' };
      }
      const targetRes = resolveLocalVoice(target, '__none__', previous, opts);
      const fullRes = resolveLocalVoice(target + suffix, '__none__', previous, opts);
      if (isUnsupported(fullRes) && (isUnsupported(targetRes) || /[男女]/u.test(suffix))) return { type: 'unsupported', reason: fullRes.reason };
      if ('voice' in fullRes) return { type: 'specific', voiceIds: [fullRes.voice.id] };
      if ('voice' in targetRes) return { type: 'specific', voiceIds: [targetRes.voice.id] };
    }
  }

  // 5. Explicit switch verb without "的声音" ("换成北京话男声", "请换成四川话", "换个男声", "换个声音")
  const mDirect = clause.match(new RegExp(CMD_PREFIX_SRC + '(?:(?:切换|换|改|变|调)(?:成|到|为)|(?:换|切|改|变)(?:一个|个|一种|种))\\s*([^，,。！!？?；;\\s]{1,28})$', 'iu'));
  if (mDirect) {
    const fullAfterVerb = mDirect[1].trim();
    const raw = fullAfterVerb
      .replace(new RegExp(`(?:${PERF_MOD_SRC}|${PERF_ADDR_SRC}|用|${PERF_VERB_SRC}).*$`, 'u'), '')
      .replace(/[吧啦呢呀啊哦嘛了]+$/u, '')
      .trim();
    const tail = fullAfterVerb.slice(raw.length).trim();
    if (!raw || hasMaskedQuote(raw) || !ALLOWED_CMD_TAIL_RE.test(tail)) return null;
    if (/^(?:(?:别的|其他|新|不同)的?)?(?:声音|音色|嗓音|声线)$/u.test(raw)) {
      return { type: 'any_switch' };
    }
    if (/^(?:(?:别的|其他|普通话)的?)?男(?:声|生|性|人)?$/u.test(raw)) return { type: 'gender', gender: '男' };
    if (/^(?:(?:别的|其他|普通话)的?)?女(?:声|生|性|人)?$/u.test(raw)) return { type: 'gender', gender: '女' };
    if (/^(?:方言|地方话)$/u.test(raw)) return { type: 'dialect' };
    if (SELF_NOUN_RE.test(raw) || /^(?:我|本人|自己)(?:自己|本人)?的?(?:声音|音色|嗓音|声线)$/u.test(raw)) {
      return { type: 'clone' };
    }
    const res = resolveLocalVoice(raw, '__none__', previous, opts);
    if ('voice' in res) return { type: 'specific', voiceIds: [res.voice.id] };
    if (isUnsupported(res)) return { type: 'unsupported', reason: res.reason };
  }

  if (new RegExp(CMD_PREFIX_SRC + '(?:换声|变声)$', 'iu').test(clause)) return { type: 'any_switch' };
  return null;
}

function resolveActiveIntents(
  text: string,
  previous: string | undefined,
  opts: { cloneProfileId: string; cloneReady: boolean },
): Exclude<ClauseVoiceIntent, { type: 'cancel' }>[] {
  return analyzeUtteranceVoiceIntents(text, previous, opts).active;
}

/**
 * Inspect clauses of the user's utterance for an explicit celebrity or unsupported voice target.
 */
export function findUnsupportedLocalVoiceReason(
  userText: string,
  _current: string,
  previous: string | undefined,
  opts: { cloneProfileId: string; cloneReady: boolean },
): string | null {
  const active = resolveActiveIntents(userText, previous, opts);
  const bad = active.find((i): i is { type: 'unsupported'; reason: string } => i.type === 'unsupported');
  return bad ? bad.reason : null;
}

export function resolveActiveCloneExitVoice(
  userText: string,
  state: { current: string; previous?: string; defaultSpeaker: string },
  opts: { cloneProfileId: string; cloneReady: boolean },
): Voice | null {
  if (!state.current.startsWith('clone:')) return null;
  const raw = userText.trim();
  if (!raw) return null;
  const { active, cloneRevoked } = analyzeUtteranceVoiceIntents(raw, state.previous, opts);
  if (!cloneRevoked) return null;

  const last = active.at(-1);
  if (last?.type === 'specific') {
    const v = LOCAL_VOICES.find(x => x.id === last.voiceIds[0]);
    if (v) return v;
  } else if (last?.type === 'gender') {
    const v = localVoiceById(defaultLocalId(last.gender));
    if (v) return v;
  } else if (last?.type === 'dialect') {
    const v = LOCAL_VOICES.find(x => !!x.dialect && x.id !== state.current);
    if (v) return v;
  }
  if (state.previous && !state.previous.startsWith('clone:')) {
    const prev = LOCAL_VOICES.find(x => x.id === state.previous);
    if (prev) return prev;
  }
  return LOCAL_VOICES.find(x => x.id === state.defaultSpeaker) ?? LOCAL_VOICES[0];
}

export function authorizeLocalVoiceSwitch(
  userText: string,
  voice: Voice,
  state: { current: string; previous?: string; defaultSpeaker?: string },
): { ok: true } | { ok: false; reason: string } {
  const raw = userText.trim();
  if (!raw) return { ok: false, reason: '请先指定要换的声音。' };

  const opts = { cloneProfileId: voice.id.startsWith('clone:') ? voice.id.slice(6) : 'session', cloneReady: true };
  const active = resolveActiveIntents(raw, state.previous, opts);

  if (active.length === 0) {
    if (state.current.startsWith('clone:') && !voice.id.startsWith('clone:')) {
      const exitVoice = resolveActiveCloneExitVoice(raw, { current: state.current, previous: state.previous, defaultSpeaker: state.defaultSpeaker ?? '0' }, opts);
      if (exitVoice) {
        return voice.id === exitVoice.id
          ? { ok: true }
          : { ok: false, reason: '目标音色与应恢复的声音不一致，未切换音色。' };
      }
    }
    return { ok: false, reason: '好的，保持当前声音不变。' };
  }

  const unsupported = active.find((i): i is { type: 'unsupported'; reason: string } => i.type === 'unsupported');
  if (unsupported) return { ok: false, reason: unsupported.reason };

  const intent = active.at(-1)!;
  switch (intent.type) {
    case 'clone':
      return voice.id.startsWith('clone:')
        ? { ok: true }
        : { ok: false, reason: '目标音色与模仿本人声音的指令不一致，未切换音色。' };
    case 'previous':
      if (!state.previous) return { ok: false, reason: '还没有上一个声音可以换回。' };
      return voice.id === state.previous
        ? { ok: true }
        : { ok: false, reason: '目标音色与上一个声音不一致，未切换音色。' };
    case 'other_gender': {
      const active = LOCAL_VOICES.find(v => v.id === state.current);
      return active && voice.id === defaultLocalId(active.gender === '男' ? '女' : '男')
        ? { ok: true }
        : { ok: false, reason: '当前无法按另一性别切换到该音色。' };
    }
    case 'specific':
      return intent.voiceIds.includes(voice.id)
        ? { ok: true }
        : { ok: false, reason: '目标音色与你指定的音色不一致，未切换音色。' };
    case 'gender':
      return voice.id === defaultLocalId(intent.gender)
        ? { ok: true }
        : { ok: false, reason: '目标音色与指定的性别标准音色不一致，未切换音色。' };
    case 'dialect':
      return !voice.id.startsWith('clone:') && !!voice.dialect
        ? { ok: true }
        : { ok: false, reason: '目标音色不是方言音色，未切换音色。' };
    case 'any_switch':
      return !voice.id.startsWith('clone:') && voice.id !== state.current
        ? { ok: true }
        : { ok: false, reason: '未切换到新的预设音色。' };
    default:
      return { ok: false, reason: '未收到切换音色的明确指令，保持当前声音不变。' };
  }
}
