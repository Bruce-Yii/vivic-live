import { isLoopbackUrl, type Config } from './config.ts';

type Rates = { hit: number; miss: number; output: number };
const flash = { hit: 0.04, miss: 2, output: 8 };
const pro = { hit: 0.30, miss: 9, output: 27 };
const local = { hit: 0, miss: 0, output: 0 };

export function llmRates(llm: Config['llm']): Rates | null {
  if (llm.offline || (isLoopbackUrl(llm.baseUrl) && llm.profile !== 'deepseek')) return local;
  const model = Object.hasOwn(llm.extraBody, 'model') ? llm.extraBody.model : llm.model;
  if (typeof model !== 'string') return null;
  if (/^deepseek-(?:flash|v4(?:\.1)?-flash(?:-(?:1017|vision-exp))?|chat|reasoner)$/i.test(model)) return flash;
  if (/^deepseek-v4-pro(?:-[a-z0-9][a-z0-9.-]*)?$/i.test(model)) return pro;
  return null;
}

// Inclusive Beijing calendar dates. Weekend make-up workdays stay off-peak.
const holidays = new Set<string>();
for (const [month, first, last] of [
  ['2026-01', 1, 3], ['2026-02', 15, 23], ['2026-04', 4, 6], ['2026-05', 1, 5],
  ['2026-06', 19, 21], ['2026-09', 25, 27], ['2026-10', 1, 7],
  ['2027-01', 1, 3], ['2027-02', 5, 13], ['2027-04', 3, 5], ['2027-05', 1, 5],
  ['2027-06', 9, 9], ['2027-09', 15, 15], ['2027-10', 1, 7],
] as const) {
  for (let d = first; d <= last; d++) holidays.add(month + '-' + String(d).padStart(2, '0'));
}

export function requestRates(cfg: Config, at: number): Rates | null {
  const rates = llmRates(cfg.llm);
  if (!rates || rates === local) return rates;
  const beijing = new Date(at + 8 * 3600_000);
  const day = beijing.toISOString().slice(0, 10);
  const hour = beijing.getUTCHours(), weekday = beijing.getUTCDay();
  const peak = weekday >= 1 && weekday <= 5 && ((hour >= 9 && hour < 12) || (hour >= 14 && hour < 18))
    && !holidays.has(day) && !cfg.extraDeepSeekHolidays.has(day);
  return peak ? rates : { hit: rates.hit / 2, miss: rates.miss / 2, output: rates.output / 2 };
}
