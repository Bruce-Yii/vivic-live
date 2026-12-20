/**
 * Tenant administration.
 *   node src/admin.ts keys create "客户名"   -> prints a new API key once
 *   node src/admin.ts keys list
 *   node src/admin.ts keys disable <tenant_id>
 *   node src/admin.ts usage [tenant_id]
 *   node src/admin.ts legacy migrate | rollback | assign-file <file_id> | assign-memory <user> [--merge | --keep-target | --use-legacy]
 */
import { list, loadConfig } from './config.ts';
import { notifyKeyDisabled } from './keyControl.ts';
import { Store } from './store.ts';

const cfg = loadConfig();
const store = new Store(cfg.dataDir);
const [group, cmd, arg, ...extra] = process.argv.slice(2);

function assignmentKey() {
  const explicit = process.env.LIVE_TARGET_API_KEY?.trim();
  const keys = [...new Set(explicit ? list(explicit) : cfg.apiKeys)];
  if (keys.length !== 1) throw new Error('请在 LIVE_TARGET_API_KEY 中指定一把密钥，或在 LIVE_API_KEYS 中仅配置一把密钥');
  return keys[0];
}

function memoryResolution(flag?: string) {
  switch (flag) {
    case undefined: return;
    case '--merge': return 'merge';
    case '--keep-target': return 'keep-target';
    case '--use-legacy': return 'use-legacy';
    default: throw new Error('请选择 --merge、--keep-target 或 --use-legacy');
  }
}

function legacyCommand() {
  if (!extra.length && arg === undefined && cmd === 'migrate') {
    const { mode, memoryConflicts } = store.migrateLegacyDefault(list(process.env.LIVE_PREVIOUS_API_KEYS), cfg.apiKeys);
    if (mode === 'unverified') throw new Error('历史归属未核实。请核对 LIVE_PREVIOUS_API_KEYS 与 LIVE_API_KEYS');
    console.log(mode);
    if (memoryConflicts.length) {
      console.log('以下用户的新旧记忆均已保留：', JSON.stringify(memoryConflicts));
      console.log('请逐项执行 legacy assign-memory <用户标识>，选择 --keep-target、--use-legacy 或 --merge。');
    }
  } else if (!extra.length && arg === undefined && cmd === 'rollback') {
    const key = process.env.LIVE_ROLLBACK_API_KEY?.trim() || cfg.apiKeys[0] || '';
    store.rollbackLegacyDefault(key, cfg.apiKeys);
    console.log('目标租户的文件、记忆和用量已归入 default');
  } else if (arg && ((cmd === 'assign-file' && !extra.length) || (cmd === 'assign-memory' && extra.length <= 1))) {
    const key = assignmentKey();
    const assigned = cmd === 'assign-file' ? store.assignLegacyFile(arg, key) : store.assignLegacyMemory(arg, key, memoryResolution(extra[0]));
    if (!assigned) throw new Error('旧租户中没有这条待归属的记录');
    console.log('已处理指定记录');
  } else {
    throw new Error('用法：legacy migrate | rollback | assign-file <文件编号> | assign-memory <用户标识> [--merge | --keep-target | --use-legacy]。密钥从环境变量读取');
  }
}

if (group === 'keys' && cmd === 'create' && arg) {
  const { id, key, name } = store.createKey(arg);
  console.log(`tenant ${id} (${name})\nAPI key (shown once): ${key}`);
} else if (group === 'keys' && cmd === 'list') {
  console.table(store.listKeys());
} else if (group === 'keys' && cmd === 'disable' && arg) {
  if (!store.disableKey(arg)) console.log('not found');
  else if (await notifyKeyDisabled(cfg.dataDir, arg)) console.log('disabled，网关已确认会话关闭');
  else console.log('disabled，网关未运行，已更新 SQLite');
} else if (group === 'trials') {
  const { InstallTrials } = await import('./installTrial.ts');
  const trials = new InstallTrials(store.db);
  if (cmd === 'list' && !arg) console.table(trials.list());
  else if (cmd === 'stats' && !arg) console.table(trials.stats());
  else if (cmd === 'disable' && arg && !extra.length) console.log(trials.disable(arg) ? 'disabled' : 'not found');
  else { console.error('trials list | stats | disable <id>'); process.exitCode = 1; }
} else if (group === 'usage') {
  console.table(store.usageSummary(cmd));
} else if (group === 'legacy') {
  try { legacyCommand(); }
  catch (err) { console.error((err as Error).message); process.exitCode = 1; }
} else {
  console.log('usage: node src/admin.ts keys create <name> | keys list | keys disable <tenant_id> | trials list | trials stats | trials disable <id> | usage [tenant_id] | legacy <command>');
}
