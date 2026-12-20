// Local revocation mailboxes. Each gateway owns a private directory and acknowledges
// a unique request by unlinking it only after its matching sessions have closed.
import { randomUUID } from 'node:crypto';
import { lstatSync, mkdtempSync, readdirSync, rmSync, unlinkSync, unwatchFile, watchFile, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const gatewayName = /^\.key-control-(\d+)-[a-zA-Z0-9]+$/;
const requestName = /^(ten_[a-f0-9]{16})\.[a-f0-9-]{36}$/;

export function serveKeyControl(dataDir: string, revoke: (tenant: string) => Promise<void>) {
  const dir = mkdtempSync(join(dataDir, '.key-control-' + process.pid + '-')); // mode 0700
  const pending = new Set<string>();
  function scan() {
    for (const name of readdirSync(dir)) {
      const tenant = requestName.exec(name)?.[1];
      if (!tenant || pending.has(name)) continue;
      pending.add(name);
      void revoke(tenant).then(() => unlinkSync(join(dir, name)))
        .catch(err => console.error('租户撤销确认失败', err))
        .finally(() => pending.delete(name));
    }
  }
  watchFile(dir, { persistent: false, interval: 40 }, (stat) => { if (stat.isDirectory()) scan(); });
  // Also discover requests created while the OS was taking its first watch snapshot.
  const sweep = setInterval(scan, 2000).unref();
  const cleanup = () => {
    clearInterval(sweep);
    unwatchFile(dir);
    rmSync(dir, { recursive: true, force: true });
    process.off('exit', cleanup);
  };
  process.once('exit', cleanup);
  scan();
  return cleanup;
}

function running(pid: number) {
  try { process.kill(pid, 0); return true; }
  catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ESRCH') return false;
    throw err;
  }
}

export async function notifyKeyDisabled(dataDir: string, tenant: string): Promise<boolean> {
  const name = tenant + '.' + randomUUID();
  if (!requestName.test(name)) throw new Error('租户编号无效');
  const confirmations = await Promise.all(readdirSync(dataDir).map(async entry => {
    const match = gatewayName.exec(entry);
    if (!match) return false;
    const pid = Number(match[1]), dir = join(dataDir, entry);
    const stat = lstatSync(dir, { throwIfNoEntry: false });
    if (!stat || !running(pid)) return false;
    if (!stat.isDirectory() || stat.uid !== process.getuid?.() || (stat.mode & 0o077)) throw new Error('网关控制目录权限无效');
    const request = join(dir, name);
    try { writeFileSync(request, '', { flag: 'wx', mode: 0o600 }); }
    catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return false;
      throw err;
    }
    const deadline = Date.now() + 10_000;
    while (lstatSync(request, { throwIfNoEntry: false })) {
      if (!running(pid)) return false;
      if (Date.now() >= deadline) throw new Error('密钥已停用，网关尚未确认关闭会话');
      await delay(20);
    }
    return true;
  }));
  return confirmations.some(Boolean);
}
