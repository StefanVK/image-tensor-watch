// Screenshots the harness scenarios with headless Edge/Chrome: node test/harness/shoot.mjs [scenario...]
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, mkdtempSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';

const dir = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'out', 'harness');
const browsers = [
  process.env.BROWSER,
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  '/usr/bin/google-chrome', '/usr/bin/chromium',
].filter(Boolean);
const browser = browsers.find(b => existsSync(b));
if (!browser) throw new Error('no Edge/Chrome found; set BROWSER');
const profile = mkdtempSync(join(tmpdir(), 'iw-shot-'));
const names = process.argv.slice(2).length ? process.argv.slice(2) : readdirSync(dir).filter(f => f.endsWith('.html')).map(f => f.slice(0, -5));
for (const n of names) {
  const png = join(dir, `${n}.png`);
  try {
    execFileSync(browser, ['--headless=new', '--disable-gpu', '--hide-scrollbars', '--window-size=1400,860', '--virtual-time-budget=4000',
      `--user-data-dir=${profile}`, `--screenshot=${png}`, pathToFileURL(join(dir, `${n}.html`)).href], { stdio: 'ignore' });
  } catch { /* the browser may exit non-zero after writing the screenshot */ }
  console.log(existsSync(png) ? png : `failed: ${n}`);
}
