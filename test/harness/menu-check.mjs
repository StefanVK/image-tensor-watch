// Checks the webview side of the context menu in a headless browser:
// right-click on a pixel, then the commands VS Code would send. Run after make.mjs.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

const page = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'out', 'harness', 'menu.html');
const browser = [process.env.BROWSER, 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].filter(Boolean).find(b => existsSync(b));
if (!browser) throw new Error('no Edge/Chrome found; set BROWSER');
const dom = execFileSync(browser, ['--headless=new', '--disable-gpu', '--window-size=1400,860', '--virtual-time-budget=8000',
  `--user-data-dir=${mkdtempSync(join(tmpdir(), 'iw-menu-'))}`, '--dump-dom', pathToFileURL(page).href], { encoding: 'utf8', maxBuffer: 256 << 20 });
const m = dom.match(/<pre id="menu-result">([\s\S]*?)<\/pre>/);
assert.ok(m, 'no menu result in page');
const r = JSON.parse(m[1].replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>'));
console.log(JSON.stringify(r, null, 1));

assert.equal(r.ctx.webviewSection, 'image');
assert.equal(r.ctx.preventDefaultContextMenuItems, true);
assert.equal(r.ctx.hasPixel, true);
assert.equal(r.ctx.hasImage, true);
assert.equal(r.rowCtx.webviewSection, 'item');
assert.equal(typeof r.rowCtx.expr, 'string');
const copies = r.posted.filter(p => p.type === 'copy').map(p => p.text);
// bgr pixel (x,y) = [x*4, y*5, 255 - x*4] in the demo; a command for another webview is ignored.
assert.equal(copies.length, 2);
const pos = copies[1].match(/^\((\d+), (\d+)\) /);
assert.ok(pos, copies[1]);
const [x, y] = [Number(pos[1]), Number(pos[2])];
const want = `${x * 4}, ${y * 5}, ${255 - x * 4}`;
assert.deepEqual(copies, [want, `(${x}, ${y}) ${want}`]);
const save = r.posted.find(p => p.type === 'savePng');
assert.ok(save && save.name === 'bgr' && save.png.startsWith('data:image/png;base64'), 'savePng not posted');
// Copy Image: either the browser clipboard worked, or the PNG is handed to the extension host.
const copied = r.posted.find(p => p.type === 'copyImage');
const notes = r.posted.filter(p => p.type === 'notify');
assert.ok((copied && copied.name === 'bgr' && copied.png.startsWith('data:image/png;base64')) || notes.some(n => /^Copied \d+×\d+ image/.test(n.text)), JSON.stringify(r.posted));
console.log('context menu: ok');
