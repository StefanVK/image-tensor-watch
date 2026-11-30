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
  `--user-data-dir=${mkdtempSync(join(tmpdir(), 'iw-menu-'))}`, '--dump-dom', pathToFileURL(page).href], { encoding: 'utf8' });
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
assert.equal(copies.length, 3);
const pos = copies[1].match(/^\((\d+), (\d+)\) /);
assert.ok(pos, copies[1]);
const [x, y] = [Number(pos[1]), Number(pos[2])];
const want = `${x * 4}, ${y * 5}, ${255 - x * 4}`;
assert.deepEqual(copies.slice(0, 2), [want, `(${x}, ${y}) ${want}`]);

// Copy Visible Values: one tab-separated block per channel, header "# bgr channel c (B), x a..b, y c..d".
const blocks = copies[2].trim().split('\n\n');
assert.equal(blocks.length, 3);
blocks.forEach((b, c) => {
  const [head, ...rows] = b.split('\n');
  const h = head.match(/^# bgr channel (\d) \((\w)\), x (\d+)\.\.(\d+), y (\d+)\.\.(\d+)$/);
  assert.ok(h, head);
  assert.equal(Number(h[1]), c);
  const [xa, xb, ya, yb] = h.slice(3).map(Number);
  assert.equal(rows.length, yb - ya + 1);
  rows.forEach((row, j) => {
    const vals = row.split('\t').map(Number);
    assert.equal(vals.length, xb - xa + 1);
    vals.forEach((v, i) => {
      const px = xa + i, py = ya + j;
      assert.equal(v, [px * 4, py * 5, 255 - px * 4][c]);
    });
  });
});
const notes = r.posted.filter(p => p.type === 'notify');
assert.ok(notes.some(n => n.level === 'info' && /^Copied \d+×\d+×3 values/.test(n.text)), JSON.stringify(notes));
// Copy Image: a headless browser has no clipboard access; it must fail with a helpful warning, or succeed.
assert.ok(notes.some(n => /image to the clipboard/.test(n.text)), JSON.stringify(notes));
const save = r.posted.find(p => p.type === 'savePng');
assert.ok(save && save.name === 'bgr' && save.png.startsWith('data:image/png;base64'), 'savePng not posted');
console.log('context menu: ok');
