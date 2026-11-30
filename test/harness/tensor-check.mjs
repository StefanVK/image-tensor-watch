// Checks tensor slicing in the webview (headless browser): Shift+wheel / wheel over a slider / PageUp
// step the index, trackpad deltas accumulate, plain wheel still zooms, hover shows the full index,
// channels-last toggle. Run after the torch e2e suite and make.mjs.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

const page = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'out', 'harness', 'tensor-actions.html');
if (!existsSync(page)) throw new Error('no tensor-actions page: run the torch e2e suite, then make.mjs');
const browser = [process.env.BROWSER, 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].filter(Boolean).find(b => existsSync(b));
if (!browser) throw new Error('no Edge/Chrome found; set BROWSER');
const dom = execFileSync(browser, ['--headless=new', '--disable-gpu', '--window-size=1400,860', '--virtual-time-budget=10000',
  `--user-data-dir=${mkdtempSync(join(tmpdir(), 'iw-tensor-'))}`, '--dump-dom', pathToFileURL(page).href], { encoding: 'utf8' });
const m = dom.match(/<pre id="tensor-result">([\s\S]*?)<\/pre>/);
assert.ok(m, 'no tensor result in page');
const snaps = JSON.parse(m[1].replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>'));
for (const s of snaps) console.log(`${s.step}:\n  ${s.views.map(v => `${v.title} | dims "${v.dims}" active ${v.active} | ${v.status} | ${v.right}`).join('\n  ')}`);
const at = step => snaps.find(s => s.step === step).views;

// nchw [2, 4, 24, 32]: index axes 0 and 1, the innermost (1) active by default.
assert.match(at('initial')[0].title, /^nchw {2}\[2, 4, 24, 32\] float32 {2}\[0, 0, :, :\]$/);
assert.equal(at('initial')[0].active, '1');
assert.match(at('initial')[0].right, /^tensor min 0 max 1\.0e6/); // whole-tensor auto range
assert.match(at('shift-wheel x3')[0].title, /\[0, 3, :, :\]$/);
assert.match(at('shift-wheel x2 more (clamped)')[0].title, /\[0, 3, :, :\]$/);
// Two small trackpad deltas (30 + 30 < 100) do not step.
assert.match(at('trackpad 2x30 (no step)')[0].title, /\[0, 3, :, :\]$/);
// Plain wheel over the dim-0 slider steps dim 0 and makes it active.
assert.match(at('wheel over dim 0')[0].title, /\[1, 3, :, :\]$/);
assert.equal(at('wheel over dim 0')[0].active, '0');
assert.match(at('PageUp (dim 0 active now)')[0].title, /\[0, 3, :, :\]$/);
// Plain wheel over the image zooms (seen in the status once the hover updates it), the slice stays.
const zoom = s => Number(s.right.match(/([\d.]+)%$/)[1]);
assert.ok(zoom(at('hover')[0]) > zoom(at('PageUp (dim 0 active now)')[0]), 'plain wheel should zoom');
assert.match(at('plain wheel zooms')[0].title, /\[0, 3, :, :\]$/);
// Hover: full index and the value n*1e6 + c*1e4 + y*100 + x.
const hv = at('hover')[0].status.match(/^\[(\d+), (\d+), (\d+), (\d+)\] {2}(\d+)$/);
assert.ok(hv, at('hover')[0].status);
const [n, c, y, x, v] = hv.slice(1).map(Number);
assert.deepEqual([n, c], [0, 3]);
assert.equal(v, n * 1000000 + c * 10000 + y * 100 + x);
// hwc_u8 [40, 60, 3]: channels last by default (no index axes); switching it off makes dim 0 an index axis.
assert.match(at('initial')[1].title, /^hwc_u8 {2}\[40, 60, 3\] uint8$/);
assert.equal(at('initial')[1].dims, 'channels last');
assert.match(at('channels last off')[1].title, /\[0, :, :\]$/);
assert.match(at('channels last off')[1].dims, /dim 0.*0 \/ 40/);
console.log('tensor slicing: ok');
