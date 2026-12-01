// Checks tensor slicing in the webview (headless browser): Shift+wheel / wheel over a slider / PageUp
// step the index, trackpad deltas accumulate, plain wheel still zooms, hover shows the full index,
// channels-last toggle. Run after the torch e2e suite and make.mjs.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

const dir = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'out', 'harness');
const browser = [process.env.BROWSER, 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].filter(Boolean).find(b => existsSync(b));
if (!browser) throw new Error('no Edge/Chrome found; set BROWSER');

/** Runs a harness page's actions and returns its snapshots by step name. */
function run(name) {
  const page = join(dir, `${name}.html`);
  if (!existsSync(page)) throw new Error(`no ${name} page: run the torch e2e suite, then make.mjs`);
  const dom = execFileSync(browser, ['--headless=new', '--disable-gpu', '--window-size=1400,860', '--virtual-time-budget=10000',
    `--user-data-dir=${mkdtempSync(join(tmpdir(), 'iw-tensor-'))}`, '--dump-dom', pathToFileURL(page).href], { encoding: 'utf8', maxBuffer: 256 << 20 });
  const m = dom.match(/<pre id="tensor-result">([\s\S]*?)<\/pre>/);
  assert.ok(m, `no tensor result in ${name}`);
  const snaps = JSON.parse(m[1].replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>'));
  for (const s of snaps) console.log(`${s.step}:\n  ${s.views.map(v => `${v.title} | dims "${v.dims}" active ${v.active}${v.tiles ? ' TILES' : ''} | ${v.status} | ${v.right}`).join('\n  ')}`);
  return step => snaps.find(s => s.step === step).views;
}

let at = run('tensor-actions');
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

// Tile view over feat [64, 32, 32]: hover shows the tile's index, wheel scrolls, a click selects.
at = run('tile-actions');
assert.equal(at('tiles on')[0].tiles, true);
assert.match(at('tiles on')[0].status, /^64 slices along dim 0/);
const th = at('tile hover')[0].status.match(/^\[(\d+), (\d+), (\d+)\] {2}(-?[\d.e-]+)$/);
assert.ok(th, at('tile hover')[0].status);
const [tc, ty, tx, tv] = th.slice(1).map(Number);
assert.ok(Math.abs(tv - Math.sin(tx * (tc % 8 + 1) * 0.2) * Math.cos(ty * (Math.floor(tc / 8) + 1) * 0.2)) < 1e-4, `tile value ${tv}`);
assert.equal(at('tile scroll')[0].tiles, true);
assert.equal(at('tile selected')[0].tiles, false);
const picked = Number(at('tile selected')[0].title.match(/\[(\d+), :, :\]$/)[1]);
assert.ok(picked > 0 && picked < 64, `selected ${picked}`);
assert.equal(at('tiles esc')[0].tiles, false);
assert.match(at('tiles esc')[0].title, new RegExp(`\\[${picked}, :, :\\]$`));
// Auto range was switched on for the tensor only: an image shown next uses its type range again.
assert.equal(at('tiles on')[0].rangeMode, 'auto');
assert.match(at('switched to an image')[0].title, /^depth /);
assert.equal(at('switched to an image')[0].rangeMode, 'type');
console.log('tile view: ok');

// Tiles along dim 1 stay when the dim-0 slider moves; the tiles then show n = 1.
at = run('tile-nchw-actions');
assert.equal(at('tiles along dim 1')[0].tiles, true);
assert.equal(at('wheel over dim 0')[0].tiles, true);
assert.equal(at('wheel over dim 0')[0].active, '1');
assert.match(at('wheel over dim 0')[0].dims, /dim 01 \/ 2/);
const nh = at('hover tile')[0].status.match(/^\[(\d+), (\d+), (\d+), (\d+)\] {2}(\S+)$/);
assert.ok(nh, at('hover tile')[0].status);
assert.equal(Number(nh[1]), 1);
// The status shows 4 significant digits for large floats (1.001e6).
const want = Number(nh[1]) * 1000000 + Number(nh[2]) * 10000 + Number(nh[3]) * 100 + Number(nh[4]);
assert.ok(Math.abs(Number(nh[5]) - want) <= want * 1e-3, `${nh[5]} vs ${want}`);
console.log('tiles with other dimensions: ok');

// Zoomed-in tiles: the dim-0 slider (the tiled dimension) selects tile 30 and stays in the tile view.
at = run('tiles-zoom');
assert.equal(at('tiles zoomed in')[0].tiles, true);
// (the zoom in the status bar is refreshed on redraw / hover)
assert.ok(Number(at('hover')[0].right.match(/([\d.]+)%$/)[1]) > 1000, at('hover')[0].right);
assert.equal(at('slider to 30')[0].tiles, true);
assert.match(at('slider to 30')[0].title, /\[30, :, :\]$/);
// The tile under the view center after scrolling to it is tile 30.
assert.match(at('hover')[0].status, /^\[30, \d+, \d+\] {2}-?[\d.]+$/);
console.log('zoomed tiles: ok');

// Scroll bar: dragging the thumb and clicking the track scroll the tiles (no tile gets selected by the
// click, the view stays in tile mode); the selection follows into view, so the slider updates.
at = run('tiles-scroll');
const sel = step => Number(at(step)[0].title.match(/\[(\d+), :, :\]$/)[1]);
assert.equal(sel('zoomed'), 0);
assert.ok(sel('thumb dragged') > 0, `thumb drag: ${at('thumb dragged')[0].title}`);
assert.ok(sel('track clicked') > sel('thumb dragged'), `track click: ${at('track clicked')[0].title}`);
for (const st of ['thumb dragged', 'track clicked', 'wheel to top']) assert.equal(at(st)[0].tiles, true, st);
assert.match(at('thumb dragged')[0].dims, new RegExp(`dim 0${sel('thumb dragged')} / 64`));
assert.ok(sel('wheel to top') < sel('track clicked'), `wheel up: ${at('wheel to top')[0].title}`);
console.log('tile scroll bar: ok');

// Switching tensors keeps the tile view; a 2-D tensor (nothing to tile) shows as an image meanwhile.
at = run('mode-keep');
assert.equal(at('feat tiles')[0].tiles, true);
assert.match(at('nchw')[0].title, /^nchw /);
assert.equal(at('nchw')[0].tiles, true);
assert.match(at('mask (2-D)')[0].title, /^mask /);
assert.equal(at('mask (2-D)')[0].tiles, false);
assert.match(at('chw')[0].title, /^chw /);
assert.equal(at('chw')[0].tiles, true);
console.log('mode kept across tensors: ok');

// 3-D view: Shift+wheel steps the highlighted slice, Tiles replace it, Esc leaves.
at = run('stack3d-actions');
assert.equal(at('3d on')[0].stack, true);
assert.match(at('3d on')[0].status, /^64 slices along dim 0 in 3-D; highlighted: 0/);
assert.match(at('3d shift-wheel')[0].title, /\[2, :, :\]$/);
assert.match(at('3d shift-wheel')[0].status, /highlighted: 2/);
assert.equal(at('tiles replace 3d')[0].stack, false);
assert.equal(at('tiles replace 3d')[0].tiles, true);
assert.equal(at('3d esc')[0].stack, false);
assert.equal(at('3d esc')[0].tiles, false);
console.log('3-D view: ok');

// Tiles -> 3D -> Tiles: the zoom is kept (3D shows the same screen size per element).
at = run('mode-zoom');
const pct = v => Number(v.right.match(/([\d.]+)%/)[1]);
assert.equal(at('tiles zoomed')[0].tiles, true);
assert.equal(at('3d')[0].stack, true);
assert.equal(at('tiles again')[0].tiles, true);
assert.ok(Math.abs(pct(at('tiles again')[0]) / pct(at('tiles zoomed')[0]) - 1) <= 0.01, `${at('tiles zoomed')[0].right} vs ${at('tiles again')[0].right}`);
console.log('mode switch keeps zoom: ok');

at = run('mode-keep-3d');
assert.equal(at('feat 3d')[0].stack, true);
assert.equal(at('nchw')[0].stack, true);
assert.equal(at('mask (2-D)')[0].stack, false);
assert.equal(at('chw')[0].stack, true);
console.log('3-D mode kept across tensors: ok');
