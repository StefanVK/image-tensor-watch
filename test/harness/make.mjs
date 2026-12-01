// Builds standalone HTML pages that run the real webview bundle with a mocked VS Code API and
// image data dumped by the e2e suite (out/e2e/dump-*.json), for screenshots with a headless browser:
//
//   node test/harness/make.mjs            -> out/harness/<scenario>.html
//   msedge --headless --screenshot=x.png --window-size=1400,860 file:///.../out/harness/grid.html
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const dumpFile = ['dump-cppvsdbg.json', 'dump-lldb.json'].map(f => join(root, 'out', 'e2e', f)).find(existsSync);
if (!dumpFile) throw new Error('run the e2e suite first (npm run test:e2e)');
const dump = JSON.parse(readFileSync(dumpFile, 'utf8'));
// Tensors from the libtorch e2e suite (IW_SUITE=torch), if it ran.
const torchDump = ['dump-torch-cppvsdbg.json', 'dump-torch-lldb.json'].map(f => join(root, 'out', 'e2e', f)).find(existsSync);
const torchItems = torchDump ? JSON.parse(readFileSync(torchDump, 'utf8')) : [];
dump.push(...torchItems);
const torchIds = new Set(torchItems.map(d => d.id));
const js = readFileSync(join(root, 'dist', 'webview.js'), 'utf8');
const css = readFileSync(join(root, 'media', 'webview.css'), 'utf8');
const outDir = join(root, 'out', 'harness');
mkdirSync(outDir, { recursive: true });

const id = expr => dump.find(d => d.expr === expr)?.id;
const scenarios = {
  grid: {
    layout: '4', linked: false,
    views: [{ itemId: id('bgr') }, { itemId: id('ramp'), opts: { rangeMode: 'auto', channel: -1, colormap: 'viridis' } }, { itemId: id('frame') }, { itemId: id('mat'), opts: { rangeMode: 'auto', channel: -1, colormap: 'gray' } }],
  },
  zoom: {
    layout: '2h', linked: true,
    views: [{ itemId: id('bgr'), viewport: { cx: 6, cy: 4, scale: 64 } }, { itemId: id('gray'), viewport: { cx: 6, cy: 4, scale: 64 } }],
    hover: { view: 0, x: 0.45, y: 0.5 },
  },
  // Right-click a pixel and run the context-menu commands (checked by test/harness/menu-check.mjs).
  menu: {
    layout: '2h', linked: true,
    views: [{ itemId: id('bgr'), viewport: { cx: 6, cy: 4, scale: 64 } }, { itemId: id('gray'), viewport: { cx: 6, cy: 4, scale: 64 } }],
    hover: { view: 0, x: 0.45, y: 0.5 },
    menuTest: true,
  },
  // Pixel text: same image and zoom, panned to different places (decimals must match).
  cells: {
    layout: '4', linked: false,
    views: [
      { itemId: id('ramp'), viewport: { cx: 3, cy: 3, scale: 48 } },
      { itemId: id('ramp'), viewport: { cx: 40, cy: 30, scale: 48 } },
      { itemId: id('ramp'), viewport: { cx: 40, cy: 30, scale: 30 } },
      { itemId: id('mat'), viewport: { cx: 50, cy: 40, scale: 60 }, opts: { rangeMode: 'auto', channel: -1, colormap: 'gray' } },
    ],
  },
  float: {
    layout: '2v', linked: false,
    views: [
      { itemId: id('tensor'), viewport: { cx: 3, cy: 2.5, scale: 58 } },
      { itemId: id('kernel'), viewport: { cx: 8, cy: 8, scale: 30 }, opts: { rangeMode: 'auto', channel: -1, colormap: 'inferno' } },
    ],
  },
};

if (torchDump) {
  Object.assign(scenarios, {
    tensor: {
      torch: 'only', // screenshots: the libtorch sample's locals only
      layout: '2h', linked: false,
      views: [{ itemId: id('chw'), opts: { colormap: 'viridis' }, slice: { shape: [8, 48, 64], index: [5, 0, 0], active: 0, channelsLast: false } }, { itemId: id('hwc_u8') }],
      hover: { view: 0, x: 0.5, y: 0.5 },
    },
    'tensor-nchw': {
      torch: 'only', // screenshots: the libtorch sample's locals only
      layout: '2h', linked: false,
      views: [{ itemId: id('nchw'), slice: { shape: [2, 4, 24, 32], index: [1, 2, 0, 0], active: 1, channelsLast: false }, viewport: { cx: 4, cy: 3, scale: 70 } }, { itemId: id('big5'), opts: { colormap: 'turbo' } }],
    },
    tiles: {
      torch: 'only', // screenshots: the libtorch sample's locals only
      layout: '2h', linked: false,
      views: [
        { itemId: id('feat'), opts: { colormap: 'viridis' }, slice: { shape: [64, 32, 32], index: [13, 0, 0], active: 0, channelsLast: false, tiles: true } },
        { itemId: id('feat'), opts: { rangeMode: 'auto', colormap: 'turbo' }, slice: { shape: [64, 32, 32], index: [13, 0, 0], active: 0, channelsLast: false, view3d: true, defaultsApplied: true } },
      ],
      hover: { view: 0, x: 0.3, y: 0.3 },
    },
    // 3-D view (branch tensor-3d).
    stack3d: {
      torch: 'only', // screenshots: the libtorch sample's locals only
      layout: '2h', linked: false,
      views: [
        { itemId: id('feat'), opts: { rangeMode: 'auto', colormap: 'turbo' }, slice: { shape: [64, 32, 32], index: [20, 0, 0], active: 0, channelsLast: false, view3d: true, defaultsApplied: true } },
        { itemId: id('chw'), opts: { rangeMode: 'auto', colormap: 'viridis' }, slice: { shape: [8, 48, 64], index: [3, 0, 0], active: 0, channelsLast: false, view3d: true, defaultsApplied: true } },
      ],
    },
    'stack3d-actions': {
      torch: true,
      layout: '1', linked: true,
      views: [{ itemId: id('feat') }],
      actions: [
        { click: 'button[title^="Show the slices"]', view: 0 }, { snap: '3d on' },
        { wheel: 'canvas', view: 0, shift: true, deltaY: 100, times: 2 }, { snap: '3d shift-wheel' },
        { click: 'button[title^="Show all slices"]', view: 0 }, { snap: 'tiles replace 3d' },
        { click: 'button[title^="Show the slices"]', view: 0 }, { key: 'Escape', view: 0 }, { snap: '3d esc' },
      ],
    },
    // The 3-D mode is kept when another tensor is shown.
    'mode-keep-3d': {
      torch: 'only',
      layout: '1', linked: true,
      views: [{ itemId: id('feat') }],
      actions: [
        { click: 'button[title^="Show the slices"]', view: 0 }, { snap: 'feat 3d' },
        { clickItem: 'nchw' }, { snap: 'nchw' },
        { clickItem: 'mask' }, { snap: 'mask (2-D)' },
        { clickItem: 'chw' }, { snap: 'chw' },
      ],
    },
    // Tiles -> 3D -> Tiles keeps the zoom.
    'mode-zoom': {
      torch: true,
      layout: '1', linked: true,
      views: [{ itemId: id('feat') }],
      actions: [
        { click: 'button[title^="Show all slices"]', view: 0 }, { key: '+', view: 0 }, { key: '+', view: 0 },
        { hover: { view: 0, x: 0.5, y: 0.5 } }, { snap: 'tiles zoomed' },
        { click: 'button[title^="Show the slices"]', view: 0 }, { hover: { view: 0, x: 0.5, y: 0.5 } }, { snap: '3d' },
        { click: 'button[title^="Show all slices"]', view: 0 }, { hover: { view: 0, x: 0.5, y: 0.5 } }, { snap: 'tiles again' },
      ],
    },
    // Tile view interaction, checked by test/harness/tensor-check.mjs.
    'tile-actions': {
      torch: true,
      layout: '1', linked: true,
      views: [{ itemId: id('feat') }],
      actions: [
        { click: 'button[title^="Show all slices"]', view: 0 }, { snap: 'tiles on' },
        { hover: { view: 0, x: 0.5, y: 0.2 } }, { snap: 'tile hover' },
        { wheel: 'canvas', view: 0, deltaY: 400, times: 1 }, { snap: 'tile scroll' },
        { tap: { view: 0, x: 0.5, y: 0.5 } }, { snap: 'tile selected' },
        { click: 'button[title^="Show all slices"]', view: 0 }, { key: 'Escape', view: 0 }, { snap: 'tiles esc' },
        { clickItem: 'depth' }, { snap: 'switched to an image' },
      ],
    },
    // Zoomed-in tiles show values; the tiled dimension's slider scrolls its tile into view.
    'tiles-zoom': {
      torch: 'only',
      layout: '1', linked: true,
      views: [{ itemId: id('feat'), opts: { colormap: 'viridis' } }],
      actions: [
        { click: 'button[title^="Show all slices"]', view: 0 },
        { key: '+', view: 0 }, { key: '+', view: 0 }, { key: '+', view: 0 }, { snap: 'tiles zoomed in' },
        { wheel: 'dim0', view: 0, deltaY: 100, times: 30 }, { snap: 'slider to 30' },
        { hover: { view: 0, x: 0.5, y: 0.5 } }, { snap: 'hover' },
      ],
    },
    // Scroll bar: thumb drag and track clicks scroll; the selection (slider) follows into view.
    'tiles-scroll': {
      torch: 'only',
      layout: '1', linked: true,
      views: [{ itemId: id('feat'), opts: { colormap: 'viridis' } }],
      actions: [
        { click: 'button[title^="Show all slices"]', view: 0 }, { key: '+', view: 0 }, { snap: 'zoomed' },
        { ptr: { view: 0, steps: [['pointerdown', 1, -4, 0, 12], ['pointermove', 1, -4, 0, 212], ['pointerup', 1, -4, 0, 212]] } }, { snap: 'thumb dragged' },
        { ptr: { view: 0, steps: [['pointerdown', 1, -4, 1, -6], ['pointerup', 1, -4, 1, -6]] } }, { snap: 'track clicked' },
        { wheel: 'canvas', view: 0, deltaY: -100000, times: 1 }, { snap: 'wheel to top' },
      ],
    },
    // The view mode (tiles) is kept when another tensor is shown.
    'mode-keep': {
      torch: 'only',
      layout: '1', linked: true,
      views: [{ itemId: id('feat') }],
      actions: [
        { click: 'button[title^="Show all slices"]', view: 0 }, { snap: 'feat tiles' },
        { clickItem: 'nchw' }, { snap: 'nchw' },
        { clickItem: 'mask' }, { snap: 'mask (2-D)' },
        { clickItem: 'chw' }, { snap: 'chw' },
      ],
    },
    // Tiles along dim 1 of nchw: the dim-0 slider only changes the fixed index.
    'tile-nchw-actions': {
      torch: true,
      layout: '1', linked: true,
      views: [{ itemId: id('nchw'), slice: { shape: [2, 4, 24, 32], index: [0, 2, 0, 0], active: 1, channelsLast: false, tiles: true } }],
      actions: [
        { snap: 'tiles along dim 1' },
        { wheel: 'dim0', view: 0, deltaY: 100, times: 1 }, { snap: 'wheel over dim 0' },
        { hover: { view: 0, x: 0.3, y: 0.3 } }, { snap: 'hover tile' },
      ],
    },
    // Wheel / key / slider interaction, checked by test/harness/tensor-check.mjs.
    'tensor-actions': {
      torch: true,
      layout: '2h', linked: false,
      views: [{ itemId: id('nchw') }, { itemId: id('hwc_u8') }],
      actions: [
        { snap: 'initial' },
        { wheel: 'canvas', view: 0, shift: true, deltaY: 100, times: 3 }, { snap: 'shift-wheel x3' },
        { wheel: 'canvas', view: 0, shift: true, deltaY: 100, times: 2 }, { snap: 'shift-wheel x2 more (clamped)' },
        { wheel: 'canvas', view: 0, shift: true, deltaY: 30, times: 2 }, { snap: 'trackpad 2x30 (no step)' },
        { wheel: 'dim0', view: 0, deltaY: 100, times: 1 }, { snap: 'wheel over dim 0' },
        { key: 'PageUp', view: 0 }, { snap: 'PageUp (dim 0 active now)' },
        { wheel: 'canvas', view: 0, deltaY: -240, times: 1 }, { snap: 'plain wheel zooms' },
        { hover: { view: 0, x: 0.5, y: 0.5 } }, { snap: 'hover' },
        { click: '.dim-cl input', view: 1 }, { snap: 'channels last off' },
      ],
    },
  });
}

const theme = `
:root {
  --vscode-font-family: "Segoe UI", sans-serif; --vscode-font-size: 13px; --vscode-editor-font-family: Consolas, monospace;
  --vscode-foreground: #cccccc; --vscode-editor-background: #1e1e1e; --vscode-sideBar-background: #252526;
  --vscode-panel-border: #3c3c3c; --vscode-focusBorder: #007fd4; --vscode-descriptionForeground: #9d9d9d;
  --vscode-list-hoverBackground: #2a2d2e; --vscode-list-activeSelectionBackground: #04395e; --vscode-list-activeSelectionForeground: #fff;
  --vscode-dropdown-background: #3c3c3c; --vscode-input-background: #3c3c3c; --vscode-errorForeground: #f48771;
}`;

for (const [name, sc] of Object.entries(scenarios)) {
  const persisted = {
    layout: sc.layout, linked: sc.linked, sidebarWidth: 230, sidebarHidden: false, active: 0,
    views: sc.views.map(v => ({ itemId: v.itemId, opts: { rangeMode: 'type', channel: -1, colormap: 'gray', ...(v.opts ?? {}) }, viewport: v.viewport, slice: v.slice })),
  };
  const mock = `
const DUMP = ${JSON.stringify(dump.filter(d => (torchIds.has(d.id) ? !!sc.torch : sc.torch !== 'only')))};
const PERSISTED = ${JSON.stringify(persisted)};
const HOVER = ${JSON.stringify(sc.hover ?? null)};
const MENU_TEST = ${JSON.stringify(!!sc.menuTest)};
const ACTIONS = ${JSON.stringify(sc.actions ?? null)};
window.__posted = [];
function b64(s) { const bin = atob(s); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; }
window.acquireVsCodeApi = () => ({
  getState: () => PERSISTED,
  setState: () => {},
  postMessage: m => {
    if (m.type !== 'requestImage') window.__posted.push(m.type === 'savePng' || m.type === 'copyImage' ? { type: m.type, name: m.name, png: m.dataUrl.slice(0, 22) } : m);
    if (m.type === 'ready') {
      const items = DUMP.map(d => ({ id: d.id, section: d.section, expr: d.expr, status: 'ok', info: d.info }));
      setTimeout(() => window.postMessage({ type: 'state', state: { generation: 1, debugging: true, running: false, items } }, '*'), 0);
    } else if (m.type === 'requestImage') {
      const d = DUMP.find(x => x.id === m.id);
      if (d) setTimeout(() => window.postMessage({ type: 'image', id: d.id, generation: m.generation, info: d.info, buffer: b64(d.data), partial: false }, '*'), 0);
    }
  },
});
setTimeout(async () => {
  if (!ACTIONS) return;
  const views = () => document.querySelectorAll('.view');
  const snaps = [];
  // Note: the zoom in the status bar is only updated on redraw (animation frame) or hover.
  const tick = () => new Promise(r => setTimeout(r, 60));
  for (const a of ACTIONS) {
    const v = views()[a.view ?? 0];
    if (a.snap) {
      snaps.push({ step: a.snap, views: [...views()].slice(0, 2).map(x => ({
        title: x.querySelector('.view-title').textContent,
        dims: x.querySelector('.dims-bar').style.display === 'none' ? '' : x.querySelector('.dims-bar').textContent,
        active: [...x.querySelectorAll('.dim.active')].map(d => d.dataset.axis).join(','),
        status: x.querySelector('.status-left').textContent,
        tiles: x.querySelector('.canvas-wrap').classList.contains('tiles'),
        stack: x.querySelector('.canvas-wrap').classList.contains('stack'),
        rangeMode: x.querySelector('.view-controls select').value,
        right: x.querySelector('.status-right').textContent,
      })) });
    } else if (a.wheel) {
      const target = a.wheel === 'canvas' ? v.querySelector('.view-canvas') : v.querySelector('.dim[data-axis="' + a.wheel.slice(3) + '"]');
      const r = target.getBoundingClientRect();
      for (let k = 0; k < (a.times ?? 1); k++) {
        target.dispatchEvent(new WheelEvent('wheel', { deltaY: a.deltaY, shiftKey: !!a.shift, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true, cancelable: true }));
        await tick();
      }
    } else if (a.key) {
      v.querySelector('.view-canvas').dispatchEvent(new KeyboardEvent('keydown', { key: a.key, bubbles: true, cancelable: true }));
    } else if (a.hover) {
      const c = views()[a.hover.view].querySelector('.view-canvas');
      const r = c.getBoundingClientRect();
      c.dispatchEvent(new PointerEvent('pointermove', { clientX: r.left + r.width * a.hover.x, clientY: r.top + r.height * a.hover.y, bubbles: true }));
    } else if (a.tap) {
      const c = views()[a.tap.view].querySelector('.view-canvas');
      const r = c.getBoundingClientRect();
      const o = { clientX: r.left + r.width * a.tap.x, clientY: r.top + r.height * a.tap.y, bubbles: true, pointerId: 1, button: 0 };
      c.dispatchEvent(new PointerEvent('pointermove', o));
      c.dispatchEvent(new PointerEvent('pointerdown', o));
      c.dispatchEvent(new PointerEvent('pointerup', o));
    } else if (a.ptr) {
      const c = views()[a.ptr.view].querySelector('.view-canvas');
      const r = c.getBoundingClientRect();
      for (const [type, fx, dx, fy, dy] of a.ptr.steps) {
        c.dispatchEvent(new PointerEvent(type, { clientX: r.left + r.width * fx + dx, clientY: r.top + r.height * fy + dy, bubbles: true, pointerId: 1, button: 0 }));
        await tick();
      }
    } else if (a.clickItem) {
      document.querySelector('.item .name[title="' + a.clickItem + '"]').closest('.item').click();
    } else if (a.click) {
      v.querySelector(a.click).click();
    }
    await tick();
  }
  const pre = document.createElement('pre');
  pre.id = 'tensor-result';
  pre.textContent = JSON.stringify(snaps);
  document.body.append(pre);
}, 600);
setTimeout(() => {
  if (!HOVER) return;
  const c = document.querySelectorAll('.view-canvas')[HOVER.view];
  const r = c.getBoundingClientRect();
  c.dispatchEvent(new PointerEvent('pointermove', { clientX: r.left + r.width * HOVER.x, clientY: r.top + r.height * HOVER.y, bubbles: true }));
  if (!MENU_TEST) return;
  setTimeout(() => {
    c.dispatchEvent(new MouseEvent('contextmenu', { clientX: r.left + r.width * HOVER.x, clientY: r.top + r.height * HOVER.y, bubbles: true, cancelable: true }));
    const wrap = c.closest('[data-vscode-context]');
    const ctx = JSON.parse(wrap.dataset.vscodeContext);
    const rowCtx = JSON.parse(document.querySelector('.item[data-vscode-context]').dataset.vscodeContext);
    for (const command of ['copyPixel', 'copyPixelWithPos', 'savePng', 'copyImage']) {
      window.postMessage({ type: 'contextCommand', command, hostId: ctx.hostId, viewIndex: ctx.viewIndex }, '*');
    }
    window.postMessage({ type: 'contextCommand', command: 'copyPixel', hostId: 'other-webview', viewIndex: 0 }, '*');
    setTimeout(() => {
      const pre = document.createElement('pre');
      pre.id = 'menu-result';
      pre.textContent = JSON.stringify({ ctx, rowCtx, posted: window.__posted.filter(m => m.type !== 'ready') });
      document.body.append(pre);
    }, 4000);
  }, 200);
}, 400);`;
  const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><style>${theme}\n${css}</style></head>
<body><div id="app"></div><script>${mock}</script><script>${js}</script></body></html>`;
  writeFileSync(join(outDir, `${name}.html`), html);
}
console.log(`wrote ${Object.keys(scenarios).length} scenarios to ${outDir} (data: ${dumpFile})`);
