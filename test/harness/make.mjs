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
  float: {
    layout: '2v', linked: false,
    views: [
      { itemId: id('tensor'), viewport: { cx: 3, cy: 2.5, scale: 58 } },
      { itemId: id('kernel'), viewport: { cx: 8, cy: 8, scale: 30 }, opts: { rangeMode: 'auto', channel: -1, colormap: 'inferno' } },
    ],
  },
};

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
    views: sc.views.map(v => ({ itemId: v.itemId, opts: { rangeMode: 'type', channel: -1, colormap: 'gray', ...(v.opts ?? {}) }, viewport: v.viewport })),
  };
  const mock = `
const DUMP = ${JSON.stringify(dump)};
const PERSISTED = ${JSON.stringify(persisted)};
const HOVER = ${JSON.stringify(sc.hover ?? null)};
const MENU_TEST = ${JSON.stringify(!!sc.menuTest)};
window.__posted = [];
function b64(s) { const bin = atob(s); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; }
window.acquireVsCodeApi = () => ({
  getState: () => PERSISTED,
  setState: () => {},
  postMessage: m => {
    if (m.type !== 'requestImage') window.__posted.push(m.type === 'savePng' || m.type === 'copyImage' ? { type: m.type, name: m.name, png: m.dataUrl.slice(0, 22) } : m);
    if (m.type === 'ready') {
      const items = DUMP.map(d => ({ id: d.id, section: d.section, expr: d.expr, status: 'ok', info: d.info }));
      items.unshift({ id: 'w:1', section: 'watch', expr: '@mem(raw, FLOAT64, 1, rawW, rawH)', status: 'error', error: 'identifier "raw" is undefined' });
      setTimeout(() => window.postMessage({ type: 'state', state: { generation: 1, debugging: true, running: false, items } }, '*'), 0);
    } else if (m.type === 'requestImage') {
      const d = DUMP.find(x => x.id === m.id);
      if (d) setTimeout(() => window.postMessage({ type: 'image', id: d.id, generation: m.generation, info: d.info, buffer: b64(d.data), partial: false }, '*'), 0);
    }
  },
});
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
