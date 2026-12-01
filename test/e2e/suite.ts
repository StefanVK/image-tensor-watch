// End-to-end suite, executed inside the VS Code extension host (see run.ts).
import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import type { ImageWatchApi } from '../../src/extension';
import type { ItemState } from '../../src/protocol';
import type { PackedImage } from '../../src/core/image';

const failures: string[] = [];
let passes = 0;

function check(name: string, ok: boolean, detail = ''): void {
  if (ok) { passes++; console.log(`  ok   ${name}`); }
  else { failures.push(`${name} ${detail}`); console.log(`  FAIL ${name} ${detail}`); }
}

async function waitFor<T>(what: string, fn: () => T | undefined | false, timeoutMs = 60000): Promise<T> {
  const t0 = Date.now();
  for (;;) {
    const v = fn();
    if (v) return v;
    if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${what}`);
    await new Promise(r => setTimeout(r, 100));
  }
}

function near(a: number, b: number, eps = 1e-4): boolean {
  if (a === b) return true;
  return Number.isNaN(b) ? Number.isNaN(a) : Math.abs(a - b) <= eps * Math.max(1, Math.abs(b));
}

function px(img: PackedImage, x: number, y: number): number[] {
  const o = (y * img.width + x) * img.channels;
  return Array.from(img.data.subarray(o, o + img.channels));
}

export async function run(): Promise<void> {
  const debuggerType = process.env.IW_DEBUGGER ?? 'cppvsdbg';
  const outDir = process.env.IW_OUT ?? '';
  console.log(`Image & Tensor Watch e2e with ${debuggerType}`);
  const ext = vscode.extensions.all.find(e => e.id.endsWith('.image-tensor-watch'));
  if (!ext) throw new Error('extension not found');
  const api = (await ext.activate()) as ImageWatchApi;
  const { controller } = api;

  const folder = vscode.workspace.workspaceFolders![0];
  const src = vscode.Uri.joinPath(folder.uri, 'demo.cpp');
  const lines = Buffer.from(await vscode.workspace.fs.readFile(src)).toString('utf8').split(/\r?\n/);
  const bp1 = lines.findIndex(l => /\/\/ BREAK$/.test(l.trim()));
  const bp2 = lines.findIndex(l => l.includes('// BREAK2'));
  vscode.debug.addBreakpoints([
    new vscode.SourceBreakpoint(new vscode.Location(src, new vscode.Position(bp1, 0))),
    new vscode.SourceBreakpoint(new vscode.Location(src, new vscode.Position(bp2, 0))),
  ]);

  controller.clearWatches();
  controller.addWatch('@mem(raw, FLOAT64, 1, rawW, rawH)');
  controller.addWatch('@mem(halfs, FLOAT16, 1, rawW, rawH, rawW * 2)');
  controller.addWatch('tdata');  // not an image: error expected
  controller.addWatch('&gray');  // pointer to image
  controller.addWatch('@band(bgr, 2)');
  controller.addWatch('@diff(ramp, result)');
  controller.addWatch('@thresh(@fliph(gray), 100)');
  controller.addWatch('@scale(depth, 0.001)');
  controller.addWatch('holder.mat');
  controller.addWatch('holder.img');

  const program = path.join(folder.uri.fsPath, 'build', 'demo.exe');
  const config: vscode.DebugConfiguration = debuggerType === 'lldb'
    ? { name: 'e2e', type: 'lldb', request: 'launch', program, cwd: folder.uri.fsPath }
    : { name: 'e2e', type: 'cppvsdbg', request: 'launch', program, cwd: folder.uri.fsPath, visualizerFile: process.env.IW_NATVIS ?? path.join(folder.uri.fsPath, 'demo.natvis'), console: 'internalConsole' };

  // Open the panel so the webview runs too.
  await vscode.commands.executeCommand('imageWatch.open');

  const t0 = Date.now();
  if (!(await vscode.debug.startDebugging(folder, config))) throw new Error('startDebugging failed');

  const byExpr = (expr: string, section?: string) => controller.itemStates.find(i => i.expr === expr && (!section || i.section === section));
  try {
    await waitFor('locals', () => {
      const g = byExpr('gray', 'locals');
      return g && g.status === 'ok' && byExpr('rgbArr', 'locals')?.status === 'ok';
    }, 60000);
  } catch (e) {
    const s = vscode.debug.activeDebugSession;
    console.log(`session: ${s?.type} activeStackItem: ${JSON.stringify(vscode.debug.activeStackItem && { ...vscode.debug.activeStackItem, session: undefined })}`);
    for (const i of controller.itemStates) console.log(`  [${i.section}] ${i.expr}: ${i.status} ${i.error ?? ''}`);
    if (s) {
      try {
        const th = await s.customRequest('threads');
        const st = await s.customRequest('stackTrace', { threadId: th.threads[0].id, levels: 3 });
        console.log('  stack: ' + st.stackFrames.map((f: { name: string; line: number }) => `${f.name}:${f.line}`).join(' | '));
        const sc = await s.customRequest('scopes', { frameId: st.stackFrames[0].id });
        console.log('  scopes: ' + sc.scopes.map((x: { name: string }) => x.name).join(', '));
        const vars = await s.customRequest('variables', { variablesReference: sc.scopes[0].variablesReference });
        for (const e of ['raw', '(unsigned long long)(raw)', 'plane.buf', '(unsigned long long)(plane.buf)', 'mat.data', '(unsigned long long)(mat.data)', '&rgbArr', '(unsigned long long)&(rgbArr)', 'rawW', '(unsigned long long)(&(kernel))']) {
          try {
            const r = await s.customRequest('evaluate', { expression: (s.type === 'lldb' ? '/nat ' : '') + e, frameId: st.stackFrames[0].id, context: 'watch' });
            console.log(`  eval ${e} => ${JSON.stringify(r)}`);
          } catch (err) { console.log(`  eval ${e} => ERR ${err}`); }
        }
        console.log('  vars: ' + vars.variables.slice(0, 12).map((v: { name: string; type?: string; value: string }) => `${v.name}:${v.type}=${v.value.slice(0, 40)}`).join(' ; '));
      } catch (err) { console.log(`  diag failed: ${err}`); }
    }
    throw e;
  }
  await controller.settle();
  console.log(`stopped and resolved after ${Date.now() - t0} ms; stats=${JSON.stringify(controller.stats)}`);
  for (const i of controller.itemStates) console.log(`  [${i.section}] ${i.expr}: ${i.status} ${i.info ? `${i.info.width}x${i.info.height} ${i.info.elementType}x${i.info.channels} ${i.info.format} via ${i.info.source}` : i.error ?? ''}`);

  {
    // Diagnostics: what the debugger itself shows for natvis types.
    const s = vscode.debug.activeDebugSession!;
    const item = vscode.debug.activeStackItem;
    const frameId = item instanceof vscode.DebugStackFrame ? item.frameId : undefined;
    for (const e of ['frame', 'tensor']) {
      try {
        const r = await s.customRequest('evaluate', { expression: e, frameId, context: 'watch' });
        const kids = r.variablesReference ? (await s.customRequest('variables', { variablesReference: r.variablesReference })).variables : [];
        console.log(`  debugger view of ${e}: ${r.result} [${r.type}] children: ${kids.map((k: { name: string; value: string }) => `${k.name}=${k.value}`).join('; ')}`);
      } catch (err) { console.log(`  debugger view of ${e}: ${err}`); }
    }
  }

  const expectInfo = (expr: string, w: number, h: number, type: string, ch: number, extra?: (i: ItemState) => boolean) => {
    const it = byExpr(expr);
    const ok = !!it && it.status === 'ok' && it.info!.width === w && it.info!.height === h && it.info!.elementType === type && it.info!.channels === ch && (!extra || extra(it));
    check(`info ${expr}`, ok, JSON.stringify(it));
  };
  expectInfo('gray', 64, 48, 'UINT8', 1);
  expectInfo('bgr', 64, 48, 'UINT8', 3, i => i.info!.format === 'BGR');
  expectInfo('depth', 64, 48, 'UINT16', 1);
  expectInfo('ramp', 64, 48, 'FLOAT32', 1);
  expectInfo('dbl', 64, 48, 'FLOAT64', 1);
  expectInfo('signed16', 64, 48, 'INT16', 1);
  expectInfo('tensor', 64, 48, 'FLOAT32', 3);
  expectInfo('frame', 64, 48, 'UINT8', 3, i => i.info!.format === 'YUV');
  expectInfo('plane', 64, 48, 'UINT16', 1, i => i.info!.source === 'descriptor');
  expectInfo('mat', 64, 48, 'FLOAT32', 2, i => i.info!.source === 'builtin');
  expectInfo('matPtr', 64, 48, 'FLOAT32', 2);
  expectInfo('kernel', 16, 16, 'FLOAT32', 1, i => i.info!.source === 'array');
  expectInfo('rgbArr', 12, 8, 'UINT8', 3);
  expectInfo('@mem(raw, FLOAT64, 1, rawW, rawH)', 20, 10, 'FLOAT64', 1);
  expectInfo('@mem(halfs, FLOAT16, 1, rawW, rawH, rawW * 2)', 20, 10, 'FLOAT16', 1);
  expectInfo('&gray', 64, 48, 'UINT8', 1);
  check('non-image watch shows error', byExpr('tdata')?.status === 'error', JSON.stringify(byExpr('tdata')));
  check('raw pointers are not listed as locals', !byExpr('raw', 'locals') && !byExpr('halfs', 'locals'));

  const pixels = async (expr: string) => {
    const it = byExpr(expr);
    return it ? controller.pixelsFor(it.id) : undefined;
  };
  const expectPx = async (expr: string, x: number, y: number, want: number[], eps = 1e-4) => {
    const img = await pixels(expr);
    const got = img ? px(img, x, y) : [];
    check(`pixel ${expr}(${x},${y})`, got.length === want.length && got.every((v, k) => near(v, want[k], eps)), `got [${got}] want [${want}]`);
  };
  await expectPx('gray', 5, 7, [27]);
  await expectPx('gray', 63, 47, [(63 * 4 + 47) & 255]); // padded stride
  await expectPx('bgr', 10, 3, [40, 15, 215]);
  await expectPx('depth', 3, 2, [3002]);
  await expectPx('ramp', 63, 47, [1]);
  await expectPx('ramp', 1, 0, [NaN]);
  await expectPx('ramp', 2, 0, [Infinity]);
  await expectPx('dbl', 5, 5, [Math.sin(1) * Math.cos(1)], 1e-9);
  await expectPx('signed16', 0, 0, [-3200]);
  await expectPx('tensor', 10, 20, [10 / 64, 20 / 48, 0.5]);
  await expectPx('frame', 0, 0, [16, 90, 240]);
  await expectPx('plane', 5, 3, [3005]);
  await expectPx('mat', 7, 9, [7, -9]);
  await expectPx('matPtr', 7, 9, [7, -9]);
  await expectPx('kernel', 7, 7, [Math.exp(-0.5 / 18)]);
  await expectPx('rgbArr', 3, 2, [60, 60, 128]);
  await expectPx('@mem(raw, FLOAT64, 1, rawW, rawH)', 3, 1, [11.5]);
  await expectPx('@mem(halfs, FLOAT16, 1, rawW, rawH, rawW * 2)', 8, 0, [1]);
  expectInfo('@band(bgr, 2)', 64, 48, 'UINT8', 1);
  await expectPx('@band(bgr, 2)', 10, 3, [215]);
  expectInfo('@diff(ramp, result)', 64, 48, 'FLOAT32', 1);
  await expectPx('@diff(ramp, result)', 63, 47, [1]);
  await expectPx('@thresh(@fliph(gray), 100)', 0, 7, [0]);   // gray(63,7) = 3
  await expectPx('@thresh(@fliph(gray), 100)', 30, 7, [255]); // gray(33,7) = 139
  await expectPx('@scale(depth, 0.001)', 3, 2, [3.002]);
  await expectPx('holder.mat', 7, 9, [7, -9]);
  await expectPx('holder.img', 10, 3, [40, 15, 215]);

  {
    const tBig = Date.now();
    const big = await pixels('big');
    const ms = Date.now() - tBig;
    console.log(`  read 2048x2048 FLOAT32 (16 MB) in ${ms} ms (${(16 / (ms / 1000)).toFixed(1)} MB/s)`);
    check('pixel big(2047,5)', !!big && near(px(big, 2047, 5)[0], 1) && near(px(big, 1024, 2047)[0], 1024 / 2047));
  }

  // Context-menu commands handled by the extension (the webview passes its data-vscode-context).
  {
    await vscode.commands.executeCommand('imageWatch.ctx.copyExpr', { expr: 'depth' });
    check('menu: copy expression', (await vscode.env.clipboard.readText()) === 'depth');
    await vscode.commands.executeCommand('imageWatch.ctx.addToWatch', { expr: 'depth' });
    const w = byExpr('depth', 'watch');
    check('menu: add to watch', !!w);
    await vscode.commands.executeCommand('imageWatch.ctx.removeWatch', { itemId: w?.id });
    check('menu: remove from watch', !byExpr('depth', 'watch'));
    const menus = (ext.packageJSON.contributes.menus['webview/context'] ?? []) as { command: string }[];
    const known = new Set((await vscode.commands.getCommands(true)).filter(c => c.startsWith('imageWatch.ctx.')));
    check('menu: all webview/context commands registered', menus.length > 0 && menus.every(m => known.has(m.command)));
  }

  // Copy Image / Copy Visible Values from the webview (focus it like a right-click would).
  {
    const hostId = await waitFor('webview host id', () => controller.stats.hostIds[0], 10000).catch(() => undefined);
    if (!hostId) check('menu: webview host id', false);
    else {
      controller.addWatch('rgbArr', true);   // shown in view 0
      await waitFor('rgbArr image sent', () => controller.stats.imagesSent > 0 && byExpr('rgbArr', 'watch')?.status === 'ok', 20000);
      await new Promise(r => setTimeout(r, 1500));
      const clipboardFormats = async () => {
        if (process.platform !== 'win32') return 'Bitmap';
        const { execFileSync } = await import('child_process');
        const ps = 'Add-Type -AssemblyName System.Windows.Forms; $i = [System.Windows.Forms.Clipboard]::GetImage(); (([System.Windows.Forms.Clipboard]::GetDataObject().GetFormats($false)) -join ", ") + " | " + $(if ($i) { "$($i.Width)x$($i.Height)" } else { "no image" })';
        return execFileSync('powershell', ['-NoProfile', '-STA', '-Command', ps], { encoding: 'utf8' }).trim();
      };
      const copyImage = async (label: string) => {
        await vscode.env.clipboard.writeText('-');
        const n0 = controller.stats.notifications.length;
        await vscode.commands.executeCommand('imageWatch.ctx.copyImage', { hostId, viewIndex: 0 });
        const note = await waitFor('copy image result', () => controller.stats.notifications.slice(n0).find(t => /image to the clipboard/.test(t)), 20000).catch(() => 'no result');
        const formats = await clipboardFormats();
        console.log(`  copy image (${label}): ${note} | clipboard: ${formats}`);
        check(`menu: copy image (${label})`, /^Copied 12×8 image/.test(note) && /Bitmap/.test(formats) && /12x8/.test(formats), `${note} | ${formats}`);
      };
      // After a VS Code context-menu click the webview is not focused: the command focuses it.
      await vscode.commands.executeCommand('workbench.action.focusFirstEditorGroup');
      await copyImage('webview not focused');
      // With the webview focused the browser clipboard is used.
      await vscode.commands.executeCommand('imageWatch.open');
      await new Promise(r => setTimeout(r, 500));
      await copyImage('webview focused');
    }
  }

  // Dump images for the webview harness.
  if (outDir) {
    const dump: Record<string, unknown>[] = [];
    for (const expr of ['gray', 'bgr', 'depth', 'ramp', 'tensor', 'frame', 'mat', 'kernel']) {
      const it = byExpr(expr)!;
      const img = await pixels(expr);
      if (!img) continue;
      dump.push({ id: it.id, section: it.section, expr, info: it.info, data: Buffer.from(img.data.buffer, img.data.byteOffset, img.data.byteLength).toString('base64') });
    }
    fs.writeFileSync(path.join(outDir, `dump-${debuggerType}.json`), JSON.stringify(dump));
  }

  // The webview requested images on its own.
  await waitFor('webview image requests', () => controller.stats.ready > 0 && controller.stats.imagesSent > 0, 20000).catch(() => undefined);
  check('webview loaded and requested images', controller.stats.ready > 0 && controller.stats.imagesSent > 0, JSON.stringify(controller.stats));

  // Continue to BREAK2 (inside process(img, out, iter)): references, refresh on stop.
  const gen0 = controller.stats.refreshes;
  await vscode.commands.executeCommand('workbench.action.debug.continue');
  await waitFor('BREAK2 locals', () => byExpr('out', 'locals')?.status === 'ok' && controller.stats.refreshes > gen0, 30000);
  await controller.settle();
  expectInfo('img', 64, 48, 'FLOAT32', 1);
  check('gray no longer in locals', !byExpr('gray', 'locals'));
  await expectPx('out', 63, 47, [1]);
  const gen1 = controller.stats.refreshes;
  await vscode.commands.executeCommand('workbench.action.debug.continue');
  await waitFor('BREAK2 again', () => controller.stats.refreshes > gen1 && byExpr('out', 'locals')?.status === 'ok', 30000);
  await controller.settle();
  await expectPx('out', 63, 47, [2]); // result = ramp * (iter + 1), refreshed after stepping

  await vscode.debug.stopDebugging();
  await waitFor('session end', () => !vscode.debug.activeDebugSession, 20000);
  await controller.settle();
  check('watch items unavailable after session end', byExpr('@mem(raw, FLOAT64, 1, rawW, rawH)')?.status === 'unavailable');

  console.log(`\n${passes} passed, ${failures.length} failed`);
  if (failures.length) throw new Error(`${failures.length} e2e check(s) failed:\n${failures.join('\n')}`);
}
