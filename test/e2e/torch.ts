// End-to-end suite for libtorch tensors (samples/torch), executed inside the VS Code extension host.
//
//   set LIBTORCH=<libtorch or pip torch dir> & set IW_TORCH_PATH=<dirs with the torch DLLs and deps>
//   set IW_WORKSPACE=torch& set IW_SUITE=torch& node out/test/e2e/run.js cppvsdbg|lldb
import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import type { ImageWatchApi } from '../../src/extension';
import type { ItemState } from '../../src/protocol';
import { contiguousStrides } from '../../src/core/tensor';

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
  return Math.abs(a - b) <= eps * Math.max(1, Math.abs(b));
}

const pattern = (n: number, c: number, y: number, x: number) => n * 1000000 + c * 10000 + y * 100 + x;

export async function run(): Promise<void> {
  const debuggerType = process.env.IW_DEBUGGER ?? 'cppvsdbg';
  console.log(`Image & Tensor Watch libtorch e2e with ${debuggerType}`);
  const ext = vscode.extensions.all.find(e => e.id.endsWith('.image-tensor-watch'));
  if (!ext) throw new Error('extension not found');
  const { controller } = (await ext.activate()) as ImageWatchApi;

  const folder = vscode.workspace.workspaceFolders![0];
  const src = vscode.Uri.joinPath(folder.uri, 'demo_torch.cpp');
  const lines = Buffer.from(await vscode.workspace.fs.readFile(src)).toString('utf8').split(/\r?\n/);
  const bp = (tag: string) => new vscode.SourceBreakpoint(new vscode.Location(src, new vscode.Position(lines.findIndex(l => l.trim().endsWith(tag)), 0)));
  vscode.debug.addBreakpoints([bp('// BREAK_FN'), bp('// BREAK')]);

  controller.clearWatches();
  controller.addWatch('ptr');
  controller.addWatch('*ptr');
  controller.addWatch('@band(chw, 0)'); // operators reject tensors

  const program = path.join(folder.uri.fsPath, 'build', 'demo_torch.exe');
  const PATH = `${process.env.IW_TORCH_PATH ?? ''};${process.env.PATH ?? ''}`;
  const config: vscode.DebugConfiguration = debuggerType === 'lldb'
    ? { name: 'e2e', type: 'lldb', request: 'launch', program, cwd: folder.uri.fsPath, env: { PATH } }
    : { name: 'e2e', type: 'cppvsdbg', request: 'launch', program, cwd: folder.uri.fsPath, console: 'internalConsole', environment: [{ name: 'PATH', value: PATH }] };
  await vscode.commands.executeCommand('imageWatch.open');
  const t0 = Date.now();
  if (!(await vscode.debug.startDebugging(folder, config))) throw new Error('startDebugging failed');

  const byExpr = (expr: string, section?: string) => controller.itemStates.find(i => i.expr === expr && (!section || i.section === section));
  const dump = () => { for (const i of controller.itemStates) console.log(`  [${i.section}] ${i.expr}: ${i.status} ${i.info ? `[${i.info.tensor?.shape.join(', ')}] ${i.info.tensor?.dtype} ${i.info.width}x${i.info.height}x${i.info.channels} ${i.info.format} ${i.info.bytes} B` : i.error ?? ''}`); };

  // ---- BREAK_FN: inside consume(const at::Tensor& input)
  try {
    await waitFor('consume() locals', () => byExpr('local', 'locals')?.status === 'ok' && byExpr('input', 'locals')?.status === 'ok', 90000);
  } catch (e) { dump(); throw e; }
  await controller.settle();
  console.log(`stopped in consume() after ${Date.now() - t0} ms`);
  dump();
  const expectTensor = (expr: string, shape: number[], dtype: string, extra?: (i: ItemState) => boolean) => {
    const it = byExpr(expr);
    const ok = !!it && it.status === 'ok' && JSON.stringify(it.info?.tensor?.shape) === JSON.stringify(shape) && it.info?.tensor?.dtype === dtype && (!extra || extra(it));
    check(`tensor ${expr} [${shape}] ${dtype}`, ok, JSON.stringify(it));
  };
  const at = async (expr: string, index: number[], want: number, eps = 1e-4) => {
    const it = byExpr(expr);
    const t = it ? await controller.tensorFor(it.id) : undefined;
    let got: number | undefined;
    if (t) {
      const st = contiguousStrides(t.shape);
      got = t.data[index.reduce((a, k, d) => a + k * st[d], 0)];
    }
    check(`value ${expr}[${index}]`, got !== undefined && near(got, want, eps), `got ${got} want ${want}`);
  };
  expectTensor('input', [8, 48, 64], 'float32');
  expectTensor('local', [48, 64], 'float32');
  await at('input', [3, 10, 20], pattern(0, 3, 10, 20));
  await at('local', [10, 20], pattern(0, 1, 10, 20));

  // ---- BREAK: main()
  const r0 = controller.stats.refreshes;
  await vscode.commands.executeCommand('workbench.action.debug.continue');
  await waitFor('main() locals', () => controller.stats.refreshes > r0 && byExpr('chw', 'locals')?.status === 'ok', 60000);
  await controller.settle();
  console.log(`main(): refresh took ${controller.stats.lastRefreshMs} ms (locals scan ${controller.stats.lastLocalsMs} ms)`);
  dump();
  // ~20 tensors: CodeLLDB must use the learned-layout path (walking each costs ~1 s there).
  check('refresh of ~20 tensors is fast', controller.stats.lastRefreshMs < 5000, `${controller.stats.lastRefreshMs} ms`);

  expectTensor('chw', [8, 48, 64], 'float32', i => i.info!.width === 64 && i.info!.height === 48 && i.info!.channels === 1 && i.info!.bytes === 8 * 48 * 64 * 4);
  expectTensor('nchw', [2, 4, 24, 32], 'float32');
  expectTensor('hwc_u8', [40, 60, 3], 'uint8', i => i.info!.width === 60 && i.info!.height === 40 && i.info!.channels === 3 && i.info!.format === 'RGB');
  expectTensor('perm', [48, 64, 8], 'float32');
  expectTensor('sliced', [48, 64], 'float32');
  expectTensor('stepped', [8, 48, 32], 'float32');
  expectTensor('half16', [8, 48, 64], 'float16');
  expectTensor('bf16', [8, 48, 64], 'bfloat16');
  expectTensor('f64', [8, 48, 64], 'float64');
  expectTensor('labels', [32, 32], 'int64');
  expectTensor('i32', [32, 32], 'int32');
  expectTensor('mask', [32, 32], 'bool', i => JSON.stringify(i.info!.range) === '[0,1]');
  expectTensor('vec', [100], 'float32', i => i.info!.width === 100 && i.info!.height === 1);
  expectTensor('scalar', [], 'float32', i => i.info!.width === 1 && i.info!.height === 1);
  expectTensor('big5', [2, 3, 4, 5, 6], 'float32');
  expectTensor('expanded', [16, 32], 'float32', i => i.info!.bytes === 16 * 32 * 4);
  expectTensor('feat', [64, 32, 32], 'float32');
  await at('feat', [13, 5, 7], Math.sin(7 * (13 % 8 + 1) * 0.2) * Math.cos(5 * (Math.floor(13 / 8) + 1) * 0.2), 1e-5);
  expectTensor('ptr', [8, 48, 64], 'float32');
  expectTensor('*ptr', [8, 48, 64], 'float32');
  check('undefined tensor reports an error', byExpr('undef', 'locals')?.status === 'error' && /no storage/.test(byExpr('undef', 'locals')?.error ?? ''), JSON.stringify(byExpr('undef')));
  check('operators reject tensors', byExpr('@band(chw, 0)')?.status === 'error' && /tensors/.test(byExpr('@band(chw, 0)')?.error ?? ''), JSON.stringify(byExpr('@band(chw, 0)')));

  await at('chw', [3, 10, 20], pattern(0, 3, 10, 20));
  await at('chw', [7, 47, 63], pattern(0, 7, 47, 63));
  await at('nchw', [1, 2, 5, 7], pattern(1, 2, 5, 7));
  await at('hwc_u8', [5, 7, 2], (5 * 3 + 7 + 2 * 50) & 255);
  await at('perm', [10, 20, 3], pattern(0, 3, 10, 20));
  await at('sliced', [10, 20], pattern(0, 3, 10, 20));
  await at('stepped', [2, 4, 5], pattern(0, 2, 4, 11));
  await at('half16', [1, 2, 3], pattern(0, 1, 2, 3) / 1000, 1e-3);
  await at('bf16', [1, 2, 3], pattern(0, 1, 2, 3) / 1000, 1e-2);
  await at('f64', [1, 2, 3], pattern(0, 1, 2, 3) / 1000, 1e-6);
  await at('labels', [3, 4], (3 * 32 + 4) % 7);
  await at('i32', [3, 4], (3 * 32 + 4) % 7);
  await at('mask', [3, 4], 1);
  await at('mask', [2, 2], 0);
  await at('vec', [42], 42);
  await at('scalar', [], 3.5);
  await at('big5', [1, 2, 3, 4, 5], 719);
  await at('expanded', [7, 13], 13);
  await at('ptr', [3, 10, 20], pattern(0, 3, 10, 20));

  // Dump tensors for the webview harness (test/harness).
  if (process.env.IW_OUT) {
    const dumpOut: Record<string, unknown>[] = [];
    for (const expr of ['chw', 'nchw', 'hwc_u8', 'mask', 'labels', 'big5', 'perm', 'vec', 'bf16', 'feat']) {
      const it = byExpr(expr, 'locals');
      const t = it ? await controller.tensorFor(it.id) : undefined;
      if (!it || !t) continue;
      dumpOut.push({ id: it.id, section: it.section, expr, info: it.info, data: Buffer.from(t.data.buffer, t.data.byteOffset, t.data.byteLength).toString('base64') });
    }
    fs.writeFileSync(path.join(process.env.IW_OUT, `dump-torch-${debuggerType}.json`), JSON.stringify(dumpOut));
  }

  await waitFor('webview image requests', () => controller.stats.ready > 0 && controller.stats.imagesSent > 0, 20000).catch(() => undefined);
  check('webview loaded and requested images', controller.stats.ready > 0 && controller.stats.imagesSent > 0, JSON.stringify(controller.stats));

  await vscode.debug.stopDebugging();
  await waitFor('session end', () => !vscode.debug.activeDebugSession, 20000);
  console.log(`\n${passes} passed, ${failures.length} failed`);
  if (failures.length) throw new Error(`${failures.length} e2e check(s) failed:\n${failures.join('\n')}`);
}
