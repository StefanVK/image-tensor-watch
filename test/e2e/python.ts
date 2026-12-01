// End-to-end suite for Python torch tensors (samples/torch_py) with debugpy.
//
//   set IW_PYTHON=<python.exe with torch> & set IW_WORKSPACE=torch_py& set IW_SUITE=python& node out/test/e2e/run.js debugpy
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

const near = (a: number, b: number, eps = 1e-4) => a === b || Math.abs(a - b) <= eps * Math.max(1, Math.abs(b));
const pattern = (n: number, c: number, y: number, x: number) => n * 1000000 + c * 10000 + y * 100 + x;

export async function run(): Promise<void> {
  console.log('Image & Tensor Watch Python (debugpy) e2e');
  const ext = vscode.extensions.all.find(e => e.id.endsWith('.image-tensor-watch'));
  if (!ext) throw new Error('extension not found');
  const { controller } = (await ext.activate()) as ImageWatchApi;

  const folder = vscode.workspace.workspaceFolders![0];
  const src = vscode.Uri.joinPath(folder.uri, 'demo.py');
  const lines = Buffer.from(await vscode.workspace.fs.readFile(src)).toString('utf8').split(/\r?\n/);
  vscode.debug.addBreakpoints([new vscode.SourceBreakpoint(new vscode.Location(src, new vscode.Position(lines.findIndex(l => l.trim().endsWith('# BREAK')), 0)))]);

  controller.clearWatches();
  controller.addWatch('arr');               // numpy: not a torch tensor
  controller.addWatch('chw[2]');            // expression
  controller.addWatch('nchw.permute(0, 2, 3, 1)');
  controller.addWatch('undefined_name');
  controller.addWatch('@band(chw, 0)');
  controller.addWatch('chw, small');        // a tuple, not a tensor
  controller.addWatch('small  # note');     // trailing comment

  const config: vscode.DebugConfiguration = {
    name: 'e2e', type: 'debugpy', request: 'launch', program: path.join(folder.uri.fsPath, 'demo.py'), cwd: folder.uri.fsPath,
    console: 'internalConsole', justMyCode: true, ...(process.env.IW_PYTHON ? { python: process.env.IW_PYTHON } : {}),
  };
  await vscode.commands.executeCommand('imageWatch.open');
  const t0 = Date.now();
  if (!(await vscode.debug.startDebugging(folder, config))) throw new Error('startDebugging failed');

  const byExpr = (expr: string, section?: string) => controller.itemStates.find(i => i.expr === expr && (!section || i.section === section));
  const dump = () => { for (const i of controller.itemStates) console.log(`  [${i.section}] ${i.expr}: ${i.status} ${i.info ? `[${i.info.tensor?.shape.join(', ')}] ${i.info.tensor?.dtype} ${i.info.width}x${i.info.height}x${i.info.channels} ${i.info.format} ${i.info.bytes} B` : i.error ?? ''}`); };
  try {
    await waitFor('locals', () => byExpr('chw', 'locals')?.status === 'ok' && byExpr('big', 'locals')?.status === 'ok', 120000);
  } catch (e) { dump(); throw e; }
  await controller.settle();
  console.log(`stopped after ${Date.now() - t0} ms; refresh ${controller.stats.lastRefreshMs} ms`);
  dump();

  const expectTensor = (expr: string, shape: number[], dtype: string, extra?: (i: ItemState) => boolean) => {
    const it = byExpr(expr);
    const ok = !!it && it.status === 'ok' && JSON.stringify(it.info?.tensor?.shape) === JSON.stringify(shape) && it.info?.tensor?.dtype === dtype && (!extra || extra(it));
    check(`tensor ${expr} [${shape}] ${dtype}`, ok, JSON.stringify(it));
  };
  const at = async (expr: string, index: number[], want: number, eps = 1e-4) => {
    const it = byExpr(expr);
    const t0 = Date.now();
    const t = it ? await controller.tensorFor(it.id) : undefined;
    const ms = Date.now() - t0;
    let got: number | undefined;
    if (t) { const st = contiguousStrides(t.shape); got = t.data[index.reduce((a, k, d) => a + k * st[d], 0)]; }
    check(`value ${expr}[${index}]`, got !== undefined && near(got, want, eps), `got ${got} want ${want}`);
    return ms;
  };

  expectTensor('chw', [8, 48, 64], 'float32');
  expectTensor('nchw', [2, 4, 24, 32], 'float32');
  expectTensor('hwc_u8', [40, 60, 3], 'uint8', i => i.info!.channels === 3 && i.info!.format === 'RGB');
  expectTensor('perm', [48, 64, 8], 'float32');
  expectTensor('bf16', [8, 48, 64], 'bfloat16');
  expectTensor('half16', [8, 48, 64], 'float16');
  expectTensor('labels', [32, 32], 'int64');
  expectTensor('mask', [32, 32], 'bool', i => JSON.stringify(i.info!.range) === '[0,1]');
  expectTensor('scalar', [], 'float32');
  expectTensor('weight', [3, 4], 'float32');
  expectTensor('big', [64, 256, 256], 'float32');
  expectTensor('chw[2]', [48, 64], 'float32');
  expectTensor('nchw.permute(0, 2, 3, 1)', [2, 24, 32, 4], 'float32');
  check('numpy array is not listed as a local', !byExpr('arr', 'locals'));
  check('numpy watch reports not a torch tensor', /numpy\.ndarray.*not a torch tensor/.test(byExpr('arr')?.error ?? ''), JSON.stringify(byExpr('arr')));
  check('undefined name reports an error', byExpr('undefined_name')?.status === 'error', JSON.stringify(byExpr('undefined_name')));
  check('operators reject tensors', /tensors/.test(byExpr('@band(chw, 0)')?.error ?? ''), JSON.stringify(byExpr('@band(chw, 0)')));
  check('tuple expression is not a tensor', /builtins\.tuple.*not a torch tensor/.test(byExpr('chw, small')?.error ?? ''), JSON.stringify(byExpr('chw, small')));
  expectTensor('small  # note', [8, 48, 64], 'float32');
  check('empty tensor reports an error', /empty/.test(byExpr('empty', 'locals')?.error ?? ''), JSON.stringify(byExpr('empty')));
  check('complex tensor reports unsupported dtype', /complex64/.test(byExpr('cplx', 'locals')?.error ?? ''), JSON.stringify(byExpr('cplx')));

  await at('chw', [3, 10, 20], pattern(0, 3, 10, 20));
  await at('nchw', [1, 2, 5, 7], pattern(1, 2, 5, 7));
  await at('hwc_u8', [5, 7, 2], (5 * 3 + 7 + 2 * 50) & 255);
  await at('perm', [10, 20, 3], pattern(0, 3, 10, 20));
  await at('bf16', [1, 2, 3], pattern(0, 1, 2, 3) / 1000, 1e-2);
  await at('half16', [1, 2, 3], pattern(0, 1, 2, 3) / 1000, 1e-3);
  await at('labels', [3, 4], (3 * 32 + 4) % 7);
  await at('mask', [3, 4], 1);
  await at('scalar', [], 3.5);
  await at('weight', [2, 3], 11);
  await at('chw[2]', [10, 20], pattern(0, 2, 10, 20));
  await at('nchw.permute(0, 2, 3, 1)', [1, 5, 7, 2], pattern(1, 2, 5, 7));
  const gpu = byExpr('gpu', 'locals');
  if (gpu) {
    expectTensor('gpu', [8, 48, 64], 'float32');
    await at('gpu', [3, 10, 20], pattern(0, 3, 10, 20));
  } else console.log('  (no CUDA: gpu tensor not checked)');
  {
    const it = byExpr('big', 'locals')!;
    const tb = Date.now();
    const t = await controller.tensorFor(it.id).catch(e => { console.log(`  big: ${e}`); return undefined; });
    const ms = Date.now() - tb;
    console.log(`  read big [64, 256, 256] float32 (16 MB) in ${ms} ms`);
    check('16 MB tensor read (torch.rand: all in [0, 1))', !!t && t.data.length === 64 * 256 * 256 && t.data.every(v => v >= 0 && v < 1));
    check('16 MB tensor read in < 10 s', ms < 10000, `${ms} ms`);
  }
  {
    // Snapshots are released.
    const s = vscode.debug.activeDebugSession!;
    const item = vscode.debug.activeStackItem;
    const frameId = item instanceof vscode.DebugStackFrame ? item.frameId : undefined;
    const r = await s.customRequest('evaluate', { expression: "[k for k in __import__('sys').__dict__ if k.startswith('_image_watch_')]", frameId, context: 'watch' });
    check('no snapshots left behind', r.result === '[]', r.result);
  }

  await waitFor('webview image requests', () => controller.stats.ready > 0 && controller.stats.imagesSent > 0, 30000).catch(() => undefined);
  check('webview loaded and requested images', controller.stats.ready > 0 && controller.stats.imagesSent > 0, JSON.stringify(controller.stats));

  await vscode.debug.stopDebugging();
  await waitFor('session end', () => !vscode.debug.activeDebugSession, 20000);
  console.log(`\n${passes} passed, ${failures.length} failed`);
  if (failures.length) throw new Error(`${failures.length} e2e check(s) failed:\n${failures.join('\n')}`);
}
