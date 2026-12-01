// Checks a sample's own .vscode/launch.json configuration (pre-launch task, environment, interpreter):
// starts it by name, stops at "// BREAK" / "# BREAK" in IW_SOURCE and expects local IW_EXPECT to resolve.
//
//   set IW_WORKSPACE=torch& set IW_SUITE=launch& set IW_LAUNCH=demo_torch (cppvsdbg)& set IW_SOURCE=demo_torch.cpp& set IW_EXPECT=chw
//   node out/test/e2e/run.js <debugger used for the profile name>
import * as vscode from 'vscode';
import type { ImageWatchApi } from '../../src/extension';

export async function run(): Promise<void> {
  const name = process.env.IW_LAUNCH ?? '';
  const expect = process.env.IW_EXPECT ?? '';
  console.log(`launch.json check: "${name}"`);
  const ext = vscode.extensions.all.find(e => e.id.endsWith('.image-tensor-watch'));
  if (!ext) throw new Error('extension not found');
  const { controller } = (await ext.activate()) as ImageWatchApi;
  const folder = vscode.workspace.workspaceFolders![0];
  const src = vscode.Uri.joinPath(folder.uri, process.env.IW_SOURCE ?? '');
  const lines = Buffer.from(await vscode.workspace.fs.readFile(src)).toString('utf8').split(/\r?\n/);
  const line = lines.findIndex(l => /(\/\/|#) BREAK$/.test(l.trim()));
  vscode.debug.addBreakpoints([new vscode.SourceBreakpoint(new vscode.Location(src, new vscode.Position(line, 0)))]);
  controller.clearWatches();
  if (!(await vscode.debug.startDebugging(folder, name))) throw new Error(`startDebugging("${name}") failed`);
  const t0 = Date.now();
  let state;
  while (Date.now() - t0 < 180000) {
    state = controller.itemStates.find(i => i.expr === expect && i.section === 'locals');
    if (state && state.status !== 'pending') break;
    await new Promise(r => setTimeout(r, 200));
  }
  console.log(`  ${expect}: ${JSON.stringify(state)}`);
  await vscode.debug.stopDebugging();
  if (state?.status !== 'ok' || !state.info?.tensor) throw new Error(`"${name}": local ${expect} did not resolve to a tensor`);
  console.log(`  ok   "${name}" stops and shows ${expect} [${state.info.tensor.shape}] ${state.info.tensor.dtype}`);
}
