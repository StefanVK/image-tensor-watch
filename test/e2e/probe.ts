// Exploration helper (not part of the e2e suite): stops at "// BREAK" in IW_SOURCE and dumps how the
// debugger presents some variables (variables tree + evaluate results) to IW_OUT/probe-<debugger>.json.
//
//   IW_SUITE=probe IW_PROBE='{"source":"demo_torch.cpp","program":"build/demo_torch.exe","vars":["chw"],"exprs":["chw.impl_"]}'
import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';

interface Probe { source: string; program: string; vars: string[]; exprs: string[]; depth?: number; env?: Record<string, string> }

export async function run(): Promise<void> {
  const debuggerType = process.env.IW_DEBUGGER ?? 'cppvsdbg';
  const probe = JSON.parse(process.env.IW_PROBE ?? '{}') as Probe;
  const folder = vscode.workspace.workspaceFolders![0];
  const src = vscode.Uri.joinPath(folder.uri, probe.source);
  const lines = Buffer.from(await vscode.workspace.fs.readFile(src)).toString('utf8').split(/\r?\n/);
  const bp = lines.findIndex(l => /(\/\/|#) BREAK$/.test(l.trim()));
  vscode.debug.addBreakpoints([new vscode.SourceBreakpoint(new vscode.Location(src, new vscode.Position(bp, 0)))]);
  const program = path.join(folder.uri.fsPath, probe.program);
  const env = probe.env ?? {};
  const config: vscode.DebugConfiguration = debuggerType === 'lldb'
    ? { name: 'probe', type: 'lldb', request: 'launch', program, cwd: folder.uri.fsPath, env }
    : debuggerType === 'cppvsdbg'
      ? { name: 'probe', type: 'cppvsdbg', request: 'launch', program, cwd: folder.uri.fsPath, console: 'internalConsole', environment: Object.entries(env).map(([name, value]) => ({ name, value })) }
      : JSON.parse(process.env.IW_PROBE_CONFIG ?? '{}');
  if (!(await vscode.debug.startDebugging(folder, config))) throw new Error('startDebugging failed');
  const t0 = Date.now();
  let frameId: number | undefined;
  while (Date.now() - t0 < 90000) {
    const item = vscode.debug.activeStackItem;
    if (item instanceof vscode.DebugStackFrame) { frameId = item.frameId; break; }
    await new Promise(r => setTimeout(r, 200));
  }
  const session = vscode.debug.activeDebugSession!;
  const out: Record<string, unknown> = { debuggerType };
  const prefix = debuggerType === 'lldb' ? '/nat ' : '';
  const depth = probe.depth ?? 6;
  let budget = 3000;
  const tree = async (ref: number, d: number): Promise<unknown[]> => {
    if (d <= 0 || budget <= 0) return [];
    const resp = await session.customRequest('variables', { variablesReference: ref });
    const vars = (resp?.variables ?? []).slice(0, 40);
    const res: unknown[] = [];
    for (const v of vars) {
      budget--;
      res.push({ name: v.name, type: v.type, value: String(v.value).slice(0, 120), evaluateName: v.evaluateName, mem: v.memoryReference, kids: v.variablesReference ? await tree(v.variablesReference, d - 1) : undefined });
    }
    return res;
  };
  try {
    if (process.env.IW_PROBE_SCOPES) {
      const t1 = Date.now();
      const sc = await session.customRequest('scopes', { frameId });
      const vars = await session.customRequest('variables', { variablesReference: sc.scopes[0].variablesReference });
      out['scope0'] = { ms: Date.now() - t1, vars: vars.variables.map((v: { name: string; type: string; value: string; memoryReference?: string; variablesReference: number }) => `${v.name} | ${v.type} | ${String(v.value).slice(0, 40)} | mem=${v.memoryReference} | ref=${v.variablesReference}`) };
    }
    for (const name of probe.vars) {
      try {
        const r = await session.customRequest('evaluate', { expression: prefix + name, frameId, context: 'watch' });
        out[`var:${name}`] = { type: r.type, value: r.result, kids: r.variablesReference ? await tree(r.variablesReference, depth) : undefined };
      } catch (e) { out[`var:${name}`] = String(e); }
    }
    for (const ex of probe.exprs) {
      try {
        // "clipboard:expr" / "repl:expr" evaluate in that context.
        // "raw:expr" skips the /nat prefix (CodeLLDB simple expressions).
        const raw = ex.startsWith('raw:');
        const ex1 = raw ? ex.slice(4) : ex;
        const m = ex1.match(/^(clipboard|repl|hover):(.*)$/s);
        const t1 = Date.now();
        const r = await Promise.race([
          session.customRequest('evaluate', { expression: (raw ? '' : prefix) + (m ? m[2] : ex1), frameId, context: m ? m[1] : 'watch' }),
          new Promise<never>((_, rej) => setTimeout(() => rej(new Error('timeout 60 s')), 60000)),
        ]);
        const value = String(r.result);
        out[`expr:${ex}`] = { type: r.type, value: value.slice(0, 300), length: value.length, ms: Date.now() - t1, mem: r.memoryReference };
      } catch (e) { out[`expr:${ex}`] = `ERROR ${e instanceof Error ? e.message : e}`; }
      fs.writeFileSync(path.join(process.env.IW_OUT ?? '.', `probe-${debuggerType}.json`), JSON.stringify(out, null, 1));
    }
  } finally {
    fs.writeFileSync(path.join(process.env.IW_OUT ?? '.', `probe-${debuggerType}.json`), JSON.stringify(out, null, 1));
    await vscode.debug.stopDebugging(session);
  }
}
