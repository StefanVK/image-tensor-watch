// Runs the end-to-end suite in a real VS Code instance against samples/demo.
//
//   node out/test/e2e/run.js [cppvsdbg|lldb]
//
// Uses the installed VS Code (VSCODE_PATH or the default install location) or downloads one,
// and a temporary extensions directory that links only the C/C++ and CodeLLDB extensions
// from ~/.vscode/extensions.
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { runTests } from '@vscode/test-electron';

function latest(dir: string, prefix: string): string | undefined {
  if (!fs.existsSync(dir)) return undefined;
  const hits = fs.readdirSync(dir).filter(d => d.toLowerCase().startsWith(prefix)).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  return hits.length ? path.join(dir, hits[hits.length - 1]) : undefined;
}

async function main() {
  const root = path.resolve(__dirname, '../../..');
  const debuggerType = process.argv[2] ?? 'cppvsdbg';
  // IW_WORKSPACE: sample folder under samples/ (default demo); IW_SUITE: suite module (default suite).
  const workspace = path.join(root, 'samples', process.env.IW_WORKSPACE ?? 'demo');
  const suite = process.env.IW_SUITE ?? 'suite';
  if (workspace.endsWith('demo') && !fs.existsSync(path.join(workspace, 'build', 'demo.exe'))) {
    execFileSync('cmd', ['/c', path.join(workspace, 'build.cmd')], { stdio: 'inherit' });
  }

  const userExt = path.join(os.homedir(), '.vscode', 'extensions');
  const extDir = fs.mkdtempSync(path.join(os.tmpdir(), 'iw-ext-'));
  for (const prefix of ['ms-vscode.cpptools-1', 'vadimcn.vscode-lldb-', 'ms-python.python-2', 'ms-python.debugpy-']) {
    const src = latest(userExt, prefix);
    if (src) fs.symlinkSync(src, path.join(extDir, path.basename(src)), 'junction');
    else console.warn(`extension ${prefix}* not found in ${userExt}`);
  }

  // Fresh profile; never auto-update the linked extensions.
  const userData = path.join(os.tmpdir(), `iw-user-${debuggerType}`);
  fs.mkdirSync(path.join(userData, 'User'), { recursive: true });
  fs.writeFileSync(path.join(userData, 'User', 'settings.json'), JSON.stringify({
    'extensions.autoUpdate': false,
    'extensions.autoCheckUpdates': false,
    'update.mode': 'none',
    'lldb.suppressUpdateNotifications': true,
  }, null, 2));

  const installed = process.env.VSCODE_PATH ?? 'C:\\Program Files\\Microsoft VS Code\\Code.exe';
  const outDir = path.join(root, 'out', 'e2e');
  fs.mkdirSync(outDir, { recursive: true });
  try {
    await runTests({
      vscodeExecutablePath: fs.existsSync(installed) ? installed : undefined,
      extensionDevelopmentPath: root,
      extensionTestsPath: path.join(__dirname, `${suite}.js`),
      launchArgs: [
        workspace,
        '--extensions-dir', extDir,
        '--user-data-dir', userData,
        '--disable-workspace-trust',
        '--skip-welcome',
        '--skip-release-notes',
        '--new-window',
      ],
      extensionTestsEnv: {
        IW_DEBUGGER: debuggerType, IW_OUT: outDir,
        ...Object.fromEntries(Object.entries(process.env).filter(([k]) => k.startsWith('IW_') && k !== 'IW_DEBUGGER' && k !== 'IW_OUT')),
      },
    });
  } finally {
    fs.rmSync(extDir, { recursive: true, force: true });
  }
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
