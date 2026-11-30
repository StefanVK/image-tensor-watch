// Puts a PNG on the system clipboard from the extension host. VS Code's clipboard API is text-only,
// and the webview's browser clipboard needs document focus, which a VS Code context-menu command
// does not give it.
import { execFile } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as vscode from 'vscode';

function run(cmd: string, args: string[], input?: Buffer): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = execFile(cmd, args, { timeout: 15000, windowsHide: true }, (err, _stdout, stderr) => {
      if (err) reject(new Error(`${cmd}: ${stderr?.toString().trim() || err.message}`));
      else resolve();
    });
    if (input) child.stdin?.end(input);
  });
}

export async function copyPngToClipboard(png: Buffer): Promise<void> {
  // In a remote window the extension host runs on the remote machine, not where the user pastes.
  if (vscode.env.remoteName) throw new Error(`the system clipboard is not reachable from a remote (${vscode.env.remoteName}) window`);
  const file = path.join(os.tmpdir(), `imagewatch-${process.pid}-${Date.now()}.png`);
  await fs.promises.writeFile(file, png);
  try {
    if (process.platform === 'win32') {
      const p = file.replace(/'/g, "''");
      // Bitmap (what Paint & most apps paste) plus the lossless PNG format.
      const script = [
        'Add-Type -AssemblyName System.Windows.Forms, System.Drawing',
        `$bytes = [System.IO.File]::ReadAllBytes('${p}')`,
        '$img = [System.Drawing.Image]::FromStream((New-Object System.IO.MemoryStream(,$bytes)))',
        '$data = New-Object System.Windows.Forms.DataObject',
        '$data.SetImage($img)',
        "$data.SetData('PNG', (New-Object System.IO.MemoryStream(,$bytes)))",
        '[System.Windows.Forms.Clipboard]::SetDataObject($data, $true)',
      ].join('; ');
      await run('powershell.exe', ['-NoProfile', '-NonInteractive', '-STA', '-Command', script]);
    } else if (process.platform === 'darwin') {
      await run('osascript', ['-e', `set the clipboard to (read (POSIX file "${file.replace(/"/g, '\\"')}") as «class PNGf»)`]);
    } else if (process.env.WAYLAND_DISPLAY) {
      await run('wl-copy', ['--type', 'image/png'], png);
    } else {
      await run('xclip', ['-selection', 'clipboard', '-t', 'image/png', '-i', file]);
    }
  } finally {
    // xclip / wl-copy have read the data by the time they return.
    fs.promises.unlink(file).catch(() => undefined);
  }
}
