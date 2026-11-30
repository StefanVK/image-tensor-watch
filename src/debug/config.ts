import * as path from 'path';
import * as vscode from 'vscode';
import { checkDescriptor, TypeDescriptor } from '../core/descriptors';
import { NatvisTypeDef, parseNatvis } from '../core/natvis';

export interface Settings {
  natvisFiles: string[];
  scanWorkspaceNatvis: boolean;
  types: TypeDescriptor[];
  builtinTypes: boolean;
  localsEnabled: boolean;
  localsProbe: 'known' | 'all';
  maxImageSizeMB: number;
  defaultChannelOrder: 'BGR' | 'RGB';
  readChunkKB: number;
}

export function readSettings(): Settings {
  const c = vscode.workspace.getConfiguration('imageWatch');
  return {
    natvisFiles: c.get<string[]>('natvisFiles', []),
    scanWorkspaceNatvis: c.get<boolean>('scanWorkspaceNatvis', true),
    types: c.get<TypeDescriptor[]>('types', []),
    builtinTypes: c.get<boolean>('builtinTypes', true),
    localsEnabled: c.get<boolean>('locals.enabled', true),
    localsProbe: c.get<'known' | 'all'>('locals.probe', 'all'),
    maxImageSizeMB: c.get<number>('maxImageSizeMB', 512),
    defaultChannelOrder: c.get<'BGR' | 'RGB'>('defaultChannelOrder', 'BGR'),
    readChunkKB: c.get<number>('readChunkKB', 1024),
  };
}

/** Loads natvis files and JSON descriptors and keeps them up to date. */
export class TypeRegistry implements vscode.Disposable {
  natvis: NatvisTypeDef[] = [];
  descriptors: TypeDescriptor[] = [];
  readonly problems: string[] = [];
  private readonly disposables: vscode.Disposable[] = [];
  private readonly emitter = new vscode.EventEmitter<void>();
  readonly onDidChange = this.emitter.event;
  private launchVisualizerFiles: string[] = [];
  private reloadTimer: NodeJS.Timeout | undefined;

  constructor(private readonly log: vscode.OutputChannel) {
    const w1 = vscode.workspace.createFileSystemWatcher('**/*.natvis');
    const w2 = vscode.workspace.createFileSystemWatcher('**/.vscode/imagewatch.json');
    for (const w of [w1, w2]) {
      w.onDidChange(() => this.scheduleReload());
      w.onDidCreate(() => this.scheduleReload());
      w.onDidDelete(() => this.scheduleReload());
      this.disposables.push(w);
    }
    this.disposables.push(vscode.workspace.onDidChangeConfiguration(e => {
      if (e.affectsConfiguration('imageWatch')) this.scheduleReload();
    }));
  }

  /** Natvis files named by the debug configuration (cppvsdbg/cppdbg "visualizerFile"). */
  setLaunchConfiguration(config: vscode.DebugConfiguration | undefined, folder: vscode.WorkspaceFolder | undefined): void {
    const v = config?.visualizerFile;
    const list: string[] = Array.isArray(v) ? v : typeof v === 'string' ? [v] : [];
    const resolved = list.map(f => substituteVariables(f, folder));
    if (resolved.join('|') !== this.launchVisualizerFiles.join('|')) {
      this.launchVisualizerFiles = resolved;
      this.scheduleReload();
    }
  }

  private scheduleReload(): void {
    if (this.reloadTimer) clearTimeout(this.reloadTimer);
    this.reloadTimer = setTimeout(() => void this.reload(), 200);
  }

  async reload(): Promise<void> {
    const settings = readSettings();
    this.problems.length = 0;
    const files = new Set<string>();
    const folders = vscode.workspace.workspaceFolders ?? [];

    for (const f of [...settings.natvisFiles, ...this.launchVisualizerFiles]) {
      const p = substituteVariables(f, folders[0]);
      if (/[*?[]/.test(p)) {
        const base = folders[0];
        if (base) for (const u of await vscode.workspace.findFiles(new vscode.RelativePattern(base, p), null, 500)) files.add(u.fsPath);
      } else {
        files.add(path.isAbsolute(p) || !folders[0] ? p : path.join(folders[0].uri.fsPath, p));
      }
    }
    if (settings.scanWorkspaceNatvis) {
      for (const u of await vscode.workspace.findFiles('**/*.natvis', '{**/node_modules/**,**/.git/**}', 500)) files.add(u.fsPath);
    }

    const natvis: NatvisTypeDef[] = [];
    for (const f of files) {
      try {
        const text = Buffer.from(await vscode.workspace.fs.readFile(vscode.Uri.file(f))).toString('utf8');
        const defs = parseNatvis(text, f);
        natvis.push(...defs);
        if (defs.length) this.log.appendLine(`natvis: ${f}: ${defs.length} image type(s): ${[...new Set(defs.flatMap(d => d.names))].join(', ')}`);
      } catch (e) {
        this.problems.push(`cannot read natvis ${f}: ${e instanceof Error ? e.message : e}`);
      }
    }

    const descriptors: TypeDescriptor[] = [];
    const addDescriptors = (list: unknown, where: string) => {
      if (!Array.isArray(list)) { this.problems.push(`${where}: "types" must be an array`); return; }
      list.forEach((d, i) => {
        const err = checkDescriptor(d);
        if (err) this.problems.push(`${where}: types[${i}]: ${err}`);
        else descriptors.push(d as TypeDescriptor);
      });
    };
    addDescriptors(settings.types, 'setting imageWatch.types');
    for (const folder of folders) {
      const uri = vscode.Uri.joinPath(folder.uri, '.vscode', 'imagewatch.json');
      let text: string;
      try {
        text = Buffer.from(await vscode.workspace.fs.readFile(uri)).toString('utf8');
      } catch {
        continue; // no such file
      }
      try {
        addDescriptors(JSON.parse(stripJsonComments(text)).types ?? [], uri.fsPath);
      } catch (e) {
        this.problems.push(`${uri.fsPath}: ${e instanceof Error ? e.message : e}`);
      }
    }
    this.natvis = natvis;
    this.descriptors = descriptors;
    for (const p of this.problems) this.log.appendLine(p);
    this.emitter.fire();
  }

  dispose(): void {
    if (this.reloadTimer) clearTimeout(this.reloadTimer);
    this.disposables.forEach(d => d.dispose());
    this.emitter.dispose();
  }
}

export function substituteVariables(s: string, folder: vscode.WorkspaceFolder | undefined): string {
  const ws = folder?.uri.fsPath ?? vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? '';
  return s
    .replace(/\$\{workspaceFolder\}|\$\{workspaceRoot\}/g, ws)
    .replace(/\$\{workspaceFolderBasename\}/g, path.basename(ws))
    .replace(/\$\{env:([^}]+)\}/g, (_, n) => process.env[n] ?? '')
    .replace(/\$\{userHome\}/g, process.env.USERPROFILE ?? process.env.HOME ?? '');
}

export function stripJsonComments(s: string): string {
  let out = '';
  let inStr = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (inStr) {
      out += c;
      if (c === '\\') out += s[++i] ?? '';
      else if (c === '"') inStr = false;
    } else if (c === '"') { inStr = true; out += c; }
    else if (c === '/' && s[i + 1] === '/') { while (i < s.length && s[i] !== '\n') i++; out += '\n'; }
    else if (c === '/' && s[i + 1] === '*') { i += 2; while (i < s.length && !(s[i] === '*' && s[i + 1] === '/')) i++; i++; }
    else out += c;
  }
  return out.replace(/,(\s*[}\]])/g, '$1');
}
