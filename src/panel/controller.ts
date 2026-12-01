import * as vscode from 'vscode';
import { ImageInfo, PackedImage, packImage, PixelArray, planeLayouts, totalByteLength } from '../core/image';
import { gatherTensor, PackedTensor, TensorInfo, tensorByteSpan, tensorDenseBytes, tensorReadStart } from '../core/tensor';
import { chunkExpr, isPythonTensorType, parsePyStr, releaseExpr, snapshotExpr, snapshotSizeExpr } from '../core/python';
import { isTorchTensorType } from '../core/torch';
import { normalizeTypeName, pointeeType } from '../core/natvis';
import { isKnownImageType, ResolveContext, ResolveError } from '../core/resolve';
import { evaluateTree, leaves, ResolvedNode, resolveTree, treeBytes } from '../core/tree';
import { readSettings, Settings, TypeRegistry } from '../debug/config';
import { DapBackend, evaluateIn, isPythonSession, MemoryReadError, readMemory } from '../debug/dap';
import { LocalEvalBackend } from '../core/localEval';
import { FromWebview, HostState, ItemInfo, ItemState, Section, ToWebview } from '../protocol';
import { copyPngToClipboard } from './clipboard';

interface Item {
  id: string;
  section: Section;
  expr: string;
  state: ItemState;
  resolved?: ResolvedNode;
  /** Locals found by probing (type not known up front) are dropped if they are not images. */
  probed?: boolean;
  /** Generation `resolved`/`state` belong to; older items are reported as pending. */
  gen?: number;
}

interface WatchEntry { id: string; expr: string }

const WATCHES_KEY = 'imageWatch.watches';
/** Bytes per base64 evaluate for Python tensors (1 MB: ~65 ms; much larger strings get slow in debugpy). */
const PY_CHUNK = 1 << 20;
const RESUME_COMMANDS = new Set(['continue', 'next', 'stepIn', 'stepOut', 'reverseContinue', 'stepBack']);
const PRIMITIVE = /^(unsigned |signed )?(char|short|int|long|long long|float|double|bool|wchar_t|char8_t|char16_t|char32_t|__int64|size_t|u?int\d+_t)$/;

export class ImageWatchController implements vscode.Disposable {
  private watches: WatchEntry[];
  private nextId: number;
  private items: Item[] = [];
  private generation = 0;
  private debugging = false;
  private running = false;
  private readonly hosts = new Set<vscode.Webview>();
  private readonly pixelCache = new Map<string, { generation: number; promise: Promise<{ data: PixelArray; partial: boolean }> }>();
  private refreshTimer: NodeJS.Timeout | undefined;
  private refreshChain: Promise<void> = Promise.resolve();
  private readonly disposables: vscode.Disposable[] = [];
  private pendingShow: { id: string; newView?: boolean } | undefined;
  /** Locals of the last refresh, to rebuild the item list when watches change. */
  private lastLocals: { expr: string; probed: boolean }[] = [];
  /** Frame of the current generation (Python tensors are fetched by evaluating in it). */
  private frameId: number | undefined;
  private snapshotCounter = 0;
  /** Python snapshot keys whose release failed. */
  private readonly pyUnreleased = new Set<string>();
  /** Per debug session data (learned struct layouts), by session id. */
  private readonly sessionCaches = new Map<string, Map<string, unknown>>();
  /** Cancels memory reads of a superseded generation. */
  private readToken = { cancelled: false };
  /** Counters for tests. */
  readonly stats = { ready: 0, imagesSent: 0, refreshes: 0, lastRefreshMs: 0, lastLocalsMs: 0, hostIds: [] as string[], notifications: [] as string[] };

  constructor(
    private readonly context: vscode.ExtensionContext,
    private readonly registry: TypeRegistry,
    private readonly log: vscode.OutputChannel,
  ) {
    this.watches = context.workspaceState.get<WatchEntry[]>(WATCHES_KEY, []);
    this.nextId = this.watches.reduce((m, w) => Math.max(m, Number(w.id.slice(2)) || 0), 0) + 1;
    this.rebuildItems([]);

    const controller = this;
    this.disposables.push(
      vscode.debug.registerDebugAdapterTrackerFactory('*', {
        createDebugAdapterTracker(session) {
          return {
            onDidSendMessage(m: { type: string; event?: string; command?: string; success?: boolean }) {
              if (vscode.debug.activeDebugSession && session.id !== vscode.debug.activeDebugSession.id) return;
              if (m.type === 'event') {
                if (m.event === 'stopped') { controller.running = false; controller.scheduleRefresh(250); }
                else if (m.event === 'continued') { controller.running = true; controller.postState(); }
                else if (m.event === 'invalidated' || m.event === 'memory') controller.scheduleRefresh(100);
              } else if (m.type === 'response' && m.success && (m.command === 'setVariable' || m.command === 'setExpression')) {
                controller.scheduleRefresh(100);
              } else if (m.type === 'response' && m.success && m.command && RESUME_COMMANDS.has(m.command)) {
                // Memory reads of the stopped state are useless (and may fail) once it runs.
                if (!vscode.debug.activeDebugSession || session.id === vscode.debug.activeDebugSession.id) controller.readToken.cancelled = true;
              }
            },
            onWillReceiveMessage(m: { type: string; command?: string }) {
              if (m.type === 'request' && m.command && RESUME_COMMANDS.has(m.command)) {
                if (!vscode.debug.activeDebugSession || session.id === vscode.debug.activeDebugSession.id) {
                  controller.running = true;
                  controller.postState();
                }
              }
            },
          };
        },
      }),
      vscode.debug.onDidChangeActiveStackItem(() => this.scheduleRefresh(30)),
      vscode.debug.onDidChangeActiveDebugSession(() => this.scheduleRefresh(30)),
      vscode.debug.onDidStartDebugSession(s => {
        this.registry.setLaunchConfiguration(s.configuration, s.workspaceFolder);
        this.scheduleRefresh(30);
      }),
      vscode.debug.onDidTerminateDebugSession(s => { this.sessionCaches.delete(s.id); this.scheduleRefresh(30); }),
      this.registry.onDidChange(() => this.scheduleRefresh(30)),
      vscode.workspace.onDidChangeConfiguration(e => { if (e.affectsConfiguration('imageWatch')) this.scheduleRefresh(30); }),
    );
  }

  // ------------------------------------------------------------------------------------------
  // Hosts (webview panel / webview view)

  attach(webview: vscode.Webview): vscode.Disposable {
    this.hosts.add(webview);
    const sub = webview.onDidReceiveMessage((m: FromWebview) => void this.onMessage(webview, m));
    return new vscode.Disposable(() => { sub.dispose(); this.hosts.delete(webview); });
  }

  private post(webview: vscode.Webview | undefined, msg: ToWebview): void {
    const targets = webview ? [webview] : [...this.hosts];
    for (const w of targets) void w.postMessage(msg).then(undefined, () => undefined);
  }

  private hostState(): HostState {
    return {
      generation: this.generation,
      debugging: this.debugging,
      running: this.running,
      items: this.items.map(i =>
        i.gen === this.generation || i.state.status === 'unavailable'
          ? i.state
          : { id: i.id, section: i.section, expr: i.expr, status: 'pending' as const }),
    };
  }

  /** Sends a message to every open Image & Tensor Watch webview. */
  broadcast(msg: ToWebview): void {
    this.post(undefined, msg);
  }

  postState(webview?: vscode.Webview): void {
    this.post(webview, { type: 'state', state: this.hostState() });
  }

  private async onMessage(webview: vscode.Webview, m: FromWebview): Promise<void> {
    switch (m.type) {
      case 'ready':
        if (m.hostId) this.stats.hostIds.push(m.hostId);
        this.stats.ready++;
        this.postState(webview);
        if (this.pendingShow) { this.post(webview, { type: 'show', ...this.pendingShow }); this.pendingShow = undefined; }
        break;
      case 'addWatch': this.addWatch(m.expr); break;
      case 'editWatch': {
        const w = this.watches.find(x => x.id === m.id);
        if (w && m.expr.trim()) { w.expr = m.expr.trim(); this.saveWatches(); this.watchesChanged(); }
        break;
      }
      case 'removeWatch': this.removeWatch(m.id); break;
      case 'refresh': this.scheduleRefresh(0); break;
      case 'requestImage': await this.sendImage(webview, m.id, m.generation); break;
      case 'copy': await vscode.env.clipboard.writeText(m.text); break;
      case 'copyImage': {
        const notify = (level: 'info' | 'warning', text: string) => void this.onMessage(webview, { type: 'notify', level, text });
        try {
          await copyPngToClipboard(Buffer.from(m.dataUrl.replace(/^data:image\/png;base64,/, ''), 'base64'));
          notify('info', `Copied ${m.width}\u00d7${m.height} image to the clipboard.`);
        } catch (e) {
          notify('warning', `Could not copy the image to the clipboard (${e instanceof Error ? e.message : e}). Use "Save as PNG" instead.`);
        }
        break;
      }
      case 'notify':
        this.stats.notifications.push(m.text);
        if (m.level === 'warning') void vscode.window.showWarningMessage(m.text);
        else vscode.window.setStatusBarMessage(`Image & Tensor Watch: ${m.text}`, 4000);
        break;
      case 'log': this.log.appendLine(`[webview] ${m.text}`); break;
      case 'savePng': {
        const folder = vscode.workspace.workspaceFolders?.[0]?.uri;
        const name = m.name.replace(/[^\w.-]+/g, '_').replace(/^_+|_+$/g, '') || 'image';
        const uri = await vscode.window.showSaveDialog({
          defaultUri: folder ? vscode.Uri.joinPath(folder, `${name}.png`) : undefined,
          filters: { 'PNG image': ['png'] },
        });
        if (!uri) return;
        const b64 = m.dataUrl.replace(/^data:image\/png;base64,/, '');
        await vscode.workspace.fs.writeFile(uri, Buffer.from(b64, 'base64'));
        this.post(webview, { type: 'saved', path: uri.fsPath });
        break;
      }
    }
  }

  // ------------------------------------------------------------------------------------------
  // Watch list

  addWatch(expr: string, show = false): string | undefined {
    const e = expr.trim();
    if (!e) return undefined;
    let w = this.watches.find(x => x.expr === e);
    if (!w) {
      w = { id: `w:${this.nextId++}`, expr: e };
      this.watches.push(w);
      this.saveWatches();
    }
    this.watchesChanged();
    if (show) {
      // Deliver once: to the open webviews, or to the first one that becomes ready.
      if (this.hosts.size) this.post(undefined, { type: 'show', id: w.id });
      else this.pendingShow = { id: w.id };
    }
    return w.id;
  }

  removeWatch(id: string): void {
    this.watches = this.watches.filter(w => w.id !== id);
    this.saveWatches();
    if (this.pendingShow?.id === id) this.pendingShow = undefined;
    this.watchesChanged();
  }

  clearWatches(): void {
    this.watches = [];
    this.saveWatches();
    this.pendingShow = undefined;
    this.watchesChanged();
  }

  /** Shows watch list changes right away (new items pending) and re-evaluates. */
  private watchesChanged(): void {
    this.rebuildItems(this.lastLocals);
    this.postState();
    this.scheduleRefresh(0);
  }

  private saveWatches(): void {
    void this.context.workspaceState.update(WATCHES_KEY, this.watches);
  }

  /** Rebuilds the item list from watches + locals, keeping existing item state. */
  private rebuildItems(locals: { expr: string; probed: boolean }[]): void {
    const old = new Map(this.items.map(i => [i.id, i]));
    const mk = (id: string, section: Section, expr: string, probed = false): Item => {
      const prev = old.get(id);
      if (prev && prev.expr === expr) return prev;
      return { id, section, expr, probed, state: { id, section, expr, status: 'pending' } };
    };
    this.items = [
      ...this.watches.map(w => mk(w.id, 'watch', w.expr)),
      ...locals.map(l => mk(`l:${l.expr}`, 'locals', l.expr, l.probed)),
    ];
  }

  // ------------------------------------------------------------------------------------------
  // Refresh

  scheduleRefresh(delayMs: number): void {
    if (this.refreshTimer) clearTimeout(this.refreshTimer);
    this.refreshTimer = setTimeout(() => {
      this.refreshTimer = undefined;
      this.refreshChain = this.refreshChain.then(() => this.refresh()).catch(e => this.log.appendLine(`refresh failed: ${e}`));
    }, delayMs);
  }

  /** Resolves when pending refreshes are done (used by tests). */
  async settle(): Promise<void> {
    while (this.refreshTimer) await new Promise(r => setTimeout(r, 20));
    await this.refreshChain;
  }

  private async activeFrame(session: vscode.DebugSession): Promise<number | undefined> {
    const item = vscode.debug.activeStackItem;
    if (item instanceof vscode.DebugStackFrame && item.session.id === session.id) return item.frameId;
    let threadId: number | undefined;
    if (item instanceof vscode.DebugThread && item.session.id === session.id) threadId = item.threadId;
    // A focused frame means the debuggee is stopped; otherwise only probe when we have not seen it run.
    if (this.running) return undefined;
    try {
      if (threadId === undefined) {
        const threads = await session.customRequest('threads');
        threadId = threads?.threads?.[0]?.id;
      }
      if (threadId === undefined) return undefined;
      const st = await session.customRequest('stackTrace', { threadId, startFrame: 0, levels: 1 });
      return st?.stackFrames?.[0]?.id;
    } catch {
      return undefined;
    }
  }

  private async refresh(): Promise<void> {
    const settings = readSettings();
    const session = vscode.debug.activeDebugSession;
    this.debugging = !!session;
    if (!session) {
      this.running = false;
      this.generation++;
      this.pixelCache.clear();
      this.lastLocals = [];
      this.rebuildItems([]);
      for (const i of this.items) { i.resolved = undefined; i.state = { ...i.state, status: 'unavailable', error: undefined, info: undefined }; }
      this.postState();
      return;
    }
    const frameId = await this.activeFrame(session);
    if (frameId === undefined) {
      this.postState();
      return;
    }
    this.running = false;
    const gen = ++this.generation;
    this.readToken.cancelled = true;
    this.readToken = { cancelled: false };
    this.stats.refreshes++;
    const tRefresh = Date.now();
    this.pixelCache.clear();
    let sessionCache = this.sessionCaches.get(session.id);
    if (!sessionCache) this.sessionCaches.set(session.id, sessionCache = new Map());
    const dap = new DapBackend(session, frameId, sessionCache);
    const python = isPythonSession(session);
    // C/C++ expressions are partly evaluated locally; Python ones always by the debugger.
    const backend = python ? dap : new LocalEvalBackend(dap);
    const ctx: ResolveContext = { natvis: this.registry.natvis, userDescriptors: this.registry.descriptors, builtins: settings.builtinTypes, python };
    this.frameId = frameId;
    if (python && this.pyUnreleased.size) await this.releasePythonSnapshots(session, frameId);

    let locals: { expr: string; probed: boolean }[] = [];
    if (settings.localsEnabled) {
      try {
        locals = await this.scanLocals(dap, ctx, settings);
      } catch (e) {
        this.log.appendLine(`locals scan failed: ${e instanceof Error ? e.message : e}`);
      }
    }
    this.stats.lastLocalsMs = Date.now() - tRefresh;
    if (gen !== this.generation) return;
    this.lastLocals = locals;
    this.rebuildItems(locals);

    await Promise.all(this.items.map(async item => {
      try {
        const r = await resolveTree(backend, item.expr, ctx, settings.defaultChannelOrder);
        item.resolved = r;
        item.gen = gen;
        item.state = { id: item.id, section: item.section, expr: item.expr, status: 'ok', info: this.itemInfo(r) };
      } catch (e) {
        item.resolved = undefined;
        item.gen = gen;
        const msg = e instanceof Error ? e.message : String(e);
        const notImage = e instanceof ResolveError && e.notAnImage;
        item.state = { id: item.id, section: item.section, expr: item.expr, status: 'error', error: msg };
        if (item.probed && notImage) item.state.status = 'unavailable';
      }
    }));
    if (gen !== this.generation) return;
    // Probed locals that turned out not to be images are dropped.
    this.items = this.items.filter(i => !(i.probed && i.state.status === 'unavailable'));
    this.stats.lastRefreshMs = Date.now() - tRefresh;
    this.log.appendLine(`refresh #${gen}: ${this.items.length} items in ${this.stats.lastRefreshMs} ms (locals scan ${this.stats.lastLocalsMs} ms${backend instanceof LocalEvalBackend ? `, ${backend.stats.local} local / ${backend.stats.remote} debugger evaluations` : ''})`);
    this.postState();
  }

  private itemInfo(r: ResolvedNode): ItemInfo {
    const m = r.meta;
    if (r.kind === 'tensor') {
      const t = r.tensor.tensor;
      return {
        width: m.width, height: m.height, channels: m.channels, elementType: m.elementType, format: m.format,
        bytes: treeBytes(r),
        typeName: r.tensor.typeName,
        source: r.tensor.source,
        range: t.dtype === 'bool' ? [0, 1] : undefined,
        tensor: { shape: [...t.shape], dtype: t.dtype },
      };
    }
    const leaf = r.kind === 'image' ? r.image : undefined;
    return {
      width: m.width,
      height: m.height,
      channels: m.channels,
      elementType: m.elementType,
      format: m.format,
      bytes: treeBytes(r),
      typeName: leaf ? leaf.typeName : `@${r.kind === 'op' ? r.name : ''}`,
      source: leaf ? leaf.source : `operator on ${leaves(r).map(l => l.expr).join(', ')}`,
      range: leaf?.info.range,
    };
  }

  private async scanLocals(backend: DapBackend, ctx: ResolveContext, settings: Settings): Promise<{ expr: string; probed: boolean }[]> {
    const scopes = await backend.scopes();
    let picked = scopes.filter(s => !s.expensive && (/local|argument|param|auto/i.test(s.name) || s.presentationHint === 'locals' || s.presentationHint === 'arguments'));
    if (!picked.length && scopes.length && !scopes[0].expensive) picked = [scopes[0]];
    const vars = (await Promise.all(picked.map(s => backend.variables(s.variablesReference)))).flat();
    const out: { expr: string; probed: boolean }[] = [];
    const seen = new Set<string>();
    const count = new Map<string, number>();
    for (const v of vars) { const e = v.evaluateName || v.name; count.set(e, (count.get(e) ?? 0) + 1); }
    for (const v of vars) {
      if (out.length >= 64) break;
      const expr = v.evaluateName || v.name;
      if (!expr || seen.has(expr)) continue;
      if (ctx.python) {
        // By type name only (probing would evaluate every Python variable).
        if (isPythonTensorType(v.type)) { seen.add(expr); out.push({ expr, probed: true }); }
        continue;
      }
      const t = normalizeTypeName(v.type ?? '');
      if (!t) continue;
      const pointee = pointeeType(t);
      if (isKnownImageType(t, ctx) || (pointee && isKnownImageType(pointee, ctx))) {
        seen.add(expr);
        out.push({ expr, probed: false });
        // Shadowed names: the listed variable may not be the one `evaluate` finds.
        if ((isTorchTensorType(t) || (pointee && isTorchTensorType(pointee))) && count.get(expr) === 1) backend.seed(expr, v);
      } else if (settings.localsProbe === 'all' && v.variablesReference > 0 && !pointee && !t.includes('[')
        && !/^std::|^class std::|lambda|^\(/.test(t) && !PRIMITIVE.test(t)) {
        seen.add(expr);
        out.push({ expr, probed: true });
      }
    }
    return out;
  }

  // ------------------------------------------------------------------------------------------
  // Pixels

  private async sendImage(webview: vscode.Webview, id: string, generation: number): Promise<void> {
    if (generation !== this.generation) return; // the webview will re-request for the new generation
    const item = this.items.find(i => i.id === id);
    const session = vscode.debug.activeDebugSession;
    if (!item || item.gen !== generation) return; // not re-resolved yet; a state post follows
    const info = item.state.info;
    if (!item.resolved || !session || item.state.status !== 'ok' || !info) {
      this.post(webview, { type: 'imageError', id, generation, error: item.state.error ?? 'not available' });
      return;
    }
    const settings = readSettings();
    const bytes = treeBytes(item.resolved);
    if (bytes > settings.maxImageSizeMB * 1024 * 1024) {
      this.post(webview, { type: 'imageError', id, generation, error: `image is ${(bytes / 1048576).toFixed(1)} MB, above imageWatch.maxImageSizeMB (${settings.maxImageSizeMB})` });
      return;
    }
    let entry = this.pixelCache.get(id);
    if (!entry || entry.generation !== generation) {
      const tree = item.resolved;
      const token = this.readToken;
      const promise = tree.kind === 'tensor'
        ? this.fetchTensor(session, tree.tensor.tensor, settings, token).then(t => ({ data: t.data, partial: t.partial }))
        : evaluateTree(tree, leaf => this.fetchPixels(session, leaf.info, settings, token)).then(r => ({ data: r.packed.data, partial: r.partial }));
      entry = { generation, promise };
      this.pixelCache.set(id, entry);
    }
    try {
      const { data, partial } = await entry.promise;
      if (generation !== this.generation) return;
      const buf = data.buffer as ArrayBuffer;
      this.stats.imagesSent++;
      this.post(webview, { type: 'image', id, generation, info, buffer: buf, partial });
    } catch (e) {
      if (this.pixelCache.get(id) === entry) this.pixelCache.delete(id);
      // Reads cancelled because the debuggee continued: the next stop brings a new generation.
      if (generation !== this.generation || e instanceof MemoryReadError && e.message === 'cancelled') return;
      this.post(webview, { type: 'imageError', id, generation, error: e instanceof Error ? e.message : String(e) });
    }
  }

  private async fetchTensor(session: vscode.DebugSession, t: TensorInfo, settings: Settings, token?: { cancelled: boolean }): Promise<PackedTensor & { partial: boolean }> {
    const t0 = Date.now();
    if (t.source.kind === 'python') {
      const bytes = await this.fetchPythonBytes(session, this.frameId, t.source.expr, tensorDenseBytes(t), token);
      const packed = gatherTensor(t, bytes);
      this.log.appendLine(`read Python tensor [${t.shape.join(', ')}] ${t.dtype} (${bytes.length} bytes) in ${Date.now() - t0} ms`);
      return { ...packed, partial: false };
    }
    const chunk = Math.max(4, settings.readChunkKB) * 1024;
    const span = tensorByteSpan(t);
    const { bytes, unreadable } = await readMemory(session, tensorReadStart(t as TensorInfo & { source: { kind: 'memory' } }), span, chunk, token);
    const packed = gatherTensor(t, bytes);
    this.log.appendLine(`read tensor [${t.shape.join(', ')}] ${t.dtype} (${span} bytes) in ${Date.now() - t0} ms${unreadable ? `, ${unreadable} unreadable bytes` : ''}`);
    return { ...packed, partial: unreadable > 0 };
  }

  /**
   * A Python tensor's bytes: snapshot once (contiguous CPU uint8 copy in sys.__dict__), read in base64
   * chunks with the "clipboard" context (not truncated), then released.
   */
  private async fetchPythonBytes(session: vscode.DebugSession, frameId: number | undefined, expr: string, byteLength: number, token?: { cancelled: boolean }): Promise<Uint8Array> {
    const key = `_image_watch_snapshot_${process.pid}_${++this.snapshotCounter}`;
    try {
      await evaluateIn(session, frameId, snapshotExpr(expr, key), 'watch');
      const size = Number(await evaluateIn(session, frameId, snapshotSizeExpr(key), 'watch'));
      if (size !== byteLength) throw new Error(`tensor changed while reading (${size} bytes, expected ${byteLength})`);
      const out = new Uint8Array(byteLength);
      for (let off = 0; off < byteLength; off += PY_CHUNK) {
        if (token?.cancelled) throw new MemoryReadError('cancelled');
        const end = Math.min(byteLength, off + PY_CHUNK);
        const b64 = parsePyStr(await evaluateIn(session, frameId, chunkExpr(key, off, end), 'clipboard'));
        const chunk = Buffer.from(b64, 'base64');
        if (chunk.length !== end - off) throw new Error(`short read of the tensor (${chunk.length} of ${end - off} bytes)`);
        out.set(chunk, off);
      }
      return out;
    } finally {
      await evaluateIn(session, frameId, releaseExpr(key), 'watch').catch(() => this.pyUnreleased.add(key));
    }
  }

  /** Releases Python snapshots left behind by interrupted reads (called when stopped). */
  private async releasePythonSnapshots(session: vscode.DebugSession, frameId: number): Promise<void> {
    for (const key of [...this.pyUnreleased]) {
      try {
        await evaluateIn(session, frameId, releaseExpr(key), 'watch');
        this.pyUnreleased.delete(key);
      } catch { /* try again at the next stop */ }
    }
  }

  private async fetchPixels(session: vscode.DebugSession, info: ImageInfo, settings: Settings, token?: { cancelled: boolean }): Promise<{ packed: PackedImage; partial: boolean }> {
    const t0 = Date.now();
    const chunk = Math.max(4, settings.readChunkKB) * 1024;
    const planes = await Promise.all(planeLayouts(info).map(p => readMemory(session, p.address, p.byteLength, chunk, token)));
    const packed = packImage(info, planes.map(p => p.bytes));
    const unreadable = planes.reduce((a, p) => a + p.unreadable, 0);
    this.log.appendLine(`read ${info.width}x${info.height} ${info.elementType}x${packed.channels} (${totalByteLength(info)} bytes) in ${Date.now() - t0} ms${unreadable ? `, ${unreadable} unreadable bytes` : ''}`);
    return { packed, partial: unreadable > 0 };
  }

  // ------------------------------------------------------------------------------------------

  /** For tests: current item states. */
  get itemStates(): ItemState[] { return this.items.map(i => i.state); }

  /** For tests: fetch packed pixels of an item directly. */
  async pixelsFor(id: string): Promise<PackedImage | undefined> {
    const item = this.items.find(i => i.id === id);
    const session = vscode.debug.activeDebugSession;
    if (!item?.resolved || !session || item.resolved.kind === 'tensor') return undefined;
    const settings = readSettings();
    return (await evaluateTree(item.resolved, leaf => this.fetchPixels(session, leaf.info, settings))).packed;
  }

  /** For tests: fetch a tensor item's data directly. */
  async tensorFor(id: string): Promise<PackedTensor | undefined> {
    const item = this.items.find(i => i.id === id);
    const session = vscode.debug.activeDebugSession;
    if (item?.resolved?.kind !== 'tensor' || !session) return undefined;
    return this.fetchTensor(session, item.resolved.tensor.tensor, readSettings());
  }

  dispose(): void {
    if (this.refreshTimer) clearTimeout(this.refreshTimer);
    this.disposables.forEach(d => d.dispose());
  }
}
