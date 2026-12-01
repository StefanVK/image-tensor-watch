import { pixelView } from '../src/core/image';
import { isFloatType } from '../src/core/pixelTypes';
import { effectiveRange, renderRgba } from '../src/core/render';
import type { FromWebview, HostState, ItemState, ToWebview } from '../src/protocol';
import { button, el } from './dom';
import { defaultChannelsLast, sliceGeometry } from '../src/core/tensor';
import { DEFAULT_OPTIONS, ImageView, LoadedImage, SliceState, statsOf, ViewHost, ViewOptions, Viewport } from './view';

interface VsCodeApi { postMessage(m: FromWebview): void; getState(): unknown; setState(s: unknown): void }
declare function acquireVsCodeApi(): VsCodeApi;
const vscode = acquireVsCodeApi();

type Layout = '1' | '2h' | '2v' | '4';
const VIEW_COUNT: Record<Layout, number> = { '1': 1, '2h': 2, '2v': 2, '4': 4 };
const THUMB_MAX_BYTES = 8 * 1024 * 1024;
const THUMB = 40;

interface Persisted {
  layout: Layout;
  linked: boolean;
  sidebarWidth: number;
  sidebarHidden: boolean;
  active: number;
  views: { itemId?: string; opts: ViewOptions; viewport?: Viewport; slice?: SliceState }[];
}

class App implements ViewHost {
  readonly hostId = Math.random().toString(36).slice(2);
  private state: HostState = { generation: 0, debugging: false, running: false, items: [] };
  private readonly images = new Map<string, LoadedImage>();
  private readonly errors = new Map<string, { generation: number; error: string }>();
  private readonly requested = new Map<string, number>();
  private readonly thumbs = new Map<string, { generation: number; canvas: HTMLCanvasElement }>();
  private readonly views: ImageView[] = [];
  private active = 0;
  private layout: Layout = '1';
  private linked = true;
  private sidebarWidth = 220;
  private sidebarHidden = false;
  /** Last known expression per item id (for views whose item went away). */
  private readonly knownExprs = new Map<string, string>();
  /** A watch expression is being renamed: don't rebuild the list under the input. */
  private editing = false;

  private readonly root: HTMLElement;
  private readonly sidebar: HTMLElement;
  private readonly list: HTMLElement;
  private readonly grid: HTMLElement;
  private readonly status: HTMLElement;
  private readonly linkBox: HTMLInputElement;
  private readonly layoutButtons = new Map<Layout, HTMLButtonElement>();

  constructor() {
    const saved = vscode.getState() as Persisted | undefined;
    if (saved) {
      this.layout = saved.layout ?? '1';
      this.linked = saved.linked ?? true;
      this.sidebarWidth = saved.sidebarWidth ?? 220;
      this.sidebarHidden = saved.sidebarHidden ?? false;
      this.active = saved.active ?? 0;
    }

    for (let i = 0; i < 4; i++) {
      const v = new ImageView(this, i);
      const sv = saved?.views?.[i];
      if (sv) {
        v.itemId = sv.itemId;
        v.setOptions({ ...DEFAULT_OPTIONS, ...sv.opts });
        if (sv.viewport) v.setViewport(sv.viewport);
        if (sv.slice) v.setSlice(sv.slice);
      }
      this.views.push(v);
    }

    // Toolbar
    const layoutBtn = (l: Layout, label: string, title: string) => {
      const b = button(label, title, () => this.setLayout(l), 'layout-btn');
      this.layoutButtons.set(l, b);
      return b;
    };
    this.linkBox = el('input', { type: 'checkbox', id: 'link' });
    this.linkBox.checked = this.linked;
    this.linkBox.addEventListener('change', () => {
      this.linked = this.linkBox.checked;
      if (this.linked) this.onViewportChange(this.views[this.active]);
      this.persist();
    });
    this.status = el('span', { class: 'host-status' });
    const toolbar = el('div', { class: 'toolbar' },
      button('☰', 'Toggle image list', () => { this.sidebarHidden = !this.sidebarHidden; this.applySidebar(); this.persist(); }),
      el('span', { class: 'sep' }),
      layoutBtn('1', '□', 'Single view'),
      layoutBtn('2h', '◫', 'Two views side by side'),
      layoutBtn('2v', '⊟', 'Two views stacked'),
      layoutBtn('4', '⊞', 'Four views'),
      el('label', { class: 'link', title: 'Link zoom, pan and cursor of all views' }, this.linkBox, 'Link views'),
      el('span', { class: 'sep' }),
      button('↻', 'Refresh', () => this.post({ type: 'refresh' })),
      this.status,
    );

    // Sidebar
    const addInput = el('input', { class: 'add-input', type: 'text', placeholder: 'Add expression…  (Enter)', spellcheck: 'false' });
    addInput.addEventListener('keydown', e => {
      if (e.key === 'Enter' && addInput.value.trim()) {
        this.post({ type: 'addWatch', expr: addInput.value.trim() });
        addInput.value = '';
      }
    });
    this.list = el('div', { class: 'list' });
    this.sidebar = el('div', { class: 'sidebar' }, addInput, this.list);
    const splitter = el('div', { class: 'splitter' });
    this.bindSplitter(splitter);

    this.grid = el('div', { class: 'views' }, ...this.views.map(v => v.el));
    const body = el('div', { class: 'body' }, this.sidebar, splitter, this.grid);
    this.root = el('div', { class: 'app' }, toolbar, body);
    document.getElementById('app')!.replaceWith(this.root);

    window.addEventListener('message', e => this.onMessage(e.data as ToWebview));
    this.setLayout(this.layout, false);
    this.applySidebar();
    this.setActiveView(Math.min(this.active, VIEW_COUNT[this.layout] - 1));
    this.renderList();
    this.post({ type: 'ready', hostId: this.hostId });
  }

  private post(m: FromWebview): void { vscode.postMessage(m); }

  private persist(): void {
    const s: Persisted = {
      layout: this.layout, linked: this.linked, sidebarWidth: this.sidebarWidth, sidebarHidden: this.sidebarHidden,
      active: this.active, views: this.views.map(v => ({ itemId: v.itemId, opts: v.opts, viewport: v.viewport, slice: v.slice })),
    };
    vscode.setState(s);
  }

  // ---------------------------------------------------------------------------------------------
  // Layout

  private setLayout(l: Layout, persist = true): void {
    this.layout = l;
    this.grid.className = `views layout-${l}`;
    const n = VIEW_COUNT[l];
    this.views.forEach((v, i) => { v.el.style.display = i < n ? '' : 'none'; if (i < n) v.requestDraw(); });
    for (const [k, b] of this.layoutButtons) b.classList.toggle('on', k === l);
    if (this.active >= n) this.setActiveView(0);
    this.requestNeeded();
    if (persist) this.persist();
  }

  private applySidebar(): void {
    this.sidebar.style.width = `${this.sidebarWidth}px`;
    this.root.classList.toggle('no-sidebar', this.sidebarHidden);
    this.views.forEach(v => v.requestDraw());
  }

  private bindSplitter(s: HTMLElement): void {
    s.addEventListener('pointerdown', e => {
      s.setPointerCapture(e.pointerId);
      const x0 = e.clientX, w0 = this.sidebarWidth;
      const move = (ev: PointerEvent) => { this.sidebarWidth = Math.max(120, Math.min(600, w0 + ev.clientX - x0)); this.applySidebar(); };
      const up = () => { s.removeEventListener('pointermove', move); s.removeEventListener('pointerup', up); this.persist(); };
      s.addEventListener('pointermove', move);
      s.addEventListener('pointerup', up);
    });
  }

  private visibleViews(): ImageView[] { return this.views.slice(0, VIEW_COUNT[this.layout]); }

  private setActiveView(i: number): void {
    this.active = i;
    this.views.forEach((v, k) => v.setActive(k === i && VIEW_COUNT[this.layout] > 1));
    this.renderList();
  }

  // ---------------------------------------------------------------------------------------------
  // Messages

  private onMessage(m: ToWebview): void {
    switch (m.type) {
      case 'state': this.onState(m.state); break;
      case 'image': {
        const data = pixelView(m.info.elementType, m.buffer);
        let img: LoadedImage;
        if (m.info.tensor) {
          // The whole tensor; `packed` is its default slice (thumbnails).
          const shape = m.info.tensor.shape;
          const g = sliceGeometry(shape, defaultChannelsLast(shape));
          const packed = { width: g.width, height: g.height, channels: g.channels, elementType: m.info.elementType, data: data.subarray(0, g.width * g.height * g.channels) };
          img = { id: m.id, generation: m.generation, info: m.info, packed, partial: m.partial, tensor: { shape, data, stats: new Map() } };
        } else {
          const packed = { width: m.info.width, height: m.info.height, channels: m.info.channels, elementType: m.info.elementType, data };
          img = { id: m.id, generation: m.generation, info: m.info, packed, partial: m.partial };
        }
        this.images.set(m.id, img);
        this.evictLarge();
        this.errors.delete(m.id);
        this.thumbs.delete(m.id);
        for (const v of this.views) if (v.itemId === m.id) v.setImage(img);
        this.renderList();
        break;
      }
      case 'imageError':
        if (m.generation !== this.state.generation) break;
        this.errors.set(m.id, { generation: m.generation, error: m.error });
        for (const v of this.views) if (v.itemId === m.id) { v.setImage(undefined); v.setMessage(m.error); }
        this.renderList();
        break;
      case 'show': {
        let target = this.active;
        if (m.newView) {
          const free = this.visibleViews().findIndex(v => !v.itemId);
          if (free >= 0) target = free;
        }
        this.assign(this.views[target], m.id);
        break;
      }
      case 'saved': break;
      case 'contextCommand':
        if (m.hostId === this.hostId) this.views[m.viewIndex]?.runMenuCommand(m.command);
        break;
    }
  }

  private onState(s: HostState): void {
    const genChanged = s.generation !== this.state.generation;
    this.state = s;
    const byId = new Map(s.items.map(i => [i.id, i]));
    for (const i of s.items) this.knownExprs.set(i.id, i.expr);
    // Drop cached data for items that are gone.
    for (const id of [...this.images.keys()]) if (!byId.has(id)) this.images.delete(id);
    for (const id of [...this.thumbs.keys()]) if (!byId.has(id)) this.thumbs.delete(id);

    for (const v of this.views) {
      if (!v.itemId) { v.setMessage(this.emptyMessage()); continue; }
      const it = byId.get(v.itemId);
      if (!it) {
        v.setImage(undefined);
        v.setMessage(s.debugging ? `${this.labelFor(v.itemId)}: not available in this frame` : 'No debug session');
        continue;
      }
      if (it.status === 'error') { v.setImage(undefined); v.setMessage(`${it.expr}: ${it.error}`); }
      else if (it.status === 'unavailable') { v.setMessage(s.debugging ? 'Not available' : 'No debug session'); }
      else if (it.status === 'pending' && !v.image) v.setMessage('Evaluating…');
    }
    if (genChanged) this.requested.clear();
    this.requestNeeded();
    this.renderList();
    this.status.textContent = !s.debugging ? 'No debug session' : s.running ? 'Running…' : 'Stopped';
    this.root.classList.toggle('running', s.running);
  }

  private emptyMessage(): string {
    return this.state.items.length
      ? 'Click an image in the list (or drag it here)'
      : 'Add an expression, or right-click a variable → "Add to Image & Tensor Watch"';
  }

  private item(id: string): ItemState | undefined { return this.state.items.find(i => i.id === id); }

  /** Requests pixel data for displayed images first, then small images for thumbnails. */
  private requestNeeded(): void {
    const gen = this.state.generation;
    const want: string[] = [];
    for (const v of this.visibleViews()) if (v.itemId) want.push(v.itemId);
    for (const it of this.state.items) if (it.status === 'ok' && it.info && it.info.bytes <= THUMB_MAX_BYTES) want.push(it.id);
    for (const id of want) {
      const it = this.item(id);
      if (!it || it.status !== 'ok') continue;
      if (this.requested.get(id) === gen) continue;
      if (this.images.get(id)?.generation === gen) continue;
      this.requested.set(id, gen);
      this.post({ type: 'requestImage', id, generation: gen });
      for (const v of this.views) if (v.itemId === id && !v.image) v.setMessage('Loading…');
    }
  }

  /** Drops large images that no visible view shows (they are re-requested when shown again). */
  private evictLarge(): void {
    const shown = new Set(this.visibleViews().map(v => v.itemId));
    for (const [id, img] of this.images) {
      // Same predicate as requestNeeded: smaller images are kept for thumbnails.
      if (!shown.has(id) && img.info.bytes > THUMB_MAX_BYTES) {
        this.images.delete(id);
        this.requested.delete(id);
      }
    }
  }

  private assign(v: ImageView, id: string): void {
    const it0 = this.item(id);
    // Cached pixels are only shown while the item is valid (or being re-evaluated).
    const img = it0 && (it0.status === 'ok' || it0.status === 'pending') ? this.images.get(id) : undefined;
    v.setItem(id, img, this.linked && this.visibleViews().some(o => o !== v && o.image));
    if (this.linked) {
      const other = this.visibleViews().find(o => o !== v && o.image);
      if (other) v.setViewport(other.viewport);
    }
    if (!img) {
      const it = this.item(id);
      const err = this.errors.get(id);
      v.setMessage(
        it?.status === 'error' ? `${it.expr}: ${it.error}`
          : it?.status === 'unavailable' || !it ? (this.state.debugging ? 'Not available' : 'No debug session')
            : it.status === 'pending' ? 'Evaluating…'
              : err && err.generation === this.state.generation ? err.error : 'Loading…');
    }
    this.requestNeeded();
    this.evictLarge();
    this.renderList();
    this.persist();
  }

  // ---------------------------------------------------------------------------------------------
  // ViewHost

  onActivate(v: ImageView): void { if (v.index !== this.active) this.setActiveView(v.index); }

  onViewportChange(v: ImageView): void {
    if (this.linked) for (const o of this.views) if (o !== v) o.setViewport(v.viewport);
    this.persistSoon();
  }

  onHover(v: ImageView, px: { x: number; y: number } | undefined): void {
    if (this.linked) for (const o of this.visibleViews()) if (o !== v) o.setLinkedHover(px);
  }

  onOptionsChange(): void { this.persist(); }
  onDropItem(v: ImageView, id: string): void { this.assign(v, id); }
  onCopy(text: string): void { this.post({ type: 'copy', text }); }
  onNotify(level: 'info' | 'warning', text: string): void { this.post({ type: 'notify', level, text }); }
  onCopyImage(name: string, dataUrl: string, width: number, height: number): void { this.post({ type: 'copyImage', name, dataUrl, width, height }); }
  labelFor(id: string): string { return this.item(id)?.expr ?? this.knownExprs.get(id) ?? id.replace(/^l:/, ''); }

  onSave(v: ImageView): void {
    const c = v.renderedCanvas();
    if (!c || !v.itemId) return;
    this.post({ type: 'savePng', name: this.labelFor(v.itemId), dataUrl: c.toDataURL('image/png') });
  }

  private persistTimer = 0;
  private persistSoon(): void {
    if (this.persistTimer) return;
    this.persistTimer = window.setTimeout(() => { this.persistTimer = 0; this.persist(); }, 300);
  }

  // ---------------------------------------------------------------------------------------------
  // List

  private renderList(): void {
    if (this.editing) return;
    const sections: [string, ItemState[]][] = [
      ['Watch', this.state.items.filter(i => i.section === 'watch')],
      ['Locals', this.state.items.filter(i => i.section === 'locals')],
    ];
    const shown = new Set(this.visibleViews().map(v => v.itemId));
    const activeId = this.views[this.active]?.itemId;
    const frag: Node[] = [];
    for (const [title, items] of sections) {
      frag.push(el('div', { class: 'section' }, title));
      if (!items.length) {
        frag.push(el('div', { class: 'empty' }, title === 'Watch' ? 'No watched expressions' : this.state.debugging ? (this.state.running ? 'Running…' : 'No images in this frame') : 'Not debugging'));
      }
      for (const it of items) frag.push(this.renderItem(it, shown.has(it.id), it.id === activeId));
    }
    this.list.replaceChildren(...frag);
  }

  private renderItem(it: ItemState, shown: boolean, active: boolean): HTMLElement {
    const thumb = it.status === 'ok' || it.status === 'pending' ? this.thumbnail(it.id) : undefined;
    const name = el('div', { class: 'name', title: it.expr }, it.expr);
    let desc: string;
    const err = this.errors.get(it.id);
    if (it.status === 'ok' && it.info) {
      const i = it.info;
      desc = i.tensor
        ? `[${i.tensor.shape.join('×')}] ${i.tensor.dtype}`
        : `${i.width}×${i.height} ${i.elementType}${i.channels > 1 ? '×' + i.channels : ''}`;
      if (err && err.generation === this.state.generation) desc += ` — ${err.error}`;
    } else if (it.status === 'error') desc = it.error ?? 'error';
    else if (it.status === 'pending') desc = 'evaluating…';
    else desc = this.state.debugging ? 'not available' : 'no debug session';
    const meta = el('div', { class: 'meta' }, name, el('div', { class: `desc ${it.status}`, title: desc }, desc));
    const row = el('div', { class: `item ${it.status}${shown ? ' shown' : ''}${active ? ' active' : ''}`, draggable: 'true' },
      thumb ?? el('div', { class: 'thumb placeholder' }), meta);
    if (it.section === 'watch') {
      row.append(button('×', 'Remove', () => this.post({ type: 'removeWatch', id: it.id }), 'remove'));
      name.addEventListener('dblclick', e => { e.stopPropagation(); this.editWatch(it, name); });
    }
    row.dataset.vscodeContext = JSON.stringify({
      webviewSection: 'item', preventDefaultContextMenuItems: true,
      itemId: it.id, expr: it.expr, isWatch: it.section === 'watch',
    });
    row.addEventListener('click', () => this.assign(this.views[this.active], it.id));
    row.addEventListener('dragstart', e => {
      e.dataTransfer?.setData('application/x-imagewatch-item', it.id);
      e.dataTransfer!.effectAllowed = 'copy';
    });
    return row;
  }

  private editWatch(it: ItemState, name: HTMLElement): void {
    const input = el('input', { class: 'edit-input', type: 'text', spellcheck: 'false' });
    // Keep the default Cut/Copy/Paste menu while renaming.
    input.dataset.vscodeContext = JSON.stringify({ webviewSection: 'input', preventDefaultContextMenuItems: false });
    this.editing = true;
    input.value = it.expr;
    name.replaceWith(input);
    input.focus();
    input.select();
    let done = false;
    const finish = (commit: boolean) => {
      if (done) return;
      done = true;
      this.editing = false;
      if (commit && input.value.trim() && input.value.trim() !== it.expr) this.post({ type: 'editWatch', id: it.id, expr: input.value.trim() });
      this.renderList();
    };
    input.addEventListener('keydown', e => { if (e.key === 'Enter') finish(true); else if (e.key === 'Escape') finish(false); });
    input.addEventListener('blur', () => finish(true));
    input.addEventListener('click', e => e.stopPropagation());
  }

  /** Thumbnail from a nearest-neighbour downsample, rendered with the image's natural range. */
  private thumbnail(id: string): HTMLCanvasElement | undefined {
    const img = this.images.get(id);
    const cached = this.thumbs.get(id);
    // Evicted large images keep their thumbnail until a newer one is rendered.
    if (!img) return cached?.canvas;
    if (cached && cached.generation === img.generation) return cached.canvas;
    const { width: w, height: h, channels: nc, data } = img.packed;
    const s = Math.min(THUMB / w, THUMB / h, 8);
    const tw = Math.max(1, Math.round(w * s)), th = Math.max(1, Math.round(h * s));
    const small = { ...img.packed, width: tw, height: th, data: data.slice(0, 0) as typeof data };
    const sd = new (data.constructor as { new(n: number): typeof data })(tw * th * nc);
    for (let y = 0; y < th; y++) {
      const sy = Math.min(h - 1, Math.floor((y + 0.5) / s));
      for (let x = 0; x < tw; x++) {
        const sx = Math.min(w - 1, Math.floor((x + 0.5) / s));
        for (let c = 0; c < nc; c++) sd[(y * tw + x) * nc + c] = data[(sy * w + sx) * nc + c];
      }
    }
    small.data = sd;
    const opts = { rangeMode: isFloatType(img.info.elementType) || img.tensor ? 'auto' as const : 'type' as const, channel: -1, colormap: 'gray' as const, format: img.info.format, imageRange: img.info.range };
    const range = effectiveRange(img.packed, statsOf(img), opts);
    const rgba = renderRgba(small, range, opts);
    const c = el('canvas', { class: 'thumb', width: String(tw), height: String(th) });
    c.getContext('2d')!.putImageData(new ImageData(rgba, tw, th), 0, 0);
    this.thumbs.set(id, { generation: img.generation, canvas: c });
    return c;
  }
}

new App();
