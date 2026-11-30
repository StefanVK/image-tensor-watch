import type { PackedImage } from '../src/core/image';
import { channelNames, isFloatType } from '../src/core/pixelTypes';
import { ChannelStats, ColormapName, computeStats, DisplayOptions, effectiveRange, formatValue, RangeMode, renderRgba } from '../src/core/render';
import type { ItemInfo } from '../src/protocol';
import { button, el, select } from './dom';

export interface LoadedImage {
  id: string;
  generation: number;
  info: ItemInfo;
  packed: PackedImage;
  partial: boolean;
  stats?: ChannelStats[];
}

export function statsOf(img: LoadedImage): ChannelStats[] {
  return (img.stats ??= computeStats(img.packed));
}

/** Image coordinates at the view center + screen pixels per image pixel. */
export interface Viewport { cx: number; cy: number; scale: number }

export interface ViewOptions {
  rangeMode: RangeMode;
  customRange?: [number, number];
  channel: number;
  colormap: ColormapName;
}

export const DEFAULT_OPTIONS: ViewOptions = { rangeMode: 'type', channel: -1, colormap: 'gray' };

export interface ViewHost {
  onActivate(v: ImageView): void;
  onViewportChange(v: ImageView): void;
  onHover(v: ImageView, px: { x: number; y: number } | undefined): void;
  onOptionsChange(v: ImageView): void;
  onDropItem(v: ImageView, id: string): void;
  onSave(v: ImageView): void;
  onCopy(text: string): void;
  onNotify(level: 'info' | 'warning', text: string): void;
  labelFor(id: string): string;
  /** Identifies this webview in context-menu commands (several webviews may be open). */
  readonly hostId: string;
}

const MIN_SCALE = 1 / 64;
const MAX_SCALE = 512;
const MIN_FONT = 7;
/** Largest number of values "Copy Visible Values" puts on the clipboard. */
const MAX_COPY_VALUES = 1_000_000;

export class ImageView {
  readonly el: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly title: HTMLElement;
  private readonly statusLeft: HTMLElement;
  private readonly statusRight: HTMLElement;
  private readonly overlay: HTMLElement;
  private readonly rangeSel: HTMLSelectElement;
  private readonly rangeLo: HTMLInputElement;
  private readonly rangeHi: HTMLInputElement;
  private readonly channelSel: HTMLSelectElement;
  private readonly cmapSel: HTMLSelectElement;

  itemId: string | undefined;
  image: LoadedImage | undefined;
  /** Message shown when no image can be drawn (error, loading, ...). */
  message: string | undefined;
  viewport: Viewport = { cx: 0, cy: 0, scale: 1 };
  opts: ViewOptions = { ...DEFAULT_OPTIONS };
  /** Hovered pixel, possibly mirrored from a linked view. */
  hover: { x: number; y: number } | undefined;
  private needsFit = true;
  private wrap!: HTMLElement;
  /** Pixel under the cursor when the context menu was opened. */
  private menuPixel: { x: number; y: number } | undefined;
  private menuContextKey = '';
  private bitmap: { key: string; canvas: HTMLCanvasElement; rgba: Uint8ClampedArray } | undefined;
  private drag: { x: number; y: number; cx: number; cy: number } | undefined;
  private mouse: { x: number; y: number } | undefined;
  private frame = 0;
  private fontFamily = 'monospace';

  constructor(private readonly host: ViewHost, readonly index: number) {
    this.canvas = el('canvas', { class: 'view-canvas', tabindex: '0' });
    this.ctx = this.canvas.getContext('2d', { alpha: false })!;
    this.title = el('span', { class: 'view-title' }, 'Drop or click an image');
    this.overlay = el('div', { class: 'view-overlay' });

    this.rangeSel = select([['type', 'Type range'], ['auto', 'Auto (min/max)'], ['custom', 'Custom']], 'type', v => {
      this.opts.rangeMode = v as RangeMode;
      if (v === 'custom' && !this.opts.customRange) {
        this.opts.customRange = this.image ? this.currentRange() : [0, 1];
      }
      this.syncControls();
      this.optionsChanged();
    });
    this.rangeSel.title = 'Display range';
    const onRange = () => {
      const lo = Number(this.rangeLo.value), hi = Number(this.rangeHi.value);
      if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) { this.opts.customRange = [lo, hi]; this.optionsChanged(); }
    };
    this.rangeLo = el('input', { class: 'range-input', type: 'text', title: 'Range minimum' });
    this.rangeHi = el('input', { class: 'range-input', type: 'text', title: 'Range maximum' });
    this.rangeLo.addEventListener('change', onRange);
    this.rangeHi.addEventListener('change', onRange);
    this.channelSel = select([['-1', 'All channels']], '-1', v => { this.opts.channel = Number(v); this.optionsChanged(); });
    this.channelSel.title = 'Channel';
    this.cmapSel = select([['gray', 'Gray'], ['jet', 'Jet'], ['viridis', 'Viridis'], ['inferno', 'Inferno'], ['turbo', 'Turbo']], 'gray', v => {
      this.opts.colormap = v as ColormapName; this.optionsChanged();
    });
    this.cmapSel.title = 'Colormap (single channel)';

    const controls = el('div', { class: 'view-controls' },
      this.rangeSel, this.rangeLo, this.rangeHi, this.channelSel, this.cmapSel,
      button('Fit', 'Zoom to fit (F)', () => this.fit(true)),
      button('1:1', '1:1 (1)', () => this.zoomTo(1)),
      button('PNG', 'Save as PNG', () => this.host.onSave(this)),
    );
    const header = el('div', { class: 'view-header' }, this.title, controls);
    this.statusLeft = el('span', { class: 'status-left' });
    this.statusRight = el('span', { class: 'status-right' });
    const status = el('div', { class: 'view-status' }, this.statusLeft, this.statusRight);
    const wrap = el('div', { class: 'canvas-wrap' }, this.canvas, this.overlay);
    this.wrap = wrap;
    this.el = el('div', { class: 'view' }, header, wrap, status);
    this.fontFamily = getComputedStyle(document.body).getPropertyValue('--vscode-editor-font-family').trim() || 'monospace';

    new ResizeObserver(() => this.requestDraw()).observe(wrap);
    this.el.addEventListener('mousedown', () => this.host.onActivate(this), true);
    this.bindPointer(wrap);
    this.updateMenuContext();
    this.bindDrop();
    this.syncControls();
  }

  // ---------------------------------------------------------------------------------------------

  setActive(active: boolean): void { this.el.classList.toggle('active', active); }

  /** Assigns an item; `keepViewport` keeps the zoom/pan (linked views, same-size images). */
  setItem(id: string | undefined, image: LoadedImage | undefined, keepViewport: boolean): void {
    const prev = this.image;
    const changedItem = id !== this.itemId;
    this.itemId = id;
    this.setImage(image);
    if (changedItem && !keepViewport) {
      const same = prev && image && prev.info.width === image.info.width && prev.info.height === image.info.height;
      if (!same) this.needsFit = true;
    }
    if (changedItem) { this.opts.channel = -1; this.syncControls(); }
    this.requestDraw();
  }

  setImage(image: LoadedImage | undefined): void {
    if (image && !this.image) this.needsFit = this.needsFit || this.viewport.scale === 1 && this.viewport.cx === 0;
    this.image = image;
    this.bitmap = undefined;
    if (image) this.message = undefined;
    this.updateMenuContext();
    this.syncControls();
    this.requestDraw();
  }

  setMessage(msg: string | undefined): void {
    this.message = msg;
    this.requestDraw();
  }

  /** Sets the viewport without notifying (used for linked views). */
  setViewport(v: Viewport): void {
    this.viewport = { ...v };
    this.needsFit = false;
    this.requestDraw();
  }

  setOptions(o: ViewOptions): void {
    this.opts = { ...o };
    this.bitmap = undefined;
    this.syncControls();
    this.requestDraw();
  }

  private optionsChanged(): void {
    this.bitmap = undefined;
    this.requestDraw();
    this.host.onOptionsChange(this);
  }

  private syncControls(): void {
    const img = this.image;
    const label = this.itemId ? this.host.labelFor(this.itemId) : '';
    if (img) {
      const i = img.info;
      this.title.textContent = `${label}  ${i.width}×${i.height} ${i.elementType}×${i.channels}${i.channels > 1 ? ' ' + i.format : ''}${img.partial ? ' (partially unreadable)' : ''}`;
      this.title.title = `${label}\ntype: ${i.typeName}\nvia: ${i.source}\n${i.width} x ${i.height}, ${i.channels} channel(s) ${i.elementType}, ${i.format}`;
    } else {
      this.title.textContent = label || 'Drop or click an image';
      this.title.title = label;
    }
    this.rangeSel.value = this.opts.rangeMode;
    const custom = this.opts.rangeMode === 'custom';
    this.rangeLo.style.display = this.rangeHi.style.display = custom ? '' : 'none';
    if (custom && this.opts.customRange) {
      if (document.activeElement !== this.rangeLo) this.rangeLo.value = String(this.opts.customRange[0]);
      if (document.activeElement !== this.rangeHi) this.rangeHi.value = String(this.opts.customRange[1]);
    }
    const nc = img?.info.channels ?? 1;
    const names = img ? channelNames(img.info.format, nc) : [];
    const wanted = ['-1', ...Array.from({ length: nc }, (_, k) => String(k))].join(',');
    if (this.channelSel.dataset.opts !== wanted) {
      this.channelSel.replaceChildren(
        el('option', { value: '-1' }, 'All channels'),
        ...Array.from({ length: nc }, (_, k) => el('option', { value: String(k) }, `Channel ${k}${names[k] ? ` (${names[k]})` : ''}`)),
      );
      this.channelSel.dataset.opts = wanted;
    }
    if (this.opts.channel >= nc) this.opts.channel = -1;
    this.channelSel.value = String(this.opts.channel);
    this.channelSel.style.display = nc > 1 ? '' : 'none';
    const singleChannel = nc === 1 || this.opts.channel >= 0 || img?.info.format === 'GRAY';
    this.cmapSel.style.display = singleChannel ? '' : 'none';
    this.cmapSel.value = this.opts.colormap;
  }

  private displayOptions(): DisplayOptions {
    const i = this.image!.info;
    return { ...this.opts, format: i.format, imageRange: i.range };
  }

  currentRange(): [number, number] {
    const img = this.image!;
    return effectiveRange(img.packed, statsOf(img), this.displayOptions());
  }

  // ---------------------------------------------------------------------------------------------
  // Viewport

  private size(): { w: number; h: number } {
    return { w: this.canvas.clientWidth, h: this.canvas.clientHeight };
  }

  fit(notify = false): void {
    const img = this.image;
    const { w, h } = this.size();
    if (!img || w === 0 || h === 0) { this.needsFit = true; return; }
    const s = Math.min(w / img.info.width, h / img.info.height);
    this.viewport = { cx: img.info.width / 2, cy: img.info.height / 2, scale: clamp(s, MIN_SCALE, MAX_SCALE) };
    this.needsFit = false;
    this.requestDraw();
    if (notify) this.host.onViewportChange(this);
  }

  zoomTo(scale: number, at?: { x: number; y: number }): void {
    const { w, h } = this.size();
    const p = at ?? { x: w / 2, y: h / 2 };
    const before = this.toImage(p.x, p.y);
    const s = clamp(scale, MIN_SCALE, MAX_SCALE);
    // Keep the image point under `p` fixed.
    this.viewport = { scale: s, cx: before.x - (p.x - w / 2) / s, cy: before.y - (p.y - h / 2) / s };
    this.requestDraw();
    this.host.onViewportChange(this);
  }

  toImage(sx: number, sy: number): { x: number; y: number } {
    const { w, h } = this.size();
    const v = this.viewport;
    return { x: (sx - w / 2) / v.scale + v.cx, y: (sy - h / 2) / v.scale + v.cy };
  }

  private toScreen(ix: number, iy: number): { x: number; y: number } {
    const { w, h } = this.size();
    const v = this.viewport;
    return { x: (ix - v.cx) * v.scale + w / 2, y: (iy - v.cy) * v.scale + h / 2 };
  }

  // ---------------------------------------------------------------------------------------------
  // Input

  private bindPointer(wrap: HTMLElement): void {
    const c = this.canvas;
    c.addEventListener('wheel', e => {
      e.preventDefault();
      if (!this.image) return;
      const r = c.getBoundingClientRect();
      const d = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
      this.zoomTo(this.viewport.scale * Math.pow(2, -d / 240), { x: e.clientX - r.left, y: e.clientY - r.top });
    }, { passive: false });
    c.addEventListener('pointerdown', e => {
      if (e.button !== 0 && e.button !== 1) return;
      c.setPointerCapture(e.pointerId);
      c.focus();
      this.drag = { x: e.clientX, y: e.clientY, cx: this.viewport.cx, cy: this.viewport.cy };
      wrap.classList.add('dragging');
    });
    c.addEventListener('pointermove', e => {
      const r = c.getBoundingClientRect();
      this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (this.drag) {
        const s = this.viewport.scale;
        this.viewport = { ...this.viewport, cx: this.drag.cx - (e.clientX - this.drag.x) / s, cy: this.drag.cy - (e.clientY - this.drag.y) / s };
        this.requestDraw();
        this.host.onViewportChange(this);
      }
      this.updateHover();
    });
    const end = (e: PointerEvent) => {
      if (this.drag) { this.drag = undefined; wrap.classList.remove('dragging'); c.releasePointerCapture(e.pointerId); }
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointerleave', () => {
      this.mouse = undefined;
      if (!this.drag) { this.hover = undefined; this.host.onHover(this, undefined); this.requestDraw(); this.updateStatus(); }
    });
    c.addEventListener('dblclick', () => this.fit(true));
    c.addEventListener('contextmenu', e => {
      const r = c.getBoundingClientRect();
      this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      this.updateHover();
      this.menuPixel = this.hover;
    });
    c.addEventListener('keydown', e => {
      if (e.key === 'f' || e.key === 'F') this.fit(true);
      else if (e.key === '1') this.zoomTo(1);
      else if (e.key === '+' || e.key === '=') this.zoomTo(this.viewport.scale * 2);
      else if (e.key === '-') this.zoomTo(this.viewport.scale / 2);
      else if ((e.ctrlKey || e.metaKey) && e.key === 'c') {
        const t = this.pixelText();
        if (t) this.host.onCopy(t);
      } else return;
      e.preventDefault();
    });
  }

  private bindDrop(): void {
    this.el.addEventListener('dragover', e => {
      if (e.dataTransfer?.types.includes('application/x-imagewatch-item')) { e.preventDefault(); this.el.classList.add('drop'); }
    });
    this.el.addEventListener('dragleave', () => this.el.classList.remove('drop'));
    this.el.addEventListener('drop', e => {
      this.el.classList.remove('drop');
      const id = e.dataTransfer?.getData('application/x-imagewatch-item');
      if (id) { e.preventDefault(); this.host.onActivate(this); this.host.onDropItem(this, id); }
    });
  }

  private updateHover(): void {
    const img = this.image;
    let px: { x: number; y: number } | undefined;
    if (img && this.mouse) {
      const p = this.toImage(this.mouse.x, this.mouse.y);
      const x = Math.floor(p.x), y = Math.floor(p.y);
      if (x >= 0 && y >= 0 && x < img.info.width && y < img.info.height) px = { x, y };
    }
    if (px?.x !== this.hover?.x || px?.y !== this.hover?.y) {
      this.hover = px;
      this.host.onHover(this, px);
      this.requestDraw();
      this.updateMenuContext();
    }
    this.updateStatus();
  }

  /** Context for VS Code's webview context menu (see "webview/context" in package.json). */
  private updateMenuContext(): void {
    const ctx = {
      webviewSection: 'image',
      preventDefaultContextMenuItems: true,
      hostId: this.host.hostId,
      viewIndex: this.index,
      hasImage: !!this.image,
      hasPixel: !!this.image && !!this.hover,
    };
    const key = JSON.stringify(ctx);
    if (key !== this.menuContextKey) {
      this.menuContextKey = key;
      this.wrap.dataset.vscodeContext = key;
    }
  }

  /** Runs a context-menu command for this view. */
  runMenuCommand(command: string): void {
    const px = this.menuPixel ?? this.hover;
    switch (command) {
      case 'copyPixel': if (px) this.host.onCopy(this.pixelValueText(px)); break;
      case 'copyPixelWithPos': if (px) this.host.onCopy(`(${px.x}, ${px.y}) ${this.pixelValueText(px)}`); break;
      case 'fit': this.fit(true); break;
      case 'zoom1': this.zoomTo(1); break;
      case 'savePng': this.host.onSave(this); break;
      case 'copyImage': void this.copyImage(); break;
      case 'copyValues': this.copyVisibleValues(); break;
    }
  }

  /** Copies the rendered image (as displayed: range, colormap, 8 bit) as PNG to the clipboard. */
  private async copyImage(): Promise<void> {
    const c = this.renderedCanvas();
    if (!c) return;
    try {
      // VS Code's clipboard API is text-only; the browser clipboard takes images.
      const blob = new Promise<Blob>((resolve, reject) => c.toBlob(b => (b ? resolve(b) : reject(new Error('PNG encoding failed'))), 'image/png'));
      // The clipboard API can stall (e.g. waiting on a permission); never leave the user without feedback.
      await Promise.race([
        navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]),
        new Promise((_, reject) => setTimeout(() => reject(new Error('timed out')), 3000)),
      ]);
      this.host.onNotify('info', `Copied ${c.width}\u00d7${c.height} image to the clipboard.`);
    } catch (e) {
      this.host.onNotify('warning', `Could not copy the image to the clipboard (${e instanceof Error ? e.message : e}). Use "Save as PNG" instead.`);
    }
  }

  /** Copies the raw values of the visible region as tab-separated text (one block per channel). */
  private copyVisibleValues(): void {
    const img = this.image;
    if (!img) return;
    const { w, h } = this.size();
    const tl = this.toImage(0, 0), br = this.toImage(w, h);
    const x0 = Math.max(0, Math.floor(tl.x)), y0 = Math.max(0, Math.floor(tl.y));
    const x1 = Math.min(img.info.width, Math.ceil(br.x)), y1 = Math.min(img.info.height, Math.ceil(br.y));
    if (x1 <= x0 || y1 <= y0) { this.host.onNotify('warning', 'No part of the image is visible to copy.'); return; }
    const nc = img.packed.channels;
    const count = (x1 - x0) * (y1 - y0) * nc;
    if (count > MAX_COPY_VALUES) {
      this.host.onNotify('warning', `The visible region has ${count.toLocaleString()} values; zoom in to at most ${MAX_COPY_VALUES.toLocaleString()} to copy them as text.`);
      return;
    }
    const names = channelNames(img.info.format, nc);
    const label = this.itemId ? this.host.labelFor(this.itemId) : 'image';
    const lines: string[] = [];
    for (let c = 0; c < nc; c++) {
      if (nc > 1) {
        if (c > 0) lines.push('');
        lines.push(`# ${label} channel ${c}${names[c] ? ` (${names[c]})` : ''}, x ${x0}..${x1 - 1}, y ${y0}..${y1 - 1}`);
      }
      for (let y = y0; y < y1; y++) {
        const row: string[] = [];
        for (let x = x0; x < x1; x++) row.push(this.valueText(img.packed.data[(y * img.packed.width + x) * nc + c]));
        lines.push(row.join('\t'));
      }
    }
    this.host.onCopy(lines.join('\n') + '\n');
    this.host.onNotify('info', `Copied ${(x1 - x0)}\u00d7${(y1 - y0)}${nc > 1 ? `\u00d7${nc}` : ''} values (x ${x0}..${x1 - 1}, y ${y0}..${y1 - 1}) as text.`);
  }

  private valueText(v: number): string {
    const t = this.image!.info.elementType;
    if (!isFloatType(t) || !Number.isFinite(v)) return formatValue(v, isFloatType(t));
    return String(Number(v.toPrecision(t === 'FLOAT64' ? 17 : 9)));
  }

  /** Full-precision values of a pixel, comma separated. */
  private pixelValueText(px: { x: number; y: number }): string {
    const img = this.image;
    if (!img || px.x >= img.info.width || px.y >= img.info.height) return '';
    return this.pixelValues(px.x, px.y).map(v => this.valueText(v)).join(', ');
  }

  /** Mirrors the hovered pixel of a linked view. */
  setLinkedHover(px: { x: number; y: number } | undefined): void {
    if (this.mouse) return;
    const img = this.image;
    this.hover = px && img && px.x < img.info.width && px.y < img.info.height ? px : undefined;
    this.requestDraw();
    this.updateStatus();
  }

  private pixelValues(x: number, y: number): number[] {
    const img = this.image!;
    const { width, channels } = img.packed;
    const o = (y * width + x) * channels;
    return Array.from(img.packed.data.subarray(o, o + channels));
  }

  private pixelText(): string | undefined {
    if (!this.image || !this.hover) return undefined;
    return `(${this.hover.x}, ${this.hover.y}) ${this.pixelValueText(this.hover)}`;
  }

  updateStatus(): void {
    const img = this.image;
    if (!img) { this.statusLeft.textContent = ''; this.statusRight.textContent = ''; return; }
    const isF = isFloatType(img.info.elementType);
    let left = '';
    if (this.hover) {
      const names = channelNames(img.info.format, img.info.channels);
      const vals = this.pixelValues(this.hover.x, this.hover.y);
      left = `(${this.hover.x}, ${this.hover.y})  ` + vals.map((v, k) => `${names[k] ? names[k] + ':' : ''}${formatValue(v, isF, 6)}`).join('  ');
    }
    this.statusLeft.textContent = left;
    const [lo, hi] = this.currentRange();
    const st = statsOf(img);
    const ch = this.opts.channel >= 0 ? [st[this.opts.channel]] : st;
    const mn = Math.min(...ch.map(s => s.min)), mx = Math.max(...ch.map(s => s.max));
    const nan = st.reduce((a, s) => a + s.nan, 0), inf = st.reduce((a, s) => a + s.inf, 0);
    this.statusRight.textContent =
      `min ${formatValue(mn, isF)} max ${formatValue(mx, isF)}${nan ? ` NaN ${nan}` : ''}${inf ? ` Inf ${inf}` : ''}` +
      `  |  range [${formatValue(lo, isF)}, ${formatValue(hi, isF)}]  |  ${formatZoom(this.viewport.scale)}`;
  }

  // ---------------------------------------------------------------------------------------------
  // Drawing

  requestDraw(): void {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.draw(); });
  }

  private ensureBitmap(): { canvas: HTMLCanvasElement; rgba: Uint8ClampedArray } | undefined {
    const img = this.image;
    if (!img) return undefined;
    const key = `${img.id}|${img.generation}|${JSON.stringify(this.opts)}`;
    if (this.bitmap?.key === key) return this.bitmap;
    const { width: w, height: h } = img.info;
    const rgba = renderRgba(img.packed, this.currentRange(), this.displayOptions());
    const cv = this.bitmap?.canvas.width === w && this.bitmap.canvas.height === h ? this.bitmap.canvas : el('canvas', { width: String(w), height: String(h) });
    cv.getContext('2d')!.putImageData(new ImageData(rgba, w, h), 0, 0);
    this.bitmap = { key, canvas: cv, rgba };
    return this.bitmap;
  }

  /** The rendered image at native resolution (for saving / thumbnails). */
  renderedCanvas(): HTMLCanvasElement | undefined {
    return this.ensureBitmap()?.canvas;
  }

  private draw(): void {
    const dpr = window.devicePixelRatio || 1;
    const { w, h } = this.size();
    const cw = Math.max(1, Math.round(w * dpr)), ch = Math.max(1, Math.round(h * dpr));
    if (this.canvas.width !== cw || this.canvas.height !== ch) { this.canvas.width = cw; this.canvas.height = ch; }
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = getComputedStyle(this.canvas).getPropertyValue('--iw-canvas-bg').trim() || '#1e1e1e';
    ctx.fillRect(0, 0, cw, ch);

    const img = this.image;
    this.overlay.textContent = img ? '' : (this.message ?? '');
    this.overlay.style.display = img ? 'none' : '';
    if (!img || w === 0) { this.updateStatus(); return; }
    if (this.needsFit) this.fit();

    const bm = this.ensureBitmap()!;
    const v = this.viewport;
    const o = this.toScreen(0, 0);
    ctx.setTransform(dpr * v.scale, 0, 0, dpr * v.scale, dpr * o.x, dpr * o.y);
    ctx.imageSmoothingEnabled = v.scale < 1;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bm.canvas, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Image border.
    const iw = img.info.width, ih = img.info.height;
    ctx.strokeStyle = 'rgba(128,128,128,0.6)';
    ctx.lineWidth = 1 / dpr;
    ctx.strokeRect(o.x, o.y, iw * v.scale, ih * v.scale);

    // Visible pixel range.
    const tl = this.toImage(0, 0), br = this.toImage(w, h);
    const x0 = Math.max(0, Math.floor(tl.x)), y0 = Math.max(0, Math.floor(tl.y));
    const x1 = Math.min(iw, Math.ceil(br.x)), y1 = Math.min(ih, Math.ceil(br.y));

    if (v.scale >= 12 && (x1 - x0) * (y1 - y0) < 200000) {
      ctx.beginPath();
      for (let x = x0; x <= x1; x++) { const sx = Math.round((o.x + x * v.scale) * dpr) / dpr + 0.5 / dpr; ctx.moveTo(sx, o.y + y0 * v.scale); ctx.lineTo(sx, o.y + y1 * v.scale); }
      for (let y = y0; y <= y1; y++) { const sy = Math.round((o.y + y * v.scale) * dpr) / dpr + 0.5 / dpr; ctx.moveTo(o.x + x0 * v.scale, sy); ctx.lineTo(o.x + x1 * v.scale, sy); }
      ctx.strokeStyle = 'rgba(128,128,128,0.35)';
      ctx.stroke();
    }

    this.drawPixelValues(bm.rgba, x0, y0, x1, y1, o);

    if (this.hover) {
      const p = this.toScreen(this.hover.x, this.hover.y);
      const s = Math.max(v.scale, 3);
      const off = (s - v.scale) / 2;
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#ffcc00';
      ctx.strokeRect(p.x - off, p.y - off, s, s);
    }
    this.updateStatus();
  }

  private drawPixelValues(rgba: Uint8ClampedArray, x0: number, y0: number, x1: number, y1: number, o: { x: number; y: number }): void {
    const img = this.image!;
    const s = this.viewport.scale;
    const nc = img.packed.channels;
    const chans = this.opts.channel >= 0 ? [this.opts.channel] : Array.from({ length: Math.min(nc, 4) }, (_, k) => k);
    const lines = chans.length;
    let fs = Math.min(13, Math.floor(s / (lines * 1.2 + 0.4)));
    if (fs < MIN_FONT || (x1 - x0) * (y1 - y0) > 20000) return;
    const ctx = this.ctx;
    const isF = isFloatType(img.info.elementType);
    const { width, data } = img.packed;

    // Pick the most significant digits (floats: 4, 3, 2) and the largest font that fit a pixel.
    ctx.font = `${fs}px ${this.fontFamily}`;
    const charW = (ctx.measureText('0').width || fs * 0.6) / fs;
    let digits = 0;
    for (const d of isF ? [4, 3, 2] : [0]) {
      let widest = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) for (const c of chans) {
        const t = formatValue(data[(y * width + x) * nc + c], isF, d);
        if (t.length > widest) widest = t.length;
      }
      const fit = Math.min(fs, Math.floor((s * 0.92) / (widest * charW)));
      if (fit >= MIN_FONT) { fs = fit; digits = d; break; }
      if (!isF || d === 2) return;
    }
    ctx.font = `${fs}px ${this.fontFamily}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const lh = fs * 1.15;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const p = (y * width + x) * 4;
        const lum = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
        ctx.fillStyle = lum > 140 ? 'rgba(0,0,0,0.9)' : 'rgba(255,255,255,0.92)';
        const cx = o.x + (x + 0.5) * s;
        const cy = o.y + (y + 0.5) * s - ((lines - 1) * lh) / 2;
        chans.forEach((c, k) => ctx.fillText(formatValue(data[(y * width + x) * nc + c], isF, digits || 4), cx, cy + k * lh));
      }
    }
  }
}

function clamp(v: number, lo: number, hi: number): number { return Math.min(hi, Math.max(lo, v)); }

function formatZoom(s: number): string {
  return s >= 1 ? `${Math.round(s * 100)}%` : `${(s * 100).toPrecision(3)}%`;
}
