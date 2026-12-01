import type { PackedImage, PixelArray } from '../src/core/image';
import { channelNames, DisplayFormat, isFloatType } from '../src/core/pixelTypes';
import { cellFormats, ChannelStats, ColormapName, computeStats, DisplayOptions, effectiveRange, formatValue, RangeMode, renderRgba } from '../src/core/render';
import { canChannelsLast, defaultChannelsLast, sliceGeometry, SliceGeometry, sliceOffset } from '../src/core/tensor';
import type { ItemInfo } from '../src/protocol';
import { button, el, select } from './dom';
import { DEFAULT_STACK, Stack3D, StackOptions, StackSource } from './stack3d';

export interface LoadedImage {
  id: string;
  generation: number;
  info: ItemInfo;
  /** The image (for tensors: the default slice, used for thumbnails). */
  packed: PackedImage;
  partial: boolean;
  stats?: ChannelStats[];
  /** N-d tensor: all elements in C order; views show 2-D slices of it. */
  tensor?: { shape: number[]; data: PixelArray; stats: Map<number, ChannelStats[]> };
}

export function statsOf(img: LoadedImage): ChannelStats[] {
  return (img.stats ??= computeStats(img.packed));
}

/** Whole-tensor statistics per channel (channels = size of the last axis when it holds channels). */
export function tensorStats(img: LoadedImage, channels: number): ChannelStats[] {
  const t = img.tensor!;
  let s = t.stats.get(channels);
  if (!s) {
    s = computeStats({ width: t.data.length / channels, height: 1, channels, elementType: img.info.elementType, data: t.data });
    t.stats.set(channels, s);
  }
  return s;
}

/** Image coordinates at the view center + screen pixels per image pixel. */
export interface Viewport { cx: number; cy: number; scale: number }

export interface ViewOptions {
  rangeMode: RangeMode;
  customRange?: [number, number];
  channel: number;
  colormap: ColormapName;
  /** Auto range was switched on because a tensor was shown (not chosen by the user). */
  autoForTensor?: boolean;
}

/** Which 2-D slice of a tensor a view shows. */
export interface SliceState {
  /** Shape the state belongs to (reset when the shape changes). */
  shape: number[];
  /** Index per axis (display axes ignored). */
  index: number[];
  /** Axis stepped by Shift+wheel / PageUp / PageDown; -1 when there is none. */
  active: number;
  channelsLast: boolean;
  /** Tile view: all slices along the active axis. */
  tiles?: boolean;
  /** Tensor defaults (auto range) were applied for this item. */
  defaultsApplied?: boolean;
  /** 3-D view: the slices along the active axis stacked in depth. */
  view3d?: boolean;
}

/** Tile view geometry in CSS pixels. */
interface TileLayout { n: number; tw: number; th: number; cols: number; rows: number; pitchX: number; pitchY: number; x0: number; contentH: number; scale: number }
const TILE_GAP = 6;
const TILE_MIN_PX = 48;
/** Tile bitmaps kept, and elements rendered into new tiles per animation frame. */
const TILE_CACHE_MAX = 512;
const TILE_FRAME_PX = 4_000_000;
/** Width of the tile view's scroll bar gutter (CSS px). */
const SB_W = 12;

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

/** What a view draws: an image, or one 2-D slice of a tensor. */
interface Frame {
  packed: PackedImage;
  stats: ChannelStats[];
  format: DisplayFormat;
  /** Tensor slice geometry (undefined for images). */
  geom?: SliceGeometry;
}

const MIN_SCALE = 1 / 64;
const MAX_SCALE = 512;
const MIN_FONT = 7;
/** Wheel delta (pixels) per slice step: one notch of a mouse wheel. */
const SLICE_WHEEL_STEP = 100;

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
  private readonly dimsBar: HTMLElement;

  itemId: string | undefined;
  image: LoadedImage | undefined;
  /** Message shown when no image can be drawn (error, loading, ...). */
  message: string | undefined;
  viewport: Viewport = { cx: 0, cy: 0, scale: 1 };
  opts: ViewOptions = { ...DEFAULT_OPTIONS };
  slice: SliceState = { shape: [], index: [], active: -1, channelsLast: false };
  /** Hovered pixel, possibly mirrored from a linked view. */
  hover: { x: number; y: number } | undefined;
  private needsFit = true;
  private wrap!: HTMLElement;
  /** Pixel under the cursor when the context menu was opened. */
  private menuPixel: { x: number; y: number } | undefined;
  private menuContextKey = '';
  private bitmap: { key: string; canvas: HTMLCanvasElement; rgba: Uint8ClampedArray } | undefined;
  private frameCache: { key: string; frame: Frame } | undefined;
  private drag: { x: number; y: number; cx: number; cy: number } | undefined;
  private mouse: { x: number; y: number } | undefined;
  private frame = 0;
  private fontFamily = 'monospace';
  private wheelAccum = 0;
  private dimsKey = '';
  private readonly tileBtn: HTMLButtonElement;
  private readonly stackBtn: HTMLButtonElement;
  private readonly stackBar: HTMLElement;
  private readonly stack = new Stack3D();
  stackOpts: StackOptions = { ...DEFAULT_STACK };
  private stackCache: { key: string; bitmaps: Map<number, HTMLCanvasElement> } | undefined;
  /** Pointer-down position while rotating the 3-D view. */
  private rot: { x: number; y: number } | undefined;
  /** Tile view scroll offset (CSS px) and tile scale (screen px per element; 0 = fit). */
  private tileView = { scroll: 0, scale: 0 };
  private tileCache: { key: string; bitmaps: Map<number, { canvas: HTMLCanvasElement; rgba: Uint8ClampedArray }> } | undefined;
  private tileLayoutCache: { key: string; layout: TileLayout } | undefined;
  /** Hovered tile and element in it. */
  private tileHover: { k: number; x: number; y: number } | undefined;
  /** Scroll bar: hovered, thumb drag, held track (page repeat timer, last pointer y). */
  private sbHot = false;
  private sbDrag: { y: number; scroll: number } | undefined;
  private sbRepeat = 0;
  private sbPointerY = 0;
  /** Pointer-down position in tile mode (click vs. drag). */
  private press: { x: number; y: number; scroll: number; moved: boolean } | undefined;

  constructor(private readonly host: ViewHost, readonly index: number) {
    this.canvas = el('canvas', { class: 'view-canvas', tabindex: '0' });
    this.ctx = this.canvas.getContext('2d', { alpha: false })!;
    this.title = el('span', { class: 'view-title' }, 'Drop or click an image');
    this.overlay = el('div', { class: 'view-overlay' });

    this.rangeSel = select([['type', 'Type range'], ['auto', 'Auto (min/max)'], ['custom', 'Custom']], 'type', v => {
      this.opts.rangeMode = v as RangeMode;
      this.opts.autoForTensor = false;
      if (v === 'custom' && !this.opts.customRange) {
        this.opts.customRange = this.image ? this.currentRange() : [0, 1];
      }
      this.syncControls();
      this.optionsChanged();
    });
    this.rangeSel.title = 'Display range (tensors: over the whole tensor)';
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

    this.tileBtn = button('Tiles', 'Show all slices along the active dimension (click one to select it)', () => this.setTiles(!this.slice.tiles));
    this.stackBtn = button('3D', 'Show the slices along the active dimension stacked in 3-D (drag to rotate)', () => this.set3D(!this.slice.view3d));
    const controls = el('div', { class: 'view-controls' },
      this.rangeSel, this.rangeLo, this.rangeHi, this.channelSel, this.cmapSel, this.tileBtn, this.stackBtn,
      button('Fit', 'Zoom to fit (F)', () => this.fitOrTiles()),
      button('1:1', '1:1 (1)', () => this.oneToOne()),
      button('PNG', 'Save as PNG', () => this.host.onSave(this)),
    );
    const header = el('div', { class: 'view-header' }, this.title, controls);
    this.dimsBar = el('div', { class: 'dims-bar' });
    this.dimsBar.style.display = 'none';
    this.stackBar = this.buildStackBar();
    this.stackBar.style.display = 'none';
    this.statusLeft = el('span', { class: 'status-left' });
    this.statusRight = el('span', { class: 'status-right' });
    const status = el('div', { class: 'view-status' }, this.statusLeft, this.statusRight);
    const wrap = el('div', { class: 'canvas-wrap' }, this.canvas, this.overlay);
    this.wrap = wrap;
    this.el = el('div', { class: 'view' }, header, this.dimsBar, this.stackBar, wrap, status);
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
    const prev = this.image ? this.currentFrame() : undefined;
    const changedItem = id !== this.itemId;
    this.itemId = id;
    if (changedItem) {
      // The view mode (single image / tiles / 3-D) stays; slice, zoom, scroll and rotation start fresh.
      this.slice = { shape: [], index: [], active: -1, channelsLast: false, tiles: this.slice.tiles, view3d: this.slice.view3d };
      this.tileView = { scroll: 0, scale: 0 };
      this.tileHover = undefined;
      this.stack.reset();
      // The auto range a tensor switched on does not carry over to the next item.
      if (this.opts.autoForTensor) { this.opts.rangeMode = 'type'; this.opts.autoForTensor = false; }
    }
    this.setImage(image);
    if (changedItem && !keepViewport) {
      const cur = this.image ? this.currentFrame() : undefined;
      const same = prev && cur && prev.packed.width === cur.packed.width && prev.packed.height === cur.packed.height;
      if (!same) this.needsFit = true;
    }
    if (changedItem) { this.opts.channel = -1; this.syncControls(); }
    this.requestDraw();
  }

  setImage(image: LoadedImage | undefined): void {
    if (image && !this.image) this.needsFit = this.needsFit || this.viewport.scale === 1 && this.viewport.cx === 0;
    this.image = image;
    this.bitmap = undefined;
    this.frameCache = undefined;
    if (image) this.message = undefined;
    if (image?.tensor) this.applyTensorDefaults(image);
    this.updateMenuContext();
    this.syncControls();
    this.updateStatus(); // right away, not only on the next frame
    this.requestDraw();
  }

  /** First tensor image of an item: whole-tensor auto range; slice state kept unless the shape changed. */
  private applyTensorDefaults(image: LoadedImage): void {
    const shape = image.tensor!.shape;
    if (!this.slice.defaultsApplied) {
      this.slice.defaultsApplied = true;
      if (this.opts.rangeMode === 'type' && image.info.tensor?.dtype !== 'bool') { this.opts.rangeMode = 'auto'; this.opts.autoForTensor = true; }
    }
    const prev = this.slice;
    if (JSON.stringify(prev.shape) !== JSON.stringify(shape)) {
      const keepIndex = prev.shape.length === shape.length;
      // Keep "channels last" only while the last dimension stays the same.
      const sameLast = keepIndex && shape.length > 0 && prev.shape[shape.length - 1] === shape[shape.length - 1];
      const channelsLast = sameLast ? prev.channelsLast && canChannelsLast(shape) : defaultChannelsLast(shape);
      const g = sliceGeometry(shape, channelsLast);
      const index = shape.map((n, d) => (keepIndex ? Math.min(prev.index[d] ?? 0, n - 1) : 0));
      const active = g.indexAxes.includes(prev.active) && keepIndex ? prev.active : g.indexAxes.length ? g.indexAxes[g.indexAxes.length - 1] : -1;
      this.slice = { shape: [...shape], index, active, channelsLast, tiles: prev.tiles, defaultsApplied: prev.defaultsApplied, view3d: prev.view3d };
      if (prev.shape.length) {
        // The same item changed shape (e.g. reassigned): refit and remember the new state.
        this.needsFit = true;
        this.tileView = { scroll: 0, scale: 0 };
        this.host.onOptionsChange(this);
      }
    }
  }

  /** Restores persisted slice state (applied when a tensor of the same shape arrives). */
  setSlice(s: SliceState): void {
    this.slice = { shape: [...s.shape], index: [...s.index], active: s.active, channelsLast: s.channelsLast, tiles: !!s.tiles, defaultsApplied: !!s.defaultsApplied, view3d: !!s.view3d };
    this.frameCache = undefined;
    this.bitmap = undefined;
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

  // ---------------------------------------------------------------------------------------------
  // Frames and tensor slices

  /** The current image or tensor slice (call only with an image). */
  private currentFrame(): Frame {
    const img = this.image!;
    if (!img.tensor) return { packed: img.packed, stats: statsOf(img), format: img.info.format };
    const s = this.slice;
    const key = `${img.id}|${img.generation}|${s.channelsLast}|${s.index.join(',')}`;
    if (this.frameCache?.key === key) return this.frameCache.frame;
    const frame = this.frameAt(s.index);
    this.frameCache = { key, frame };
    return frame;
  }

  /** The tensor slice at `index` (zero-copy). */
  private frameAt(index: readonly number[]): Frame {
    const img = this.image!;
    const { shape, data } = img.tensor!;
    const g = sliceGeometry(shape, this.slice.channelsLast);
    const off = sliceOffset(shape, g, index);
    const n = g.width * g.height * g.channels;
    const packed: PackedImage = { width: g.width, height: g.height, channels: g.channels, elementType: img.info.elementType, data: data.subarray(off, off + n) };
    const format: DisplayFormat = g.channels === 1 ? 'GRAY' : g.channels === 2 ? 'RG' : g.channels === 3 ? 'RGB' : 'RGBA';
    return { packed, stats: tensorStats(img, g.channels), format, geom: g };
  }

  // ---------------------------------------------------------------------------------------------
  // Tile view: every slice along the active axis, other indices fixed.

  /** Whether the 3-D view is shown. */
  stackOn(): boolean {
    return !!this.image?.tensor && !!this.slice.view3d && this.slice.active >= 0;
  }

  /** Tile or 3-D view: the single-view viewport, hover and pixel commands do not apply. */
  private altOn(): boolean { return this.tilesOn() || this.stackOn(); }

  set3D(on: boolean): void {
    if (!!this.slice.view3d === on) return;
    const fromTiles = on ? this.tileLayout()?.scale : undefined;
    this.slice.view3d = on;
    if (on) this.slice.tiles = false;
    if (fromTiles) {
      // Same screen size per element as the tiles had (canvas size with the 3-D controls shown).
      this.syncControls();
      const { w, h } = this.size();
      const fit = this.stack.fitScale(this.stackSource(), this.stackOpts, w, h);
      if (fit > 0) this.stack.zoom = clamp(fromTiles / fit, 0.1, 50);
    }
    this.tileHover = undefined;
    this.hover = undefined;
    this.host.onHover(this, undefined);
    this.syncControls();
    this.updateStatus();
    this.requestDraw();
    this.host.onOptionsChange(this);
  }

  private buildStackBar(): HTMLElement {
    const slider = (label: string, title: string, min: number, max: number, stepv: number, get: () => number, set: (v: number) => void) => {
      const r = el('input', { type: 'range', min: String(min), max: String(max), step: String(stepv), class: 'dim-slider' });
      r.value = String(get());
      r.addEventListener('input', () => { set(Number(r.value)); this.stackCache = undefined; this.requestDraw(); });
      return el('label', { class: 'dim', title }, el('span', { class: 'dim-label' }, label), r);
    };
    const low = el('input', { type: 'checkbox' });
    low.checked = this.stackOpts.lowTransparent;
    low.addEventListener('change', () => { this.stackOpts.lowTransparent = low.checked; this.stackCache = undefined; this.requestDraw(); });
    return el('div', { class: 'dims-bar stack-bar' },
      slider('opacity', 'Opacity of each slice', 0.01, 1, 0.01, () => this.stackOpts.opacity, v => { this.stackOpts.opacity = v; }),
      slider('depth', 'Depth of the stack', 0.1, 4, 0.1, () => this.stackOpts.depth, v => { this.stackOpts.depth = v; }),
      el('label', { class: 'dim-cl', title: 'Low values transparent (alpha follows the value within the display range)' }, low, 'low values transparent'),
      el('span', { class: 'dim-label' }, 'drag: rotate, wheel: zoom, Shift+wheel: slice, double-click: reset'),
    );
  }

  /** Rendered slice k for the 3-D view (alpha from the value when "low values transparent"). */
  private stackBitmap(k: number, step: number, budget: { px: number }): HTMLCanvasElement | undefined {
    const img = this.image!;
    const s = this.slice;
    const fixed = s.index.map((v, d) => (d === s.active ? '*' : v)).join(',');
    const key = `${img.id}|${img.generation}|${JSON.stringify(this.opts)}|${s.channelsLast}|${s.active}|${fixed}|${step}|${this.stackOpts.lowTransparent}`;
    if (this.stackCache?.key !== key) this.stackCache = { key, bitmaps: new Map() };
    const cache = this.stackCache.bitmaps;
    let cv = cache.get(k);
    if (cv) return cv;
    if (budget.px <= 0) return undefined;
    const fr = this.frameAt(this.tileIndex(k));
    const p = step > 1 ? subsample(fr.packed, step) : fr.packed;
    budget.px -= p.width * p.height;
    const range = this.currentRange();
    const rgba = renderRgba(p, range, { ...this.opts, format: fr.format, imageRange: img.info.range });
    if (this.stackOpts.lowTransparent) {
      const [lo, hi] = range;
      const sc = hi > lo ? 255 / (hi - lo) : 0;
      const nc = p.channels, ch = this.opts.channel;
      for (let i = 0, n = p.width * p.height; i < n; i++) {
        let v: number;
        if (ch >= 0 || nc === 1) v = p.data[i * nc + Math.max(ch, 0)];
        else { v = -Infinity; for (let c = 0; c < Math.min(nc, 3); c++) v = Math.max(v, p.data[i * nc + c]); }
        rgba[i * 4 + 3] = v !== v ? 255 : (v - lo) * sc; // NaN stays visible (magenta)
      }
    }
    cv = el('canvas', { width: String(p.width), height: String(p.height) });
    cv.getContext('2d')!.putImageData(new ImageData(rgba, p.width, p.height), 0, 0);
    cache.set(k, cv);
    return cv;
  }

  private stackSource(): StackSource {
    const fp = this.currentFrame().packed;
    return {
      n: this.slice.shape[this.slice.active], width: fp.width, height: fp.height,
      current: this.slice.index[this.slice.active] ?? 0,
      bitmap: (k, step, budget) => this.stackBitmap(k, step, budget),
    };
  }

  private drawStack(): void {
    const dpr = window.devicePixelRatio || 1;
    const { w, h } = this.size();
    const accent = getComputedStyle(this.el).getPropertyValue('--iw-accent').trim() || '#007fd4';
    const pending = this.stack.draw(this.ctx, dpr, w, h, this.stackSource(), this.stackOpts, accent);
    if (pending) this.requestDraw();
  }

  /** Whether the tile view is shown (a tensor with an index axis, tiles switched on). */
  tilesOn(): boolean {
    return !!this.image?.tensor && !!this.slice.tiles && this.slice.active >= 0;
  }

  setTiles(on: boolean): void {
    if (!!this.slice.tiles === on) return;
    let from3D: number | undefined;
    if (on && this.stackOn()) {
      const { w, h } = this.size();
      from3D = this.stack.fitScale(this.stackSource(), this.stackOpts, w, h) * this.stack.zoom;
    }
    this.slice.tiles = on;
    if (on) this.slice.view3d = false;
    // The tile size is kept while switching modes (from 3D: the same screen size per element).
    if (from3D) this.tileView.scale = clamp(from3D, 4 / Math.max(this.currentFrame().packed.width, 1), MAX_SCALE);
    this.tileHover = undefined;
    this.hover = undefined;
    this.host.onHover(this, undefined);
    if (on) this.scrollToTile(this.slice.index[this.slice.active] ?? 0);
    this.syncControls();
    this.updateStatus();
    this.requestDraw();
    this.host.onOptionsChange(this);
  }

  private tileLayout(): TileLayout | undefined {
    if (!this.tilesOn()) return undefined;
    const fp = this.currentFrame().packed;
    const n = this.slice.shape[this.slice.active];
    const { w: Wc, h: H } = this.size();
    if (Wc === 0 || H === 0) return undefined;
    const W = Math.max(1, Wc - SB_W); // gutter for the scroll bar
    const lkey = `${W}|${H}|${n}|${fp.width}|${fp.height}|${this.tileView.scale}`;
    if (this.tileLayoutCache?.key === lkey) return this.tileLayoutCache.layout;
    let scale = this.tileView.scale;
    if (!scale) {
      // Largest scale at which all tiles fit, but tiles at least TILE_MIN_PX (then scroll).
      let best = 0;
      for (let cols = 1; cols <= n; cols++) {
        const rows = Math.ceil(n / cols);
        const s = Math.min((W - TILE_GAP * (cols + 1)) / (cols * fp.width), (H - TILE_GAP * (rows + 1)) / (rows * fp.height));
        if (s > best) best = s;
      }
      scale = Math.max(best, TILE_MIN_PX / Math.max(fp.width, fp.height));
    }
    const tw = fp.width * scale, th = fp.height * scale;
    const cols = Math.max(1, Math.min(n, Math.floor((W - TILE_GAP) / (tw + TILE_GAP))));
    const rows = Math.ceil(n / cols);
    const pitchX = tw + TILE_GAP, pitchY = th + TILE_GAP;
    const x0 = Math.max(TILE_GAP, (W - cols * pitchX + TILE_GAP) / 2);
    const layout = { n, tw, th, cols, rows, pitchX, pitchY, x0, contentH: rows * pitchY + TILE_GAP, scale };
    this.tileLayoutCache = { key: lkey, layout };
    return layout;
  }

  /** Scroll bar geometry (CSS px), or undefined when everything fits. */
  private scrollbar(L: TileLayout): { x: number; by: number; bh: number; H: number } | undefined {
    const { w: W, h: H } = this.size();
    if (L.contentH <= H) return undefined;
    const bh = Math.max(24, (H * H) / L.contentH);
    const by = (this.tileView.scroll / (L.contentH - H)) * (H - bh);
    return { x: W - SB_W, by, bh, H };
  }

  /** After the tile view scrolled: clamp, keep the selected tile in view (slider follows), redraw. */
  private tilesScrolled(): void {
    const L = this.tileLayout();
    if (!L) return;
    this.clampTileScroll(L);
    this.followScroll(L);
    this.requestDraw();
  }

  /**
   * When the selected tile left the view, the selection (and the slider) moves to the nearest visible
   * row, same column; for tiles taller than the view to the tile at the view's center.
   */
  private followScroll(L: TileLayout): void {
    const H = this.size().h;
    const scroll = this.tileView.scroll;
    const k = this.slice.index[this.slice.active] ?? 0;
    const row = Math.floor(k / L.cols), col = k % L.cols;
    // Rows whose center is in the view.
    const first = Math.max(0, Math.ceil((scroll - TILE_GAP - L.th / 2) / L.pitchY));
    const last = Math.min(L.rows - 1, Math.floor((scroll + H - TILE_GAP - L.th / 2) / L.pitchY));
    let target: number;
    if (first > last) target = clamp(Math.floor((scroll + H / 2 - TILE_GAP) / L.pitchY), 0, L.rows - 1);
    else if (row < first) target = first;
    else if (row > last) target = last;
    else return;
    const k2 = Math.min(L.n - 1, target * L.cols + col);
    if (k2 === k) return;
    this.slice.index[this.slice.active] = k2;
    this.sliceChanged();
  }

  /** Track click / hold: one page toward the pointer (stops when the thumb is under it). */
  private pageToward(y: number): boolean {
    const L = this.tileLayout();
    const sb = L && this.scrollbar(L);
    if (!L || !sb || (y >= sb.by && y <= sb.by + sb.bh)) return false;
    this.tileView.scroll += (y < sb.by ? -1 : 1) * sb.H * 0.9;
    this.tilesScrolled();
    return true;
  }

  private stopPaging(): void {
    if (this.sbRepeat) { clearTimeout(this.sbRepeat); clearInterval(this.sbRepeat); this.sbRepeat = 0; }
  }

  private clampTileScroll(L: TileLayout): void {
    this.tileView.scroll = clamp(this.tileView.scroll, 0, Math.max(0, L.contentH - this.size().h));
  }

  private scrollToTile(k: number): void {
    const L = this.tileLayout();
    if (!L) return;
    const top = Math.floor(k / L.cols) * L.pitchY + TILE_GAP;
    const H = this.size().h;
    // A tile taller than the view is shown from its top (index label, first rows).
    if (top < this.tileView.scroll || L.th + 2 * TILE_GAP > H) this.tileView.scroll = top - TILE_GAP;
    else if (top + L.th > this.tileView.scroll + H) this.tileView.scroll = top + L.th + TILE_GAP - H;
    this.clampTileScroll(L);
  }

  /** Tile and element under a canvas position. */
  private tileAt(sx: number, sy: number): { k: number; x: number; y: number } | undefined {
    const L = this.tileLayout();
    if (!L) return undefined;
    if (sx >= this.size().w - SB_W && L.contentH > this.size().h) return undefined;
    const cx = sx - L.x0, cy = sy + this.tileView.scroll - TILE_GAP;
    const col = Math.floor(cx / L.pitchX), row = Math.floor(cy / L.pitchY);
    if (col < 0 || col >= L.cols || row < 0) return undefined;
    const k = row * L.cols + col;
    const ix = cx - col * L.pitchX, iy = cy - row * L.pitchY;
    if (k >= L.n || ix >= L.tw || iy >= L.th) return undefined;
    return { k, x: Math.floor(ix / L.scale), y: Math.floor(iy / L.scale) };
  }

  private tileIndex(k: number): number[] {
    const index = [...this.slice.index];
    index[this.slice.active] = k;
    return index;
  }

  /**
   * Rendered bitmap of tile k, subsampled by `step` (nearest) when tiles are drawn smaller than 1:1.
   * Cached (bounded) until data, options or the fixed indices change; undefined when not cached and
   * `budget.px` (elements this frame may still render) is used up.
   */
  private tileBitmap(k: number, step: number, budget: { px: number }): { canvas: HTMLCanvasElement; rgba: Uint8ClampedArray } | undefined {
    const img = this.image!;
    const s = this.slice;
    const fixed = s.index.map((v, d) => (d === s.active ? '*' : v)).join(',');
    const key = `${img.id}|${img.generation}|${JSON.stringify(this.opts)}|${s.channelsLast}|${s.active}|${fixed}|${step}`;
    if (this.tileCache?.key !== key) this.tileCache = { key, bitmaps: new Map() };
    const cache = this.tileCache.bitmaps;
    const hit = cache.get(k);
    if (hit) { cache.delete(k); cache.set(k, hit); return hit; } // most recently used last
    if (budget.px <= 0) return undefined;
    const fr = this.frameAt(this.tileIndex(k));
    const p = step > 1 ? subsample(fr.packed, step) : fr.packed;
    budget.px -= p.width * p.height;
    const rgba = renderRgba(p, this.currentRange(), { ...this.opts, format: fr.format, imageRange: img.info.range });
    const canvas = el('canvas', { width: String(p.width), height: String(p.height) });
    canvas.getContext('2d')!.putImageData(new ImageData(rgba, p.width, p.height), 0, 0);
    const entry = { canvas, rgba };
    cache.set(k, entry);
    if (cache.size > TILE_CACHE_MAX) cache.delete(cache.keys().next().value as number);
    return entry;
  }

  private drawTiles(): void {
    const L = this.tileLayout();
    if (!L) return;
    this.clampTileScroll(L);
    const ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const H = this.size().h;
    const sel = this.slice.index[this.slice.active] ?? 0;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = L.scale < 1;
    ctx.font = `11px ${this.fontFamily}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    // Tiles drawn smaller than 1:1 are rendered subsampled; at most TILE_FRAME_PX new elements per frame.
    const step = L.scale < 1 ? Math.max(1, Math.floor(1 / L.scale)) : 1;
    const budget = { px: TILE_FRAME_PX };
    let pending = false;
    const firstRow = Math.max(0, Math.floor((this.tileView.scroll - TILE_GAP) / L.pitchY));
    const lastRow = Math.min(L.rows - 1, Math.floor((this.tileView.scroll + H) / L.pitchY));
    for (let row = firstRow; row <= lastRow; row++) {
      for (let col = 0; col < L.cols; col++) {
        const k = row * L.cols + col;
        if (k >= L.n) break;
        const x = L.x0 + col * L.pitchX, y = TILE_GAP + row * L.pitchY - this.tileView.scroll;
        const bm = this.tileBitmap(k, step, budget);
        if (bm) {
          ctx.drawImage(bm.canvas, x, y, L.tw, L.th);
          if (step === 1 && L.scale >= 12) {
            // Zoomed in: grid and values of the visible elements, as in the single view.
            const { w: W } = this.size();
            const ex0 = Math.max(0, Math.floor(-x / L.scale)), ey0 = Math.max(0, Math.floor(-y / L.scale));
            const ex1 = Math.min(bm.canvas.width, Math.ceil((W - x) / L.scale)), ey1 = Math.min(bm.canvas.height, Math.ceil((H - y) / L.scale));
            if (ex1 > ex0 && ey1 > ey0) {
              this.drawGrid({ x, y }, L.scale, ex0, ey0, ex1, ey1);
              this.drawPixelValues(this.frameAt(this.tileIndex(k)), bm.rgba, ex0, ey0, ex1, ey1, { x, y }, L.scale);
              ctx.font = `11px ${this.fontFamily}`;
              ctx.textAlign = 'left';
              ctx.textBaseline = 'top';
            }
          }
        } else pending = true;
        if (this.tileHover?.k === k && L.scale >= 3) {
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = '#ffcc00';
          ctx.strokeRect(x + this.tileHover.x * L.scale, y + this.tileHover.y * L.scale, L.scale, L.scale);
        }
        const hot = this.tileHover?.k === k;
        ctx.lineWidth = k === sel || hot ? 2 : 1;
        ctx.strokeStyle = k === sel ? getComputedStyle(this.el).getPropertyValue('--iw-accent').trim() || '#007fd4' : hot ? '#ffcc00' : 'rgba(128,128,128,0.6)';
        ctx.strokeRect(x - 0.5, y - 0.5, L.tw + 1, L.th + 1);
        const label = String(k);
        const lw = ctx.measureText(label).width + 6;
        ctx.fillStyle = 'rgba(0,0,0,0.6)';
        ctx.fillRect(x, y, lw, 14);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, x + 3, y + 1.5);
      }
    }
    if (pending) this.requestDraw(); // render the rest in the next frames
    // Scroll bar: track and thumb; wider while hovered or dragged.
    const sb = this.scrollbar(L);
    if (sb) {
      const active = this.sbHot || !!this.sbDrag;
      if (active) { ctx.fillStyle = 'rgba(128,128,128,0.15)'; ctx.fillRect(sb.x, 0, SB_W, sb.H); }
      const tw = active ? SB_W - 2 : 6;
      ctx.fillStyle = this.sbDrag ? 'rgba(160,160,160,0.8)' : active ? 'rgba(150,150,150,0.65)' : 'rgba(128,128,128,0.45)';
      ctx.fillRect(sb.x + SB_W - tw - 1, sb.by, tw, sb.bh);
    }
  }

  private updateTileHover(clientX: number, clientY: number): void {
    const r = this.canvas.getBoundingClientRect();
    const t = this.tileAt(clientX - r.left, clientY - r.top);
    if (t?.k !== this.tileHover?.k || t?.x !== this.tileHover?.x || t?.y !== this.tileHover?.y) {
      this.tileHover = t;
      this.requestDraw();
    }
    this.updateStatus();
  }

  private selectedAt = 0;
  private justSelectedTile(): boolean { return performance.now() - this.selectedAt < 600; }

  /** Fit: the image, or in the tile view the tile size. */
  private fitOrTiles(): void {
    if (this.stackOn()) { this.stack.zoom = 1; this.requestDraw(); } else if (this.tilesOn()) { this.tileView.scale = 0; this.requestDraw(); } else this.fit(true);
  }

  private oneToOne(): void {
    if (this.stackOn()) return;
    if (this.tilesOn()) { this.tileView.scale = 1; this.requestDraw(); } else this.zoomTo(1);
  }

  /** Selects tile k's slice and returns to the single view. */
  private selectTile(k: number): void {
    this.selectedAt = performance.now();
    this.slice.index[this.slice.active] = k;
    this.slice.tiles = false;
    this.tileHover = undefined;
    this.frameCache = undefined;
    this.bitmap = undefined;
    this.syncControls();
    this.requestDraw();
    this.host.onOptionsChange(this);
  }

  /** Steps the index of a tensor axis (clamped); returns whether it changed. */
  stepAxis(axis: number, delta: number): boolean {
    const img = this.image;
    if (!img?.tensor || axis < 0 || axis >= this.slice.shape.length) return false;
    const n = this.slice.shape[axis];
    const k = Math.min(n - 1, Math.max(0, (this.slice.index[axis] ?? 0) + delta));
    if (k === this.slice.index[axis]) return false;
    this.slice.index[axis] = k;
    if (axis === this.slice.active && this.tilesOn()) this.scrollToTile(k);
    this.sliceChanged();
    return true;
  }

  private setAxisIndex(axis: number, k: number): void {
    if (this.slice.index[axis] === k) return;
    this.slice.index[axis] = k;
    // Tile view: the tile of the tiled dimension's index is scrolled into view.
    if (axis === this.slice.active && this.tilesOn()) this.scrollToTile(k);
    this.sliceChanged();
  }

  private setActiveAxis(axis: number): void {
    if (this.slice.active === axis) return;
    this.slice.active = axis;
    if (this.slice.tiles) {
      // Re-tile along the new axis.
      this.tileView = { scroll: 0, scale: 0 };
      this.tileHover = undefined;
      this.scrollToTile(this.slice.index[axis] ?? 0);
      this.syncControls();
      this.requestDraw();
    }
    this.syncDims();
    this.host.onOptionsChange(this);
  }

  private sliceChanged(): void {
    this.frameCache = undefined;
    this.bitmap = undefined;
    this.syncControls();
    this.updateHover();
    this.requestDraw();
    this.host.onOptionsChange(this);
  }

  /** The dims bar: one slider per index axis, plus the channels-last toggle. */
  private syncDims(): void {
    const img = this.image;
    const t = img?.tensor;
    const g = t ? sliceGeometry(t.shape, this.slice.channelsLast) : undefined;
    const showCl = !!t && canChannelsLast(t.shape);
    if (!t || !g || (!g.indexAxes.length && !showCl)) {
      if (this.dimsKey) { this.dimsBar.replaceChildren(); this.dimsBar.style.display = 'none'; this.dimsKey = ''; }
      return;
    }
    const key = `${t.shape.join(',')}|${this.slice.channelsLast}`;
    if (key !== this.dimsKey) {
      this.dimsKey = key;
      const parts: HTMLElement[] = [];
      for (const d of g.indexAxes) {
        const range = el('input', { type: 'range', min: '0', max: String(t.shape[d] - 1), step: '1', class: 'dim-slider' });
        range.addEventListener('input', () => { if (!this.slice.tiles) this.setActiveAxis(d); this.setAxisIndex(d, Number(range.value)); });
        const label = el('span', { class: 'dim-label' }, `dim ${d}`);
        const value = el('span', { class: 'dim-value' });
        const dim = el('span', { class: 'dim', title: `Dimension ${d} (${t.shape[d]}): mouse wheel here, or Shift+wheel / PageUp / PageDown over the image when active. In the tile view, click "dim ${d}" to tile along it.` }, label, range, value);
        dim.dataset.axis = String(d);
        label.addEventListener('mousedown', () => this.setActiveAxis(d));
        dim.addEventListener('mousedown', () => { if (!this.slice.tiles) this.setActiveAxis(d); });
        // Plain wheel over a slider steps that axis.
        dim.addEventListener('wheel', e => {
          e.preventDefault();
          if (!this.slice.tiles) this.setActiveAxis(d);
          this.wheelStep(e.deltaY || e.deltaX, e.deltaMode, d);
        }, { passive: false });
        parts.push(dim);
      }
      if (showCl) {
        const cb = el('input', { type: 'checkbox' });
        cb.checked = this.slice.channelsLast;
        cb.addEventListener('change', () => {
          this.slice.channelsLast = cb.checked;
          const g2 = sliceGeometry(t.shape, cb.checked);
          if (!g2.indexAxes.includes(this.slice.active)) this.slice.active = g2.indexAxes.length ? g2.indexAxes[g2.indexAxes.length - 1] : -1;
          this.opts.channel = -1;
          this.needsFit = true;
          this.sliceChanged();
        });
        parts.push(el('label', { class: 'dim-cl', title: `Show the last dimension (${t.shape[t.shape.length - 1]}) as color channels` }, cb, 'channels last'));
      }
      this.dimsBar.replaceChildren(...parts);
      this.dimsBar.style.display = '';
    }
    for (const dim of Array.from(this.dimsBar.querySelectorAll<HTMLElement>('.dim'))) {
      const d = Number(dim.dataset.axis);
      const k = this.slice.index[d] ?? 0;
      const range = dim.querySelector('input')!;
      if (Number(range.value) !== k) range.value = String(k);
      dim.querySelector('.dim-value')!.textContent = `${k} / ${t.shape[d]}`;
      dim.classList.toggle('active', d === this.slice.active);
    }
  }

  /** Accumulates wheel delta into slice steps (one per mouse-wheel notch, smooth for trackpads). */
  private wheelStep(delta: number, deltaMode: number, axis: number): void {
    const d = deltaMode === 1 ? delta * 33 : deltaMode === 2 ? delta * 400 : delta;
    if (Math.sign(d) !== Math.sign(this.wheelAccum)) this.wheelAccum = 0;
    this.wheelAccum += d;
    const steps = Math.trunc(this.wheelAccum / SLICE_WHEEL_STEP);
    if (!steps) return;
    this.wheelAccum -= steps * SLICE_WHEEL_STEP;
    this.stepAxis(axis, steps);
  }

  // ---------------------------------------------------------------------------------------------

  private syncControls(): void {
    const img = this.image;
    const label = this.itemId ? this.host.labelFor(this.itemId) : '';
    const fr = img ? this.currentFrame() : undefined;
    if (img && fr) {
      const i = img.info;
      const p = fr.packed;
      if (img.tensor) {
        const shape = img.tensor.shape;
        const sl = shape.map((n, d) => (fr.geom!.indexAxes.includes(d) ? String(this.slice.index[d] ?? 0) : ':')).join(', ');
        this.title.textContent = `${label}  [${shape.join(', ')}] ${i.tensor!.dtype}${fr.geom!.indexAxes.length ? `  [${sl}]` : ''}${img.partial ? ' (partially unreadable)' : ''}`;
        this.title.title = `${label}\ntype: ${i.typeName}\nvia: ${i.source}\nshape [${shape.join(', ')}] ${i.tensor!.dtype}\nslice [${sl}]: ${p.width} x ${p.height}, ${p.channels} channel(s)`;
      } else {
        this.title.textContent = `${label}  ${i.width}×${i.height} ${i.elementType}×${i.channels}${i.channels > 1 ? ' ' + i.format : ''}${img.partial ? ' (partially unreadable)' : ''}`;
        this.title.title = `${label}\ntype: ${i.typeName}\nvia: ${i.source}\n${i.width} x ${i.height}, ${i.channels} channel(s) ${i.elementType}, ${i.format}`;
      }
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
    const nc = fr?.packed.channels ?? 1;
    const names = fr ? channelNames(fr.format, nc) : [];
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
    const singleChannel = nc === 1 || this.opts.channel >= 0 || fr?.format === 'GRAY';
    this.cmapSel.style.display = singleChannel ? '' : 'none';
    this.cmapSel.value = this.opts.colormap;
    const canTile = !!img?.tensor && !!fr?.geom?.indexAxes.length;
    this.tileBtn.style.display = canTile ? '' : 'none';
    this.tileBtn.classList.toggle('on', this.tilesOn());
    this.stackBtn.style.display = canTile ? '' : 'none';
    this.stackBtn.classList.toggle('on', this.stackOn());
    this.stackBar.style.display = this.stackOn() ? '' : 'none';
    this.wrap.classList.toggle('stack', this.stackOn());
    this.wrap.classList.toggle('tiles', this.tilesOn());
    this.syncDims();
  }

  private displayOptions(): DisplayOptions {
    return { ...this.opts, format: this.currentFrame().format, imageRange: this.image!.info.range };
  }

  currentRange(): [number, number] {
    const fr = this.currentFrame();
    return effectiveRange(fr.packed, fr.stats, this.displayOptions());
  }

  // ---------------------------------------------------------------------------------------------
  // Viewport

  private size(): { w: number; h: number } {
    return { w: this.canvas.clientWidth, h: this.canvas.clientHeight };
  }

  fit(notify = false): void {
    const { w, h } = this.size();
    if (!this.image || w === 0 || h === 0) { this.needsFit = true; return; }
    const p = this.currentFrame().packed;
    const s = Math.min(w / p.width, h / p.height);
    this.viewport = { cx: p.width / 2, cy: p.height / 2, scale: clamp(s, MIN_SCALE, MAX_SCALE) };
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
      if (this.stackOn()) {
        if (e.shiftKey) this.wheelStep(e.deltaY || e.deltaX, e.deltaMode, this.slice.active);
        else {
          const d = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
          this.stack.zoom = clamp(this.stack.zoom * Math.pow(2, -d / 240), 0.1, 50);
          this.requestDraw();
        }
        return;
      }
      if (this.tilesOn()) {
        const d = e.deltaMode === 1 ? (e.deltaY || e.deltaX) * 33 : e.deltaMode === 2 ? (e.deltaY || e.deltaX) * 400 : (e.deltaY || e.deltaX);
        const L = this.tileLayout();
        if (!L) return;
        if (e.ctrlKey) {
          // Tile size, keeping the tile under the cursor in place.
          const r = c.getBoundingClientRect();
          const my = e.clientY - r.top;
          const rel = (this.tileView.scroll + my) / L.contentH;
          this.tileView.scale = clamp(L.scale * Math.pow(2, -d / 240), 4 / Math.max(this.currentFrame().packed.width, 1), MAX_SCALE);
          const L2 = this.tileLayout()!;
          this.tileView.scroll = rel * L2.contentH - my;
          this.clampTileScroll(L2);
        } else {
          this.tileView.scroll += d;
        }
        this.tilesScrolled();
        this.updateTileHover(e.clientX, e.clientY);
        return;
      }
      // Shift+wheel steps the active tensor axis (Chromium reports Shift+wheel as deltaX).
      if (e.shiftKey && this.image.tensor && this.slice.active >= 0) {
        this.wheelStep(e.deltaY || e.deltaX, e.deltaMode, this.slice.active);
        return;
      }
      const r = c.getBoundingClientRect();
      const d = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
      this.zoomTo(this.viewport.scale * Math.pow(2, -d / 240), { x: e.clientX - r.left, y: e.clientY - r.top });
    }, { passive: false });
    c.addEventListener('pointerdown', e => {
      if (e.button !== 0 && e.button !== 1) return;
      capture(c, e.pointerId, true);
      c.focus();
      if (this.stackOn()) { this.rot = { x: e.clientX, y: e.clientY }; wrap.classList.add('dragging'); return; }
      if (this.tilesOn()) {
        const r = c.getBoundingClientRect();
        const sx = e.clientX - r.left, sy = e.clientY - r.top;
        const L = this.tileLayout();
        const sb = L && this.scrollbar(L);
        if (sb && sx >= sb.x) {
          // Scroll bar: drag the thumb, or page toward the pointer (repeating while held).
          if (sy >= sb.by && sy <= sb.by + sb.bh) this.sbDrag = { y: e.clientY, scroll: this.tileView.scroll };
          else {
            this.sbPointerY = sy;
            this.pageToward(sy);
            this.sbRepeat = window.setTimeout(() => {
              this.sbRepeat = window.setInterval(() => { if (!this.pageToward(this.sbPointerY)) this.stopPaging(); }, 60);
            }, 350);
          }
          this.requestDraw();
          return;
        }
        // Drag scrolls; a click (no movement) selects the tile.
        this.press = { x: e.clientX, y: e.clientY, scroll: this.tileView.scroll, moved: false };
        return;
      }
      this.drag = { x: e.clientX, y: e.clientY, cx: this.viewport.cx, cy: this.viewport.cy };
      wrap.classList.add('dragging');
    });
    c.addEventListener('pointermove', e => {
      const r = c.getBoundingClientRect();
      this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (this.stackOn()) {
        if (this.rot) {
          this.stack.rotate(e.clientX - this.rot.x, e.clientY - this.rot.y);
          this.rot = { x: e.clientX, y: e.clientY };
          this.requestDraw();
        }
        return;
      }
      if (this.tilesOn()) {
        const L = this.tileLayout();
        const sb = L && this.scrollbar(L);
        if (this.sbDrag && L && sb) {
          // Thumb drag: the pointer's movement over the track maps to the content.
          this.tileView.scroll = this.sbDrag.scroll + (e.clientY - this.sbDrag.y) * (L.contentH - sb.H) / Math.max(1, sb.H - sb.bh);
          this.tilesScrolled();
          return;
        }
        this.sbPointerY = this.mouse.y;
        const hot = !!sb && this.mouse.x >= sb.x;
        if (hot !== this.sbHot) { this.sbHot = hot; c.style.cursor = hot ? 'default' : ''; this.requestDraw(); }
        if (this.press) {
          if (Math.abs(e.clientY - this.press.y) + Math.abs(e.clientX - this.press.x) > 4) this.press.moved = true;
          if (this.press.moved) {
            this.tileView.scroll = this.press.scroll - (e.clientY - this.press.y);
            this.tilesScrolled();
            wrap.classList.add('dragging');
          }
        }
        this.updateTileHover(e.clientX, e.clientY);
        this.requestDraw();
        return;
      }
      if (this.drag) {
        const s = this.viewport.scale;
        this.viewport = { ...this.viewport, cx: this.drag.cx - (e.clientX - this.drag.x) / s, cy: this.drag.cy - (e.clientY - this.drag.y) / s };
        this.requestDraw();
        this.host.onViewportChange(this);
      }
      this.updateHover();
    });
    const end = (e: PointerEvent) => {
      if (this.sbDrag || this.sbRepeat) {
        this.sbDrag = undefined;
        this.stopPaging();
        capture(c, e.pointerId, false);
        this.requestDraw();
        return;
      }
      if (this.rot) { this.rot = undefined; wrap.classList.remove('dragging'); capture(c, e.pointerId, false); return; }
      if (this.press) {
        const p = this.press;
        this.press = undefined;
        wrap.classList.remove('dragging');
        capture(c, e.pointerId, false);
        if (!p.moved && e.type === 'pointerup' && this.tilesOn()) {
          const r = c.getBoundingClientRect();
          const t = this.tileAt(e.clientX - r.left, e.clientY - r.top);
          if (t) this.selectTile(t.k);
        }
        return;
      }
      if (this.drag) { this.drag = undefined; wrap.classList.remove('dragging'); capture(c, e.pointerId, false); }
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointerleave', () => {
      this.mouse = undefined;
      if (this.sbHot && !this.sbDrag) { this.sbHot = false; c.style.cursor = ''; this.requestDraw(); }
      if (this.tileHover) { this.tileHover = undefined; this.requestDraw(); this.updateStatus(); }
      if (!this.drag) { this.hover = undefined; this.host.onHover(this, undefined); this.requestDraw(); this.updateStatus(); }
    });
    // In tile mode a double click would follow the selecting click: ignore it.
    c.addEventListener('dblclick', () => {
      if (this.stackOn()) { this.stack.reset(); this.requestDraw(); } else if (!this.tilesOn() && !this.justSelectedTile()) this.fit(true);
    });
    c.addEventListener('contextmenu', e => {
      const r = c.getBoundingClientRect();
      this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (this.altOn()) {
        // Pixel commands do not apply to the tile and 3-D views.
        this.menuPixel = undefined;
        this.hover = undefined;
        this.updateMenuContext();
        return;
      }
      this.updateHover();
      this.menuPixel = this.hover;
    });
    c.addEventListener('keydown', e => {
      if (this.stackOn()) {
        if (e.key === 'Escape') this.set3D(false);
        else if (e.key === 'f' || e.key === 'F') this.fitOrTiles();
        else if (e.key === 'PageDown' || e.key === 'PageUp') this.stepAxis(this.slice.active, e.key === 'PageDown' ? 1 : -1);
        else if (e.key === '+' || e.key === '=' || e.key === '-') { this.stack.zoom = clamp(this.stack.zoom * (e.key === '-' ? 0.5 : 2), 0.1, 50); this.requestDraw(); }
        else return;
        e.preventDefault();
        return;
      }
      if (this.tilesOn()) {
        const L = this.tileLayout();
        if (e.key === 'Escape') this.setTiles(false);
        else if (e.key === 'Enter') this.selectTile(this.tileHover?.k ?? this.slice.index[this.slice.active] ?? 0);
        else if (e.key === 'f' || e.key === 'F') this.fitOrTiles();
        else if (e.key === '1') this.oneToOne();
        else if ((e.key === '+' || e.key === '=' || e.key === '-') && L) {
          this.tileView.scale = clamp(L.scale * (e.key === '-' ? 0.5 : 2), 4 / Math.max(this.currentFrame().packed.width, 1), MAX_SCALE);
          this.requestDraw();
        } else if ((e.key === 'PageDown' || e.key === 'PageUp') && L) {
          this.tileView.scroll += (e.key === 'PageDown' ? 1 : -1) * this.size().h * 0.9;
          this.tilesScrolled();
        } else return;
        e.preventDefault();
        return;
      }
      if (e.key === 'f' || e.key === 'F') this.fit(true);
      else if (e.key === '1') this.zoomTo(1);
      else if (e.key === '+' || e.key === '=') this.zoomTo(this.viewport.scale * 2);
      else if (e.key === '-') this.zoomTo(this.viewport.scale / 2);
      else if ((e.key === 'PageDown' || e.key === 'PageUp') && this.image?.tensor && this.slice.active >= 0) {
        this.stepAxis(this.slice.active, e.key === 'PageDown' ? 1 : -1);
      } else if ((e.ctrlKey || e.metaKey) && e.key === 'c') {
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
    if (this.altOn()) { this.updateStatus(); return; }
    let px: { x: number; y: number } | undefined;
    if (this.image && this.mouse) {
      const fp = this.currentFrame().packed;
      const p = this.toImage(this.mouse.x, this.mouse.y);
      const x = Math.floor(p.x), y = Math.floor(p.y);
      if (x >= 0 && y >= 0 && x < fp.width && y < fp.height) px = { x, y };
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
      hasPixel: !!this.image && !!this.hover && !this.altOn(),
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
      case 'copyPixelWithPos': if (px) this.host.onCopy(`${this.positionText(px)} ${this.pixelValueText(px)}`); break;
      case 'fit': this.fitOrTiles(); break;
      case 'zoom1': this.oneToOne(); break;
      case 'savePng': this.host.onSave(this); break;
      case 'copyImage': void this.copyImage(); break;
    }
  }

  /**
   * Copies the rendered image (as displayed: range, colormap, 8 bit) as PNG to the clipboard.
   * The browser clipboard only works while this webview document has focus; after a context-menu
   * click the extension focuses the webview, so wait briefly for that.
   */
  private async copyImage(): Promise<void> {
    const c = this.renderedCanvas();
    if (!c) return;
    if (!document.hasFocus()) {
      await new Promise<void>(resolve => {
        const done = () => { clearTimeout(timer); window.removeEventListener('focus', done); resolve(); };
        const timer = setTimeout(done, 1500);
        window.addEventListener('focus', done);
      });
    }
    try {
      if (!navigator.clipboard?.write) throw new Error('no clipboard access');
      const blob = new Promise<Blob>((resolve, reject) => c.toBlob(b => (b ? resolve(b) : reject(new Error('PNG encoding failed'))), 'image/png'));
      await Promise.race([
        navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]),
        new Promise((_, reject) => setTimeout(() => reject(new Error('timed out')), 2000)),
      ]);
      this.host.onNotify('info', `Copied ${c.width}×${c.height} image to the clipboard.`);
    } catch (e) {
      this.host.onNotify('warning', `Could not copy the image to the clipboard (${e instanceof Error ? e.message : e}). Click into the view and try again, or use "Save as PNG".`);
    }
  }

  private valueText(v: number): string {
    const t = this.image!.info.elementType;
    if (!isFloatType(t) || !Number.isFinite(v)) return formatValue(v, isFloatType(t));
    return String(Number(v.toPrecision(t === 'FLOAT64' ? 17 : 9)));
  }

  /** "(x, y)" for images; the full tensor index "[n, c, y, x]" for tensors. */
  private positionText(px: { x: number; y: number }, index: readonly number[] = this.slice.index): string {
    const img = this.image;
    if (!img?.tensor) return `(${px.x}, ${px.y})`;
    const nd = img.tensor.shape.length;
    // Axes up to the displayed X; with channels last the channel axis follows as ":".
    const disp = this.slice.channelsLast && canChannelsLast(img.tensor.shape) ? nd - 1 : nd;
    const idx = img.tensor.shape.slice(0, disp).map((_, d) => (d === disp - 1 ? px.x : d === disp - 2 ? px.y : index[d] ?? 0));
    return `[${idx.join(', ')}${disp < nd ? ', :' : ''}]`;
  }

  /** Full-precision values of a pixel, comma separated. */
  private pixelValueText(px: { x: number; y: number }): string {
    if (!this.image) return '';
    const p = this.currentFrame().packed;
    if (px.x >= p.width || px.y >= p.height) return '';
    return this.pixelValues(px.x, px.y).map(v => this.valueText(v)).join(', ');
  }

  /** Mirrors the hovered pixel of a linked view. */
  setLinkedHover(px: { x: number; y: number } | undefined): void {
    if (this.mouse || this.altOn()) return;
    const p = this.image ? this.currentFrame().packed : undefined;
    this.hover = px && p && px.x < p.width && px.y < p.height ? px : undefined;
    this.requestDraw();
    this.updateStatus();
  }

  private pixelValues(x: number, y: number): number[] {
    const { width, channels, data } = this.currentFrame().packed;
    const o = (y * width + x) * channels;
    return Array.from(data.subarray(o, o + channels));
  }

  private pixelText(): string | undefined {
    if (!this.image || !this.hover) return undefined;
    return `${this.positionText(this.hover)} ${this.pixelValueText(this.hover)}`;
  }

  updateStatus(): void {
    const img = this.image;
    if (!img) { this.statusLeft.textContent = ''; this.statusRight.textContent = ''; return; }
    const fr = this.currentFrame();
    const isF = isFloatType(img.info.elementType);
    let left = '';
    if (this.stackOn()) {
      const n = this.slice.shape[this.slice.active];
      this.statusLeft.textContent = `${n} slices along dim ${this.slice.active} in 3-D; highlighted: ${this.slice.index[this.slice.active] ?? 0} (Esc: back)`;
    } else if (this.tilesOn()) {
      const n = this.slice.shape[this.slice.active];
      const t = this.tileHover;
      if (t) {
        const tf = this.frameAt(this.tileIndex(t.k));
        const names = channelNames(tf.format, tf.packed.channels);
        const o = (t.y * tf.packed.width + t.x) * tf.packed.channels;
        const vals = Array.from(tf.packed.data.subarray(o, o + tf.packed.channels));
        left = `${this.positionText({ x: t.x, y: t.y }, this.tileIndex(t.k))}  ` + vals.map((v, k) => `${names[k] ? names[k] + ':' : ''}${formatValue(v, isF, 6)}`).join('  ');
      } else left = `${n} slices along dim ${this.slice.active}: click one to select it (Esc: back)`;
      this.statusLeft.textContent = left;
    } else if (this.hover) {
      const names = channelNames(fr.format, fr.packed.channels);
      const vals = this.pixelValues(this.hover.x, this.hover.y);
      left = `${this.positionText(this.hover)}  ` + vals.map((v, k) => `${names[k] ? names[k] + ':' : ''}${formatValue(v, isF, 6)}`).join('  ');
      this.statusLeft.textContent = left;
    } else this.statusLeft.textContent = '';
    const [lo, hi] = this.currentRange();
    const st = fr.stats;
    const ch = this.opts.channel >= 0 ? [st[this.opts.channel]] : st;
    const mn = Math.min(...ch.map(s => s.min)), mx = Math.max(...ch.map(s => s.max));
    const nan = st.reduce((a, s) => a + s.nan, 0), inf = st.reduce((a, s) => a + s.inf, 0);
    this.statusRight.textContent =
      `${img.tensor ? 'tensor ' : ''}min ${formatValue(mn, isF)} max ${formatValue(mx, isF)}${nan ? ` NaN ${nan}` : ''}${inf ? ` Inf ${inf}` : ''}` +
      `  |  range [${formatValue(lo, isF)}, ${formatValue(hi, isF)}]  |  ${this.stackOn() ? `${formatZoom(this.stack.zoom)} of fit` : formatZoom(this.tileLayout()?.scale ?? this.viewport.scale)}`;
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
    const fr = this.currentFrame();
    const key = `${img.id}|${img.generation}|${JSON.stringify(this.opts)}|${img.tensor ? `${this.slice.channelsLast}|${this.slice.index.join(',')}` : ''}`;
    if (this.bitmap?.key === key) return this.bitmap;
    const { width: w, height: h } = fr.packed;
    const rgba = renderRgba(fr.packed, this.currentRange(), this.displayOptions());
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
    if (this.stackOn()) { this.drawStack(); this.updateStatus(); return; }
    if (this.tilesOn()) { this.drawTiles(); this.updateStatus(); return; }
    if (this.needsFit) this.fit();

    const bm = this.ensureBitmap()!;
    const fp = this.currentFrame().packed;
    const v = this.viewport;
    const o = this.toScreen(0, 0);
    ctx.setTransform(dpr * v.scale, 0, 0, dpr * v.scale, dpr * o.x, dpr * o.y);
    ctx.imageSmoothingEnabled = v.scale < 1;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bm.canvas, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Image border.
    const iw = fp.width, ih = fp.height;
    ctx.strokeStyle = 'rgba(128,128,128,0.6)';
    ctx.lineWidth = 1 / dpr;
    ctx.strokeRect(o.x, o.y, iw * v.scale, ih * v.scale);

    // Visible pixel range.
    const tl = this.toImage(0, 0), br = this.toImage(w, h);
    const x0 = Math.max(0, Math.floor(tl.x)), y0 = Math.max(0, Math.floor(tl.y));
    const x1 = Math.min(iw, Math.ceil(br.x)), y1 = Math.min(ih, Math.ceil(br.y));

    this.drawGrid(o, v.scale, x0, y0, x1, y1);
    this.drawPixelValues(this.currentFrame(), bm.rgba, x0, y0, x1, y1, o, v.scale);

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

  /** Pixel grid over elements [x0, x1) x [y0, y1) of an image drawn at `o` with `s` px per element. */
  private drawGrid(o: { x: number; y: number }, s: number, x0: number, y0: number, x1: number, y1: number): void {
    if (s < 12 || (x1 - x0) * (y1 - y0) >= 200000) return;
    const ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    ctx.beginPath();
    for (let x = x0; x <= x1; x++) { const sx = Math.round((o.x + x * s) * dpr) / dpr + 0.5 / dpr; ctx.moveTo(sx, o.y + y0 * s); ctx.lineTo(sx, o.y + y1 * s); }
    for (let y = y0; y <= y1; y++) { const sy = Math.round((o.y + y * s) * dpr) / dpr + 0.5 / dpr; ctx.moveTo(o.x + x0 * s, sy); ctx.lineTo(o.x + x1 * s, sy); }
    ctx.lineWidth = 1 / dpr;
    ctx.strokeStyle = 'rgba(128,128,128,0.35)';
    ctx.stroke();
  }

  /** Values of elements [x0, x1) x [y0, y1) of `fr` (rendered as `rgba`) drawn at `o` with `s` px per element. */
  private drawPixelValues(fr: Frame, rgba: Uint8ClampedArray, x0: number, y0: number, x1: number, y1: number, o: { x: number; y: number }, s: number): void {
    const img = this.image!;
    const fp = fr.packed;
    const nc = fp.channels;
    const chans = this.opts.channel >= 0 ? [this.opts.channel] : Array.from({ length: Math.min(nc, 4) }, (_, k) => k);
    const lines = chans.length;
    let fs = Math.min(13, Math.floor(s / (lines * 1.2 + 0.4)));
    if (fs < MIN_FONT || (x1 - x0) * (y1 - y0) > 20000) return;
    const ctx = this.ctx;
    const isF = isFloatType(img.info.elementType);
    const { width, data } = fp;

    // One format for the whole image (from its value range, for tensors the whole tensor's), the
    // first that fits a pixel: the text depends on the zoom, never on which pixels are visible.
    ctx.font = `${fs}px ${this.fontFamily}`;
    const charW = (ctx.measureText('0').width || fs * 0.6) / fs;
    let lo = Infinity, hi = -Infinity;
    for (const c of chans) { const st = fr.stats[c]; if (st) { lo = Math.min(lo, st.min); hi = Math.max(hi, st.max); } }
    let fmt: ((v: number) => string) | undefined;
    for (const f of cellFormats(lo, hi, isF)) {
      const fit = Math.min(fs, Math.floor((s * 0.92) / (Math.max(f.width, 3) * charW)));
      if (fit >= MIN_FONT) { fs = fit; fmt = f.format; break; }
    }
    if (!fmt) return;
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
        chans.forEach((c, k) => ctx.fillText(fmt!(data[(y * width + x) * nc + c]), cx, cy + k * lh));
      }
    }
  }
}

function clamp(v: number, lo: number, hi: number): number { return Math.min(hi, Math.max(lo, v)); }

/** Nearest-neighbour subsampling by an integer step. */
function subsample(p: PackedImage, step: number): PackedImage {
  const w = Math.ceil(p.width / step), h = Math.ceil(p.height / step), nc = p.channels;
  const data = new (p.data.constructor as { new(n: number): PixelArray })(w * h * nc);
  for (let y = 0; y < h; y++) {
    const sy = Math.min(p.height - 1, y * step);
    for (let x = 0; x < w; x++) {
      const si = (sy * p.width + Math.min(p.width - 1, x * step)) * nc, di = (y * w + x) * nc;
      for (let c = 0; c < nc; c++) data[di + c] = p.data[si + c];
    }
  }
  return { ...p, width: w, height: h, data };
}

/** Pointer capture throws for pointers that are no longer active (and synthetic events). */
function capture(e: Element, pointerId: number, on: boolean): void {
  try { if (on) e.setPointerCapture(pointerId); else e.releasePointerCapture(pointerId); } catch { /* ignore */ }
}

function formatZoom(s: number): string {
  return s >= 1 ? `${Math.round(s * 100)}%` : `${(s * 100).toPrecision(3)}%`;
}
