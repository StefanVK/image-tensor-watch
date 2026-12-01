// 3-D view of a tensor: the slices along one dimension stacked in depth, seen from an adjustable angle.
//
// Orthographic projection: rotate about the vertical axis (yaw), then about the horizontal axis (pitch).
// A plane z = const maps to the screen by an affine transform, so plain canvas 2-D drawing suffices.
// Slices are drawn back to front, semi-transparent (optionally with low values fully transparent).

export interface StackSource {
  /** Number of slices along the stacked dimension. */
  n: number;
  /** Slice size in elements. */
  width: number;
  height: number;
  /** Highlighted slice (the one the single view shows). */
  current: number;
  /** Rendered slice k, subsampled by `step`; undefined while not rendered (budget used up). */
  bitmap(k: number, step: number, budget: { px: number }): HTMLCanvasElement | undefined;
}

export interface StackOptions {
  /** Opacity of each slice, 0..1. */
  opacity: number;
  /** Depth of the stack relative to the larger slice side. */
  depth: number;
  /** Alpha follows the value (low values transparent). */
  lowTransparent: boolean;
}

export const DEFAULT_STACK: StackOptions = { opacity: 0.55, depth: 1, lowTransparent: true };

const MAX_DRAWN = 256;
const FRAME_PX = 4_000_000;

export class Stack3D {
  yaw = -0.55;
  pitch = 0.45;
  /** Zoom relative to fit. */
  zoom = 1;

  reset(): void { this.yaw = -0.55; this.pitch = 0.45; this.zoom = 1; }

  rotate(dx: number, dy: number): void {
    this.yaw += dx * 0.01;
    this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.01));
  }

  /** Screen pixels per element at zoom 1 (the stack fits the canvas). */
  fitScale(src: StackSource, opts: StackOptions, W: number, H: number): number {
    return this.projection(src, opts, W, H, 1).s;
  }

  /** Projection of the stack for a canvas of W x H CSS pixels. */
  private projection(src: StackSource, opts: StackOptions, W: number, H: number, zoom = this.zoom) {
    const { width: w, height: h, n } = src;
    const D = Math.max(w, h) * opts.depth;
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    // Image point (x, y) of the slice at depth z -> unit-scale screen offset from the center.
    const raw = (x: number, y: number, z: number) => {
      const X = x - w / 2, Y = y - h / 2, Z = z - D / 2;
      return { x: X * cy + Z * sy, y: Y * cp + (X * sy - Z * cy) * sp, depth: Y * sp + (-X * sy + Z * cy) * cp };
    };
    let bw = 0, bh = 0;
    for (const x of [0, w]) for (const y of [0, h]) for (const z of [0, D]) {
      const p = raw(x, y, z);
      bw = Math.max(bw, Math.abs(p.x));
      bh = Math.max(bh, Math.abs(p.y));
    }
    const s = 0.92 * Math.min(W / (2 * bw || 1), H / (2 * bh || 1)) * zoom;
    const zOf = (k: number) => (n > 1 ? (k / (n - 1)) * D : D / 2);
    const screen = (x: number, y: number, z: number) => { const p = raw(x, y, z); return { x: W / 2 + s * p.x, y: H / 2 + s * p.y }; };
    return { s, D, cy, sy, cp, sp, zOf, raw, screen };
  }

  /** Draws the stack; returns true when some slices still have to be rendered (call again next frame). */
  draw(ctx: CanvasRenderingContext2D, dpr: number, W: number, H: number, src: StackSource, opts: StackOptions, accent: string): boolean {
    const P = this.projection(src, opts, W, H);
    const { width: w, height: h, n } = src;
    // Slices drawn: all, or every k-th (always the current one).
    const every = Math.max(1, Math.ceil(n / MAX_DRAWN));
    const ks: number[] = [];
    for (let k = 0; k < n; k += every) ks.push(k);
    if (!ks.includes(src.current)) ks.push(src.current);
    // Back to front.
    ks.sort((a, b) => P.raw(w / 2, h / 2, P.zOf(b)).depth - P.raw(w / 2, h / 2, P.zOf(a)).depth);
    // Subsample bitmaps to about the screen size of a slice.
    const step = P.s < 1 ? Math.max(1, Math.floor(1 / P.s)) : 1;
    const budget = { px: FRAME_PX };
    let pending = false;
    // Faint bounding box.
    this.drawBox(ctx, dpr, P, w, h);
    for (const k of ks) {
      const bm = src.bitmap(k, step, budget);
      const z = P.zOf(k);
      if (bm) {
        const o = P.screen(0, 0, z);
        // Affine map of the slice plane: d(screen)/dx and d(screen)/dy, per bitmap pixel.
        const a = P.s * P.cy * step, b = P.s * P.sy * P.sp * step, c = 0, d = P.s * P.cp * step;
        ctx.setTransform(dpr * a, dpr * b, dpr * c, dpr * d, dpr * o.x, dpr * o.y);
        ctx.imageSmoothingEnabled = P.s * step < 1.5;
        ctx.globalAlpha = k === src.current ? Math.min(1, opts.opacity + 0.3) : opts.opacity;
        ctx.drawImage(bm, 0, 0);
        ctx.globalAlpha = 1;
      } else pending = true;
      if (k === src.current) this.outline(ctx, dpr, P, w, h, z, accent, 2);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // Index labels at the first and last slice.
    ctx.font = '11px monospace';
    ctx.fillStyle = 'rgba(200,200,200,0.85)';
    for (const k of n > 1 ? [0, n - 1] : [0]) {
      const p = P.screen(0, 0, P.zOf(k));
      ctx.fillText(String(k), p.x - 4 - ctx.measureText(String(k)).width, p.y - 3);
    }
    return pending;
  }

  private outline(ctx: CanvasRenderingContext2D, dpr: number, P: ReturnType<Stack3D['projection']>, w: number, h: number, z: number, color: string, width: number): void {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pts = [P.screen(0, 0, z), P.screen(w, 0, z), P.screen(w, h, z), P.screen(0, h, z)];
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  private drawBox(ctx: CanvasRenderingContext2D, dpr: number, P: ReturnType<Stack3D['projection']>, w: number, h: number): void {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.beginPath();
    const c = (x: number, y: number, z: number) => P.screen(x, y, z);
    const edges: [number, number, number][][] = [];
    for (const z of [0, P.D]) edges.push([[0, 0, z], [w, 0, z]], [[w, 0, z], [w, h, z]], [[w, h, z], [0, h, z]], [[0, h, z], [0, 0, z]]);
    for (const x of [0, w]) for (const y of [0, h]) edges.push([[x, y, 0], [x, y, P.D]]);
    for (const [a, b] of edges) { const p = c(...a), q = c(...b); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); }
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(128,128,128,0.35)';
    ctx.stroke();
  }
}
