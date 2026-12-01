import { PackedImage } from './image';
import { defaultRange, DisplayFormat, isFloatType } from './pixelTypes';

export interface ChannelStats { min: number; max: number; mean: number; nan: number; inf: number }

export function computeStats(img: PackedImage): ChannelStats[] {
  const { data, channels } = img;
  const n = img.width * img.height;
  const out: ChannelStats[] = [];
  for (let c = 0; c < channels; c++) {
    let min = Infinity, max = -Infinity, sum = 0, nan = 0, inf = 0, cnt = 0;
    for (let i = c; i < n * channels; i += channels) {
      const v = data[i];
      if (v !== v) { nan++; continue; }
      if (v === Infinity || v === -Infinity) { inf++; continue; }
      if (v < min) min = v;
      if (v > max) max = v;
      sum += v;
      cnt++;
    }
    out.push({ min: cnt ? min : 0, max: cnt ? max : 0, mean: cnt ? sum / cnt : 0, nan, inf });
  }
  return out;
}

export type RangeMode = 'type' | 'auto' | 'custom';
export type ColormapName = 'gray' | 'jet' | 'viridis' | 'inferno' | 'turbo';

export interface DisplayOptions {
  rangeMode: RangeMode;
  customRange?: [number, number];
  /** -1 shows all channels using the display format; otherwise only that channel, as gray/colormap. */
  channel: number;
  colormap: ColormapName;
  format: DisplayFormat;
  /** Range declared by the image itself ([range] natvis item). */
  imageRange?: [number, number];
}

/** Effective [lo, hi] for an image and display options. */
export function effectiveRange(img: PackedImage, stats: ChannelStats[], opts: DisplayOptions): [number, number] {
  if (opts.rangeMode === 'custom' && opts.customRange) return opts.customRange;
  if (opts.rangeMode === 'auto') {
    const chans = opts.channel >= 0 ? [stats[opts.channel]] : colorChannels(opts.format, img.channels).map(c => stats[c]);
    let lo = Infinity, hi = -Infinity;
    for (const s of chans) if (s) { lo = Math.min(lo, s.min); hi = Math.max(hi, s.max); }
    if (!Number.isFinite(lo)) return [0, 1];
    return lo === hi ? [lo, lo + (isFloatType(img.elementType) ? 1 : 1)] : [lo, hi];
  }
  if (opts.imageRange) return opts.imageRange;
  return defaultRange(img.elementType);
}

/** Indices of the channels that contribute to the displayed color (alpha excluded). */
function colorChannels(fmt: DisplayFormat, channels: number): number[] {
  switch (fmt) {
    case 'GRAY': return [0];
    case 'RG': return [0, 1];
    case 'BGR': case 'RGB': case 'BGRA': case 'RGBA': case 'YUV': return [0, 1, 2];
    default: return Array.from({ length: Math.min(channels, 3) }, (_, i) => i);
  }
}

// Colormap control points (r,g,b in 0..1), interpolated linearly into 256-entry LUTs.
const CMAP_POINTS: Record<Exclude<ColormapName, 'gray'>, number[][]> = {
  jet: [[0, 0, 0.5], [0, 0, 1], [0, 0.5, 1], [0, 1, 1], [0.5, 1, 0.5], [1, 1, 0], [1, 0.5, 0], [1, 0, 0], [0.5, 0, 0]],
  viridis: [[0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.530], [0.207, 0.372, 0.553], [0.164, 0.471, 0.558],
    [0.128, 0.567, 0.551], [0.135, 0.659, 0.518], [0.267, 0.749, 0.441], [0.478, 0.821, 0.318], [0.741, 0.873, 0.150], [0.993, 0.906, 0.144]],
  inferno: [[0.001, 0.000, 0.014], [0.087, 0.045, 0.225], [0.258, 0.039, 0.406], [0.416, 0.090, 0.433], [0.578, 0.148, 0.404],
    [0.735, 0.216, 0.330], [0.865, 0.317, 0.226], [0.954, 0.469, 0.098], [0.988, 0.645, 0.040], [0.964, 0.844, 0.273], [0.988, 0.998, 0.645]],
  turbo: [[0.190, 0.072, 0.232], [0.276, 0.421, 0.891], [0.158, 0.736, 0.923], [0.197, 0.949, 0.595], [0.644, 0.990, 0.234],
    [0.932, 0.812, 0.227], [0.996, 0.519, 0.130], [0.854, 0.227, 0.025], [0.480, 0.016, 0.011]],
};

const lutCache = new Map<ColormapName, Uint8Array>();

export function colormapLut(name: ColormapName): Uint8Array {
  let lut = lutCache.get(name);
  if (lut) return lut;
  lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    if (name === 'gray') { lut[i * 3] = lut[i * 3 + 1] = lut[i * 3 + 2] = i; continue; }
    const pts = CMAP_POINTS[name];
    const t = (i / 255) * (pts.length - 1);
    const k = Math.min(Math.floor(t), pts.length - 2);
    const f = t - k;
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = Math.round(255 * (pts[k][c] * (1 - f) + pts[k + 1][c] * f));
  }
  lutCache.set(name, lut);
  return lut;
}

const NAN_RGB = [255, 0, 255];

/** Renders a packed image to RGBA8 for a canvas. */
export function renderRgba(img: PackedImage, range: [number, number], opts: DisplayOptions, out?: Uint8ClampedArray): Uint8ClampedArray {
  const { width: w, height: h, channels: nc, data } = img;
  const n = w * h;
  const rgba = out && out.length === n * 4 ? out : new Uint8ClampedArray(n * 4);
  const [lo, hi] = range;
  const scale = hi > lo ? 255 / (hi - lo) : 0;
  const map = (v: number) => (v - lo) * scale; // Uint8ClampedArray clamps and rounds

  const single = opts.channel >= 0 || opts.format === 'GRAY' || nc === 1;
  if (single) {
    const ch = Math.min(Math.max(opts.channel, 0), nc - 1);
    const lut = colormapLut(opts.colormap);
    for (let i = 0; i < n; i++) {
      const v = data[i * nc + ch];
      const o = i * 4;
      if (v !== v) { rgba[o] = NAN_RGB[0]; rgba[o + 1] = NAN_RGB[1]; rgba[o + 2] = NAN_RGB[2]; rgba[o + 3] = 255; continue; }
      let idx = Math.round(map(v));
      idx = idx < 0 ? 0 : idx > 255 ? 255 : idx;
      rgba[o] = lut[idx * 3]; rgba[o + 1] = lut[idx * 3 + 1]; rgba[o + 2] = lut[idx * 3 + 2]; rgba[o + 3] = 255;
    }
    return rgba;
  }

  let ri = 0, gi = 1, bi = 2;
  switch (opts.format) {
    case 'BGR': case 'BGRA': ri = 2; gi = 1; bi = 0; break;
    case 'RGB': case 'RGBA': ri = 0; gi = 1; bi = 2; break;
    case 'GENERIC': ri = 2; gi = 1; bi = 0; break; // first three channels, BGR like Image Watch
  }
  if (opts.format === 'RG') {
    for (let i = 0; i < n; i++) {
      const o = i * 4, s = i * nc;
      rgba[o] = map(data[s]); rgba[o + 1] = map(data[s + 1]); rgba[o + 2] = 0; rgba[o + 3] = 255;
    }
    return rgba;
  }
  if (opts.format === 'YUV') {
    // BT.601; chroma centered at the middle of the display range.
    const mid = (lo + hi) / 2;
    for (let i = 0; i < n; i++) {
      const o = i * 4, s = i * nc;
      const y = data[s], u = data[s + 1] - mid, v = data[s + 2] - mid;
      rgba[o] = map(y + 1.402 * v);
      rgba[o + 1] = map(y - 0.344136 * u - 0.714136 * v);
      rgba[o + 2] = map(y + 1.772 * u);
      rgba[o + 3] = 255;
    }
    return rgba;
  }
  for (let i = 0; i < n; i++) {
    const o = i * 4, s = i * nc;
    const r = data[s + ri], g = data[s + gi], b = data[s + bi];
    if (r !== r || g !== g || b !== b) { rgba[o] = NAN_RGB[0]; rgba[o + 1] = NAN_RGB[1]; rgba[o + 2] = NAN_RGB[2]; rgba[o + 3] = 255; continue; }
    rgba[o] = map(r); rgba[o + 1] = map(g); rgba[o + 2] = map(b); rgba[o + 3] = 255;
  }
  return rgba;
}

/** A number format for the values drawn into pixels; `width` bounds the characters of any value. */
export interface CellFormat { width: number; format(v: number): string }

function special(v: number): string | undefined {
  if (v !== v) return 'NaN';
  if (v === Infinity) return 'Inf';
  if (v === -Infinity) return '-Inf';
  return undefined;
}

function fixed(v: number, d: number): string {
  const s = special(v);
  if (s) return s;
  const t = v.toFixed(d);
  return /^-0(\.0*)?$/.test(t) ? t.slice(1) : t; // no "-0.00"
}

function expo(v: number, m: number): string {
  return special(v) ?? (v === 0 ? (0).toExponential(m) : v.toExponential(m)).replace('e+', 'e');
}

/**
 * Formats for the values drawn into pixels, best first. They depend only on the value range of the
 * whole image (`min`, `max` of the finite values), never on which pixels are visible, and every value
 * gets the same number of decimals: panning never changes the text, zooming picks another format.
 * Floats: fixed point with 4 significant digits for the largest magnitude, then fewer decimals,
 * then exponent notation.
 */
export function cellFormats(min: number, max: number, isFloat: boolean): CellFormat[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) { min = 0; max = 0; }
  if (!isFloat) {
    const f = (v: number) => special(v) ?? String(v);
    return [{ width: Math.max(f(min).length, f(max).length, 1), format: f }];
  }
  const maxAbs = Math.max(Math.abs(min), Math.abs(max));
  const out: CellFormat[] = [];
  const add = (format: (v: number) => string) => out.push({ width: Math.max(format(min).length, format(max).length), format });
  if (maxAbs === 0) {
    add(v => fixed(v, 0));
    return out;
  }
  const intDigits = maxAbs >= 1 ? Math.floor(Math.log10(maxAbs)) + 1 : 1;
  if (intDigits <= 7) {
    const dMax = maxAbs >= 1 ? Math.max(0, 4 - intDigits) : Math.min(6, Math.ceil(-Math.log10(maxAbs)) + 3);
    for (let d = dMax; d >= Math.max(0, dMax - 2); d--) add(v => fixed(v, d));
  }
  for (const m of [2, 1, 0]) add(v => expo(v, m));
  return out;
}

/** Compact value formatting for pixel text and the status bar. */
export function formatValue(v: number, isFloat: boolean, digits = 4): string {
  if (v !== v) return 'NaN';
  if (v === Infinity) return 'Inf';
  if (v === -Infinity) return '-Inf';
  if (!isFloat) return String(v);
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 10 ** digits || a < 10 ** -(digits - 1)) return v.toExponential(Math.max(digits - 3, 1)).replace('e+', 'e');
  let s = v.toPrecision(digits);
  if (s.includes('.')) s = s.replace(/0+$/, '').replace(/\.$/, '');
  return s;
}
