// Image Watch style @-operators applied to watched images:
//   @band(img, n)  @abs(img)  @diff(a, b)  @scale(img, s)  @thresh(img, t)  @clamp(img, lo, hi)
//   @norm8(img)  @norm16(img)  @fliph(img)  @flipv(img)
// Arguments are image expressions (which may themselves be operators or @mem) or numbers.

import { allocPixels, PackedImage } from './image';
import { DisplayFormat, ElementType } from './pixelTypes';

type ArgKind = 'image' | 'number';

export const OPS: Record<string, { args: ArgKind[]; help: string }> = {
  band: { args: ['image', 'number'], help: '@band(img, channel)' },
  abs: { args: ['image'], help: '@abs(img)' },
  diff: { args: ['image', 'image'], help: '@diff(a, b) = a - b' },
  scale: { args: ['image', 'number'], help: '@scale(img, factor)' },
  thresh: { args: ['image', 'number'], help: '@thresh(img, t): 255 where value > t, else 0' },
  clamp: { args: ['image', 'number', 'number'], help: '@clamp(img, lo, hi)' },
  norm8: { args: ['image'], help: '@norm8(img) = img / 255' },
  norm16: { args: ['image'], help: '@norm16(img) = img / 65535' },
  fliph: { args: ['image'], help: '@fliph(img): mirror left-right' },
  flipv: { args: ['image'], help: '@flipv(img): mirror top-bottom' },
};

export interface ImageMeta {
  width: number;
  height: number;
  channels: number;
  elementType: ElementType;
  format: DisplayFormat;
}

export class OpError extends Error {}

/** Parses "@name(a, b)" for a known operator; returns undefined for anything else (incl. @mem). */
export function parseOpCall(expr: string, split: (s: string) => string[]): { name: string; args: string[] } | undefined {
  const m = expr.trim().match(/^@([a-z0-9]+)\s*\(([\s\S]*)\)$/i);
  if (!m) return undefined;
  const name = m[1].toLowerCase();
  if (name === 'mem') return undefined;
  const spec = OPS[name];
  if (!spec) throw new OpError(`unknown operator @${name}; known: ${Object.values(OPS).map(o => o.help).join(', ')}, @mem(...)`);
  const args = split(m[2]);
  if (args.length !== spec.args.length) throw new OpError(`usage: ${spec.help}`);
  return { name, args };
}

const isFloat = (t: ElementType) => t === 'FLOAT16' || t === 'BFLOAT16' || t === 'FLOAT32' || t === 'FLOAT64';

/** Output shape and type of an operator. */
export function opMeta(name: string, imgs: ImageMeta[], nums: number[]): ImageMeta {
  const a = imgs[0];
  const floatOut: ElementType = imgs.some(i => i.elementType === 'FLOAT64') ? 'FLOAT64' : 'FLOAT32';
  switch (name) {
    case 'band': {
      const n = nums[0];
      if (!Number.isInteger(n) || n < 0 || n >= a.channels) throw new OpError(`@band: channel ${n} out of range 0..${a.channels - 1}`);
      return { ...a, channels: 1, format: 'GRAY' };
    }
    case 'abs': case 'fliph': case 'flipv': case 'clamp': return { ...a };
    case 'diff': {
      const b = imgs[1];
      if (a.width !== b.width || a.height !== b.height || a.channels !== b.channels) {
        throw new OpError(`@diff: images differ in size or channels (${a.width}x${a.height}x${a.channels} vs ${b.width}x${b.height}x${b.channels})`);
      }
      return { ...a, elementType: floatOut };
    }
    case 'scale': case 'norm8': case 'norm16':
      return { ...a, elementType: a.elementType === 'FLOAT32' || a.elementType === 'FLOAT64' ? a.elementType : 'FLOAT32' };
    case 'thresh': return { ...a, elementType: 'UINT8' };
  }
  throw new OpError(`unknown operator @${name}`);
}

/** Applies an operator to packed images. */
export function applyOp(name: string, imgs: PackedImage[], nums: number[], meta: ImageMeta): PackedImage {
  const a = imgs[0];
  const { width: w, height: h, channels: nc } = a;
  const out = allocPixels(meta.elementType, w * h * meta.channels);
  const src = a.data;
  const n = w * h * nc;
  switch (name) {
    case 'band': {
      const b = nums[0];
      for (let i = 0; i < w * h; i++) out[i] = src[i * nc + b];
      break;
    }
    case 'abs': for (let i = 0; i < n; i++) out[i] = Math.abs(src[i]); break;
    case 'diff': { const b = imgs[1].data; for (let i = 0; i < n; i++) out[i] = src[i] - b[i]; break; }
    case 'scale': { const s = nums[0]; for (let i = 0; i < n; i++) out[i] = src[i] * s; break; }
    case 'norm8': for (let i = 0; i < n; i++) out[i] = src[i] / 255; break;
    case 'norm16': for (let i = 0; i < n; i++) out[i] = src[i] / 65535; break;
    case 'thresh': { const t = nums[0]; for (let i = 0; i < n; i++) out[i] = src[i] > t ? 255 : 0; break; }
    case 'clamp': { const [lo, hi] = nums; for (let i = 0; i < n; i++) out[i] = Math.min(hi, Math.max(lo, src[i])); break; }
    case 'fliph':
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < nc; c++)
        out[(y * w + x) * nc + c] = src[(y * w + (w - 1 - x)) * nc + c];
      break;
    case 'flipv':
      for (let y = 0; y < h; y++) out.set(src.subarray((h - 1 - y) * w * nc, (h - y) * w * nc), y * w * nc);
      break;
    default: throw new OpError(`unknown operator @${name}`);
  }
  return { width: w, height: h, channels: meta.channels, elementType: meta.elementType, data: out };
}
