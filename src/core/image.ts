import { ChannelSpec, ELEMENT_SIZE, ElementType } from './pixelTypes';

/** Everything needed to read an image from debuggee memory. */
export interface ImageInfo {
  width: number;
  height: number;
  elementType: ElementType;
  channels: ChannelSpec;     // per plane, as stored
  planes: number;
  data: bigint[];            // 1 or `planes` addresses
  stride: number[];          // bytes; 1 or `planes` entries
  range?: [number, number];  // optional display range from [range]
}

export interface PlaneLayout {
  address: bigint;
  width: number;
  height: number;
  channels: number;
  stride: number;
  /** Bytes to read: (height-1)*stride + width*channels*elementSize. */
  byteLength: number;
}

export const MAX_DIMENSION = 1 << 16;

/** Validates an ImageInfo; returns an error message or undefined. */
export function validateImageInfo(info: ImageInfo): string | undefined {
  if (!Number.isInteger(info.width) || !Number.isInteger(info.height) || info.width <= 0 || info.height <= 0)
    return `invalid size ${info.width} x ${info.height}`;
  if (info.width > MAX_DIMENSION || info.height > MAX_DIMENSION)
    return `size ${info.width} x ${info.height} exceeds ${MAX_DIMENSION}`;
  if (info.planes < 1 || info.planes > 16) return `invalid number of planes ${info.planes}`;
  if (info.data.length !== 1 && info.data.length !== info.planes) return 'number of data pointers must be 1 or [planes]';
  if (info.stride.length !== 1 && info.stride.length !== info.planes) return 'number of strides must be 1 or [planes]';
  if (info.data.some(d => d === 0n)) return 'data pointer is null';
  if (info.stride.some(st => !Number.isInteger(st) || st <= 0)) return `invalid stride ${info.stride.join(', ')}`;
  for (const p of planeLayouts(info)) {
    const rowBytes = p.width * p.channels * ELEMENT_SIZE[info.elementType];
    if (p.stride < rowBytes) return `stride ${p.stride} is smaller than a row (${rowBytes} bytes)`;
  }
  return undefined;
}

/** Plane memory layout; mirrors Image Watch's MakePlaneInfos (planes follow each other if one pointer). */
export function planeLayouts(info: ImageInfo): PlaneLayout[] {
  const esz = ELEMENT_SIZE[info.elementType];
  const fmt = info.channels.format;
  const dims: { w: number; h: number; c: number }[] = [];
  if (fmt === 'NV12') {
    dims.push({ w: info.width, h: info.height, c: 1 });
    // Interleaved UV at half resolution; an odd last column reuses the previous UV pair.
    dims.push({ w: Math.max(1, Math.floor(info.width / 2)), h: Math.ceil(info.height / 2), c: 2 });
  } else {
    for (let p = 0; p < info.planes; p++) dims.push({ w: info.width, h: info.height, c: info.channels.storedChannels });
  }
  const out: PlaneLayout[] = [];
  let next = info.data[0];
  dims.forEach((d, p) => {
    const stride = info.stride[Math.min(p, info.stride.length - 1)];
    const address = info.data.length > 1 ? info.data[Math.min(p, info.data.length - 1)] : next;
    const byteLength = (d.h - 1) * stride + d.w * d.c * esz;
    out.push({ address, width: d.w, height: d.h, channels: d.c, stride, byteLength });
    next = address + BigInt(d.h * stride);
  });
  return out;
}

export function totalByteLength(info: ImageInfo): number {
  return planeLayouts(info).reduce((a, p) => a + p.byteLength, 0);
}

/** Interleaved pixel data; FLOAT16/BFLOAT16 are stored as Float32Array, INT64 as Float64Array. */
export type PixelArray =
  | Uint8Array | Int8Array | Uint16Array | Int16Array | Uint32Array | Int32Array | Float32Array | Float64Array;

export interface PackedImage {
  width: number;
  height: number;
  channels: number;
  elementType: ElementType;
  data: PixelArray;
}

export function allocPixels(t: ElementType, n: number): PixelArray {
  switch (t) {
    case 'UINT8': return new Uint8Array(n);
    case 'INT8': return new Int8Array(n);
    case 'UINT16': return new Uint16Array(n);
    case 'INT16': return new Int16Array(n);
    case 'UINT32': return new Uint32Array(n);
    case 'INT32': return new Int32Array(n);
    case 'FLOAT16': case 'BFLOAT16': case 'FLOAT32': return new Float32Array(n);
    case 'INT64': case 'FLOAT64': return new Float64Array(n);
  }
}

/** Wraps a buffer received from the extension host as the right typed array. */
export function pixelView(t: ElementType, buf: ArrayBuffer, byteOffset = 0, length?: number): PixelArray {
  switch (t) {
    case 'UINT8': return new Uint8Array(buf, byteOffset, length);
    case 'INT8': return new Int8Array(buf, byteOffset, length);
    case 'UINT16': return new Uint16Array(buf, byteOffset, length);
    case 'INT16': return new Int16Array(buf, byteOffset, length);
    case 'UINT32': return new Uint32Array(buf, byteOffset, length);
    case 'INT32': return new Int32Array(buf, byteOffset, length);
    case 'FLOAT16': case 'BFLOAT16': case 'FLOAT32': return new Float32Array(buf, byteOffset, length);
    case 'INT64': case 'FLOAT64': return new Float64Array(buf, byteOffset, length);
  }
}

export function halfToFloat(h: number): number {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

/** Reads one element at byte offset `off` (little endian) as a JS number. */
export function reader(t: ElementType, dv: DataView): (off: number) => number {
  switch (t) {
    case 'UINT8': return o => dv.getUint8(o);
    case 'INT8': return o => dv.getInt8(o);
    case 'UINT16': return o => dv.getUint16(o, true);
    case 'INT16': return o => dv.getInt16(o, true);
    case 'UINT32': return o => dv.getUint32(o, true);
    case 'INT32': return o => dv.getInt32(o, true);
    case 'INT64': return o => dv.getInt32(o + 4, true) * 4294967296 + dv.getUint32(o, true);
    case 'FLOAT16': return o => halfToFloat(dv.getUint16(o, true));
    case 'BFLOAT16': {
      const f = new Float32Array(1), u = new Uint32Array(f.buffer);
      return o => { u[0] = dv.getUint16(o, true) << 16; return f[0]; };
    }
    case 'FLOAT32': return o => dv.getFloat32(o, true);
    case 'FLOAT64': return o => dv.getFloat64(o, true);
  }
}

/**
 * Packs the raw plane bytes (one Uint8Array per planeLayouts() entry) into an interleaved image.
 * NV12 and YUY2 are expanded to 3-channel YUV; generic multi-plane images are interleaved.
 */
export function packImage(info: ImageInfo, planeBytes: Uint8Array[]): PackedImage {
  const layouts = planeLayouts(info);
  const esz = ELEMENT_SIZE[info.elementType];
  const { width: w, height: h } = info;
  const fmt = info.channels.format;
  const outChannels = fmt === 'NV12' || fmt === 'YUY2' ? 3 : layouts.reduce((a, p) => a + p.channels, 0);
  const out = allocPixels(info.elementType, w * h * outChannels);

  // Only types stored as-is in the packed array can be copied bytewise.
  const fastCopy = layouts.length === 1 && fmt !== 'YUY2' && !['FLOAT16', 'BFLOAT16', 'INT64'].includes(info.elementType);
  if (fastCopy) {
    // Copy row by row (handles stride padding and unaligned source buffers).
    const p = layouts[0];
    const rowBytes = w * p.channels * esz;
    const dst = new Uint8Array(out.buffer);
    const src = planeBytes[0];
    for (let y = 0; y < h; y++) dst.set(src.subarray(y * p.stride, y * p.stride + rowBytes), y * rowBytes);
    return { width: w, height: h, channels: outChannels, elementType: info.elementType, data: out };
  }

  const views = planeBytes.map(b => new DataView(b.buffer, b.byteOffset, b.byteLength));
  const reads = views.map(v => reader(info.elementType, v));

  if (fmt === 'NV12') {
    const [Y, UV] = layouts;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 3;
        out[o] = reads[0](y * Y.stride + x * esz);
        const uvOff = (y >> 1) * UV.stride + Math.min(x >> 1, UV.width - 1) * 2 * esz;
        out[o + 1] = reads[1](uvOff);
        out[o + 2] = reads[1](uvOff + esz);
      }
    }
  } else if (fmt === 'YUY2') {
    const P = layouts[0];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const o = (y * w + x) * 3;
        const row = y * P.stride;
        out[o] = reads[0](row + x * 2 * esz);
        out[o + 1] = reads[0](row + ((x & ~1) * 2 + 1) * esz);
        // Odd width: the last pixel has no partner; reuse the previous pair's V.
        const vx = (x | 1) < w ? (x | 1) : x - 1;
        out[o + 2] = vx >= 0 ? reads[0](row + (vx * 2 + 1) * esz) : 0;
      }
    }
  } else {
    let chBase = 0;
    layouts.forEach((p, pi) => {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const o = (y * w + x) * outChannels + chBase;
          const src = y * p.stride + x * p.channels * esz;
          for (let c = 0; c < p.channels; c++) out[o + c] = reads[pi](src + c * esz);
        }
      }
      chBase += p.channels;
    });
  }
  return { width: w, height: h, channels: outChannels, elementType: info.elementType, data: out };
}
