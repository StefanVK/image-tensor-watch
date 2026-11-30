// N-dimensional tensors (libtorch at::Tensor, Python torch.Tensor / numpy.ndarray).
//
// A tensor is read as a whole and sent to the webview in contiguous C order; the webview shows 2-D slices.

import { allocPixels, PixelArray, reader } from './image';
import { ELEMENT_SIZE, ElementType } from './pixelTypes';

export const MAX_TENSOR_DIMS = 16;

/** Where the tensor's bytes come from. */
export type TensorSource =
  /** Debuggee memory; `address` is the element at index [0, ..., 0]. */
  | { kind: 'memory'; address: bigint }
  /** Bytes fetched by evaluating Python expressions (debugpy); already contiguous C order. */
  | { kind: 'python'; expr: string };

export interface TensorInfo {
  shape: number[];
  /** In elements; 0 for broadcast dimensions, negative allowed (numpy). */
  strides: number[];
  elementType: ElementType;
  /** Source dtype as the library names it ("float32", "bool", ...). */
  dtype: string;
  source: TensorSource;
}

export interface PackedTensor {
  shape: number[];
  elementType: ElementType;
  /** Contiguous C order, numel elements (converted like PackedImage data). */
  data: PixelArray;
}

export function numel(shape: readonly number[]): number {
  return shape.reduce((a, n) => a * n, 1);
}

export function contiguousStrides(shape: readonly number[]): number[] {
  const s = new Array<number>(shape.length);
  let acc = 1;
  for (let d = shape.length - 1; d >= 0; d--) { s[d] = acc; acc *= shape[d]; }
  return s;
}

/**
 * Element offsets (relative to element [0..0]) of the lowest and highest addressed element, or undefined
 * for an empty tensor.
 */
export function elementSpan(shape: readonly number[], strides: readonly number[]): { min: number; max: number } | undefined {
  if (shape.some(n => n === 0)) return undefined;
  let min = 0, max = 0;
  shape.forEach((n, d) => {
    const e = (n - 1) * strides[d];
    if (e < 0) min += e; else max += e;
  });
  return { min, max };
}

/** Bytes of the contiguous (packed) tensor. */
export function tensorDenseBytes(t: TensorInfo): number {
  return numel(t.shape) * ELEMENT_SIZE[t.elementType];
}

/** What a tensor costs: the larger of the bytes read and the bytes produced (broadcast tensors read few). */
export function tensorCostBytes(t: TensorInfo): number {
  return Math.max(tensorByteSpan(t), tensorDenseBytes(t));
}

/** Bytes that have to be read from the source for a memory tensor. */
export function tensorByteSpan(t: TensorInfo): number {
  if (t.source.kind === 'python') return numel(t.shape) * ELEMENT_SIZE[t.elementType];
  const sp = elementSpan(t.shape, t.strides);
  return sp ? (sp.max - sp.min + 1) * ELEMENT_SIZE[t.elementType] : 0;
}

/** First byte address to read for a memory tensor. */
export function tensorReadStart(t: TensorInfo & { source: { kind: 'memory' } }): bigint {
  const sp = elementSpan(t.shape, t.strides);
  return t.source.address + BigInt((sp?.min ?? 0) * ELEMENT_SIZE[t.elementType]);
}

export function validateTensorInfo(t: TensorInfo): string | undefined {
  if (t.shape.length > MAX_TENSOR_DIMS) return `${t.shape.length} dimensions (at most ${MAX_TENSOR_DIMS} are supported)`;
  if (t.shape.length !== t.strides.length) return 'shape and strides differ in length';
  if (t.shape.some(n => !Number.isSafeInteger(n) || n < 0)) return `invalid shape [${t.shape.join(', ')}]`;
  if (t.strides.some(s => !Number.isSafeInteger(s))) return `invalid strides [${t.strides.join(', ')}]`;
  if (numel(t.shape) === 0) return `empty tensor [${t.shape.join(', ')}]`;
  if (!Number.isSafeInteger(numel(t.shape))) return 'tensor is too large';
  if (t.source.kind === 'memory' && t.source.address === 0n) return 'data pointer is null';
  return undefined;
}

/**
 * Gathers a strided tensor from `bytes` (the span read starting at tensorReadStart) into contiguous C order.
 * For python sources `bytes` is already contiguous and strides are ignored.
 */
export function gatherTensor(t: TensorInfo, bytes: Uint8Array): PackedTensor {
  const n = numel(t.shape);
  const esz = ELEMENT_SIZE[t.elementType];
  const out = allocPixels(t.elementType, n);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const read = reader(t.elementType, dv);
  const strides = t.source.kind === 'python' ? contiguousStrides(t.shape) : t.strides;
  const base = t.source.kind === 'python' ? 0 : -(elementSpan(t.shape, strides)?.min ?? 0);
  const nd = t.shape.length;
  // Contiguous and stored as-is in the packed array: one copy (also realigns the buffer).
  const asIs = !['FLOAT16', 'BFLOAT16', 'INT64'].includes(t.elementType);
  const cs = contiguousStrides(t.shape);
  if (asIs && base === 0 && t.shape.every((n, d) => n === 1 || strides[d] === cs[d])) {
    new Uint8Array(out.buffer).set(bytes.subarray(0, n * esz));
    return { shape: [...t.shape], elementType: t.elementType, data: out };
  }
  if (nd === 0) {
    out[0] = read(0);
    return { shape: [], elementType: t.elementType, data: out };
  }
  // Innermost dimension in a tight loop; odometer over the outer dimensions.
  const inner = t.shape[nd - 1], innerStride = strides[nd - 1] * esz;
  const idx = new Array<number>(nd - 1).fill(0);
  let off = base * esz; // byte offset of the current row start
  let o = 0;
  const rows = n / inner;
  for (let r = 0; r < rows; r++) {
    let p = off;
    for (let k = 0; k < inner; k++, p += innerStride) out[o++] = read(p);
    // Advance the odometer.
    for (let d = nd - 2; d >= 0; d--) {
      idx[d]++;
      off += strides[d] * esz;
      if (idx[d] < t.shape[d]) break;
      off -= t.shape[d] * strides[d] * esz;
      idx[d] = 0;
    }
  }
  return { shape: [...t.shape], elementType: t.elementType, data: out };
}

// ---------------------------------------------------------------------------------------------
// 2-D slices. The last two axes are displayed (Y, X); with `channelsLast` the last axis holds color
// channels and the two before it are displayed. Every other axis ("index axis") is fixed to an index.

/** [H, W, 3|4] (and [..., H, W, 3|4]) tensors are shown as color images by default. */
export function defaultChannelsLast(shape: readonly number[]): boolean {
  const nd = shape.length;
  return nd >= 3 && (shape[nd - 1] === 3 || shape[nd - 1] === 4) && shape[nd - 2] > 4 && shape[nd - 3] > 4;
}

/** channelsLast is possible when there are at least 3 axes and the last one has 1..4 entries. */
export function canChannelsLast(shape: readonly number[]): boolean {
  return shape.length >= 3 && shape[shape.length - 1] >= 1 && shape[shape.length - 1] <= 4;
}

export interface SliceGeometry {
  height: number;
  width: number;
  channels: number;
  /** Axes fixed to an index (outermost first). */
  indexAxes: number[];
}

export function sliceGeometry(shape: readonly number[], channelsLast: boolean): SliceGeometry {
  const nd = shape.length;
  const cl = channelsLast && canChannelsLast(shape);
  const c = cl ? shape[nd - 1] : 1;
  const disp = cl ? nd - 1 : nd; // number of leading axes incl. the displayed Y/X
  const width = disp >= 1 ? shape[disp - 1] : 1;
  const height = disp >= 2 ? shape[disp - 2] : 1;
  return { height, width, channels: c, indexAxes: Array.from({ length: Math.max(0, disp - 2) }, (_, k) => k) };
}

/** Element offset of the slice selected by `index` (one entry per axis; display axes ignored). */
export function sliceOffset(shape: readonly number[], g: SliceGeometry, index: readonly number[]): number {
  const st = contiguousStrides(shape);
  let off = 0;
  for (const d of g.indexAxes) off += Math.min(Math.max(index[d] ?? 0, 0), shape[d] - 1) * st[d];
  return off;
}

// ---------------------------------------------------------------------------------------------
// dtypes

/** c10::ScalarType values (= caffe2::TypeMeta index for scalar types). */
const TORCH_SCALAR_TYPES: Record<number, { name: string; type?: ElementType; bool?: boolean }> = {
  0: { name: 'uint8', type: 'UINT8' },
  1: { name: 'int8', type: 'INT8' },
  2: { name: 'int16', type: 'INT16' },
  3: { name: 'int32', type: 'INT32' },
  4: { name: 'int64', type: 'INT64' },
  5: { name: 'float16', type: 'FLOAT16' },
  6: { name: 'float32', type: 'FLOAT32' },
  7: { name: 'float64', type: 'FLOAT64' },
  8: { name: 'complex32' },
  9: { name: 'complex64' },
  10: { name: 'complex128' },
  11: { name: 'bool', type: 'UINT8', bool: true },
  // Quantized types: the raw integers (scale / zero point are not applied).
  12: { name: 'qint8', type: 'INT8' },
  13: { name: 'quint8', type: 'UINT8' },
  14: { name: 'qint32', type: 'INT32' },
  15: { name: 'bfloat16', type: 'BFLOAT16' },
  // 16..26: quint4x2, quint2x4, bits*, float8 variants (and Undefined in older versions): unsupported.
  27: { name: 'uint16', type: 'UINT16' }, // torch >= 2.3
  28: { name: 'uint32', type: 'UINT32' },
};

export function torchScalarType(index: number): { name: string; type?: ElementType; bool?: boolean } {
  return TORCH_SCALAR_TYPES[index] ?? { name: `ScalarType ${index}` };
}

/** dtype names as Python reports them (str(torch dtype) without "torch.", numpy dtype.name). */
const PY_DTYPES: Record<string, ElementType> = {
  uint8: 'UINT8', int8: 'INT8', uint16: 'UINT16', int16: 'INT16', uint32: 'UINT32', int32: 'INT32', int64: 'INT64',
  float16: 'FLOAT16', bfloat16: 'BFLOAT16', float32: 'FLOAT32', float64: 'FLOAT64', bool: 'UINT8',
};

export function pythonDtype(name: string): ElementType | undefined {
  return PY_DTYPES[name.replace(/^torch\./, '')];
}
