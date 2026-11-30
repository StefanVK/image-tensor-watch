// Python (debugpy) torch tensors. Everything goes through `evaluate`: debugpy has no readMemory.
//
//   metadata: one evaluation returning JSON (shape, dtype, device, layout);
//   bytes:    a snapshot of the tensor as a contiguous CPU uint8 array, kept in a uniquely named slot of
//             sys.__dict__ (so the tensor expression is evaluated once and chunks are consistent), read in
//             base64 chunks with the "clipboard" context (the only one debugpy does not truncate at 64 KiB),
//             then deleted.
// Expressions only use __import__ (the frame's globals may not have json / torch / sys); torch is only
// touched when the value already is a torch tensor (so it is in sys.modules).

import { contiguousStrides, pythonDtype, TensorInfo } from './tensor';

/** debugpy variable types that are torch tensors. */
export function isPythonTensorType(type: string | undefined): boolean {
  return !!type && /^(?:torch\.)?(?:nn\.(?:parameter\.)?)?(?:Tensor|Parameter)$/.test(type.trim());
}

export function metaExpr(expr: string): string {
  return `(lambda t, s=__import__('sys'): __import__('json').dumps({`
    + `'torch': 'torch' in s.modules and isinstance(t, s.modules['torch'].Tensor), `
    + `'type': type(t).__module__ + '.' + type(t).__qualname__, `
    + `'shape': list(t.shape) if 'torch' in s.modules and isinstance(t, s.modules['torch'].Tensor) else None, `
    + `'dtype': str(getattr(t, 'dtype', '')), 'device': str(getattr(t, 'device', '')), 'layout': str(getattr(t, 'layout', ''))`
    + `}))((${expr}\n))`; // own line: tuples ("a, b") and trailing comments stay inside
}

/** Stores the tensor's bytes (contiguous, CPU, C order) as a uint8 numpy array in sys.__dict__[key]. */
export function snapshotExpr(expr: string, key: string): string {
  return `__import__('sys').__dict__.__setitem__('${key}', `
    + `(lambda t, T=__import__('torch'): (t.view(T.int16) if t.dtype == T.bfloat16 else t).numpy().reshape(-1).view('uint8'))`
    + `((${expr}\n).detach().cpu().contiguous()))`;
}

export function snapshotSizeExpr(key: string): string {
  return `__import__('sys').__dict__['${key}'].nbytes`;
}

export function chunkExpr(key: string, start: number, end: number): string {
  return `__import__('base64').b64encode(__import__('sys').__dict__['${key}'][${start}:${end}]).decode('ascii')`;
}

export function releaseExpr(key: string): string {
  return `__import__('sys').__dict__.pop('${key}', None) is None`;
}

/** The content of a Python str repr ('...' or "..."), with the escapes repr() produces. */
export function parsePyStr(repr: string): string {
  const s = repr.trim();
  const q = s[0];
  if ((q !== "'" && q !== '"') || s[s.length - 1] !== q) return s;
  return s.slice(1, -1).replace(/\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)/g, (_, e: string) => {
    if (e[0] === 'x' || e[0] === 'u') return e.length > 1 ? String.fromCharCode(parseInt(e.slice(1), 16)) : e;
    return ({ n: '\n', t: '\t', r: '\r', '\\': '\\', "'": "'", '"': '"' } as Record<string, string>)[e] ?? `\\${e}`;
  });
}

export interface PythonMeta { torch: boolean; type: string; shape: number[] | null; dtype: string; device: string; layout: string }

export function parseMeta(repr: string): PythonMeta {
  return JSON.parse(parsePyStr(repr)) as PythonMeta;
}

/** Builds the TensorInfo from metadata, or throws an Error with a user-facing message. */
export function pythonTensorInfo(expr: string, m: PythonMeta): TensorInfo {
  if (!m.torch || !m.shape) throw new NotATensor(`'${m.type}' is not a torch tensor`);
  if (m.layout && m.layout !== 'torch.strided') throw new Error(`${m.layout} tensors are not supported`);
  const dtype = m.dtype.replace(/^torch\./, '');
  const elementType = pythonDtype(dtype);
  if (!elementType) throw new Error(`dtype ${dtype} is not supported`);
  if (/^meta\b/.test(m.device)) throw new Error('meta tensors have no data');
  return { shape: m.shape, strides: contiguousStrides(m.shape), elementType, dtype, source: { kind: 'python', expr } };
}

export class NotATensor extends Error {}
