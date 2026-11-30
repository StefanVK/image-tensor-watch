// JSON image type descriptors: the debugger-independent alternative to natvis.
// Field expressions use natvis semantics (bare identifiers are members of the object,
// `this` is a pointer to it, $T1.. are template arguments of the matched type name).

export interface TypeDescriptor {
  /** Type name pattern(s), natvis syntax: "cv::Mat", "MyImage<*>". */
  name: string | string[];
  /** Element type: literal (UINT8, FLOAT32, float, CV_32F, $T1, ...) or expression (OpenCV depth code or name). */
  type?: string;
  /** Channels: literal number / format name (3, RGB, BGRA, NV12, ...) or expression. Default 1. */
  channels?: string;
  width: string;
  height: string;
  /** Row stride; default is width * channels * elementSize bytes. */
  stride?: string;
  strideUnit?: 'bytes' | 'elements' | 'pixels';
  /** Pointer to the first pixel (or a ";"-separated list for multi-plane). */
  data: string;
  planes?: string;
  /** Display range "lo;hi" or expression list. */
  range?: string;
  /** Expression that must be true for the descriptor to apply. */
  condition?: string;
  /** Maps raw [type] values to element type names, e.g. { "32": "FLOAT32" }. */
  typeMap?: Record<string, string>;
}

/** Built-in descriptors, used when no natvis or user descriptor matches. */
export const BUILTIN_DESCRIPTORS: TypeDescriptor[] = [
  {
    // OpenCV cv::Mat / cv::Mat_<T>: depth = flags & 7, channels = ((flags >> 3) & 511) + 1
    name: ['cv::Mat', 'cv::Mat_<*>'],
    type: 'flags & 7',
    channels: '((flags >> 3) & 511) + 1',
    width: 'cols',
    height: 'rows',
    stride: 'step.p[0]',
    data: 'data',
    condition: 'dims <= 2',
  },
  {
    name: ['cv::Matx<*,*,*>'],
    type: '$T1',
    channels: '1',
    width: '$T3',
    height: '$T2',
    data: '&val[0]',
  },
  {
    name: ['_IplImage', 'IplImage'],
    type: 'depth',
    channels: 'nChannels',
    width: 'width',
    height: 'height',
    stride: 'widthStep',
    data: 'imageData',
    typeMap: {
      '8': 'UINT8', '-2147483640': 'INT8', '2147483656': 'INT8',
      '16': 'UINT16', '-2147483632': 'INT16', '2147483664': 'INT16',
      '-2147483616': 'INT32', '2147483680': 'INT32', '32': 'FLOAT32', '64': 'FLOAT64',
    },
  },
];

export function descriptorNames(d: TypeDescriptor): string[] {
  return Array.isArray(d.name) ? d.name : [d.name];
}

/** Validates a user-provided descriptor object; returns an error string or undefined. */
export function checkDescriptor(d: unknown): string | undefined {
  if (!d || typeof d !== 'object') return 'descriptor must be an object';
  const o = d as Record<string, unknown>;
  const names = Array.isArray(o.name) ? o.name : [o.name];
  if (!names.length || names.some(n => typeof n !== 'string' || !n)) return '"name" must be a type name or list of names';
  for (const k of ['width', 'height', 'data']) if (typeof o[k] !== 'string') return `"${k}" is required (string expression)`;
  for (const k of ['type', 'channels', 'stride', 'planes', 'range', 'condition'])
    if (o[k] !== undefined && typeof o[k] !== 'string' && typeof o[k] !== 'number') return `"${k}" must be a string`;
  return undefined;
}
