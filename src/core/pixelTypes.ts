// Element (channel) types and channel formats, following the Image Watch natvis scheme:
//   [type]     UINT8 | INT8 | UINT16 | INT16 | INT32 | FLOAT16 | FLOAT32 | FLOAT64  (+ UINT32, INT64, BFLOAT16 here)
//   [channels] a number (1..N) or a format name (RGB, BGR, RGBA, BGRA, RG, UV, YUV, NV12, YUY2)

export type ElementType =
  | 'UINT8' | 'INT8' | 'UINT16' | 'INT16' | 'UINT32' | 'INT32' | 'INT64'
  | 'FLOAT16' | 'BFLOAT16' | 'FLOAT32' | 'FLOAT64';

export const ELEMENT_TYPES: readonly ElementType[] = [
  'UINT8', 'INT8', 'UINT16', 'INT16', 'UINT32', 'INT32', 'INT64', 'FLOAT16', 'BFLOAT16', 'FLOAT32', 'FLOAT64',
];

export const ELEMENT_SIZE: Record<ElementType, number> = {
  UINT8: 1, INT8: 1, UINT16: 2, INT16: 2, UINT32: 4, INT32: 4, INT64: 8, FLOAT16: 2, BFLOAT16: 2, FLOAT32: 4, FLOAT64: 8,
};

export function isFloatType(t: ElementType): boolean {
  return t === 'FLOAT16' || t === 'BFLOAT16' || t === 'FLOAT32' || t === 'FLOAT64';
}

/** Natural display range of a type (what Image Watch shows without auto-contrast). */
export function defaultRange(t: ElementType): [number, number] {
  switch (t) {
    case 'UINT8': return [0, 255];
    case 'INT8': return [-128, 127];
    case 'UINT16': return [0, 65535];
    case 'INT16': return [-32768, 32767];
    case 'UINT32': return [0, 4294967295];
    case 'INT32': return [-2147483648, 2147483647];
    case 'INT64': return [-9223372036854775808, 9223372036854775807];
    default: return [0, 1];
  }
}

/** OpenCV depth codes (CV_8U = 0 ... CV_16F = 7). */
const OPENCV_DEPTHS: ElementType[] = ['UINT8', 'INT8', 'UINT16', 'INT16', 'INT32', 'FLOAT32', 'FLOAT64', 'FLOAT16'];

const ALIASES: Record<string, ElementType> = {
  UINT8: 'UINT8', U8: 'UINT8', UCHAR: 'UINT8', 'UNSIGNED CHAR': 'UINT8', UINT8_T: 'UINT8', BYTE: 'UINT8', CV_8U: 'UINT8',
  INT8: 'INT8', S8: 'INT8', I8: 'INT8', SCHAR: 'INT8', 'SIGNED CHAR': 'INT8', CHAR: 'INT8', INT8_T: 'INT8', CV_8S: 'INT8',
  UINT16: 'UINT16', U16: 'UINT16', USHORT: 'UINT16', 'UNSIGNED SHORT': 'UINT16', 'UNSIGNED SHORT INT': 'UINT16', 'SHORT UNSIGNED INT': 'UINT16', 'SHORT UNSIGNED': 'UINT16', UINT16_T: 'UINT16', CV_16U: 'UINT16',
  INT16: 'INT16', S16: 'INT16', I16: 'INT16', SHORT: 'INT16', 'SHORT INT': 'INT16', 'SIGNED SHORT': 'INT16', INT16_T: 'INT16', CV_16S: 'INT16',
  UINT32: 'UINT32', U32: 'UINT32', UINT: 'UINT32', 'UNSIGNED INT': 'UINT32', UNSIGNED: 'UINT32', UINT32_T: 'UINT32',
  INT32: 'INT32', S32: 'INT32', I32: 'INT32', INT: 'INT32', 'SIGNED INT': 'INT32', SIGNED: 'INT32', INT32_T: 'INT32', CV_32S: 'INT32',
  INT64: 'INT64', S64: 'INT64', I64: 'INT64', 'LONG LONG': 'INT64', 'LONG LONG INT': 'INT64', INT64_T: 'INT64', __INT64: 'INT64',
  FLOAT16: 'FLOAT16', F16: 'FLOAT16', HALF: 'FLOAT16', CV_16F: 'FLOAT16',
  BFLOAT16: 'BFLOAT16', BF16: 'BFLOAT16',
  FLOAT32: 'FLOAT32', F32: 'FLOAT32', FLOAT: 'FLOAT32', CV_32F: 'FLOAT32',
  FLOAT64: 'FLOAT64', F64: 'FLOAT64', DOUBLE: 'FLOAT64', CV_64F: 'FLOAT64',
};

/**
 * Parses an element type from a debugger value / user string.
 * Accepts Image Watch names, C type names, OpenCV names and OpenCV depth numbers.
 * `typeMap` maps raw values (numbers or strings) to type names first, e.g. IplImage depth codes.
 */
export function parseElementType(raw: string, typeMap?: Record<string, string>): ElementType | undefined {
  let s = unquote(raw.trim());
  if (typeMap) {
    const n = parseLeadingNumber(s);
    if (n !== undefined && String(n) in typeMap) s = typeMap[String(n)];
    else if (s in typeMap) s = typeMap[s];
  }
  const up = s.toUpperCase().replace(/\s+/g, ' ');
  if (up in ALIASES) return ALIASES[up];
  // Enum display such as "CV_8U (0)".
  const word = up.match(/^([A-Z_][A-Z0-9_ ]*?)\s*(\(|$)/);
  if (word && word[1] in ALIASES) return ALIASES[word[1]];
  const n = parseLeadingNumber(s);
  if (n !== undefined && Number.isInteger(n) && n >= 0 && n < OPENCV_DEPTHS.length) return OPENCV_DEPTHS[n];
  return undefined;
}

export type ChannelFormat =
  | 'GENERIC' | 'BGR' | 'BGRA' | 'RGB' | 'RGBA' | 'RG' | 'UV' | 'YUV' | 'NV12' | 'YUY2';

export interface ChannelSpec {
  /** Channels per plane as stored in memory (NV12: 1 = luma plane; YUY2: 2). */
  storedChannels: number;
  format: ChannelFormat;
}

const NAMED_FORMATS: Record<string, ChannelSpec> = {
  BGR: { storedChannels: 3, format: 'BGR' },
  BGRA: { storedChannels: 4, format: 'BGRA' },
  RGB: { storedChannels: 3, format: 'RGB' },
  RGBA: { storedChannels: 4, format: 'RGBA' },
  RG: { storedChannels: 2, format: 'RG' },
  UV: { storedChannels: 2, format: 'UV' },
  YUV: { storedChannels: 3, format: 'YUV' },
  NV12: { storedChannels: 1, format: 'NV12' },
  YUY2: { storedChannels: 2, format: 'YUY2' },
  GRAY: { storedChannels: 1, format: 'GENERIC' },
  LUMA: { storedChannels: 1, format: 'GENERIC' },
};

export function parseChannels(raw: string): ChannelSpec | undefined {
  const s = unquote(raw.trim()).toUpperCase();
  if (s in NAMED_FORMATS) return NAMED_FORMATS[s];
  const n = parseLeadingNumber(s);
  if (n === undefined || !Number.isInteger(n) || n < 1 || n > 64) return undefined;
  return { storedChannels: n, format: 'GENERIC' };
}

/** How the packed (interleaved) image's channels are interpreted for display. */
export type DisplayFormat = 'GRAY' | 'BGR' | 'BGRA' | 'RGB' | 'RGBA' | 'RG' | 'YUV' | 'GENERIC';

export function displayFormatFor(format: ChannelFormat, channels: number, generic3: 'BGR' | 'RGB'): DisplayFormat {
  switch (format) {
    case 'BGR': case 'BGRA': case 'RGB': case 'RGBA': case 'RG': case 'YUV': return format;
    case 'UV': return 'RG';
    case 'NV12': case 'YUY2': return 'YUV';
    default:
      if (channels === 1) return 'GRAY';
      if (channels === 2) return 'RG';
      if (channels === 3) return generic3;
      if (channels === 4) return generic3 === 'BGR' ? 'BGRA' : 'RGBA';
      return 'GENERIC';
  }
}

/** Channel labels for the status bar. */
export function channelNames(fmt: DisplayFormat, channels: number): string[] {
  switch (fmt) {
    case 'GRAY': return [''];
    case 'BGR': return ['B', 'G', 'R'];
    case 'BGRA': return ['B', 'G', 'R', 'A'];
    case 'RGB': return ['R', 'G', 'B'];
    case 'RGBA': return ['R', 'G', 'B', 'A'];
    case 'RG': return ['R', 'G'];
    case 'YUV': return ['Y', 'U', 'V'];
    default: return Array.from({ length: channels }, (_, i) => String(i));
  }
}

export function unquote(s: string): string {
  const m = s.match(/^(?:L|u8|u|U)?"(.*)"$/s);
  return m ? m[1] : s;
}

/**
 * Parses the leading number of a debugger value string, e.g. "640", "0x280", "3 '\x3'",
 * "1.500000", "-2", "true", "CV_32F (5)". Returns undefined when there is none.
 */
export function parseLeadingNumber(s: string): number | undefined {
  const t = s.trim();
  if (/^true\b/i.test(t)) return 1;
  if (/^false\b/i.test(t)) return 0;
  const hex = t.match(/^(-?)0x([0-9a-f]+)/i);
  if (hex) {
    const v = Number.parseInt(hex[2], 16);
    return hex[1] ? -v : v;
  }
  const dec = t.match(/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?/i);
  if (dec) return Number(dec[0]);
  const paren = t.match(/^[A-Za-z_][\w:]*\s*\((-?\d+)\)/);
  if (paren) return Number(paren[1]);
  return undefined;
}

/** Parses the first address in a debugger value string ("0x000001f2 {...}", "0x55 \"...\""). */
export function parseAddress(s: string): bigint | undefined {
  const t = s.trim();
  const hex = t.match(/0x[0-9a-f]+/i);
  if (hex) return BigInt(hex[0]);
  const dec = t.match(/^\d+/);
  if (dec) return BigInt(dec[0]);
  return undefined;
}

/** Splits an Image Watch list value ("a, b", "a;b", "a|b") as used by [data], [stride], [range]. */
export function splitList(s: string): string[] {
  return unquote(s.trim()).replace(/^\{|\}$/g, '').split(/[,;|]/).map(x => x.trim()).filter(x => x.length > 0);
}
