// Resolves a watch expression to an ImageInfo using the debugger (through an abstract backend).
//
// Order:
//   1. @mem(address, type, channels, width, height, stride)        raw memory, Image Watch syntax
//   2. user JSON descriptors (settings / .vscode/imagewatch.json)
//   3. natvis applied by the debugger itself (children named [width], [data], ...; cppvsdbg, cppdbg)
//   4. natvis interpreted by this extension (for debuggers without natvis: CodeLLDB, lldb-dap)
//   5. built-in descriptors (cv::Mat, cv::Mat_<T>, cv::Matx, IplImage)
//   6. 2-D / 3-D C arrays: T[H][W], T[H][W][C]

import { BUILTIN_DESCRIPTORS, descriptorNames, TypeDescriptor } from './descriptors';
import { ImageInfo, validateImageInfo } from './image';
import { findNatvisTypes, ImageItemName, matchTypePattern, NatvisTypeDef, normalizeTypeName, pointeeType } from './natvis';
import { expandDisplayString, isTruthy, rewriteExpression } from './natvisExpr';
import {
  ChannelSpec, ELEMENT_SIZE, ElementType, parseAddress, parseChannels, parseElementType, parseLeadingNumber, unquote,
} from './pixelTypes';
import { TensorInfo, validateTensorInfo } from './tensor';
import { isTorchTensorType, resolveTorchTensor } from './torch';
import { metaExpr, NotATensor, parseMeta, pythonTensorInfo } from './python';

export interface EvalResult {
  value: string;
  type?: string;
  variablesReference: number;
  memoryReference?: string;
}

export interface ChildVar {
  name: string;
  value: string;
  type?: string;
  evaluateName?: string;
  variablesReference: number;
  memoryReference?: string;
}

export interface DebugBackend {
  /** Evaluates an expression in the current frame; throws with the debugger's message on failure. */
  evaluate(expr: string): Promise<EvalResult>;
  children(variablesReference: number): Promise<ChildVar[]>;
  /** Reads debuggee memory (optional; used for small metadata such as > 5-d tensor sizes). */
  readMemory?(address: bigint, length: number): Promise<Uint8Array>;
  /** Data kept for the whole debug session (e.g. learned struct layouts). */
  readonly sessionCache?: Map<string, unknown>;
  /** The evaluate result's memoryReference is the address of the value (pointee for pointers): CodeLLDB. */
  readonly memoryReferenceIsAddress?: boolean;
}

export interface ResolveContext {
  natvis: readonly NatvisTypeDef[];
  userDescriptors: readonly TypeDescriptor[];
  /** Use built-in descriptors (cv::Mat, ...). */
  builtins: boolean;
  /** Python debug session (debugpy): only torch tensors, read through evaluate. */
  python?: boolean;
}

export type ImageSource = 'mem' | 'descriptor' | 'natvis-debugger' | 'natvis-extension' | 'builtin' | 'array';

export interface ResolvedImage {
  info: ImageInfo;
  typeName: string;
  source: ImageSource;
  /** The expression actually used (after pointer dereference). */
  expr: string;
}

export class ResolveError extends Error {
  constructor(message: string, readonly notAnImage = false) { super(message); }
}

export interface ResolvedTensor {
  tensor: TensorInfo;
  typeName: string;
  source: 'libtorch' | 'python';
  expr: string;
}

export type ResolvedLeaf = { kind: 'image'; image: ResolvedImage } | { kind: 'tensor'; tensor: ResolvedTensor };

/** Resolves a watch expression (no @-operators) to an image or an N-d tensor. */
export async function resolveLeaf(backend: DebugBackend, expression: string, ctx: ResolveContext): Promise<ResolvedLeaf> {
  const expr = expression.trim();
  if (ctx.python) {
    // Python (debugpy): torch tensors only.
    let tensor: TensorInfo;
    try {
      const r = await backend.evaluate(metaExpr(expr));
      tensor = pythonTensorInfo(expr, parseMeta(r.value));
    } catch (e) {
      throw new ResolveError(e instanceof Error ? e.message : String(e), e instanceof NotATensor);
    }
    const err = validateTensorInfo(tensor);
    if (err) throw new ResolveError(err);
    return { kind: 'tensor', tensor: { tensor, typeName: 'torch.Tensor', source: 'python', expr } };
  }
  if (ctx.builtins && !parseMemSyntax(expr)) {
    let typeName = '';
    let memRef: string | undefined;
    try {
      const r = await backend.evaluate(expr);
      typeName = normalizeTypeName(r.type ?? '');
      // For references the memoryReference is not reliably the referent's address.
      memRef = /&\s*$/.test(r.type ?? '') ? undefined : r.memoryReference;
    } catch { /* resolveImage reports it */ }
    const pointee = pointeeType(typeName);
    const tensorType = isTorchTensorType(typeName) ? typeName : pointee && isTorchTensorType(pointee) ? pointee : undefined;
    // User descriptors and natvis image types for the same type take precedence over the built-in.
    const userType = !!tensorType && (ctx.userDescriptors.some(d => matchDescriptor(d, tensorType))
      || findNatvisTypes(ctx.natvis, tensorType).some(m => m.def.isImageWatchType || m.def.items.some(i => i.name === '[width]')));
    if (tensorType && !userType) {
      const obj = tensorType === typeName ? expr : `*(${expr})`;
      const addr = backend.memoryReferenceIsAddress && memRef ? parseAddress(memRef) : undefined;
      let tensor: TensorInfo;
      try {
        tensor = await resolveTorchTensor(backend, obj, backend.readMemory?.bind(backend), addr || undefined);
      } catch (e) {
        throw new ResolveError(e instanceof Error ? e.message : String(e));
      }
      const err = validateTensorInfo(tensor);
      if (err) throw new ResolveError(err);
      return { kind: 'tensor', tensor: { tensor, typeName: tensorType, source: 'libtorch', expr: obj } };
    }
  }
  return { kind: 'image', image: await resolveImage(backend, expr, ctx) };
}

export async function resolveImage(backend: DebugBackend, expression: string, ctx: ResolveContext): Promise<ResolvedImage> {
  const expr = expression.trim();
  const mem = parseMemSyntax(expr);
  if (mem) return { info: await resolveMem(backend, mem), typeName: '@mem', source: 'mem', expr };

  let r = await backend.evaluate(expr);
  let obj = expr;
  let typeName = normalizeTypeName(r.type ?? '');

  // Pointer to an image type: dereference.
  const pointee = pointeeType(typeName);
  if (pointee && isKnownImageType(pointee, ctx)) {
    obj = `*(${expr})`;
    r = await backend.evaluate(obj);
    typeName = normalizeTypeName(r.type ?? pointee);
  }

  const errors: string[] = [];
  const attempt = async (fn: () => Promise<ImageInfo | undefined>): Promise<ImageInfo | undefined> => {
    try {
      return await fn();
    } catch (e) {
      errors.push(e instanceof Error ? e.message : String(e));
      return undefined;
    }
  };

  // 2. user descriptors
  for (const d of ctx.userDescriptors) {
    const targs = matchDescriptor(d, typeName);
    if (!targs) continue;
    const info = await attempt(() => evalDescriptor(backend, d, obj, targs));
    if (info) return done(info, 'descriptor');
  }

  // 3. natvis applied by the debugger
  if (r.variablesReference > 0) {
    const info = await attempt(async () => {
      const kids = await backend.children(r.variablesReference);
      const map = new Map<string, string>();
      for (const k of kids) if (!map.has(k.name)) map.set(k.name, k.value);
      if (!map.has('[width]') || !map.has('[data]')) return undefined;
      return buildInfo(name => Promise.resolve(map.get(name)), undefined);
    });
    if (info) return done(info, 'natvis-debugger');
  }

  // 4. natvis interpreted here
  const matches = findNatvisTypes(ctx.natvis, typeName);
  if (matches.length) {
    const info = await attempt(() => evalNatvis(backend, matches.map(m => m.def), obj, matches[0].templateArgs));
    if (info) return done(info, 'natvis-extension');
  }

  // 5. built-ins
  if (ctx.builtins) {
    for (const d of BUILTIN_DESCRIPTORS) {
      const targs = matchDescriptor(d, typeName);
      if (!targs) continue;
      const info = await attempt(() => evalDescriptor(backend, d, obj, targs));
      if (info) return done(info, 'builtin');
    }
  }

  // 6. C arrays
  const arr = parseArrayType(typeName);
  if (arr) {
    const info = await attempt(async () => {
      const addr = await evalAddress(backend, `&(${obj})`);
      const esz = ELEMENT_SIZE[arr.elementType];
      return {
        width: arr.width, height: arr.height, elementType: arr.elementType,
        channels: { storedChannels: arr.channels, format: 'GENERIC' }, planes: 1,
        data: [addr], stride: [arr.width * arr.channels * esz],
      };
    });
    if (info) return done(info, 'array');
  }

  if (errors.length) throw new ResolveError(errors[0]);
  throw new ResolveError(`'${typeName || r.value}' is not a known image type`, true);

  function done(info: ImageInfo, source: ImageSource): ResolvedImage {
    const err = validateImageInfo(info);
    if (err) throw new ResolveError(err);
    return { info, typeName, source, expr: obj };
  }
}

export function isKnownImageType(typeName: string, ctx: ResolveContext): boolean {
  const t = normalizeTypeName(typeName);
  if (!t) return false;
  if (ctx.userDescriptors.some(d => matchDescriptor(d, t))) return true;
  if (findNatvisTypes(ctx.natvis, t).some(m => m.def.isImageWatchType || m.def.items.some(i => i.name === '[width]'))) return true;
  if (ctx.builtins && BUILTIN_DESCRIPTORS.some(d => matchDescriptor(d, t))) return true;
  if (ctx.builtins && isTorchTensorType(t)) return true;
  return !!parseArrayType(t);
}

function matchDescriptor(d: TypeDescriptor, typeName: string): string[] | undefined {
  for (const n of descriptorNames(d)) {
    const m = matchTypePattern(n, typeName);
    if (m) return m;
  }
  return undefined;
}

// ---------------------------------------------------------------------------------------------

type Getter = (name: ImageItemName) => Promise<string | undefined>;

/** Builds ImageInfo from item values (strings as the debugger displays them). */
async function buildInfo(get: Getter, typeMap: Record<string, string> | undefined, defaults: { type?: ElementType; channels?: ChannelSpec } = {}): Promise<ImageInfo | undefined> {
  const typeStr = await get('[type]');
  const elementType = typeStr !== undefined ? parseElementType(typeStr, typeMap) : (defaults.type ?? 'UINT8');
  if (!elementType) throw new ResolveError(`invalid [type] '${typeStr}'`);

  const chStr = await get('[channels]');
  const channels = chStr !== undefined ? parseChannels(chStr) : (defaults.channels ?? { storedChannels: 1, format: 'GENERIC' });
  if (!channels) throw new ResolveError(`invalid [channels] '${chStr}'`);

  const width = num(await get('[width]'), '[width]');
  const height = num(await get('[height]'), '[height]');
  const planesStr = await get('[planes]');
  const planes = planesStr !== undefined ? num(planesStr, '[planes]') : 1;

  const dataStr = await get('[data]');
  if (dataStr === undefined) throw new ResolveError('missing [data]');
  const data = parseAddressList(dataStr);
  if (!data.length) throw new ResolveError(`invalid [data] '${dataStr}'`);

  const strideStr = await get('[stride]');
  const esz = ELEMENT_SIZE[elementType];
  const stride = strideStr !== undefined
    ? parseNumberList(strideStr)
    : [width * channels.storedChannels * esz];
  if (!stride.length || stride.some(s => !Number.isFinite(s))) throw new ResolveError(`invalid [stride] '${strideStr}'`);

  let range: [number, number] | undefined;
  const rangeStr = await get('[range]');
  if (rangeStr !== undefined) {
    const r = parseNumberList(rangeStr);
    if (r.length === 2 && r.every(Number.isFinite) && r[0] < r[1]) range = [r[0], r[1]];
  }
  return { width, height, elementType, channels, planes, data, stride, range };
}

function num(s: string | undefined, what: string): number {
  if (s === undefined) throw new ResolveError(`missing ${what}`);
  const n = parseLeadingNumber(unquote(s));
  if (n === undefined || !Number.isFinite(n)) throw new ResolveError(`invalid ${what} '${s}'`);
  return n;
}

/** Parses "0x1234", "0x1234 \"...\"", "0x1, 0x2", "4096;8192" into addresses, ignoring quoted text. */
export function parseAddressList(s: string): bigint[] {
  const noStrings = s.replace(/"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'/g, ' ').replace(/\{[^}]*\}/g, ' ');
  const parts = noStrings.split(/[,;|]/).map(p => p.trim()).filter(Boolean);
  const out: bigint[] = [];
  for (const p of parts) {
    const a = parseAddress(p);
    if (a === undefined) break;
    out.push(a);
  }
  return out;
}

function parseNumberList(s: string): number[] {
  return unquote(s.trim()).split(/[,;|]/).map(p => p.trim()).filter(Boolean).map(p => parseLeadingNumber(p) ?? NaN);
}

// ---------------------------------------------------------------------------------------------
// JSON descriptors

const ITEM_FIELDS: Record<ImageItemName, keyof TypeDescriptor> = {
  '[type]': 'type', '[channels]': 'channels', '[width]': 'width', '[height]': 'height',
  '[planes]': 'planes', '[data]': 'data', '[stride]': 'stride', '[range]': 'range',
};

async function evalDescriptor(backend: DebugBackend, d: TypeDescriptor, obj: string, targs: string[]): Promise<ImageInfo | undefined> {
  const subst = (s: string) => s.replace(/\$T(\d+)/g, (m, k) => targs[Number(k) - 1] ?? m);
  const ropts = { templateArgs: targs, members: await memberNames(backend, obj) };
  const evalExpr = async (src: string) => (await backend.evaluate(rewriteExpression(src, obj, ropts))).value;
  const evalPtr = (src: string) => evalPointer(backend, rewriteExpression(src, obj, ropts));

  if (d.condition !== undefined && !isTruthy(await evalExpr(String(d.condition)))) return undefined;

  const get: Getter = async name => {
    const field = ITEM_FIELDS[name];
    const raw = d[field];
    if (raw === undefined) return undefined;
    const src = subst(String(raw)).trim();
    // Literals need no evaluation.
    if (name === '[type]' && /^[A-Za-z_][\w ]*$/.test(src) && parseElementType(src)) return src;
    if (name === '[channels]' && /^[A-Za-z0-9]+$/.test(src) && parseChannels(src)) return src;
    if (/^-?(0x[0-9a-f]+|\d+(\.\d*)?)$/i.test(src)) return src;
    if ((name === '[data]' || name === '[stride]' || name === '[range]') && /[;|]/.test(src)) {
      const parts = await Promise.all(src.split(/[;|]/).map(p => (name === '[data]' ? evalPtr : evalExpr)(p.trim())));
      return parts.join(';');
    }
    return name === '[data]' ? evalPtr(src) : evalExpr(src);
  };
  const info = await buildInfo(get, d.typeMap);
  if (info && d.stride !== undefined && d.strideUnit && d.strideUnit !== 'bytes') {
    const esz = ELEMENT_SIZE[info.elementType];
    const mul = d.strideUnit === 'elements' ? esz : esz * info.channels.storedChannels;
    info.stride = info.stride.map(s => s * mul);
  }
  return info;
}

/**
 * Names of the object's data members (including base classes and members behind a debugger's
 * natvis [Raw View]), or undefined when the debugger does not list them.
 */
export async function memberNames(backend: DebugBackend, obj: string): Promise<Set<string> | undefined> {
  try {
    const r = await backend.evaluate(obj);
    if (!r.variablesReference) return undefined;
    const names = new Set<string>();
    const visit = async (ref: number, depth: number) => {
      for (const k of await backend.children(ref)) {
        const isBase = !!k.type && normalizeTypeName(k.type) === normalizeTypeName(k.name);
        if ((k.name === '[Raw View]' || isBase) && k.variablesReference && depth < 4) await visit(k.variablesReference, depth + 1);
        else if (/^[A-Za-z_]\w*$/.test(k.name)) names.add(k.name);
      }
    };
    await visit(r.variablesReference, 0);
    return names.size ? names : undefined;
  } catch {
    return undefined;
  }
}

// ---------------------------------------------------------------------------------------------
// natvis interpreted by the extension

async function evalNatvis(backend: DebugBackend, defs: NatvisTypeDef[], obj: string, targs: string[]): Promise<ImageInfo | undefined> {
  const opts = { templateArgs: targs, members: await memberNames(backend, obj) };
  const evalValue = async (src: string) => (await backend.evaluate(rewriteExpression(src, obj, opts))).value;
  const cond = async (c: string | undefined) => {
    if (c === undefined) return true;
    try { return isTruthy(await evalValue(c)); } catch { return false; }
  };
  const items = defs.flatMap(d => d.items);
  if (!items.some(i => i.name === '[width]')) return undefined;

  // Evaluate all conditions in parallel, then pick the first applicable item per name.
  const condResults = await Promise.all(items.map(i => cond(i.condition)));
  const chosen = new Map<ImageItemName, (typeof items)[number]>();
  items.forEach((it, k) => { if (condResults[k] && !chosen.has(it.name)) chosen.set(it.name, it); });

  const get: Getter = async name => {
    const it = chosen.get(name);
    if (!it) return undefined;
    if (it.kind === 'item') return name === '[data]' ? evalPointer(backend, rewriteExpression(it.expr ?? '', obj, opts)) : evalValue(it.expr ?? '');
    for (const ds of it.displayStrings ?? []) {
      if (await cond(ds.condition)) return expandDisplayString(ds.text, obj, async e => (await backend.evaluate(e)).value, opts);
    }
    return undefined;
  };
  return buildInfo(get, undefined);
}

// ---------------------------------------------------------------------------------------------
// @mem(address, type, channels, width, height, stride)

export interface MemArgs { address: string; type: string; channels: string; width: string; height: string; stride?: string }

export function parseMemSyntax(expr: string): MemArgs | undefined {
  const m = expr.match(/^@mem\s*\(([\s\S]*)\)\s*$/i);
  if (!m) return undefined;
  const args = splitTopLevel(m[1]);
  if (args.length < 5 || args.length > 6) throw new ResolveError('@mem(address, type, channels, width, height[, stride])');
  const [address, type, channels, width, height, stride] = args;
  return { address, type, channels, width, height, stride };
}

export function splitTopLevel(s: string): string[] {
  const out: string[] = [];
  let depth = 0, cur = '', quote = '';
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (quote) { cur += c; if (c === '\\') { cur += s[++i] ?? ''; } else if (c === quote) quote = ''; continue; }
    if (c === '"' || c === "'") { quote = c; cur += c; continue; }
    if ('([{'.includes(c)) depth++;
    if (')]}'.includes(c)) depth--;
    if (c === ',' && depth === 0) { out.push(cur.trim()); cur = ''; continue; }
    cur += c;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

/**
 * Evaluates a pointer expression to an address string. Debuggers differ in how they display
 * pointers (CodeLLDB shows the pointee, char* shows a string), so cast to an integer first and
 * fall back to the DAP memoryReference / displayed value.
 */
export async function evalPointer(backend: DebugBackend, expr: string): Promise<string> {
  try {
    const c = await backend.evaluate(`(unsigned long long)(${expr})`);
    if (/^\s*(0x[0-9a-f]+|\d+)\b/i.test(c.value)) return c.value.trim();
  } catch { /* fall through */ }
  const r = await backend.evaluate(expr);
  if (r.memoryReference && /[*\[]/.test(r.type ?? '') && parseAddress(r.memoryReference) !== undefined) return r.memoryReference;
  return r.value;
}

async function evalAddress(backend: DebugBackend, expr: string): Promise<bigint> {
  const v = await evalPointer(backend, expr);
  const a = parseAddress(v);
  if (a === undefined) throw new ResolveError(`cannot get an address from '${v}'`);
  return a;
}

async function evalNumber(backend: DebugBackend, expr: string): Promise<number> {
  if (/^\s*-?(0x[0-9a-f]+|\d+)\s*$/i.test(expr)) return Number(expr.trim());
  const r = await backend.evaluate(expr);
  const n = parseLeadingNumber(r.value);
  if (n === undefined) throw new ResolveError(`'${expr}' is not a number: ${r.value}`);
  return n;
}

async function resolveMem(backend: DebugBackend, a: MemArgs): Promise<ImageInfo> {
  const elementType = parseElementType(a.type) ?? parseElementType((await backend.evaluate(a.type)).value);
  if (!elementType) throw new ResolveError(`@mem: unknown type '${a.type}'`);
  const channels = parseChannels(a.channels) ?? parseChannels((await backend.evaluate(a.channels)).value);
  if (!channels) throw new ResolveError(`@mem: invalid channels '${a.channels}'`);
  const [address, width, height] = await Promise.all([
    /^\s*0x[0-9a-f]+\s*$/i.test(a.address) ? Promise.resolve(BigInt(a.address.trim())) : evalAddress(backend, a.address),
    evalNumber(backend, a.width),
    evalNumber(backend, a.height),
  ]);
  const stride = a.stride ? await evalNumber(backend, a.stride) : width * channels.storedChannels * ELEMENT_SIZE[elementType];
  const info: ImageInfo = { width, height, elementType, channels, planes: 1, data: [address], stride: [stride] };
  const err = validateImageInfo(info);
  if (err) throw new ResolveError(err);
  return info;
}

// ---------------------------------------------------------------------------------------------
// C arrays

export function parseArrayType(typeName: string): { elementType: ElementType; width: number; height: number; channels: number } | undefined {
  const m = normalizeTypeName(typeName).match(/^(.+?)\s*\[(\d+)\]\s*\[(\d+)\](?:\s*\[(\d+)\])?$/);
  if (!m) return undefined;
  const elementType = parseElementType(m[1]);
  if (!elementType) return undefined;
  const channels = m[4] ? Number(m[4]) : 1;
  if (channels > 4) return undefined;
  return { elementType, height: Number(m[2]), width: Number(m[3]), channels };
}
