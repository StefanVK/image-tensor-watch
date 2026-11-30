// libtorch (C++) tensors: at::Tensor, at::TensorBase (torch::Tensor is an alias of at::Tensor).
//
// Reads c10::TensorImpl members (libtorch ~1.10 .. 2.x layout): sizes_and_strides_ (size_, inlineStorage_ /
// outOfLineStorage_), numel_, storage_offset_, data_type_.index_ (= c10::ScalarType), and
// storage_.storage_impl_.target_->data_ptr_ (ptr_.data_, device_.type_).
//
// Function calls such as dim() are inlined and cannot be evaluated. at::Tensor itself is opaque to LLDB,
// so the TensorImpl is reached through the tensor's first member (intrusive_ptr<TensorImpl>::target_):
//   walk:   one evaluation of the TensorImpl, then its `variables` children (no compile per member);
//   layout: on debuggers whose memoryReference is the object's address (CodeLLDB), the member offsets are
//           learned from one walk per debug session and later tensors are read with a few readMemory
//           calls (evaluating anything of type at::Tensor costs CodeLLDB up to seconds).

import { normalizeTypeName } from './natvis';
import type { ChildVar, DebugBackend, EvalResult } from './resolve';
import { parseAddress, parseLeadingNumber, unquote } from './pixelTypes';
import { ELEMENT_SIZE } from './pixelTypes';
import { TensorInfo, torchScalarType } from './tensor';

const TENSOR_TYPES = /^(?:at|torch)::(?:Tensor|TensorBase)$/;

/** at::Tensor / at::TensorBase / torch::Tensor (after reference/const stripping by normalizeTypeName). */
export function isTorchTensorType(typeName: string): boolean {
  return TENSOR_TYPES.test(normalizeTypeName(typeName));
}

export class TorchError extends Error {}

export interface TorchReadMemory { (address: bigint, length: number): Promise<Uint8Array> }

type Node = Pick<EvalResult, 'value' | 'type' | 'variablesReference' | 'memoryReference'>;

/** Raw TensorImpl fields, however they were read. */
interface RawFields {
  ndim: number;
  sizes: () => Promise<{ shape: number[]; strides: number[] }>;
  numel: number;
  storageNull: boolean;
  dtypeIndex: () => Promise<number>;
  /** Device name ("CPU", "CUDA", ...) or undefined when it is CPU. */
  nonCpuDevice: () => Promise<string | undefined>;
  data: () => Promise<bigint>;
  storageOffset: () => Promise<number>;
}

/** Validates raw fields (also against garbage from uninitialised locals) and builds the TensorInfo. */
async function finish(f: RawFields): Promise<TensorInfo> {
  if (f.ndim < 0 || f.ndim > 64) throw new TorchError(`not a valid tensor (${f.ndim} dimensions); uninitialised?`);
  const { shape, strides } = await f.sizes();
  if (shape.some(n => n < 0) || strides.some(s => s < 0) || shape.reduce((a, n) => a * n, 1) !== f.numel) {
    throw new TorchError(`not a valid tensor (sizes [${shape.join(', ')}], numel ${f.numel}); uninitialised?`);
  }
  // Empty tensors still have a StorageImpl (with a null data pointer); undefined, sparse and meta ones do not.
  if (f.storageNull) throw new TorchError('tensor has no storage (undefined, sparse or meta tensor)');
  if (f.numel === 0) throw new TorchError(`empty tensor [${shape.join(', ')}]`);
  const st = torchScalarType(await f.dtypeIndex());
  if (!st.type) throw new TorchError(`dtype ${st.name} is not supported`);
  const dev = await f.nonCpuDevice();
  if (dev) throw new TorchError(`tensor is on ${dev}: only CPU memory can be read (watch a .cpu() copy)`);
  const data = await f.data();
  if (data === 0n) throw new TorchError('tensor data pointer is null');
  const offset = await f.storageOffset();
  if (offset < 0) throw new TorchError(`not a valid tensor (storage offset ${offset})`);
  return {
    shape, strides, elementType: st.type, dtype: st.name,
    source: { kind: 'memory', address: data + BigInt(offset * ELEMENT_SIZE[st.type]) },
  };
}

// ---------------------------------------------------------------------------------------------
// Walk through the debugger's variables tree

/** Finds a member among the children, looking through base classes, [Raw View] and unnamed groups. */
async function member(backend: DebugBackend, node: Node, name: string, depth = 0): Promise<ChildVar | undefined> {
  if (!node.variablesReference) return undefined;
  const kids = await backend.children(node.variablesReference);
  const hit = kids.find(k => k.name === name);
  if (hit) return hit;
  if (depth >= 3) return undefined;
  for (const k of kids) {
    const isBase = !!k.type && normalizeTypeName(k.type) === normalizeTypeName(k.name);
    if ((k.name === '[Raw View]' || k.name === '' || isBase) && k.variablesReference) {
      const h = await member(backend, k, name, depth + 1);
      if (h) return h;
    }
  }
  return undefined;
}

async function path(backend: DebugBackend, root: Node, names: string[], what = 'c10::TensorImpl'): Promise<ChildVar> {
  let cur: Node = root;
  for (const n of names) {
    const next = await member(backend, cur, n);
    if (!next) throw new TorchError(`unsupported libtorch layout: no member '${names.slice(0, names.indexOf(n) + 1).join('.')}' in ${what}`);
    cur = next;
  }
  return cur as ChildVar;
}

function int(n: Node, what: string): number {
  const v = parseLeadingNumber(unquote(n.value));
  if (v === undefined || !Number.isSafeInteger(v)) throw new TorchError(`cannot read ${what} ('${n.value}')`);
  return v;
}

/** Reads an int64 array member: a "{1, 2, 3}" value or children [0], [1], ... */
async function int64Array(backend: DebugBackend, n: Node, count: number, what: string): Promise<number[]> {
  const m = n.value.match(/\{([-\d,\s]+)\}/);
  if (m) {
    const vals = m[1].split(',').map(s => Number(s.trim()));
    if (vals.length >= count && vals.every(Number.isSafeInteger)) return vals;
  }
  if (!n.variablesReference) throw new TorchError(`cannot read ${what} ('${n.value}')`);
  const kids = await backend.children(n.variablesReference);
  const out: number[] = [];
  for (let k = 0; k < count; k++) {
    const c = kids.find(x => x.name === `[${k}]`);
    if (!c) throw new TorchError(`cannot read ${what}[${k}]`);
    out.push(int(c, `${what}[${k}]`));
  }
  return out;
}

const mem = (n: Node): bigint | undefined => (n.memoryReference ? parseAddress(n.memoryReference) : undefined);

/** Member offsets learned from a walk; all relative to the TensorImpl / StorageImpl address. */
export interface TorchLayout {
  ndim: number; inline: number; inlineLen: number; numel: number; storageOffset: number; dtype: number; storagePtr: number;
  data: number; device: number;
}

async function walk(backend: DebugBackend, obj: string, readMemory: TorchReadMemory | undefined, learn: boolean): Promise<{ info: TensorInfo; layout?: TorchLayout }> {
  let impl: Node;
  try {
    impl = await backend.evaluate(`*(*(c10::TensorImpl**)&(${obj}))`);
  } catch (e) {
    throw new TorchError(`cannot access the tensor's TensorImpl: ${e instanceof Error ? e.message : e}`);
  }
  if (!impl.variablesReference) throw new TorchError(`cannot access the tensor's TensorImpl ('${impl.value}')`);

  const sas = await path(backend, impl, ['sizes_and_strides_']);
  const sizeNode = await path(backend, sas, ['size_']);
  const ndim = int(sizeNode, 'sizes_and_strides_.size_');
  const inline = await member(backend, sas, 'inlineStorage_');
  if (!inline) throw new TorchError('unsupported libtorch layout: no sizes_and_strides_.inlineStorage_');
  // inlineStorage_ holds MAX_INLINE sizes then MAX_INLINE strides; more dims live in outOfLineStorage_.
  const inlineLen = Number(inline.type?.match(/\[(\d+)\]/)?.[1] ?? 10);
  const numelNode = await path(backend, impl, ['numel_']);
  const storageNode = await path(backend, impl, ['storage_']);
  const storage = await path(backend, storageNode, ['storage_impl_', 'target_']);
  const storageAddr = parseAddress(storage.value) ?? mem(storage);
  const storageNull = !storageAddr || /<null>|NULL/i.test(storage.value);
  let dtypeNode: Node | undefined, offsetNode: Node | undefined, ptrNode: Node | undefined, deviceNode: Node | undefined, dataNode: Node | undefined;

  const info = await finish({
    ndim,
    numel: int(numelNode, 'numel_'),
    storageNull,
    sizes: async () => {
      if (ndim <= inlineLen / 2) {
        const vals = await int64Array(backend, inline, inlineLen, 'inlineStorage_');
        return { shape: vals.slice(0, ndim), strides: vals.slice(inlineLen / 2, inlineLen / 2 + ndim) };
      }
      const ool = await path(backend, sas, ['outOfLineStorage_']);
      return readOutOfLine(parseAddress(ool.value) ?? mem(ool), ndim, readMemory);
    },
    dtypeIndex: async () => int(dtypeNode = await path(backend, impl, ['data_type_', 'index_']), 'data_type_.index_'),
    nonCpuDevice: async () => {
      deviceNode = await path(backend, storage, ['data_ptr_', 'device_'], 'c10::StorageImpl');
      const type = await path(backend, deviceNode, ['type_'], 'c10::Device');
      // cppvsdbg: "CPU (0 '\0')", CodeLLDB: "CPU".
      if (/^(c10::DeviceType::)?CPU\b/.test(type.value.trim())) return undefined;
      return type.value.match(/^(?:c10::DeviceType::)?([A-Za-z_]\w*)/)?.[1] ?? type.value;
    },
    data: async () => {
      ptrNode = await path(backend, storage, ['data_ptr_', 'ptr_'], 'c10::StorageImpl');
      dataNode = await path(backend, ptrNode, ['data_'], 'c10::detail::UniqueVoidPtr');
      const a = parseAddress(dataNode.value) ?? mem(dataNode);
      if (a === undefined) throw new TorchError(`cannot read the data pointer ('${dataNode.value}')`);
      return a;
    },
    storageOffset: async () => int(offsetNode = await path(backend, impl, ['storage_offset_']), 'storage_offset_'),
  });
  if (!learn) return { info };

  // Offsets from memoryReferences (pointer members report their pointee there, so the location of a
  // pointer is taken from its parent, whose first member it is).
  const I = mem(impl), S = storageAddr;
  const at = (n: Node | undefined, base: bigint | undefined) => {
    const a = n && mem(n);
    return a !== undefined && base !== undefined && a >= base && a - base < 4096n ? Number(a - base) : undefined;
  };
  const layout = {
    ndim: at(sizeNode, I), inline: at(inline, I), inlineLen, numel: at(numelNode, I), storageOffset: at(offsetNode, I),
    dtype: at(dtypeNode, I), storagePtr: at(storageNode, I), data: at(ptrNode, S), device: at(deviceNode, S),
  };
  const complete = Object.values(layout).every(v => v !== undefined);
  return { info, layout: complete ? layout as TorchLayout : undefined };
}

async function readOutOfLine(addr: bigint | undefined, ndim: number, readMemory: TorchReadMemory | undefined): Promise<{ shape: number[]; strides: number[] }> {
  if (!addr || !readMemory) throw new TorchError(`cannot read sizes of a ${ndim}-d tensor`);
  const bytes = await readMemory(addr, ndim * 2 * 8);
  const vals = Array.from({ length: ndim * 2 }, (_, k) => i64(bytes, k * 8));
  if (vals.some(v => !Number.isSafeInteger(v))) throw new TorchError('not a valid tensor (sizes out of range)');
  return { shape: vals.slice(0, ndim), strides: vals.slice(ndim) };
}

// ---------------------------------------------------------------------------------------------
// Raw memory with a learned layout

const dv = (b: Uint8Array) => new DataView(b.buffer, b.byteOffset, b.byteLength);
const i64 = (b: Uint8Array, o: number) => Number(dv(b).getBigInt64(o, true));
const u64 = (b: Uint8Array, o: number) => dv(b).getBigUint64(o, true);

const DEVICE_NAMES: Record<number, string> = { 1: 'CUDA', 2: 'MKLDNN', 3: 'OPENGL', 4: 'OPENCL', 5: 'IDEEP', 6: 'HIP', 7: 'FPGA', 9: 'XLA', 10: 'Vulkan', 11: 'Metal', 12: 'XPU', 13: 'MPS', 14: 'Meta', 15: 'HPU', 16: 'VE', 17: 'Lazy', 18: 'IPU', 19: 'MTIA', 20: 'PrivateUse1' };

async function readWithLayout(L: TorchLayout, tensorAddr: bigint, readMemory: TorchReadMemory): Promise<TensorInfo> {
  const impl = u64(await readMemory(tensorAddr, 8), 0);
  if (impl === 0n) throw new TorchError('tensor has no TensorImpl');
  const end = Math.max(L.ndim + 8, L.inline + L.inlineLen * 8, L.numel + 8, L.storageOffset + 8, L.dtype + 2, L.storagePtr + 8);
  const b = await readMemory(impl, end);
  const S = u64(b, L.storagePtr);
  const ndim = Number(u64(b, L.ndim));
  let sb: Uint8Array | undefined;
  const storage = async () => (sb ??= await readMemory(S, Math.max(L.data + 8, L.device + 1)));
  return finish({
    ndim: ndim > 64 ? -1 : ndim,
    numel: i64(b, L.numel),
    storageNull: S === 0n,
    sizes: async () => {
      const max = L.inlineLen / 2;
      if (ndim <= max) {
        const vals = Array.from({ length: L.inlineLen }, (_, k) => i64(b, L.inline + k * 8));
        return { shape: vals.slice(0, ndim), strides: vals.slice(max, max + ndim) };
      }
      return readOutOfLine(u64(b, L.inline), ndim, readMemory);
    },
    dtypeIndex: async () => dv(b).getUint16(L.dtype, true),
    nonCpuDevice: async () => {
      const d = dv(await storage()).getInt8(L.device);
      return d === 0 ? undefined : DEVICE_NAMES[d] ?? `device type ${d}`;
    },
    data: async () => u64(await storage(), L.data),
    storageOffset: async () => i64(b, L.storageOffset),
  });
}

// ---------------------------------------------------------------------------------------------

const LAYOUT_KEY = 'torch.layout';

/**
 * Resolves an at::Tensor / at::TensorBase expression to a TensorInfo. `tensorAddr` is the address of the
 * at::Tensor object when the debugger reports it (enables the layout fast path).
 */
export async function resolveTorchTensor(backend: DebugBackend, obj: string, readMemory: TorchReadMemory | undefined, tensorAddr?: bigint): Promise<TensorInfo> {
  const cache = backend.sessionCache;
  if (tensorAddr !== undefined && readMemory && cache) {
    // One tensor at a time learns the layout; the others wait for it.
    for (let pending; (pending = cache.get(PENDING_KEY) as Promise<unknown> | undefined);) await pending.catch(() => undefined);
    const L = cache.get(LAYOUT_KEY) as TorchLayout | null | undefined;
    if (L) {
      try {
        return await readWithLayout(L, tensorAddr, readMemory);
      } catch {
        // E.g. an address that is not the object's for this kind of expression: the walk decides.
        return (await walk(backend, obj, readMemory, false)).info;
      }
    }
    if (L === undefined) {
      const learn = (async () => {
        const { info, layout } = await walk(backend, obj, readMemory, true);
        let ok = false;
        if (layout) {
          // Use the learned layout only if it reproduces what the walk found.
          try { ok = JSON.stringify(await readWithLayout(layout, tensorAddr, readMemory), big) === JSON.stringify(info, big); } catch { ok = false; }
        }
        if (ok) cache.set(LAYOUT_KEY, layout);
        else {
          // A mismatch may come from this one address; give up after a few tensors.
          const fails = ((cache.get(FAILS_KEY) as number | undefined) ?? 0) + 1;
          cache.set(FAILS_KEY, fails);
          if (!layout || fails >= 3) cache.set(LAYOUT_KEY, null);
        }
        return info;
      })();
      cache.set(PENDING_KEY, learn);
      try { return await learn; } finally { cache.delete(PENDING_KEY); }
    }
  }
  return (await walk(backend, obj, readMemory, false)).info;
}

const PENDING_KEY = 'torch.layout.pending';
const FAILS_KEY = 'torch.layout.fails';

const big = (_k: string, v: unknown) => (typeof v === 'bigint' ? v.toString() : v);
