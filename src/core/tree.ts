// A watch expression resolves to a tree: leaves are images in debuggee memory, inner nodes are
// @-operators applied to them. An N-d tensor is always a whole tree on its own (operators reject it).

import { PackedImage, totalByteLength } from './image';
import { applyOp, ImageMeta, opMeta, OPS, parseOpCall } from './ops';
import { displayFormatFor, parseLeadingNumber } from './pixelTypes';
import { DebugBackend, ResolveContext, ResolvedImage, ResolvedTensor, resolveLeaf, ResolveError, splitTopLevel } from './resolve';
import { defaultChannelsLast, sliceGeometry, tensorCostBytes } from './tensor';

export type ResolvedNode =
  | { kind: 'image'; image: ResolvedImage; meta: ImageMeta }
  | { kind: 'tensor'; tensor: ResolvedTensor; meta: ImageMeta }
  | { kind: 'op'; name: string; inputs: ResolvedNode[]; nums: number[]; meta: ImageMeta };

/** Metadata of a tensor's default 2-D slice (what thumbnails and the list show). */
export function tensorMeta(t: ResolvedTensor): ImageMeta {
  const { shape, elementType } = t.tensor;
  const g = sliceGeometry(shape, defaultChannelsLast(shape));
  return {
    width: g.width, height: g.height, channels: g.channels, elementType,
    // torch images are RGB by convention.
    format: g.channels === 3 ? 'RGB' : g.channels === 4 ? 'RGBA' : g.channels === 1 ? 'GRAY' : 'GENERIC',
  };
}

export async function resolveTree(backend: DebugBackend, expr: string, ctx: ResolveContext, generic3: 'BGR' | 'RGB'): Promise<ResolvedNode> {
  let call;
  try {
    call = parseOpCall(expr, splitTopLevel);
  } catch (e) {
    throw new ResolveError(e instanceof Error ? e.message : String(e));
  }
  if (!call) {
    const leaf = await resolveLeaf(backend, expr, ctx);
    if (leaf.kind === 'tensor') return { kind: 'tensor', tensor: leaf.tensor, meta: tensorMeta(leaf.tensor) };
    const image = leaf.image;
    const fmt = image.info.channels.format;
    const channels = fmt === 'NV12' || fmt === 'YUY2' ? 3 : image.info.channels.storedChannels * image.info.planes;
    return {
      kind: 'image',
      image,
      meta: { width: image.info.width, height: image.info.height, channels, elementType: image.info.elementType, format: displayFormatFor(fmt, channels, generic3) },
    };
  }
  const spec = OPS[call.name];
  const inputs: ResolvedNode[] = [];
  const nums: number[] = [];
  await Promise.all(call.args.map(async (a, k) => {
    if (spec.args[k] === 'image') {
      const n = await resolveTree(backend, a, ctx, generic3);
      if (n.kind === 'tensor') throw new ResolveError(`@${call!.name}: operators do not apply to tensors ('${a}')`);
      inputs[k] = n;
    } else {
      let n = /^\s*-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?\s*$/i.test(a) ? Number(a) : undefined;
      if (n === undefined) n = parseLeadingNumber((await backend.evaluate(a)).value);
      if (n === undefined || !Number.isFinite(n)) throw new ResolveError(`@${call!.name}: '${a}' is not a number`);
      nums[k] = n;
    }
  }));
  const imgs = inputs.filter(Boolean);
  const numArgs = nums.filter((_, k) => spec.args[k] === 'number');
  try {
    return { kind: 'op', name: call.name, inputs: imgs, nums: numArgs, meta: opMeta(call.name, imgs.map(i => i.meta), numArgs) };
  } catch (e) {
    throw new ResolveError(e instanceof Error ? e.message : String(e));
  }
}

/** Image leaves (tensors are not included). */
export function leaves(n: ResolvedNode): ResolvedImage[] {
  return n.kind === 'image' ? [n.image] : n.kind === 'op' ? n.inputs.flatMap(leaves) : [];
}

/** Bytes an item costs to show (read from the debuggee, or produced for broadcast tensors). */
export function treeBytes(n: ResolvedNode): number {
  if (n.kind === 'tensor') return tensorCostBytes(n.tensor.tensor);
  return leaves(n).reduce((a, l) => a + totalByteLength(l.info), 0);
}

/** Computes the pixels of an image tree, given a function that fetches a leaf. */
export async function evaluateTree(n: ResolvedNode, fetchLeaf: (img: ResolvedImage) => Promise<{ packed: PackedImage; partial: boolean }>): Promise<{ packed: PackedImage; partial: boolean }> {
  if (n.kind === 'image') return fetchLeaf(n.image);
  if (n.kind === 'tensor') throw new ResolveError('internal: tensors are not evaluated as image trees');
  const inputs = await Promise.all(n.inputs.map(i => evaluateTree(i, fetchLeaf)));
  return { packed: applyOp(n.name, inputs.map(i => i.packed), n.nums, n.meta), partial: inputs.some(i => i.partial) };
}
