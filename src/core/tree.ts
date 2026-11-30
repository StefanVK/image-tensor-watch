// A watch expression resolves to a tree: leaves are images in debuggee memory, inner nodes are
// @-operators applied to them.

import { PackedImage, totalByteLength } from './image';
import { applyOp, ImageMeta, opMeta, OPS, parseOpCall } from './ops';
import { displayFormatFor, parseLeadingNumber } from './pixelTypes';
import { DebugBackend, ResolveContext, ResolvedImage, resolveImage, ResolveError, splitTopLevel } from './resolve';

export type ResolvedNode =
  | { kind: 'image'; image: ResolvedImage; meta: ImageMeta }
  | { kind: 'op'; name: string; inputs: ResolvedNode[]; nums: number[]; meta: ImageMeta };

export async function resolveTree(backend: DebugBackend, expr: string, ctx: ResolveContext, generic3: 'BGR' | 'RGB'): Promise<ResolvedNode> {
  let call;
  try {
    call = parseOpCall(expr, splitTopLevel);
  } catch (e) {
    throw new ResolveError(e instanceof Error ? e.message : String(e));
  }
  if (!call) {
    const image = await resolveImage(backend, expr, ctx);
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
      inputs[k] = await resolveTree(backend, a, ctx, generic3);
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

export function leaves(n: ResolvedNode): ResolvedImage[] {
  return n.kind === 'image' ? [n.image] : n.inputs.flatMap(leaves);
}

export function treeBytes(n: ResolvedNode): number {
  return leaves(n).reduce((a, l) => a + totalByteLength(l.info), 0);
}

/** Computes the pixels of a tree, given a function that fetches a leaf. */
export async function evaluateTree(n: ResolvedNode, fetchLeaf: (img: ResolvedImage) => Promise<{ packed: PackedImage; partial: boolean }>): Promise<{ packed: PackedImage; partial: boolean }> {
  if (n.kind === 'image') return fetchLeaf(n.image);
  const inputs = await Promise.all(n.inputs.map(i => evaluateTree(i, fetchLeaf)));
  return { packed: applyOp(n.name, inputs.map(i => i.packed), n.nums, n.meta), partial: inputs.some(i => i.partial) };
}
