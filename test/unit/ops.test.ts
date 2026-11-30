import { test } from 'node:test';
import assert from 'node:assert/strict';
import { applyOp, opMeta, parseOpCall } from '../../src/core/ops';
import { splitTopLevel } from '../../src/core/resolve';
import { evaluateTree, resolveTree } from '../../src/core/tree';
import { DebugBackend } from '../../src/core/resolve';
import { PackedImage } from '../../src/core/image';

const img = (data: number[], w: number, h: number, c: number): PackedImage => ({ width: w, height: h, channels: c, elementType: 'UINT8', data: new Uint8Array(data) });
const meta = (p: PackedImage) => ({ width: p.width, height: p.height, channels: p.channels, elementType: p.elementType, format: 'GRAY' as const });

test('operator parsing', () => {
  assert.deepEqual(parseOpCall('@band(img, 2)', splitTopLevel), { name: 'band', args: ['img', '2'] });
  assert.deepEqual(parseOpCall('@diff(@abs(a), f(b, c))', splitTopLevel), { name: 'diff', args: ['@abs(a)', 'f(b, c)'] });
  assert.equal(parseOpCall('@mem(p, UINT8, 1, 2, 2)', splitTopLevel), undefined);
  assert.equal(parseOpCall('img', splitTopLevel), undefined);
  assert.throws(() => parseOpCall('@nope(x)', splitTopLevel), /unknown operator/);
  assert.throws(() => parseOpCall('@band(x)', splitTopLevel), /usage/);
});

test('operators', () => {
  const a = img([1, 2, 3, 4, 5, 6], 3, 1, 2);
  const band = applyOp('band', [a], [1], opMeta('band', [meta(a)], [1]));
  assert.deepEqual([...band.data], [2, 4, 6]);
  const b = img([1, 1, 1, 1, 9, 9], 3, 1, 2);
  const d = applyOp('diff', [a, b], [], opMeta('diff', [meta(a), meta(b)], []));
  assert.equal(d.elementType, 'FLOAT32');
  assert.deepEqual([...d.data], [0, 1, 2, 3, -4, -3]);
  const g = img([1, 2, 3, 4, 5, 6], 3, 2, 1);
  assert.deepEqual([...applyOp('fliph', [g], [], meta(g)).data], [3, 2, 1, 6, 5, 4]);
  assert.deepEqual([...applyOp('flipv', [g], [], meta(g)).data], [4, 5, 6, 1, 2, 3]);
  assert.deepEqual([...applyOp('thresh', [g], [3], opMeta('thresh', [meta(g)], [3])).data], [0, 0, 0, 255, 255, 255]);
  assert.deepEqual([...applyOp('clamp', [g], [2, 4], meta(g)).data], [2, 2, 3, 4, 4, 4]);
  const s = applyOp('scale', [g], [0.5], opMeta('scale', [meta(g)], [0.5]));
  assert.deepEqual([...s.data], [0.5, 1, 1.5, 2, 2.5, 3]);
  assert.throws(() => opMeta('band', [meta(a)], [2]), /out of range/);
  assert.throws(() => opMeta('diff', [meta(a), meta(g)], []), /differ/);
});

test('operator trees resolve and evaluate', async () => {
  const be: DebugBackend = {
    async evaluate(e) {
      const t: Record<string, { value: string; type?: string }> = {
        p: { value: '0x1000', type: 'unsigned char *' },
        t: { value: '2' },
      };
      if (!t[e]) throw new Error(e);
      return { ...t[e], variablesReference: 0 };
    },
    async children() { return []; },
  };
  const ctx = { natvis: [], userDescriptors: [], builtins: true };
  const tree = await resolveTree(be, '@thresh(@fliph(@mem(p, UINT8, 1, 3, 1)), t)', ctx, 'BGR');
  assert.equal(tree.kind, 'op');
  assert.equal(tree.meta.elementType, 'UINT8');
  const out = await evaluateTree(tree, async () => ({ packed: img([1, 2, 3], 3, 1, 1), partial: false }));
  assert.deepEqual([...out.packed.data], [255, 0, 0]);
  await assert.rejects(resolveTree(be, '@scale(@mem(p, UINT8, 1, 3, 1), q)', ctx, 'BGR'), /q/);
});
