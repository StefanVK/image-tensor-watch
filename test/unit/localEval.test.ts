import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LocalEvalBackend, parseLocal } from '../../src/core/localEval';
import { ChildVar, DebugBackend, EvalResult } from '../../src/core/resolve';

function backend(): DebugBackend & { remote: string[] } {
  const remote: string[] = [];
  const roots: Record<string, EvalResult> = {
    img: { value: '{...}', type: 'Image', variablesReference: 1 },
    '*(pm)': { value: '{...}', type: 'cv::Mat', variablesReference: 3 },
  };
  const kids: Record<number, ChildVar[]> = {
    1: [
      { name: 'type', value: 'F32 (2)', type: 'PixType', variablesReference: 0 },
      { name: 'width', value: '640', type: 'int', variablesReference: 0 },
      { name: 'flags', value: '1124024333', type: 'int', variablesReference: 0 },
      { name: 'ch', value: "3 '\\x3'", type: 'unsigned char', variablesReference: 0 },
      { name: 'scale', value: '0.5', type: 'float', variablesReference: 0 },
      { name: 'data', value: '0x00000213d5e2a080 "\\x1\\x2"', type: 'unsigned char *', variablesReference: 0 },
      { name: 'lldbData', value: '0', type: 'double *', variablesReference: 9, memoryReference: '0x1F8A47B7D60' },
      { name: 'sub', value: '{...}', type: 'Sub', variablesReference: 2 },
      { name: 'letter', value: "'A'", type: 'char', variablesReference: 0 },
    ],
    2: [{ name: 'h', value: '480', type: 'int', variablesReference: 0 }],
    3: [{ name: 'cols', value: '10', type: 'int', variablesReference: 0 }],
  };
  return {
    remote,
    async evaluate(expr) {
      remote.push(expr);
      if (roots[expr]) return roots[expr];
      throw new Error(`remote ${expr}`);
    },
    async children(ref) { return kids[ref] ?? []; },
  };
}

test('local evaluation of natvis-style expressions', async () => {
  const inner = backend();
  const be = new LocalEvalBackend(inner);
  const v = async (e: string) => (await be.evaluate(e)).value;
  assert.equal(await v('(img).width'), '640');
  assert.equal(await v('(img).width * 3 * sizeof(float)'), '7680');
  assert.equal(await v('(img).flags & 7'), '5');
  assert.equal(await v('(((img).flags >> 3) & 511) + 1'), '2');
  assert.equal(await v('(img).type == PixType::F32'), '1');
  assert.equal(await v('(img).type == PixType::U8'), '0');
  assert.equal(await v('(img).type == 2'), '1');
  assert.equal(await v('(img).ch'), "3 '\\x3'"); // member path: the debugger's own value
  assert.equal(await v('(img).ch + 0'), '3');
  assert.equal(await v('(img).scale * 4'), '2');
  assert.equal(await v('(unsigned long long)((img).data)'), String(0x213d5e2a080));
  assert.equal(await v('(void*)(img).lldbData'), '0x1f8a47b7d60');
  assert.equal(await v('(img).sub.h / 7'), '68');
  assert.equal(await v('(*(pm)).cols - 1'), '9');
  assert.equal(await v('(img).width > 0 && (img).sub.h > 0 ? 1 : 2'), '1');
  assert.equal(await v('-(img).width'), '-640');
  // Roots are evaluated once by the debugger (children are fetched once per object).
  assert.deepEqual(inner.remote.filter(r => r === 'img').length > 0, true);

  // Unsupported constructs go to the debugger.
  await assert.rejects(be.evaluate('(img).step.p[0]'), /remote/);
  await assert.rejects(be.evaluate('(img).letter + 1'), /remote/);
  await assert.rejects(be.evaluate('(img).missing'), /remote/);
  await assert.rejects(be.evaluate('(img).data + 4'), /remote/);
  await assert.rejects(be.evaluate('sizeof(MyType)'), /remote/);
});

test('parser accepts casts and groups', () => {
  assert.equal(parseLocal('(int)(x).a').t, 'cast');
  assert.equal(parseLocal('(x)').t, 'root');
  assert.throws(() => parseLocal('f(x)'));
});
