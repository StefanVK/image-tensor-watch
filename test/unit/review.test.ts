// Regression tests for issues found in review.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LocalEvalBackend } from '../../src/core/localEval';
import { rewriteExpression } from '../../src/core/natvisExpr';
import { ChildVar, DebugBackend, EvalResult, resolveImage } from '../../src/core/resolve';
import { ImageInfo, packImage, validateImageInfo } from '../../src/core/image';
import { parseElementType } from '../../src/core/pixelTypes';
import { parseNatvis } from '../../src/core/natvis';

function backend(): DebugBackend & { remote: string[] } {
  const remote: string[] = [];
  const roots: Record<string, EvalResult> = {
    o: { value: '{...}', type: 'Obj', variablesReference: 1 },
    holder: { value: '{...}', type: 'Holder', variablesReference: 2 },
  };
  const kids: Record<number, ChildVar[]> = {
    1: [
      { name: 'u', value: '3', type: 'unsigned int', variablesReference: 0 },
      { name: 'u2', value: '5', type: 'unsigned int', variablesReference: 0 },
      { name: 'neg', value: '-1', type: 'int', variablesReference: 0 },
      { name: 'big', value: '300', type: 'int', variablesReference: 0 },
      { name: 'real', value: '3', type: 'Real', variablesReference: 0 },
      { name: 'fmt', value: 'Gray (0)', type: 'Fmt', variablesReference: 0 },
      { name: 'l', value: '7', type: 'long', variablesReference: 0 },
    ],
    2: [{ name: 'mat', value: '0x1234 {...}', type: 'cv::Mat *', variablesReference: 5, memoryReference: '0x1234' }],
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

test('local evaluation never returns values that differ from C', async () => {
  const be = new LocalEvalBackend(backend());
  const v = async (e: string) => (await be.evaluate(e)).value;
  assert.equal(await v('(unsigned char)(o).big'), '44');
  assert.equal(await v('(bool)(o).big'), '1');
  assert.equal(await v('(int)3000000000'), '-1294967296');
  assert.equal(await v('(unsigned)(o).neg'), '4294967295');
  assert.equal(await v('(o).u2 - (o).u'), '2');
  await assert.rejects(be.evaluate('(o).u - (o).u2 > 0'), /remote/);   // unsigned wrap
  await assert.rejects(be.evaluate('(o).neg < (o).u'), /remote/);      // signed/unsigned comparison
  await assert.rejects(be.evaluate('~(o).u >> 28'), /remote/);
  await assert.rejects(be.evaluate('(o).real / 2'), /remote/);         // typedef: maybe float
  assert.equal(await v('(o).real * 2'), '6');
  await assert.rejects(be.evaluate('(o).l * 2 > 0 ? (long)1 : 0'), /remote/); // long: platform width
  assert.equal(await v('010 + 0b11'), '11');
  await assert.rejects(be.evaluate('1 << 100'), /remote/);
  await assert.rejects(be.evaluate('ns::g_image'), /remote/);
  await assert.rejects(be.evaluate('Consts::kWidth * 2'), /remote/);
  assert.equal(await v('(o).fmt == Fmt::Gray'), '1');
});

test('member path watch keeps the debugger type', async () => {
  const be = new LocalEvalBackend(backend());
  const r = await be.evaluate('holder.mat');
  assert.equal(r.type, 'cv::Mat *');
  assert.equal(r.variablesReference, 5);
});

test('member-aware rewriting leaves non-members alone', () => {
  const members = new Set(['fmt', 'w', 'name', 'data']);
  assert.equal(rewriteExpression('fmt == FORMAT_RGB', 'img', { members }), '(img).fmt == FORMAT_RGB');
  assert.equal(rewriteExpression('w * sizeof(PixelRGB)', 'img', { members }), '(img).w * sizeof(PixelRGB)');
  assert.equal(rewriteExpression('strlen(name)', 'img', { members }), 'strlen((img).name)');
  assert.equal(rewriteExpression('Traits<$T1>::channels', 'img', { members, templateArgs: ['float'] }), 'Traits<float>::channels');
  assert.equal(rewriteExpression('w & 0b101', 'img', { members }), '(img).w & 0b101');
});

test('natvis conditions on global enumerators resolve via member-aware rewriting', async () => {
  const natvis = parseNatvis(`<AutoVisualizer><Type Name="Img"><Expand>
    <Synthetic Name="[channels]" Condition="fmt == FORMAT_RGB"><DisplayString>RGB</DisplayString></Synthetic>
    <Synthetic Name="[channels]"><DisplayString>1</DisplayString></Synthetic>
    <Item Name="[width]">w</Item><Item Name="[height]">w</Item><Item Name="[data]">data</Item></Expand></Type></AutoVisualizer>`);
  const table: Record<string, EvalResult> = {
    img: { value: '{}', type: 'Img', variablesReference: 1 },
    '(img).fmt == FORMAT_RGB': { value: 'true', variablesReference: 0 },
    '(img).w': { value: '4', variablesReference: 0 },
    '(unsigned long long)((img).data)': { value: '4096', variablesReference: 0 },
  };
  const be: DebugBackend = {
    async evaluate(e) { if (table[e]) return table[e]; throw new Error(`cannot evaluate ${e}`); },
    async children() { return [{ name: 'fmt', value: '1', variablesReference: 0 }, { name: 'w', value: '4', variablesReference: 0 }, { name: 'data', value: '0x1000', variablesReference: 0 }]; },
  };
  const r = await resolveImage(be, 'img', { natvis, userDescriptors: [], builtins: false });
  assert.equal(r.info.channels.format, 'RGB');
  assert.deepEqual(r.info.stride, [12]);
});

test('image validation and odd-size NV12 / YUY2', () => {
  const base: ImageInfo = { width: 3, height: 2, elementType: 'UINT8', channels: { storedChannels: 1, format: 'NV12' }, planes: 1, data: [0x100n], stride: [3] };
  assert.equal(validateImageInfo(base), undefined);
  const nv = packImage(base, [new Uint8Array([1, 2, 3, 4, 5, 6]), new Uint8Array([100, 200])]);
  assert.deepEqual([...nv.data.subarray(6, 9)], [3, 100, 200]); // last odd column reuses UV pair 0
  assert.match(validateImageInfo({ ...base, channels: { storedChannels: 1, format: 'GENERIC' }, stride: [16.5] }) ?? '', /invalid stride/);
  const yuy2: ImageInfo = { ...base, channels: { storedChannels: 2, format: 'YUY2' }, height: 1, stride: [6] };
  const y = packImage(yuy2, [new Uint8Array([10, 90, 20, 240, 30, 91])]);
  assert.deepEqual([...y.data], [10, 90, 240, 20, 90, 240, 30, 91, 240]);
  assert.equal(parseElementType('short unsigned int'), 'UINT16');
  assert.equal(parseElementType('short int'), 'INT16');
});
