import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseChannels, parseElementType, parseLeadingNumber } from '../../src/core/pixelTypes';
import { findNatvisTypes, matchTypePattern, normalizeTypeName, parseNatvis } from '../../src/core/natvis';
import { isTruthy, rewriteExpression, stripFormatSpecifier } from '../../src/core/natvisExpr';
import { halfToFloat, ImageInfo, packImage, planeLayouts, validateImageInfo } from '../../src/core/image';
import { computeStats, formatValue, renderRgba } from '../../src/core/render';
import { DebugBackend, EvalResult, parseAddressList, parseArrayType, resolveImage } from '../../src/core/resolve';

test('element types', () => {
  assert.equal(parseElementType('UINT8'), 'UINT8');
  assert.equal(parseElementType('"FLOAT32"'), 'FLOAT32');
  assert.equal(parseElementType('unsigned char'), 'UINT8');
  assert.equal(parseElementType('5'), 'FLOAT32'); // CV_32F
  assert.equal(parseElementType('CV_16U (2)'), 'UINT16');
  assert.equal(parseElementType('32', { '32': 'FLOAT32' }), 'FLOAT32');
  assert.equal(parseElementType('bogus'), undefined);
});

test('channels', () => {
  assert.deepEqual(parseChannels('3'), { storedChannels: 3, format: 'GENERIC' });
  assert.deepEqual(parseChannels('"RGBA"'), { storedChannels: 4, format: 'RGBA' });
  assert.deepEqual(parseChannels('nv12'), { storedChannels: 1, format: 'NV12' });
  assert.equal(parseChannels('0'), undefined);
});

test('debugger number formats', () => {
  assert.equal(parseLeadingNumber('640'), 640);
  assert.equal(parseLeadingNumber('0x280'), 640);
  assert.equal(parseLeadingNumber("3 '\\x3'"), 3);
  assert.equal(parseLeadingNumber('-1.5000000'), -1.5);
  assert.equal(parseLeadingNumber('true'), 1);
  assert.deepEqual(parseAddressList('0x000001f2a0b0c0d0 "\\x1,\\x2"'), [0x1f2a0b0c0d0n]);
  assert.deepEqual(parseAddressList('0x10, 0x20'), [0x10n, 0x20n]);
  assert.deepEqual(parseAddressList('0x00007ff6 {1, 2, 3}'), [0x7ff6n]);
});

test('type name normalization and patterns', () => {
  assert.equal(normalizeTypeName('const cv::Mat_<unsigned char > &'), 'cv::Mat_<unsigned char>');
  assert.equal(normalizeTypeName('class MyImage<float,3> *'), 'MyImage<float,3>*');
  assert.deepEqual(matchTypePattern('cv::Mat_<*>', 'cv::Mat_<float>'), ['float']);
  assert.deepEqual(matchTypePattern('Img<*,*>', 'Img<unsigned short, 4>'), ['unsigned short', '4']);
  assert.deepEqual(matchTypePattern('Img<*>', 'Img<float,4>'), ['float', '4']);
  assert.deepEqual(matchTypePattern('Outer<*>::Inner', 'Outer<Foo<int>>::Inner'), ['Foo<int>']);
  assert.equal(matchTypePattern('cv::Mat', 'cv::Mat_<float>'), undefined);
  assert.deepEqual(matchTypePattern('cv::Mat', 'cv::Mat'), []);
});

test('natvis expression rewriting', () => {
  assert.equal(rewriteExpression('cols', 'img'), '(img).cols');
  assert.equal(rewriteExpression('step.p[0]', 'img'), '(img).step.p[0]');
  assert.equal(rewriteExpression('((int*)(this))[1]', 'img'), '((int*)((&(img))))[1]');
  assert.equal(rewriteExpression('(void*)(((int*)(this))[4])', 'x'), '(void*)(((int*)((&(x))))[4])');
  assert.equal(rewriteExpression('((flags & 0xFF8) >> 3) + 1', 'm'), '(((m).flags & 0xFF8) >> 3) + 1');
  assert.equal(rewriteExpression('(unsigned char*)data', 'm'), '(unsigned char*)(m).data');
  assert.equal(rewriteExpression('(cv::Vec3b*)data', 'm'), '(cv::Vec3b*)(m).data');
  assert.equal(rewriteExpression('sizeof(void*) * w', 'm'), 'sizeof(void*) * (m).w');
  assert.equal(rewriteExpression('static_cast<int>(m_w)', 'o'), 'static_cast<int>((o).m_w)');
  assert.equal(rewriteExpression('m_p->m_width', 'o'), '(o).m_p->m_width');
  assert.equal(rewriteExpression('Ns::kWidth + w', 'o'), 'Ns::kWidth + (o).w');
  assert.equal(rewriteExpression('(width) * 3', 'o'), '((o).width) * 3');
  assert.equal(rewriteExpression('sizeof($T1) * w', 'o', { templateArgs: ['float'] }), 'sizeof(float) * (o).w');
  assert.equal(rewriteExpression('w * sizeof(float)', 'o'), '(o).w * sizeof(float)');
  assert.equal(rewriteExpression('data,x', 'o'), '(o).data');
  assert.equal(rewriteExpression('size()', 'o'), '(o).size()');
  assert.equal(rewriteExpression('w > 0 && h > 0', 'o'), '(o).w > 0 && (o).h > 0');
  assert.equal(stripFormatSpecifier('f(a, b)'), 'f(a, b)');
  assert.ok(isTruthy('true') && isTruthy('1') && isTruthy('0x10') && !isTruthy('0') && !isTruthy('false'));
});

const NATVIS = `<?xml version="1.0" encoding="utf-8"?>
<AutoVisualizer xmlns="http://schemas.microsoft.com/vstudio/debugger/natvis/2010">
  <UIVisualizer ServiceId="{A452AFEA-3DF6-46BB-9177-C0B08F318025}" Id="1" MenuName="Add to Image Watch"/>
  <Type Name="MyImage&lt;*&gt;">
    <UIVisualizer ServiceId="{A452AFEA-3DF6-46BB-9177-C0B08F318025}" Id="1" />
  </Type>
  <Type Name="MyImage&lt;*&gt;">
    <Expand>
      <Synthetic Name="[type]" Condition="kind == 0"><DisplayString>UINT8</DisplayString></Synthetic>
      <Synthetic Name="[type]" Condition="kind == 1"><DisplayString>FLOAT32</DisplayString></Synthetic>
      <Item Name="[channels]">nch</Item>
      <Item Name="[width]">w</Item>
      <Item Name="[height]">h</Item>
      <Item Name="[data]">(void*)pixels</Item>
      <Item Name="[stride]">w * nch * sizeof($T1)</Item>
      <Item Name="other">42</Item>
    </Expand>
  </Type>
</AutoVisualizer>`;

test('natvis parsing', () => {
  const defs = parseNatvis(NATVIS, 'x.natvis');
  assert.equal(defs.length, 2);
  assert.ok(defs[0].isImageWatchType);
  assert.equal(defs[1].items.length, 7);
  assert.equal(defs[1].items[0].condition, 'kind == 0');
  const m = findNatvisTypes(defs, 'MyImage<float>');
  assert.equal(m.length, 2);
  assert.deepEqual(m[0].templateArgs, ['float']);
});

/** Fake debugger: evaluates rewritten expressions against a table. */
function fakeBackend(table: Record<string, string | EvalResult>, children: Record<number, { name: string; value: string }[]> = {}): DebugBackend & { log: string[] } {
  const log: string[] = [];
  return {
    log,
    async evaluate(expr) {
      log.push(expr);
      const v = table[expr];
      if (v === undefined) throw new Error(`cannot evaluate ${expr}`);
      return typeof v === 'string' ? { value: v, variablesReference: 0 } : v;
    },
    async children(ref) {
      return (children[ref] ?? []).map(c => ({ ...c, variablesReference: 0 }));
    },
  };
}

test('resolve via extension-side natvis', async () => {
  const be = fakeBackend({
    img: { value: '{...}', type: 'MyImage<float>', variablesReference: 0 },
    '(img).kind == 0': 'false',
    '(img).kind == 1': 'true',
    '(img).nch': '3',
    '(img).w': '640',
    '(img).h': '480',
    '(void*)(img).pixels': '0x0000020000001000',
    '(img).w * (img).nch * sizeof(float)': '7680',
  });
  const r = await resolveImage(be, 'img', { natvis: parseNatvis(NATVIS), userDescriptors: [], builtins: true });
  assert.equal(r.source, 'natvis-extension');
  assert.equal(r.info.elementType, 'FLOAT32');
  assert.equal(r.info.width, 640);
  assert.deepEqual(r.info.stride, [7680]);
  assert.deepEqual(r.info.data, [0x20000001000n]);
});

test('resolve via debugger-applied natvis children', async () => {
  const be = fakeBackend(
    { img: { value: '{FLOAT32, 4 x 2}', type: 'Foo', variablesReference: 7 } },
    { 7: [
      { name: '[type]', value: 'UINT16' }, { name: '[channels]', value: '1' }, { name: '[width]', value: '4' },
      { name: '[height]', value: '2' }, { name: '[data]', value: '0x1000 "\\x1"' }, { name: '[stride]', value: '16' },
    ] },
  );
  const r = await resolveImage(be, 'img', { natvis: [], userDescriptors: [], builtins: true });
  assert.equal(r.source, 'natvis-debugger');
  assert.equal(r.info.elementType, 'UINT16');
  assert.deepEqual(r.info.stride, [16]);
});

test('resolve cv::Mat builtin and pointer dereference', async () => {
  const m = '(*(pm))';
  const be = fakeBackend({
    pm: { value: '0x1234', type: 'cv::Mat *', variablesReference: 1 },
    '*(pm)': { value: '{...}', type: 'cv::Mat', variablesReference: 0 },
    [`${m}.dims <= 2`]: 'true',
    [`${m}.flags & 7`]: '0',
    [`((${m}.flags >> 3) & 511) + 1`]: '3',
    [`${m}.cols`]: '10',
    [`${m}.rows`]: '5',
    [`${m}.step.p[0]`]: '32',
    [`${m}.data`]: '0x00000000deadbe00 ""',
  });
  const r = await resolveImage(be, 'pm', { natvis: [], userDescriptors: [], builtins: true });
  assert.equal(r.source, 'builtin');
  assert.equal(r.info.channels.storedChannels, 3);
  assert.deepEqual(r.info.stride, [32]);
});

test('resolve @mem and arrays', async () => {
  const be = fakeBackend({
    'buf': { value: '0x5000', type: 'float *', variablesReference: 0 },
    'w': '8',
    arr: { value: '{...}', type: 'unsigned short [4][6]', variablesReference: 0 },
    '&(arr)': '0x0000000000006000',
  });
  const r = await resolveImage(be, '@mem(buf, FLOAT32, 1, w, 4)', { natvis: [], userDescriptors: [], builtins: true });
  assert.equal(r.info.width, 8);
  assert.deepEqual(r.info.stride, [32]);
  const a = await resolveImage(be, 'arr', { natvis: [], userDescriptors: [], builtins: true });
  assert.equal(a.source, 'array');
  assert.equal(a.info.width, 6);
  assert.equal(a.info.height, 4);
  assert.deepEqual(parseArrayType('float[2][3][3]'), { elementType: 'FLOAT32', width: 3, height: 2, channels: 3 });
});

test('resolve user descriptor with literals', async () => {
  const be = fakeBackend({
    v: { value: '{}', type: 'Pix<double>', variablesReference: 0 },
    '(v).n': '2', '(v).p': '0x7000',
  });
  const r = await resolveImage(be, 'v', {
    natvis: [], builtins: false,
    userDescriptors: [{ name: 'Pix<*>', type: '$T1', channels: 'RGB', width: 'n', height: 'n', data: 'p' }],
  });
  assert.equal(r.info.elementType, 'FLOAT64');
  assert.equal(r.info.channels.format, 'RGB');
  assert.deepEqual(r.info.stride, [2 * 3 * 8]);
  assert.deepEqual(be.log, ['v', 'v', '(v).n', '(v).n', '(unsigned long long)((v).p)', '(v).p']);
});

test('not an image', async () => {
  const be = fakeBackend({ x: { value: '3', type: 'int', variablesReference: 0 } });
  await assert.rejects(resolveImage(be, 'x', { natvis: [], userDescriptors: [], builtins: true }), /not a known image type/);
});

test('packing: stride, planes, NV12, float16', () => {
  const info: ImageInfo = { width: 2, height: 2, elementType: 'UINT8', channels: { storedChannels: 1, format: 'GENERIC' }, planes: 1, data: [0x100n], stride: [4] };
  assert.equal(validateImageInfo(info), undefined);
  const p = packImage(info, [new Uint8Array([1, 2, 0, 0, 3, 4])]);
  assert.deepEqual([...p.data], [1, 2, 3, 4]);

  const planar: ImageInfo = { ...info, planes: 2, stride: [2] };
  const lay = planeLayouts(planar);
  assert.equal(lay[1].address, 0x104n);
  const pp = packImage(planar, [new Uint8Array([1, 2, 3, 4]), new Uint8Array([5, 6, 7, 8])]);
  assert.deepEqual([...pp.data], [1, 5, 2, 6, 3, 7, 4, 8]);

  const nv12: ImageInfo = { ...info, channels: { storedChannels: 1, format: 'NV12' }, stride: [2] };
  const nl = planeLayouts(nv12);
  assert.equal(nl.length, 2);
  const np = packImage(nv12, [new Uint8Array([10, 20, 30, 40]), new Uint8Array([100, 200])]);
  assert.deepEqual([...np.data], [10, 100, 200, 20, 100, 200, 30, 100, 200, 40, 100, 200]);

  assert.equal(halfToFloat(0x3c00), 1);
  assert.equal(halfToFloat(0xc000), -2);
  const f16: ImageInfo = { ...info, elementType: 'FLOAT16', width: 1, height: 1, stride: [2] };
  assert.deepEqual([...packImage(f16, [new Uint8Array([0x00, 0x3c])]).data], [1]);

  assert.match(validateImageInfo({ ...info, stride: [1] }) ?? '', /stride/);
  assert.match(validateImageInfo({ ...info, data: [0n] }) ?? '', /null/);
});

test('rendering and formatting', () => {
  const img = { width: 2, height: 1, channels: 3, elementType: 'UINT8' as const, data: new Uint8Array([255, 0, 0, 0, 0, 255]) };
  const stats = computeStats(img);
  assert.equal(stats[0].max, 255);
  const rgba = renderRgba(img, [0, 255], { rangeMode: 'type', channel: -1, colormap: 'gray', format: 'BGR' });
  assert.deepEqual([...rgba], [0, 0, 255, 255, 255, 0, 0, 255]); // BGR: first pixel is blue
  const f = { width: 2, height: 1, channels: 1, elementType: 'FLOAT32' as const, data: new Float32Array([0.5, NaN]) };
  const g = renderRgba(f, [0, 1], { rangeMode: 'type', channel: -1, colormap: 'gray', format: 'GRAY' });
  assert.deepEqual([...g], [128, 128, 128, 255, 255, 0, 255, 255]);
  assert.equal(formatValue(0.123456, true), '0.1235');
  assert.equal(formatValue(1.5e-7, true), '1.5e-7');
  assert.equal(formatValue(3, false), '3');
});
