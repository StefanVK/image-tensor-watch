import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isPythonTensorType, NotATensor, parseMeta, parsePyStr, pythonTensorInfo } from '../../src/core/python';

test('python str repr', () => {
  assert.equal(parsePyStr(`'abc'`), 'abc');
  assert.equal(parsePyStr(`"it's"`), `it's`);
  assert.equal(parsePyStr(`'a\\'b\\\\c\\n'`), `a'b\\c\n`);
  assert.equal(parsePyStr(`'\\x41\\u00e9'`), 'Aé');
  assert.equal(parsePyStr('42'), '42');
});

test('python tensor types', () => {
  for (const t of ['Tensor', 'Parameter', 'torch.Tensor', 'torch.nn.parameter.Parameter']) assert.ok(isPythonTensorType(t), t);
  for (const t of ['ndarray', 'int', 'MyTensor', undefined]) assert.ok(!isPythonTensorType(t), String(t));
});

test('python tensor metadata', () => {
  const m = parseMeta(`'{"torch": true, "type": "torch.Tensor", "shape": [2, 3], "dtype": "torch.bfloat16", "device": "cuda:0", "layout": "torch.strided"}'`);
  const t = pythonTensorInfo('x', m);
  assert.deepEqual(t.shape, [2, 3]);
  assert.deepEqual(t.strides, [3, 1]);
  assert.equal(t.elementType, 'BFLOAT16');
  assert.equal(t.dtype, 'bfloat16');
  assert.deepEqual(t.source, { kind: 'python', expr: 'x' });
  assert.throws(() => pythonTensorInfo('a', { ...m, torch: false, shape: null, type: 'numpy.ndarray' }), (e: unknown) => e instanceof NotATensor && /numpy\.ndarray/.test((e as Error).message));
  assert.throws(() => pythonTensorInfo('c', { ...m, dtype: 'torch.complex64' }), /complex64 is not supported/);
  assert.throws(() => pythonTensorInfo('s', { ...m, layout: 'torch.sparse_coo' }), /sparse_coo/);
  assert.throws(() => pythonTensorInfo('m', { ...m, device: 'meta' }), /meta/);
});
