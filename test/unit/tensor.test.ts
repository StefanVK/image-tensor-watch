import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  contiguousStrides, elementSpan, gatherTensor, numel, pythonDtype, TensorInfo, tensorByteSpan, tensorReadStart,
  torchScalarType, validateTensorInfo,
} from '../../src/core/tensor';

function f32bytes(vals: number[]): Uint8Array {
  return new Uint8Array(new Float32Array(vals).buffer);
}

const mem = (shape: number[], strides: number[], elementType: TensorInfo['elementType'] = 'FLOAT32', address = 0x1000n): TensorInfo =>
  ({ shape, strides, elementType, dtype: '', source: { kind: 'memory', address } });

test('strides and spans', () => {
  assert.deepEqual(contiguousStrides([2, 3, 4]), [12, 4, 1]);
  assert.deepEqual(contiguousStrides([]), []);
  assert.equal(numel([]), 1);
  assert.deepEqual(elementSpan([2, 3], [3, 1]), { min: 0, max: 5 });
  assert.deepEqual(elementSpan([4, 3], [0, 1]), { min: 0, max: 2 });
  assert.deepEqual(elementSpan([3], [-2]), { min: -4, max: 0 });
  assert.equal(elementSpan([0, 3], [3, 1]), undefined);
  assert.equal(tensorByteSpan(mem([2, 3], [3, 1])), 24);
  // A slice with large outer stride reads the whole span.
  assert.equal(tensorByteSpan(mem([2, 2], [100, 1])), (100 + 1 + 1) * 4);
  const neg = mem([3], [-2]);
  assert.equal(tensorReadStart(neg as TensorInfo & { source: { kind: 'memory' } }), 0x1000n - 16n);
});

test('validate', () => {
  assert.equal(validateTensorInfo(mem([2, 3], [3, 1])), undefined);
  assert.match(validateTensorInfo(mem([0, 3], [3, 1]))!, /empty/);
  assert.match(validateTensorInfo(mem([2], [1], 'FLOAT32', 0n))!, /null/);
  assert.match(validateTensorInfo(mem(new Array(17).fill(1), new Array(17).fill(1)))!, /dimensions/);
  assert.equal(validateTensorInfo(mem([], [])), undefined); // 0-d scalar
});

test('gather contiguous, permuted, broadcast, negative', () => {
  const src = f32bytes([0, 1, 2, 3, 4, 5]); // 2x3
  assert.deepEqual(Array.from(gatherTensor(mem([2, 3], [3, 1]), src).data), [0, 1, 2, 3, 4, 5]);
  // Transposed view: shape [3, 2], strides [1, 3].
  assert.deepEqual(Array.from(gatherTensor(mem([3, 2], [1, 3]), src).data), [0, 3, 1, 4, 2, 5]);
  // Broadcast row: shape [2, 3], strides [0, 1] over 3 elements.
  assert.deepEqual(Array.from(gatherTensor(mem([2, 3], [0, 1]), f32bytes([7, 8, 9])).data), [7, 8, 9, 7, 8, 9]);
  // Negative stride (numpy a[::-1]): element [0] is the last in memory; the read starts 2 elements earlier.
  assert.deepEqual(Array.from(gatherTensor(mem([3], [-1]), f32bytes([1, 2, 3])).data), [3, 2, 1]);
  // Every other column of a 2x4: strides [4, 2].
  assert.deepEqual(Array.from(gatherTensor(mem([2, 2], [4, 2]), f32bytes([0, 1, 2, 3, 4, 5, 6, 7])).data.slice(0, 4)), [0, 2, 4, 6]);
  // 3-D permute of [2,2,2] (CHW -> HWC).
  const chw = f32bytes([0, 1, 2, 3, 10, 11, 12, 13]);
  assert.deepEqual(Array.from(gatherTensor(mem([2, 2, 2], [2, 1, 4]), chw).data), [0, 10, 1, 11, 2, 12, 3, 13]);
  // 0-d.
  assert.deepEqual(Array.from(gatherTensor(mem([], []), f32bytes([3.5])).data), [3.5]);
});

test('gather element types', () => {
  const bf = new Uint8Array(new Uint16Array([0x3f80, 0xc000, 0x7fc0]).buffer); // 1, -2, NaN
  const g = gatherTensor(mem([3], [1], 'BFLOAT16'), bf).data;
  assert.deepEqual([g[0], g[1]], [1, -2]);
  assert.ok(Number.isNaN(g[2]));
  const i64 = new Uint8Array(new BigInt64Array([-5n, 1n << 40n]).buffer);
  assert.deepEqual(Array.from(gatherTensor(mem([2], [1], 'INT64'), i64).data), [-5, 2 ** 40]);
  const py: TensorInfo = { shape: [2, 2], strides: [99, 99], elementType: 'UINT8', dtype: 'bool', source: { kind: 'python', expr: 'm' } };
  assert.deepEqual(Array.from(gatherTensor(py, new Uint8Array([1, 0, 0, 1])).data), [1, 0, 0, 1]);
});

test('dtype tables', () => {
  assert.equal(torchScalarType(6).type, 'FLOAT32');
  assert.equal(torchScalarType(15).type, 'BFLOAT16');
  assert.equal(torchScalarType(11).bool, true);
  assert.equal(torchScalarType(9).type, undefined);
  assert.equal(torchScalarType(99).name, 'ScalarType 99');
  assert.equal(pythonDtype('torch.bfloat16'), 'BFLOAT16');
  assert.equal(pythonDtype('int64'), 'INT64');
  assert.equal(pythonDtype('complex64'), undefined);
});
