import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cellFormats } from '../../src/core/render';

const decimals = (s: string) => (s.includes('.') ? s.split('.')[1].replace(/e.*$/, '').length : 0);

test('cell formats: same decimals for every value of an image', () => {
  const vals = [0, 0.5, 0.25, 0.125, 1, -0.3097, 0.9999];
  const fs = cellFormats(-0.3097, 1, true);
  for (const f of fs) {
    const texts = vals.map(f.format);
    assert.equal(new Set(texts.map(decimals)).size, 1, texts.join(' '));
    for (const t of texts) assert.ok(t.length <= f.width, `${t} wider than ${f.width}`);
  }
  // Best first: 4 significant digits on the largest magnitude, then fewer decimals.
  assert.deepEqual(vals.map(fs[0].format), ['0.000', '0.500', '0.250', '0.125', '1.000', '-0.310', '1.000']);
  assert.deepEqual(vals.map(fs[1].format), ['0.00', '0.50', '0.25', '0.13', '1.00', '-0.31', '1.00']);
  assert.equal(fs[0].width, 6);
});

test('cell formats: magnitudes, exponent fallback, specials, integers', () => {
  assert.equal(cellFormats(0, 255.5, true)[0].format(3), '3.0');            // 3 integer digits -> 1 decimal
  assert.equal(cellFormats(0, 1020304, true)[0].format(1020304), '1020304'); // 7 integer digits, no decimals
  const big = cellFormats(0, 3e9, true);
  assert.equal(big[0].format(3e9), '3.00e9');                              // too many digits: exponent
  assert.equal(big[0].format(0), '0.00e0');
  const tiny = cellFormats(0, 0.00123, true);
  assert.equal(tiny[0].format(0.00123), '0.001230');
  assert.equal(tiny[0].format(-0.0000001), '0.000000');                    // no "-0.000000"
  const f = cellFormats(0, 1, true)[0];
  assert.deepEqual([f.format(NaN), f.format(Infinity), f.format(-Infinity)], ['NaN', 'Inf', '-Inf']);
  assert.deepEqual(cellFormats(0, 0, true).map(x => x.format(0)), ['0']);
  const i = cellFormats(-128, 127, false);
  assert.equal(i.length, 1);
  assert.equal(i[0].width, 4);
  assert.equal(i[0].format(7), '7');
});
