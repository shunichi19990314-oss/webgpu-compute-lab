import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  matMul,
  makeMatrix,
  matrixChecksum,
  maxAbsDiff,
  matMulFlops,
  gflops,
  FILTERS,
  applyFilterCpu,
  makeTestPattern,
} from '../compute.js';
import { MATMUL_SHADER, IMAGE_FILTER_SHADER } from '../shaders.js';

describe('matMul', () => {
  it('multiplies a 2x2 matrix correctly', () => {
    const a = new Float32Array([1, 2, 3, 4]);
    const b = new Float32Array([5, 6, 7, 8]);
    // [1 2]   [5 6]   [19 22]
    // [3 4] x [7 8] = [43 50]
    assert.deepEqual([...matMul(a, b, 2)], [19, 22, 43, 50]);
  });

  it('identity matrix is neutral', () => {
    const a = makeMatrix(4, 42);
    const eye = new Float32Array(16);
    for (let i = 0; i < 4; i++) eye[i * 4 + i] = 1;
    assert.ok(maxAbsDiff(matMul(a, eye, 4), a) < 1e-6);
    assert.ok(maxAbsDiff(matMul(eye, a, 4), a) < 1e-6);
  });

  it('throws on size mismatch', () => {
    assert.throws(() => matMul(new Float32Array(4), new Float32Array(9), 2), /size mismatch/);
  });

  it('agrees with a naive reference implementation', () => {
    const n = 8;
    const a = makeMatrix(n, 7);
    const b = makeMatrix(n, 8);
    const got = matMul(a, b, n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let k = 0; k < n; k++) sum += a[i * n + k] * b[k * n + j];
        assert.ok(Math.abs(got[i * n + j] - sum) < 1e-5);
      }
    }
  });
});

describe('makeMatrix', () => {
  it('is deterministic for the same seed and differs across seeds', () => {
    assert.deepEqual([...makeMatrix(3, 5)], [...makeMatrix(3, 5)]);
    assert.notDeepEqual([...makeMatrix(3, 5)], [...makeMatrix(3, 6)]);
  });

  it('values stay in [0, 1)', () => {
    for (const v of makeMatrix(16, 1)) assert.ok(v >= 0 && v < 1);
  });
});

describe('matrixChecksum / maxAbsDiff / gflops', () => {
  it('checksum sums elements', () => {
    assert.equal(matrixChecksum(new Float32Array([1, 2, 3])), 6);
  });

  it('maxAbsDiff finds the largest difference', () => {
    assert.equal(maxAbsDiff(new Float32Array([1, 5]), new Float32Array([1, 2])), 3);
    assert.throws(() => maxAbsDiff(new Float32Array(2), new Float32Array(3)), /length mismatch/);
  });

  it('flops and gflops are consistent', () => {
    assert.equal(matMulFlops(128), 2 * 128 ** 3);
    // 2*128^3 flops in 1000 ms = 0.004194304 GFLOPS
    assert.ok(Math.abs(gflops(matMulFlops(128), 1000) - 0.004194304) < 1e-9);
  });
});

describe('applyFilterCpu', () => {
  // 2x2 image: red, green / blue, white
  const px = new Uint8ClampedArray([
    255, 0, 0, 255, 0, 255, 0, 255,
    0, 0, 255, 255, 255, 255, 255, 255,
  ]);

  it('grayscale uses Rec.601 luma', () => {
    const out = applyFilterCpu(px, 2, 2, FILTERS.GRAYSCALE);
    assert.equal(out[0], Math.round(0.299 * 255)); // pure red -> 76
    assert.equal(out[4], Math.round(0.587 * 255)); // pure green -> 150
    assert.equal(out[8], Math.round(0.114 * 255)); // pure blue -> 29
    assert.equal(out[12], 255); // white stays white
    assert.equal(out[3], 255); // alpha preserved
  });

  it('invert flips each channel', () => {
    const out = applyFilterCpu(px, 2, 2, FILTERS.INVERT);
    assert.deepEqual([...out.slice(0, 4)], [0, 255, 255, 255]);
    assert.deepEqual([...out.slice(12, 16)], [0, 0, 0, 255]);
  });

  it('box blur leaves a uniform image unchanged', () => {
    const flat = new Uint8ClampedArray(3 * 3 * 4).fill(100);
    for (let i = 3; i < flat.length; i += 4) flat[i] = 255;
    const out = applyFilterCpu(flat, 3, 3, FILTERS.BLUR);
    assert.deepEqual([...out], [...flat]);
  });

  it('sobel is zero on a flat image and positive on an edge', () => {
    const flat = new Uint8ClampedArray(4 * 4 * 4).fill(80);
    for (let i = 3; i < flat.length; i += 4) flat[i] = 255;
    const flatOut = applyFilterCpu(flat, 4, 4, FILTERS.SOBEL);
    for (let i = 0; i < flatOut.length; i += 4) assert.equal(flatOut[i], 0);

    // Left half black, right half white: a vertical edge in the middle.
    const edge = new Uint8ClampedArray(4 * 4 * 4);
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 4; x++) {
        const o = (y * 4 + x) * 4;
        const v = x < 2 ? 0 : 255;
        edge[o] = v; edge[o + 1] = v; edge[o + 2] = v; edge[o + 3] = 255;
      }
    }
    const edgeOut = applyFilterCpu(edge, 4, 4, FILTERS.SOBEL);
    const center = edgeOut[(1 * 4 + 1) * 4];
    assert.ok(center > 0, `expected edge response, got ${center}`);
  });

  it('throws on unknown mode and size mismatch', () => {
    assert.throws(() => applyFilterCpu(px, 2, 2, 99), /unknown filter mode/);
    assert.throws(() => applyFilterCpu(px, 3, 3, FILTERS.GRAYSCALE), /size mismatch/);
  });
});

describe('makeTestPattern', () => {
  it('has the right size, opaque alpha, and is deterministic', () => {
    const a = makeTestPattern(64, 32);
    const b = makeTestPattern(64, 32);
    assert.equal(a.length, 64 * 32 * 4);
    assert.deepEqual([...a], [...b]);
    for (let i = 3; i < a.length; i += 4) assert.equal(a[i], 255);
    // Checkerboard: (0,0) is white (255), (16,0) is dark (30).
    assert.equal(a[0], 255);
    assert.equal(a[(0 * 64 + 16) * 4], 30);
  });
});

describe('WGSL shaders', () => {
  it('matmul shader has a 16x16 compute entry point and 4 bindings', () => {
    assert.match(MATMUL_SHADER, /@compute @workgroup_size\(16, 16\)/);
    assert.match(MATMUL_SHADER, /@group\(0\) @binding\(0\)/);
    assert.match(MATMUL_SHADER, /@group\(0\) @binding\(3\)/);
    assert.match(MATMUL_SHADER, /fn main/);
  });

  it('image filter shader covers all four modes', () => {
    assert.match(IMAGE_FILTER_SHADER, /@compute @workgroup_size\(16, 16\)/);
    assert.match(IMAGE_FILTER_SHADER, /params\.mode == 0u/);
    assert.match(IMAGE_FILTER_SHADER, /params\.mode == 1u/);
    assert.match(IMAGE_FILTER_SHADER, /params\.mode == 2u/);
    assert.match(IMAGE_FILTER_SHADER, /Sobel/);
    assert.match(IMAGE_FILTER_SHADER, /@group\(0\) @binding\(2\)/);
  });
});
