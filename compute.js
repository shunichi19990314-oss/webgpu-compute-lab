// compute.js — pure, testable CPU reference implementations for
// webgpu-compute-lab. No DOM or browser APIs here; app.js uses these
// for verification and as the CPU fallback when WebGPU is unavailable.

/**
 * Multiply two n x n matrices (row-major Float32Array).
 * Returns a new Float32Array C = A x B.
 * @throws on size mismatch.
 */
export function matMul(a, b, n) {
  if (a.length !== n * n || b.length !== n * n) {
    throw new Error('matMul: input size mismatch');
  }
  const c = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < n; k++) {
      const aik = a[i * n + k];
      if (aik === 0) continue;
      for (let j = 0; j < n; j++) {
        c[i * n + j] += aik * b[k * n + j];
      }
    }
  }
  return c;
}

/** Fill an n x n matrix with deterministic pseudo-random values in [0, 1). */
export function makeMatrix(n, seed = 1) {
  const m = new Float32Array(n * n);
  let s = seed >>> 0;
  for (let i = 0; i < m.length; i++) {
    // xorshift32 — deterministic, no Math.random so tests are reproducible.
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    m[i] = (s >>> 0) / 4294967296;
  }
  return m;
}

/** Sum of all elements (checksum for quick GPU-vs-CPU verification). */
export function matrixChecksum(m) {
  let sum = 0;
  for (let i = 0; i < m.length; i++) sum += m[i];
  return sum;
}

/** Largest absolute element-wise difference between two equal-length arrays. */
export function maxAbsDiff(a, b) {
  if (a.length !== b.length) throw new Error('maxAbsDiff: length mismatch');
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    max = Math.max(max, Math.abs(a[i] - b[i]));
  }
  return max;
}

/** Floating-point operations of an n x n matrix multiply: 2n^3. */
export function matMulFlops(n) {
  return 2 * n * n * n;
}

/** GFLOPS from a duration in milliseconds. */
export function gflops(flops, ms) {
  return flops / (ms / 1000) / 1e9;
}

// ---------------------------------------------------------------------------
// Image filters. Pixels are RGBA bytes (Uint8ClampedArray, row-major).
// Modes match the `mode` uniform of the WGSL image filter shader.
// ---------------------------------------------------------------------------

export const FILTERS = {
  GRAYSCALE: 0,
  INVERT: 1,
  BLUR: 2,
  SOBEL: 3,
};

export const FILTER_NAMES = ['Grayscale', 'Invert', 'Box blur', 'Sobel edge'];

function luminanceAt(px, i) {
  return 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
}

/**
 * Apply a filter to RGBA pixel data. Returns a new Uint8ClampedArray.
 * @param {Uint8ClampedArray} src source pixels (length width*height*4)
 */
export function applyFilterCpu(src, width, height, mode) {
  if (src.length !== width * height * 4) {
    throw new Error('applyFilterCpu: pixel data size mismatch');
  }
  const out = new Uint8ClampedArray(src.length);
  const idx = (x, y) => (y * width + x) * 4;
  const clampX = (x) => Math.min(width - 1, Math.max(0, x));
  const clampY = (y) => Math.min(height - 1, Math.max(0, y));

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = idx(x, y);
      if (mode === FILTERS.GRAYSCALE) {
        const l = Math.round(luminanceAt(src, o));
        out[o] = l; out[o + 1] = l; out[o + 2] = l; out[o + 3] = src[o + 3];
      } else if (mode === FILTERS.INVERT) {
        out[o] = 255 - src[o];
        out[o + 1] = 255 - src[o + 1];
        out[o + 2] = 255 - src[o + 2];
        out[o + 3] = src[o + 3];
      } else if (mode === FILTERS.BLUR) {
        let r = 0, g = 0, b = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const p = idx(clampX(x + dx), clampY(y + dy));
            r += src[p]; g += src[p + 1]; b += src[p + 2];
          }
        }
        out[o] = Math.round(r / 9);
        out[o + 1] = Math.round(g / 9);
        out[o + 2] = Math.round(b / 9);
        out[o + 3] = src[o + 3];
      } else if (mode === FILTERS.SOBEL) {
        // Sobel on luminance, with clamped edge sampling.
        const lum = (xx, yy) => luminanceAt(src, idx(clampX(xx), clampY(yy)));
        const gx =
          -lum(x - 1, y - 1) + lum(x + 1, y - 1)
          - 2 * lum(x - 1, y) + 2 * lum(x + 1, y)
          - lum(x - 1, y + 1) + lum(x + 1, y + 1);
        const gy =
          -lum(x - 1, y - 1) - 2 * lum(x, y - 1) - lum(x + 1, y - 1)
          + lum(x - 1, y + 1) + 2 * lum(x, y + 1) + lum(x + 1, y + 1);
        const mag = Math.min(255, Math.round(Math.hypot(gx, gy)));
        out[o] = mag; out[o + 1] = mag; out[o + 2] = mag; out[o + 3] = src[o + 3];
      } else {
        throw new Error(`applyFilterCpu: unknown filter mode ${mode}`);
      }
    }
  }
  return out;
}

/**
 * Deterministic procedural test image (gradient + circles + checkerboard),
 * so the demo works with zero external assets and zero downloads.
 * Returns RGBA Uint8ClampedArray of length width*height*4.
 */
export function makeTestPattern(width, height) {
  const px = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      // Diagonal gradient.
      let r = Math.round((x / Math.max(1, width - 1)) * 255);
      let g = Math.round((y / Math.max(1, height - 1)) * 255);
      let b = 128;
      // Checkerboard in the top-left quadrant.
      if (x < width / 2 && y < height / 2) {
        const c = ((Math.floor(x / 16) + Math.floor(y / 16)) % 2 === 0) ? 255 : 30;
        r = c; g = c; b = c;
      }
      // Bright circle in the bottom-right quadrant.
      const cx = width * 0.75, cy = height * 0.75, rad = Math.min(width, height) * 0.18;
      const d = Math.hypot(x - cx, y - cy);
      if (d < rad) { r = 255; g = 220; b = 40; }
      px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = 255;
    }
  }
  return px;
}
