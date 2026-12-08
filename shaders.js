// shaders.js — WGSL compute shaders for webgpu-compute-lab.
// Kept as plain strings so the CPU reference in compute.js and these
// shaders stay side by side and easy to compare. The shader sources are
// covered by tests (workgroup sizes, binding layout, entry points).

/** Matrix multiply: C = A x B, one thread per output element. */
export const MATMUL_SHADER = /* wgsl */ `
struct Matrix {
  data: array<f32>,
};
struct Params {
  n: u32,
};

@group(0) @binding(0) var<storage, read> a: Matrix;
@group(0) @binding(1) var<storage, read> b: Matrix;
@group(0) @binding(2) var<storage, read_write> c: Matrix;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = params.n;
  if (id.x >= n || id.y >= n) {
    return;
  }
  var sum: f32 = 0.0;
  for (var k: u32 = 0u; k < n; k = k + 1u) {
    sum = sum + a.data[id.y * n + k] * b.data[k * n + id.x];
  }
  c.data[id.y * n + id.x] = sum;
}
`;

/**
 * Image filter. Pixels are packed RGBA u32 values (R in the lowest byte,
 * matching a little-endian Uint8ClampedArray view of ImageData).
 * mode: 0 grayscale, 1 invert, 2 box blur (3x3), 3 Sobel edge.
 */
export const IMAGE_FILTER_SHADER = /* wgsl */ `
struct Image {
  data: array<u32>,
};
struct Params {
  width: u32,
  height: u32,
  mode: u32,
};

@group(0) @binding(0) var<storage, read> src: Image;
@group(0) @binding(1) var<storage, read_write> dst: Image;
@group(0) @binding(2) var<uniform> params: Params;

fn pack(r: u32, g: u32, b: u32, a: u32) -> u32 {
  return (a << 24u) | (b << 16u) | (g << 8u) | r;
}

fn luminance(px: u32) -> f32 {
  let r = f32((px >> 0u) & 0xffu);
  let g = f32((px >> 8u) & 0xffu);
  let b = f32((px >> 16u) & 0xffu);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

fn pixel_at(x: i32, y: i32) -> u32 {
  let cx = clamp(x, 0, i32(params.width) - 1);
  let cy = clamp(y, 0, i32(params.height) - 1);
  return src.data[u32(cy) * params.width + u32(cx)];
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let width = params.width;
  let height = params.height;
  if (id.x >= width || id.y >= height) {
    return;
  }
  let x = i32(id.x);
  let y = i32(id.y);
  let index = id.y * width + id.x;
  let px = src.data[index];
  let a = (px >> 24u) & 0xffu;

  if (params.mode == 0u) {
    // Grayscale.
    let l = u32(luminance(px) + 0.5);
    dst.data[index] = pack(l, l, l, a);
  } else if (params.mode == 1u) {
    // Invert.
    let r = 255u - ((px >> 0u) & 0xffu);
    let g = 255u - ((px >> 8u) & 0xffu);
    let b = 255u - ((px >> 16u) & 0xffu);
    dst.data[index] = pack(r, g, b, a);
  } else if (params.mode == 2u) {
    // 3x3 box blur.
    var r: u32 = 0u;
    var g: u32 = 0u;
    var b: u32 = 0u;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        let p = pixel_at(x + dx, y + dy);
        r = r + ((p >> 0u) & 0xffu);
        g = g + ((p >> 8u) & 0xffu);
        b = b + ((p >> 16u) & 0xffu);
      }
    }
    dst.data[index] = pack(r / 9u, g / 9u, b / 9u, a);
  } else {
    // Sobel edge detection on luminance.
    let gx = -luminance(pixel_at(x - 1, y - 1)) + luminance(pixel_at(x + 1, y - 1))
      - 2.0 * luminance(pixel_at(x - 1, y)) + 2.0 * luminance(pixel_at(x + 1, y))
      - luminance(pixel_at(x - 1, y + 1)) + luminance(pixel_at(x + 1, y + 1));
    let gy = -luminance(pixel_at(x - 1, y - 1)) - 2.0 * luminance(pixel_at(x, y - 1))
      - luminance(pixel_at(x + 1, y - 1))
      + luminance(pixel_at(x - 1, y + 1)) + 2.0 * luminance(pixel_at(x, y + 1))
      + luminance(pixel_at(x + 1, y + 1));
    var mag = u32(sqrt(gx * gx + gy * gy) + 0.5);
    if (mag > 255u) {
      mag = 255u;
    }
    dst.data[index] = pack(mag, mag, mag, a);
  }
}
`;
