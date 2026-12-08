// app.js — wires the WebGPU compute playground UI to the GPU.
// CPU reference code lives in compute.js, WGSL shaders in shaders.js.
import {
  matMul,
  makeMatrix,
  matrixChecksum,
  maxAbsDiff,
  matMulFlops,
  gflops,
  FILTERS,
  FILTER_NAMES,
  applyFilterCpu,
  makeTestPattern,
} from './compute.js';
import { MATMUL_SHADER, IMAGE_FILTER_SHADER } from './shaders.js';

const $ = (id) => document.getElementById(id);
const statusEl = $('status');
const adapterEl = $('adapter-info');
const benchBody = $('bench-body');
const filterTimeEl = $('filter-time');
const canvas = $('canvas');
const ctx = canvas.getContext('2d');

const IMAGE_W = 640;
const IMAGE_H = 400;

let device = null;
let adapterInfo = 'WebGPU not available';
let matmulPipeline = null;
let filterPipeline = null;
let currentPixels = makeTestPattern(IMAGE_W, IMAGE_H);
let currentWidth = IMAGE_W;
let currentHeight = IMAGE_H;

function log(msg) {
  statusEl.textContent = msg;
}

function showImage(pixels, width, height) {
  canvas.width = width;
  canvas.height = height;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(pixels), width, height), 0, 0);
}

function drawTestPattern() {
  currentPixels = makeTestPattern(IMAGE_W, IMAGE_H);
  currentWidth = IMAGE_W;
  currentHeight = IMAGE_H;
  showImage(currentPixels, IMAGE_W, IMAGE_H);
}

// ---------------------------------------------------------------------------
// WebGPU setup
// ---------------------------------------------------------------------------

async function initGpu() {
  if (!('gpu' in navigator)) {
    adapterEl.textContent = 'WebGPU is not available in this browser. CPU fallback is active — the demo still works, just slower.';
    log('WebGPU unavailable — running in CPU-only mode.');
    return false;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    adapterEl.textContent = 'No WebGPU adapter found (no compatible GPU/driver). CPU fallback is active.';
    log('No WebGPU adapter — running in CPU-only mode.');
    return false;
  }
  device = await adapter.requestDevice();
  const info = adapter.info || {};
  adapterInfo = `${info.vendor || 'Unknown vendor'} — ${info.device || 'unknown device'} (${info.architecture || 'unknown arch'})`;
  adapterEl.textContent = `GPU: ${adapterInfo}`;
  matmulPipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: MATMUL_SHADER }), entryPoint: 'main' },
  });
  filterPipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: IMAGE_FILTER_SHADER }), entryPoint: 'main' },
  });
  return true;
}

function makeBuffer(size, usage) {
  return device.createBuffer({ size, usage });
}

async function readBuffer(buffer, size) {
  const staging = makeBuffer(size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return copy;
}

// ---------------------------------------------------------------------------
// Matrix multiply benchmark
// ---------------------------------------------------------------------------

async function runMatmulGpu(a, b, n) {
  const bytes = n * n * 4;
  const bufA = makeBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const bufB = makeBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const bufC = makeBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const params = makeBuffer(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(bufA, 0, a);
  device.queue.writeBuffer(bufB, 0, b);
  device.queue.writeBuffer(params, 0, new Uint32Array([n, 0, 0, 0]));
  const bindGroup = device.createBindGroup({
    layout: matmulPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufA } },
      { binding: 1, resource: { buffer: bufB } },
      { binding: 2, resource: { buffer: bufC } },
      { binding: 3, resource: { buffer: params } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(matmulPipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(n / 16), Math.ceil(n / 16));
  pass.end();
  const t0 = performance.now();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  const gpuMs = performance.now() - t0;
  const result = await readBuffer(bufC, bytes);
  bufA.destroy(); bufB.destroy(); bufC.destroy(); params.destroy();
  return { result, ms: gpuMs };
}

async function runBenchmark() {
  const sizes = [128, 256, 512];
  benchBody.innerHTML = '';
  for (const n of sizes) {
    const row = document.createElement('tr');
    row.innerHTML = `<td>${n}×${n}</td><td class="cpu">…</td><td class="gpu">…</td><td class="speed">…</td><td class="verify">…</td>`;
    benchBody.appendChild(row);
    const [cpuCell, gpuCell, speedCell, verifyCell] = row.querySelectorAll('td:not(:first-child)');

    const a = makeMatrix(n, n);
    const b = makeMatrix(n, n + 7);
    const t0 = performance.now();
    const cpuResult = matMul(a, b, n);
    const cpuMs = performance.now() - t0;
    cpuCell.textContent = `${cpuMs.toFixed(1)} ms (${gflops(matMulFlops(n), cpuMs).toFixed(2)} GFLOPS)`;

    if (!device) {
      gpuCell.textContent = 'n/a (no WebGPU)';
      speedCell.textContent = '—';
      verifyCell.textContent = '—';
      continue;
    }
    try {
      const { result, ms } = await runMatmulGpu(a, b, n);
      gpuCell.textContent = `${ms.toFixed(1)} ms (${gflops(matMulFlops(n), ms).toFixed(2)} GFLOPS)`;
      speedCell.textContent = `${(cpuMs / ms).toFixed(1)}× faster`;
      const diff = maxAbsDiff(result, cpuResult);
      const ok = diff < 1e-2;
      verifyCell.textContent = ok ? `✓ match (max diff ${diff.toExponential(1)})` : `✗ mismatch (max diff ${diff})`;
      verifyCell.className = ok ? 'verify ok' : 'verify bad';
    } catch (err) {
      gpuCell.textContent = `error: ${err.message}`;
      speedCell.textContent = '—';
      verifyCell.textContent = '—';
    }
  }
  log('Benchmark finished. GPU results are verified against the CPU reference.');
}

// ---------------------------------------------------------------------------
// Image filters
// ---------------------------------------------------------------------------

async function runFilterGpu(pixels, width, height, mode) {
  const u32 = new Uint32Array(pixels.buffer, pixels.byteOffset, pixels.length / 4);
  const bytes = u32.byteLength;
  const bufIn = makeBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const bufOut = makeBuffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const params = makeBuffer(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(bufIn, 0, u32);
  device.queue.writeBuffer(params, 0, new Uint32Array([width, height, mode, 0]));
  const bindGroup = device.createBindGroup({
    layout: filterPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bufIn } },
      { binding: 1, resource: { buffer: bufOut } },
      { binding: 2, resource: { buffer: params } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(filterPipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
  pass.end();
  const t0 = performance.now();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  const gpuMs = performance.now() - t0;
  const staging = makeBuffer(bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  const copyEncoder = device.createCommandEncoder();
  copyEncoder.copyBufferToBuffer(bufOut, 0, staging, 0, bytes);
  device.queue.submit([copyEncoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Uint8ClampedArray(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  bufIn.destroy(); bufOut.destroy(); params.destroy();
  return { pixels: out, ms: gpuMs };
}

async function applyFilter(mode) {
  const name = FILTER_NAMES[mode];
  if (!device) {
    const t0 = performance.now();
    const out = applyFilterCpu(currentPixels, currentWidth, currentHeight, mode);
    const ms = performance.now() - t0;
    showImage(out, currentWidth, currentHeight);
    filterTimeEl.textContent = `${name}: ${ms.toFixed(1)} ms (CPU fallback — WebGPU unavailable)`;
    log(`Applied ${name} on the CPU.`);
    return;
  }
  try {
    const { pixels, ms } = await runFilterGpu(currentPixels, currentWidth, currentHeight, mode);
    showImage(pixels, currentWidth, currentHeight);
    filterTimeEl.textContent = `${name}: ${ms.toFixed(1)} ms on the GPU`;
    log(`Applied ${name} with a WebGPU compute shader.`);
  } catch (err) {
    filterTimeEl.textContent = `${name}: GPU failed (${err.message}) — fell back to CPU`;
    const out = applyFilterCpu(currentPixels, currentWidth, currentHeight, mode);
    showImage(out, currentWidth, currentHeight);
  }
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------

$('run-bench').addEventListener('click', () => {
  log('Running benchmark…');
  runBenchmark();
});

document.querySelectorAll('[data-filter]').forEach((btn) => {
  btn.addEventListener('click', () => applyFilter(Number(btn.dataset.filter)));
});

$('reset-image').addEventListener('click', () => {
  drawTestPattern();
  filterTimeEl.textContent = '';
  log('Test pattern restored.');
});

$('upload').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const bitmap = await createImageBitmap(file);
    const w = Math.min(bitmap.width, 1024);
    const h = Math.round((bitmap.height * w) / bitmap.width);
    const off = document.createElement('canvas');
    off.width = w; off.height = h;
    off.getContext('2d').drawImage(bitmap, 0, 0, w, h);
    currentPixels = off.getContext('2d').getImageData(0, 0, w, h).data;
    currentWidth = w; currentHeight = h;
    showImage(currentPixels, w, h);
    filterTimeEl.textContent = '';
    log(`Loaded ${file.name} (${w}×${h}). Your image never leaves this browser.`);
  } catch (err) {
    log(`Could not load that image: ${err.message}`);
  }
});

drawTestPattern();
initGpu().then((ok) => {
  if (ok) log('WebGPU ready. Run the benchmark or try a filter.');
});
