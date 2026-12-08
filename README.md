# WebGPU Compute Lab

Run real GPU compute shaders in your browser — a CPU-vs-GPU matrix multiply
benchmark and GPU image filters, with zero dependencies, zero build step and
zero uploads.

**Live demo:** https://shunichi19990314-oss.github.io/webgpu-compute-lab/

## What's new here

Most "GPU in the browser" demos are either WebGL shader toys or thin wrappers
around a library. This one is different:

- **Raw WebGPU compute shaders (WGSL), written by hand.** No Three.js, no
  TensorFlow.js, no wrapper library — just `navigator.gpu`, storage buffers
  and compute pipelines. WebGPU itself only shipped as a stable API in Chrome
  113 (2023), so hand-written compute-shader tooling for the browser is still
  rare.
- **The GPU is held honest.** Every GPU result is verified against a CPU
  reference implementation (`compute.js`), and the benchmark prints the max
  error. A fast but wrong shader cannot hide behind a fast time.
- **It degrades, it doesn't die.** No WebGPU? The same code paths run on the
  CPU, so the demo still works on Safari/Firefox without a GPU adapter.
- **Zero network.** The test image is generated in code — no model download,
  no CDN, no assets. Open the page offline and it works.

## Features

- **Matrix multiply benchmark** — 128×128, 256×256 and 512×512, CPU (JS) vs
  GPU (WebGPU compute shader), with GFLOPS, speedup and result verification.
- **GPU image filters** — grayscale, invert, 3×3 box blur and Sobel edge
  detection, one compute-shader thread per pixel.
- **Your own images** — upload any image; it is processed locally and never
  leaves the browser.

## Usage

Just open the page. No build step, no install:

```sh
# or serve locally (WebGPU needs a secure context: https or localhost)
npx serve .
```

1. Click **Run benchmark** to compare CPU vs GPU matrix multiplication.
2. Click a filter button to process the test pattern (or your uploaded image)
   with a GPU compute shader.

## How it works

| File | Role |
| --- | --- |
| `shaders.js` | WGSL compute shaders: tiled-by-thread matrix multiply and a 4-mode image filter. |
| `compute.js` | Pure CPU reference implementations (matrix multiply, filters, test pattern) — used for verification and as the fallback. |
| `app.js` | WebGPU setup, buffer management, benchmarking and UI wiring. |
| `index.html` / `styles.css` | UI. |

The matrix shader assigns one thread per output element (`16×16`
workgroups); the image shader assigns one thread per pixel and reads the
`mode` uniform to pick grayscale / invert / blur / Sobel. Results are read
back through a staging buffer and compared with the CPU reference.

## Browser support

WebGPU is available in Chrome 113+ and Edge 113+ (Windows, macOS, ChromeOS)
and is rolling out in Safari and Firefox. Without WebGPU the page runs in
CPU-only mode.

## Development

```sh
npm test   # node:test unit tests for the CPU reference + shader checks
```

## 日本語

ブラウザで本物の GPU コンピュートシェーダを動かす実験場です。行列積の
CPU vs GPU ベンチマーク（GFLOPS・高速化率・結果検証付き）と、GPU 画像
フィルタ（グレースケール・反転・ぼかし・Sobel エッジ検出）がブラウザ
完結で動きます。WebGPU は Chrome 113（2023年）で安定化した新しい API
で、手書きの WGSL コンピュートシェーダをそのまま動かすツールはまだ
多くありません。テスト画像はコードで生成するため外部ダウンロードは
一切不要で、オフラインでも動作します。WebGPU が使えない環境では同じ
処理を CPU で実行するフォールバック付きです。

## License

MIT
