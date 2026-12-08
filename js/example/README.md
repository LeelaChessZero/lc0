# Lc0 Web Example (Wasm)

This directory contains a browser-based example of Lc0 running through WebAssembly, with neural network inference powered by ONNX Runtime Web.

## Setup

1. Download an Lc0 network and place it in this directory, naming it `net.pb.gz`.
5. Install dependencies:

   ```bash
   npm install
   ```

## Running

Start the development server:

```bash
npm run dev
```

Open the localhost URL printed by Vite in your browser.

The example requires a browser with WebAssembly support. WebGPU is used when available; otherwise, inference falls back to the WASM execution provider.