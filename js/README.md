# Leela Chess Zero (Wasm)

Lc0 compiled to WebAssembly for running in the browser. Neural network inference is handled by [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), using **WebGPU when available** and falling back to **WebAssembly (WASM)** otherwise.

## Requirements

- [Emscripten](https://emscripten.org/docs/getting_started/downloads.html)
- [Node.js and npm](https://docs.npmjs.com/downloading-and-installing-node-js-and-npm)
- [Meson](https://mesonbuild.com/Getting-meson.html)
- [Ninja](https://ninja-build.org/) (if not already installed with your build environment)

## Building

From the `js` directory:

```bash
npm install
npm run build
```

To generate the distributable tar archive:

```bash
npm run pack
```

## Inference backends

The browser build uses ONNX Runtime Web for neural network inference.

- **WebGPU:** Used when a WebGPU adapter is available and session creation succeeds.
- **WASM:** Used as a fallback when WebGPU is unavailable or session creation fails.

The inference provider is selected automatically when the network is loaded.

## JavaScript API

The JavaScript entry point exposes `Lc0(network, options)`.

- `network`: a `ReadableStream` containing the network weights.
- `options.args`: additional command-line arguments passed to Lc0 at startup.

For example:

```js
const lc0 = Lc0(networkStream, {
    args: [ "-w", "net.pb.gz"]
});
```

## Usage

Import `Lc0` from the JavaScript entry point and provide a stream containing the network weights.

```js
import { Lc0 } from "./main.js";

const response = await fetch("./net.pb.gz");
const lc0 = Lc0(response.body);
```

### Running the engine

Send UCI commands using `post()`:

```js
lc0.post("uci");
lc0.post("isready");
lc0.post("position startpos");
lc0.post("go depth 10");
```

The engine's standard output and standard error are exposed as asynchronous iterables:

```js
for await (const line of lc0.stdout) {
    console.log(line);
}

for await (const line of lc0.stderr) {
    console.error(line);
}
```

Call `finish()` to terminate the worker and release its resources:

```js
lc0.finish();
```

Runtime UCI commands are sent separately through the engine's command interface. Standard output and standard error are exposed as asynchronous streams.