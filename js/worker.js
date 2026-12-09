/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

import Module from "./build/lc0.js"
import {InferenceSession, Tensor} from "onnxruntime-web/all"

const SESSION_OPTIONS = {
	graphOptimizationLevel: "all",
}

let gotLine
const lines = []

function reportError(error)
{
    postMessage({
        type: "error",
        message: error?.message ?? String(error)
    });
}

addEventListener("error", event =>
{
    reportError(event.error ?? event.message);
});

addEventListener("unhandledrejection", event =>
{
    reportError(event.reason);
});

addEventListener("message", ({data}) =>
{
	if (typeof data !== "string") return
	if (!gotLine) {
		lines.push(data)
		return
	}
	gotLine(data)
	gotLine = undefined
})

const {data: {network, args = []}} = await new Promise(resolve =>
{
	postMessage({type: "ready"})
	addEventListener("message", resolve, {once: true})
})

let bytes;

try {
    bytes = new Uint8Array(
        await new Response(network).arrayBuffer()
    );

    if (!bytes.length)
        throw new Error("Empty network file");
}
catch (error) {
    reportError(error);
    throw error;
}

let nextNetworkId = 0
const map = new Map()

function lc0web_get_line()
{
	if (lines.length !== 0) return lines.shift()
	return new Promise(resolve => gotLine = resolve)
}

function lc0web_is_cpu(id)
{
	return map.get(id).provider === "wasm" ? 1 : 0
}

function lc0web_remove(id)
{
	const net = map.get(id)
	if (net) net.session.release?.()
	return map.delete(id)
}

async function lc0web_compute(networkId, inputPtr, batch, qPtr, dPtr, pPtr, mPtr)
{
	const net = map.get(networkId)
	if (!net) throw new Error("Unknown network id: " + networkId)

	const input = new Float32Array(module.wasmMemory.buffer, inputPtr, batch * 112 * 64).slice()
	const tensor = new Tensor("float32", input, [batch, 112, 8, 8])
	const output = await net.session.run({"/input/planes": tensor})

	const wdl = output["/output/wdl"].data
	const policy = output["/output/policy"].data
	const mlh = output["/output/mlh"].data

	if (wdl.length !== batch * 3 || policy.length !== batch * 1858 || mlh.length !== batch) {
		throw new Error("Unexpected network output sizes: " +
			[wdl.length, policy.length, mlh.length].join(","))
	}

	const mem = module.wasmMemory.buffer
	const q = new Float32Array(mem, qPtr, batch)
	const d = new Float32Array(mem, dPtr, batch)
	const m = new Float32Array(mem, mPtr, batch)
	for (let i = 0; i < batch; i++) {
		q[i] = wdl[i * 3] - wdl[i * 3 + 2]
		d[i] = wdl[i * 3 + 1]
		m[i] = mlh[i]
	}
	new Float32Array(mem, pPtr, policy.length).set(policy)
}

async function createSession(model)
{
	const candidates = await navigator.gpu?.requestAdapter() ? ["webgpu", "wasm"] : ["wasm"]
	let lastError
	for (const provider of candidates) {
		try {
			const session = await InferenceSession.create(model, {
				...SESSION_OPTIONS,
				executionProviders: [provider],
			})
			return {session, provider}
		} catch (e) {
			lastError = e
			console.log(`${provider} session failed:`, e)
		}
	}
	throw lastError
}

async function lc0web_network(data, length)
{
	const model = new Uint8Array(module.wasmMemory.buffer, data, length).slice()

	const {session, provider} = await createSession(model)

	const id = nextNetworkId++
	map.set(id, {session, provider})
	console.log("network: session created, provider:", provider,
		"inputs:", session.inputNames.join(","), "outputs:", session.outputNames.join(","))
	return id
}

Object.assign(globalThis, {
	lc0web_get_line,
	lc0web_is_cpu,
	lc0web_remove,
	lc0web_compute,
	lc0web_network,
})

let module
Module({
	preRun: m =>
	{
		module = m
		const file = module.FS.open("net.pb.gz", "w")
		module.FS.write(file, bytes, 0, bytes.length)
		module.FS.close(file)
		// free the buffer
		if (bytes.buffer.transfer) bytes.buffer.transfer(0)
		// let it be garbage-collected
		bytes = undefined
	},
	arguments: [...args],
	print: text => postMessage({type: "stdout", text}),
	printErr: text => postMessage({type: "stderr", text}),
}).catch(reportError);
