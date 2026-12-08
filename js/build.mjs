import {execSync} from "node:child_process"
import {existsSync, rmSync, copyFileSync, writeFileSync, readFileSync} from "node:fs"

const sh = cmd => { console.log("> " + cmd); execSync(cmd, {stdio: "inherit"}) }

if (!existsSync("build/build.ninja")) {
	rmSync("build", {recursive: true, force: true})
	sh("meson setup --buildtype=release -Ddefault_library=static --prefer-static --cross-file=../cross-files/wasm32-emscripten -Dblas=false build ..")
}
sh("meson compile -C build lc0")
sh("npx esbuild --minify --outdir=dist --format=esm main.js worker.js build/lc0.js")
const lc0js = "dist/build/lc0.js"
const patched = readFileSync(lc0js, "utf8")
	.replace(/name:\s*"em-pthread-"\s*\+\s*[\w$.]+/, 'name:"em-pthread"')
if (!patched.includes('name:"em-pthread"')) throw new Error("worker name patch did not apply")
writeFileSync(lc0js, patched)
copyFileSync("build/lc0.wasm", "dist/build/lc0.wasm")

writeFileSync("dist/package.json", JSON.stringify({
	name: "lc0",
	description: "Leela Chess Zero",
	version: "0.0.0.1",
	license: "GPL",
	homepage: "https://lczero.org",
	repository: {type: "git", url: "https://github.com/LeelaChessZero/lc0"},
	main: "./main.js",
	exports: {".": {import: "./main.js"}},
	dependencies: {"onnxruntime-web": "1.31.1"},
	license: "GPL-3.0-or-later",
}, null, "\t"))