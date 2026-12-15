// Shared wasm host used by tests (and mirrored by the page loader)
import fs from 'node:fs';
export async function load(path = new URL('../build/libann.wasm', import.meta.url)) {
  const bytes = fs.readFileSync(path);
  const mod = await WebAssembly.compile(bytes);
  let mem, log = [];
  const f = Math.fround;
  const env = {
    js_now_ms: () => performance.now(), js_trial: () => {}, js_write: (fd, p, n) => { log.push(new TextDecoder().decode(new Uint8Array(mem.buffer, p, n))); },
    exp: Math.exp, log: Math.log, pow: Math.pow, tanh: Math.tanh, sin: Math.sin, cos: Math.cos,
    expf: x => f(Math.exp(x)), logf: x => f(Math.log(x)), powf: (a, b) => f(Math.pow(a, b)),
    tanhf: x => f(Math.tanh(x)), sinf: x => f(Math.sin(x)), cosf: x => f(Math.cos(x)),
  };
  const inst = await WebAssembly.instantiate(mod, { env });
  mem = inst.exports.memory;
  return { x: inst.exports, mem, log, mod };
}
