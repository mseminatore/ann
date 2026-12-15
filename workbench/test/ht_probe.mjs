import fs from 'node:fs';
import { makeData } from '../src/core.js';
import { loadLib } from '../src/core.js';
const lib = await loadLib(fs.readFileSync('build/libann.wasm'));
const x = lib.x, mem = x.memory;
// wire the trial callback (the lib calls js_trial through the glue); loadLib hardcodes a no-op, so re-instantiate with ours
const bytes = fs.readFileSync('build/libann.wasm'); let M; const trials = [];
const env = { js_now_ms: () => performance.now(), js_write: () => {}, js_trial: (t, n, score, lr, b, opt, L, w, act, ms, best) => trials.push({ t, n, score, lr, b, opt, L, w, act, ms, best }),
  exp: Math.exp, log: Math.log, pow: Math.pow, tanh: Math.tanh, sin: Math.sin, cos: Math.cos, expf: Math.exp, logf: Math.log, powf: Math.pow, tanhf: Math.tanh, sinf: Math.sin, cosf: Math.cos };
const { instance } = await WebAssembly.instantiate(bytes, { env }); const X = instance.exports; M = X.memory;
const f32 = (p, n) => new Float32Array(M.buffer, p, n), i32 = (p, n) => new Int32Array(M.buffer, p, n);

const d = makeData('spiral', 300, 5), N = d.n;
const xin = X.shim_malloc(N * 8), yin = X.shim_malloc(N * 8);
f32(xin, N * 2).set(d.X); const Y = f32(yin, N * 2); Y.fill(0); for (let i = 0; i < N; i++) Y[i * 2 + d.y[i]] = 1;
const tin = X.tensor_create_from_array(N, 2, xin), tout = X.tensor_create_from_array(N, 2, yin);
const split = X.shim_malloc(64); console.log('split rc', X.hypertune_split_data(tin, tout, 0.8, 1, 42, split));
const space = X.shim_malloc(2048); X.hypertune_space_init(space);
const opts = X.shim_malloc(64); X.showcase_options(opts, 1234);
// space fields we want to see: print defaults by reading as ints/floats
console.log('space bytes sample (first 12 words as f32):', Array.from(f32(space, 12)).map(v => +v.toFixed(5)).join(' '));
const results = X.shim_malloc(256 * 100), best = X.shim_malloc(256);
const t0 = performance.now();
const n = X.hypertune_random_search(space, 12, 2, 2, 6, 1, split, opts, results, 100, best);
console.log('random_search returned', n, 'in', ((performance.now() - t0) / 1000).toFixed(2), 's');
for (const r of trials) console.log(`  trial ${r.t}/${r.n} score ${r.score.toFixed(3)} lr ${r.lr.toFixed(4)} batch ${r.b} opt ${r.opt} layers ${r.L}x${r.w} act ${r.act} ${r.ms.toFixed(0)}ms${r.best ? ' *' : ''}`);
