import fs from 'node:fs';
import { makeData } from '../src/core.js';
const bytes = fs.readFileSync('build/libann.wasm');
async function grid(cfg) {
  const trials = [];
  const env = { js_now_ms: () => performance.now(), js_write: () => {}, js_trial: (t, n, score, lr, b, opt, L, w, act, ms) => trials.push({ score, lr, b, ms }),
    exp: Math.exp, log: Math.log, pow: Math.pow, tanh: Math.tanh, sin: Math.sin, cos: Math.cos, expf: Math.exp, logf: Math.log, powf: Math.pow, tanhf: Math.tanh, sinf: Math.sin, cosf: Math.cos };
  const X = (await WebAssembly.instantiate(bytes, { env })).instance.exports, M = X.memory;
  const d = makeData(cfg.kind, cfg.n, 5);
  const px = X.shim_malloc(d.n * 8), py = X.shim_malloc(d.n * 8), pb = X.shim_malloc(64);
  new Float32Array(M.buffer, px, d.n * 2).set(d.X); const Y = new Float32Array(M.buffer, py, d.n * 2); for (let i = 0; i < d.n; i++) Y[i * 2 + d.y[i]] = 1;
  new Int32Array(M.buffer, pb, cfg.batches.length).set(cfg.batches);
  X.showcase_tune(0, 0, px, py, d.n, cfg.width, cfg.layers, cfg.act, cfg.opt, cfg.lrMin, cfg.lrMax, cfg.lrSteps, pb, cfg.batches.length, cfg.epochs, cfg.eps, 3, 42);
  return trials;
}
const base = { n: 600, epochs: 40, eps: 0.0001, width: 16, layers: 2, act: 4, opt: 4, lrMin: 0.0005, lrMax: 0.3, lrSteps: 10, batches: [8, 16, 32, 64, 128], kind: 'spiral' };
const variants = JSON.parse(process.argv[2]);
for (const v of variants) {
  const cfg = { ...base, ...v }; const t = await grid(cfg);
  const lrs = [...new Set(t.map(x => x.lr))].sort((a, b) => a - b);
  const f = th => (t.filter(x => x.score >= th).length / t.length * 100).toFixed(0) + '%';
  console.log(`\n${JSON.stringify(v)}  mean ${(t.reduce((a, x) => a + x.ms, 0) / t.length).toFixed(0)}ms/trial  >=0.9: ${f(0.9)}  >=0.95: ${f(0.95)}  max ${Math.max(...t.map(x => x.score)).toFixed(2)}`);
  if (process.env.TABLE) { console.log('         ' + lrs.map(l => l.toFixed(4).padStart(6)).join(' ')); for (const b of cfg.batches) console.log(('batch ' + b).padEnd(9) + lrs.map(l => (t.find(x => x.b === b && x.lr === l).score * 100).toFixed(0).padStart(6)).join(' ')); }
}
