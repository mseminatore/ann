import fs from 'node:fs';
import { makeData } from '../src/core.js';
const bytes = fs.readFileSync('build/libann.wasm');
const P = JSON.parse(process.argv[2] || '{}');
const cfg = { n: 500, epochs: 40, eps: 0.02, width: 16, layers: 2, act: 4, opt: 4, lrMin: 0.001, lrMax: 0.3, lrSteps: 10, batches: [8, 16, 32, 64, 128], trials: 50, seeds: 3, kind: 'spiral', strategies: [0, 1, 2, 3], ...P };
const NAMES = ['grid', 'random', 'bayes', 'tpe'];
async function inst(onTrial) {
  const env = { js_now_ms: () => performance.now(), js_write: () => {}, js_trial: (...a) => onTrial(...a),
    exp: Math.exp, log: Math.log, pow: Math.pow, tanh: Math.tanh, sin: Math.sin, cos: Math.cos, expf: Math.exp, logf: Math.log, powf: Math.pow, tanhf: Math.tanh, sinf: Math.sin, cosf: Math.cos };
  return (await WebAssembly.instantiate(bytes, { env })).instance.exports;
}
async function run(strategy, seed) {
  const trials = []; const X = await inst((t, n, score, lr, b, opt, L, w, act, ms) => trials.push({ t, score, lr, b, ms }));
  const d = makeData(cfg.kind, cfg.n, 5), M = X.memory;
  const px = X.shim_malloc(d.n * 8), py = X.shim_malloc(d.n * 8), pb = X.shim_malloc(64);
  new Float32Array(M.buffer, px, d.n * 2).set(d.X); const Y = new Float32Array(M.buffer, py, d.n * 2); for (let i = 0; i < d.n; i++) Y[i * 2 + d.y[i]] = 1;
  new Int32Array(M.buffer, pb, cfg.batches.length).set(cfg.batches);
  const t0 = performance.now();
  const rc = X.showcase_tune(strategy, cfg.trials, px, py, d.n, cfg.width, cfg.layers, cfg.act, cfg.opt, cfg.lrMin, cfg.lrMax, cfg.lrSteps, pb, cfg.batches.length, cfg.epochs, cfg.eps, seed, 42);
  return { rc, trials, secs: (performance.now() - t0) / 1000 };
}
const bestSoFar = ts => { let b = -1; return ts.map(t => (b = Math.max(b, t.score))); };
const grid = await run(0, 1);
console.log(`grid: rc ${grid.rc}, ${grid.trials.length} trials in ${grid.secs.toFixed(1)}s, mean ${(grid.secs / grid.trials.length * 1000).toFixed(0)}ms/trial`);
// landscape table: rows = batch, cols = lr
const lrs = [...new Set(grid.trials.map(t => t.lr))].sort((a, b) => a - b);
console.log('lr:      ' + lrs.map(l => l.toFixed(4).padStart(6)).join(' '));
for (const b of cfg.batches) console.log(('batch ' + b).padEnd(8) + ' ' + lrs.map(l => { const t = grid.trials.find(t => t.b === b && t.lr === l); return t ? (t.score * 100).toFixed(0).padStart(6) : '     ?'; }).join(' '));
console.log('grid best', Math.max(...grid.trials.map(t => t.score)).toFixed(3), '| cells >=0.95:', grid.trials.filter(t => t.score >= 0.95).length, 'of', grid.trials.length, '| spread min/median/max', ...[Math.min, (...a) => a.sort((x, y) => x - y)[a.length >> 1], Math.max].map(f => f(...grid.trials.map(t => t.score)).toFixed(2)));
const gb = Math.max(...grid.trials.map(t => t.score));
const agg = {};
for (const s of cfg.strategies) { agg[s] = []; for (let seed = 1; seed <= cfg.seeds; seed++) { const r = await run(s, 100 + seed * 7); agg[s].push(r); } }
const at = (r, k) => bestSoFar(r.trials)[Math.min(k, r.trials.length) - 1];
const hit = (r) => { const a = r.trials.slice(10); return a.filter(t => t.score >= 0.95).length / a.length; };
const meanS = (r) => { const a = r.trials.slice(10); return a.reduce((x, t) => x + t.score, 0) / a.length; };
const sd = a => { const m = a.reduce((x, y) => x + y, 0) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); };
for (const s of cfg.strategies) { const h = agg[s].map(hit); console.log(NAMES[s].padEnd(7), 'share of trials 11-50 scoring >= 0.95: mean', (h.reduce((a, b) => a + b, 0) / h.length * 100).toFixed(0) + '%', 'sd', (sd(h) * 100).toFixed(0) + '%', '| mean score of those trials', (agg[s].map(meanS).reduce((a, b) => a + b, 0) / agg[s].length).toFixed(3)); }
console.log('\nbest-so-far validation accuracy (mean over', cfg.seeds, 'seeds) at trial 10 / 20 / 30 / 50, and secs per run');
for (const s of cfg.strategies) console.log(NAMES[s].padEnd(7), [10, 20, 30, 50].map(k => (agg[s].reduce((a, r) => a + at(r, k), 0) / agg[s].length).toFixed(3)).join('  '), '| trials', agg[s].map(r => r.trials.length).join(','), '| secs', agg[s].map(r => r.secs.toFixed(1)).join(','));
