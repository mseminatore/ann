import fs from 'node:fs';
import { loadLib, Net, makeData, fillBatch, accuracy, rng, OPT, ACT } from '../src/core.js';
const lib = await loadLib(fs.readFileSync('build/libann.wasm'));
const kind = process.argv[2] || 'spiral';
const data = makeData(kind, 240, 7);
const configs = JSON.parse(process.argv[3] || '{"SGD":0.1,"MOMENTUM":0.05,"ADAGRAD":0.1,"RMSPROP":0.005,"ADAM":0.01}');
const sizes = JSON.parse(process.argv[4] || '[2,16,16,2]');
const STEPS = 4000;
for (const [name, lr] of Object.entries(configs)) {
  const net = new Net(lib, { sizes, act: ACT.TANH, opt: OPT[name], lr, bs: 16, seed: 3 });
  const r = rng(99); let reach95 = null, reach99 = null, ema = null; const t0 = performance.now();
  for (let s = 1; s <= STEPS; s++) {
    fillBatch(lib, data, 16, r);
    const l = net.step(lib.io.bx, lib.io.by, 16); ema = ema == null ? l : ema * 0.98 + l * 0.02;
    if (s % 50 === 0) { const a = accuracy(net, data); if (!reach95 && a >= 0.95) reach95 = s; if (!reach99 && a >= 0.99) reach99 = s; }
  }
  console.log(name.padEnd(9), 'lr', String(lr).padEnd(6), 'final loss', ema.toFixed(4), 'acc', (accuracy(net, data) * 100).toFixed(1) + '%', '95% @', reach95 ?? '-', '99% @', reach99 ?? '-', `${((performance.now() - t0) / STEPS * 1000).toFixed(0)}us/step incl eval`);
  net.free();
}
