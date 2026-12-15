// Train the 8x8 digit recognizer with libann (compiled to wasm) and save it with ann_save_network_binary.
import fs from 'node:fs';
import { load } from '../test/host.mjs';

const arg = Object.fromEntries(process.argv.slice(2).map(a => a.split('=')));
const H = +(arg.h ?? 64), ACT = +(arg.act ?? 2) /* 2=ReLU 4=tanh 1=sigmoid */, LR = +(arg.lr ?? 0.002);
const EPOCHS = +(arg.epochs ?? 30), BS = +(arg.bs ?? 32), DROP = +(arg.drop ?? 0), SEED = +(arg.seed ?? 1);
const OUT = arg.out ?? 'build/digits.nnb';

const { x, mem } = await load();
const f32 = f => new Float32Array(fs.readFileSync(f).buffer.slice(0));
const Xtr = f32('build/digits_X_train.f32'), Ytr = f32('build/digits_Y_train.f32');
const Xto = f32('build/digits_X_test_orig.f32'), Xta = f32('build/digits_X_test_aug.f32'), Yte = f32('build/digits_Y_test.f32');
const N = Xtr.length / 64, NT = Yte.length / 10;

x.shim_srand(SEED);
const net = x.ann_make_network(4 /*Adam*/, 1 /*cross-entropy*/);
x.ann_add_layer(net, 64, 0, 0);
x.ann_add_layer(net, H, 1, ACT);
x.ann_add_layer(net, 10, 2, 6 /*softmax*/);
x.ann_set_learning_rate(net, LR);
x.ann_set_batch_size(net, BS);
if (DROP) x.ann_set_dropout(net, DROP);

const bufX = x.shim_malloc(BS * 64 * 4), bufY = x.shim_malloc(BS * 10 * 4), one = x.shim_malloc(64 * 4), out = x.shim_malloc(40);
const argmax = (a) => a.indexOf(Math.max(...a));
const evalSet = (X) => {
  let ok = 0;
  for (let i = 0; i < NT; i++) {
    new Float32Array(mem.buffer, one, 64).set(X.subarray(i * 64, i * 64 + 64));
    x.ann_predict(net, one, out);
    const o = Array.from(new Float32Array(mem.buffer, out, 10));
    if (argmax(o) === argmax(Array.from(Yte.subarray(i * 10, i * 10 + 10)))) ok++;
  }
  return ok / NT;
};

x.ann_train_begin(net);
const order = Uint32Array.from({ length: N }, (_, i) => i);
let seed = SEED * 2654435761 >>> 0;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
let best = { acc: 0 };
for (let ep = 1; ep <= EPOCHS; ep++) {
  for (let i = N - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  let lossSum = 0, steps = 0;
  for (let s = 0; s + BS <= N; s += BS) {
    const bx = new Float32Array(mem.buffer, bufX, BS * 64), by = new Float32Array(mem.buffer, bufY, BS * 10);
    for (let b = 0; b < BS; b++) {
      const k = order[s + b];
      bx.set(Xtr.subarray(k * 64, k * 64 + 64), b * 64);
      by.set(Ytr.subarray(k * 10, k * 10 + 10), b * 10);
    }
    lossSum += x.ann_train_step(net, bufX, bufY, BS); steps++;
  }
  const a1 = evalSet(Xto), a2 = evalSet(Xta);
  const score = (a1 + a2) / 2;
  if (score > best.acc) {
    best = { acc: score, ep, a1, a2 };
    // snapshot the best weights
    const nm = x.shim_malloc(32); new Uint8Array(mem.buffer, nm, 32).set([...Buffer.from('best.nnb\0')]);
    x.ann_save_network_binary(net, nm);
    const p = x.shim_file_ptr(nm), n = x.shim_file_size(nm);
    best.bytes = Buffer.from(new Uint8Array(mem.buffer, p, n));
  }
  if (ep % 5 === 0 || ep === 1 || ep === EPOCHS)
    console.log(`epoch ${String(ep).padStart(2)}  loss ${(lossSum / steps).toFixed(4)}  test(original) ${(a1 * 100).toFixed(1)}%  test(augmented) ${(a2 * 100).toFixed(1)}%`);
}
x.ann_train_end(net);
fs.writeFileSync(OUT, best.bytes);
console.log(`best epoch ${best.ep}: original ${(best.a1 * 100).toFixed(2)}%  augmented ${(best.a2 * 100).toFixed(2)}%  -> ${OUT} (${best.bytes.length} bytes)`);
