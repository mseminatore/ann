import fs from 'node:fs';
import { loadLib, Net, rng } from '../src/core.js';
const lib = await loadLib(fs.readFileSync('build/libann.wasm'));
const f32 = f => new Float32Array(fs.readFileSync(f).buffer.slice(0));
const Xo = f32('build/digits_X_test_orig.f32'), Xa = f32('build/digits_X_test_aug.f32'), Yt = f32('build/digits_Y_test.f32'), Xtr = f32('build/digits_X_train.f32'), Ytr = f32('build/digits_Y_train.f32');
const arg = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
lib.putFile('digits.nnb', fs.readFileSync('build/digits.nnb'));
const label = i => arg(Yt.subarray(i * 10, i * 10 + 10));

function variants(v, n, r) {
  const out = [Float32Array.from(v)];
  while (out.length < n) {
    const dx = Math.floor(r() * 3) - 1, dy = Math.floor(r() * 3) - 1, sc = 0.85 + 0.3 * r(), o = new Float32Array(64);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const sy = y - dy, sx = x - dx; if (sy >= 0 && sy < 8 && sx >= 0 && sx < 8) o[y * 8 + x] = Math.min(1, v[sy * 8 + sx] * sc); }
    out.push(o);
  }
  return out;
}
function accOn(net, X) { let ok = 0; for (let i = 0; i < 360; i++) ok += arg(net.predict(X.subarray(i * 64, i * 64 + 64))) === label(i); return ok / 360; }

const base = Net.fromPtr(lib, lib.loadNet('digits.nnb'));
const wrong = [];
for (const [name, X] of [['orig', Xo], ['aug', Xa]]) for (let i = 0; i < 360; i++) if (arg(base.predict(X.subarray(i * 64, i * 64 + 64))) !== label(i)) wrong.push({ name, X, i });
console.log('model mistakes found:', wrong.length, '(of 720 held-out samples)');

for (const [LR, STEPS] of [[0.0003, 20], [0.0005, 10], [0.0005, 20], [0.0007, 10], [0.001, 6], [0.001, 10]]) {
  let fixed = 0, dmgO = 0, dmgA = 0, n = 0;
  for (const w of wrong) {
    const net = Net.fromPtr(lib, lib.loadNet('digits.nnb'));
    const v = w.X.subarray(w.i * 64, w.i * 64 + 64), d = label(w.i), r = rng(5);
    const vs = variants(v, 8, r), bx = lib.f32(lib.io.bx, 8 * 64), by = lib.f32(lib.io.by, 80); by.fill(0);
    vs.forEach((vv, k) => { bx.set(vv, k * 64); by[k * 10 + d] = 1; });
    net.setLR(LR); lib.x.ann_train_begin(net.p);
    for (let s = 0; s < STEPS; s++) lib.x.ann_train_step(net.p, lib.io.bx, lib.io.by, 8);
    lib.x.ann_train_end(net.p);
    if (arg(net.predict(v)) === d) fixed++;
    dmgO += accOn(net, Xo); dmgA += accOn(net, Xa); n++; net.free();
  }
  console.log(`lr ${LR} steps ${STEPS}: fixed ${fixed}/${n}; mean accuracy afterwards orig ${(100 * dmgO / n).toFixed(1)}% aug ${(100 * dmgA / n).toFixed(1)}%  (before: ${(100 * accOn(base, Xo)).toFixed(1)}% / ${(100 * accOn(base, Xa)).toFixed(1)}%)`);
}
