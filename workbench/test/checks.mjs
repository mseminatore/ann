import { expect } from './lib/expect.mjs';
import fs from 'node:fs';
import { loadLib, Net, makeData, fillBatch, rng, OPT, ACT } from '../src/core.js';
const lib = await loadLib(fs.readFileSync('build/libann.wasm'));

// 1) identical seeds => identical initial weights across optimizers (fair race)
const probe = [[0.3, -0.4], [-0.8, 0.1], [0.5, 0.5]];
const nets = ['SGD', 'ADAM', 'RMSPROP'].map(k => new Net(lib, { sizes: [2, 16, 16, 2], opt: OPT[k], seed: 3 }));
console.log('same init across optimizers:', probe.every(([a, b]) => nets.every(n => n.predict2(a, b) === nets[0].predict2(a, b))));
const other = new Net(lib, { sizes: [2, 16, 16, 2], opt: OPT.ADAM, seed: 4 });
console.log('different seed differs:', other.predict2(0.3, -0.4) !== nets[0].predict2(0.3, -0.4));

// 2) loading a trained model then ann_train_begin must NOT re-randomise weights
lib.putFile('digits.nnb', fs.readFileSync('assets/digits.nnb'));
const p = lib.loadNet('digits.nnb'); const dn = Net.fromPtr(lib, p);
const Xo = new Float32Array(fs.readFileSync('test/fixtures/digits_X_test_orig.f32').buffer.slice(0));
const Yt = new Float32Array(fs.readFileSync('test/fixtures/digits_Y_test.f32').buffer.slice(0));
const arg = a => a.indexOf(Math.max(...a));
const acc = () => { let ok = 0; for (let i = 0; i < 360; i++) ok += arg(Array.from(dn.predict(Xo.subarray(i * 64, i * 64 + 64)))) === arg(Array.from(Yt.subarray(i * 10, i * 10 + 10))); return ok / 360; };
const acc0 = acc(); console.log('digits net', dn.sizes.join('-'), 'acc before train_begin', acc0.toFixed(4));
lib.x.ann_train_begin(p);
console.log('acc after train_begin       ', acc().toFixed(4), '(should be unchanged)');
expect(acc0 >= 0.99, 'digit model scores 99% or better on the held-out digits');
expect(acc() === acc0, 'ann_train_begin keeps loaded weights');
