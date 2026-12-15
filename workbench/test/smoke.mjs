import { expect } from './lib/expect.mjs';
import { load } from './host.mjs';
const { x, mem, mod } = await load();
console.log('imports:', WebAssembly.Module.imports(mod).map(i => i.name).join(' '));
const ex = Object.keys(x).filter(k => k.startsWith('ann_') || k.startsWith('tensor_') || k.startsWith('shim_'));
console.log(ex.length, 'exports, e.g.', ex.slice(0, 12).join(' '));

// XOR via the real libann API: 2-8-1 sigmoid net, Adam, MSE
const OPT_ADAM = 4, LOSS_MSE = 0, LAYER_INPUT = 0, LAYER_HIDDEN = 1, LAYER_OUTPUT = 2;
const ACT_NULL = 0, ACT_SIGMOID = 1, ACT_TANH = 4;
x.shim_srand(7);
const net = x.ann_make_network(OPT_ADAM, LOSS_MSE);
console.log('net ptr', net);
console.log('add', x.ann_add_layer(net, 2, LAYER_INPUT, ACT_NULL), x.ann_add_layer(net, 8, LAYER_HIDDEN, ACT_TANH), x.ann_add_layer(net, 1, LAYER_OUTPUT, ACT_SIGMOID));
x.ann_set_learning_rate(net, 0.05);
x.ann_set_batch_size(net, 4);
const inp = x.shim_malloc(4 * 8), tgt = x.shim_malloc(4 * 4), out = x.shim_malloc(4 * 4);
new Float32Array(mem.buffer, inp, 8).set([0,0, 0,1, 1,0, 1,1]);
new Float32Array(mem.buffer, tgt, 4).set([0, 1, 1, 0]);
console.log('train_begin', x.ann_train_begin(net));
let loss;
const t0 = performance.now();
for (let i = 0; i < 3000; i++) loss = x.ann_train_step(net, inp, tgt, 4);
const dt = performance.now() - t0;
x.ann_train_end(net);
console.log('final loss', loss.toFixed(5), `(${(dt/3000*1000).toFixed(1)} us/step)`);
for (const [a, b] of [[0,0],[0,1],[1,0],[1,1]]) {
  new Float32Array(mem.buffer, inp, 2).set([a, b]);
  x.ann_predict(net, inp, out);
  console.log(`XOR(${a},${b}) =`, new Float32Array(mem.buffer, out, 1)[0].toFixed(3));
}
const before = x.shim_heap_used();
for (let i = 0; i < 2000; i++) x.ann_train_step(net, inp, tgt, 4);
console.log('heap used before/after 2000 more steps:', before, x.shim_heap_used(), '(leak check)');
for (const [a, b] of [[0,0],[0,1],[1,0],[1,1]]) {
  new Float32Array(mem.buffer, inp, 2).set([a, b]); x.ann_predict(net, inp, out);
  expect(Math.abs(new Float32Array(mem.buffer, out, 1)[0] - (a ^ b)) < 0.1, `XOR(${a},${b}) learned`);
}
expect(x.shim_heap_used() === before, 'no heap growth while training');
