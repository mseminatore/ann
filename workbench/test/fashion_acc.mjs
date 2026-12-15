import { expect } from './lib/expect.mjs';
import fs from 'node:fs';
import { load } from './host.mjs';
const { x, mem, log } = await load();

// 1) register the model file in the wasm in-memory FS, then load via the real library API
const nnb = fs.readFileSync(new URL('../../data/mnist-fashion.nnb', import.meta.url));
const put = (name, bytes) => {
  const nameP = x.shim_malloc(name.length + 1);
  new Uint8Array(mem.buffer, nameP, name.length + 1).set([...Buffer.from(name + '\0')]);
  const dataP = x.shim_malloc(bytes.length);
  new Uint8Array(mem.buffer, dataP, bytes.length).set(bytes);
  x.shim_file_put(nameP, dataP, bytes.length);
  x.shim_free(dataP);
  return nameP;
};
const nameP = put('fashion.nnb', nnb);
const net = x.ann_load_network_binary(nameP);
console.log('loaded net ptr', net, '| lib said:', JSON.stringify(log.join('').replace(/\x1b\[[0-9;]*m/g, '')));
const nl = x.ann_get_layer_count(net);
console.log('layers:', Array.from({ length: nl }, (_, i) => x.ann_get_layer_nodes(net, i)).join('-'),
  'activations:', Array.from({ length: nl }, (_, i) => x.ann_get_layer_activation(net, i)).join(','));

// 2) evaluate on the 10k test images
const lines = fs.readFileSync(new URL('../../data/fashion-mnist_test.csv', import.meta.url), 'utf8').trim().split('\n').slice(1);
const inP = x.shim_malloc(784 * 4), outP = x.shim_malloc(10 * 4);
let ok = 0; const t0 = performance.now();
for (const ln of lines) {
  const parts = ln.split(',');
  const label = +parts[0];
  const v = new Float32Array(mem.buffer, inP, 784);
  for (let i = 0; i < 784; i++) v[i] = parts[i + 1] / 255;
  x.ann_predict(net, inP, outP);
  const o = new Float32Array(mem.buffer, outP, 10);
  let best = 0; for (let i = 1; i < 10; i++) if (o[i] > o[best]) best = i;
  if (best === label) ok++;
}
console.log(`accuracy ${(100 * ok / lines.length).toFixed(2)}% on ${lines.length} images, ${((performance.now() - t0) / lines.length * 1000).toFixed(1)} us/inference`);
expect(Math.abs(100 * ok / lines.length - 86.98) < 0.005, 'Fashion-MNIST accuracy is 86.98% (the figure in the library README)');
