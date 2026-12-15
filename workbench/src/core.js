// ---- core: datasets + a thin JS wrapper over libann's C API (compiled to wasm) -------------------
export const OPT = { SGD: 0, MOMENTUM: 1, RMSPROP: 2, ADAGRAD: 3, ADAM: 4 };
export const LOSS = { MSE: 0, XENT: 1 };
export const ACT = { NULL: 0, SIGMOID: 1, RELU: 2, LEAKY: 3, TANH: 4, SOFTSIGN: 5, SOFTMAX: 6 };

export function rng(seed) {                       // mulberry32
  let a = seed >>> 0;
  const r = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  r.normal = () => { let u = 0, v = 0; while (!u) u = r(); v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  return r;
}

// 2D classification sets, coordinates roughly in [-1, 1]; label 0 or 1
export function makeData(kind, n, seed = 1) {
  const r = rng(seed), X = [], y = [];
  const push = (a, b, c) => { X.push(a, b); y.push(c); };
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    if (kind === 'spiral') {
      const t = 0.12 + 0.88 * r(), ang = t * 3.2 * Math.PI + c * Math.PI, rad = t * 0.92;
      push(rad * Math.cos(ang) + 0.035 * r.normal(), rad * Math.sin(ang) + 0.035 * r.normal(), c);
    } else if (kind === 'circles') {
      const rad = (c ? 0.35 : 0.85) * (1 + 0.08 * r.normal()), ang = 2 * Math.PI * r();
      push(rad * Math.cos(ang), rad * Math.sin(ang), c);
    } else if (kind === 'xor') {
      const sx = r() < 0.5 ? -1 : 1, sy = c ? sx : -sx;
      push(sx * (0.15 + 0.7 * r()) + 0.04 * r.normal(), sy * (0.15 + 0.7 * r()) + 0.04 * r.normal(), c);
    } else if (kind === 'moons') {
      const ang = Math.PI * r();
      if (c) push(0.55 * Math.cos(ang) - 0.25 + 0.05 * r.normal(), -0.55 * Math.sin(ang) + 0.25 + 0.05 * r.normal(), c);
      else push(0.55 * Math.cos(ang) + 0.25 + 0.05 * r.normal(), 0.55 * Math.sin(ang) - 0.2 + 0.05 * r.normal(), c);
    } else {                                        // 'blobs'
      push((c ? 0.45 : -0.45) + 0.2 * r.normal(), (c ? 0.35 : -0.35) + 0.2 * r.normal(), c);
    }
  }
  return { X: Float32Array.from(X), y: Uint8Array.from(y), n };
}

// ---- wasm host --------------------------------------------------------------------------------------
export async function loadLib(wasmBytes) {
  let mem, lib; const f = Math.fround, logs = [];
  const env = {
    js_now_ms: () => performance.now(), js_trial: (...a) => { if (lib && lib.onTrial) lib.onTrial(...a); }, js_write: (fd, p, n) => { logs.push(new TextDecoder().decode(new Uint8Array(mem.buffer, p, n))); if (logs.length > 50) logs.shift(); },
    exp: Math.exp, log: Math.log, pow: Math.pow, tanh: Math.tanh, sin: Math.sin, cos: Math.cos,
    expf: v => f(Math.exp(v)), logf: v => f(Math.log(v)), powf: (a, b) => f(Math.pow(a, b)),
    tanhf: v => f(Math.tanh(v)), sinf: v => f(Math.sin(v)), cosf: v => f(Math.cos(v)),
  };
  const { instance, module } = await WebAssembly.instantiate(wasmBytes, { env });
  const x = instance.exports; mem = x.memory;
  lib = {
    x, logs, bytes: wasmBytes.length, imports: WebAssembly.Module.imports(module).map(i => i.name), onTrial: null,
    f32: (p, n) => new Float32Array(mem.buffer, p, n),
    alloc: nfloats => x.shim_malloc(nfloats * 4),
    cstr(s) { const b = new TextEncoder().encode(s + '\0'), p = x.shim_malloc(b.length); new Uint8Array(mem.buffer, p, b.length).set(b); return p; },
    putFile(name, bytes) {
      const np = lib.cstr(name), dp = x.shim_malloc(bytes.length);
      new Uint8Array(mem.buffer, dp, bytes.length).set(bytes);
      x.shim_file_put(np, dp, bytes.length); x.shim_free(dp); x.shim_free(np);
    },
    getFile(name) {
      const np = lib.cstr(name), p = x.shim_file_ptr(np), n = x.shim_file_size(np);
      const out = new Uint8Array(mem.buffer, p, n).slice(); x.shim_free(np); return out;
    },
    loadNet(name) { const np = lib.cstr(name), p = x.ann_load_network_binary(np); x.shim_free(np); return p; },
  };
  lib.io = { inp: lib.alloc(1024), out: lib.alloc(64), bx: lib.alloc(64 * 1024), by: lib.alloc(64 * 16) };
  let vb = null;                                     // cached views (rebuilt if wasm memory grows)
  lib.sync = () => { if (mem.buffer !== vb) { vb = mem.buffer; lib.vin = new Float32Array(vb, lib.io.inp, 1024); lib.vout = new Float32Array(vb, lib.io.out, 64); } };
  lib.sync();
  return lib;
}

export class Net {
  // sizes: [inputs, ...hidden, outputs]; hidden activation `act`; output is softmax with cross-entropy
  constructor(lib, { sizes, act = ACT.TANH, opt = OPT.ADAM, lr = 0.01, bs = 16, seed = 1, loss = LOSS.XENT, outAct = ACT.SOFTMAX, dropout = 0 }) {
    const x = lib.x; this.lib = lib; this.sizes = sizes; this.bs = bs;
    this.p = x.ann_make_network(opt, loss);
    sizes.forEach((n, i) => x.ann_add_layer(this.p, n, i === 0 ? 0 : i === sizes.length - 1 ? 2 : 1, i === 0 ? ACT.NULL : i === sizes.length - 1 ? outAct : act));
    x.ann_set_learning_rate(this.p, lr);
    x.ann_set_batch_size(this.p, bs);
    if (dropout) x.ann_set_dropout(this.p, dropout);
    x.shim_srand(seed);                              // identical seeds give identical initial weights
    x.ann_train_begin(this.p);
    this.steps = 0;
  }
  static fromPtr(lib, p) { const n = Object.create(Net.prototype); n.lib = lib; n.p = p; n.steps = 0; n.sizes = []; for (let i = 0, c = lib.x.ann_get_layer_count(p); i < c; i++) n.sizes.push(lib.x.ann_get_layer_nodes(p, i)); return n; }
  get params() { let s = 0; for (let i = 1; i < this.sizes.length; i++) s += (this.sizes[i - 1] + 1) * this.sizes[i]; return s; }
  step(bxPtr, byPtr, bs) { this.steps++; return this.lib.x.ann_train_step(this.p, bxPtr, byPtr, bs); }
  setLR(lr) { this.lib.x.ann_set_learning_rate(this.p, lr); }
  predict(v) {
    const { x, f32, io } = this.lib, nin = this.sizes[0], nout = this.sizes[this.sizes.length - 1];
    f32(io.inp, nin).set(v); x.ann_predict(this.p, io.inp, io.out);
    return f32(io.out, nout).slice();
  }
  predict2(a, b) {                                   // fast path for 2-input nets; returns P(class 1)
    const L = this.lib; L.sync(); L.vin[0] = a; L.vin[1] = b;
    L.x.ann_predict(this.p, L.io.inp, L.io.out); L.sync(); return L.vout[1];
  }
  free() { if (this.p) this.lib.x.ann_free_network(this.p); this.p = 0; }
}

// Fills the shared batch buffers with `bs` random samples of a 2D dataset (one-hot targets)
export function fillBatch(lib, data, bs, r) {
  const bx = lib.f32(lib.io.bx, bs * 2), by = lib.f32(lib.io.by, bs * 2); by.fill(0);
  for (let i = 0; i < bs; i++) {
    const k = Math.floor(r() * data.n);
    bx[i * 2] = data.X[k * 2]; bx[i * 2 + 1] = data.X[k * 2 + 1]; by[i * 2 + data.y[k]] = 1;
  }
}

export function accuracy(net, data) {
  let ok = 0;
  for (let i = 0; i < data.n; i++) ok += ((net.predict2(data.X[i * 2], data.X[i * 2 + 1]) > 0.5) === (data.y[i] === 1)) ? 1 : 0;
  return ok / data.n;
}
