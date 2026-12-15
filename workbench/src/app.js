// ================================================================================================
// app: UI for the libann workbench. Everything numeric below comes from calls into the wasm module.
// ================================================================================================
const $ = (s, r = document) => r.querySelector(s);
const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };
const fmt = n => Math.round(n).toLocaleString('en-US');
const pct = (p, d = 0) => (p * 100).toFixed(d) + '%';
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ---- theme colours (read from CSS tokens, so canvases follow light/dark) ---------------------------
const T = {};
const hex = h => { h = h.replace('#', ''); if (h.length === 3) h = h.replace(/./g, '$&$&'); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; };
function readTheme() {
  const s = getComputedStyle(document.documentElement);
  for (const k of ['paper', 'sheet', 'ink', 'ink2', 'rule', 'blue', 'amber', 'pad-bg', 'pad-ink', 'o-sgd', 'o-mom', 'o-ada', 'o-rms', 'o-adam', 'ramp-lo', 'ramp-hi']) {
    const v = s.getPropertyValue('--' + k).trim(); T[k] = v; T['rgb-' + k] = hex(v);
  }
}
readTheme();

// ---- canvas helpers -------------------------------------------------------------------------------------
function fit(c) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return { w, h, dpr };
}

function drawChart(c, series, { xMax, yMin = 1e-3, yMax = 1 }) {
  if (!c.clientWidth) return;
  const { w, h, dpr } = fit(c), g = c.getContext('2d');
  g.clearRect(0, 0, w, h);
  const L = 44 * dpr, R = 8 * dpr, Tp = 8 * dpr, B = 22 * dpr;
  const lo = Math.log10(yMin), hi = Math.log10(yMax);
  const X = x => L + (x / xMax) * (w - L - R);
  const Y = v => Tp + (1 - (Math.log10(clamp(v, yMin, yMax)) - lo) / (hi - lo)) * (h - Tp - B);
  g.font = `${11 * dpr}px ${getComputedStyle(document.body).fontFamily}`;
  g.textBaseline = 'middle'; g.lineWidth = 1;
  for (let e = Math.ceil(lo); e <= hi; e++) {
    const y = Math.round(Y(Math.pow(10, e))) + 0.5;
    g.strokeStyle = T.rule; g.beginPath(); g.moveTo(L, y); g.lineTo(w - R, y); g.stroke();
    g.fillStyle = T.ink2; g.textAlign = 'right'; g.fillText(String(Math.pow(10, e)), L - 6 * dpr, y);
  }
  g.textAlign = 'left'; g.textBaseline = 'alphabetic'; g.fillStyle = T.ink2;
  g.fillText('0', L, h - 5 * dpr);
  g.textAlign = 'right'; g.fillText(`${fmt(xMax)} steps`, w - R, h - 5 * dpr);
  g.lineJoin = 'round'; g.lineCap = 'round';
  for (const s of series) {
    if (s.ys.length < 2) continue;
    g.strokeStyle = s.color; g.lineWidth = 2 * dpr; g.beginPath();
    s.ys.forEach((v, i) => { const px = X(i * s.dx), py = Y(v); i ? g.lineTo(px, py) : g.moveTo(px, py); });
    g.stroke();
    const last = s.ys.length - 1; g.fillStyle = s.color; g.beginPath(); g.arc(X(last * s.dx), Y(s.ys[last]), 3 * dpr, 0, 6.2832); g.fill();
  }
}

// ---- 2D decision-boundary painter (shared by Learn live and the race thumbnails) -----------------------
const bbuf = {};
function paintBoundary(c, net, G, data, dotR) {
  if (!c.clientWidth) return;
  const { w, h, dpr } = fit(c), g = c.getContext('2d');
  let b = bbuf[G];
  if (!b) { const off = document.createElement('canvas'); off.width = off.height = G; b = bbuf[G] = { off, ctx: off.getContext('2d'), img: new ImageData(G, G) }; }
  const D = b.img.data, N = T['rgb-sheet'], B = T['rgb-blue'], A = T['rgb-amber'], K = T['rgb-ink2'];
  for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) {
    const p = net.predict2(-1.2 + (gx + 0.5) / G * 2.4, 1.2 - (gy + 0.5) / G * 2.4);
    const a = 0.88 * Math.pow(Math.abs(p - 0.5) * 2, 0.8), col = p > 0.5 ? B : A, edge = Math.abs(p - 0.5) < 0.03 ? 0.55 : 0, i = (gy * G + gx) * 4;
    for (let k = 0; k < 3; k++) { let v = N[k] * (1 - a) + col[k] * a; v = v * (1 - edge) + K[k] * edge; D[i + k] = v; }
    D[i + 3] = 255;
  }
  b.ctx.putImageData(b.img, 0, 0);
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  g.drawImage(b.off, 0, 0, w, h);
  const r = dotR * dpr;
  for (let i = 0; i < data.n; i++) {
    const x = data.X[i * 2], y = data.X[i * 2 + 1], px = (x + 1.2) / 2.4 * w, py = (1.2 - y) / 2.4 * h;
    const cls = data.y[i], wrong = (net.predict2(x, y) > 0.5) !== (cls === 1);
    g.beginPath(); g.arc(px, py, r, 0, 6.2832);
    g.fillStyle = cls ? T.blue : T.amber; g.fill();
    g.lineWidth = (wrong ? 2 : 1.2) * dpr; g.strokeStyle = wrong ? T.ink : T['pad-bg']; g.stroke();
  }
}

function addPoint(data, x, y, cls) {
  const n = data.n, X = new Float32Array(n * 2 + 2), Y = new Uint8Array(n + 1);
  X.set(data.X); Y.set(data.y); X[n * 2] = x; X[n * 2 + 1] = y; Y[n] = cls;
  data.X = X; data.y = Y; data.n = n + 1;
}

// ---- probability bars ----------------------------------------------------------------------------------
function makeBars(host, labels, wide) {
  host.innerHTML = '';
  const rows = labels.map(l => {
    const r = document.createElement('div'); r.className = 'bar' + (wide ? ' wide' : '');
    r.innerHTML = `<span class="k"></span><span class="t"><span class="f"></span></span><span class="p">0%</span>`;
    r.firstChild.textContent = l; host.appendChild(r); return r;
  });
  return (probs, top) => rows.forEach((r, i) => {
    const p = probs ? probs[i] : 0;
    r.classList.toggle('top', !!probs && i === top);
    r.children[1].firstChild.style.width = (p * 100).toFixed(1) + '%';
    r.children[2].textContent = probs ? pct(p) : '';
  });
}
const argmax = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };

// ---- sketch pad: records strokes on a themed display canvas and on a 112×112 ink canvas ------------------
const R_INK = 112;
class Pad {
  constructor(canvas, brush, onInk) {
    this.c = canvas; this.S = 280; canvas.width = canvas.height = this.S; this.g = canvas.getContext('2d');
    this.ink = document.createElement('canvas'); this.ink.width = this.ink.height = R_INK; this.ig = this.ink.getContext('2d', { willReadFrequently: true });
    this.brush = brush; this.onInk = onInk; this.down = false; this.last = null; this.empty = true; this.anim = 0;
    this.clear();
    const pos = e => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) * this.S / r.width, (e.clientY - r.top) * this.S / r.height]; };
    canvas.addEventListener('pointerdown', e => { e.preventDefault(); this.cancelAnim(); canvas.setPointerCapture(e.pointerId); this.down = true; const p = pos(e); this.last = p; this.seg(p, p); });
    canvas.addEventListener('pointermove', e => { if (!this.down) return; const p = pos(e); this.seg(this.last, p); this.last = p; });
    const up = () => { this.down = false; this.last = null; };
    canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
  }
  clear() {
    this.cancelAnim(); this.empty = true;
    this.g.fillStyle = T['pad-bg']; this.g.fillRect(0, 0, this.S, this.S);
    this.ig.fillStyle = '#000'; this.ig.fillRect(0, 0, R_INK, R_INK);
  }
  seg(a, b) {
    const k = R_INK / this.S;
    for (const [ctx, sc, col] of [[this.g, 1, T['pad-ink']], [this.ig, k, '#fff']]) {
      ctx.strokeStyle = col; ctx.lineWidth = this.brush * sc; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.beginPath(); ctx.moveTo(a[0] * sc, a[1] * sc); ctx.lineTo(b[0] * sc + 0.01, b[1] * sc); ctx.stroke();
    }
    this.empty = false; this.onInk && this.onInk();
  }
  data() {
    const d = this.ig.getImageData(0, 0, R_INK, R_INK).data, out = new Float32Array(R_INK * R_INK);
    for (let i = 0; i < out.length; i++) out[i] = d[i * 4] / 255;
    return out;
  }
  cancelAnim() { if (this.anim) cancelAnimationFrame(this.anim); this.anim = 0; }
  // draws polyline strokes (in a 0..100 box) with jitter; animated unless ms is 0
  play(strokes, ms, jitter) {
    this.clear();
    const m = 44, sc = (this.S - 2 * m) / 100, ang = (Math.random() - 0.5) * 0.28, ca = Math.cos(ang), sa = Math.sin(ang);
    const sx = 0.9 + Math.random() * 0.2, sy = 0.92 + Math.random() * 0.16, ox = (Math.random() - 0.5) * 20, oy = (Math.random() - 0.5) * 10;
    const pts = strokes.map(s => smooth(s.map(([x, y]) => {
      const jx = (Math.random() - 0.5) * jitter, jy = (Math.random() - 0.5) * jitter, X = (x - 50 + jx) * sx, Y = (y - 50 + jy) * sy;
      return [this.S / 2 + (X * ca - Y * sa) * sc + ox, this.S / 2 + (X * sa + Y * ca) * sc + oy];
    })));
    const flat = []; pts.forEach(s => s.forEach((p, i) => flat.push({ p, start: i === 0 })));
    if (!ms) { let prev = null; flat.forEach(f => { this.seg(f.start ? f.p : prev, f.p); prev = f.p; }); return; }
    let i = 0, prev = null; const per = Math.max(1, Math.ceil(flat.length / (ms / 16)));
    const step = () => {
      for (let k = 0; k < per && i < flat.length; k++, i++) { const f = flat[i]; this.seg(f.start ? f.p : prev, f.p); prev = f.p; }
      this.anim = i < flat.length ? requestAnimationFrame(step) : 0;
    };
    step();
  }
}
function smooth(pts, n = 7) {                          // Catmull-Rom through the control points
  if (pts.length < 3) return pts;
  const out = [], P = i => pts[clamp(i, 0, pts.length - 1)];
  for (let i = 0; i < pts.length - 1; i++) for (let t = 0; t < n; t++) {
    const u = t / n, a = P(i - 1), b = P(i), c = P(i + 1), d = P(i + 2), r = [0, 0];
    for (let k = 0; k < 2; k++) r[k] = 0.5 * ((2 * b[k]) + (-a[k] + c[k]) * u + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * u * u + (-a[k] + 3 * b[k] - 3 * c[k] + d[k]) * u * u * u);
    out.push(r);
  }
  out.push(pts[pts.length - 1]); return out;
}

// same pipeline the digit model was trained with: bbox crop, fit longest side to G, centre, supersampled area average
function preprocess(ink, G, SS, gain, thr = 0.12) {
  const R = R_INK; let y0 = R, y1 = -1, x0 = R, x1 = -1;
  for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) if (ink[y * R + x] > thr) { if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x; }
  if (y1 < 0) return null;
  y1++; x1++;
  const h = y1 - y0, w = x1 - x0, s = Math.min(G / h, G / w), offy = (G - h * s) / 2, offx = (G - w * s) / 2, out = new Float32Array(G * G);
  for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
    let acc = 0;
    for (let a = 0; a < SS; a++) {
      const sy = y0 + (i + (a + 0.5) / SS - offy) / s; if (sy < y0 || sy >= y1) continue;
      const row = Math.min(R - 1, Math.floor(sy)) * R;
      for (let b = 0; b < SS; b++) { const sx = x0 + (j + (b + 0.5) / SS - offx) / s; if (sx < x0 || sx >= x1) continue; acc += ink[row + Math.min(R - 1, Math.floor(sx))]; }
    }
    out[i * G + j] = Math.min(1, acc / (SS * SS) * gain);
  }
  return out;
}

function drawGray(canvas, v, G, ink) {                 // paints a G×G intensity map onto a G×G canvas
  const g = canvas.getContext('2d'), img = g.createImageData(G, G), bg = ink ? T['rgb-pad-bg'] : [0, 0, 0], fg = ink ? T['rgb-pad-ink'] : [255, 255, 255];
  for (let i = 0; i < G * G; i++) { const t = v ? v[i] : 0; for (let k = 0; k < 3; k++) img.data[i * 4 + k] = bg[k] + (fg[k] - bg[k]) * t; img.data[i * 4 + 3] = 255; }
  g.putImageData(img, 0, 0);
}

const GLYPHS = {
  0: [[[50, 8], [24, 22], [16, 50], [24, 78], [50, 92], [76, 78], [84, 50], [76, 22], [50, 8]]],
  1: [[[36, 26], [54, 8], [54, 92]]],
  2: [[[22, 30], [34, 12], [58, 8], [76, 22], [72, 42], [24, 90], [80, 90]]],
  3: [[[22, 16], [50, 8], [74, 20], [70, 40], [44, 48], [72, 58], [78, 78], [56, 92], [22, 86]]],
  4: [[[62, 92], [62, 8], [16, 64], [84, 64]]],
  5: [[[74, 10], [32, 10], [26, 46], [52, 42], [74, 56], [76, 78], [56, 92], [24, 84]]],
  6: [[[68, 10], [40, 26], [24, 58], [28, 82], [50, 92], [72, 78], [70, 56], [48, 48], [28, 60]]],
  7: [[[20, 12], [80, 12], [44, 92]]],
  8: [[[50, 48], [26, 34], [32, 14], [50, 8], [68, 14], [74, 34], [50, 48], [24, 66], [28, 86], [50, 92], [72, 86], [76, 66], [50, 48]]],
  9: [[[72, 34], [56, 10], [32, 14], [26, 36], [46, 52], [72, 34], [68, 62], [44, 92]]],
};

// ================================================================================================
const app = { lib: null, tab: 'learn', stepsWin: 0, winT: performance.now(), rate: 0 };

// ---- Learn live ---------------------------------------------------------------------------------------
const learn = {
  cfg: { dataset: 'spiral', layers: 2, width: 12, act: ACT.TANH, opt: OPT.ADAM, lr: 0.03, speed: 16 },
  net: null, data: null, rb: rng(5), seed: 1, steps: 0, ema: null, hist: { ys: [], dx: 10 }, playing: true, brush: 1, acc: 0, frame: 0,
  init() {
    this.plot = $('#lPlot'); this.chart = $('#lChart'); this.read = $('#lRead');
    this.data = makeData(this.cfg.dataset, 200, 11); this.build();
    const sel = (id, fn) => $(id).addEventListener('change', e => { fn(e.target.value); });
    sel('#lData', v => { this.cfg.dataset = v; this.data = makeData(v, 200, 11 + this.seed); this.build(); });
    sel('#lLayers', v => { this.cfg.layers = +v; this.build(); });
    sel('#lWidth', v => { this.cfg.width = +v; this.build(); });
    sel('#lAct', v => { this.cfg.act = +v; this.build(); });
    sel('#lOpt', v => { this.cfg.opt = +v; this.build(); });
    sel('#lLR', v => { this.cfg.lr = +v; this.net.setLR(this.cfg.lr); });
    sel('#lSpeed', v => { this.cfg.speed = +v; });
    $('#lPlay').addEventListener('click', () => { this.playing = !this.playing; $('#lPlay').textContent = this.playing ? 'Pause' : 'Play'; });
    $('#lReset').addEventListener('click', () => { this.seed++; this.build(); });
    const brush = v => { this.brush = v; $('#lBrushB').setAttribute('aria-pressed', v === 1); $('#lBrushA').setAttribute('aria-pressed', v === 0); };
    $('#lBrushB').addEventListener('click', () => brush(1)); $('#lBrushA').addEventListener('click', () => brush(0));
    this.plot.addEventListener('pointerdown', e => {
      const r = this.plot.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width * 2.4 - 1.2, y = 1.2 - (e.clientY - r.top) / r.height * 2.4;
      if (this.data.n < 600) addPoint(this.data, x, y, this.brush);
      this.paint(true);
    });
  },
  build() {
    const c = this.cfg; if (this.net) this.net.free();
    const sizes = [2, ...Array(c.layers).fill(c.width), 2];
    this.net = new Net(app.lib, { sizes, act: c.act, opt: c.opt, lr: c.lr, bs: 16, seed: 100 + this.seed });
    this.rb = rng(7 + this.seed); this.steps = 0; this.ema = null; this.hist = { ys: [], dx: 10 }; this.acc = 0;
    this.paint(true);
  },
  tick() {
    if (this.playing) {
      const L = app.lib, t0 = performance.now(); let n = 0;
      for (; n < this.cfg.speed; n++) {
        fillBatch(L, this.data, 16, this.rb);
        const l = this.net.step(L.io.bx, L.io.by, 16);
        this.ema = this.ema == null ? l : this.ema * 0.97 + l * 0.03;
        this.steps++;
        if (this.steps % this.hist.dx === 0) {
          this.hist.ys.push(this.ema);
          if (this.hist.ys.length > 900) { this.hist.ys = this.hist.ys.filter((_, i) => i % 2 === 0); this.hist.dx *= 2; }
        }
        if ((n & 15) === 15 && performance.now() - t0 > 9) { n++; break; }
      }
      app.stepsWin += n;
    }
    this.frame++;
    if (this.playing || this.frame % 30 === 0) this.paint(false);
  },
  paint(force) {
    if (!this.plot.clientWidth) return;
    if (this.playing || force) paintBoundary(this.plot, this.net, 48, this.data, 4.5);
    if (force || this.frame % 4 === 0) { this.acc = accuracy(this.net, this.data); }
    if (force || this.frame % 3 === 0) {
      drawChart(this.chart, [{ color: T.blue, ys: this.hist.ys, dx: this.hist.dx }], { xMax: Math.max(600, this.steps) });
      this.read.innerHTML = `<span>step <b>${fmt(this.steps)}</b></span><span>loss <b>${this.ema == null ? '…' : this.ema.toFixed(4)}</b></span><span>accuracy <b>${pct(this.acc, 1)}</b></span><span><b>${fmt(this.net.params)}</b> weights</span><span><b>${this.data.n}</b> points</span>`;
    }
    app.params = this.net.params;
  },
};

// ---- Draw a digit -------------------------------------------------------------------------------------
const digit = {
  net: null, pad: null, bars: null, vec: null, probs: null, taught: 0, queued: false,
  init() {
    this.bars = makeBars($('#dBars'), [...'0123456789']);
    this.seen = $('#dSeen');
    this.pad = new Pad($('#dPad'), 22, () => this.queue());
    this.loadModel();
    const chips = $('#dTeach');
    for (let d = 0; d < 10; d++) { const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.textContent = d; b.setAttribute('aria-label', 'Teach: this is a ' + d); b.addEventListener('click', () => this.teach(d)); chips.appendChild(b); }
    $('#dClear').addEventListener('click', () => { this.pad.clear(); this.vec = null; this.probs = null; this.render(); $('#dNote').textContent = ''; });
    $('#dDemo').addEventListener('click', () => { const d = Math.floor(Math.random() * 10); $('#dNote').textContent = ''; this.pad.play(GLYPHS[d], 700, 5); });
    $('#dReset').addEventListener('click', () => { this.loadModel(); this.taught = 0; $('#dNote').innerHTML = 'Original model reloaded from <b>digits.nnb</b>.'; this.predict(); });
    this.pad.play(GLYPHS[5], 0, 0); this.predict();
  },
  loadModel() {
    if (this.net) this.net.free();
    this.net = Net.fromPtr(app.lib, app.lib.loadNet('digits.nnb'));
    $('#dModel').textContent = `Model: ${this.net.sizes.join('-')} network, ${fmt(this.net.params)} weights, loaded from a ${fmt(app.digitsBytes)}-byte file with ann_load_network_binary.`;
  },
  queue() { if (this.queued) return; this.queued = true; requestAnimationFrame(() => { this.queued = false; this.predict(); }); },
  predict() {
    const v = this.pad.empty ? null : preprocess(this.pad.data(), 8, 4, 1.15);
    this.vec = v; this.probs = v ? this.net.predict(v) : null; this.render();
  },
  render() {
    drawGray(this.seen, this.vec, 8, true);
    const top = this.probs ? argmax(this.probs) : -1;
    $('#dVerdict').textContent = this.probs ? `${top}, ${pct(this.probs[top])} sure` : 'Draw a digit';
    this.bars(this.probs, top);
  },
  teach(d) {
    if (!this.vec) { $('#dNote').textContent = 'Draw a digit first, then pick the right answer.'; return; }
    const L = app.lib, x = L.x, before = this.probs[d], r = rng(Date.now() & 0xffff), v = this.vec;
    const bx = L.f32(L.io.bx, 8 * 64), by = L.f32(L.io.by, 80); by.fill(0);
    for (let k = 0; k < 8; k++) {                       // the drawing plus seven slightly shifted/scaled copies
      const dx = k ? Math.floor(r() * 3) - 1 : 0, dy = k ? Math.floor(r() * 3) - 1 : 0, sc = k ? 0.85 + 0.3 * r() : 1;
      for (let y = 0; y < 8; y++) for (let xx = 0; xx < 8; xx++) { const sy = y - dy, sx = xx - dx; bx[k * 64 + y * 8 + xx] = (sy >= 0 && sy < 8 && sx >= 0 && sx < 8) ? Math.min(1, v[sy * 8 + sx] * sc) : 0; }
      by[k * 10 + d] = 1;
    }
    this.net.setLR(0.0007); x.ann_train_begin(this.net.p);
    let steps = 0, p;
    for (let chunk = 0; chunk < 14; chunk++) {          // small steps until the answer flips, to limit side effects
      for (let s = 0; s < 3; s++) { x.ann_train_step(this.net.p, L.io.bx, L.io.by, 8); steps++; }
      p = this.net.predict(v); if (argmax(p) === d && p[d] > 0.6) break;
    }
    x.ann_train_end(this.net.p);
    this.taught++; this.probs = this.net.predict(v); this.render();
    $('#dNote').innerHTML = `Trained <b>${steps}</b> steps on your drawing. Confidence it is a ${d}: <b>${pct(before)}</b> → <b>${pct(this.probs[d])}</b>. ${this.taught > 1 ? this.taught + ' corrections so far.' : ''} Draw other digits to check it still works.`;
  },
};

// ---- Optimizer race -----------------------------------------------------------------------------------------
const LANES = [
  { key: 'ADAM', name: 'Adam', lr: 0.06, color: 'o-adam' },
  { key: 'ADAGRAD', name: 'AdaGrad', lr: 0.3, color: 'o-ada' },
  { key: 'RMSPROP', name: 'RMSProp', lr: 0.02, color: 'o-rms' },
  { key: 'MOMENTUM', name: 'Momentum', lr: 0.02, color: 'o-mom' },
  { key: 'SGD', name: 'SGD', lr: 0.1, color: 'o-sgd' },
];
const RACE_STEPS = 6000;
const race = {
  kind: 'spiral', seed: 7, first: true, speed: 6, playing: true, started: false, nets: [], data: null, r: null, steps: 0, hist: [], ema: [], acc: [], r95: [], frame: 0, done: false,
  init() {
    const host = $('#rLanes');
    this.els = LANES.map(l => {
      const row = document.createElement('div'); row.className = 'lane';
      row.innerHTML = `<canvas aria-hidden="true"></canvas><div><h3><i class="dot" style="background:var(--${l.color})"></i>${l.name}<span class="meta">learning rate ${l.lr}</span></h3><div class="acc"><i style="background:var(--${l.color})"></i></div><div class="meta"></div></div>`;
      host.appendChild(row); return { cv: row.querySelector('canvas'), bar: row.querySelector('.acc i'), meta: row.querySelector('.meta:last-child') };
    });
    $('#rData').addEventListener('change', e => { this.kind = e.target.value; this.build(); });
    $('#rSpeed').addEventListener('change', e => { this.speed = +e.target.value; });
    $('#rPlay').addEventListener('click', () => { if (this.done) return; this.playing = !this.playing; $('#rPlay').textContent = this.playing ? 'Pause' : 'Play'; });
    $('#rRestart').addEventListener('click', () => this.build());
    $('#rSeed').addEventListener('click', () => { this.first = false; this.seed = (this.seed * 31 + 17) % 100003; this.build(); });
  },
  build() {
    this.nets.forEach(n => n.free());
    this.data = makeData(this.kind, 240, this.seed);
    const netSeed = this.first ? 3 : this.seed * 13 + 3;          // the opening run uses the exact seeds the learning rates were tuned on
    this.nets = LANES.map(l => new Net(app.lib, { sizes: [2, 16, 16, 2], act: ACT.TANH, opt: OPT[l.key], lr: l.lr, bs: 16, seed: netSeed }));
    this.r = rng(this.first ? 99 : this.seed * 977 + 1); this.steps = 0; this.done = false; this.playing = true; $('#rPlay').textContent = 'Pause';
    this.hist = LANES.map(() => ({ ys: [], dx: 25 })); this.ema = LANES.map(() => null); this.acc = LANES.map(() => 0); this.r95 = LANES.map(() => null);
    this.sample(); this.paint(true);
  },
  sample() { this.nets.forEach((n, i) => { this.acc[i] = accuracy(n, this.data); if (this.r95[i] == null && this.acc[i] >= 0.95 && this.steps > 0) this.r95[i] = this.steps; }); },
  tick() {
    const L = app.lib;
    if (this.playing && !this.done) {
      for (let s = 0; s < this.speed; s++) {
        fillBatch(L, this.data, 16, this.r);
        this.nets.forEach((n, i) => { const l = n.step(L.io.bx, L.io.by, 16); this.ema[i] = this.ema[i] == null ? l : this.ema[i] * 0.97 + l * 0.03; });
        this.steps++; app.stepsWin += this.nets.length;
        if (this.steps % 25 === 0) { this.hist.forEach((h, i) => h.ys.push(this.ema[i])); this.sample(); }
        if (this.steps >= RACE_STEPS) { this.done = true; this.playing = false; $('#rPlay').textContent = 'Finished'; break; }
      }
    }
    this.frame++;
    if (this.playing || this.frame % 30 === 0) this.paint(false);
  },
  paint(force) {
    if (!$('#rChart').clientWidth) return;
    if (force || this.frame % 3 === 0) {
      drawChart($('#rChart'), LANES.map((l, i) => ({ color: T[l.color], ys: this.hist[i].ys, dx: 25 })), { xMax: Math.max(1000, this.steps) });
      const order = this.r95.map((s, i) => ({ s, i })).filter(o => o.s != null).sort((a, b) => a.s - b.s);
      LANES.forEach((l, i) => {
        const e = this.els[i], rank = order.findIndex(o => o.i === i);
        e.bar.style.width = (this.acc[i] * 100).toFixed(1) + '%';
        const status = this.r95[i] != null ? `<span class="win">${['1st', '2nd', '3rd', '4th', '5th'][rank]}: 95% at step ${fmt(this.r95[i])}</span>` : (this.done ? 'never reached 95%' : 'not at 95% yet');
        e.meta.innerHTML = `accuracy ${pct(this.acc[i], 1)} · loss ${this.ema[i] == null ? '…' : this.ema[i].toFixed(3)}<br>${status}`;
      });
      $('#rRead').innerHTML = `<span>step <b>${fmt(this.steps)}</b> of ${fmt(RACE_STEPS)}</span>`;
    }
    if (force || this.frame % 6 === 0) this.nets.forEach((n, i) => paintBoundary(this.els[i].cv, n, 24, this.data, 1.8));
  },
};

// ---- Fashion ---------------------------------------------------------------------------------------------------
const CLASSES = ['T-shirt / top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'];
const fashion = {
  net: null, imgs: null, labels: null, preds: null, shown: [], sel: -1, pad: null, queued: false,
  init() {
    const raw = b64(FSAMPLES_B64), n = raw.length / 785;
    this.n = n; this.imgs = new Float32Array(n * 784); this.labels = new Uint8Array(n);
    for (let i = 0; i < n; i++) { this.labels[i] = raw[i * 785]; for (let k = 0; k < 784; k++) this.imgs[i * 784 + k] = raw[i * 785 + 1 + k] / 255; }
    this.net = Net.fromPtr(app.lib, app.lib.loadNet('fashion.nnb'));
    const t0 = performance.now();
    this.probs = Array.from({ length: n }, (_, i) => this.net.predict(this.imgs.subarray(i * 784, i * 784 + 784)));
    app.inferUs = (performance.now() - t0) / n * 1000;
    this.preds = this.probs.map(argmax);
    this.correct = this.preds.reduce((s, p, i) => s + (p === this.labels[i] ? 1 : 0), 0);
    this.bars = makeBars($('#fBars'), CLASSES, true); this.skBars = makeBars($('#fSkBars'), CLASSES, true);
    $('#fLegend').innerHTML = `<span>These ${n} samples: <b>${this.correct}</b> correct (${pct(this.correct / n, 1)})</span><span><i></i>wrong prediction</span>`;
    $('#fShuffle').addEventListener('click', () => this.shuffle());
    const mode = sk => { $('#fModeGal').setAttribute('aria-pressed', !sk); $('#fModeSk').setAttribute('aria-pressed', sk); $('#fGallery').hidden = sk; $('#fSketch').hidden = !sk; if (sk) this.sketch(); };
    $('#fModeGal').addEventListener('click', () => mode(false)); $('#fModeSk').addEventListener('click', () => mode(true));
    this.pad = new Pad($('#fPad'), 46, () => { if (this.queued) return; this.queued = true; requestAnimationFrame(() => { this.queued = false; this.sketch(); }); });
    $('#fClear').addEventListener('click', () => { this.pad.clear(); this.sketch(); });
    this.shuffle(true);
  },
  shuffle(first) {
    const idx = []; const per = 5, byClass = Array.from({ length: 10 }, () => []);
    this.labels.forEach((l, i) => byClass[l].push(i));
    byClass.forEach(a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } });
    const picks = first ? byClass.map(a => a.slice(0, per)) : byClass.map(a => a.slice(0, per));
    for (let k = 0; k < per; k++) for (let c = 0; c < 10; c++) idx.push(picks[c][k]);
    this.shown = idx;
    const grid = $('#fGrid'); grid.innerHTML = '';
    idx.forEach(i => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'tile' + (this.preds[i] !== this.labels[i] ? ' wrong' : '');
      b.setAttribute('aria-label', `${CLASSES[this.labels[i]]}, predicted ${CLASSES[this.preds[i]]}`); b.setAttribute('aria-pressed', 'false');
      const c = document.createElement('canvas'); c.width = c.height = 28; drawGray(c, this.imgs.subarray(i * 784, i * 784 + 784), 28, false); b.appendChild(c);
      b.addEventListener('click', () => this.select(i, b)); grid.appendChild(b);
    });
    const firstWrong = idx.find(i => this.preds[i] !== this.labels[i]);
    const start = first && firstWrong != null ? firstWrong : idx[0];
    this.select(start, [...grid.children][idx.indexOf(start)]);
  },
  select(i, btn) {
    this.sel = i; [...$('#fGrid').children].forEach(b => b.setAttribute('aria-pressed', b === btn));
    drawGray($('#fBig'), this.imgs.subarray(i * 784, i * 784 + 784), 28, false);
    const p = this.probs[i], top = this.preds[i], ok = top === this.labels[i];
    $('#fVerdict').textContent = `${CLASSES[top]}, ${pct(p[top])} sure`;
    $('#fTruth').textContent = ok ? 'Correct.' : `Actually a ${CLASSES[this.labels[i]].toLowerCase()}.`;
    this.bars(p, top);
  },
  sketch() {
    const v = this.pad.empty ? null : preprocess(this.pad.data(), 28, 3, 1);
    drawGray($('#fSeen'), v, 28, false);
    const p = v ? this.net.predict(v) : null, top = p ? argmax(p) : -1;
    $('#fSkVerdict').textContent = p ? `${CLASSES[top]}, ${pct(p[top])} sure` : 'Sketch an item';
    this.skBars(p, top);
  },
};

// ---- Hypertuning ---------------------------------------------------------------------------------------------------
// The searches are libann's own ann_hypertune code. Each runs in a background worker with its own copy of the wasm module.
const TUNE = { kind: 'spiral', n: 600, dataSeed: 5, splitSeed: 42, width: 16, layers: 2, act: ACT.TANH, opt: OPT.ADAM, lrMin: 0.0005, lrMax: 0.3, lrSteps: 10, batches: [8, 16, 32, 64, 128], epochs: 120, eps: 0.0001, trials: 50, gridSeed: 3, good: 0.95 };
const SEARCH = [
  { name: 'Grid search', shape: 'square', color: 'ink2' },
  { name: 'Random search', shape: 'circle', color: 'o-rms' },
  { name: 'Bayesian search', shape: 'diamond', color: 'o-ada' },
  { name: 'TPE search', shape: 'tri', color: 'o-mom' },
];

function tuneWorker() {                                // runs inside a Worker; keep it self-contained
  self.onmessage = async e => {
    const m = e.data, f = Math.fround;
    const env = {
      js_now_ms: () => performance.now(), js_write: () => {},
      js_trial: (t, n, score, lr, b, opt, L, w, act, ms) => self.postMessage({ type: 'trial', s: m.s, t, score, lr, b, ms }),
      exp: Math.exp, log: Math.log, pow: Math.pow, tanh: Math.tanh, sin: Math.sin, cos: Math.cos,
      expf: v => f(Math.exp(v)), logf: v => f(Math.log(v)), powf: (a, b) => f(Math.pow(a, b)),
      tanhf: v => f(Math.tanh(v)), sinf: v => f(Math.sin(v)), cosf: v => f(Math.cos(v)),
    };
    try {
      const { instance } = await WebAssembly.instantiate(m.wasm, { env });
      const x = instance.exports, M = x.memory, n = m.n;
      const px = x.shim_malloc(n * 8), py = x.shim_malloc(n * 8), pb = x.shim_malloc(64);
      new Float32Array(M.buffer, px, n * 2).set(m.X);
      const Y = new Float32Array(M.buffer, py, n * 2); Y.fill(0);
      for (let i = 0; i < n; i++) Y[i * 2 + m.y[i]] = 1;
      new Int32Array(M.buffer, pb, m.batches.length).set(m.batches);
      const t0 = performance.now();
      const rc = x.showcase_tune(m.s, m.trials, px, py, n, m.width, m.layers, m.act, m.opt, m.lrMin, m.lrMax, m.lrSteps, pb, m.batches.length, m.epochs, m.eps, m.seed, m.splitSeed);
      self.postMessage({ type: 'done', s: m.s, rc, ms: performance.now() - t0 });
    } catch (err) { self.postMessage({ type: 'error', s: m.s, message: String(err && err.message || err) }); }
  };
}

// accuracy -> colour. A power ramp keeps 70% and 95% visibly apart.
function accColor(a, mix = 0) {
  const lo = T['rgb-ramp-lo'], hi = T['rgb-ramp-hi'], t = Math.pow(clamp((a - 0.5) / 0.5, 0, 1), 2.2), bg = T['rgb-sheet'];
  return [0, 1, 2].map(k => Math.round((lo[k] + (hi[k] - lo[k]) * t) * (1 - mix) + bg[k] * mix));
}
const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;
const lum = c => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

function heatGeom(c, axes) {
  const L = axes ? 50 : 2, B = axes ? 44 : 2, Tp = 2, R = 2, W = c.clientWidth, H = c.clientHeight;
  return { L, Tp, W, H, cw: (W - L - R) / 10, ch: (H - Tp - B) / TUNE.batches.length };
}
const lrU = lr => (Math.log(lr) - Math.log(TUNE.lrMin)) / (Math.log(TUNE.lrMax) - Math.log(TUNE.lrMin));
const lrCol = lr => Math.round(lrU(lr) * (TUNE.lrSteps - 1));
const lrAt = i => Math.exp(Math.log(TUNE.lrMin) + i / (TUNE.lrSteps - 1) * (Math.log(TUNE.lrMax) - Math.log(TUNE.lrMin)));
const lrLabel = v => v.toPrecision(2);

function drawMarker(g, shape, x, y, r, color, ring) {
  g.beginPath();
  if (shape === 'circle') g.arc(x, y, r, 0, 6.2832);
  else if (shape === 'diamond') { g.moveTo(x, y - r * 1.25); g.lineTo(x + r * 1.25, y); g.lineTo(x, y + r * 1.25); g.lineTo(x - r * 1.25, y); g.closePath(); }
  else { g.moveTo(x, y - r * 1.25); g.lineTo(x + r * 1.2, y + r * 0.95); g.lineTo(x - r * 1.2, y + r * 0.95); g.closePath(); }
  g.fillStyle = color; g.fill(); g.lineWidth = ring ? 2 : 1.5; g.strokeStyle = ring ? T.ink : T['pad-bg']; g.stroke();
}

function drawHeat(c, { cells, numbers, axes, dim, dots, hover }) {
  if (!c.clientWidth) return;
  const { dpr } = fit(c), g = c.getContext('2d'), G = heatGeom(c, axes), nb = TUNE.batches.length;
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, G.W, G.H);
  g.font = `11px ${getComputedStyle(document.body).fontFamily}`;
  for (let r = 0; r < nb; r++) for (let k = 0; k < 10; k++) {
    const a = cells[r][k], x = G.L + k * G.cw, y = G.Tp + r * G.ch;
    if (a == null) { g.strokeStyle = T.rule; g.lineWidth = 1; g.strokeRect(x + 1.5, y + 1.5, G.cw - 3, G.ch - 3); continue; }
    const col = accColor(a, dim ? 0.45 : 0);
    g.fillStyle = rgb(col); g.fillRect(x + 0.5, y + 0.5, G.cw - 1, G.ch - 1);
    if (numbers && G.cw > 26) { g.fillStyle = lum(col) > 140 ? '#0E1A26' : '#FFFFFF'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(String(Math.round(a * 100)), x + G.cw / 2, y + G.ch / 2); }
  }
  if (hover) { g.strokeStyle = T.ink; g.lineWidth = 2; g.strokeRect(G.L + hover.k * G.cw + 1.5, G.Tp + hover.r * G.ch + 1.5, G.cw - 3, G.ch - 3); }
  if (axes) {
    g.fillStyle = T.ink2; g.textBaseline = 'middle'; g.textAlign = 'right';
    TUNE.batches.forEach((b, r) => g.fillText(String(b), G.L - 8, G.Tp + (r + 0.5) * G.ch));
    g.save(); g.translate(11, G.Tp + nb * G.ch / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText('batch size', 0, 0); g.restore();
    g.textAlign = 'center'; g.textBaseline = 'top';
    const step = G.cw > 46 ? 1 : 2;
    for (let k = 0; k < 10; k += step) g.fillText(lrLabel(lrAt(k)), G.L + (k + 0.5) * G.cw, G.Tp + nb * G.ch + 7);
    g.fillText('learning rate (log scale)', G.L + 5 * G.cw, G.H - 16);
  }
  if (dots) {
    const rad = Math.max(3.2, Math.min(G.cw, G.ch) * 0.15), S = SEARCH[dots.s];
    dots.trials.forEach((t, i) => {
      const row = TUNE.batches.indexOf(t.b), jit = (((t.t * 37) % 11) / 11 - 0.5) * G.ch * 0.46;
      const x = G.L + (lrU(t.lr) * (TUNE.lrSteps - 1) + 0.5) * G.cw, y = G.Tp + (row + 0.5) * G.ch + jit;
      drawMarker(g, S.shape, x, y, rad, T[S.color], i === dots.trials.length - 1 && dots.latest);
    });
  }
}

function drawStrip(c, trials, K, guidedAt) {
  if (!c.clientWidth) return;
  const { dpr } = fit(c), g = c.getContext('2d'), W = c.clientWidth, cw = (W - 2) / TUNE.trials, ch = 24;
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, c.clientHeight);
  for (let i = 0; i < TUNE.trials; i++) {
    const t = i < K ? trials[i] : null, x = 1 + i * cw;
    if (t) { g.fillStyle = rgb(accColor(t.score)); g.fillRect(x + 0.5, 1, cw - 1, ch); }
    else { g.strokeStyle = T.rule; g.lineWidth = 1; g.strokeRect(x + 1, 1.5, cw - 2, ch - 1); }
  }
  if (guidedAt) {
    const x = 1 + guidedAt * cw; g.strokeStyle = T.ink; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, ch + 7); g.stroke();
    g.fillStyle = T.ink2; g.font = `11.5px ${getComputedStyle(document.body).fontFamily}`; g.textBaseline = 'alphabetic'; g.textAlign = 'left'; g.fillText('guided from here', x + 5, ch + 17);
  } else { g.fillStyle = T.ink2; g.font = `11.5px ${getComputedStyle(document.body).fontFamily}`; g.textBaseline = 'alphabetic'; g.textAlign = 'left'; g.fillText('each square is one trial, in order', 2, ch + 17); }
}

function drawRamp(c) {
  if (!c.clientWidth) return;
  const { dpr } = fit(c), g = c.getContext('2d'), W = c.clientWidth;
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, c.clientHeight);
  const x0 = 0, x1 = W - 1, steps = 40;
  for (let i = 0; i < steps; i++) { g.fillStyle = rgb(accColor(0.5 + 0.5 * i / (steps - 1))); g.fillRect(x0 + i * (x1 - x0) / steps, 0, (x1 - x0) / steps + 1, 10); }
  g.fillStyle = T.ink2; g.font = `11.5px ${getComputedStyle(document.body).fontFamily}`; g.textBaseline = 'alphabetic';
  g.textAlign = 'left'; g.fillText('50% (chance)', 0, 24); g.textAlign = 'right'; g.fillText('100%', x1, 24);
}

// ---- Gaussian-process view helpers ---------------------------------------------------------------------------------
const GP = { gw: 41, gh: 21, xi: 0.01, nInitial: 10 };
const mixc = (a, b, t) => [0, 1, 2].map(k => Math.round(a[k] + (b[k] - a[k]) * clamp(t, 0, 1)));
const gpColors = {                                       // value in [0,1] -> colour, one hue per quantity
  mean: v => accColor(v),
  std: v => mixc(T['rgb-sheet'], T['rgb-ink2'], Math.pow(v, 0.85)),
  ei: v => mixc(T['rgb-sheet'], T['rgb-amber'], Math.pow(v, 0.7)),
};
function gpGeom(c) { const L = 34, B = 26, Tp = 8, R = 3; return { L, B, Tp, R, W: c.clientWidth, H: c.clientHeight, PW: c.clientWidth - L - R, PH: c.clientHeight - Tp - B }; }
function gpAxes(g, G) {
  g.fillStyle = T.ink2; g.font = `11px ${getComputedStyle(document.body).fontFamily}`; g.textBaseline = 'middle'; g.textAlign = 'right';
  TUNE.batches.forEach((b, r) => g.fillText(String(b), G.L - 6, G.Tp + r / (TUNE.batches.length - 1) * G.PH));
  g.textBaseline = 'top';
  [0, 3, 6, 9].forEach((k, i, a) => { g.textAlign = i === 0 ? 'left' : i === a.length - 1 ? 'right' : 'center'; g.fillText(String(parseFloat(lrAt(k).toPrecision(2))), G.L + k / 9 * G.PW + (i === 0 ? -4 : i === a.length - 1 ? 3 : 0), G.Tp + G.PH + 11); });
}
function gpSurface(c, vals, colorFn, scale) {            // vals: gw*gh array, drawn smoothly across the plot area
  const { dpr } = fit(c), g = c.getContext('2d'), G = gpGeom(c);
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, G.W, G.H);
  if (vals) {
    const off = gpSurface.off || (gpSurface.off = document.createElement('canvas')); off.width = GP.gw; off.height = GP.gh;
    const o = off.getContext('2d'), im = o.createImageData(GP.gw, GP.gh);
    for (let i = 0; i < vals.length; i++) { const col = colorFn(clamp(vals[i] / scale, 0, 1)); im.data[i * 4] = col[0]; im.data[i * 4 + 1] = col[1]; im.data[i * 4 + 2] = col[2]; im.data[i * 4 + 3] = 255; }
    o.putImageData(im, 0, 0);
    g.save(); g.beginPath(); g.rect(G.L, G.Tp, G.PW, G.PH); g.clip(); g.imageSmoothingEnabled = true;
    const hx = G.PW / (GP.gw - 1) / 2, hy = G.PH / (GP.gh - 1) / 2;
    g.drawImage(off, G.L - hx, G.Tp - hy, G.PW + 2 * hx, G.PH + 2 * hy); g.restore();
  }
  g.strokeStyle = T.rule; g.lineWidth = 1; g.strokeRect(G.L + 0.5, G.Tp + 0.5, G.PW - 1, G.PH - 1);
  gpAxes(g, G);
  return { g, G };
}
function gpDots(g, G, obs, next) {
  const S = SEARCH[2], r = 4.2, X = u => G.L + u * G.PW, Y = v => G.Tp + v * G.PH;
  obs.forEach((o, i) => drawMarker(g, S.shape, X(o[0]), Y(o[1]), r, T[S.color], false));
  if (next) { g.beginPath(); g.arc(X(next[0]), Y(next[1]), 9, 0, 6.2832); g.lineWidth = 2; g.strokeStyle = T.ink; g.stroke(); }
}
function gpRamp(c, colorFn, a, b) {
  if (!c.clientWidth) return;
  const { dpr } = fit(c), g = c.getContext('2d'), W = c.clientWidth, steps = 40;
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, c.clientHeight);
  for (let i = 0; i < steps; i++) { g.fillStyle = rgb(colorFn(i / (steps - 1))); g.fillRect(i * (W - 1) / steps, 0, (W - 1) / steps + 1, 10); }
  g.strokeStyle = T.rule; g.lineWidth = 1; g.strokeRect(0.5, 0.5, W - 2, 9);
  g.fillStyle = T.ink2; g.font = `11.5px ${getComputedStyle(document.body).fontFamily}`; g.textBaseline = 'alphabetic';
  g.textAlign = 'left'; g.fillText(a, 0, 24); g.textAlign = 'right'; g.fillText(b, W - 1, 24);
}

const tune = {
  view: 'compare', runId: 0, gpCache: new Map(), gpMs: 0, gpNext: 0, started: false, running: false, K: 0, auto: true, replaying: false, replayT0: 0, dirty: true, res: [[], [], [], []], fin: [false, false, false, false], seed: 21,
  mode: 'workers', workers: [], url: null, data: null, hover: null, t0: 0, elapsed: 0, error: '', gotMsg: false, avgMs: 0,
  init() {
    this.data = makeData(TUNE.kind, TUNE.n, TUNE.dataSeed);
    this.panels = [...document.querySelectorAll('.tp')].map(el => ({ s: +el.dataset.s, heat: el.querySelector('.heat'), strip: el.querySelector('.strip'), sum: el.querySelector('.tsum') }));
    $('#tRun').addEventListener('click', () => { if (!this.running) { this.seed += 1; this.run([1, 2, 3]); } });
    $('#tReplay').addEventListener('click', () => { if (this.running) return; this.auto = false; this.replaying = true; this.K = 0; this.replayT0 = performance.now(); this.dirty = true; });
    $('#tK').addEventListener('input', e => { this.auto = false; this.replaying = false; this.K = +e.target.value; this.dirty = true; });
    $('#tViewA').addEventListener('click', () => this.setView('compare'));
    $('#tViewB').addEventListener('click', () => this.setView('gp'));
    const land = $('#tLand');
    const at = e => { const r = land.getBoundingClientRect(), G = heatGeom(land, true), x = e.clientX - r.left - G.L, y = e.clientY - r.top - G.Tp, k = Math.floor(x / G.cw), row = Math.floor(y / G.ch); return (k >= 0 && k < 10 && row >= 0 && row < TUNE.batches.length) ? { k, r: row } : null; };
    const show = e => { this.hover = at(e); this.dirty = true; };
    land.addEventListener('pointermove', show); land.addEventListener('pointerdown', show); land.addEventListener('pointerleave', () => { this.hover = null; this.dirty = true; });
  },
  setView(v) {
    this.view = v; this.dirty = true;
    $('#tCompare').hidden = v !== 'compare'; $('#tGP').hidden = v !== 'gp';
    $('#tViewA').setAttribute('aria-pressed', String(v === 'compare')); $('#tViewB').setAttribute('aria-pressed', String(v === 'gp'));
    this.gpNext = 0; renderHood();
  },
  open() { if (!this.started) { this.started = true; this.run([0, 1, 2, 3]); } this.dirty = true; },
  run(list) {
    this.stop(); this.runId++; this.gpCache.clear();
    list.forEach(s => { this.res[s] = []; this.fin[s] = false; });
    this.active = list; this.running = true; this.auto = true; this.replaying = false; this.K = 0; this.t0 = performance.now(); this.error = ''; this.gotMsg = false; this.dirty = true;
    if (this.mode === 'workers' && typeof Worker !== 'undefined') { try { this.startWorkers(list); return; } catch (e) { /* fall through to the main thread */ } }
    this.mode = 'main';
    this.runMain(list);
  },
  startWorkers(list) {
    this.url = URL.createObjectURL(new Blob(['(' + tuneWorker.toString() + ')()'], { type: 'text/javascript' }));
    this.workers = [];
    const d = this.data;
    for (const s of list) {
      const w = new Worker(this.url);
      w.onmessage = e => { this.gotMsg = true; this.onMsg(e.data); };
      w.onerror = ev => { if (ev.preventDefault) ev.preventDefault(); if (!this.gotMsg && this.mode === 'workers') { this.mode = 'main'; this.stop(); list.forEach(q => { this.res[q] = []; this.fin[q] = false; }); this.runMain(list); } };
      w.postMessage({ ...TUNE, s, wasm: app.wasmBytes, X: d.X, y: d.y, n: d.n, seed: s === 0 ? TUNE.gridSeed : this.seed + s * 17 });
      this.workers.push(w);
    }
  },
  async runMain(list) {                                // fallback: same code on the page's own thread, one search after another
    const L = app.lib, x = L.x, d = this.data, n = d.n;
    for (const s of list) {
      await new Promise(r => setTimeout(r, 40));
      const px = x.shim_malloc(n * 8), py = x.shim_malloc(n * 8), pb = x.shim_malloc(64);
      const M = x.memory; new Float32Array(M.buffer, px, n * 2).set(d.X);
      const Y = new Float32Array(M.buffer, py, n * 2); Y.fill(0); for (let i = 0; i < n; i++) Y[i * 2 + d.y[i]] = 1;
      new Int32Array(M.buffer, pb, TUNE.batches.length).set(TUNE.batches);
      L.onTrial = (t, tot, score, lr, b, opt, lay, w, act, ms) => this.onMsg({ type: 'trial', s, t, score, lr, b, ms });
      const t0 = performance.now();
      const rc = x.showcase_tune(s, TUNE.trials, px, py, n, TUNE.width, TUNE.layers, TUNE.act, TUNE.opt, TUNE.lrMin, TUNE.lrMax, TUNE.lrSteps, pb, TUNE.batches.length, TUNE.epochs, TUNE.eps, s === 0 ? TUNE.gridSeed : this.seed + s * 17, TUNE.splitSeed);
      L.onTrial = null; x.shim_free(px); x.shim_free(py); x.shim_free(pb);
      this.onMsg({ type: 'done', s, rc, ms: performance.now() - t0 });
    }
  },
  stop() { this.workers.forEach(w => w.terminate()); this.workers = []; if (this.url) { URL.revokeObjectURL(this.url); this.url = null; } },
  onMsg(m) {
    if (m.type === 'trial') {
      this.res[m.s].push({ t: m.t, score: m.score, lr: m.lr, b: m.b, ms: m.ms });
      if (this.auto) this.K = Math.max(this.K, m.t);
    } else if (m.type === 'done') {
      this.fin[m.s] = true;
    } else if (m.type === 'error') {
      this.error = m.message; this.fin[m.s] = true;
    }
    this.dirty = true;
    if (this.running && this.active.every(q => this.fin[q])) this.finish();
  },
  finish() {
    this.running = false; this.auto = false; this.K = TUNE.trials; this.elapsed = performance.now() - this.t0; this.stop();
    const g = this.res[0]; this.avgMs = g.length ? g.reduce((a, r) => a + r.ms, 0) / g.length : 0;
    this.dirty = true; renderHood();
  },
  cells() {
    const nb = TUNE.batches.length, c = Array.from({ length: nb }, () => Array(10).fill(null)), m = Array.from({ length: nb }, () => Array(10).fill(null));
    this.res[0].forEach(t => { const r = TUNE.batches.indexOf(t.b), k = lrCol(t.lr); if (r >= 0 && k >= 0 && k < 10) { c[r][k] = t.score; m[r][k] = t; } });
    this.cellTrials = m; return c;
  },
  tick(now) {
    if (this.replaying) {
      const K = Math.min(TUNE.trials, Math.floor((now - this.replayT0) / (this.view === 'gp' ? 320 : 100)));
      if (K !== this.K) { this.K = K; this.dirty = true; }
      if (K >= TUNE.trials) this.replaying = false;
    }
    if (this.dirty) { this.dirty = false; this.paint(); }
    else if (this.view === 'gp' && !this.running && now - (this.lastPre || 0) > 160) {     // warm the cache so scrubbing is instant
      this.lastPre = now;
      for (let k = 0; k <= TUNE.trials; k++) { const K = (this.K + k) % (TUNE.trials + 1); if (K > 0 && !this.gpCache.has(this.gpKey(K))) { this.gpFrame(K); break; } }
    }
  },
  gpKey(K) { return this.runId + ':' + K + ':' + (this.res[2].length > K ? 1 : 0); },
  gpFrame(K) {                                           // the library's GP, evaluated on a grid after the first K Bayesian trials
    const key = this.gpKey(K), hit = this.gpCache.get(key); if (hit) return hit;
    const L = app.lib, x = L.x, nb = TUNE.batches.length, arr = this.res[2], cells = GP.gw * GP.gh;
    const uv = t => [lrU(t.lr), TUNE.batches.indexOf(t.b) / (nb - 1)];
    const obs = arr.slice(0, K).map(t => [...uv(t), t.score]), next = arr[K] ? uv(arr[K]) : null;
    if (!this.gpBuf) this.gpBuf = { o: x.shim_malloc(100 * 3 * 4), out: x.shim_malloc((3 * cells + 8) * 4) };
    const M = x.memory.buffer; new Float32Array(M, this.gpBuf.o, obs.length * 3).set(obs.flat());
    const t0 = performance.now();
    x.showcase_gp(this.gpBuf.o, obs.length, GP.gw, GP.gh, GP.xi, GP.nInitial, next ? next[0] : 0, next ? next[1] : 0, this.gpBuf.out);
    this.gpMs = performance.now() - t0;
    const o = new Float32Array(x.memory.buffer, this.gpBuf.out, 3 * cells + 8).slice();
    const f = { K, obs, next, nextTrial: arr[K] || null, mean: o.subarray(0, cells), std: o.subarray(cells, 2 * cells), ei: o.subarray(2 * cells, 3 * cells), q: o.subarray(3 * cells, 3 * cells + 3), best: o[3 * cells + 3], incumbent: o[3 * cells + 4], ls: [o[3 * cells + 5], o[3 * cells + 6]], noise: o[3 * cells + 7], tuned: obs.length >= GP.nInitial };
    f.eiMax = Math.max(...f.ei, 1e-9);
    if (this.gpCache.size > 80) this.gpCache.clear();
    this.gpCache.set(key, f); return f;
  },
  paint() {
    this.paintControls();
    if (this.view === 'gp') this.paintGP(); else this.paintCompare();
  },
  paintControls() {
    const K = this.K;
    // status + controls
    const names = ['Grid', 'Random', 'Bayesian', 'TPE'];
    $('#tStatus').innerHTML = this.error ? `<span>Something went wrong: ${this.error.replace(/</g, '&lt;')}</span>` : this.running
      ? '<span>Running: ' + names.map((n, s) => `${n} <b>${this.res[s].length}</b>/${TUNE.trials}`).join(' · ') + '</span>'
      : `<span>Finished in <b>${(this.elapsed / 1000).toFixed(1)} s</b> ${this.mode === 'workers' ? 'with four background threads' : 'on the page thread (background threads were unavailable)'}. Average trial: <b>${fmt(this.avgMs)} ms</b>.</span>`;
    const slider = $('#tK'); slider.value = K; $('#tKv').textContent = K; slider.disabled = this.running; $('#tReplay').disabled = this.running; $('#tRun').disabled = this.running;
  },
  paintGP() {
    const K = Math.min(this.K, this.res[2].length), f = K > 0 ? this.gpFrame(K) : null;
    if (!$('#gMean').clientWidth) return;
    const info = f ? { n: f.obs.length, ls: f.ls, noise: f.noise, tuned: f.tuned } : null;
    if (JSON.stringify(info) !== JSON.stringify(this.gpInfo)) { this.gpInfo = info; renderHood(); }
    const obs = f ? f.obs : [], next = f ? f.next : null, nb = TUNE.batches.length;
    // reality: grid search cells over the same axes
    { const c = $('#gReal'), { g, G } = gpSurface(c, null, null, 1), cwid = G.PW / 9, chei = G.PH / (nb - 1);
      g.save(); g.beginPath(); g.rect(G.L, G.Tp, G.PW, G.PH); g.clip();
      this.res[0].forEach(t => { const r = TUNE.batches.indexOf(t.b), k = lrCol(t.lr); if (r < 0 || k < 0 || k > 9) return; g.fillStyle = rgb(accColor(t.score)); g.fillRect(G.L + k * cwid - cwid / 2, G.Tp + r * chei - chei / 2, cwid + 0.5, chei + 0.5); });
      g.restore(); gpDots(g, G, obs, null); }
    { const { g, G } = gpSurface($('#gMean'), f && f.mean, gpColors.mean, 1); gpDots(g, G, obs, next); }
    { const { g, G } = gpSurface($('#gStd'), f && f.std, gpColors.std, 1); gpDots(g, G, obs, next); }
    { const { g, G } = gpSurface($('#gEI'), f && f.ei, gpColors.ei, f ? f.eiMax : 1); gpDots(g, G, obs, next); }
    gpRamp($('#gRampReal'), v => accColor(0.5 + 0.5 * v), '50% (chance)', '100%');
    gpRamp($('#gRampMean'), v => accColor(0.5 + 0.5 * v), '50% or less', '100%');
    gpRamp($('#gRampStd'), v => gpColors.std(v), 'certain', 'no idea');
    gpRamp($('#gRampEI'), v => gpColors.ei(v), 'low', 'its own maximum');
    const st = $('#gStory');
    if (!f) st.innerHTML = this.running ? 'Waiting for the first Bayesian trials…' : 'Move the slider to choose how many trials the model has seen.';
    else if (K < 10) st.innerHTML = `Trial${K > 1 ? 's' : ''} 1 to 10 are random, so nothing is steering yet. This is the model after <b>${K}</b> of them.`;
    else if (f.nextTrial) {
      const n = f.nextTrial, m = f.q[0], sd = f.q[1];
      st.innerHTML = `After <b>${K}</b> trials the best score is <b>${pct(f.best, 1)}</b>. Next it tried learning rate <b>${lrLabel(n.lr)}</b>, batch size <b>${n.b}</b>. The model expected <b>${pct(clamp(m, 0, 1))}</b> there, give or take <b>${pct(sd)}</b>. The trial scored <b>${pct(n.score, 1)}</b>.`;
    } else st.innerHTML = this.running ? `The model after the <b>${K}</b> trials finished so far. Best score <b>${pct(f.best, 1)}</b>.` : `The model after all <b>${K}</b> trials. Best score <b>${pct(f.best, 1)}</b>.`;
  },
  paintCompare() {
    if (!$('#tLand').clientWidth) return;
    const K = this.K, cells = this.cells(), shown = s => this.res[s].slice(0, K);
    drawHeat($('#tLand'), { cells, numbers: true, axes: true, hover: this.hover });
    drawRamp($('#tRamp'));
    drawStrip($('#tStrip0'), this.res[0], K, 0);
    for (const p of this.panels) {
      const arr = shown(p.s);
      drawHeat(p.heat, { cells, dim: true, dots: { s: p.s, trials: arr, latest: this.replaying || this.running } });
      drawStrip(p.strip, this.res[p.s], K, p.s > 1 ? 10 : 0);
      const n95 = arr.filter(t => t.score >= TUNE.good).length, late = arr.slice(10), m95 = late.filter(t => t.score >= TUNE.good).length;
      p.sum.innerHTML = arr.length ? `<b>${n95}</b> of ${arr.length} trials scored 95% or better.` + (late.length ? `<br>Since trial 11: <b>${m95}</b> of ${late.length} (${pct(m95 / late.length)}).` : '') : '&nbsp;';
    }
    // hover readout
    const h = this.hover, t = h && this.cellTrials[h.r][h.k];
    $('#tHover').innerHTML = h ? (t ? `Learning rate <b>${lrLabel(t.lr)}</b>, batch size <b>${t.b}</b>: <b>${pct(t.score, 1)}</b> accurate, trained in ${fmt(t.ms)} ms.` : 'Not tried yet.') : 'Hover or tap a cell for details.';
    // table
    $('#tTable tbody').innerHTML = SEARCH.map((S, s) => {
      const arr = shown(s), best = arr.length ? Math.max(...arr.map(r => r.score)) : null, first = arr.findIndex(r => r.score >= TUNE.good), n95 = arr.filter(r => r.score >= TUNE.good).length, ms = arr.reduce((a, r) => a + r.ms, 0);
      return `<tr><td><i class="g ${S.shape}" style="background:var(--${S.color})"></i>${S.name.replace(' search', '')}</td><td>${best == null ? '–' : pct(best, 1)}</td><td>${first < 0 ? '–' : 'trial ' + (first + 1)}</td><td>${arr.length ? n95 + ' of ' + arr.length : '–'}</td><td>${arr.length ? (ms / 1000).toFixed(1) + ' s' : '–'}</td></tr>`;
    }).join('');
  },
};

// ---- Under the hood: follows the active tab ------------------------------------------------------------------------------
const ACT_NAME = ['NULL', 'SIGMOID', 'RELU', 'LEAKY_RELU', 'TANH', 'SOFTSIGN', 'SOFTMAX'], OPT_NAME = ['SGD', 'MOMENTUM', 'RMSPROP', 'ADAGRAD', 'ADAM'];
const HOOD = {
  learn() {
    const c = learn.cfg, n = learn.net, hid = n.sizes.slice(1, -1), pad = v => String(v).padStart(3);
    return {
      title: 'Under the hood: Learn live',
      rows: [['Network', n.sizes.join('-')], ['Trainable weights', fmt(n.params)], ['Optimizer', OPT_NAME[c.opt].toLowerCase()], ['Learning rate', String(c.lr)], ['Mini-batch size', '16'], ['Training speed', fmt(Math.round(app.rate / 100) * 100) + ' steps per second']],
      note: 'Each frame the page asks the library for a batch of training steps, then asks it to predict a 48 by 48 grid of points to paint the boundary. All the learning happens inside ann_train_step.',
      code: [
        `PNetwork net = ann_make_network(OPT_${OPT_NAME[c.opt]},\n                                LOSS_CATEGORICAL_CROSS_ENTROPY);\nann_add_layer(net,${pad(2)}, LAYER_INPUT,  ACTIVATION_NULL);\n` + hid.map(h => `ann_add_layer(net,${pad(h)}, LAYER_HIDDEN, ACTIVATION_${ACT_NAME[c.act]});`).join('\n') + `\nann_add_layer(net,${pad(2)}, LAYER_OUTPUT, ACTIVATION_SOFTMAX);\nann_set_learning_rate(net, ${c.lr});\nann_set_batch_size(net, 16);`,
        'ann_train_begin(net);\nloss = ann_train_step(net, batch_x, batch_y, 16);  // per mini-batch\nann_predict(net, point, probabilities);          // per boundary pixel',
      ],
    };
  },
  digit() {
    return {
      title: 'Under the hood: Draw a digit',
      rows: [['Network', digit.net.sizes.join('-')], ['Trainable weights', fmt(digit.net.params)], ['Model file', fmt(app.digitsBytes) + ' bytes'], ['Trained with', 'Adam, 30 epochs, 22,255 samples'], ['Held-out accuracy', '99.2% on 360 digits'], ['Correction step', 'learning rate 0.0007, batches of 8']],
      note: 'Cropping and averaging your drawing down to 8 by 8 happens in JavaScript. Everything after that is the library: one forward pass per stroke, and a few ann_train_step calls when you correct it.',
      code: ['PNetwork net = ann_load_network_binary("digits.nnb");\nreal probs[10];\nann_predict(net, pixels, probs);      // 64 inputs\nint digit = ann_class_prediction(probs, 10);', 'ann_set_learning_rate(net, 0.0007);\nann_train_begin(net);\nann_train_step(net, batch_x, batch_y, 8);  // drawing + 7 nudged copies\nann_train_end(net);'],
    };
  },
  race() {
    return {
      title: 'Under the hood: Optimizer race',
      rows: [['Network', '2-16-16-2'], ['Optimizers', 'SGD, Momentum, AdaGrad, RMSProp, Adam'], ['Training', fmt(RACE_STEPS) + ' mini-batches of 16 each'], ['Same start', 'same seed, same initial weights'], ['Learning rates', LANES.map(l => `${l.name} ${l.lr}`).join(', ')]],
      note: 'Only the optimizer argument differs between the five networks. Every ann_train_step call applies the library\'s own update rule for that optimizer.',
      code: ['Optimizer_type opts[] = { OPT_ADAM, OPT_ADAGRAD, OPT_RMSPROP,\n                          OPT_MOMENTUM, OPT_SGD };\nfor (int i = 0; i < 5; i++) {\n    nets[i] = ann_make_network(opts[i],\n                  LOSS_CATEGORICAL_CROSS_ENTROPY);\n    /* same layers and seed, rate from the sweep */\n}', 'for (int i = 0; i < 5; i++)\n    loss[i] = ann_train_step(nets[i], batch_x, batch_y, 16);'],
    };
  },
  tune() {
    if (tune.view === 'gp') { const g = tune.gpInfo; return {
      title: 'Under the hood: Inside Bayesian search',
      rows: [['Surrogate model', 'Gaussian process, squared-exponential kernel'], ['Scores', 'standardized; far from any trial it falls back to the average score'], ['Length scales', g ? (g.tuned ? 'fitted: learning rate ' + g.ls[0].toFixed(2) + ', batch size ' + g.ls[1].toFixed(2) : 'not fitted yet (default 0.30)') : '…'], ['Noise variance', g ? (g.tuned ? 'fitted: ' + g.noise : 'default 0.01') : '…'], ['Each pick', '100 candidates: 50 random, 50 near the best trial'], ['Bar to beat', 'best predicted score at any tried point'], ['Maps drawn from', GP.gw * GP.gh + ' predictions per frame, ' + (tune.gpMs ? fmt(tune.gpMs) + ' ms' : '…')]],
      note: 'These maps call the same gp_fit_hyperparams, gp_predict and gp_expected_improvement the search uses, replaying its fit after each trial. The page only supplies the trial scores and draws the answers. The search itself never draws a map: it scores 100 candidates and keeps the best.',
      code: ['GaussianProcess gp;\ngp_init(&gp, n_dims);                 // learning rate, batch size, ...\nfor (each finished trial)\n    gp_add_observation(&gp, x, score);  // lr and batch size mapped to [0,1]', 'gp_fit_hyperparams(&gp);               // length scales and noise, each pick\ngp_predict(&gp, x, &mean, &variance);\nreal ei = gp_expected_improvement(mean, variance,\n                                  incumbent, 0.01f);'],
    }; }
    return {
      title: 'Under the hood: Hypertuning',
      rows: [['Search space', 'learning rate 0.0005 to 0.3, batch size 8 to 128'], ['Held fixed', '2 hidden layers of 16, tanh, Adam'], ['Each trial', 'a fresh network, 120 epochs, 420 training points'], ['Score', 'accuracy on 180 held-out points'], ['Average trial', tune.avgMs ? fmt(tune.avgMs) + ' ms' : '…'], ['Runs on', tune.mode === 'workers' ? 'four background threads, one module copy each' : 'the page thread']],
      note: 'The four searches are the library\'s own ann_hypertune code. Each reports every finished trial through the progress callback, which is how the page can draw them as they arrive.',
      code: ['hypertune_split_data(inputs, outputs, 0.7f, 1, 42, &split);\nspace.learning_rate_min = 0.0005f;\nspace.learning_rate_max = 0.3f;\nspace.learning_rate_log_scale = 1;\nspace.learning_rate_steps = 10;     // grid only\nspace.batch_sizes[] = { 8, 16, 32, 64, 128 };\noptions.progress_func = on_trial;   // after every trial', 'hypertune_grid_search(&space, ...);       // 10 x 5 = 50 trials\nhypertune_random_search(&space, 50, ...);\nhypertune_bayesian_search(&space, ..., &bayes, ...);\nhypertune_tpe_search(&space, ..., &tpe, ...);'],
    };
  },
  fashion() {
    return {
      title: 'Under the hood: Fashion',
      rows: [['Network', '784-128-10'], ['Trainable weights', fmt(784 * 128 + 128 + 128 * 10 + 10)], ['Model file', '407,132 bytes (mnist-fashion.nnb from the repo)'], ['Test accuracy', '86.98% on 10,000 images'], ['Inference', app.inferUs.toFixed(0) + ' µs per image']],
      note: 'Pixels are divided by 255 and passed straight to ann_predict. Sketches are cropped and scaled to 28 by 28 the same way the digit drawings are.',
      code: ['PNetwork net = ann_load_network_binary("mnist-fashion.nnb");\nreal probs[10];\nann_predict(net, pixels, probs);      // 784 inputs\nint label = ann_class_prediction(probs, 10);', 'real acc = ann_evaluate_accuracy(net, x_test, y_test);  // 0.8698'],
    };
  },
};
let hoodKey = '';
function renderHood() {
  if (!app.lib) return;
  const h = HOOD[app.tab](), key = JSON.stringify(h);
  if (key !== hoodKey) {
    hoodKey = key;
    $('#hTitle').textContent = h.title;
    $('#hDl').innerHTML = h.rows.map(([k, v]) => `<dt>${k}</dt><dd></dd>`).join('');
    [...$('#hDl').children].filter(e => e.tagName === 'DD').forEach((dd, i) => { dd.textContent = h.rows[i][1]; });
    $('#hNote').textContent = h.note; $('#hCode1').textContent = h.code[0]; $('#hCode2').textContent = h.code[1];
  }
}

// ---- boot ---------------------------------------------------------------------------------------------------------
function selectTab(name) {
  app.tab = name;
  document.querySelectorAll('.tab').forEach(t => t.setAttribute('aria-selected', t.dataset.tab === name));
  for (const n of ['learn', 'digit', 'race', 'tune', 'fashion']) $('#p-' + n).hidden = n !== name;
  if (name === 'race' && !race.started) { race.started = true; race.build(); }
  if (name === 'tune') tune.open();
  renderHood();
  requestAnimationFrame(() => { if (name === 'learn') learn.paint(true); if (name === 'race') race.paint(true); if (name === 'digit') digit.predict(); if (name === 'tune') tune.dirty = true; });
}

function updateFacts(now) {
  app.stepsWin = 0;
  const x = app.lib.x;
  if (!app.lastHeap || now - app.lastHeap > 800) {
    app.lastHeap = now; renderHood(); $('#fHeap').textContent = fmt(x.shim_heap_used() / 1024) + ' KB';
    $('#hHeap').textContent = fmt(x.shim_heap_used()) + ' bytes'; $('#hPeak').textContent = fmt(x.shim_heap_peak()) + ' bytes';
  }
}

function frame(now) {
  requestAnimationFrame(frame);
  if (document.hidden || !app.lib) return;
  if (app.tab === 'learn') learn.tick(); else if (app.tab === 'race') race.tick(); else if (app.tab === 'tune') tune.tick(now);
  updateFacts(now);
}

function fatal(e) {
  const f = $('#fatal'); f.hidden = false;
  f.innerHTML = `<b>This page could not start the WebAssembly module.</b> It needs a current browser with WebAssembly enabled, and some embedded viewers block it. Opening the page directly in a desktop or mobile browser should work.<br><span class="cap"></span>`;
  f.querySelector('.cap').textContent = String(e && e.message || e);
  ['#fSize', '#fRate', '#fHeap'].forEach(s => $(s).textContent = '–');
}

function bench(lib) {                                  // raw training throughput, independent of the speed setting
  const net = new Net(lib, { sizes: [2, 12, 12, 2], act: ACT.TANH, opt: OPT.ADAM, lr: 0.01, bs: 16, seed: 1 }), d = makeData('spiral', 200, 1), r = rng(3);
  for (let i = 0; i < 200; i++) { fillBatch(lib, d, 16, r); net.step(lib.io.bx, lib.io.by, 16); }
  const N = 3000, t0 = performance.now();
  for (let i = 0; i < N; i++) { fillBatch(lib, d, 16, r); net.step(lib.io.bx, lib.io.by, 16); }
  const rate = N / ((performance.now() - t0) / 1000); net.free(); return rate;
}

async function boot() {
  try {
    const bytes = b64(WASM_B64);
    app.wasmBytes = bytes;
    app.lib = await loadLib(bytes);
    app.lib.putFile('digits.nnb', b64(DIGITS_B64)); app.lib.putFile('fashion.nnb', b64(FASHION_B64));
    app.digitsBytes = app.lib.x.shim_file_size(app.lib.cstr('digits.nnb'));
    $('#fSize').textContent = Math.round(bytes.length / 1024) + ' KB'; $('#hSize').textContent = fmt(bytes.length) + ' bytes';
    { const imp = app.lib.imports, math = imp.filter(n => /^(exp|log|pow|tanh|sin|cos)f?$/.test(n)).length; $('#hImports').textContent = `${imp.length} (${math} math functions, ${imp.length - math} host hooks)`; }
    app.rate = bench(app.lib); $('#fRate').textContent = fmt(Math.round(app.rate / 100) * 100);
    learn.init(); digit.init(); race.init(); fashion.init(); tune.init();
    document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => selectTab(t.dataset.tab)));
    const retheme = () => { readTheme(); digit.pad && digit.predict(); learn.paint(true); if (race.started) race.paint(true); tune.dirty = true; };
    new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', retheme);
    new ResizeObserver(() => { if (app.tab === 'learn') learn.paint(true); if (app.tab === 'race') race.paint(true); if (app.tab === 'tune') tune.dirty = true; }).observe(document.body);
    selectTab('learn');
    requestAnimationFrame(frame);
    window.__app = { app, learn, digit, race, fashion, tune, preprocess, GLYPHS };
    window.__ready = true;
  } catch (e) { console.error(e); fatal(e); }
}
boot();
