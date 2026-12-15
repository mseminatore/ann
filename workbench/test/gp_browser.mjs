import { expect } from './lib/expect.mjs';
import { launch, PAGE_URL } from './lib/browser.mjs';
const OUT = process.argv[2] || 'build/shots';
const browser = await launch();
const errs = [];
for (const [name, vp, scheme] of [['desk-light', { width: 1200, height: 1000 }, 'light'], ['desk-dark', { width: 1200, height: 1000 }, 'dark'], ['phone', { width: 400, height: 900 }, 'light']]) {
  const ctx = await browser.newContext({ viewport: vp, colorScheme: scheme });
  const page = await ctx.newPage(); page.on('pageerror', e => errs.push(e.message)); page.on('console', m => { if (m.type() === 'error' && !/ERR_TUNNEL|Failed to load/.test(m.text())) errs.push(m.text()); });
  await page.goto(PAGE_URL); await page.waitForFunction(() => window.__ready === true);
  await page.click('#tab-tune'); await page.waitForFunction(() => !__app.tune.running, null, { timeout: 120000 });
  await page.click('#tViewB'); await page.waitForTimeout(400);
  if (name === 'desk-light') {
    const info = await page.evaluate(() => { const t = __app.tune, out = []; for (const K of [5, 10, 11, 20, 35, 50]) { const t0 = performance.now(); const f = t.gpFrame(K); const ms = performance.now() - t0; out.push({ K, ms: +ms.toFixed(1), best: +f.best.toFixed(3), mean: [Math.min(...f.mean), Math.max(...f.mean)].map(v => +v.toFixed(2)), std: [Math.min(...f.std), Math.max(...f.std)].map(v => +v.toFixed(2)), eiMax: +f.eiMax.toFixed(4), q: [...f.q].map(v => +v.toFixed(3)), next: f.nextTrial && [f.nextTrial.lr.toFixed(4), f.nextTrial.b, f.nextTrial.score.toFixed(3)] }); } return out; });
    console.log(JSON.stringify(info, null, 1).replace(/\n\s+/g, ' '));
    // 1. does the library GP agree with an independent JS implementation (standardized scores, fitted length scales and noise)?
    const chk = await page.evaluate(() => {
      const t = __app.tune, K = 30, f = t.gpFrame(K), obs = f.obs, ls = f.ls, nv = f.noise;
      const k = (a, b) => Math.exp(-0.5 * ((a[0] - b[0]) ** 2 / ls[0] ** 2 + (a[1] - b[1]) ** 2 / ls[1] ** 2));
      const n = obs.length, ym = obs.reduce((s, o) => s + o[2], 0) / n, vv0 = obs.reduce((s, o) => s + (o[2] - ym) ** 2, 0) / n, ysc = vv0 > 1e-12 ? Math.sqrt(vv0) : 1;
      const A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => k(obs[i], obs[j]) + (i === j ? nv : 0)));
      const solve = (A, b) => { const n = b.length, M = A.map((r, i) => [...r, b[i]]); for (let i = 0; i < n; i++) { let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r; [M[i], M[p]] = [M[p], M[i]]; for (let r = i + 1; r < n; r++) { const m = M[r][i] / M[i][i]; for (let c = i; c <= n; c++) M[r][c] -= m * M[i][c]; } } const x = Array(n); for (let i = n - 1; i >= 0; i--) { let s = M[i][n]; for (let c = i + 1; c < n; c++) s -= M[i][c] * x[c]; x[i] = s / M[i][i]; } return x; };
      const al = solve(A, obs.map(o => (o[2] - ym) / ysc));
      let worst = 0; const gw = 41, gh = 21;
      for (const [i, j] of [[3, 4], [20, 10], [35, 15], [10, 2], [38, 19]]) {
        const x = [i / (gw - 1), j / (gh - 1)], ks = obs.map(o => k(x, o)), m = ym + ysc * ks.reduce((s, v, q) => s + v * al[q], 0), vv = solve(A, ks), var_ = ysc * ysc * Math.max(1 - ks.reduce((s, v, q) => s + v * vv[q], 0), 1e-10);
        worst = Math.max(worst, Math.abs(m - f.mean[j * gw + i]), Math.abs(Math.sqrt(var_) - f.std[j * gw + i]));
      }
      return { worst, ls: [...ls].map(v => +v.toFixed(3)), noise: nv };
    });
    expect(chk.worst < 5e-3, 'library GP matches an independent implementation');
    console.log('library GP vs independent JS GP, max |difference| in mean and std at 5 grid points:', chk.worst.toExponential(2), '| fitted length scales', chk.ls, 'noise', chk.noise);
    // 2. is the page's rebuilt model the one the search used? Each guided pick (trials 11+) was the best of 100 candidates under it,
    //    so its expected improvement should rank high among all map cells (a different model would rank them near the middle).
    const rank = await page.evaluate(() => {
      const t = __app.tune, gw = 41, gh = 21, pr = [];
      for (let K = 10; K < 50; K++) {
        const f = t.gpFrame(K), n = f.next, ei = [...f.ei].sort((a, b) => a - b), q = f.q[2];
        pr.push(ei.filter(v => v <= q).length / ei.length);
      }
      pr.sort((a, b) => a - b);
      return { median: pr[pr.length >> 1], p10: pr[Math.floor(pr.length * 0.1)], mean: pr.reduce((a, b) => a + b, 0) / pr.length, n: pr.length };
    });
    expect(rank.median > 0.8, 'the rebuilt model ranks the search\'s own picks high (median EI percentile above 0.8)');
    console.log('EI percentile of the 40 guided picks among all map cells: median', rank.median.toFixed(2), '| 10th percentile', rank.p10.toFixed(2), '| mean', rank.mean.toFixed(2), '(random would be about 0.50)');
  }
  for (const K of [7, 23, 50]) { await page.evaluate(k => { const t = __app.tune; t.auto = false; t.K = k; t.dirty = true; }, K); await page.waitForTimeout(250); if (name !== 'phone' || K === 23) await page.locator('#tGP').screenshot({ path: `${OUT}/${name}-${K}.png` }); }
  console.log(name, 'story:', (await page.textContent('#gStory')).trim().slice(0, 200), '| overflow:', await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1));
  await ctx.close();
}
await browser.close(); if (errs.length) console.log('ERRORS: ' + errs.join(' || ')); expect(errs.length === 0, 'no page errors');
