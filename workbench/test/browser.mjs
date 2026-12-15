import { expect } from './lib/expect.mjs';
import { launch, PAGE_URL } from './lib/browser.mjs';

const browser = await launch();
const errors = [];
async function open(w, h, scheme) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, colorScheme: scheme, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') errors.push(`[${w}x${h} ${scheme}] ${m.type()}: ${m.text()}`); });
  page.on('pageerror', e => errors.push(`[${w}x${h} ${scheme}] PAGEERROR: ${e.message}`));
  await page.goto(PAGE_URL);
  await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
  return page;
}

const page = await open(1200, 900, 'light');
console.log('loaded. facts:', await page.$$eval('#facts b', els => els.map(e => e.textContent).join(' | ')));
await page.waitForTimeout(2500);
console.log('learn readout:', (await page.textContent('#lRead')).replace(/\s+/g, ' '));
await page.screenshot({ path: 'build/shots/learn_light.png', fullPage: true });

// ---- digit pipeline test: draw every glyph with jitter through the real pad + preprocess + wasm net
const res = await page.evaluate(() => {
  const { digit, GLYPHS } = window.__app; const out = {}; let ok = 0, n = 0;
  for (let d = 0; d < 10; d++) {
    out[d] = [];
    for (let t = 0; t < 12; t++) {
      digit.pad.play(GLYPHS[d], 0, 6); digit.predict();
      const p = digit.probs; let top = 0; for (let i = 1; i < 10; i++) if (p[i] > p[top]) top = i;
      out[d].push(top); n++; if (top === d) ok++;
    }
  }
  return { out, acc: ok / n };
});
console.log('digit glyph accuracy through browser pipeline:', (res.acc * 100).toFixed(1) + '%');
for (const d in res.out) console.log(' ', d, '->', res.out[d].join(''));

await browser.close();
console.log(errors.length ? 'CONSOLE ISSUES:\n' + errors.join('\n') : 'no console errors');
