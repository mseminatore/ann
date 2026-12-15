import { expect } from './lib/expect.mjs';
import { launch, PAGE_URL } from './lib/browser.mjs';
const browser = await launch();
const page = await (await browser.newContext({ viewport: { width: 1200, height: 900 } })).newPage();
await page.goto(PAGE_URL); await page.waitForFunction(() => window.__ready === true);
const r = await page.evaluate(() => {
  const { digit, GLYPHS } = window.__app; let ok = 0, n = 0, bare = 0, bn = 0; const miss = {};
  for (let d = 0; d < 10; d++) for (let t = 0; t < 20; t++) {
    digit.pad.play(GLYPHS[d], 0, 6); digit.predict(); const p = digit.probs; let top = 0; for (let i = 1; i < 10; i++) if (p[i] > p[top]) top = i;
    n++; if (top === d) ok++; else miss[d + '>' + top] = (miss[d + '>' + top] || 0) + 1;
  }
  for (let t = 0; t < 40; t++) {            // bare vertical strokes with random tilt, as a finger would draw a 1
    const x = 45 + Math.random() * 10, tilt = (Math.random() - 0.5) * 24;
    digit.pad.play([[[x + tilt / 2, 8], [x - tilt / 2, 92]]], 0, 2); digit.predict();
    const p = digit.probs; let top = 0; for (let i = 1; i < 10; i++) if (p[i] > p[top]) top = i; bn++; if (top === 1) bare++;
  }
  return { glyph: ok / n, miss, bare: bare / bn };
});
console.log('glyph accuracy', (r.glyph * 100).toFixed(1) + '%', 'misses', JSON.stringify(r.miss), '| bare-line "1" accuracy', (r.bare * 100).toFixed(1) + '%');
await browser.close();
expect(r.glyph >= 0.94, 'hand-drawn glyphs read at 94% or better');
expect(r.bare >= 0.97, 'bare vertical strokes read as 1');
