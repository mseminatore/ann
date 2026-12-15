import { expect } from './lib/expect.mjs';
import { launch, PAGE_URL } from './lib/browser.mjs';
const browser = await launch();
const ctx = await browser.newContext({ viewport: { width: 1200, height: 900 } });
const page = await ctx.newPage(); const errs = [];
page.on('pageerror', e => errs.push(e.message)); page.on('console', m => { if (m.type() === 'error' && !/ERR_TUNNEL|Failed to load/.test(m.text())) errs.push(m.text()); });
await page.goto(PAGE_URL);
await page.waitForFunction(() => window.__ready === true);
console.log('facts:', await page.$$eval('#facts b', e => e.map(x => x.textContent).join(' | ')));

// Learn: tap to add points
const n0 = await page.evaluate(() => __app.learn.data.n);
const box = await page.locator('#lPlot').boundingBox();
await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.5);
await page.click('#lBrushA'); await page.mouse.click(box.x + box.width * 0.2, box.y + box.height * 0.2);
console.log('learn: points', n0, '->', await page.evaluate(() => __app.learn.data.n));
for (const [id, v] of [['#lAct', '2'], ['#lOpt', '0'], ['#lData', 'xor']]) { await page.selectOption(id, v); await page.waitForTimeout(700); }
console.log('learn after changing activation/optimizer/shape:', (await page.textContent('#lRead')).replace(/\s+/g, ' '));

// Digit: draw a "7" with the real mouse, then teach
await page.click('#tab-digit'); await page.click('#dClear');
const pb = await page.locator('#dPad').boundingBox(); const P = (x, y) => [pb.x + pb.width * x / 100, pb.y + pb.height * y / 100];
await page.mouse.move(...P(25, 20)); await page.mouse.down(); await page.mouse.move(...P(75, 20), { steps: 8 }); await page.mouse.move(...P(45, 85), { steps: 10 }); await page.mouse.up();
console.log('drew 7 by mouse ->', await page.textContent('#dVerdict'));
await page.click('#dClear'); await page.mouse.move(...P(60, 15)); await page.mouse.down(); await page.mouse.move(...P(60, 85), { steps: 10 }); await page.mouse.up();
console.log('drew a bare vertical line ->', await page.textContent('#dVerdict'));
await page.click('#dTeach button:nth-child(2)'); // teach "1"
console.log('teach note:', (await page.textContent('#dNote')).replace(/\s+/g, ' '));
await page.click('#dReset'); console.log('reset note:', await page.textContent('#dNote'));
await page.click('#dDemo'); await page.waitForTimeout(1100); console.log('"draw one for me" ->', await page.textContent('#dVerdict'));

// Race: run to completion at 10x for each shape
await page.click('#tab-race'); await page.selectOption('#rSpeed', '60');
for (const kind of ['spiral', 'circles', 'moons']) {
  await page.selectOption('#rData', kind);
  await page.waitForFunction(() => __app.race.done, null, { timeout: 60000 });
  const r = await page.evaluate(() => ({ acc: __app.race.acc.map(a => +(a * 100).toFixed(1)), r95: __app.race.r95, loss: __app.race.ema.map(l => +l.toFixed(3)) }));
  console.log(`race ${kind}: acc [Adam,AdaGrad,RMSProp,Momentum,SGD] =`, r.acc.join(', '), '| 95% at', r.r95.map(v => v ?? '-').join(', '), '| loss', r.loss.join(', '), '| any NaN:', r.loss.some(Number.isNaN));
}

// Fashion: sketch a shoe-ish silhouette and a trouser
await page.click('#tab-fashion'); await page.click('#fModeSk');
const fb = await page.locator('#fPad').boundingBox(); const F = (x, y) => [fb.x + fb.width * x / 100, fb.y + fb.height * y / 100];
async function stroke(pts) { await page.mouse.move(...F(...pts[0])); await page.mouse.down(); for (const p of pts.slice(1)) await page.mouse.move(...F(...p), { steps: 6 }); await page.mouse.up(); }
await stroke([[15, 60], [85, 60], [85, 75], [15, 75], [15, 60]]); await stroke([[20, 65], [80, 70]]); await stroke([[15, 45], [40, 45], [50, 60]]);
console.log('sketch low shoe ->', await page.textContent('#fSkVerdict'));
await page.click('#fClear'); await stroke([[35, 10], [35, 90]]); await stroke([[65, 10], [65, 90]]); await stroke([[35, 10], [65, 10]]);
console.log('sketch trousers ->', await page.textContent('#fSkVerdict'));
await page.click('#fClear'); await stroke([[30, 40], [70, 40], [75, 85], [25, 85], [30, 40]]); await stroke([[35, 55], [65, 55], [65, 75], [35, 75]]); await stroke([[38, 28], [62, 28]]);
console.log('sketch bag ->', await page.textContent('#fSkVerdict'));
await page.screenshot({ path: 'build/shots/fashion_sketch.png', fullPage: false });

// theme toggle via data-theme
await page.evaluate(() => document.documentElement.setAttribute('data-theme', 'dark')); await page.click('#tab-learn'); await page.waitForTimeout(500);
await page.screenshot({ path: 'build/shots/learn_dark_forced.png' });
await browser.close(); if (errs.length) console.log('ERRORS: ' + errs.join(' || ')); expect(errs.length === 0, 'no page errors');
