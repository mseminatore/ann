import { expect } from './lib/expect.mjs';
import { launch, PAGE_URL } from './lib/browser.mjs';
const browser = await launch();
const errs = [];
for (const noWorker of [false, true]) {
  const ctx = await browser.newContext({ viewport: { width: 1200, height: 900 } });
  if (noWorker) await ctx.addInitScript(() => { window.Worker = undefined; });
  const page = await ctx.newPage(); page.on('pageerror', e => errs.push(e.message)); page.on('console', m => { if (m.type() === 'error' && !/ERR_TUNNEL|Failed to load/.test(m.text())) errs.push(m.text()); });
  await page.goto(PAGE_URL); await page.waitForFunction(() => window.__ready === true);
  await page.click('#tab-tune'); await page.waitForFunction(() => !__app.tune.running, null, { timeout: 120000 });
  console.log(noWorker ? 'no Worker:' : 'workers:', (await page.textContent('#tStatus')).replace(/\s+/g, ' ').trim(), '| lens', await page.evaluate(() => __app.tune.res.map(r => r.length).join(',')), '| hood avg:', (await page.textContent('#hDl')).match(/Average trial(\S+ ms|…)/)?.[1]);
  expect(await page.evaluate(() => __app.tune.res.every(r => r.length === 50)), (noWorker ? 'no Worker: ' : 'workers: ') + 'all four searches finish 50 trials');
  await ctx.close();
}
await browser.close(); if (errs.length) console.log('ERRORS: ' + errs.join(' || ')); expect(errs.length === 0, 'no page errors');
