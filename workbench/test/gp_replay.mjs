import { expect } from './lib/expect.mjs';
import { launch, PAGE_URL } from './lib/browser.mjs';
const browser = await launch();
const errs = [];
for (const noWorker of [false, true]) {
  const ctx = await browser.newContext({ viewport: { width: 1200, height: 900 } });
  if (noWorker) await ctx.addInitScript(() => { window.Worker = undefined; });
  const page = await ctx.newPage(); page.on('pageerror', e => errs.push(e.message)); page.on('console', m => { if (m.type() === 'error' && !/ERR_TUNNEL|Failed to load/.test(m.text())) errs.push(m.text()); });
  await page.goto(PAGE_URL); await page.waitForFunction(() => window.__ready === true);
  await page.click('#tab-tune');
  await page.click('#tViewB');                       // switch while the searches are still running
  const live = [];
  for (let i = 0; i < 4; i++) { await page.waitForTimeout(1500); live.push((await page.textContent('#gStory')).trim().slice(0, 60)); }
  await page.waitForFunction(() => !__app.tune.running, null, { timeout: 120000 });
  const seen = new Set(); await page.click('#tReplay');
  const t0 = Date.now(); while (Date.now() - t0 < 19000 && __k(await page.evaluate(() => __app.tune.K), seen) < 50) await page.waitForTimeout(120);
  function __k(k, s) { s.add(k); return k; }
  const hood = (await page.textContent('#hDl')).replace(/\s+/g, ' ').slice(0, 220);
  console.log(noWorker ? 'no Worker' : 'workers', '| live story samples:', JSON.stringify(live), '| replay K values seen:', seen.size, '| hood:', hood);
  await page.click('#tViewA'); await page.waitForTimeout(300);
  console.log('  back to compare view; table rows:', await page.locator('#tTable tbody tr').count(), '| hood title:', await page.textContent('#hTitle'));
  await ctx.close();
}
await browser.close(); if (errs.length) console.log('ERRORS: ' + errs.join(' || ')); expect(errs.length === 0, 'no page errors');
