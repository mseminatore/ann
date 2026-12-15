import { expect } from './lib/expect.mjs';
import { launch, PAGE_URL } from './lib/browser.mjs';
const browser = await launch();
const errs = [];
async function open(w, h, scheme, noWorker) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, colorScheme: scheme, hasTouch: w < 500 });
  if (noWorker) await ctx.addInitScript(() => { window.Worker = undefined; });
  const page = await ctx.newPage();
  page.on('pageerror', e => errs.push(`[${w} ${scheme}${noWorker ? ' noworker' : ''}] PAGEERROR ${e.message}`));
  page.on('console', m => { if (m.type() === 'error' && !/ERR_TUNNEL|Failed to load resource/.test(m.text())) errs.push(`[${w} ${scheme}] ${m.text()}`); });
  await page.goto(PAGE_URL);
  await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
  return page;
}
const summary = page => page.evaluate(() => { const t = __app.tune; return { mode: t.mode, lens: t.res.map(r => r.length), fin: t.fin, running: t.running, K: t.K, avgMs: Math.round(t.avgMs), elapsed: +(t.elapsed / 1000).toFixed(1), err: t.error }; });

let page = await open(1200, 900, 'light');
await page.click('#tab-tune');
await page.waitForTimeout(1500); console.log('mid-run:', JSON.stringify(await summary(page)));
await page.waitForFunction(() => !__app.tune.running, null, { timeout: 90000 });
console.log('finished:', JSON.stringify(await summary(page)));
console.log('status:', (await page.textContent('#tStatus')).replace(/\s+/g, ' '));
console.log('table:\n' + (await page.$$eval('#tTable tbody tr', rows => rows.map(r => [...r.children].map(c => c.textContent.trim()).join(' | ')).join('\n'))));
const stats = await page.evaluate(() => __app.tune.res.map((r, s) => { const late = r.slice(10); return { s, n95: r.filter(t => t.score >= .95).length, late95: late.filter(t => t.score >= .95).length, lateN: late.length }; }));
console.log('late-share:', stats.map(x => `${x.s}:${x.late95}/${x.lateN}`).join('  '));
await page.screenshot({ path: 'build/shots/tune_desk_light.png', fullPage: true });
// hover a cell, scrub, replay
const box = await page.locator('#tLand').boundingBox(); await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.3); await page.waitForTimeout(200);
console.log('hover:', (await page.textContent('#tHover')).trim());
await page.fill('#tK', '12'); await page.dispatchEvent('#tK', 'input'); await page.waitForTimeout(200);
console.log('scrub K=12 table:', (await page.$$eval('#tTable tbody tr', rows => rows.map(r => r.children[3].textContent.trim()).join(' , '))));
await page.click('#tReplay'); await page.waitForTimeout(1200); console.log('replay after 1.2s K =', await page.evaluate(() => __app.tune.K));
await page.waitForFunction(() => __app.tune.K === 50, null, { timeout: 15000 });
// rerun with new seed
await page.click('#tRun'); await page.waitForFunction(() => !__app.tune.running, null, { timeout: 90000 });
console.log('rerun:', JSON.stringify(await summary(page)));
// hood follows the tab
for (const t of ['learn', 'digit', 'race', 'tune', 'fashion']) { await page.click('#tab-' + t); await page.waitForTimeout(150); console.log('hood', t, '->', await page.textContent('#hTitle'), '|', (await page.textContent('#hDl')).replace(/\s+/g, ' ').slice(0, 90)); }
await page.context().close();

// fallback without Worker
page = await open(1200, 900, 'light', true);
await page.click('#tab-tune'); await page.waitForFunction(() => !__app.tune.running, null, { timeout: 120000 });
console.log('no-Worker fallback:', JSON.stringify(await summary(page)));
await page.context().close();

// phone, dark
page = await open(400, 900, 'dark');
await page.click('#tab-tune'); await page.waitForFunction(() => !__app.tune.running, null, { timeout: 90000 });
await page.screenshot({ path: 'build/shots/tune_phone_dark.png', fullPage: true });
console.log('phone overflow:', JSON.stringify(await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }))));
await browser.close(); console.log(errs.length ? 'ERRORS:\n' + errs.join('\n') : 'no page errors');
