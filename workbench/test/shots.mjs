import { launch, PAGE_URL } from './lib/browser.mjs';
const browser = await launch();
const errors = [];
async function open(w, h, scheme) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, colorScheme: scheme, deviceScaleFactor: 1, hasTouch: w < 500 });
  const page = await ctx.newPage();
  page.on('pageerror', e => errors.push(`[${w} ${scheme}] PAGEERROR: ${e.message}`));
  page.on('console', m => { if (m.type() === 'error' && !/ERR_TUNNEL|Failed to load resource/.test(m.text())) errors.push(`[${w} ${scheme}] ${m.text()}`); });
  await page.goto(PAGE_URL);
  await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
  return page;
}
for (const [w, h, scheme, tag] of [[1200, 900, 'light', 'desk_light'], [400, 900, 'dark', 'phone_dark']]) {
  const page = await open(w, h, scheme);
  await page.waitForTimeout(2200);
  await page.screenshot({ path: `build/shots/${tag}_1learn.png`, fullPage: true });
  await page.click('#tab-digit'); await page.waitForTimeout(400);
  await page.screenshot({ path: `build/shots/${tag}_2digit.png`, fullPage: true });
  await page.click('#tab-race'); await page.waitForTimeout(5000);
  await page.screenshot({ path: `build/shots/${tag}_3race.png`, fullPage: true });
  await page.click('#tab-fashion'); await page.waitForTimeout(400);
  await page.screenshot({ path: `build/shots/${tag}_4fashion.png`, fullPage: true });
  const overflow = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
  console.log(tag, 'scrollWidth', overflow.sw, 'clientWidth', overflow.cw);
  await page.context().close();
}
await browser.close();
console.log(errors.length ? errors.join('\n') : 'no page errors');
