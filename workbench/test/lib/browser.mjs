// Shared helpers for the headless-browser checks.
//   npm install            (once; installs playwright)
//   npx playwright install chromium   (or set CHROMIUM_PATH to an existing Chrome/Chromium binary)
import { fileURLToPath } from 'node:url';
import { mkdirSync } from 'node:fs';
import { chromium } from 'playwright';

mkdirSync('build/shots', { recursive: true });

export const PAGE_URL = process.env.WORKBENCH_URL || new URL('../../build/standalone.html', import.meta.url).href;
export const launch = () => chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || undefined,
  args: process.env.CI || process.env.CHROMIUM_NO_SANDBOX ? ['--no-sandbox'] : [],
});
export const here = import.meta.url ? fileURLToPath(new URL('.', import.meta.url)) : '';
