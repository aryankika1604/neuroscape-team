// Take one screenshot of the app in headless Chrome. Used to retake the report figures.
//   node shot.mjs "<query string>" <out.png> [wait ms] ["javascript to run in the page first"]
//   e.g. node shot.mjs "?mode=llm&trace=bank&floor=9" ../../report/figures/tower.png 5000
// Set BASE to use another address and CHROME to use another browser binary.
// WIDTH and HEIGHT set the window size (1440 x 900 if not given); DPR sets the pixel ratio.
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const [query = '', out = 'shot.png', wait = '5000', script = ''] = process.argv.slice(2);
const WIDTH = Number(process.env.WIDTH ?? 1440);
const HEIGHT = Number(process.env.HEIGHT ?? 900);

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', `--window-size=${WIDTH},${HEIGHT}`, '--hide-scrollbars'],
  defaultViewport: { width: WIDTH, height: HEIGHT, deviceScaleFactor: Number(process.env.DPR ?? 1) },
});
const page = await browser.newPage();
const logs = [];
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') logs.push(`[${m.type()}] ${m.text()}`); });
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
await page.goto(`${BASE}/index.html${query}`, { waitUntil: 'load' });
await new Promise((r) => setTimeout(r, Number(wait)));
if (script) {
  const result = await page.evaluate(`(async () => { ${script} })()`);
  if (result !== undefined) console.log(JSON.stringify(result));
  await new Promise((r) => setTimeout(r, 1800));
}
await page.screenshot({ path: out });
if (logs.length) console.log(logs.slice(0, 12).join('\n'));
await browser.close();
