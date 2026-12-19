// Browser checks for the UMAP/PCA selector. Start llm_server.py or tools/serve.py first.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 1 },
});
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (error) => errors.push(error.message));
const results = {};
function check(name, passed, detail) {
  results[name] = passed ? 'PASS' : `FAIL ${JSON.stringify(detail)}`;
}
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
async function settled() {
  await page.waitForFunction(() => window.neuroscape?.u.mix === 1 && !window.neuroscape.rig.travel);
  await sleep(150);
}
async function chooseLayout(name) {
  await page.select('#map-layout', name);
  await settled();
}
function mapAtHome() {
  const app = neuroscape;
  const home = app.u.layouts[app.layout];
  return app.u.cur.slice(0, app.u.count * 3).every((value, i) => Number.isFinite(value) && Math.abs(value - home[i]) < 0.0001);
}
function boardState() {
  const app = neuroscape;
  const u = app.u;
  const chosen = app.state.selected;
  const home = u.layouts[app.layout];
  return {
    name: u.labels[chosen], layout: app.layout,
    neighbours: app.state.neighbours.map((item) => [item.i, item.s]),
    photos: app.state.photos.map((item) => item.i),
    centred: [0, 1, 2].every((axis) => Math.abs(u.cur[chosen * 3 + axis] - home[chosen * 3 + axis]) < 0.0001),
    measured: app.state.neighbours.every((item) => {
      const distance = u.position(item.i).distanceTo(u.position(chosen));
      return Math.abs(distance - 30 * (1 - item.s)) < 0.001;
    }),
  };
}

try {
  await page.goto(`${BASE}/?mode=explore&select=dog`, { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => window.neuroscape?.state.selected >= 0);
  await settled();
  check('UMAP is the default and both layouts are available', await page.evaluate(() => neuroscape.layout === 'umap' && Object.keys(neuroscape.u.layouts).length === 2));
  await page.focus('#map-layout');
  await page.keyboard.press('p');
  check('typing in the layout selector does not trigger presentation mode', await page.evaluate(() => !document.body.classList.contains('present')));
  await chooseLayout('umap');
  const before = await page.evaluate(boardState);
  await chooseLayout('pca');
  const after = await page.evaluate(boardState);
  check('switching to PCA preserves the word, neighbors and matching photos', after.name === before.name && JSON.stringify(after.neighbours) === JSON.stringify(before.neighbours) && JSON.stringify(after.photos) === JSON.stringify(before.photos), after);
  check('the related-word board still measures true similarity in PCA', after.centred && after.measured, after);
  await page.click('#btn-reset');
  await settled();
  check('reset returns every item to the selected PCA layout', await page.evaluate(mapAtHome));
  check('PCA and UMAP have different positions', await page.evaluate(() => neuroscape.u.layouts.pca.some((value, i) => Math.abs(value - neuroscape.u.layouts.umap[i]) > 1)));
  const atPca = await page.evaluate(() => Array.from(neuroscape.u.cur.slice(0, 30)));
  await page.select('#map-layout', 'umap');
  await sleep(300);
  const mid = await page.evaluate(() => ({ mix: neuroscape.u.mix, positions: Array.from(neuroscape.u.cur.slice(0, 30)) }));
  check('switching animates between layouts', mid.mix > 0 && mid.mix < 1 && mid.positions.some((value, i) => value !== atPca[i]), mid.mix);
  await settled();
  check('the animation finishes at the UMAP positions', await page.evaluate(mapAtHome));
  await page.select('#map-layout', 'pca');
  await page.select('#map-layout', 'umap');
  await page.select('#map-layout', 'pca');
  await settled();
  check('rapid switches finish at the last chosen layout', await page.evaluate(mapAtHome));
  await page.click('[data-mode=llm]');
  await page.waitForFunction(() => window.neuroscape.lab.trace);
  check('the layout selector is hidden in the LLM Lab', !await page.$eval('#map-layout', (el) => el.checkVisibility()));
  await page.click('[data-mode=explore]');
  await page.click('#btn-reset');
  await settled();
  check('returning from the Lab keeps PCA selected', await page.$eval('#map-layout', (el) => el.value === 'pca') && await page.evaluate(mapAtHome));
  await page.goto(`${BASE}/?layout=pca&select=dog`, { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => window.neuroscape?.state.selected >= 0);
  await settled();
  check('a PCA link opens the map and selects PCA', await page.evaluate(() => neuroscape.state.mode === 'explore' && neuroscape.layout === 'pca') && await page.$eval('#map-layout', (el) => el.value === 'pca'));
  fs.mkdirSync(new URL('./shots/', import.meta.url), { recursive: true });
  await page.screenshot({ path: new URL('./shots/pca-map.png', import.meta.url).pathname });
  await page.click('#q');
  await page.type('#q', 'a sleepy dragon guarding a library');
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => neuroscape.state.selected >= neuroscape.u.baseCount, { timeout: 180000 });
  await settled();
  const phraseBefore = await page.evaluate(boardState);
  await chooseLayout('umap');
  const phraseAfter = await page.evaluate(boardState);
  check('a real browser-computed phrase works in both layouts', phraseBefore.centred && phraseBefore.measured && phraseAfter.centred && phraseAfter.measured && phraseAfter.name === phraseBefore.name, phraseAfter);
  await page.click('#btn-reset');
  await settled();
  check('reset keeps generated phrases at valid map positions', await page.evaluate(mapAtHome));
  check('no browser JavaScript errors', errors.length === 0, errors);
} finally {
  await browser.close();
  console.log(JSON.stringify(results, null, 1));
}
if (Object.values(results).some((value) => value !== 'PASS')) process.exitCode = 1;
