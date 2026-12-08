// Verify the limited demo through its visible controls and keyboard shortcuts.
// Start the destination's llm_server.py first, then run: node e2e_demo.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const shots = new URL('./shots/', import.meta.url);
fs.mkdirSync(shots, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--window-size=1440,900'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 1 },
});
const page = await browser.newPage();
const errors = [];
const requests = [];
page.on('pageerror', (error) => errors.push(error.message));
page.on('request', (request) => requests.push({ url: request.url(), body: request.postData() }));
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const check = (name, passed) => { assert.ok(passed, name); console.log(`PASS ${name}`); };
const visible = (selector) => page.$$eval(selector, (elements) => elements.some((el) => el.checkVisibility()));
async function open(query = '') {
  await page.goto(`${BASE}/${query}`, { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => window.neuroscape?.lab?.trace);
  await sleep(1100);
}

try {
  const response = await fetch(BASE);
  check('server serves the destination index.html', await response.text() === fs.readFileSync(new URL('../../index.html', import.meta.url), 'utf8'));
  await open();
  await page.waitForFunction(() => window.neuroscape.lab.server?.loaded, { timeout: 180000 });
  check('live model is loaded', await page.evaluate(() => neuroscape.lab.server.loaded));
  check('layer tower opens with the recorded example', await page.evaluate(() => neuroscape.lab.kind === 'tower' && neuroscape.lab.trace.L === 28));
  check('only the next-word example is offered', await page.$$eval('#tw-examples button', (els) => els.length === 1 && els[0].dataset.example === 'capital'));
  await page.click('#btn-more');
  check('whole tower remains available', await visible('#tw-whole'));
  check('advanced menu controls are hidden', !await visible('#tw-compare, #tw-cut, #tw-head, #more [data-example], #more [data-kind]'));
  const focused = [];
  for (let n = 0; n < 45; n++) {
    await page.keyboard.press('Tab');
    focused.push(await page.evaluate(() => document.activeElement.id));
  }
  check('keyboard focus cannot reach hidden controls', !focused.some((id) => ['tw-compare', 'tw-cut', 'tw-head', 'btn-present', 'first-note'].includes(id)));
  await page.click('#tw-whole');
  check('whole tower control works', await page.evaluate(() => neuroscape.lab.tower.pose === 'overview'));
  await page.click('#ruler [data-f="28"]');
  await sleep(1800);
  check('top floor displays next-token predictions', await visible('.answer-card.final .answer-word'));
  await page.click('#tw-down');
  check('basic layer navigation works', await page.evaluate(() => neuroscape.lab.tower.floorTarget === 27));
  await page.click('#tw-up');
  await page.click('#scene');
  const before = await page.evaluate(() => ({ head: neuroscape.lab.tower.scene.head, bloom: neuroscape.bloomOn }));
  for (const key of ['c', '[', ']', 'Delete', 'Backspace', 'b', 'p']) await page.keyboard.press(key);
  check('advanced shortcuts cannot change demo state', await page.evaluate((before) => !neuroscape.lab.tower.compare && !neuroscape.lab.trace.intervention && neuroscape.lab.tower.scene.head === before.head && neuroscape.bloomOn === before.bloom && !document.fullscreenElement, before));
  check('advanced drawer and first-word toggle are hidden', !await visible('#panel, #first-note, #btn-present'));
  await page.click('#more-text');
  await page.type('#tw-text', 'The capital of France is');
  const traced = page.waitForResponse((res) => res.url().endsWith('/api/trace'), { timeout: 180000 });
  await page.click('#tw-run');
  check('typed sentence runs real model inference', (await traced).ok());
  await page.waitForFunction(() => neuroscape.lab.exampleId === null && !neuroscape.lab.busy);
  check('only the entered sentence is sent', JSON.parse(requests.find((r) => r.url.endsWith('/api/trace')).body).sentences.join('|') === 'The capital of France is');
  await page.click('#ruler [data-f="28"]');
  await sleep(1800);
  const prediction = await page.evaluate(() => {
    const lab = neuroscape.lab;
    const guess = lab.trace.lens(lab.trace.L, lab.trace.lastOf(0))[0];
    return { word: guess.text.trim(), probability: guess.p, shown: document.querySelector('.answer-card.final .answer-word')?.textContent.trim() };
  });
  check('displayed prediction matches the live trace', prediction.word === prediction.shown && prediction.probability > 0 && prediction.probability <= 1);
  console.log(`Live prediction: ${JSON.stringify(prediction)}`);
  await page.screenshot({ path: new URL('demo-tower.png', shots).pathname });
  await page.click('#tw-text');
  await page.keyboard.down('Meta'); await page.keyboard.press('a'); await page.keyboard.up('Meta');
  await page.type('#tw-text', 'First sentence\nSecond sentence');
  const count = requests.filter((r) => r.url.endsWith('/api/trace')).length;
  await page.click('#tw-run');
  await sleep(200);
  check('multiline input cannot open sentence comparisons', requests.filter((r) => r.url.endsWith('/api/trace')).length === count && await page.$eval('#toast', (el) => el.textContent.includes('single line')));
  await page.click('[data-mode="explore"]');
  await page.click('[data-word="dog"]');
  await sleep(2400);
  check('related-word glimpse shows eight neighbors', await page.$$eval('#labels .word', (els) => els.filter((el) => el.checkVisibility()).length === 8));
  check('photos and lab-only controls stay hidden', await page.evaluate(() => !neuroscape.images.mesh.visible && !neuroscape.photoRow.shown) && !await visible('#more-wrap, #more-text'));
  await page.waitForFunction(() => document.getElementById('toast').hidden);
  await page.screenshot({ path: new URL('demo-words.png', shots).pathname });
  const puppy = await page.evaluate(() => {
    const app = neuroscape;
    const point = app.u.position(app.u.find('puppy')).project(app.camera);
    return { x: (point.x * 0.5 + 0.5) * innerWidth, y: (-point.y * 0.5 + 0.5) * innerHeight };
  });
  await page.mouse.click(puppy.x, puppy.y);
  await sleep(1800);
  check('clicking a related word updates the map', await page.$eval('#labels .sel', (el) => el.textContent === 'puppy'));
  await page.click('#q');
  await page.type('#q', 'ocean');
  await page.keyboard.press('Enter');
  await sleep(1800);
  check('stored-word search works', await page.$eval('#labels .sel', (el) => el.textContent === 'ocean'));
  await page.click('#scene');
  await page.keyboard.press('f');
  check('fly shortcut is disabled', await page.evaluate(() => neuroscape.rig.mode === 'orbit'));
  await page.click('#q');
  await page.keyboard.down('Meta'); await page.keyboard.press('a'); await page.keyboard.up('Meta');
  await page.type('#q', 'zzzznonexistentphrase');
  await page.keyboard.press('Enter');
  check('arbitrary phrase inference is not offered', !await visible('#suggest .ai') && await page.$eval('#labels .sel', (el) => el.textContent === 'ocean'));
  check('no upload field exists', await page.$('input[type="file"]') === null);
  await page.click('#btn-help');
  check('help does not advertise excluded controls', await page.$eval('#help', (el) => !/Remove a head|Compare two|Space view|fly mode|\bMore\b/.test(el.innerText)));
  await open('?view=space&trace=bank&cut=1-4&compare=1&head=4&table=1&paths=all&debug=1&token=6');
  check('advanced lab deep links stay in the basic tower', await page.evaluate(() => neuroscape.lab.kind === 'tower' && neuroscape.lab.exampleId === 'capital' && !neuroscape.lab.tower.compare && !neuroscape.lab.trace.intervention && neuroscape.lab.tower.scene.head === -1));
  await page.goto(`${BASE}/?mode=explore&select=dog&fly=1&q=unlistedphrase`, { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => window.neuroscape?.u);
  await sleep(2000);
  check('map deep links cannot enable fly or phrase inference', await page.evaluate(() => neuroscape.rig.mode === 'orbit') && await page.$eval('#labels .sel', (el) => el.textContent === 'dog'));
  check('no intervention request was made', !requests.some((r) => r.url.endsWith('/api/intervene')));
  check('no browser JavaScript errors', errors.length === 0);
} finally {
  if (errors.length) console.log('Browser errors:', errors);
  await browser.close();
}
