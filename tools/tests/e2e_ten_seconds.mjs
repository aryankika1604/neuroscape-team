// Browser test: the first ten seconds.
//
// A visitor opens the page and touches nothing. Within 10 seconds the page must show
//   1. the question            ("What word comes next?")
//   2. the sentence            ("The capital of Japan is", as word tiles)
//   3. the model's final guess ("Tokyo", on the answer card)
//
// The test sends no mouse, keyboard or scroll events. It only looks at the page every
// quarter of a second and writes down when each of the three things first appears.
//
//   1. python3 tools/serve.py            (or: cd pipeline && uv run python llm_server.py)
//   2. cd tools/tests && npm install && node e2e_ten_seconds.mjs
// Set BASE to test another address and CHROME to use another browser binary.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const TIME_LIMIT_MS = 10000;      // everything must be on screen this soon after the page starts to load
const LOOK_EVERY_MS = 250;        // how often the test looks at the page
const KEEP_LOOKING_MS = 13000;    // stop looking after this long, even if something never appeared
const TOP_BAR_HEIGHT = 60;        // pixels at the top of the window that the top bar covers

const shotsFolder = new URL('./shots/', import.meta.url).pathname;
fs.mkdirSync(shotsFolder, { recursive: true });

const results = {};

/** Write down one check: PASS, or FAIL with the details that explain it. */
function check(name, passed, detail) {
  if (passed) {
    results[name] = 'PASS';
  } else {
    results[name] = `FAIL ${JSON.stringify(detail)}`;
  }
}

function sleep(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

/**
 * Runs inside the page. Reports what a viewer can see right now.
 * `ms` is the time since the page started to load. `topBarHeight` is passed in because
 * code that runs inside the page cannot see the constants of this file.
 */
function lookAtPage(topBarHeight) {
  const report = { ms: performance.now(), ready: false };
  const app = window.neuroscape;
  if (!app || !app.lab || !app.lab.trace || !app.lab.tower) return report;
  report.ready = true;

  const tower = app.lab.tower;
  const trace = app.lab.trace;
  const camera = app.camera;
  const dockHeight = document.getElementById('dock').offsetHeight;
  const lowestVisibleY = window.innerHeight - dockHeight;

  function isShown(element) {
    if (!element || element.hidden) return false;
    if (getComputedStyle(element).display === 'none') return false;
    return element.getBoundingClientRect().width > 0;
  }

  // 1. the question
  const question = document.getElementById('question');
  report.question = isShown(question) ? question.textContent : null;

  // 2. the sentence: one word tile per word, each one inside the window
  const tiles = tower.scene.tiles;
  const wordsOnTiles = [];
  let tilesInView = 0;
  for (const word of tiles.words) {
    wordsOnTiles.push(word.text);
    const centre = tiles.centreOf(word.token, camera.position.clone());
    centre.project(camera);                                   // 3D point -> -1..1 across the window
    const x = (centre.x * 0.5 + 0.5) * window.innerWidth;
    const y = (-centre.y * 0.5 + 0.5) * window.innerHeight;
    const insideWindow = x > 0 && x < window.innerWidth && y > topBarHeight && y < lowestVisibleY;
    if (insideWindow) tilesInView++;
  }
  report.tilesShown = tiles.group.visible && tower.scene.tilesOn;
  report.sentenceOnTiles = wordsOnTiles.join(' ');
  report.tilesInView = tilesInView;
  report.tileCount = tiles.words.length;
  report.sentenceWanted = trace.sentence(0).tokens.join('').trim();

  // 3. the answer card and the caption
  const card = document.querySelector('#cards .answer-card');
  report.cardWord = null;
  report.cardInView = false;
  if (isShown(card)) {
    const box = card.getBoundingClientRect();
    report.cardWord = card.querySelector('.answer-top .answer-word')?.textContent ?? null;
    report.cardShare = card.querySelector('.answer-top .answer-share')?.textContent ?? null;
    report.cardInView = box.left > 0 && box.right < window.innerWidth && box.top > topBarHeight && box.bottom < lowestVisibleY;
  }
  const caption = document.getElementById('caption');
  report.caption = isShown(caption) ? caption.querySelector('span')?.textContent ?? null : null;

  // What the model really answers: its top guess on the top floor, read from the trace.
  const lastWord = trace.lastOf(0);
  report.finalGuess = trace.lens(trace.L, lastWord)[0].text.trim();
  report.floor = tower.floor;
  report.moving = tower.riding;
  report.guessOnThisFloor = trace.lens(Math.max(1, tower.floor), lastWord)[0];
  return report;
}

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--window-size=1440,900', '--hide-scrollbars'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 2 },
});
const page = await browser.newPage();
const problems = [];
page.on('console', (message) => {
  if (message.type() !== 'error') return;
  // The page asks once whether the local model server is running. On a plain static
  // server (and on GitHub Pages) that question gets a 404, which is expected.
  const address = message.location().url ?? '';
  if (address.endsWith('/api/health')) return;
  problems.push(`[error] ${message.text()} ${address}`);
});
page.on('pageerror', (error) => problems.push(`[pageerror] ${error.message}`));

// Open the page and do nothing else. No clicks, no keys, no scrolling.
await page.goto(`${BASE}/index.html`, { waitUntil: 'domcontentloaded' });

// The time (in ms since the page started to load) when each thing was first seen.
const firstSeen = { question: null, sentence: null, finalGuess: null };
let last = null;
let allSeenAt = null;
while (true) {
  const report = await page.evaluate(lookAtPage, TOP_BAR_HEIGHT);
  last = report;
  if (report.ready) {
    const sentenceVisible = report.tilesShown && report.sentenceOnTiles === report.sentenceWanted && report.tilesInView === report.tileCount;
    const finalGuessVisible = report.cardInView && report.cardWord === report.finalGuess;
    if (firstSeen.question === null && report.question) firstSeen.question = report.ms;
    if (firstSeen.sentence === null && sentenceVisible) firstSeen.sentence = report.ms;
    if (firstSeen.finalGuess === null && finalGuessVisible) firstSeen.finalGuess = report.ms;
    // all three at the same moment, and the ride has stopped: this is what the viewer is left with
    const allNow = Boolean(report.question) && sentenceVisible && finalGuessVisible && !report.moving;
    if (allSeenAt === null && allNow) allSeenAt = report.ms;
  }
  if (allSeenAt !== null || report.ms > KEEP_LOOKING_MS) break;
  await sleep(LOOK_EVERY_MS);
}
await page.screenshot({ path: `${shotsFolder}e2e-ten-seconds.png` });

const seconds = (ms) => (ms === null ? 'never' : `${(ms / 1000).toFixed(1)} s`);
console.log(`question first seen: ${seconds(firstSeen.question)} · sentence: ${seconds(firstSeen.sentence)} · final guess: ${seconds(firstSeen.finalGuess)} · all three, at rest: ${seconds(allSeenAt)}`);

check('the question is on screen within 10 seconds: "What word comes next?"',
  firstSeen.question !== null && firstSeen.question < TIME_LIMIT_MS && last.question === 'What word comes next?', { firstSeen, question: last.question });
check('the sentence is on screen within 10 seconds, one tile per word: "The capital of Japan is"',
  firstSeen.sentence !== null && firstSeen.sentence < TIME_LIMIT_MS && last.sentenceOnTiles === 'The capital of Japan is', { firstSeen, sentence: last.sentenceOnTiles, tilesInView: last.tilesInView });
check('the final guess is on screen within 10 seconds, on the answer card: "Tokyo"',
  firstSeen.finalGuess !== null && firstSeen.finalGuess < TIME_LIMIT_MS && last.cardWord === 'Tokyo' && last.finalGuess === 'Tokyo', { firstSeen, cardWord: last.cardWord, finalGuess: last.finalGuess });
check('all three are on screen together, with the ride at rest, within 10 seconds',
  allSeenAt !== null && allSeenAt < TIME_LIMIT_MS, { allSeenAt, last });
// The card shows the guess of the floor the ride stopped on. Its percentage must be that floor's real value.
const wantedShare = `${Math.round(last.guessOnThisFloor.p * 100)}%`;
check('the card shows the real numbers of the floor the ride stopped on, and the caption says the guess stays to the top',
  last.cardShare === wantedShare && last.guessOnThisFloor.text.trim() === last.finalGuess && last.caption !== null && last.caption.includes(last.finalGuess) && last.caption.includes('stays'),
  { cardShare: last.cardShare, wantedShare, caption: last.caption, floor: last.floor });
check('no errors in the browser console', problems.length === 0, problems);

await browser.close();
console.log(JSON.stringify(results, null, 1));
const failed = Object.values(results).filter((value) => value !== 'PASS').length;
process.exit(failed > 0 ? 1 : 0);
