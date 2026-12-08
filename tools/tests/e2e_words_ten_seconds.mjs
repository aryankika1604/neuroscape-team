// Browser test: the first ten seconds of the "Related words" tab.
//
// A visitor opens the tab and touches nothing. Within 10 seconds the page must show
//   1. the question        ("Pick a word. See what the AI thinks is related.")
//   2. a word in the middle of the board
//   3. 8 words around it, each with its label and its similarity as a percentage
//   4. the 8 words at distances that follow their similarity: a more similar word is
//      never further from the middle than a less similar one
//
// The test sends no mouse, keyboard or scroll events. It only looks at the page every
// quarter of a second and writes down when each thing first appears.
//
//   1. python3 tools/serve.py            (or: cd pipeline && uv run python llm_server.py)
//   2. cd tools/tests && npm install && node e2e_words_ten_seconds.mjs
// Set BASE to test another address and CHROME to use another browser binary.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const THE_LINE = 'Pick a word. See what the AI thinks is related.';
const NEIGHBOURS_WANTED = 8;
const TIME_LIMIT_MS = 10000;      // everything must be on screen this soon after the page starts to load
const LOOK_EVERY_MS = 250;        // how often the test looks at the page
const KEEP_LOOKING_MS = 13000;    // stop looking after this long, even if something never appeared
const TOP_BAR_HEIGHT = 60;        // pixels at the top of the window that the top bar covers
const BOARD_RADIUS = 30;          // world units from the middle of the board to its rim (the app's own number)
const NEAR_ENOUGH = 0.01;         // world units: two distances this close count as equal
const SAME_NUMBER = 1e-6;         // two similarities this close count as equal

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

/** A time in milliseconds as text in seconds, or "never" if the thing was not seen. */
function seconds(ms) {
  if (ms === null) return 'never';
  return `${(ms / 1000).toFixed(1)} s`;
}

/**
 * Runs inside the page. Reports what a viewer can see right now.
 * `ms` is the time since the page started to load. `topBarHeight` is passed in because
 * code that runs inside the page cannot see the constants of this file.
 */
function lookAtPage(topBarHeight) {
  const report = { ms: performance.now(), ready: false };
  const app = window.neuroscape;
  if (!app) return report;
  report.ready = true;
  const universe = app.u;

  function isShown(element) {
    if (!element || element.hidden) return false;
    if (getComputedStyle(element).display === 'none') return false;
    return element.getBoundingClientRect().width > 0;
  }

  // true if the element is drawn and lies inside the window, below the top bar
  function isInView(element) {
    if (element.style.display === 'none') return false;
    const box = element.getBoundingClientRect();
    return box.left >= 0 && box.right <= window.innerWidth && box.top >= topBarHeight && box.bottom <= window.innerHeight;
  }

  // 1. the question
  const line = document.getElementById('words-line');
  report.line = isShown(line) ? line.textContent : null;

  // 2. the word in the middle
  const centre = app.state.selected;
  report.centre = centre >= 0 ? universe.labels[centre] : null;
  report.centreLabels = [];
  for (const element of document.querySelectorAll('#labels div.sel')) {
    if (isInView(element)) report.centreLabels.push(element.textContent);
  }

  // 3. the labels of the words around it
  report.wordLabels = [];
  for (const element of document.querySelectorAll('#labels div.word')) {
    if (isInView(element)) report.wordLabels.push(element.textContent);
  }

  // at rest: the words have arrived on the board and the camera has stopped flying
  report.atRest = universe.mix === 1 && !app.rig.busy;
  report.neighbours = [];
  if (centre < 0) return report;

  // 4. each of the 8 words: its similarity as the app has it, the same number worked out
  // again from the two stored vectors, and how far its star is from the middle right now
  const centreVector = universe.space.vec(centre);
  for (const neighbour of app.state.neighbours) {
    const vector = universe.space.vec(neighbour.i);
    let dotProduct = 0;                       // both vectors have length 1, so this is their cosine similarity
    for (let n = 0; n < vector.length; n++) dotProduct += vector[n] * centreVector[n];
    const dx = universe.cur[neighbour.i * 3] - universe.cur[centre * 3];
    const dy = universe.cur[neighbour.i * 3 + 1] - universe.cur[centre * 3 + 1];
    const dz = universe.cur[neighbour.i * 3 + 2] - universe.cur[centre * 3 + 2];
    report.neighbours.push({
      word: universe.labels[neighbour.i],
      similarity: neighbour.s,
      fromStoredVectors: dotProduct,
      distance: Math.hypot(dx, dy, dz),
      isStoredWord: neighbour.i < universe.nText,
    });
  }
  return report;
}

/** True if all 8 words have a label on screen that reads "word NN%", with NN from the stored vectors. */
function allLabelled(report) {
  if (report.neighbours.length !== NEIGHBOURS_WANTED) return false;
  for (const neighbour of report.neighbours) {
    const wantedLabel = `${neighbour.word} ${Math.round(neighbour.fromStoredVectors * 100)}%`;
    if (!report.wordLabels.includes(wantedLabel)) return false;
  }
  return true;
}

/**
 * True if the 8 words are at distances that follow their similarity. The app lists them
 * most similar first, so going down the list the similarity must never rise and the
 * distance must never fall. (Two words with the same similarity may be equally far.)
 */
function orderedByDistance(report) {
  if (report.neighbours.length !== NEIGHBOURS_WANTED) return false;
  for (let rank = 1; rank < report.neighbours.length; rank++) {
    const closer = report.neighbours[rank - 1];
    const further = report.neighbours[rank];
    if (further.similarity > closer.similarity + SAME_NUMBER) return false;
    if (further.distance < closer.distance - NEAR_ENOUGH) return false;
  }
  return true;
}

/** True if every similarity is the one of the stored vectors, and every distance is BOARD_RADIUS x (1 - similarity). */
function numbersAreTrue(report) {
  if (report.neighbours.length !== NEIGHBOURS_WANTED) return false;
  for (const neighbour of report.neighbours) {
    if (!neighbour.isStoredWord) return false;
    if (Math.abs(neighbour.similarity - neighbour.fromStoredVectors) > SAME_NUMBER) return false;
    const wantedDistance = BOARD_RADIUS * (1 - neighbour.fromStoredVectors);
    if (Math.abs(neighbour.distance - wantedDistance) > NEAR_ENOUGH) return false;
  }
  return true;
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

// Open the tab and do nothing else. No clicks, no keys, no scrolling.
await page.goto(`${BASE}/index.html?mode=explore`, { waitUntil: 'domcontentloaded' });

// The time (in ms since the page started to load) when each thing was first seen.
const firstSeen = { line: null, centre: null, labels: null, order: null };
let last = null;
let allSeenAt = null;
while (true) {
  const report = await page.evaluate(lookAtPage, TOP_BAR_HEIGHT);
  last = report;
  if (report.ready) {
    const centreVisible = report.centre !== null && report.centreLabels.length === 1 && report.centreLabels[0] === report.centre;
    const labelsVisible = allLabelled(report);
    const orderVisible = report.atRest && orderedByDistance(report) && numbersAreTrue(report);
    if (firstSeen.line === null && report.line) firstSeen.line = report.ms;
    if (firstSeen.centre === null && centreVisible) firstSeen.centre = report.ms;
    if (firstSeen.labels === null && labelsVisible) firstSeen.labels = report.ms;
    if (firstSeen.order === null && orderVisible) firstSeen.order = report.ms;
    // all four at the same moment, with nothing still moving: this is what the viewer is left with
    const allNow = Boolean(report.line) && centreVisible && labelsVisible && orderVisible;
    if (allSeenAt === null && allNow) allSeenAt = report.ms;
  }
  if (allSeenAt !== null || report.ms > KEEP_LOOKING_MS) break;
  await sleep(LOOK_EVERY_MS);
}
await page.screenshot({ path: `${shotsFolder}e2e-words-ten-seconds.png` });

console.log(`question first seen: ${seconds(firstSeen.line)} · word in the middle: ${seconds(firstSeen.centre)} · 8 labels: ${seconds(firstSeen.labels)} · in order, at rest: ${seconds(firstSeen.order)} · all together: ${seconds(allSeenAt)}`);
for (const neighbour of last.neighbours) {
  console.log(`  ${neighbour.word}: similarity ${neighbour.similarity.toFixed(3)}, distance ${neighbour.distance.toFixed(2)}`);
}

check(`the question is on screen within 10 seconds: "${THE_LINE}"`,
  firstSeen.line !== null && firstSeen.line < TIME_LIMIT_MS && last.line === THE_LINE, { firstSeen, line: last.line });
check('a word is in the middle within 10 seconds, with its label on screen',
  firstSeen.centre !== null && firstSeen.centre < TIME_LIMIT_MS, { firstSeen, centre: last.centre, centreLabels: last.centreLabels });
check('8 words around it are labelled within 10 seconds, each with its similarity as a percentage',
  firstSeen.labels !== null && firstSeen.labels < TIME_LIMIT_MS && last.wordLabels.length === NEIGHBOURS_WANTED, { firstSeen, wordLabels: last.wordLabels });
check('within 10 seconds the 8 words are at rest, ordered by distance in the same order as their similarity',
  firstSeen.order !== null && firstSeen.order < TIME_LIMIT_MS && orderedByDistance(last), { firstSeen, neighbours: last.neighbours });
check('every similarity is the one of the two stored vectors, and every distance is 30 x (1 - similarity)',
  numbersAreTrue(last), last.neighbours);
check('all of it is on screen together within 10 seconds',
  allSeenAt !== null && allSeenAt < TIME_LIMIT_MS, { allSeenAt, last });
check('no errors in the browser console', problems.length === 0, problems);

await browser.close();
console.log(JSON.stringify(results, null, 1));
const failed = Object.values(results).filter((value) => value !== 'PASS').length;
process.exit(failed > 0 ? 1 : 0);
