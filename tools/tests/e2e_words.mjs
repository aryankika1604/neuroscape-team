// Browser test: the "Related words" tab.
//
// The first look: the tab shows one line, a search box and five words to try.
// If the viewer does nothing for two seconds, the first word is chosen for them.
//
// The board: the chosen word sits in the middle and its 8 most similar words around it.
// How far each one is from the middle is BOARD_RADIUS x (1 - similarity), for every word.
//
// The walk: a click on one of the 8 words makes it the new middle. A trail shows the last
// five words; a click on one of them goes back.
//
// The backdrop: the rest of the map stays behind the board, dimmed, with a few large region
// names. The camera turns slowly around the board until the viewer does anything.
//
// The photos: under the board, up to three stored photos that match the word (similarity of
// 0.2 or more), drawn as textured tiles in the 3D scene. No row when no photo passes.
//
// Old links: links written for the concept map that this tab replaced (Fusion, Lens, Layers,
// Honesty, the legend, the Tour) open the tab like a plain link, without errors.
//
// A typed phrase: any text typed into the search box becomes the middle of the board. The
// CLIP model runs in the browser for it (this part of the test downloads the model, so it
// needs the internet). Fly mode on the F key is checked here too.
//
//   1. python3 tools/serve.py            (or: cd pipeline && uv run python llm_server.py)
//   2. cd tools/tests && npm install && node e2e_words.mjs
// Set BASE to test another address and CHROME to use another browser binary.
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const THE_LINE = 'Pick a word. See what the AI thinks is related.';
const START_WORDS = ['dog', 'ocean', 'coffee', 'piano', 'bicycle'];
const PHOTO_CUT_OFF = 0.2;        // a photo counts as a match from this similarity on (the app's own rule)
const BEFORE_CHOICE_MS = 1000;    // a moment inside the two seconds of waiting
const AFTER_CHOICE_MS = 3500;     // a moment well after the two seconds
const BOARD_RADIUS = 30;          // world units from the middle of the board to its rim (the app's own number)
const BOARD_SETTLE_MS = 2200;     // the neighbours take 1.4 s to move onto the board
const NEAR_ENOUGH = 0.01;         // world units: two distances this close count as equal
const WORDS_WITH_LONG_LABELS = ['algebra', 'art museum', 'machine learning', 'piano', 'bicycle', 'dog', 'ocean', 'coffee'];   // boards looked at for labels that cover each other
const LABEL_PADDING = 9;          // pixels of empty space at each end of a word label (the app's own number, from the CSS)
const TYPED_PHRASE = 'a sleepy dragon guarding a library';
const TYPED_NOTE = 'computed in your browser';       // written beside a typed phrase (the app's own words)
const MODEL_WAIT_MS = 180000;     // the model is downloaded the first time a phrase is typed
// Links to things the concept map had and this tab does not have.
const OLD_LINKS = [
  '?fusion=doctor,robot&alpha=0.5&ride=1', '?lens=past,future', '?mode=fusion', '?mode=lens', '?mode=layers&layer=4',
  '?layer=4', '?cat=animals', '?tour=1', '?mode=explore&nointro=1',
];
// Files the concept map read and this tab does not need (they stay in data/ for the pipeline and its checks).
const FILES_NOT_NEEDED = ['layers.f32', 'knn.u16', 'trust_umap.f32', 'trust_pca.f32'];
// Controls that were removed from the page.
const REMOVED_CONTROLS = ['#legend', '#modes', '#btn-upload', '#btn-tour', '#btn-honesty', '#btn-fly', '#drop', '#file',
  '#more [data-mode=fusion]', '#more [data-mode=lens]', '[data-layout]'];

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

/** Runs inside the page. Reports what the Related words tab shows right now. */
function lookAtPage() {
  const app = window.neuroscape;
  const report = { ready: false };
  if (!app) return report;
  report.ready = true;

  function isShown(element) {
    if (!element || element.hidden) return false;
    if (getComputedStyle(element).display === 'none') return false;
    return element.getBoundingClientRect().width > 0;
  }

  report.tab = document.querySelector('#tabs button.active').textContent;
  report.tabs = [];
  for (const button of document.querySelectorAll('#tabs button')) report.tabs.push(button.textContent);

  const line = document.getElementById('words-line');
  report.line = isShown(line) ? line.textContent : null;
  report.searchShown = isShown(document.getElementById('q'));

  report.chips = [];
  report.litChips = [];
  for (const button of document.querySelectorAll('#words-chips button')) {
    if (!isShown(button)) continue;
    report.chips.push(button.textContent);
    if (button.classList.contains('active')) report.litChips.push(button.textContent);
  }

  const selected = app.state.selected;              // the chosen word, or -1
  report.chosen = selected >= 0 ? app.u.labels[selected] : null;
  report.mix = app.u.mix;                           // 1 = nothing is moving between two layouts
  return report;
}

/**
 * Runs inside the page. For each start word: is it a stored word, how many photos are above
 * the cut-off, and its 8 most similar words. Everything is computed from the stored vectors.
 */
function measureStartWords(words, photoCutOff) {
  const universe = window.neuroscape.u;
  const measured = [];
  for (const word of words) {
    const index = universe.find(word);
    const entry = { word, isStoredWord: index >= 0 && index < universe.nText, photos: 0, neighbours: [] };
    if (index >= 0) {
      const vector = universe.space.vec(index);
      const similarities = universe.space.sims(vector);
      const order = [];
      for (let other = 0; other < universe.nText; other++) {
        if (other !== index) order.push(other);
      }
      order.sort((first, second) => similarities[second] - similarities[first]);
      for (const other of order.slice(0, 8)) entry.neighbours.push(universe.labels[other]);
      // photos are the stored items that come after the words
      for (let other = universe.nText; other < universe.nText + universe.meta.nImage; other++) {
        if (similarities[other] >= photoCutOff) entry.photos += 1;
      }
    }
    measured.push(entry);
  }
  return measured;
}

/**
 * Runs inside the page. Reports the board: the word in the middle, the lit words around it,
 * where they are in the 3D scene, and what their labels say. It also works out the 8 most
 * similar words again, straight from the stored vectors, to compare with.
 */
function lookAtBoard() {
  const app = window.neuroscape;
  const universe = app.u;
  const centre = app.state.selected;
  const report = { centre: centre >= 0 ? universe.labels[centre] : null, mix: universe.mix, dimming: app.shared.uFocus.value };
  report.ringsShown = app.board.mesh.visible && app.board.material.uniforms.uOpacity.value > 0.9;

  function distanceBetween(positions, first, second) {
    const dx = positions[first * 3] - positions[second * 3];
    const dy = positions[first * 3 + 1] - positions[second * 3 + 1];
    const dz = positions[first * 3 + 2] - positions[second * 3 + 2];
    return Math.hypot(dx, dy, dz);
  }

  // items that are lit up: 1 = a neighbour, 2 = the word in the middle
  report.litCount = 0;
  for (let i = 0; i < universe.count; i++) {
    if (universe.stateArr[i] !== 0) report.litCount += 1;
  }

  // the labels on screen
  report.wordLabels = [];
  for (const element of document.querySelectorAll('#labels div.word')) {
    if (element.style.display !== 'none') report.wordLabels.push(element.textContent);
  }
  report.ringLabels = [];
  for (const element of document.querySelectorAll('#labels div.ring')) {
    if (element.style.display !== 'none') report.ringLabels.push(element.textContent);
  }
  report.ringDistances = [];
  for (const label of app.labels.groups.board) {
    if (label.cls !== 'ring') continue;
    const dx = label.pos[0] - app.board.centre.x;
    const dz = label.pos[2] - app.board.centre.z;
    report.ringDistances.push({ text: label.text, distance: Math.hypot(dx, dz) });
  }
  if (centre < 0) return report;

  // what the app shows
  const home = universe.layouts[app.layout];
  report.neighbours = [];
  for (const neighbour of app.state.neighbours) {
    report.neighbours.push({
      word: universe.labels[neighbour.i],
      similarity: neighbour.s,
      distance: distanceBetween(universe.cur, neighbour.i, centre),          // where it is now
      startedOnMap: distanceBetween(universe.a, neighbour.i, centre) > 0 && universe.a[neighbour.i * 3] === home[neighbour.i * 3],
      isStoredWord: neighbour.i < universe.nText,
    });
  }
  report.centreAtHome = universe.cur[centre * 3] === home[centre * 3] && universe.cur[centre * 3 + 1] === home[centre * 3 + 1];

  // the same 8 words worked out again from the stored vectors: every stored word, sorted by similarity
  const similarities = universe.space.sims(universe.space.vec(centre));
  const order = [];
  for (let other = 0; other < universe.nText; other++) {
    if (other !== centre) order.push(other);
  }
  order.sort((first, second) => similarities[second] - similarities[first]);
  report.fresh = [];
  for (const other of order.slice(0, 8)) {
    report.fresh.push({ word: universe.labels[other], similarity: similarities[other] });
  }
  return report;
}

/**
 * Runs inside the page. Reports the camera (seen from the point it turns around) and the
 * large region names. It also works out again which five regions are nearest to the board.
 */
function lookAtBackdrop() {
  const app = window.neuroscape;
  const pivot = app.rig.controls.target;            // the point the camera turns around
  const camera = app.camera.position;
  const report = {
    turning: app.rig.autoRotate,
    angle: Math.atan2(camera.x - pivot.x, camera.z - pivot.z) * 180 / Math.PI,      // degrees around the vertical axis
    distance: camera.distanceTo(pivot),
    pivotIsUnderBoard: Math.abs(pivot.x - app.board.centre.x) < 0.001 && Math.abs(pivot.z - app.board.centre.z) < 0.001,
    bigNames: [],
    smallNames: 0,
  };
  for (const element of document.querySelectorAll('#labels div.cluster')) {
    if (element.style.display === 'none') continue;
    if (element.classList.contains('big')) report.bigNames.push(element.textContent);
    else report.smallNames += 1;
  }
  // the five regions whose middles are nearest to the middle of the board
  const { pos } = app.u.centroids();
  const regions = [];
  for (let c = 0; c < app.u.categories.length; c++) {
    const distance = Math.hypot(pos[c * 3] - app.board.centre.x, pos[c * 3 + 1] - app.board.centre.y, pos[c * 3 + 2] - app.board.centre.z);
    regions.push({ name: app.u.categories[c].name, distance });
  }
  regions.sort((first, second) => first.distance - second.distance);
  report.nearestRegions = [];
  for (const region of regions.slice(0, 5)) report.nearestRegions.push(region.name);
  return report;
}

/** Runs inside the page. Where on the page (in CSS pixels) the star of `word` is drawn right now. */
function screenPlaceOf(word) {
  const app = window.neuroscape;
  const point = app.u.position(app.u.find(word)).project(app.camera);      // 3D point -> -1..1 across the window
  return { x: (point.x * 0.5 + 0.5) * window.innerWidth, y: (-point.y * 0.5 + 0.5) * window.innerHeight };
}

/**
 * Runs inside the page. Finds a star of the dimmed map that is drawn inside the window,
 * away from the board's own words and the controls, and reports where it is.
 */
function findBackdropStar() {
  const app = window.neuroscape;
  const universe = app.u;
  const lit = [app.state.selected];
  for (const neighbour of app.state.neighbours) lit.push(neighbour.i);
  const litPlaces = [];
  for (const index of lit) {
    const point = universe.position(index).project(app.camera);
    litPlaces.push({ x: (point.x * 0.5 + 0.5) * window.innerWidth, y: (-point.y * 0.5 + 0.5) * window.innerHeight });
  }
  for (let i = 0; i < universe.nText; i++) {
    if (lit.includes(i)) continue;
    const point = universe.position(i).project(app.camera);
    if (point.z > 1 || point.z < -1) continue;                             // behind the camera
    const x = (point.x * 0.5 + 0.5) * window.innerWidth;
    const y = (-point.y * 0.5 + 0.5) * window.innerHeight;
    if (x < 300 || x > window.innerWidth - 300 || y < 260 || y > window.innerHeight - 200) continue;
    let clearOfBoardWords = true;
    for (const place of litPlaces) {
      if (Math.hypot(place.x - x, place.y - y) < 60) clearOfBoardWords = false;
    }
    if (clearOfBoardWords) return { word: universe.labels[i], x, y };
  }
  return null;
}

/** Runs inside the page. The trail as text: the words in order, the current one marked with *. */
function readTrail() {
  const box = document.getElementById('words-trail');
  const words = [];
  for (const button of box.querySelectorAll('button')) {
    words.push(button.textContent + (button.classList.contains('active') ? '*' : ''));
  }
  return { shown: !box.hidden, words: words.join(' > ') };
}

/**
 * Runs inside the page. Reports the row of photos under the board, and works out again from
 * the stored vectors which photos should be there (the 3 most similar ones at or above the cut-off).
 */
function lookAtPhotos(photoCutOff) {
  const app = window.neuroscape;
  const universe = app.u;
  const centre = app.state.selected;
  const report = { centre: universe.labels[centre], tiles: [], heading: null, credit: null };

  // where a 3D point (given as [x, y, z]) is on the page, in CSS pixels
  function screenPlace(xyz) {
    const point = app.board.centre.clone().fromArray(xyz).project(app.camera);
    return { x: (point.x * 0.5 + 0.5) * window.innerWidth, y: (-point.y * 0.5 + 0.5) * window.innerHeight };
  }

  // the tiles that are drawn
  for (let n = 0; n < app.photoRow.tiles.length; n++) {
    const tile = app.photoRow.tiles[n];
    if (!tile.visible || !app.photoRow.group.visible) continue;
    const item = app.photoRow.photos[n];
    const shownRectangle = tile.material.uniforms.uTile.value.toArray();
    const storedRectangle = Array.from(universe.tile.subarray(item * 4, item * 4 + 4));
    report.tiles.push({
      item,
      isMeshInScene: tile.isMesh === true && tile.parent === app.photoRow.group && app.photoRow.group.parent === app.scene,
      showsItsOwnPicture: shownRectangle.join() === storedRectangle.join(),
      usesTheAtlas: tile.material.uniforms.uAtlas.value === app.images.atlas && app.images.atlas.image.width > 1,
      opacity: tile.material.uniforms.uOpacity.value,
      place: screenPlace(tile.position.toArray()),
    });
  }

  // the labels the row uses
  for (const element of document.querySelectorAll('#labels div.photos-head')) {
    if (element.style.display !== 'none') report.heading = element.textContent;
  }
  for (const element of document.querySelectorAll('#labels div.credit')) {
    if (element.style.display !== 'none') report.credit = element.textContent;
  }
  report.htmlImages = document.querySelectorAll('#words img, #panel img, #labels img').length;

  // the lowest point of the board on screen: the lowest of its ring labels and its words
  report.boardBottom = 0;
  for (const label of app.labels.groups.board) {
    if (label.cls === 'ring') report.boardBottom = Math.max(report.boardBottom, screenPlace(label.pos).y);
  }
  for (const neighbour of app.state.neighbours) {
    report.boardBottom = Math.max(report.boardBottom, screenPlace(universe.position(neighbour.i).toArray()).y);
  }

  // worked out again: the photos sorted by similarity, kept if they reach the cut-off, at most three
  const similarities = universe.space.sims(universe.space.vec(centre));
  const photos = [];
  for (let item = universe.nText; item < universe.nText + universe.meta.nImage; item++) {
    if (similarities[item] >= photoCutOff) photos.push(item);
  }
  photos.sort((first, second) => similarities[second] - similarities[first]);
  report.fresh = photos.slice(0, 3);
  report.photosAtHome = true;
  const home = universe.layouts[app.layout];
  for (const item of report.fresh) {
    if (universe.cur[item * 3] !== home[item * 3] || universe.stateArr[item] !== 0) report.photosAtHome = false;
  }
  return report;
}

/**
 * Runs inside the page. Looks for labels that cannot be read: two labels of the board
 * (the word in the middle and its 8 words) whose text covers each other, and region
 * names that sit behind the heading of the page. `padding` is the empty space at each
 * end of the label of one of the 8 words, which may overlap without harm.
 */
function lookAtLabels(padding) {
  const boxes = [];
  for (const element of document.querySelectorAll('#labels div.sel, #labels div.word')) {
    if (element.style.display === 'none') continue;
    const box = element.getBoundingClientRect();
    let emptyEnds = 0;
    if (element.classList.contains('word')) emptyEnds = padding;
    boxes.push({ text: element.textContent, left: box.left + emptyEnds, right: box.right - emptyEnds, top: box.top, bottom: box.bottom });
  }
  const covered = [];
  for (let first = 0; first < boxes.length; first++) {
    for (let second = first + 1; second < boxes.length; second++) {
      const a = boxes[first];
      const b = boxes[second];
      const apartSideways = a.right <= b.left || b.right <= a.left;
      const apartUpDown = a.bottom <= b.top || b.bottom <= a.top;
      if (!apartSideways && !apartUpDown) covered.push(`${a.text} / ${b.text}`);
    }
  }
  const headingBottom = document.getElementById('words-chips').getBoundingClientRect().bottom;
  const behindHeading = [];
  for (const element of document.querySelectorAll('#labels div.cluster')) {
    if (element.style.display === 'none') continue;
    if (element.getBoundingClientRect().top < headingBottom) behindHeading.push(element.textContent);
  }
  return { labelCount: boxes.length, covered, behindHeading };
}

/** True if the row in `report` shows exactly the photos that should be there, each with its own picture. */
function photosAreTrue(report) {
  if (report.tiles.length !== report.fresh.length) return false;
  for (let n = 0; n < report.tiles.length; n++) {
    const tile = report.tiles[n];
    if (tile.item !== report.fresh[n]) return false;
    if (!tile.isMeshInScene || !tile.showsItsOwnPicture || !tile.usesTheAtlas || tile.opacity < 0.9) return false;
  }
  return true;
}

/** Runs inside the page. Reports the phrase in the middle of the board, if it is one the viewer typed. */
function lookAtTypedPhrase() {
  const app = window.neuroscape;
  const centre = app.state.selected;
  const report = { centre: centre >= 0 ? app.u.labels[centre] : null, middleLabels: [], savedKeys: [] };
  report.isStoredItem = centre >= 0 && centre < app.u.baseCount;
  for (const element of document.querySelectorAll('#labels div.sel')) {
    if (element.style.display !== 'none') report.middleLabels.push(element.textContent);
  }
  // the vector of the phrase must be a unit vector, like every stored one
  if (centre >= 0) {
    let sumOfSquares = 0;
    for (const value of app.u.space.vec(centre)) sumOfSquares += value * value;
    report.vectorLength = Math.sqrt(sumOfSquares);
  }
  for (let n = 0; n < localStorage.length; n++) report.savedKeys.push(localStorage.key(n));
  return report;
}

/** True if the board in `report` shows exactly the 8 most similar words, each at its true distance. */
function boardIsTrue(report) {
  if (!report.neighbours || report.neighbours.length !== 8) return false;
  for (let rank = 0; rank < 8; rank++) {
    const shown = report.neighbours[rank];
    const fresh = report.fresh[rank];
    if (shown.word !== fresh.word || !shown.isStoredWord) return false;
    if (Math.abs(shown.similarity - fresh.similarity) > 1e-6) return false;
    const wantedDistance = BOARD_RADIUS * (1 - fresh.similarity);
    if (Math.abs(shown.distance - wantedDistance) > NEAR_ENOUGH) return false;
    const wantedLabel = `${fresh.word} ${Math.round(fresh.similarity * 100)}%`;
    if (!report.wordLabels.includes(wantedLabel)) return false;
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
const dataFilesAsked = [];        // names of the files under data/ that the page has asked for
page.on('request', (request) => {
  const address = request.url();
  if (address.includes('/data/')) dataFilesAsked.push(address.split('/').pop());
});

/** Open the page at `query` and wait until the app is there. */
async function open(query) {
  await page.goto(`${BASE}/index.html${query}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.neuroscape !== undefined, { timeout: 20000 });
}

// ------------------------------------------------------------ the first look, with no input at all
await open('?mode=explore');
await sleep(BEFORE_CHOICE_MS);
const waiting = await page.evaluate(lookAtPage);
check('the second tab is called "Related words"',
  waiting.tab === 'Related words' && waiting.tabs.join() === 'LLM Lab,Related words', waiting);
check('the tab opens with one line, the search box and five words to try',
  waiting.line === THE_LINE && waiting.searchShown && waiting.chips.join() === START_WORDS.join(), waiting);
check('the map is there at once: there is no opening animation', waiting.mix === 1, waiting);
check('during the first two seconds no word is chosen', waiting.chosen === null && waiting.litChips.length === 0, waiting);

const measured = await page.evaluate(measureStartWords, START_WORDS, PHOTO_CUT_OFF);
let wordsAreGood = true;
for (const entry of measured) {
  if (!entry.isStoredWord || entry.photos < 2 || entry.neighbours.length !== 8) wordsAreGood = false;
}
check('each of the five words is a stored word with at least two photos above the cut-off', wordsAreGood, measured);
console.log('the five start words, measured from the stored vectors:');
for (const entry of measured) {
  console.log(`  ${entry.word}: ${entry.photos} photos above the cut-off; nearest words: ${entry.neighbours.join(', ')}`);
}

await sleep(AFTER_CHOICE_MS - BEFORE_CHOICE_MS);
const chosen = await page.evaluate(lookAtPage);
check('with no input, the first word is chosen after two seconds, and the line stays',
  chosen.chosen === START_WORDS[0] && chosen.litChips.join() === START_WORDS[0] && chosen.line === THE_LINE, chosen);

// ------------------------------------------------------------ the board of the first word
await sleep(BOARD_SETTLE_MS);
const dogBoard = await page.evaluate(lookAtBoard);
check('the chosen word is in the middle, at its own place on the map, and everything else is dimmed',
  dogBoard.centre === 'dog' && dogBoard.centreAtHome && dogBoard.litCount === 9 && dogBoard.dimming > 0.9 && dogBoard.mix === 1, dogBoard);
check('the board shows the 8 most similar stored words, each labelled with its similarity and placed at 30 x (1 - similarity) from the middle',
  boardIsTrue(dogBoard), dogBoard);
let movedFromMap = true;
for (const neighbour of dogBoard.neighbours) {
  if (!neighbour.startedOnMap) movedFromMap = false;
}
check('the 8 words moved there from their places on the map (the two-position morph)', movedFromMap, dogBoard.neighbours);
let ringsAreTrue = dogBoard.ringsShown && dogBoard.ringLabels.length === 5;
for (const ring of dogBoard.ringDistances) {
  const wantedDistance = BOARD_RADIUS * (1 - Number(ring.text.replace('%', '')) / 100);
  if (Math.abs(ring.distance - wantedDistance) > NEAR_ENOUGH) ringsAreTrue = false;
}
check('rings are drawn at 80%, 60%, 40%, 20% and 0%, and each value is written at its own distance',
  ringsAreTrue && dogBoard.ringLabels.join() === '80%,60%,40%,20%,0%', { labels: dogBoard.ringLabels, distances: dogBoard.ringDistances });
let nearerMeansMoreAlike = true;
for (let rank = 1; rank < dogBoard.neighbours.length; rank++) {
  const closer = dogBoard.neighbours[rank - 1];
  const further = dogBoard.neighbours[rank];
  if (closer.similarity < further.similarity || closer.distance > further.distance + NEAR_ENOUGH) nearerMeansMoreAlike = false;
}
check('a word that is more alike is never further from the middle', nearerMeansMoreAlike, dogBoard.neighbours);

// ------------------------------------------------------------ the backdrop (still no input)
const turnStart = await page.evaluate(lookAtBackdrop);
await sleep(1500);
const turnLater = await page.evaluate(lookAtBackdrop);
const degreesTurned = Math.abs(turnLater.angle - turnStart.angle);
check('with no input the camera turns slowly around the board, at the same distance',
  turnStart.turning && turnStart.pivotIsUnderBoard && degreesTurned > 1 && degreesTurned < 8 && Math.abs(turnLater.distance - turnStart.distance) < 0.05,
  { turnStart, turnLater, degreesTurned });
let namesAreNearest = turnLater.bigNames.length >= 1 && turnLater.bigNames.length <= 5;
for (const name of turnLater.bigNames) {
  if (!turnLater.nearestRegions.includes(name)) namesAreNearest = false;
}
check('behind the board only a few region names are written, large: the regions nearest to the word',
  namesAreNearest && turnLater.smallNames === 0, { shown: turnLater.bigNames, nearest: turnLater.nearestRegions, small: turnLater.smallNames });

await page.keyboard.press('Shift');
await sleep(1500);                                   // the turn does not stop dead: it glides out for about a second
const stopStart = await page.evaluate(lookAtBackdrop);
await sleep(1000);
const stopLater = await page.evaluate(lookAtBackdrop);
check('any input stops the turning', !stopStart.turning && Math.abs(stopLater.angle - stopStart.angle) < 0.05, { stopStart, stopLater });

// the same scale for another word
await page.click('#words-chips button[data-word=bicycle]');
await sleep(BOARD_SETTLE_MS);
const bicycleBoard = await page.evaluate(lookAtBoard);
check('another word gets a board on the same scale', bicycleBoard.centre === 'bicycle' && bicycleBoard.litCount === 9 && boardIsTrue(bicycleBoard), bicycleBoard);

// Esc: the words go back to the map
await page.keyboard.press('Escape');
await sleep(BOARD_SETTLE_MS);
const cleared = await page.evaluate(() => {
  const app = window.neuroscape;
  const universe = app.u;
  const home = universe.layouts[app.layout];
  let allAtHome = true;
  for (let n = 0; n < universe.count * 3; n++) {
    if (universe.cur[n] !== home[n]) allAtHome = false;
  }
  const wordLabels = [...document.querySelectorAll('#labels div.word')].filter((element) => element.style.display !== 'none').length;
  const bigNames = [...document.querySelectorAll('#labels div.cluster.big')].filter((element) => element.style.display !== 'none').length;
  return { chosen: window.neuroscape.state.selected, allAtHome, rings: window.neuroscape.board.mesh.visible, wordLabels, bigNames, dimming: window.neuroscape.shared.uFocus.value };
});
check('Esc sends every word back to its place on the map, removes the board and its large region names, and the map is bright again',
  cleared.chosen === -1 && cleared.allAtHome && !cleared.rings && cleared.wordLabels === 0 && cleared.bigNames === 0 && cleared.dimming < 0.1, cleared);

// ------------------------------------------------------------ the walk
await open('?select=dog');
await sleep(BOARD_SETTLE_MS);
const oneWord = await page.evaluate(readTrail);
check('with one word chosen there is no trail yet', !oneWord.shown, oneWord);

const puppyPlace = await page.evaluate(screenPlaceOf, 'puppy');
await page.mouse.click(puppyPlace.x, puppyPlace.y);
await sleep(BOARD_SETTLE_MS);
const puppyBoard = await page.evaluate(lookAtBoard);
const twoWords = await page.evaluate(readTrail);
check('a click on one of the 8 words makes it the new middle, with its own true board',
  puppyBoard.centre === 'puppy' && puppyBoard.centreAtHome && puppyBoard.litCount === 9 && boardIsTrue(puppyBoard), puppyBoard);
check('the trail then shows both words, the current one last', twoWords.shown && twoWords.words === 'dog > puppy*', twoWords);

const backdropStar = await page.evaluate(findBackdropStar);
await page.mouse.move(backdropStar.x, backdropStar.y);
await sleep(200);
const hoveredItem = await page.evaluate(() => window.neuroscape.state.hovered);
await page.mouse.click(backdropStar.x, backdropStar.y);
await sleep(600);
const afterBackdropClick = await page.evaluate(lookAtPage);
check('a star of the dimmed map behind the board cannot be hovered or clicked',
  backdropStar !== null && hoveredItem === -1 && afterBackdropClick.chosen === 'puppy', { backdropStar, hoveredItem, chosen: afterBackdropClick.chosen });

// walk on until six words have been chosen: the trail keeps the last five
for (const word of ['ocean', 'coffee', 'piano', 'bicycle']) {
  await page.click(`#words-chips button[data-word=${word}]`);
  await sleep(300);
}
const sixWords = await page.evaluate(readTrail);
check('the trail keeps the last five words', sixWords.words === 'puppy > ocean > coffee > piano > bicycle*', sixWords);

await page.click('#words-trail button:nth-of-type(2)');          // "ocean"
await sleep(BOARD_SETTLE_MS);
const wentBack = await page.evaluate(lookAtBoard);
const trailAfterBack = await page.evaluate(readTrail);
check('a click on a word of the trail goes back to it, and the trail ends there',
  wentBack.centre === 'ocean' && boardIsTrue(wentBack) && trailAfterBack.words === 'puppy > ocean*', { centre: wentBack.centre, trail: trailAfterBack });

// ------------------------------------------------------------ the photos
await open('?select=dog');
await sleep(BOARD_SETTLE_MS + 800);
const dogPhotos = await page.evaluate(lookAtPhotos, PHOTO_CUT_OFF);
let rowIsBelowBoard = dogPhotos.tiles.length > 0;
for (const tile of dogPhotos.tiles) {
  if (tile.place.y <= dogPhotos.boardBottom) rowIsBelowBoard = false;
}
check('under the board: the 3 most similar stored photos, as textured tiles in the 3D scene, each showing its own picture from the atlas',
  dogPhotos.tiles.length === 3 && photosAreTrue(dogPhotos) && dogPhotos.htmlImages === 0, dogPhotos);
check('the row has the heading "Photos the AI matches", shows no number, and sits below the board; the photos themselves stay off the board',
  dogPhotos.heading === 'Photos the AI matches' && rowIsBelowBoard && dogPhotos.photosAtHome && dogPhotos.credit === null, dogPhotos);

// the credit appears while the pointer is over a photo
const credits = await page.evaluate(async () => (await fetch('data/credits.json')).json());
const firstPhoto = dogPhotos.tiles[0];
const wantedCredit = credits[firstPhoto.item - (await page.evaluate(() => window.neuroscape.u.nText))];
await page.mouse.move(firstPhoto.place.x, firstPhoto.place.y);
await sleep(400);
const hoveredPhoto = await page.evaluate(lookAtPhotos, PHOTO_CUT_OFF);
await page.mouse.move(200, 600);
await sleep(400);
const leftPhoto = await page.evaluate(lookAtPhotos, PHOTO_CUT_OFF);
check('pointing at a photo shows its credit (title, maker, licence, source) from credits.json; moving away hides it',
  hoveredPhoto.credit !== null && hoveredPhoto.credit.includes(wantedCredit.title) && hoveredPhoto.credit.includes(wantedCredit.creator)
  && hoveredPhoto.credit.includes('CC0') && leftPhoto.credit === null, { shown: hoveredPhoto.credit, wantedCredit, after: leftPhoto.credit });

// a word with two photos above the cut-off, and a word with none
await page.evaluate(() => window.neuroscape.select(window.neuroscape.u.find('astronaut')));
await sleep(BOARD_SETTLE_MS);
const astronautPhotos = await page.evaluate(lookAtPhotos, PHOTO_CUT_OFF);
check('a word with only two photos above the cut-off shows two', astronautPhotos.fresh.length === 2 && photosAreTrue(astronautPhotos) && astronautPhotos.heading !== null, astronautPhotos);
await page.evaluate(() => window.neuroscape.select(window.neuroscape.u.find('dragon')));
await sleep(BOARD_SETTLE_MS);
const dragonPhotos = await page.evaluate(lookAtPhotos, PHOTO_CUT_OFF);
check('a word with no photo above the cut-off shows no row and no heading', dragonPhotos.fresh.length === 0 && dragonPhotos.tiles.length === 0 && dragonPhotos.heading === null, dragonPhotos);

// ------------------------------------------------------------ labels that can be read
const unreadable = [];
for (const word of WORDS_WITH_LONG_LABELS) {
  await page.evaluate((chosenWord) => window.neuroscape.select(window.neuroscape.u.find(chosenWord)), word);
  await sleep(BOARD_SETTLE_MS);
  const labels = await page.evaluate(lookAtLabels, LABEL_PADDING);
  if (labels.labelCount !== 9 || labels.covered.length > 0 || labels.behindHeading.length > 0) unreadable.push({ word, labels });
}
check('on eight boards no two labels of the board cover each other, and no region name sits behind the heading', unreadable.length === 0, unreadable);

// ------------------------------------------------------------ any input hands over to the viewer
await open('?mode=explore');
await sleep(500);
await page.keyboard.press('Shift');
await sleep(AFTER_CHOICE_MS);
const afterKey = await page.evaluate(lookAtPage);
check('a key press during the two seconds stops the page from choosing a word', afterKey.chosen === null, afterKey);

await page.click('#words-chips button[data-word=piano]');
await sleep(600);
const afterClick = await page.evaluate(lookAtPage);
check('a click on one of the five words chooses it',
  afterClick.chosen === 'piano' && afterClick.litChips.join() === 'piano', afterClick);

// ------------------------------------------------------------ other ways into the tab
await open('?trace=capital');                      // the LLM Lab
const inLab = await page.evaluate(lookAtPage);
await page.click('#tabs [data-mode=explore]');
await sleep(AFTER_CHOICE_MS);
const fromLab = await page.evaluate(lookAtPage);
check('in the LLM Lab the line and the words are hidden; opening the tab from there starts the same first look',
  inLab.line === null && inLab.chips.length === 0 && fromLab.line === THE_LINE && fromLab.chosen === START_WORDS[0], { inLab, fromLab });

await open('?select=ocean');
await sleep(AFTER_CHOICE_MS);
const linked = await page.evaluate(lookAtPage);
check('a link that names a word shows that word and is not replaced by the first word',
  linked.chosen === 'ocean' && linked.litChips.join() === 'ocean', linked);

// ------------------------------------------------------------ what was removed
const removed = await page.evaluate((selectors) => {
  const stillThere = [];
  for (const selector of selectors) {
    if (document.querySelector(selector)) stillThere.push(selector);
  }
  const app = window.neuroscape;
  const oldParts = ['planets', 'links', 'fusion', 'axis', 'userItems'];
  const partsStillThere = [];
  for (const name of oldParts) {
    if (app[name] !== undefined) partsStillThere.push(name);
  }
  return { stillThere, partsStillThere, moreMenu: [...document.querySelectorAll('#more > button')].map((button) => button.textContent) };
}, REMOVED_CONTROLS);
check('Fusion, Lens, the Tour, Layers, Honesty, Add image and the legend are gone from the page',
  removed.stillThere.length === 0 && removed.partsStillThere.length === 0 && removed.moreMenu.join() === 'Space view,Your text', removed);
let askedForOldFile = false;
for (const name of FILES_NOT_NEEDED) {
  if (dataFilesAsked.includes(name)) askedForOldFile = true;
}
check('the page no longer downloads the files only the removed views used',
  !askedForOldFile && dataFilesAsked.includes('embeddings.f32') && dataFilesAsked.includes('layout_umap.f32') && dataFilesAsked.includes('layout_pca.f32'), [...new Set(dataFilesAsked)]);

// ------------------------------------------------------------ old links
const oldLinkProblems = [];
for (const link of OLD_LINKS) {
  const problemsBefore = problems.length;
  await open(link);
  await sleep(AFTER_CHOICE_MS);
  const seen = await page.evaluate(lookAtPage);
  const toastShown = await page.evaluate(() => !document.getElementById('toast').hidden);
  const mode = await page.evaluate(() => window.neuroscape.state.mode);
  const fine = problems.length === problemsBefore && !toastShown && mode === 'explore'
    && seen.tab === 'Related words' && seen.line === THE_LINE && seen.chosen === START_WORDS[0];
  if (!fine) oldLinkProblems.push({ link, toastShown, mode, tab: seen.tab, line: seen.line, chosen: seen.chosen, errors: problems.slice(problemsBefore) });
}
check('old links to removed views open Related words with the first look: no error, no error message',
  oldLinkProblems.length === 0, oldLinkProblems);

// ------------------------------------------------------------ Fly mode on the F key
await page.keyboard.press('f');
const flyStart = await page.evaluate(() => ({ mode: window.neuroscape.rig.mode, at: window.neuroscape.camera.position.toArray() }));
await page.keyboard.down('KeyW');
await sleep(900);
await page.keyboard.up('KeyW');
await sleep(300);
const flyEnd = await page.evaluate(() => ({ mode: window.neuroscape.rig.mode, at: window.neuroscape.camera.position.toArray() }));
await page.keyboard.press('f');
const flyOff = await page.evaluate(() => window.neuroscape.rig.mode);
const flown = Math.hypot(flyEnd.at[0] - flyStart.at[0], flyEnd.at[1] - flyStart.at[1], flyEnd.at[2] - flyStart.at[2]);
check('F switches Fly mode on, W moves the camera forward, F switches it off again',
  flyStart.mode === 'fly' && flown > 10 && flyOff === 'orbit', { flyStart, flyEnd, flyOff, flown });

// ------------------------------------------------------------ a typed phrase (downloads the CLIP model)
await open('?mode=explore');
await page.click('#q');
await page.keyboard.type('volc');
await sleep(300);
const suggestions = await page.evaluate(() => {
  const rows = [];
  for (const row of document.querySelectorAll('#suggest .row')) rows.push(row.textContent);
  return rows;
});
check('typing in the search box lists the stored words that match, and a last row that takes the text as typed',
  suggestions[0].startsWith('volcano') && suggestions[suggestions.length - 1].includes('as typed'), suggestions);

await page.evaluate(() => { document.getElementById('q').value = ''; });
await page.keyboard.type(TYPED_PHRASE);
await page.keyboard.press('Enter');
await page.waitForFunction(() => window.neuroscape.state.selected >= window.neuroscape.u.baseCount, { timeout: MODEL_WAIT_MS });
await sleep(BOARD_SETTLE_MS + 600);
const typedBoard = await page.evaluate(lookAtBoard);
const typed = await page.evaluate(lookAtTypedPhrase);
check('a typed phrase becomes the middle of the board; its 8 words are the stored words most similar to the vector made in the browser',
  typed.centre === TYPED_PHRASE && !typed.isStoredItem && Math.abs(typed.vectorLength - 1) < 1e-4 && boardIsTrue(typedBoard), { typed, typedBoard });
check('the middle of the board says that the phrase was computed in the browser',
  typed.middleLabels.length === 1 && typed.middleLabels[0].includes(TYPED_PHRASE) && typed.middleLabels[0].includes(TYPED_NOTE), typed.middleLabels);
const typedTrail = await page.evaluate(readTrail);

await page.reload({ waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape !== undefined, { timeout: 20000 });
await sleep(500);
const afterReload = await page.evaluate((phrase) => ({ found: window.neuroscape.u.find(phrase), extra: window.neuroscape.u.count - window.neuroscape.u.baseCount }), TYPED_PHRASE);
check('a typed phrase is not saved: after a reload it is gone', afterReload.found === -1 && afterReload.extra === 0 && typed.savedKeys.length === 0, { afterReload, saved: typed.savedKeys, typedTrail });

// ------------------------------------------------------------ ?lite uses the smaller model
const requestedFiles = [];
page.on('request', (request) => {
  if (request.url().includes('.onnx')) requestedFiles.push(request.url().split('/').pop());
});
await open('?mode=explore&lite=1');
const liteBoard = await page.evaluate(async () => {
  const app = window.neuroscape;
  const index = await app.choosePhrase('a red sports car');
  const words = [];
  for (const neighbour of app.state.neighbours) words.push(app.u.labels[neighbour.i]);
  return { centre: app.u.labels[index], words };
});
let liteFilesOnly = requestedFiles.length > 0;
for (const name of requestedFiles) {
  if (!name.includes('quantized')) liteFilesOnly = false;
}
check('with ?lite the smaller (8-bit) model is downloaded, and a typed phrase still gets its 8 words',
  liteFilesOnly && liteBoard.centre === 'a red sports car' && liteBoard.words.length === 8, { requestedFiles, liteBoard });

check('no errors in the browser console', problems.length === 0, problems);

await browser.close();
console.log(JSON.stringify(results, null, 1));
const failed = Object.values(results).filter((value) => value !== 'PASS').length;
process.exit(failed > 0 ? 1 : 0);
