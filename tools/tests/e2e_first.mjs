// Browser test for the first look: what a visitor sees who opens the page and touches nothing.
//   1. cd pipeline && uv run python llm_server.py      (or: python3 tools/serve.py)
//   2. cd tools/tests && npm install && node e2e_first.mjs
// Set BASE to test another address and CHROME to use another browser binary.
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const shots = new URL('./shots/', import.meta.url).pathname;
fs.mkdirSync(shots, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--window-size=1440,900', '--hide-scrollbars'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 2 },
});
const page = await browser.newPage();
const logs = [];
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') logs.push(`[${m.type()}] ${m.text()}`); });
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ev = (fn, ...a) => page.evaluate(fn, ...a);
const results = {};
const check = (name, ok, detail = '') => { results[name] = ok ? 'PASS' : `FAIL ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`; };

// what is on screen right now, read from the page (never set by the test)
const look = () => ev(() => {
  const t = neuroscape.lab.tower, tr = t.trace, cap = document.getElementById('caption'), q = document.getElementById('question');
  const shown = (e) => !!e && !e.hidden && getComputedStyle(e).display !== 'none' && e.getBoundingClientRect().width > 0;
  return {
    example: neuroscape.lab.exampleId, question: shown(q) ? q.textContent : null, caption: shown(cap) ? cap.querySelector('span')?.textContent : null,
    hint: shown(cap) ? cap.querySelector('small')?.textContent ?? null : null, story: t.story ? { i: t.story.i, done: t.story.done, last: t.story.last } : null,
    riding: t.riding, floor: t.floor, shown: t.scene.floor, target: t.floorTarget, pose: t.pose, play: document.getElementById('tw-play')?.textContent,
    now: document.querySelector('#ruler .now')?.dataset.f, ms: performance.now(),
  };
});
// the first-look state: wait for the trace, nothing else
const open = async (query = '') => {
  await page.goto(`${BASE}/index.html${query}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.neuroscape?.lab?.trace, { timeout: 20000 });
};

// ------------------------------------------------------------ no interaction at all
await open();
await page.waitForFunction(() => neuroscape.lab.tower.story, { timeout: 5000 }).catch(() => {});
const begin = await look();
check('a plain visit opens the "capital" example with one line: "What word comes next?"', begin.example === 'capital' && begin.question === 'What word comes next?', begin);
check('the story starts by itself on floor 0 with its first caption', begin.story && begin.story.i === 0 && begin.floor === 0 && begin.caption === 'The sentence climbs through 28 layers of the model.' && begin.riding && begin.hint?.includes('take over'), begin);

// the answer floor, worked out here from the guesses on every floor (not read from the file's own field)
const truth = await ev(() => {
  const tr = neuroscape.lab.trace, last = tr.lastOf(0), tops = Array.from({ length: tr.L + 1 }, (_, l) => tr.lens(l, last)[0].text);
  let floor = tr.L; while (floor > 0 && tops[floor - 1] === tops[tr.L]) floor--;
  return { floor, text: tops[tr.L], stored: tr.answer(0), steps: tr.story.map((s) => s.layer), p: tr.lens(floor, last)[0].p, sentence: tr.sentence(0).tokens.join('') };
});
check('the trace says where the answer appears, and it is where the guesses say: Tokyo from floor 24', truth.floor === 24 && truth.text === ' Tokyo' && truth.stored.floor === truth.floor && truth.stored.text === truth.text && Math.abs(truth.stored.p - 0.47) < 0.01, truth);

await page.waitForFunction((f) => { const t = neuroscape.lab.tower; return t.story?.done && Math.abs(t.scene.floor - f) < 0.02; }, { timeout: 12000 }, truth.floor).catch(() => {});
const arrived = await look();
// The words are drawn inside the 3D picture, so the test cannot read them as text. Instead it
// checks that every token has a tile with its word, and that pointing at the middle of each
// tile on screen picks exactly that token.
const onScreen = await ev(() => {
  const t = neuroscape.lab.tower, sc = t.scene, tr = t.trace, cam = neuroscape.camera;
  const vis = (e) => e.style.display !== 'none' && e.getBoundingClientRect().width > 0;
  const picked = [], inView = [];
  for (const word of sc.tiles.words) {
    const v = sc.tiles.centreOf(word.token, cam.position.clone()).project(cam);
    const x = (v.x * 0.5 + 0.5) * innerWidth, y = (-v.y * 0.5 + 0.5) * innerHeight;
    inView.push(x > 0 && x < innerWidth && y > 60 && y < innerHeight - document.getElementById('dock').offsetHeight);
    picked.push(t.pick(x, y)?.token);
  }
  // the answer card: its words, and whether all of it is on screen above the controls
  const cardElement = document.querySelector('#cards .answer-card');
  const cardBox = cardElement.getBoundingClientRect();
  const card = {
    shown: vis(cardElement),
    word: cardElement.querySelector('.answer-top .answer-word')?.textContent,
    share: cardElement.querySelector('.answer-top .answer-share')?.textContent,
    inView: cardBox.left > 0 && cardBox.right < innerWidth && cardBox.top > 60 && cardBox.bottom < innerHeight - document.getElementById('dock').offsetHeight,
  };
  return { card, words: sc.tiles.words.map((w) => w.text).join(' '), tilesShown: sc.tiles.group.visible, picked, inView, want: tr.sentence(0).tokens.map((_, p) => p),
    label: document.getElementById('scene').getAttribute('aria-label') };
});
check('with no interaction the ride reaches the floor where the answer appears within 10 seconds of the page load', arrived.ms < 10000 && arrived.floor === truth.floor && arrived.story?.done && !arrived.riding, { ms: arrived.ms, arrived });
check('it stops there with that floor’s caption; the last caption has no "take over" hint', arrived.caption === 'Tokyo becomes the top guess at floor 24 and stays.' && arrived.hint === null && arrived.now === String(truth.floor) && arrived.play === 'Play' && arrived.question === 'What word comes next?', arrived);
check('the sentence is on screen as word tiles, each one where the pointer finds it', onScreen.words === 'The capital of Japan is' && onScreen.tilesShown && onScreen.inView.every(Boolean) && onScreen.picked.join() === onScreen.want.join() && onScreen.label.endsWith('The capital of Japan is'), onScreen);
check('the guess on that floor is on screen, on the answer card: Tokyo 70%', onScreen.card.shown && onScreen.card.inView && onScreen.card.word === 'Tokyo' && onScreen.card.share === `${Math.round(truth.p * 100)}%`, onScreen.card);
await page.screenshot({ path: `${shots}e2e-first-arrived.png` });
await sleep(2500);
const later = await look();
check('it stays there: nothing moves until the viewer does something', later.floor === truth.floor && later.story?.done && later.caption === arrived.caption, later);
const fps = await ev(() => new Promise((res) => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 > 1500) res(n / 1.5); else requestAnimationFrame(f); }; requestAnimationFrame(f); }));
check('60 fps', fps > 55, fps);

// ------------------------------------------------------------ any click, key or scroll hands control to the viewer
const midRide = async () => { await open(); await page.waitForFunction(() => neuroscape.lab.tower.scene.floor > 4, { timeout: 8000 }); };
await midRide();
await page.mouse.click(1300, 200); await sleep(700);                       // empty space, nothing under the pointer
const clicked = await look();
check('a click during the ride stops it at once, on a whole floor', !clicked.story && !clicked.riding && clicked.caption === null && Number.isInteger(clicked.target) && clicked.floor < truth.floor && Math.abs(clicked.shown - clicked.floor) < 0.05 && clicked.play === 'Play', clicked);
await sleep(1500);
check('and it does not start again by itself', await ev((f) => !neuroscape.lab.tower.story && neuroscape.lab.tower.floor === f, clicked.floor));

await midRide();
await page.focus('#scene'); await page.keyboard.press('ArrowLeft'); await sleep(600);
const keyed = await look();
check('a key during the ride stops it, and the key still does its own work', !keyed.story && keyed.caption === null && Number.isInteger(keyed.target) && await ev(() => neuroscape.lab.tower.scene.selected === 3), keyed);

await midRide();
await page.mouse.move(760, 330); await page.mouse.wheel({ deltaY: -120 }); await sleep(700);
const wheeled = await look();
check('a scroll during the ride stops it', !wheeled.story && wheeled.caption === null && Number.isInteger(wheeled.target), wheeled);

await midRide();
await page.keyboard.press('p'); await sleep(500);
const presenting = await look();
check('P (hide the controls to present) does not stop the ride', presenting.story && await ev(() => document.body.classList.contains('present')), presenting);
await page.keyboard.press('Escape'); await sleep(300);
const escaped = await look();
check('Esc stops the ride first', !escaped.story && escaped.caption === null && Number.isInteger(escaped.target), escaped);

// ------------------------------------------------------------ Play is the same ride, with every caption
await page.keyboard.press('Escape'); await sleep(300);                      // out of Present
await page.click('#tw-play'); await sleep(500);
const replay = await look();
check('Play starts the ride from the first caption (the Story button is gone)', replay.story && replay.story.i === 0 && replay.story.last === truth.steps.length - 1 && replay.play === 'Pause' && await ev(() => !document.getElementById('tw-story')), replay);
await page.click('#tw-play'); await sleep(300);
const paused = await look();
check('the same button pauses it', !paused.story && !paused.riding && paused.play === 'Play', paused);
await page.focus('#scene'); await page.keyboard.press(' '); await sleep(400);
const spaced = await look();
await page.keyboard.press(' '); await sleep(300);
check('Space plays and pauses', spaced.story && spaced.riding && !(await look()).story, spaced);

// Play clicked with the mouse keeps the keyboard focus: Space must then pause once, not pause and start again
await page.click('#tw-play'); await sleep(500);
const byMouse = await look();
await page.keyboard.press(' '); await sleep(500);
const thenSpace = await look();
check('Space after clicking Play pauses and stays paused', byMouse.riding && !thenSpace.story && !thenSpace.riding && thenSpace.play === 'Play', { byMouse, thenSpace });

// the guided tour uses the plain ride, so that its own caption is not replaced by the story's
await ev(() => neuroscape.lab.tower.play(2.6, true)); await sleep(1500);
const plain = await look();
check('the plain ride (used by the tour) rises steadily and shows no story caption', !plain.story && plain.riding && plain.caption === null && plain.shown > 0.5, plain);
await ev(() => neuroscape.lab.tower.play());

// the whole story, quickly: every caption appears on its own floor, and the last one stays
await ev(() => neuroscape.lab.tower.startStory({ hold: 0.8 }));
const seen = [];
for (let k = 0; k < 300; k++) {
  const s = await look();
  if (s.story && Math.abs(s.shown - s.floor) < 0.05 && !seen.some((x) => x.i === s.story.i)) seen.push({ i: s.story.i, floor: s.floor, caption: s.caption });
  if (s.story?.done && seen.length > s.story.last) break;
  await sleep(50);
}
const wanted = await ev(() => neuroscape.lab.trace.story.map((s, i) => ({ i, floor: s.layer, caption: s.text })));
check('the full ride shows each caption on its own floor, in order, and ends on the top floor', JSON.stringify(seen) === JSON.stringify(wanted) && seen.at(-1)?.floor === 28, { seen, wanted });

// ------------------------------------------------------------ links to a particular state do not autoplay
for (const [query, want] of [['?trace=capital', 'overview'], ['?floor=3', 'floor'], ['?trace=bank&compare=1', 'overview']]) {
  await open(query); await sleep(2500);
  const s = await look();
  check(`a link with ${query} opens that state and does not start the ride`, !s.story && !s.riding && s.caption === null && s.pose === want && (query !== '?floor=3' || s.floor === 3), s);
}

// ------------------------------------------------------------ links to the examples that moved into "More" still work
const movedNames = { lookahead: 'Same start, different last word', repeat: 'Continuing a pattern', spring: 'Spring: a season or a coil?', agreement: '“is” or “are”?' };
for (const id of Object.keys(movedNames)) {
  await open(`?trace=${id}`);
  await page.waitForFunction((want) => neuroscape.lab.exampleId === want, { timeout: 8000 }, id).catch(() => {});
  await sleep(1200);
  const state = await look();
  const name = await ev(() => document.getElementById('tw-name')?.textContent ?? null);
  check(`the link ?trace=${id} still opens that example, and the strip names it`, state.example === id && !state.riding && name === movedNames[id], { state, name });
}
await open('?trace=repeat&cut=2-5');
await page.waitForFunction(() => neuroscape.lab.trace?.intervention, { timeout: 20000 }).catch(() => {});
await sleep(1500);
const cutLink = await ev(() => {
  const removal = neuroscape.lab.trace.intervention;
  return { example: neuroscape.lab.exampleId, layer: removal?.layer, head: removal?.head, rows: neuroscape.lab.tower.scene.towers.join() };
});
check('the link ?trace=repeat&cut=2-5 still shows that example with floor 2, head 5 removed', cutLink.example === 'repeat' && cutLink.layer === 2 && cutLink.head === 4 && cutLink.rows === '0,1', cutLink);
// The bank example shows two of its three sentences. An old link to a word of the third one must still work.
const errorsBefore = logs.filter((line) => line.startsWith('[pageerror]')).length;
await open('?trace=bank&token=21'); await sleep(2500);
const thirdLink = await ev(() => {
  const tower = neuroscape.lab.tower;
  return { rows: tower.scene.towers.join(), selected: tower.scene.selected, sentence: tower.trace.tokens[tower.scene.selected].sentence };
});
const errorsAfter = logs.filter((line) => line.startsWith('[pageerror]')).length;
check('a link to a word in the third sentence of the bank example still works: that sentence becomes the second row', thirdLink.rows === '0,2' && thirdLink.selected === 21 && thirdLink.sentence === 2 && errorsAfter === errorsBefore, { thirdLink, errorsBefore, errorsAfter });

// The link the README gives for the earlier Space view. Its layer= means the floor; it must not open the concept map.
await open('?view=space&trace=capital&layer=24');
await sleep(2500);
const spaceLink = await ev(() => {
  const lab = neuroscape.lab;
  const activeTab = document.querySelector('#tabs button.active');
  return { tab: activeTab.dataset.mode, kind: lab.kind, example: lab.exampleId, layer: lab.layer };
});
const spaceLinkIsRight = spaceLink.tab === 'llm' && spaceLink.kind === 'space' && spaceLink.example === 'capital' && spaceLink.layer === 24;
check('the link ?view=space&trace=capital&layer=24 opens the Space view of the Lab on floor 24', spaceLinkIsRight, spaceLink);

await open('?trace=capital&story=1'); await sleep(1200);
const linked = await look();
check('?story=1 (and ?play=1) start the full ride', linked.story && linked.story.last === 3 && linked.riding, linked);

console.log(JSON.stringify(results, null, 1));
console.log('fps:', fps, '· ms from page load to the answer floor:', Math.round(arrived.ms));
console.log(logs.slice(0, 20).join('\n') || '(no console errors or warnings)');
await browser.close();

if (Object.values(results).some((r) => r !== 'PASS')) process.exitCode = 1;
