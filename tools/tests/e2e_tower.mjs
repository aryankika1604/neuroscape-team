// Browser test for the LLM Lab's tower view, driven with real mouse, wheel and keyboard
// events in headless Chrome.
//   1. cd pipeline && uv run python llm_server.py          (serves the site on port 8000)
//   2. cd tools/tests && npm install && node e2e_tower.mjs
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
const floorNow = () => ev(() => neuroscape.lab.tower.floor);
// screen position of the sphere of token `i` on floor `l` (spheres are drawn on the whole tower)
const screenOf = (i, l) => ev((i, l) => {
  const v = neuroscape.lab.tower.scene.position(i, l).project(neuroscape.camera);
  return { x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight };
}, i, l);
// Controls that are not needed all the time are in the More menu: open it, then click.
const clickInMore = async (selector) => {
  await page.click('#btn-more');
  await sleep(150);
  await page.click(selector);
};
// The short labels that sit where the thing they explain is: the ones on screen right now.
const readHints = () => ev(() => {
  const hints = [...document.querySelectorAll('#labels div.twr-hint')].filter((e) => e.style.display !== 'none').map((e) => e.textContent);
  const key = document.getElementById('floor-key');
  const scene = neuroscape.lab.tower.scene;
  const selected = scene.selected >= 0 ? neuroscape.lab.trace.tokens[scene.selected].text.trim() : '';
  return { hints, selected, key: key.hidden ? null : key.innerHTML.replace('<br>', ' | ').replace(/<\/?b>/g, ''), degrees: document.body.innerText.includes('°'), legendBox: document.getElementById('twlegend') !== null };
});
// The answer cards as the viewer reads them: one entry per card that is on screen.
const readCards = () => ev(() => {
  const cards = [];
  for (const element of document.querySelectorAll('#cards .answer-card')) {
    if (element.style.display === 'none') continue;
    const box = element.getBoundingClientRect();
    const rows = [];
    for (const row of element.querySelectorAll('.answer-top, .answer-runner')) {
      const bar = row.nextElementSibling.firstElementChild;
      rows.push({ word: row.querySelector('.answer-word').textContent, share: row.querySelector('.answer-share').textContent, bar: parseFloat(bar.style.width) });
    }
    cards.push({
      heading: element.querySelector('.answer-head').textContent,
      final: element.classList.contains('final'),
      none: element.querySelector('.answer-none')?.textContent ?? null,
      rows,
      note: element.querySelector('.answer-note')?.textContent ?? '',
      before: element.querySelector('.answer-before')?.textContent ?? '',
      left: box.left, right: box.right, top: box.top, bottom: box.bottom,
    });
  }
  return cards;
});
// go to a floor without the glide and read the cards there
const cardsAt = async (floor) => {
  await ev((f) => neuroscape.lab.tower.setFloor(f, { animate: false }), floor);
  await sleep(350);
  return readCards();
};
// screen position of the middle of the word tile of token `i` (tiles are drawn close up, on the floor in focus)
const tileAt = (i) => ev((i) => {
  const v = neuroscape.lab.tower.scene.tiles.centreOf(i, neuroscape.camera.position.clone()).project(neuroscape.camera);
  return { x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight };
}, i);

// A plain visit plays the "capital" example by itself; that is tested in e2e_first.mjs.
// A link that names an example opens it and waits for the viewer, which is what this file needs.
await page.goto(`${BASE}/index.html?trace=bank`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'bank', { timeout: 20000 });
await sleep(2800);

// ------------------------------------------------------------ the examples: two buttons, the rest in More
// What the strip and the More menu say about the examples right now.
const readExamples = () => ev(() => {
  const tower = neuroscape.lab.tower;
  const stripButtons = [...document.querySelectorAll('#tw-examples button')];
  const moreButtons = [...document.querySelectorAll('#more-tower [data-example]')];
  const name = document.getElementById('tw-name');
  const question = document.getElementById('question');
  return {
    example: neuroscape.lab.exampleId,
    strip: stripButtons.map((button) => button.textContent).join('|'),
    stripActive: stripButtons.filter((button) => button.classList.contains('active')).map((button) => button.textContent).join('|'),
    more: moreButtons.map((button) => button.textContent).join('|'),
    moreActive: moreButtons.filter((button) => button.classList.contains('active')).map((button) => button.textContent).join('|'),
    name: name ? name.textContent : null,
    dropdown: document.getElementById('tw-example') !== null,
    question: question.hidden ? null : question.textContent,
    rows: tower.scene.towers.join(), compare: tower.compare, limit: tower.sentenceLimit,
    sentences: tower.trace.meta.sentences.length, pose: tower.pose, riding: tower.riding,
  };
});
const bankOpen = await readExamples();
check('the example list is replaced by two buttons: "Guess the next word" and "Same word, two meanings"', !bankOpen.dropdown && bankOpen.strip === 'Guess the next word|Same word, two meanings' && bankOpen.stripActive === 'Same word, two meanings' && bankOpen.name === null, bankOpen);
check('the other four examples are in the More menu, with plain names', bankOpen.more === 'Same start, different last word|Continuing a pattern|Spring: a season or a coil?|“is” or “are”?' && bankOpen.moreActive === '', bankOpen);
check('"Same word, two meanings" opens as two rows, the river sentence and one money sentence, with its own question; the trace file still has all three', bankOpen.rows === '0,1' && bankOpen.compare && bankOpen.limit === 2 && bankOpen.sentences === 3
  && bankOpen.question === 'How alike is “bank” in these two sentences?' && !bankOpen.riding, bankOpen);
// The next checks are about one sentence on its own, so the second row is put away first.
await ev(() => neuroscape.lab.tower.setCompare(false)); await sleep(1800);

// The site must work as a plain static site. With the local model server (llm_server.py) every check runs;
// against a static server (python3 -m http.server) the checks that need the model are replaced by checks
// that the page says so.
const hasServer = await ev(() => !!neuroscape.lab.server);
console.log(hasServer ? 'local model server found: running every check' : 'no model server: running the static-site checks');

// ------------------------------------------------------------ the page opens on the Lab, with little text
const open = await ev(() => {
  const shown = (id) => { const e = document.getElementById(id); return !e.hidden && getComputedStyle(e).display !== 'none'; };
  return { tab: document.querySelector('#tabs .active').textContent, tabs: [...document.querySelectorAll('#tabs button')].map((b) => b.textContent).join(), lab: neuroscape.lab.active,
    search: shown('search'), words: shown('words'), chip: shown('model-chip'), reset: shown('btn-reset'), side: shown('labside'), lens: shown('lenstable'), panel: shown('panel'), hint: shown('hint'),
    paragraphs: document.querySelectorAll('#context p, #ruler p, #panel p, #topbar p').length, universe: neuroscape.cloud.mesh.visible,
    strip: [...document.querySelector('#context .row.tower').children].map((e) => e.id).join(),
    inMore: [...document.querySelectorAll('#more-tower button[id], #more-tower select')].map((e) => e.id).join(), moreShown: !document.getElementById('more').hidden,
    rulerKey: document.querySelector('#ruler .key')?.textContent };
});
const openHints = await readHints();
check('the page opens on the LLM Lab; "Related words" is the second tab', open.tab === 'LLM Lab' && open.tabs === 'LLM Lab,Related words' && open.lab && !open.universe, open);
check('no side panels and no paragraphs in the main view; the controls of the Related words tab are hidden', !open.side && !open.lens && !open.panel && !open.search && !open.words && !open.chip && !open.reset && !open.hint && open.paragraphs === 0, open);
check('visible controls: the example, floor down and up, Play. Nothing else', open.strip === 'tw-examples,tw-down,tw-floor,tw-up,tw-play', open.strip);
check('Whole tower, Compare, the attention head and removing a head are in the More menu, which is closed', open.inMore === 'tw-whole,tw-compare,tw-head,tw-cut' && !open.moreShown, open);
check('there is no legend box; things are labelled where they are, in plain words, without degrees', !openHints.legendBox && openHints.key === 'Brighter ball, thicker line = the word changed more on that floor' && !openHints.degrees && open.rulerKey === '● top guess changes', { openHints, rulerKey: open.rulerKey });

// ------------------------------------------------------------ structure
const st = await ev(() => {
  const lab = neuroscape.lab, t = lab.tower, sc = t.scene, tr = lab.trace, s = tr.sentence(0), T = s.tokens.length;
  const P = (i, l) => sc.position(i, l);
  let dyBad = 0, zBad = 0, xBad = 0;
  for (let i = 0; i < T; i++) for (let l = 1; l <= tr.L; l++) {
    const a = P(i, l), b = P(i, l - 1);
    if (Math.abs(a.y - b.y - 7) > 1e-6) dyBad++;
    if (a.z !== P(0, 0).z) zBad++;
    if (a.x !== b.x) xBad++;
  }
  const gap = (p) => sc.tokX[p + 1] - sc.tokX[p] - (sc.tokW[p] + sc.tokW[p + 1]) / 2;
  const b = sc.bounds(), cam = neuroscape.camera;
  const corners = [[b.min.x, b.min.y], [b.max.x, b.max.y], [b.min.x, b.max.y], [b.max.x, b.min.y]].map(([x, y]) => {
    const v = cam.position.clone().set(x, y, 0).project(cam); return [(v.x * 0.5 + 0.5) * innerWidth, (-v.y * 0.5 + 0.5) * innerHeight];
  });
  return {
    kind: lab.kind, visible: sc.group.visible, spaceHidden: !lab.scene.group.visible && document.getElementById('labside').hidden,
    floors: sc.floors.count, spheres: sc.spheres.count, columns: sc.columns.count, T, L: tr.L, picks: sc.space.count,
    dyBad, zBad, xBad, increasing: Array.from({ length: T - 1 }, (_, p) => sc.tokX[p + 1] > sc.tokX[p]).every(Boolean),
    tokens: s.tokens, pieceGap: gap(1), wordGap: gap(2), selected: tr.tokens[sc.selected].text, pose: t.pose,
    onScreen: corners.every(([x, y]) => x > 50 && x < innerWidth - 10 && y > 55 && y < innerHeight - document.getElementById('dock').offsetHeight), corners,
  };
});
check('the lab opens on the tower, not the space view', st.kind === 'tower' && st.visible && st.spaceHidden && st.pose === 'overview', st);
check('29 floors, one sphere per token per floor, one column between floors', st.L === 28 && st.floors === 29 && st.spheres === st.T * 29 && st.columns === st.T * 28 && st.picks === st.spheres, st);
check('position is structural: y = floor, x = place in the sentence, z = sentence', st.dyBad === 0 && st.zBad === 0 && st.xBad === 0 && st.increasing, st);
check('pieces of one word sit together (fish|erman), separate words do not', st.tokens[1] === ' fish' && st.tokens[2] === 'erman' && Math.abs(st.pieceGap) < 1e-5 && st.wordGap > 2, st);
check('overview shows the whole tower clear of the controls', st.onScreen, st.corners);
check('default selection is the last token', st.selected === ' bank', st.selected);
const wholeLook = await ev(() => { const sc = neuroscape.lab.tower.scene; return { focus: sc.floorMaterial.uniforms.uFocus.value, spheres: sc.spheres.visible, columns: sc.columns.mesh.visible, tiles: sc.tiles.group.visible, everyFloor: sc.slab === Infinity }; });
check('whole tower: every floor is drawn in full, with its spheres and the columns between them', wholeLook.focus < 0.05 && wholeLook.spheres && wholeLook.columns && !wholeLook.tiles && wholeLook.everyFloor, wholeLook);
await page.screenshot({ path: `${shots}e2e-tower-overview.png` });

// ---- the sentence along the bottom
const words = await ev(() => {
  const els = [...document.querySelectorAll('#labels div.twr-word')].filter((e) => e.style.display !== 'none' && !e.classList.contains('here'));
  const xs = els.map((e) => e.getBoundingClientRect().x);
  return { text: els.map((e) => e.textContent), xs, sel: els.filter((e) => e.classList.contains('sel')).map((e) => e.textContent) };
});
check('the sentence is written along the bottom with the real tokens, in reading order',
  words.text.join(' ') === 'The fish erman sat on the river bank' && words.xs.every((x, k) => k === 0 || x > words.xs[k - 1]) && words.sel.join() === 'bank', words);

// ------------------------------------------------------------ picking: (token, layer)
// from the overview, where neighbouring floors are only a few pixels apart
const far = await screenOf(3, 20);
await page.mouse.move(far.x, far.y); await sleep(250);
const hov = await ev(() => neuroscape.lab.tower.scene.hovered);
await page.mouse.click(far.x, far.y); await sleep(1700);
const picked1 = await ev(() => ({ sel: neuroscape.lab.tower.scene.selected, floor: neuroscape.lab.tower.floor, pose: neuroscape.lab.tower.pose }));
check('picking from the overview returns the right (token, layer)', hov && hov.token === 3 && hov.layer === 20 && picked1.sel === 3 && picked1.floor === 20 && picked1.pose === 'floor', { hov, picked1 });
// and close up, where the floor in focus shows word tiles instead of spheres
const tiles = await ev(() => { const sc = neuroscape.lab.tower.scene, tr = neuroscape.lab.trace;
  return { on: sc.tilesOn, tiles: sc.tiles.group.visible, spheres: sc.spheres.visible, columns: sc.columns.mesh.visible, count: sc.tiles.mesh.count, T: tr.sentence(0).tokens.length,
    text: sc.tiles.words.map((w) => w.text).join(' '), y: sc.tiles.group.position.y, label: document.getElementById('scene').getAttribute('aria-label'),
    focus: sc.floorMaterial.uniforms.uFocus.value, slab: sc.slab, oldLabels: document.querySelectorAll('#labels .twr-guess').length }; });
check('close up, only the current floor is drawn in full: the other floors are faint outlines, and no floor has a guess label', tiles.focus > 0.95 && tiles.slab === 0 && tiles.oldLabels === 0, tiles);
check('close up: one word tile per token on the floor in focus, and no spheres', tiles.on && tiles.tiles && !tiles.spheres && !tiles.columns && tiles.count === tiles.T && tiles.text === 'The fish erman sat on the river bank' && Math.abs(tiles.y - 20 * 7) < 0.05 && tiles.label.endsWith('The fisherman sat on the river bank'), tiles);
const near = await tileAt(5);
await page.mouse.move(near.x, near.y); await sleep(250);
const hovTile = await ev(() => neuroscape.lab.tower.scene.hovered);
await page.mouse.click(near.x, near.y); await sleep(900);
const picked2 = await ev(() => { const sc = neuroscape.lab.tower.scene; return { sel: sc.selected, floor: neuroscape.lab.tower.floor, marks: Array.from(sc.tiles.markAttribute.array) }; });
check('picking a word tile returns the right (token, layer); the selected tile gets a frame', hovTile && hovTile.token === 5 && hovTile.layer === 20 && picked2.sel === 5 && picked2.floor === 20 && picked2.marks.join('') === '00000200', { hovTile, picked2 });
// the corners of a wide tile can be picked too, and the gap between two tiles cannot
const edges = await ev(() => { const t = neuroscape.lab.tower, sc = t.scene, cam = neuroscape.camera, word = sc.tiles.words[2];     // "erman"
  const at = (dx, dy) => { const v = sc.tiles.centreOf(2, cam.position.clone()); v.x += dx; v.y += dy; v.project(cam); return t.pick((v.x * 0.5 + 0.5) * innerWidth, (-v.y * 0.5 + 0.5) * innerHeight); };
  const half = (word.width - 0.3) / 2;
  return { inside: at(half - 0.2, 1.2), below: at(-half + 0.2, -1.2), gap: at(-word.width / 2, 0), above: at(0, 2.0) }; });
check('a tile is picked anywhere on its face, not only near its middle', edges.inside?.token === 2 && edges.below?.token === 2 && edges.gap === null && edges.above?.token === undefined, edges);
const miss = await ev(() => neuroscape.lab.tower.pick(innerWidth - 40, 200));
check('picking empty space returns nothing', miss === null, miss);

// ------------------------------------------------------------ ruler
const ruler = await ev(() => ({ n: document.querySelectorAll('#ruler [data-f]').length, now: document.querySelector('#ruler .now')?.dataset.f, top: document.querySelector('#ruler [data-f]').dataset.f }));
check('ruler: floors 0 to 28 with the current one marked', ruler.n === 29 && ruler.now === '20' && ruler.top === '28', ruler);
await page.click('#ruler [data-f="7"]');
const mid = []; for (let k = 0; k < 6; k++) { await sleep(60); mid.push(await ev(() => neuroscape.lab.tower.scene.floor)); }
await sleep(1600);
const afterRuler = await ev(() => ({ floor: neuroscape.lab.tower.floor, shown: neuroscape.lab.tower.scene.floor, now: document.querySelector('#ruler .now')?.dataset.f, text: document.getElementById('tw-floor').textContent,
  camY: neuroscape.rig.controls.target.y, cam: neuroscape.lab.tower.camFloor }));
check('clicking the ruler travels to that floor with easing (not a jump)', afterRuler.floor === 7 && Math.abs(afterRuler.shown - 7) < 0.01 && afterRuler.now === '7' && afterRuler.text === 'Floor 7 of 28'
  && mid.some((f) => f > 7.2 && f < 19.8) && Math.abs(afterRuler.cam - 7) < 0.01, { afterRuler, mid });

// ------------------------------------------------------------ keys
await page.focus('#scene');
const y0 = await ev(() => [neuroscape.camera.position.y, neuroscape.rig.controls.target.y]);
await page.keyboard.press('ArrowUp'); await sleep(900);
const y1 = await ev(() => [neuroscape.camera.position.y, neuroscape.rig.controls.target.y]);
check('arrow up moves one floor; camera and orbit centre rise by one floor height', await floorNow() === 8 && Math.abs(y1[0] - y0[0] - 7) < 0.05 && Math.abs(y1[1] - y0[1] - 7) < 0.05, { y0, y1 });
await page.keyboard.press('ArrowDown'); await page.keyboard.press('ArrowDown'); await sleep(900);
check('arrow down moves down', await floorNow() === 6);
await page.keyboard.press('ArrowLeft'); await sleep(100);
check('arrow left selects the previous token', await ev(() => neuroscape.lab.tower.scene.selected === 4));

// ------------------------------------------------------------ wheel
await page.mouse.move(760, 330);
for (let k = 0; k < 14; k++) { await page.mouse.wheel({ deltaY: -7 }); await sleep(16); }      // one trackpad swipe, with inertia
await sleep(700);
const swipe = await floorNow();
await page.mouse.wheel({ deltaY: -120 }); await sleep(120); await page.mouse.wheel({ deltaY: -120 }); await sleep(700);   // two mouse-wheel notches
const notches = await floorNow();
await page.mouse.wheel({ deltaY: 120 }); await sleep(700);
check('scroll: one trackpad swipe = one floor, one wheel notch = one floor', swipe === 7 && notches === 9 && await floorNow() === 8, { swipe, notches });
const d0 = await ev(() => neuroscape.camera.position.distanceTo(neuroscape.rig.controls.target));
await page.keyboard.down('Control'); await page.mouse.wheel({ deltaY: 240 }); await page.keyboard.up('Control'); await sleep(700);
const d1 = await ev(() => neuroscape.camera.position.distanceTo(neuroscape.rig.controls.target));
check('Ctrl + scroll zooms instead of changing floor', await floorNow() === 8 && Math.abs(d1 - d0) > 2, { d0, d1 });

// ------------------------------------------------------------ orbit
const az = () => ev(() => { const c = neuroscape.camera.position, t = neuroscape.rig.controls.target; return Math.atan2(c.x - t.x, c.z - t.z); });
const a0 = await az();
await page.mouse.move(980, 300); await page.mouse.down(); await page.mouse.move(1100, 300, { steps: 8 }); await page.mouse.up(); await sleep(600);
const a1 = await az();
await page.keyboard.press('ArrowUp'); await sleep(900);
const a2 = await az();
check('drag still orbits, and the chosen angle is kept when changing floor', Math.abs(a1 - a0) > 0.1 && Math.abs(a2 - a1) < 0.02 && await floorNow() === 9, { a0, a1, a2 });
await page.screenshot({ path: `${shots}e2e-tower-floor.png` });

// ------------------------------------------------------------ whole tower  (Play: see "story" and "remove a head" below)
await clickInMore('#tw-whole'); await sleep(1700);
check('"Whole tower" returns to the overview', await ev(() => neuroscape.lab.tower.pose === 'overview'));
await ev(() => neuroscape.lab.tower.setFloor(28, { animate: false })); await sleep(900);

// ------------------------------------------------------------ real encodings
await clickInMore('#tw-whole'); await sleep(1500);
const glowBefore = await ev(() => Array.from(neuroscape.lab.tower.scene.sphereGlow.slice(0, neuroscape.lab.tower.scene.spheres.count)));
await ev(() => neuroscape.lab.tower.setFloor(9, { animate: false })); await sleep(700);
const enc = await ev(() => {
  const t = neuroscape.lab.tower, sc = t.scene, tr = t.trace, T = tr.sentence(0).tokens.length, L = tr.L;
  // glow and column: token p of the first tower on floor l is sphere p * (L + 1) + l and column p * L + (l - 1)
  let glowErr = 0, colErr = 0, glow0 = 0, radii = [];
  const vpt = sc.columns.vertsPerTube, P = sc.columns.position, v = sc.position(0, 0).clone();
  for (let p = 0; p < T; p++) for (let l = 0; l <= L; l++) {
    const share = l === 0 ? 0 : Math.min(1, tr.turn(l, p) / tr.turnScale);
    glowErr = Math.max(glowErr, Math.abs(sc.sphereGlow[p * (L + 1) + l] - share));
    if (l === 0) { glow0 += sc.sphereGlow[p * (L + 1)]; continue; }
    const n = p * L + (l - 1), below = sc.position(p, l - 1);
    const r = v.set(P[n * vpt * 3], P[n * vpt * 3 + 1], P[n * vpt * 3 + 2]).distanceTo(below);     // first vertex of the tube's first ring
    colErr = Math.max(colErr, Math.abs(r - (0.06 + 0.3 * share)));
    if (p === 3) radii.push([+tr.turn(l, p).toFixed(1), +r.toFixed(3)]);
  }
  radii.sort((a, b) => a[0] - b[0]);
  const sel = sc.selected;
  return { glowErr, colErr, glow0, monotone: radii.every((r, k) => k === 0 || r[1] >= radii[k - 1][1] - 1e-6), thin: radii[0], thick: radii[radii.length - 1],
    ring: !sc.selRing.visible && sc.tiles.markAttribute.array[sc.tiles.indexOf(sel)] === 2,
    // word tiles on floor 9: brightness and lift are the same change value, on the same scale
    tileErr: Math.max(...sc.tiles.words.map((w, n) => Math.abs(sc.tiles.shares[n] - Math.min(1, tr.turn(9, w.token) / tr.turnScale)))),
    shareErr: Math.max(...sc.tiles.words.map((w, n) => Math.abs(sc.tiles.shareAttribute.array[n] - sc.tiles.shares[n]))),
    liftErr: Math.max(...sc.tiles.words.map((w, n) => { const m = neuroscape.camera.matrix.clone(); sc.tiles.mesh.getMatrixAt(n, m); return Math.abs(m.elements[13] - (0.15 + 1.6 * sc.tiles.shares[n] + 1.4)); })),
    xErr: Math.max(...sc.tiles.words.map((w, n) => { const m = neuroscape.camera.matrix.clone(); sc.tiles.mesh.getMatrixAt(n, m); return Math.abs(m.elements[12] - sc.position(w.token, 9).x) + Math.abs(m.elements[14] - sc.position(w.token, 9).z); })),
    scale: tr.turnScale, later: tr.meta.change.laterMaxDeg, shares: Array.from(sc.tiles.shares).map((x) => +x.toFixed(2)) };
});
const floor1 = await ev(() => { const t = neuroscape.lab.tower; t.setFloor(1, { animate: false }); return new Promise((res) => setTimeout(() => { const out = Array.from(t.scene.tiles.shares); t.setFloor(9, { animate: false }); setTimeout(() => res(out), 500); }, 500)); });
check('word tiles: brightness and lift = the same change value; where a tile stands is still only word order', enc.tileErr < 1e-6 && enc.shareErr < 1e-6 && enc.liftErr < 1e-5 && enc.xErr < 1e-5 && enc.shares.some((x) => x > 0.05 && x < 0.95), enc);
check('the scale comes from floors 2 to 28, and floor 1 is drawn at full', enc.scale === enc.later && enc.scale > 30 && enc.scale < 70 && floor1.length === 8 && floor1.every((x) => x === 1), { scale: enc.scale, floor1 });
check('glow of every sphere = how far the token turned, on the one scale', enc.glowErr < 1e-6 && enc.glow0 === 0, enc);
check('column thickness = the same change (thin when still, thick when it turned)', enc.colErr < 1e-4 && enc.monotone && enc.thick[1] > enc.thin[1] * 2, enc);
// attention on floor 9: amber tiles, exact percentages, thin lines, and the note about the first word
const readAttention = () => ev(() => {
  const t = neuroscape.lab.tower, sc = t.scene, tr = t.trace;
  const selected = sc.selected;
  const row = tr.attentionRow(selected, 9, -1);
  const firstToken = row[0].i;
  // what should be shown, worked out here from the trace alone
  let strongest = 0;
  for (const entry of row) {
    if (entry.i !== firstToken && entry.w > strongest) strongest = entry.w;
  }
  const wanted = row.filter((entry) => entry.i !== firstToken && entry.w >= 0.02);
  let amberError = 0;
  const amber = [];
  for (const word of sc.tiles.words) {
    let want = 0;
    const entry = wanted.find((r) => r.i === word.token);
    if (entry) want = entry.w / strongest;
    const drawn = sc.tiles.amberAttribute.array[sc.tiles.indexOf(word.token)];
    if (word.token !== firstToken) amberError = Math.max(amberError, Math.abs(drawn - want));
    amber.push(+drawn.toFixed(2));
  }
  // every line starts on the tile looked at and ends on the selected tile, and all are equally thin
  const perTube = sc.lines.vertsPerTube, positions = sc.lines.position, corner = neuroscape.camera.position.clone();
  let endError = 0;
  const radii = [];
  sc.lineList.forEach((line, k) => {
    const start = corner.clone().fromArray(line.points, 0), end = corner.clone().fromArray(line.points, line.points.length - 3);
    endError = Math.max(endError, sc.anchor(line.from, 9).distanceTo(start), sc.anchor(selected, 9).distanceTo(end));
    radii.push(+corner.clone().fromArray(positions, k * perTube * 3).distanceTo(start).toFixed(4));
  });
  const labels = [...document.querySelectorAll('#labels div.twr-share')].filter((e) => e.style.display !== 'none').map((e) => e.textContent);
  const note = document.getElementById('first-note');
  return {
    amberError, amber, lit: sc.attention.list.length, wanted: wanted.length,
    labels: labels.sort().join(), wantLabels: wanted.map((e) => `${Math.round(e.w * 100)}%`).sort().join(),
    lines: sc.lines.count, wantLines: wanted.filter((e) => e.i !== selected).length, endError, radii,
    firstAmber: sc.tiles.amberAttribute.array[sc.tiles.indexOf(firstToken)], firstShare: row[0].w, strongest,
    note: note.hidden ? null : note.querySelector('span').textContent, heads: note.querySelector('small')?.textContent, pressed: note.getAttribute('aria-pressed'),
    rowSum: row.reduce((sum, r) => sum + r.w, 0), speed: sc.lines.material.uniforms.uSpeed.value,
  };
});
const attention = await readAttention();
check('attention: the tiles the selected word looks at turn amber, relative to the strongest word other than the first', attention.amberError < 1e-6 && attention.lit === attention.wanted && attention.lit >= 2 && Math.max(...attention.amber) === 1 && Math.abs(attention.rowSum - 1) < 0.03, attention);
check('the exact percentage is printed in front of each lit tile, never rescaled', attention.labels === attention.wantLabels && attention.labels.length > 0, attention);
check('one thin, steady line joins each lit tile to the selected word; all lines are equally thin', attention.lines === attention.wantLines && attention.endError < 1e-4 && new Set(attention.radii).size === 1 && attention.radii[0] < 0.15 && attention.speed === 0, attention);
check('the first word is not lit; a note gives its exact share', attention.firstAmber === 0 && attention.firstShare > attention.strongest && attention.note === `${Math.round(attention.firstShare * 100)}% resting on the first word` && attention.heads === 'average of 16 heads' && attention.pressed === 'false', attention);
await page.click('#first-note'); await sleep(300);
const firstOn = await readAttention();
check('clicking the note lights the first word too, at full, with its own line; the percentages stay as they were', firstOn.firstAmber === 1 && firstOn.lines === attention.lines + 1 && firstOn.pressed === 'true' && firstOn.labels === attention.labels && firstOn.note === attention.note && firstOn.amberError < 1e-6, firstOn);
await page.click('#first-note'); await sleep(300);
const firstOff = await readAttention();
check('clicking it again turns that off', firstOff.firstAmber === 0 && firstOff.lines === attention.lines && firstOff.pressed === 'false', firstOff);
const closeHints = await readHints();
check('close up, the labels say what amber and brightness mean, in plain words and without degrees', closeHints.key === `Brighter, higher tile = the word changed more on this floor | Amber = the words “${closeHints.selected}” looks at` && closeHints.selected.length > 0 && !closeHints.degrees, closeHints);
const glowAfter = await ev(() => { const t = neuroscape.lab.tower; t.select(2); return { glow: Array.from(t.scene.sphereGlow.slice(0, t.scene.spheres.count)), shares: Array.from(t.scene.tiles.shareAttribute.array) }; });
check('selecting a token changes no brightness: selection is a frame on a tile and a ring on a sphere', enc.ring && glowBefore.length === glowAfter.glow.length && glowBefore.every((g, k) => g === glowAfter.glow[k]) && glowAfter.shares.every((x, n) => Math.abs(x - enc.shares[n]) < 0.006));

// floor 0 has no attention, and says so
await ev(() => { neuroscape.lab.tower.select(neuroscape.lab.trace.lastOf(0)); neuroscape.lab.tower.setFloor(0); }); await sleep(1100);
const zero = await ev(() => { const sc = neuroscape.lab.tower.scene;
  return { lines: sc.lines.count, amber: Math.max(...sc.tiles.amberAttribute.array), note: document.getElementById('first-note').hidden, labels: [...document.querySelectorAll('#labels div.twr-share')].filter((e) => e.style.display !== 'none').length,
    hints: [...document.querySelectorAll('#labels div.twr-hint')].filter((e) => e.style.display !== 'none').length, card: document.querySelector('#cards .answer-note')?.textContent }; });
check('floor 0: no attention is shown, and the card says what floor 0 is', zero.lines === 0 && zero.amber === 0 && zero.note && zero.labels === 0 && zero.hints === 0 && zero.card === 'Floor 0 is the sentence as it was typed', zero);

// one head instead of the average: floor 4, head 11 of the repeat example
await ev(() => neuroscape.lab.loadExample('repeat')); await sleep(900);
await ev(() => neuroscape.lab.tower.setFloor(4, { animate: false })); await sleep(500);
await page.select('#tw-head', '10'); await sleep(300);
const head = await ev(() => { const sc = neuroscape.lab.tower.scene, tr = neuroscape.lab.trace, top = sc.lineList.slice().sort((x, y) => y.share - x.share)[0];
  return { head: sc.head, from: tr.tokens[top.from].text, pos: tr.tokens[top.from].pos, w: top.share, to: tr.tokens[top.to].text, legend: document.querySelector('#first-note small').textContent }; });
check('one head can be picked: floor 4 head 11 looks from the last "blue" back to "green"', head.head === 10 && head.from === ' green' && head.pos === 6 && head.w > 0.65 && head.to === ' blue' && head.legend.includes('head 11'), head);
await page.focus('#scene'); await page.keyboard.press('['); await sleep(150);
check('[ and ] step through the heads', await ev(() => neuroscape.lab.tower.scene.head === 9 && document.getElementById('tw-head').value === '9'));
await page.screenshot({ path: `${shots}e2e-tower-attention.png` });

// the answer card at the end of the sentence
await ev(() => neuroscape.lab.loadExample('capital')); await sleep(900);
// what the card should say on every floor, straight from the trace
const cardTruth = await ev(() => {
  const tr = neuroscape.lab.trace, last = tr.lastOf(0);
  const floors = [];
  for (let layer = 0; layer <= tr.L; layer++) {
    floors.push(tr.lens(layer, last).slice(0, 3).map((c) => ({ text: c.text, percent: `${Math.round(c.p * 100)}%`, p: c.p })));
  }
  const changes = [];
  for (let layer = 2; layer <= tr.L; layer++) {
    if (floors[layer][0].text !== floors[layer - 1][0].text) changes.push(layer);
  }
  return { floors, changes };
});
const card24 = (await cardsAt(24))[0];
const lastTile = await ev(() => { const sc = neuroscape.lab.tower.scene, cam = neuroscape.camera;
  const v = sc.tiles.centreOf(4, cam.position.clone()).project(cam);
  return { x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight, dockTop: innerHeight - document.getElementById('dock').offsetHeight }; });
check('one card at the end of the sentence, level with the words: top guess, probability, two runner-ups', card24.heading === 'Guess on this floor' && !card24.final && card24.rows.length === 3
  && card24.rows[0].word === 'Tokyo' && card24.rows[0].share === '70%' && card24.left > lastTile.x && card24.left < lastTile.x + 140 && card24.top < lastTile.y && card24.bottom > lastTile.y && card24.bottom < lastTile.dockTop, { card24, lastTile });
let barError = 0;
for (let n = 0; n < card24.rows.length; n++) {
  barError = Math.max(barError, Math.abs(card24.rows[n].bar - cardTruth.floors[24][n].p * 100));
  if (card24.rows[n].share !== cardTruth.floors[24][n].percent) barError = 99;
}
check('every bar on the card is the exact probability on one 0-100% scale', barError < 0.06, { barError, rows: card24.rows });
check('below the top floor the card says it is not the real answer', card24.note === 'Only the top floor is the model’s real answer', card24.note);
const card0 = (await cardsAt(0))[0];
check('floor 0: "No guess yet"', card0.none === 'No guess yet' && card0.rows.length === 0 && card0.note === 'Floor 0 is the sentence as it was typed', card0);
const card19 = (await cardsAt(19))[0];
const card12 = (await cardsAt(12))[0];
check('a blank guess is written "____ (a blank)" and a bare space "(a space)", with their real probabilities', /^_+ \(a blank\)$/.test(card19.rows[0].word) && card19.rows[0].share === cardTruth.floors[19][0].percent
  && cardTruth.floors[12][0].text.trim() === '' && card12.rows[0].word === '(a space)' && card12.rows[0].share === cardTruth.floors[12][0].percent, { card19: card19.rows, card12: card12.rows });
const card28 = (await cardsAt(28))[0];
check('the top floor is the real answer, set apart: Tokyo 47%', card28.heading === 'The model’s answer' && card28.final && card28.rows[0].word === 'Tokyo' && card28.rows[0].share === '47%' && card28.note === '', card28);
const rulerMarks = await ev(() => [...document.querySelectorAll('#ruler button.turn')].map((b) => +b.dataset.f).sort((x, y) => x - y));
check('the floor ruler marks where the top guess changes (the last mark is the answer floor)', rulerMarks.join() === cardTruth.changes.join() && rulerMarks[rulerMarks.length - 1] === 24, { rulerMarks, changes: cardTruth.changes });
await ev(() => neuroscape.lab.tower.overview()); await sleep(1700);
const cardWhole = await readCards();
check('whole tower: still one card, kept clear of the controls', cardWhole.length === 1 && cardWhole[0].bottom < lastTile.dockTop && cardWhole[0].top > 50, cardWhole);
await page.screenshot({ path: `${shots}e2e-tower-guesses.png` });

// the drawer
await ev(() => neuroscape.lab.loadExample('bank')); await sleep(900);
check('no drawer until a token is clicked', await ev(() => document.getElementById('panel').hidden));
await ev(() => neuroscape.lab.tower.setFloor(9, { animate: false })); await sleep(700);
const bankAt = await tileAt(7);
await page.mouse.click(bankAt.x, bankAt.y); await sleep(400);
const drawer = await ev(() => { const p = document.getElementById('panel'), tr = neuroscape.lab.trace;
  return { open: !p.hidden, title: p.querySelector('h2')?.textContent, where: p.querySelector('.cat')?.textContent, heads: [...p.querySelectorAll('h3')].map((h) => h.textContent),
    guesses: p.querySelectorAll('.nb.static:not(.change)').length, changeBar: p.querySelector('.nb.change .bar')?.style.width, changeWant: `${Math.max(2, Math.min(100, tr.changeShare(9, 7) * 100)).toFixed(0)}%`, looks: p.querySelectorAll('.nb[data-i]').length, twins: [...p.querySelectorAll('.twin .s')].map((e) => e.textContent),
    expect: [tr.cos(9, 7, 14).toFixed(2)], paragraphs: p.querySelectorAll('p').length, notes: [...p.querySelectorAll('.note')].map((n) => n.textContent),
    text: p.innerText }; });
check('clicking a token opens a drawer: how much it changed (a bar, no degrees), 5 guesses, top attention sources, the same word in the other row (the third sentence is not offered)', drawer.open && drawer.title === 'bank' && drawer.where.includes('floor 9') && !drawer.text.includes('°') && drawer.changeBar === drawer.changeWant
  && drawer.guesses === 5 && drawer.looks >= 2 && drawer.looks <= 4 && drawer.twins.join() === drawer.expect.join() && drawer.heads.join('|').includes('average of 16 heads'), drawer);
check('the drawer has no paragraphs, only one-line notes', drawer.paragraphs === 0 && drawer.notes.join('|') === 'Rough on early floors|Where it looks, not why', drawer.notes);
await page.screenshot({ path: `${shots}e2e-tower-drawer.png` });
await page.keyboard.press('Escape'); await sleep(200);
check('Esc closes the drawer and keeps the selection', await ev(() => document.getElementById('panel').hidden && neuroscape.lab.tower.scene.selected === 7));
const noTwin = await tileAt(3);
await page.mouse.click(noTwin.x, noTwin.y); await sleep(300);
check('a word that is in no other sentence gets no "same word" section', await ev(() => !document.getElementById('panel').hidden && document.querySelectorAll('#panel .twin').length === 0 && document.querySelector('#panel h2').textContent === 'sat'));
await page.keyboard.press('Escape');

// ------------------------------------------------------------ compare: two sentences as two rows
const readCompare = () => ev(() => { const t = neuroscape.lab.tower; return { compare: t.compare, towers: t.scene.towers, bridges: t.scene.bridgeList.length, btn: document.getElementById('tw-compare').className }; });
const on = await readCompare();
check('this example starts with compare on: two rows, and the button in More is lit', on.compare && on.towers.join() === '0,1' && on.btn.includes('active'), on);
await clickInMore('#tw-compare'); await sleep(1500);
const off = await readCompare();
check('Compare in the More menu puts the second row away: one row, no bridges', !off.compare && off.towers.join() === '0' && off.bridges === 0 && !off.btn.includes('active'), off);
await ev(() => neuroscape.lab.tower.select(neuroscape.lab.trace.lastOf(0)));     // "bank": a word both sentences share
await clickInMore('#tw-whole'); await sleep(1400);
await clickInMore('#tw-compare'); await sleep(1900);
const rows = await ev(() => {
  const t = neuroscape.lab.tower, sc = t.scene, tr = t.trace, L = tr.L, cam = neuroscape.camera;
  // every word of a sentence stands in the row of that sentence
  let outOfRow = 0, shownTokens = 0;
  for (const token of tr.tokens) {
    if (!sc.shown(token.index)) continue;
    shownTokens++;
    if (sc.position(token.index, 0).z !== sc.towerZ[token.sentence]) outOfRow++;
  }
  // the whole picture is on screen
  const box = sc.bounds();
  let onScreen = true;
  for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
    const v = cam.position.clone().set(x, y, z).project(cam);
    const px = (v.x * 0.5 + 0.5) * innerWidth, py = (-v.y * 0.5 + 0.5) * innerHeight;
    if (px < 40 || px > innerWidth - 40 || py < 55 || py > innerHeight - document.getElementById('dock').offsetHeight) onScreen = false;
  }
  // the bridges on the whole tower: one per floor, between the two "bank" tokens
  const bridges = sc.bridgeList.slice().sort((x, y) => x.layer - y.layer);
  let cosError = 0;
  for (const bridge of bridges) cosError = Math.max(cosError, Math.abs(bridge.cos - tr.cos(bridge.layer, bridge.a, bridge.b)));
  // radius of tube n, read back from the generated geometry
  const perTube = sc.bridges.vertsPerTube, positions = sc.bridges.position, corner = cam.position.clone();
  let radiusError = 0;
  sc.bridgeList.forEach((bridge, n) => {
    const radius = corner.set(positions[n * perTube * 3], positions[n * perTube * 3 + 1], positions[n * perTube * 3 + 2]).distanceTo(sc.position(bridge.a, bridge.layer));
    radiusError = Math.max(radiusError, Math.abs(radius - 0.5 * bridge.cos));
  });
  const values = bridges.map((bridge) => bridge.cos);
  const lowest = values.indexOf(Math.min(...values));
  return {
    compare: t.compare, towers: sc.towers.join(), frontZ: sc.towerZ[0], backZ: sc.towerZ[1], outOfRow, shownTokens, spheres: sc.spheres.count, floors: sc.floors.count, onScreen,
    bridgesPerFloor: bridges.length / (L + 1), bridged: [...new Set(bridges.flatMap((bridge) => [tr.tokens[bridge.a].text, tr.tokens[bridge.b].text]))].join(), cosError, radiusError,
    lowest, atFloor0: +values[0].toFixed(2), atLowest: +values[lowest].toFixed(2), atTop: +values[L].toFixed(2),
    colours: [sc.colorOf(0), sc.colorOf(1)], cards: document.querySelectorAll('#cards .answer-card').length,
    words: [...document.querySelectorAll('#labels div.twr-word')].filter((e) => e.style.display !== 'none').length,
  };
});
check('compare: two sentences as two rows, the first in front; they never share space', rows.compare && rows.towers === '0,1' && rows.frontZ - rows.backZ > 9 + 2 && rows.outOfRow === 0 && rows.spheres === rows.shownTokens * 29 && rows.floors === 58 && rows.onScreen, rows);
check('each row has its own colour (neither is amber), its own sentence and its own answer card', rows.colours[0] !== rows.colours[1] && !rows.colours.includes('#ffb879') && rows.words === rows.shownTokens && rows.cards === 2, rows);
check('on the whole tower, a bridge joins the same word on every floor; thickness and brightness = cosine in 1,024-d', rows.bridgesPerFloor === 1 && rows.bridged === ' bank' && rows.cosError < 1e-9 && rows.radiusError < 1e-4, rows);
check('bank: the two are the same at floor 0, least alike at floor 9 and closer again at the top', rows.atFloor0 > 0.99 && rows.lowest === 9 && rows.atLowest < 0.56 && rows.atTop > rows.atLowest + 0.2 && rows.atTop < 0.9, rows);
await page.screenshot({ path: `${shots}e2e-tower-compare.png` });
const fpsCompare = await ev(() => new Promise((res) => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 > 1500) res(n / 1.5); else requestAnimationFrame(f); }; requestAnimationFrame(f); }));
check('60 fps with two towers and their bridges', fpsCompare > 55, fpsCompare);

// The meters as the viewer reads them, with what the trace says they should show.
const readMeters = () => ev(() => {
  const t = neuroscape.lab.tower, tr = t.trace, floor = t.floor;
  const meters = [];
  const elements = [...document.querySelectorAll('#cards .alike-meter')];
  elements.forEach((element, n) => {
    if (element.style.display === 'none') return;
    const pair = t.meterPairs[n];
    const box = element.getBoundingClientRect();
    meters.push({
      text: element.firstElementChild.textContent, title: element.title, bar: parseFloat(element.querySelector('i').style.width),
      cosine: tr.cos(floor, pair[0], pair[1]), words: [tr.tokens[pair[0]].text, tr.tokens[pair[1]].text], sentences: [tr.tokens[pair[0]].sentence, tr.tokens[pair[1]].sentence],
      x: box.left + box.width / 2, y: box.top + box.height / 2, pair,
    });
  });
  return meters;
});
// every meter shows exactly the stored cosine similarity as a percentage, in words and as a bar
const metersAreExact = (meters) => meters.every((m) => m.title === `${Math.round(m.cosine * 100)}% alike` && Math.abs(m.bar - Math.max(0, m.cosine * 100)) < 0.06 && m.words[0] === m.words[1]);

// close up: the two rows on one floor, and one meter between the matching words
await ev(() => neuroscape.lab.tower.setFloor(9)); await sleep(2400);
const meters9 = await readMeters();
const frontBank = await tileAt(7), backBank = await tileAt(14);
check('close up, one meter sits between the two "bank" tiles: how alike = the stored cosine as a percentage (53%)', meters9.length === 1 && metersAreExact(meters9) && meters9[0].text === '53% alike' && meters9[0].words[0] === ' bank'
  && meters9[0].y > backBank.y && meters9[0].y < frontBank.y && Math.abs(meters9[0].x - (frontBank.x + backBank.x) / 2) < 60, { meters9, frontBank, backBank });
const slab = await ev(() => { const t = neuroscape.lab.tower, sc = t.scene, k = sc.space.kind;
  let drawn = new Set(); for (let n = 0; n < sc.space.count; n++) { if (k[n] === 0) drawn.add(sc.pickLayer[n]); }
  return { slab: sc.slab, half: sc.cut.value.y / 7, centre: sc.cut.value.x / 7, drawn: [...drawn], dim: sc.tokenMaterial.uniforms.uDim.value,
    cards: document.querySelectorAll('#cards .answer-card').length, compact: document.querySelectorAll('#cards .answer-card.compact').length, tiles: sc.tiles.mesh.count, shownTokens: neuroscape.lab.trace.tokens.filter((x) => sc.shown(x.index)).length }; });
check('close up with two rows, only floor 9 has its bridge; each row has its word tiles and a compact card; nothing is dimmed and no sphere can be picked', slab.slab === 0 && Math.abs(slab.half - 0.35) < 0.05 && Math.abs(slab.centre - 9) < 0.01 && slab.drawn.length === 0 && slab.dim === 1 && slab.cards === 2 && slab.compact === 2 && slab.tiles === slab.shownTokens, slab);
const meters0 = await (async () => { await ev(() => neuroscape.lab.tower.setFloor(0, { animate: false })); await sleep(400); return readMeters(); })();
check('the meter follows the floor: 100% alike at floor 0', meters0.length === 1 && metersAreExact(meters0) && meters0[0].text === '100% alike', meters0);
await ev(() => neuroscape.lab.tower.setFloor(9, { animate: false })); await sleep(1500);     // the camera glides back
await page.mouse.click(backBank.x, backBank.y); await sleep(500);
check('a word in the back row can be clicked', await ev(() => neuroscape.lab.tower.scene.selected === 14 && document.querySelector('#panel h2').textContent === 'bank' && document.querySelector('#panel .cat').textContent.includes('sentence 2')));
await page.screenshot({ path: `${shots}e2e-tower-compare-floor.png` });
await page.keyboard.press('Escape');

// two rows at most: asking for the third sentence makes it the second row ("spring" offers all three of its sentences)
await ev(() => neuroscape.lab.loadExample('spring')); await sleep(900);
await ev(() => { const t = neuroscape.lab.tower; t.setCompare(true); t.setFloor(7, { animate: false }); }); await sleep(1800);
await ev(() => { const t = neuroscape.lab.tower; t.select({ token: t.trace.lastOf(0), layer: 7 }); }); await sleep(500);      // as a click does: the drawer opens
const springTwins = await ev(() => ({ twins: document.querySelectorAll('#panel .twin').length, noLimit: neuroscape.lab.tower.sentenceLimit === Infinity }));
await ev(() => { const t = neuroscape.lab.tower; t.select(t.trace.lastOf(2)); }); await sleep(1600);
const third = await readMeters();
const thirdRows = await ev(() => neuroscape.lab.tower.scene.towers.join());
check('two rows at most: choosing a word of the third sentence makes that sentence the second row', springTwins.twins === 2 && springTwins.noLimit && thirdRows === '0,2' && third.length === 1 && metersAreExact(third) && third[0].sentences.join() === '0,2', { springTwins, thirdRows, third });
await page.keyboard.press('Escape');
await ev(() => neuroscape.lab.loadExample('bank')); await sleep(1200);

// a shared word that is not selected: every shared word gets a meter (lookahead: 12 identical words)
await ev(() => neuroscape.lab.loadExample('lookahead')); await sleep(900);
await page.focus('#scene'); await page.keyboard.press('c'); await sleep(1800);
const look = await ev(() => { const sc = neuroscape.lab.tower.scene, tr = neuroscape.lab.trace;
  return { pairs: sc.bridgeList.length / (tr.L + 1), min: Math.min(...sc.bridgeList.map((e) => e.cos)), sel: tr.tokens[sc.selected].text, lastPair: sc.bridgeList.some((e) => tr.tokens[e.a].last) }; });
check('lookahead: all 12 earlier words are bridged at full thickness on every floor; the differing last words are not', look.pairs === 12 && look.min > 0.9999 && look.sel === ' big' && !look.lastPair, look);
await ev(() => neuroscape.lab.tower.setFloor(14)); await sleep(2200);
const meters14 = await readMeters();
check('lookahead, close up: 12 meters, all 100%, written short because there are many; none joins "big" and "small"', meters14.length === 12 && metersAreExact(meters14) && meters14.every((m) => m.text === '100%') && !meters14.some((m) => m.words[0] === ' big'), meters14);
await page.keyboard.press('c'); await sleep(1500);
check('C turns compare off again', await ev(() => !neuroscape.lab.tower.compare && neuroscape.lab.tower.scene.towers.length === 1 && neuroscape.lab.tower.scene.bridgeList.length === 0 && document.querySelectorAll('#cards .alike-meter').length === 0));
await ev(() => neuroscape.lab.loadExample('bank')); await sleep(900);

// ------------------------------------------------------------ examples: buttons, the More menu and links
await page.click('#tw-examples [data-example=capital]'); await sleep(1500);
const viaButton = await readExamples();
check('the button "Guess the next word" opens the capital example: one row, its question, and it waits for the viewer', viaButton.example === 'capital' && viaButton.stripActive === 'Guess the next word' && viaButton.rows === '0'
  && viaButton.question === 'What word comes next?' && viaButton.name === null && !viaButton.riding, viaButton);
const fromMore = {};
for (const id of ['lookahead', 'repeat', 'spring', 'agreement']) {
  await clickInMore(`#more-tower [data-example=${id}]`);
  await page.waitForFunction((want) => neuroscape.lab.exampleId === want, { timeout: 8000 }, id).catch(() => {});
  await sleep(700);
  fromMore[id] = await readExamples();
}
const moreNames = { lookahead: 'Same start, different last word', repeat: 'Continuing a pattern', spring: 'Spring: a season or a coil?', agreement: '“is” or “are”?' };
check('each of the other four examples opens from the More menu; neither button is lit and the strip names what is shown',
  Object.keys(moreNames).every((id) => fromMore[id].example === id && fromMore[id].stripActive === '' && fromMore[id].name === moreNames[id] && fromMore[id].moreActive === moreNames[id] && fromMore[id].rows === '0'), fromMore);
await page.click('#tw-examples [data-example=bank]'); await sleep(1500);
const backToBank = await readExamples();
check('the button "Same word, two meanings" opens the bank example as two rows again', backToBank.example === 'bank' && backToBank.stripActive === 'Same word, two meanings' && backToBank.rows === '0,1' && backToBank.name === null, backToBank);

// ------------------------------------------------------------ the old view stays reachable
await page.click('#btn-more'); await sleep(150);
check('"Space view" and "Your text" are the other views in the More menu', await ev(() => !document.getElementById('more').hidden && [...document.querySelectorAll('#more > button')].map((b) => b.textContent).join() === 'Space view,Your text'
  && [...document.querySelectorAll('#more-tower button[id]')].map((b) => b.textContent).join() === 'Whole tower,Compare two sentences'));
await page.click('#more [data-kind=space]'); await sleep(2200);
const space = await ev(() => ({ kind: neuroscape.lab.kind, tower: neuroscape.lab.tower.scene.group.visible, tokens: neuroscape.lab.scene.group.visible, side: !document.getElementById('labside').hidden, ruler: document.getElementById('ruler').hidden,
  words: [...document.querySelectorAll('#labels div.twr-word')].filter((e) => e.style.display !== 'none').length }));
check('"Space view" shows the earlier projection view', space.kind === 'space' && !space.tower && space.tokens && space.side && space.ruler && space.words === 0, space);
await page.click('#lab-tower'); await sleep(2000);
check('"Tower view" comes back', await ev(() => neuroscape.lab.kind === 'tower' && neuroscape.lab.tower.scene.group.visible && document.getElementById('labside').hidden));

const fps = await ev(() => new Promise((res) => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 > 2000) res(n / 2); else requestAnimationFrame(f); }; requestAnimationFrame(f); }));
check('60 fps on the whole tower at dpr 2', fps > 55, fps);

// ------------------------------------------------------------ Play: the story ride
await page.click('#tw-play'); await sleep(2600);
const story = async () => ev(() => { const t = neuroscape.lab.tower, tr = t.trace, st = t.story ? tr.story[t.story.i] : null, cap = document.getElementById('caption');
  return { on: !!t.story, i: t.story?.i, caption: cap.hidden ? null : cap.querySelector('span').textContent, hint: cap.hidden ? null : cap.querySelector('small')?.textContent, want: st?.text, floor: t.floor, layer: st?.layer,
    sel: t.scene.selected, token: st ? tr.at(st.sentence, st.pos) : -1, compare: t.compare, button: document.getElementById('tw-play').textContent, travelling: !!neuroscape.rig.travel, pose: t.pose }; });
// go on at once instead of waiting out the hold; the next caption is then held as usual
const next = () => ev(() => { const s = neuroscape.lab.tower.story; s.t = s.hold; });
const s1 = await story();
check('Play: the first caption shows and the camera goes to its floor and token', s1.on && s1.i === 0 && s1.caption === s1.want && s1.hint.includes('take over') && s1.floor === s1.layer && s1.sel === s1.token && s1.compare && s1.button === 'Pause' && s1.caption.split(/\s+/).length <= 12, s1);
await next(); await sleep(2600);
const s2 = await story();
check('Play: the floor glides to the next step, floor 9, and its caption appears there', s2.on && s2.i === 1 && s2.caption === s2.want && s2.floor === 9 && s2.layer === 9 && s2.sel === s2.token && s2.pose === 'floor', s2);
await page.screenshot({ path: `${shots}e2e-tower-story.png` });
check('Play: close up on a shared word the drawer gives the similarity to the word in the other row (0.53)', await ev(() => [...document.querySelectorAll('#panel .twin .s')].map((e) => e.textContent).join() === '0.53'));
await next(); await sleep(2600);
const s2b = await story();
const metersTop = await readMeters();
check('Play: the last step is the top floor, and the caption quotes what the meter shows (80%)', s2b.on && s2b.i === 2 && s2b.caption === 'At the top they are closer again: 80%.' && s2b.floor === 28 && s2b.pose === 'floor' && metersTop.length === 1 && metersTop[0].text === '80% alike', { s2b, metersTop });
await page.keyboard.press('Escape'); await sleep(300);
const s3 = await story();
check('Esc hands control back: the ride stops where it is', !s3.on && s3.caption === null && s3.floor === 28 && s3.button === 'Play', s3);
// a step about "every floor" is shown on the whole tower (the second step of the lookahead example)
await ev(() => neuroscape.lab.loadExample('lookahead')); await sleep(900);
await page.click('#tw-play'); await sleep(1500);
await next(); await sleep(2800);
const wholeStep = await story();
check('Play: a step about every floor is shown on the whole tower', wholeStep.on && wholeStep.i === 1 && wholeStep.caption === 'Every earlier word matches exactly, on every floor.' && wholeStep.pose === 'overview' && await ev(() => neuroscape.lab.tower.scene.slab === Infinity && document.getElementById('panel').hidden), wholeStep);
await page.keyboard.press('Escape'); await sleep(300);
await ev(() => neuroscape.lab.loadExample('bank')); await sleep(900);
await ev(() => neuroscape.lab.tower.setFloor(9)); await sleep(1500);
await page.click('#tw-play'); await sleep(1200);
await page.mouse.move(760, 330); await page.mouse.wheel({ deltaY: -120 }); await sleep(600);
check('moving a floor yourself also ends the ride', await ev(() => !neuroscape.lab.tower.story && document.getElementById('caption').hidden));
await ev(() => neuroscape.lab.tower.setCompare(false)); await sleep(1300);

// ------------------------------------------------------------ one key hides every control
await page.focus('#scene'); await page.keyboard.press('p'); await sleep(900);
const present = await ev(() => { const gone = (id) => getComputedStyle(document.getElementById(id)).display === 'none';
  return { cls: document.body.classList.contains('present'), gone: ['topbar', 'dock', 'ruler'].map(gone), labels: [...document.querySelectorAll('#labels div.twr-word')].filter((e) => e.style.display !== 'none').length, tiles: neuroscape.lab.tower.scene.tiles.group.visible, tower: neuroscape.lab.tower.scene.group.visible }; });
check('P hides all controls (and asks for full screen); the scene and its words stay', present.cls && present.gone.every(Boolean) && (present.labels > 0 || present.tiles) && present.tower, present);
await page.screenshot({ path: `${shots}e2e-tower-present.png` });
await page.keyboard.press('ArrowUp'); await sleep(700);
check('the tower still answers to the keyboard while presenting', await ev(() => neuroscape.lab.tower.pose === 'floor'));
await page.keyboard.press('Escape'); await sleep(500);
check('Esc brings the controls back', await ev(() => !document.body.classList.contains('present') && getComputedStyle(document.getElementById('topbar')).display !== 'none'));
await page.click('#btn-present'); await sleep(400);
check('the Present button does the same', await ev(() => document.body.classList.contains('present')));
await page.keyboard.press('p'); await sleep(400);

// ------------------------------------------------------------ the two tabs
await page.click('#tabs [data-mode=explore]'); await sleep(1300);
const map = await ev(() => ({ mix: neuroscape.u.mix, lab: neuroscape.lab.active, tab: document.querySelector('#tabs .active').textContent, search: getComputedStyle(document.getElementById('search')).display !== 'none',
  tools: getComputedStyle(document.getElementById('btn-reset')).display !== 'none', ruler: document.getElementById('ruler').hidden, legend: document.getElementById('more-tower').hidden && document.getElementById('floor-key').hidden, cloud: neuroscape.cloud.mesh.visible }));
check('"Related words" tab: the map appears at once, the tower and its controls go', map.mix === 1 && !map.lab && map.tab === 'Related words' && map.search && map.tools && map.ruler && map.legend && map.cloud, map);
await sleep(4200);
await page.click('#tabs [data-mode=llm]'); await sleep(2600);
check('"LLM Lab" tab returns to the tower with the same trace', await ev(() => neuroscape.lab.active && neuroscape.lab.kind === 'tower' && neuroscape.lab.tower.scene.group.visible && neuroscape.lab.exampleId === 'bank' && document.body.classList.contains('lab') && Math.abs(neuroscape.camera.fov - 28) < 0.5));

// ------------------------------------------------------------ remove an attention head
await ev(() => neuroscape.lab.loadExample('repeat')); await sleep(1000);
const cuts = await ev(() => ({ options: [...document.querySelectorAll('#tw-cut option')].map((o) => o.textContent.trim()), recorded: neuroscape.lab.recorded().map((r) => `${r.layer}-${r.head + 1}`) }));
check('recorded removals are offered (they work without the server)', cuts.options.length === 4 && cuts.recorded.join() === '2-5,1-4,4-11' && cuts.options[1].startsWith('Floor 2 · head 5 · lowers the answer most'), cuts);
await page.select('#tw-cut', '0');
await page.waitForFunction(() => neuroscape.lab.trace.intervention, { timeout: 20000 }); await sleep(1800);
const cut = await ev(() => {
  const lab = neuroscape.lab, t = lab.tower, sc = t.scene, tr = lab.trace, iv = tr.intervention, L = tr.L, T = tr.sentence(0).tokens.length, rec = lab.recorded()[0];
  let cosErr = 0, below = 0; for (const e of sc.bridgeList) { cosErr = Math.max(cosErr, Math.abs(e.cos - tr.cos(e.layer, e.a, e.b))); if (e.layer < iv.layer) below++; }
  let same = 1; for (let p = 0; p < T; p++) for (let l = 0; l < iv.layer; l++) same = Math.min(same, tr.cos(l, p, T + p));
  let moved = 1; for (let p = 0; p < T; p++) moved = Math.min(moved, tr.cos(L, p, T + p));
  // the ghost: the last T * (L + 1 - from) sphere instances, behind the tower and darker
  const solid = sc.sphereColor.slice(0, 3), ghost = sc.sphereColor.slice((sc.spheres.count - 1) * 3, sc.spheres.count * 3);
  const note = document.querySelector('#context .row.note')?.textContent.replace(/\s+/g, ' ').trim();
  const pct = (p) => `${Math.round(p * 100)}%`;
  return { iv, ghost: sc.ghost, towers: sc.towers, spheres: sc.spheres.count, expectSpheres: T * (L + 1) + T * (L + 1 - iv.layer), picks: sc.space.count, floors: sc.floors.count,
    ghostZ: sc.towerZ[1] - sc.towerZ[0], dim: ghost[1] / solid[1], bridges: sc.bridgeList.length, expectBridges: T * (L + 1 - iv.layer), cosErr, below, same, moved,
    note, expectNote: `${pct(rec.before.p)} →`, top: t._cardContent(0, L).guesses[0], beforeTop: t._cardContent(0, L).before, beforeBelow: t._cardContent(0, iv.layer - 1).before,
    cards: document.querySelectorAll('#cards .answer-card').length, compareOff: document.getElementById('tw-compare').disabled, story: tr.story.length === 0,
    legend: [...document.querySelectorAll('#labels div.twr-hint')].filter((e) => e.style.display !== 'none').map((e) => e.textContent).filter((x) => x === 'after' || x === 'before').length === 2, floor: t.floor, base: !!lab.base, title: document.getElementById('tw-name')?.textContent };
});
check('removing floor 2 head 5: the changed run is the tower, the untouched run a faint ghost behind it from floor 2 up', cut.iv.layer === 2 && cut.iv.head === 4 && cut.ghost.from === 2 && cut.towers.join() === '0,1'
  && cut.spheres === cut.expectSpheres && cut.picks === 10 * 29 && cut.floors === 29 && cut.ghostZ < -5 && Math.abs(cut.dim - 0.3) < 0.01 && cut.base && cut.floor >= 2, cut);
check('bridges join each word to its ghost: full where nothing changed, thinner above the removed head', cut.bridges === cut.expectBridges && cut.cosErr < 1e-9 && cut.below === 0 && cut.same > 0.9999 && cut.moved < 0.99, cut);
check('one line gives the answer before and after: green 75% -> not green', cut.note.startsWith('Floor 2 · head 5 removed: green 75% →') && cut.note.includes('green now 0%') && cut.note.endsWith('Reset') && cut.top.word !== 'green' && cut.beforeTop === 'Before the head was removed: green 75%', cut);
check('one card for the changed run; it names the original guess only from the removed floor up, where they differ', cut.cards === 1 && cut.beforeBelow === '' && cut.legend && cut.compareOff && cut.story, cut);
await page.screenshot({ path: `${shots}e2e-tower-removed.png` });
// a trace without a story (a removed head, or your own text): Play is a steady ride to the top
await ev(() => neuroscape.lab.tower.setFloor(0, { animate: false })); await sleep(500);
await page.click('#tw-play'); await sleep(3200);
const riding = await ev(() => ({ playing: neuroscape.lab.tower.playing, story: !!neuroscape.lab.tower.story, floor: neuroscape.lab.tower.scene.floor, cam: neuroscape.lab.tower.camFloor, label: document.getElementById('tw-play').textContent }));
check('without a story, Play rides steadily upwards from floor 0', riding.playing && !riding.story && riding.floor > 1.5 && riding.floor < 8 && Math.abs(riding.cam - riding.floor) < 1 && riding.label === 'Pause', riding);
await ev(() => { neuroscape.lab.tower.playRate = 14; }); await sleep(3000);
const top = await ev(() => ({ playing: neuroscape.lab.tower.playing, floor: neuroscape.lab.tower.floor, now: document.querySelector('#ruler .now')?.dataset.f }));
check('the ride ends on the top floor', !top.playing && top.floor === 28 && top.now === '28', top);
await page.click('#tw-reset'); await sleep(1500);
check('Reset returns to the untouched model on the same floor', await ev(() => { const lab = neuroscape.lab; return !lab.trace.intervention && !lab.base && lab.tower.scene.towers.join() === '0' && !lab.tower.scene.ghost && lab.tower.floor >= 2 && lab.tower._cardContent(0, 28).guesses[0].word === 'green' && Math.round(lab.tower._cardContent(0, 28).guesses[0].share * 100) === 75 && lab.tower._cardContent(0, 28).before === '' && !document.querySelector('#context .row.note'); }));

// click an attention line, then Delete. The line is an average of 16 heads, so the head that carries most of it is picked.
await ev(() => neuroscape.lab.tower.setFloor(4, { animate: false })); await sleep(900);
const arcAt = await ev(() => { const sc = neuroscape.lab.tower.scene, arc = sc.lineList.find((a) => neuroscape.lab.trace.tokens[a.from].pos === 6), mid = Math.floor(arc.points.length / 6) * 3;
  const v = neuroscape.camera.position.clone().fromArray(arc.points, mid).project(neuroscape.camera);
  return { x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight, n: sc.lineList.length }; });
await page.mouse.click(arcAt.x, arcAt.y); await sleep(500);
const picked = await ev(() => { const t = neuroscape.lab.tower; return { sel: t.lineChoice, head: t.scene.head, note: document.querySelector('#context .row.note')?.textContent.replace(/\s+/g, ' ').trim(), drawer: document.getElementById('panel').hidden }; });
check('clicking an attention line picks the head that carries most of it (floor 4: head 11, 71%)', picked.sel && picked.sel.head === 10 && picked.sel.layer === 4 && picked.head === 10 && picked.note.startsWith('Head 11 carries 71% of this look') && picked.drawer, picked);
await page.keyboard.press('Delete');
await page.waitForFunction(() => neuroscape.lab.trace.intervention, { timeout: 20000 }); await sleep(1500);
const del = await ev(() => { const iv = neuroscape.lab.trace.intervention; return { layer: iv.layer, head: iv.head, before: iv.before, after: iv.after, note: document.querySelector('#context .row.note').textContent.replace(/\s+/g, ' ').trim() }; });
check('Delete removes that head; the messy result is shown as it is (green 75% -> green 72%)', del.layer === 4 && del.head === 10 && del.before.text === ' green' && del.after.text === ' green' && del.note.startsWith('Floor 4 · head 11 removed: green 75% → green 72%'), del);
await page.click('#tw-reset'); await sleep(1300);

if (hasServer) {
// a head that was not recorded goes through the local server
await ev(() => neuroscape.lab.tower.setHead(2)); await sleep(300);
const fat = await ev(() => { const sc = neuroscape.lab.tower.scene, arc = sc.lineList[0], mid = Math.floor(arc.points.length / 6) * 3;
  const v = neuroscape.camera.position.clone().fromArray(arc.points, mid).project(neuroscape.camera);
  return { x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight }; });
await page.mouse.click(fat.x, fat.y); await sleep(400);
await page.click('#tw-remove');
await page.waitForFunction(() => neuroscape.lab.trace.intervention, { timeout: 60000 }); await sleep(1200);
const live = await ev(() => { const lab = neuroscape.lab, tr = lab.trace, T = tr.sentence(0).tokens.length; let same = 1; for (let p = 0; p < T; p++) for (let l = 0; l < 4; l++) same = Math.min(same, tr.cos(l, p, T + p));
  return { iv: tr.intervention, recorded: lab.recorded().some((r) => r.layer === 4 && r.head === 2), same, title: tr.meta.title, sentences: tr.meta.sentences.map((s) => s.text) }; });
check('POST /api/intervene: any head can be removed live; layers below it are untouched', live.iv.layer === 4 && live.iv.head === 2 && !live.recorded && live.same > 0.9999 && live.sentences[0] === live.sentences[1], live);
await page.click('#tw-reset'); await sleep(1000);

// a head of ANOTHER sentence: the removal must be made on that sentence, not on the first one
await ev(() => neuroscape.lab.loadExample('bank')); await sleep(900);
await ev(() => { const t = neuroscape.lab.tower; t.setCompare(true); t.select(neuroscape.lab.trace.lastOf(1)); t.setFloor(9, { animate: false }); }); await sleep(2600);
const arc2 = await ev(() => { const sc = neuroscape.lab.tower.scene, arc = sc.lineList[0], mid = Math.floor(arc.points.length / 6) * 3;
  const v = neuroscape.camera.position.clone().fromArray(arc.points, mid).project(neuroscape.camera);
  return { x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight, sel: neuroscape.lab.trace.tokens[sc.selected].sentence }; });
await page.mouse.click(arc2.x, arc2.y); await sleep(400);
const arcSel2 = await ev(() => neuroscape.lab.tower.lineChoice);
await page.keyboard.press('Delete');
await page.waitForFunction(() => neuroscape.lab.trace.intervention, { timeout: 60000 }); await sleep(1200);
const second = await ev(() => { const lab = neuroscape.lab; return { text: lab.trace.sentence(0).text, same: lab.trace.sentence(1).text, want: lab.base.sentence(1).text, baseSentence: lab.baseSentence, layer: lab.trace.intervention.layer, head: lab.trace.intervention.head }; });
check('removing a head while looking at the second sentence changes the second sentence, not the first', arc2.sel === 1 && arcSel2 && arcSel2.sentence === 1 && second.text === second.want && second.same === second.want && second.want.startsWith('She deposited') && second.baseSentence === 1 && second.layer === 9 && second.head === arcSel2.head, { arc2, arcSel2, second });
await page.click('#tw-reset'); await sleep(1800);
check('Reset then shows that sentence again, side by side with the others', await ev(() => { const t = neuroscape.lab.tower, tr = neuroscape.lab.trace; return !tr.intervention && t.compare && tr.tokens[t.scene.selected].sentence === 1 && tr.meta.sentences.length === 3; }));
await ev(() => neuroscape.lab.loadExample('repeat')); await sleep(900);
await ev(() => neuroscape.lab.tower.setFloor(4, { animate: false })); await sleep(700);
}
// without the server, only the recorded ones are possible, and the page says so
const noServer = await ev(async () => { const lab = neuroscape.lab, keep = lab.server; lab.server = null; const ok = await lab.removeHead(9, 3); lab.server = keep;
  return { ok, toast: document.getElementById('toast').textContent, still: !lab.trace.intervention }; });
check('without the server an unrecorded removal is refused with the list of recorded ones', noServer.ok === false && noServer.still && noServer.toast.includes('floor 2 head 5, floor 1 head 4, floor 4 head 11'), noServer);
await ev(() => neuroscape.lab.tower.setHead(-1));

if (hasServer) {
// ------------------------------------------------------------ your own sentence, through the local server
await page.click('#btn-more'); await sleep(150);
const canType = await ev(() => !document.getElementById('more-text').disabled);
await page.click('#more-text'); await sleep(400);
await page.keyboard.type('The pitcher threw the ball\nShe wore a gown to the ball');
await page.click('#tw-run');
await page.waitForFunction(() => neuroscape.lab.trace.meta.title === 'Your text', { timeout: 60000 });
await sleep(1500);
const own = await ev(() => { const t = neuroscape.lab.tower, tr = t.trace;
  return { kind: neuroscape.lab.kind, sentences: tr.meta.sentences.length, spheres: t.scene.spheres.count, T: tr.sentence(0).tokens.length, story: tr.story.length === 0, compare: document.getElementById('tw-compare').disabled,
    option: document.getElementById('tw-name')?.textContent, stripActive: document.querySelectorAll('#tw-examples button.active').length, scale: tr.turnScale, cards: document.querySelectorAll('#cards .answer-card').length }; });
check('"Your text" (More menu): a typed sentence is run by the local model and drawn as a tower', canType && own.kind === 'tower' && own.sentences === 2 && own.spheres === own.T * 29 && own.option === 'Your text' && own.stripActive === 0 && own.scale > 20 && own.cards === 1, own);
check('a typed sentence has no story (nothing was checked for it) but can be compared', own.story && !own.compare, own);
await page.keyboard.press('Escape'); await sleep(200);
check('Esc closes the text row', await ev(() => !document.getElementById('tw-text')));
} else {
  await page.click('#btn-more'); await sleep(150);
  const off = await ev(() => { const b = document.getElementById('more-text'); return { disabled: b.disabled, title: b.title }; });
  check('static site: "Your text" is switched off and says it needs the local server', off.disabled && off.title.includes('uv run python llm_server.py'), off);
  await page.keyboard.press('Escape');
}

// ------------------------------------------------------------ deep links
await page.goto(`${BASE}/index.html?trace=capital&floor=24&token=3`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'capital', { timeout: 20000 });
await sleep(1800);
const link = await ev(() => ({ kind: neuroscape.lab.kind, floor: neuroscape.lab.tower.floor, sel: neuroscape.lab.tower.scene.selected, pose: neuroscape.lab.tower.pose }));
check('deep link ?floor= opens the tower on that floor', link.kind === 'tower' && link.floor === 24 && link.sel === 3 && link.pose === 'floor', link);
await page.goto(`${BASE}/index.html?nointro=1&mode=llm&view=space&trace=capital&layer=24`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'capital', { timeout: 20000 });
await sleep(1500);
const link2 = await ev(() => ({ kind: neuroscape.lab.kind, layer: neuroscape.lab.layer }));
check('deep link ?view=space&layer= still opens the space view', link2.kind === 'space' && Math.abs(link2.layer - 24) < 0.05, link2);

await page.goto(`${BASE}/index.html?trace=capital&cut=1-4`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.trace?.intervention, { timeout: 20000 });
await sleep(1500);
const link3 = await ev(() => ({ iv: neuroscape.lab.trace.intervention, note: document.querySelector('#context .row.note').textContent.replace(/\s+/g, ' ').trim() }));
check('deep link ?cut=1-4 opens a recorded removal: Tokyo 47% is gone', link3.iv.layer === 1 && link3.iv.head === 3 && link3.note.startsWith('Floor 1 · head 4 removed: Tokyo 47% → a 14%') && link3.note.includes('Tokyo now 0%'), link3);

// links written for the earlier view keep their meaning
await page.goto(`${BASE}/index.html?mode=llm&trace=repeat&layer=4&attn=1&head=11`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'repeat', { timeout: 20000 });
await sleep(1600);
const old1 = await ev(() => ({ kind: neuroscape.lab.kind, floor: neuroscape.lab.tower.floor, head: neuroscape.lab.tower.scene.head, top: neuroscape.lab.trace.tokens[neuroscape.lab.tower.scene.lineList.slice().sort((x, y) => y.share - x.share)[0].from].text }));
check('old link ?mode=llm&layer=4&attn=1&head=11 opens the tower on floor 4 with head 11', old1.kind === 'tower' && old1.floor === 4 && old1.head === 10 && old1.top === ' green', old1);
await page.goto(`${BASE}/index.html?mode=llm&trace=capital&layer=24&table=1`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'capital', { timeout: 20000 });
await sleep(1600);
const old2 = await ev(() => ({ kind: neuroscape.lab.kind, layer: neuroscape.lab.layer, table: !document.getElementById('lenstable').hidden, rows: document.querySelectorAll('#lenstable tbody tr').length }));
check('old link ?table=1 still opens the logit-lens table (Space view)', old2.kind === 'space' && Math.abs(old2.layer - 24) < 0.05 && old2.table && old2.rows === 29, old2);

console.log(JSON.stringify(results, null, 1));
console.log('fps on the tower at dpr 2:', fps);
console.log(logs.slice(0, 20).join('\n') || '(no console errors or warnings)');
await browser.close();

if (Object.values(results).some((r) => r !== 'PASS')) process.exitCode = 1;
