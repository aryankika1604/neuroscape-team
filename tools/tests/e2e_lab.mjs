// Browser test for the LLM Lab's Space view, driven with real mouse and keyboard events in headless Chrome.
//   1. cd pipeline && uv run python llm_server.py          (serves the site on port 8000)
//   2. cd tools/tests && npm install && node e2e_lab.mjs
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

await page.goto(`${BASE}/index.html?nointro=1&trace=bank`, { waitUntil: 'load' });     // a plain visit plays "capital" by itself (see e2e_first.mjs)
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'bank', { timeout: 20000 });
await sleep(1500);

// ---- enter through the real button
await page.click('[data-mode=llm]');
await page.waitForFunction(() => neuroscape.lab.trace, { timeout: 20000 });
await sleep(1200);
// This file tests the Space view (the earlier projection view); the tower has its own file, e2e_tower.mjs.
await page.click('#btn-more'); await sleep(150);
await page.click('#more [data-kind=space]');
await sleep(2200);
const entered = await ev(() => ({
  active: neuroscape.lab.active, n: neuroscape.lab.trace.N, L: neuroscape.lab.trace.L, H: neuroscape.lab.trace.H,
  universeHidden: !neuroscape.cloud.mesh.visible && !neuroscape.images.mesh.visible,
  side: !document.getElementById('labside').hidden, panel: !document.getElementById('panel').hidden,
  selected: neuroscape.lab.trace.tokens[neuroscape.lab.scene.selected]?.text, model: neuroscape.lab.trace.meta.model,
  server: !!neuroscape.lab.server,
}));
check('lab opens with a real trace', entered.active && entered.n === 22 && entered.L === 28 && entered.H === 16 && entered.side && entered.panel && entered.selected === ' bank', entered);
check('universe hidden while in the lab', entered.universeHidden, entered);
check('local server detected', entered.server, entered);

// ---- recorded data the tower is drawn from: change between layers, and the story
const data = await ev(() => {
  const tr = neuroscape.lab.trace, c = tr.meta.change;
  let clipped = 0, floor1Smallest = Infinity, laterLargest = 0, zero0 = 0;
  for (const t of tr.tokens) {
    zero0 += tr.turn(0, t.index);
    if (t.pos === 0) continue;
    floor1Smallest = Math.min(floor1Smallest, tr.turn(1, t.index));
    for (let l = 2; l <= tr.L; l++) { if (tr.turn(l, t.index) > tr.turnScale + 0.05) clipped++; laterLargest = Math.max(laterLargest, tr.turn(l, t.index)); }
  }
  let firstStill = 0;
  if (c.firstStill) for (const t of tr.tokens) if (t.pos === 0) for (let l = c.firstStill[0]; l <= c.firstStill[1]; l++) firstStill = Math.max(firstStill, tr.turn(l, t.index));
  const story = tr.story, A = tr.attention(0, 9, -1);
  let rowSum = 0; for (let j = 0; j < A.T; j++) rowSum += A.data[(A.T - 1) * A.T + j];
  return { format: tr.meta.format, n: tr.arrays.change.length, expect: tr.L * tr.N, scale: tr.turnScale, clipped, floor1Smallest, laterLargest, zero0, still: c.firstStill, firstStill,
    steps: story.length, words: Math.max(...story.map((s) => s.text.split(/\s+/).length)),
    valid: story.every((s) => s.layer >= 0 && s.layer <= tr.L && s.sentence < tr.meta.sentences.length && s.pos < tr.sentence(s.sentence).tokens.length),
    stepToken: story.map((s) => tr.tokens[tr.at(s.sentence, s.pos)].text), rowSum };
});
check('trace carries the change between layers; one scale from floors 2 up, which floor 1 exceeds for every word', data.format === 2 && data.n === data.expect && data.clipped === 0 && data.zero0 === 0 && Math.abs(data.scale - data.laterLargest) < 0.06 && data.floor1Smallest > data.scale, data);
check('floor 1 is the largest step; the first token is still where the trace says', data.floor1Smallest > data.laterLargest && data.still && data.firstStill < 1, data);
check('story: at most 4 steps of at most 12 words, each on a real token', data.steps >= 1 && data.steps <= 4 && data.words <= 12 && data.valid && data.stepToken.every((t) => t === ' bank'), data);
check('attention averaged over heads is a distribution', Math.abs(data.rowSum - 1) < 0.03, data);

// ---- context comparison: same token id, different contexts
const bank = await ev(() => {
  const tr = neuroscape.lab.trace, sc = neuroscape.lab.scene;
  const b = tr.tokens.filter((t) => t.text === ' bank').map((t) => t.index);
  const p = (i, l) => { const v = sc.position(0).clone(); sc.layerPosition(i, l, v); return v; };
  return {
    n: b.length, sameId: new Set(b.map((i) => tr.tokens[i].id)).size === 1,
    cos0: [tr.cos(0, b[0], b[1]), tr.cos(0, b[0], b[2])],
    pos0: p(b[0], 0).distanceTo(p(b[1], 0)) + p(b[0], 0).distanceTo(p(b[2], 0)),
    riverVsMoney8: tr.cos(8, b[0], b[1]), moneyVsMoney8: tr.cos(8, b[1], b[2]),
    posLate: [p(b[0], 28).distanceTo(p(b[1], 28)), p(b[1], 28).distanceTo(p(b[2], 28))],
    twins: tr.twins(b[0]).length,
  };
});
check('same token: identical at layer 0 (cosine and position)', bank.n === 3 && bank.sameId && bank.cos0.every((c) => c > 0.9999) && bank.pos0 < 1e-3, bank);
check('same token: contexts separate (river vs money < money vs money)', bank.riverVsMoney8 < 0.7 && bank.moneyVsMoney8 > 0.85 && bank.posLate[0] > bank.posLate[1], bank);

// ---- layer slider: real input event, positions are a blend of the two real layers
const slider = await ev(async () => {
  const lab = neuroscape.lab, sc = lab.scene, r = document.getElementById('lab-layer');
  r.value = 12.5; r.dispatchEvent(new Event('input', { bubbles: true }));
  await new Promise((res) => setTimeout(res, 150));
  const i = sc.selected, a = sc.position(i).clone(), lo = a.clone(), hi = a.clone();
  sc.layerPosition(i, 12, lo); sc.layerPosition(i, 13, hi);
  return { layer: sc.layer, err: a.distanceTo(lo.clone().lerp(hi, 0.5)), moved: lo.distanceTo(hi), text: document.getElementById('lab-layer-n').textContent };
});
check('layer slider blends two real layers', Math.abs(slider.layer - 12.5) < 1e-6 && slider.err < 1e-3 && slider.moved > 0.01, slider);
await page.focus('#scene');
await page.keyboard.press('ArrowRight'); await sleep(700);
check('arrow key steps to the next whole layer', await ev(() => Math.abs(neuroscape.lab.layer - 14) < 0.02 || Math.abs(neuroscape.lab.layer - 13) < 0.02));
await page.click('#lab-play'); await sleep(1500);
const playing = await ev(() => ({ p: neuroscape.lab.playing, l: neuroscape.lab.layer }));
check('play animates through layers', playing.p && playing.l > 13.5, playing);
await page.click('#lab-play');

// ---- trajectories
const traj = await ev(async () => {
  const lab = neuroscape.lab; await new Promise((r) => setTimeout(r, 100));
  const sel = lab.scene.traj.count; lab.setTrajectories('all'); await new Promise((r) => setTimeout(r, 200));
  const all = lab.scene.traj.count; lab.setTrajectories('selected');
  return { sel, all, marker: lab.scene.traj.material.uniforms.uMarker.value, expect: lab.layer / lab.trace.L };
});
check('trajectories: selected token + its twins, or all', traj.sel === 3 && traj.all >= 15 && Math.abs(traj.marker - traj.expect) < 0.02, traj);

// ---- picking a token with a real click
const target = await ev(() => {
  const lab = neuroscape.lab, tr = lab.trace, i = tr.tokens.find((t) => t.text === ' money').index;
  const v = lab.scene.position(i).clone().project(neuroscape.camera);
  return { i, x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight };
});
await page.mouse.click(target.x, target.y); await sleep(300);
const picked = await ev(() => ({ sel: neuroscape.lab.scene.selected, title: document.querySelector('#panel h2').textContent }));
check('click selects the token under the cursor', picked.sel === target.i && picked.title.includes('money'), { picked, target });

// ---- attention
await ev(async () => { await neuroscape.lab.loadExample('repeat'); neuroscape.lab.setAttention(true); neuroscape.lab.setLayer(4); neuroscape.lab.setHead(10); });
await sleep(900);
const attn = await ev(() => {
  const lab = neuroscape.lab, tr = lab.trace; let worstSum = 0, upper = 0;
  for (const [l, h] of [[1, 0], [4, 10], [14, -1], [28, 15]]) {
    const A = tr.attention(0, l, h);
    for (let r = 0; r < A.T; r++) { let s = 0; for (let c = 0; c < A.T; c++) { s += A.data[r * A.T + c]; if (c > r) upper = Math.max(upper, A.data[r * A.T + c]); } worstSum = Math.max(worstSum, Math.abs(s - 1)); }
  }
  const row = lab.scene.attentionRow();
  return { worstSum, upper, row: row.map((r) => +r.w.toFixed(2)), sel: tr.tokens[lab.scene.selected].text, arcs: lab.scene.arcs.count,
    heat: !!document.getElementById('lab-heat'), title: [...document.querySelectorAll('#panel h3')].map((h) => h.textContent)[0], none0: tr.attention(0, 0, 0) };
});
check('attention rows sum to 1 and are causal', attn.worstSum < 0.05 && attn.upper === 0 && attn.none0 === null, attn);
check('attention: layer 4 head 11 looks from the last "blue" to the "green" after the previous one', attn.sel === ' blue' && attn.row[6] > 0.6 && attn.arcs >= 1 && attn.heat && attn.title.includes('layer 4, head 11'), attn);
await page.screenshot({ path: `${shots}e2e-lab-attention.png` });
await page.focus('#scene');
await page.keyboard.press('ArrowUp'); await sleep(200);
check('arrow key changes head', await ev(() => neuroscape.lab.scene.attention.head === 11 && document.getElementById('lab-head').value === '11'));

// ---- logit lens
await ev(async () => { await neuroscape.lab.loadExample('capital'); neuroscape.lab.setAttention(false); neuroscape.lab.setLayer(28); });
await sleep(700);
await page.click('[data-lens]'); await sleep(400);
const lens = await ev(() => {
  const lab = neuroscape.lab, tr = lab.trace, i = lab.scene.selected;
  const tops = Array.from({ length: tr.L + 1 }, (_, l) => tr.lens(l, i)[0].text);
  const first = tops.findIndex((t, l) => tops.slice(l).every((x) => x === tops[tr.L]));
  return { sel: tr.tokens[i].text, final: tr.lens(tr.L, i)[0], first, early: tops[2], rows: document.querySelectorAll('#lenstable tbody tr').length,
    panelTop: document.querySelector('#panel .nb.static .l').textContent, sum: tr.lens(tr.L, i).reduce((s, c) => s + c.p, 0) };
});
check('logit lens: final layer says Tokyo; it only appears late', lens.final.text === ' Tokyo' && lens.final.p > 0.3 && lens.first >= 18 && lens.early !== ' Tokyo' && lens.sum <= 1.0001, lens);
check('logit-lens table has one row per layer', lens.rows === 29 && lens.panelTop.includes('Tokyo'), lens);
await page.screenshot({ path: `${shots}e2e-lab-lens.png` });
await page.click('#lenstable td[data-l="20"]'); await sleep(900);
check('clicking a table cell jumps to that layer', await ev(() => Math.abs(neuroscape.lab.layer - 20) < 0.05));
await page.click('#lenstable .x');

// ---- causality example
await ev(() => neuroscape.lab.loadExample('lookahead')); await sleep(600);
const look = await ev(() => {
  const tr = neuroscape.lab.trace, sc = neuroscape.lab.scene, a = tr.tokens.filter((t) => t.text === ' it').map((t) => t.index);
  let minCos = 1, maxD = 0; const p = sc.position(0).clone(), q = p.clone();
  for (let l = 0; l <= tr.L; l++) { minCos = Math.min(minCos, tr.cos(l, a[0], a[1])); sc.layerPosition(a[0], l, p); sc.layerPosition(a[1], l, q); maxD = Math.max(maxD, p.distanceTo(q)); }
  const last = tr.tokens.filter((t) => t.last).map((t) => t.index);
  return { minCos, maxD, lastCos: tr.cos(tr.L, last[0], last[1]) };
});
check('identical prefixes: "it" is the same in both sentences at every layer', look.minCos > 0.9999 && look.maxD < 1e-3 && look.lastCos < 0.999, look);

// ---- raw vs layer-normalised view
const view = await ev(async () => {
  const lab = neuroscape.lab, sc = lab.scene, i = sc.selected; lab.setLayer(20);
  await new Promise((r) => setTimeout(r, 150)); const c = sc.position(i).clone();
  lab.setView('raw'); await new Promise((r) => setTimeout(r, 150)); const r = sc.position(i).clone(); lab.setView('centred');
  return { differ: c.distanceTo(r), caption: document.getElementById('lab-caption').textContent.slice(0, 60) };
});
check('raw and layer-normalised views differ', view.differ > 0.5, view);

// ---- live trace through the server, using the real text box and button
await page.click('#lab-text');
await page.keyboard.type('The pitcher threw the ball\nShe wore a gown to the ball');
await page.click('#lab-run');
await page.waitForFunction(() => neuroscape.lab.trace.meta.title === 'Your text', { timeout: 60000 });
await sleep(1200);
const live = await ev(() => {
  const tr = neuroscape.lab.trace, b = tr.tokens.filter((t) => t.text === ' ball').map((t) => t.index);
  return { title: tr.meta.title, sentences: tr.meta.sentences.map((s) => s.tokens.length), cos0: tr.cos(0, b[0], b[1]), cosL: tr.cos(tr.L, b[0], b[1]),
    lens: tr.lens(tr.L, b[0]).slice(0, 2).map((c) => c.text), option: document.getElementById('lab-example').selectedOptions[0].textContent };
});
check('live trace of typed sentences', live.title === 'Your text' && live.sentences.length === 2 && live.cos0 > 0.9999 && live.cosL < 0.95 && live.option === 'Your text', live);
await page.screenshot({ path: `${shots}e2e-lab-live.png` });

// ---- a sentence longer than the limit is cut, and the lab says so
await ev(() => { const t = document.getElementById('lab-text'); t.value = 'one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five'; t.dispatchEvent(new Event('input', { bubbles: true })); });
await page.click('#lab-run');
await page.waitForFunction(() => neuroscape.lab.trace.meta.sentences.length === 1 && neuroscape.lab.trace.meta.title === 'Your text', { timeout: 60000 });
await sleep(500);
const cut = await ev(() => ({ s: neuroscape.lab.trace.meta.sentences[0], shown: document.querySelector('#labside .sentences').textContent }));
check('long sentences are cut to the limit and labelled', cut.s.truncated === true && cut.s.tokens.length === 24 && cut.shown.includes('cut to the first 24 tokens') && !cut.s.text.includes('twenty-five'), { n: cut.s.tokens.length, t: cut.s.truncated, shown: cut.shown.slice(-60) });

// ---- anything that acts on the Related words tab leaves the lab first (the search box itself is hidden in the lab)
await ev(() => neuroscape.select(neuroscape.u.find('volcano'))); await sleep(3000);
const out = await ev(() => ({ active: neuroscape.lab.active, mode: document.querySelector('#tabs [data-mode].active').dataset.mode, title: neuroscape.u.labels[neuroscape.state.selected],
  cloud: neuroscape.cloud.mesh.visible, tokens: neuroscape.lab.scene.group.visible, tags: neuroscape.labels.groups.tags.length }));
check('choosing a word from inside the lab opens the Related words tab', !out.active && out.mode === 'explore' && out.title === 'volcano' && out.cloud && !out.tokens && out.tags === 0, out);
await page.click('[data-mode=llm]'); await sleep(2400);

// ---- leaving restores the universe
await page.click('[data-mode=explore]'); await sleep(2600);
const back = await ev(() => ({ lab: neuroscape.lab.active, cloud: neuroscape.cloud.mesh.visible, photos: neuroscape.images.mesh.visible, side: document.getElementById('labside').hidden,
  group: neuroscape.lab.scene.group.visible, ctx: document.getElementById('context').hidden }));
check('leaving the lab restores the map', !back.lab && back.cloud && back.photos && back.side && !back.group && back.ctx, back);
await ev(() => neuroscape.select(neuroscape.u.find('dog'))); await sleep(400);
check('choosing a word still works afterwards', await ev(() => neuroscape.u.labels[neuroscape.state.selected] === 'dog' && neuroscape.state.neighbours.length === 8));
await page.click('[data-mode=llm]'); await sleep(2400);
check('re-entering keeps the last trace, and the tab opens the tower', await ev(() => neuroscape.lab.active && neuroscape.lab.trace.meta.title === 'Your text' && neuroscape.lab.kind === 'tower' && document.getElementById('labside').hidden));

const fps = await ev(() => new Promise((res) => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 > 2000) res(n / 2); else requestAnimationFrame(f); }; requestAnimationFrame(f); }));
console.log(JSON.stringify(results, null, 1));
console.log('fps in the lab at dpr 2:', fps);
console.log('live:', JSON.stringify(live));
console.log(logs.slice(0, 20).join('\n') || '(no console errors or warnings)');
await browser.close();

if (Object.values(results).some((r) => r !== 'PASS')) process.exitCode = 1;
