// NeuroScape entry point.

import { loadUniverse } from './data/loader.js';
import { App } from './app.js';
import { Lab } from './lab/lab.js';
import { initSearch } from './ui/search.js';
import { initWords, startFirstLook } from './ui/words.js';
import { initChrome, toast } from './ui/chrome.js';
import { bus, state } from './core/state.js';

// A link with one of these parameters names something on the Related words tab, so it opens that tab.
const WORDS_PARAMS = ['select', 'q', 'fly'];
// Links written for the concept map that this tab replaced. They also open the tab, and nothing else.
const OLD_MAP_PARAMS = ['fusion', 'alpha', 'ride', 'lens', 'layout', 'honesty', 'cat', 'tour'];
// A link with one of these parameters asks for a particular state of the LLM Lab.
const LAB_PARAMS = ['trace', 'floor', 'layer', 'token', 'head', 'cut', 'compare', 'view', 'table', 'paths', 'attn'];

const STATS_URL = 'https://cdn.jsdelivr.net/npm/stats.js@0.17.0/+esm';     // the frame-rate meter of ?debug
const LOADING_FADE_MS = 900;         // the loading screen fades out for this long, then it is removed
const LAB_WAIT_TRIES = 100;          // wait up to 100 x 50 ms for the lab's first example to load
const LAB_WAIT_MS = 50;

const loading = document.getElementById('loading');
const loadBar = document.getElementById('loadbar');
const loadMessage = document.getElementById('loadmsg');

/** Wait for a number of milliseconds. */
function sleep(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

/** Start the app: load the data, build everything, then open what the link asks for. */
async function main() {
  const params = new URLSearchParams(location.search);
  // Only the demo views can be opened by a link.
  for (const name of [...params.keys()]) {
    if (!['mode', 'select', 'floor', 'story', 'play'].includes(name)) params.delete(name);
  }
  if (params.get('mode') !== 'llm' && params.get('mode') !== 'explore') params.delete('mode');
  const data = await loadUniverse(showProgress);
  loadMessage.textContent = `${data.meta.nText.toLocaleString()} concepts · ${data.meta.nImage.toLocaleString()} images`;

  const app = new App(data, document.getElementById('scene'), document.getElementById('labels'));
  app.lab = new Lab(app);
  initChrome(app);
  initSearch(app);
  initWords(app);

  if (params.has('debug')) await addFrameRateMeter();
  window.neuroscape = app;        // handy in the console: neuroscape.select(neuroscape.u.find('dog'))

  // The app opens on the LLM Lab. A link that names something on the Related words tab opens that tab.
  const onMap = linkOpensMap(params);
  app.start({ onMap });
  if (!onMap) app.setMode('llm');
  if (onMap && !namesAWord(params)) startFirstLook(app);
  loading.classList.add('done');
  setTimeout(() => loading.remove(), LOADING_FADE_MS);
  applyDeepLink(app, params);
}

/** Move the loading bar. `fraction` runs from 0 to 1. */
function showProgress(fraction) {
  loadBar.style.width = `${(fraction * 100).toFixed(0)}%`;
}

/** ?debug: a small frames-per-second meter in the bottom left corner. */
async function addFrameRateMeter() {
  const { default: Stats } = await import(STATS_URL);
  const stats = new Stats();
  document.body.appendChild(stats.dom);
  stats.dom.style.cssText = 'position:fixed;left:8px;bottom:8px;z-index:30';
  bus.on('frame', () => stats.update());
}

/** True if the link opens the Related words tab (otherwise the app opens on the LLM Lab). */
function linkOpensMap(params) {
  const mode = params.get('mode');
  if (mode && mode !== 'llm') return true;       // explore, and the old modes fusion, layers and lens
  for (const name of [...WORDS_PARAMS, ...OLD_MAP_PARAMS]) {
    if (params.has(name)) return true;
  }
  if (layerMeansOldMapLayer(params)) return true;
  return false;
}

/** True if the link itself says what the tab should show, so the page must not choose a word. */
function namesAWord(params) {
  for (const name of WORDS_PARAMS) {
    if (params.has(name)) return true;
  }
  return false;
}

/**
 * layer= has two meanings. In a link to the lab (mode=llm, or any other lab parameter such as view= or trace=)
 * it is another word for floor=. On its own it is an old link to the Layers mode of the concept map.
 */
function layerMeansOldMapLayer(params) {
  if (!params.has('layer')) return false;
  if (params.get('mode') === 'llm') return false;
  for (const name of LAB_PARAMS) {
    if (name !== 'layer' && params.has(name)) return false;
  }
  return true;
}

// A URL can open the app in a particular state, e.g.
//   ?floor=9&trace=bank   ?mode=explore   ?select=dog   ?q=underwater research laboratory   ?fly=1
async function applyDeepLink(app, params) {
  try {
    if (params.get('mode')) app.setMode(params.get('mode'));
    if (state.mode === 'llm') {
      await openLab(app.lab, params);
      return;
    }
    await applyWordsLink(app, params);
  } catch (err) {
    toast(err.message);
  }
}

/** The parameters of the Related words tab: select= (a stored word), q= (any phrase), fly=. */
async function applyWordsLink(app, params) {
  if (params.get('select')) {
    const index = app.u.find(params.get('select'));
    if (index >= 0) app.select(index);
  }
  if (params.get('q')) await app.choosePhrase(params.get('q'));
  if (params.has('fly')) app.toggleFly();
}

// Tower (default):  ?trace=capital&floor=24&token=4&compare=1&play=1  or  &story=1     (layer= means the same as floor=;
//                   play= and story= both start the ride with captions)
//                   ?trace=repeat&cut=2-5      the same example with floor 2, head 5 switched off
//                   ?trace=repeat&floor=4&head=11   one attention head instead of the average
// Space view:       ?view=space&trace=capital&layer=24&token=4&attn=1&head=3&paths=all&table=1&play=1
//                   (view=raw or view=centred also open the space view, in that projection)
async function openLab(lab, params) {
  // Links written for the earlier view keep their meaning: its table and its paths only exist there.
  const view = params.get('view');
  const wantsSpaceView = view === 'space' || view === 'raw' || view === 'centred' || params.has('table') || params.get('paths');
  if (wantsSpaceView) lab.setKind('space');

  // the lab loads its first example by itself; wait for it before changing anything
  for (let tries = 0; tries < LAB_WAIT_TRIES && !lab.trace; tries++) await sleep(LAB_WAIT_MS);
  if (params.get('trace') && params.get('trace') !== lab.exampleId) await lab.loadExample(params.get('trace'));

  if (lab.kind === 'space') {
    applySpaceViewLink(lab, params, view);
  } else if (params.get('head')) {
    lab.tower.setHead(Number(params.get('head')) - 1);     // attn= needs nothing: the tower always shows attention
  }
  if (params.get('token')) lab.select(Number(params.get('token')));
  const floor = params.get('floor') ?? params.get('layer');
  if (floor !== null) lab.setLayer(Number(floor));
  if (params.get('cut')) {
    // cut=2-5 switches off head 5 on floor 2 (heads are counted from 1 in links, from 0 in the code)
    const [layer, head] = params.get('cut').split('-').map(Number);
    await lab.removeHead(layer, head - 1);
  }
  if (params.has('compare')) lab.tower.setCompare(true);

  if (params.has('story')) {
    lab.tower.startStory();
  } else if (params.has('play')) {
    lab.play();
  } else if (lab.kind === 'tower' && !hasLabParam(params)) {
    // A plain visit (no link to a particular state): the default example plays by itself, once.
    lab.tower.firstLook();
  }
}

/** The parameters that only the space view of the lab understands. */
function applySpaceViewLink(lab, params, view) {
  if (view === 'raw' || view === 'centred') lab.setView(view);
  if (params.get('paths')) lab.setTrajectories(params.get('paths'));
  if (params.has('attn')) lab.setAttention(true);
  if (params.get('head')) lab.setHead(Number(params.get('head')) - 1);
  if (params.has('table')) {
    lab.lensOpen = true;
    lab.renderLens();
    lab.renderContext();
  }
}

/** True if the link asks for a particular state of the lab. */
function hasLabParam(params) {
  for (const name of LAB_PARAMS) {
    if (params.has(name)) return true;
  }
  return false;
}

main().catch((err) => {
  console.error(err);
  loadMessage.textContent = err.message;
  loadMessage.style.color = '#ff8f8f';
});
