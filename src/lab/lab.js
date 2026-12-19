// LLM Lab controller. Shows real activations of a small causal language model.
//
// The Lab has two views of the same trace:
//   tower  (default) the model's structure as the scene: one floor per layer. Its
//          controller is towerView.js and its scene tower.js.
//   space  the earlier view, kept as it was: tokens placed by one shared 3D projection
//          of their states, with trajectories, attention arcs and the logit-lens table.
//          Its controller is the rest of this file and its scene tokenScene.js.
// This class loads traces, talks to the optional local server, and hands frames, picking
// and selection to whichever view is showing.
//
// Example traces are static files, so this works on a plain static host. If the optional
// local server (pipeline/llm_server.py) is running, any typed sentences can be traced live.
//
// The file has three parts: loading and switching (both views), the actions and the
// frame update of the Space view, and the HTML the Space view writes (the side bar, the
// panel of the selected token, the attention heat map and the logit-lens table).
// In this file a "token" is a token's index in trace.tokens.

import * as THREE from 'three';
import { bus, escapeHtml } from '../core/state.js';
import { DATA_URL } from '../data/loader.js';
import { Picker } from '../interact/picker.js';
import { toast } from '../ui/chrome.js';
import { parseTrace, showToken } from './trace.js';
import { TokenScene, SENTENCE_COLORS } from './tokenScene.js';
import { TowerView } from './towerView.js';

const LLM_URL = new URL('llm/', DATA_URL);                  // the recorded traces
const API_URL = new URL('../../api/', import.meta.url);     // the optional local server
const LOCAL_HOSTS = ['localhost', '127.0.0.1', '[::1]'];    // the server only ever runs on this machine

const PLAY_RATE = 1.25;               // layers per second when the Space view plays
const LAYER_GLIDE = 10;               // how fast the shown layer follows the slider (per second)
const DOUBLE_CLICK_MS = 420;          // two selections of one token within this time count as a double click
const PICK_PIXELS = 7;                // how close to a sphere a click has to be
const NO_SERVER_TOAST_MS = 6500;

// ---- the Space view
const AXIS_LABEL_GAP = 4;             // an axis label sits this far beyond the end of its axis
const LABEL_LIFT = 0.2;               // a token's label sits this share of its sphere's radius above the centre
const FRAME_SMALLEST = 6;             // "fit view" never frames less than this radius
const NEAREST_SHOWN = 6;              // rows in "most similar tokens"
const ATTENTION_SHOWN = 5;            // rows in the attention list
const SPARK_WIDTH = 150;              // size of the small cosine-by-layer chart
const SPARK_HEIGHT = 34;
const SPARK_MARGIN = 3;               // free space above and below its line
const OUTLIER_RATIO = 5;              // a first token this many times longer than the others is called an outlier
const HEAT_COLOR = '120, 229, 215';   // the heat map's colour (red, green, blue)
const HEAT_GAIN = 1.15;               // the heat map is a little brighter than the weight itself
const LENS_SHADE = 0.75;              // the strongest background of a lens-table cell

/** Colour of a sentence in the Space view (the colours repeat after the fourth sentence). */
function sentenceColor(sentence) {
  return SENTENCE_COLORS[sentence % SENTENCE_COLORS.length];
}

/** A small horizontal bar for a value from 0 to 1 (never shorter than 2%, so it can be seen). */
function barHtml(share) {
  const percent = Math.max(2, Math.min(100, share * 100));
  return `<i class="bar" style="width:${percent.toFixed(0)}%"></i>`;
}

/** One button of a group of choices; the one that matches `current` is marked as active. */
function choiceButton(name, value, current, label) {
  const cls = value === current ? 'active' : '';
  return `<button data-${name}="${value}" class="${cls}">${label}</button>`;
}

/** Options for fetch(): send `data` to the server as JSON. */
function jsonPost(data) {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) };
}

/** Why the server refused a request: its own message if it sent one, otherwise the status code. */
async function refusalMessage(response) {
  let body = {};
  try {
    body = await response.json();
  } catch {
    // the answer was not JSON: there is no message to show
  }
  const detail = body.detail;
  if (typeof detail === 'string') return detail;
  return `the server answered ${response.status}`;
}

/** Sorting order: the largest attention weight first. */
function largestWeightFirst(first, second) {
  return second.w - first.w;
}

export class Lab {
  constructor(app) {
    this.app = app;
    this.scene = new TokenScene(app.camera);
    app.scene.add(this.scene.group);
    this.picker = new Picker(this.scene.space, app.camera, app.view, app.canvas);
    this.picker.pixelTolerance = PICK_PIXELS;
    // the Picker asks for the size of a sphere through this function
    this.picker.sphereRadius = (token) => this.scene.radiusOf(token);

    this.kind = 'tower';            // which view is showing: tower | space
    this.tower = new TowerView(this);

    this.active = false;
    this.index = null;              // data/llm/index.json: the list of examples
    this.trace = null;
    this.exampleId = null;          // null while the trace is the viewer's own text
    this.base = null;               // the untouched trace, kept while an intervention on it is shown
    this.baseSentence = 0;          // which of its sentences the intervention was made on
    this.baseCompare = false;       // whether its towers were side by side
    this.server = null;             // { model, ... } when the local server answers
    this.layer = 0;                 // the layer the Space view shows; fractional while it glides
    this.layerTarget = 0;           // the layer it is gliding to
    this.playing = false;
    this.playRate = PLAY_RATE;
    this.centredCos = false;        // show cosines with the layer mean removed
    this.lensOpen = false;          // the logit-lens table is open
    this.busy = false;              // a request to the server is under way
    this._panelKey = '';            // what the panel was last written for
    this.labels = [];

    this.el = document.getElementById('context');
    this.panel = document.getElementById('panel');
    this.side = document.getElementById('labside');
    this.lensEl = document.getElementById('lenstable');

    window.addEventListener('keydown', (event) => this._onKey(event));
  }

  /** Arrow keys in the Space view: left / right change the layer, up / down the attention head. */
  _onKey(event) {
    if (!this.active || this.kind !== 'space' || !this.trace) return;
    if (event.target.matches?.('input, textarea, select')) return;      // typing, not steering
    if (this.app.rig.mode === 'fly') return;                            // the arrow keys fly the camera
    const head = this.scene.attention.head;
    if (event.key === 'ArrowRight') {
      this.stepLayer(1);
    } else if (event.key === 'ArrowLeft') {
      this.stepLayer(-1);
    } else if (event.key === 'ArrowUp') {
      this.setHead(Math.min(this.trace.H - 1, head + 1));
    } else if (event.key === 'ArrowDown') {
      this.setHead(Math.max(-1, head - 1));
    } else {
      return;
    }
    event.preventDefault();
  }

  // ------------------------------------------------------------ enter / exit

  /** The Lab is opened: show the current view and load the list of examples and the first trace. */
  async enter() {
    this.active = true;
    this.app.rig.autoRotate = false;
    this._showKind();
    try {
      if (!this.index) {
        const response = await fetch(new URL('index.json', LLM_URL));
        this.index = await response.json();
      }
      if (!this.trace) await this.loadExample(this.index.examples[0].id);
      else this.renderContext();
    } catch (err) {
      toast(`Could not load the LLM traces: ${err.message}`);
    }
    this.probeServer();
  }

  /** The Lab is closed: its views and its strip of controls go. */
  exit() {
    this.active = false;
    this.playing = false;
    this._hideAll();
    this.el.hidden = true;
  }

  /** Hide both views and everything they have on screen. */
  _hideAll() {
    this.scene.group.visible = false;
    this.tower.setVisible(false);
    this.app.labels.set('tags', []);
    this.lensEl.hidden = true;
    this.panel.hidden = true;
    this.side.hidden = true;
    this.app.canvas.classList.remove('pointing');
  }

  /** Bring up the view named by this.kind (the other one is hidden first). */
  _showKind() {
    this._hideAll();
    if (this.kind === 'tower') {
      this.tower.setVisible(true);
      return;
    }
    this.scene.group.visible = true;
    // the Space view starts from one fixed camera position, looking at a point just below the centre
    this.app.rig.travelToPose(new THREE.Vector3(0, 28, 185), new THREE.Vector3(0, -8, 0), 1.6);
    if (this.trace) this._afterTraceChange();
    else this.renderContext();
  }

  /** Switch between the tower and the space view. The trace is kept. */
  setKind(kind) {
    if (kind !== 'tower' && kind !== 'space') return;
    if (kind === this.kind) return;
    this.kind = kind;
    this.playing = false;
    if (this.active) this._showKind();
    bus.emit('labkind', kind);
  }

  /** Stop a story that is playing. Returns false if none was. */
  stopStory() {
    if (this.kind !== 'tower' || !this.tower.story) return false;
    this.tower.stopStory();
    return true;
  }

  /** Esc: close or stop whatever is in the way. Returns false if there was nothing to do. */
  escape() {
    if (this.kind === 'tower') return this.tower.escape();
    if (this.scene.selected < 0) return false;
    this.select(-1);
    return true;
  }

  /** Put the camera back where the current view starts. */
  resetView() {
    if (this.kind === 'tower') this.tower.overview();
    else this.frame();
  }

  /** Ask whether the local server is running. this.server becomes its answer, or null. */
  async probeServer() {
    // The live server only ever runs on this machine, so do not probe (and log a 404) on a public host.
    if (!LOCAL_HOSTS.includes(location.hostname)) {
      this.server = null;
      return;
    }
    try {
      const response = await fetch(new URL('health', API_URL), { cache: 'no-store' });
      this.server = response.ok ? await response.json() : null;
      if (!this.server?.ok) this.server = null;
    } catch {
      this.server = null;
    }
    bus.emit('labserver', this.server);
    if (this.active) this.renderContext();
  }

  // ------------------------------------------------------------------ traces

  /** Load one of the recorded examples (data/llm/<id>.nst) and show it. */
  async loadExample(id) {
    const response = await fetch(new URL(`${id}.nst`, LLM_URL));
    if (!response.ok) throw new Error(`trace "${id}" not found`);
    this.exampleId = id;
    this.setTrace(parseTrace(await response.arrayBuffer()));
  }

  /** The entry of the current example in data/llm/index.json. Typed text has none. */
  exampleEntry() {
    if (!this.index) return undefined;
    return this.index.examples.find((example) => example.id === this.exampleId);
  }

  /** Interventions recorded for the current example: these work without the server. */
  recorded() {
    return this.exampleEntry()?.interventions ?? [];
  }

  /**
   * Switch one attention head off at one layer (layer 1..L, head 0-based) for one sentence
   * of the untouched trace, and show the model's changed run in front of a faint copy of
   * the original. Recordings exist for the first sentence of each example only; anything
   * else is computed by the local server.
   */
  async removeHead(layer, head, sentence = 0) {
    if (this.busy || !this.trace) return false;
    const base = this.base ?? this.trace;
    const recording = this._recordedRemoval(layer, head, sentence);
    if (!recording && !this.server) {
      this._explainNoServer();
      return false;
    }
    this.busy = true;
    try {
      const response = await this._requestRemoval(recording, base, sentence, layer, head);
      if (!response.ok) throw new Error(await refusalMessage(response));
      // what was on screen is remembered, so that resetIntervention() can bring it back
      const floor = this.tower.floor;
      const compare = this.base ? this.baseCompare : this.tower.compare;
      this.setTrace(parseTrace(await response.arrayBuffer()), base);
      this.baseSentence = sentence;
      this.baseCompare = compare;
      if (this.kind === 'tower') this.tower.setFloor(Math.max(floor, layer));
      return true;
    } catch (err) {
      toast(`Could not remove that head: ${err.message}`);
      return false;
    } finally {
      this.busy = false;
      this.renderContext();
    }
  }

  /** The recording of this removal, if there is one (only the first sentence has recordings). */
  _recordedRemoval(layer, head, sentence) {
    if (sentence !== 0) return undefined;
    return this.recorded().find((entry) => entry.layer === layer && entry.head === head);
  }

  /** Fetch the changed run: the recorded file if there is one, otherwise the local server runs the model again. */
  _requestRemoval(recording, base, sentence, layer, head) {
    if (recording) return fetch(new URL(recording.file, LLM_URL));
    const request = { sentence: base.sentence(sentence).text, layer, head };
    return fetch(new URL('intervene', API_URL), jsonPost(request));
  }

  /** Tell the viewer why a head cannot be removed without the local server, and which removals can still be shown. */
  _explainNoServer() {
    const names = [];
    for (const entry of this.recorded()) {
      names.push(`floor ${entry.layer} head ${entry.head + 1}`);
    }
    const list = names.join(', ');
    if (list) {
      toast(`Without the local server only recorded removals can be shown, on the first sentence: ${list}.`, NO_SERVER_TOAST_MS);
    } else {
      toast('Removing a head here needs the local server.', NO_SERVER_TOAST_MS);
    }
  }

  /** Back to the untouched run. */
  resetIntervention() {
    if (!this.base) return;
    const floor = this.tower.floor;
    const compare = this.baseCompare;
    const sentence = this.baseSentence;
    this.setTrace(this.base);
    if (this.kind !== 'tower') return;
    // the sentence that was changed must be on screen again
    if (compare || sentence > 0) this.tower.setCompare(true, Math.max(1, sentence));
    this.tower.select(this.trace.lastOf(sentence));
    this.tower.setFloor(floor);
  }

  /** Trace the given sentences live through the local server. */
  async runCustom(sentences) {
    if (this.busy) return;
    this.busy = true;
    this.renderContext();
    try {
      const response = await fetch(new URL('trace', API_URL), jsonPost({ sentences }));
      if (!response.ok) throw new Error(await refusalMessage(response));
      this.exampleId = null;
      this.setTrace(parseTrace(await response.arrayBuffer()));
    } catch (err) {
      toast(`Could not trace that: ${err.message}`);
    } finally {
      this.busy = false;
      this.renderContext();
    }
  }

  /** Show a trace. `base` is the untouched trace when `trace` is an intervention on it. */
  setTrace(trace, base = null) {
    this.trace = trace;
    this.base = base;
    this.scene.setTrace(trace);
    this.tower.setTrace(trace);
    // An example marked "twoRows" is shown in the tower as its first two sentences only,
    // as two rows, from the start. Its trace file still holds every sentence.
    const twoRows = this.exampleEntry()?.twoRows === true;
    this.tower.sentenceLimit = twoRows ? 2 : Infinity;
    if (twoRows && !trace.intervention) this.tower.setCompare(true, 1);
    this.layer = 0;
    this.layerTarget = 0;
    this.playing = false;
    if (this.kind === 'space') this._afterTraceChange();
    // (the tower makes its own default selection: the last token of the first sentence)
    this.scene.selected = this._startToken(trace);
    this._panelKey = '';
    if (this.kind === 'space') this.renderLens();
  }

  /**
   * The token the Space view starts on: the token the example is about (its last
   * occurrence in the first sentence), or else the last token of the first sentence.
   */
  _startToken(trace) {
    const focus = trace.meta.focus;
    let chosen;
    if (focus) {
      for (const token of trace.tokens) {
        if (token.text === focus && token.sentence === 0) chosen = token;       // a later one replaces an earlier one
      }
    } else {
      chosen = focus;                 // null or undefined: the example names no token
    }
    if (chosen === null || chosen === undefined) {
      chosen = trace.tokens.find((token) => token.sentence === 0 && token.last);
    }
    return chosen ? chosen.index : -1;
  }

  /** Space view: make the labels of a new trace (one per token, one per axis) and write the page again. */
  _afterTraceChange() {
    const trace = this.trace;
    this.labels = [];
    for (const token of trace.tokens) {
      this.labels.push({ pos: [0, 0, 0], text: showToken(token.text), cls: 'tok', color: sentenceColor(token.sentence) });
    }
    // each axis label says how much of the variance of the states that axis shows
    const percent = [];
    for (const share of trace.meta.explained) {
      percent.push(`${(share * 100).toFixed(0)}%`);
    }
    const far = this.scene.axisLength + AXIS_LABEL_GAP;
    this.labels.push(
      { pos: [far, 0, 0], text: `axis 1 · ${percent[0]}`, cls: 'axis' },
      { pos: [0, far, 0], text: `axis 2 · ${percent[1]}`, cls: 'axis' },
      { pos: [0, 0, far], text: `axis 3 · ${percent[2]}`, cls: 'axis' },
    );
    this.app.labels.set('tags', this.labels);
    this._panelKey = '';
    this.renderContext();
    this.renderLens();
  }

  // ----------------------------------------------------------------- actions

  /** Go to a layer. In the Space view `animate` glides there instead of jumping. */
  setLayer(layer, animate = false) {
    if (this.kind === 'tower') {
      this.tower.setFloor(layer, { animate });
      return;
    }
    this.layerTarget = Math.min(this.trace.L, Math.max(0, layer));
    if (!animate) this.layer = this.layerTarget;
    this.playing = false;
  }

  /** One layer up (+1) or down (-1), gliding. */
  stepLayer(step) {
    this.setLayer(Math.round(this.layerTarget) + step, true);
  }

  /** Play / pause: run through the layers from the bottom to the top. `rate` is in layers per second. */
  play(rate = PLAY_RATE) {
    if (this.kind === 'tower') {
      this.tower.play(rate);
      return;
    }
    if (this.playing) {
      this.playing = false;
      return;
    }
    this.playRate = rate;
    // already at the top: start again from the bottom
    if (this.layerTarget >= this.trace.L - 1e-3) {
      this.layer = 0;
      this.layerTarget = 0;
    }
    this.playing = true;
  }

  /** Space view: choose the projection, 'centred' or 'raw'. */
  setView(mode) {
    this.scene.mode = mode;
    this.renderContext();
  }

  /** Space view: choose which trajectories are drawn, 'selected' or 'all'. */
  setTrajectories(mode) {
    this.scene.trajMode = mode;
    this.renderContext();
  }

  /** Space view: attention arcs on or off. */
  setAttention(on) {
    this.scene.attention.on = on;
    this._panelKey = '';
    this.renderContext();
  }

  /** Space view: choose the attention head (0-based; -1 = the mean of all heads). */
  setHead(head) {
    this.scene.attention.head = head;
    this._panelKey = '';
    this.renderContext();
  }

  /** Space view: show cosines with the layer mean removed (true) or as they are (false). */
  setCentredCos(on) {
    this.centredCos = on;
    this._panelKey = '';
    this.renderContext();
  }

  /** Select a token (-1 = nothing). In the Space view, selecting the same token twice quickly zooms to its sentence. */
  select(token) {
    if (this.kind === 'tower') {
      this.tower.select(token);
      return;
    }
    const now = performance.now();
    const sinceLast = now - (this._selectedAt ?? 0);
    const again = token >= 0 && token === this.scene.selected && sinceLast < DOUBLE_CLICK_MS;
    this._selectedAt = now;
    this.scene.selected = token;
    this._panelKey = '';
    this.renderLens();
    if (again) this.frame(this.trace.tokens[token].sentence);       // double click: zoom to that sentence
  }

  /**
   * Move the camera to fit one sentence (or, with no argument, every token that is on scale).
   * The camera keeps its direction and looks at the middle of those tokens, from a distance
   * that grows with how far the furthest of them is from that middle.
   */
  frame(sentence = -1) {
    const trace = this.trace;
    const scene = this.scene;
    if (!trace) return;
    const wanted = [];
    for (const token of trace.tokens) {
      const inSentence = sentence < 0 || token.sentence === sentence;
      if (!scene.offScale[token.index] && inSentence) wanted.push(token);
    }
    if (wanted.length === 0) return;

    const centre = new THREE.Vector3();
    const point = new THREE.Vector3();
    for (const token of wanted) {
      centre.add(scene.position(token.index, point));
    }
    centre.multiplyScalar(1 / wanted.length);
    let radius = FRAME_SMALLEST;
    for (const token of wanted) {
      radius = Math.max(radius, centre.distanceTo(scene.position(token.index, point)));
    }
    const direction = this.app.camera.position.clone().sub(centre).normalize();
    const cameraPosition = centre.clone().addScaledVector(direction, radius * 2.7 + 10);
    this.app.rig.travelToPose(cameraPosition, centre, 1.3);
  }

  /** The pointer is over a token (-1 = over nothing). */
  hover(token) {
    if (this.kind === 'tower') {
      this.tower.hover(token);
      return;
    }
    this.scene.hovered = token;
    this.app.canvas.classList.toggle('pointing', token >= 0);
  }

  /** What is under the pointer: a token index in the space view, { token, layer } or null in the tower. */
  pick(x, y) {
    if (this.kind === 'tower') return this.tower.pick(x, y);
    return this.picker.pick(x, y);
  }

  // ------------------------------------------------------------------- frame

  /** Once per frame. */
  update(dt, time) {
    if (!this.trace) return;
    if (this.kind === 'tower') {
      this.tower.update(dt, time);
      return;
    }
    this._advanceLayer(dt);
    this.scene.layer = this.layer;
    this.scene.update(dt, time);
    this._placeLabels();

    // the panel is written again only when what it shows has changed
    const scene = this.scene;
    const wholeLayer = Math.round(this.layer);
    const key = `${wholeLayer}|${scene.selected}|${scene.attention.on}|${scene.attention.head}|${this.centredCos}`;
    if (key !== this._panelKey) {
      this._panelKey = key;
      this.renderPanel();
      this.markLensRow();
    }
    this.syncReadouts();
  }

  /** Move the shown layer: playing pushes the target up, and the shown layer glides after the target. */
  _advanceLayer(dt) {
    const top = this.trace.L;
    if (this.playing) {
      this.layerTarget = Math.min(top, this.layerTarget + dt * (this.playRate ?? PLAY_RATE));
      if (this.layerTarget >= top) this.playing = false;
    }
    // Each frame the shown layer covers a part of the distance that is left. The part is
    // 1 - e^(-dt * 10), which gives the same glide whatever the frame rate is.
    const part = 1 - Math.exp(-dt * LAYER_GLIDE);
    this.layer += (this.layerTarget - this.layer) * part;
    if (Math.abs(this.layerTarget - this.layer) < 1e-3) this.layer = this.layerTarget;
  }

  /** The labels follow the tokens, and their look says what each token is right now. */
  _placeLabels() {
    const scene = this.scene;
    let twins = null;
    if (scene.selected >= 0) twins = new Set(this.trace.twins(scene.selected));
    for (let token = 0; token < this.trace.N; token++) {
      const label = this.labels[token];
      label.pos[0] = scene.cur[token * 3];
      label.pos[1] = scene.cur[token * 3 + 1] + scene.radius[token] * LABEL_LIFT;
      label.pos[2] = scene.cur[token * 3 + 2];
      label.cls = this._labelClass(token, twins);
    }
  }

  /** CSS classes of a token's label: selected, the same word elsewhere, off scale, under the pointer, or plain. */
  _labelClass(token, twins) {
    const scene = this.scene;
    if (token === scene.selected) return 'tok sel';
    if (twins?.has(token)) return 'tok twin';
    if (scene.offScale[token]) return 'tok off';
    if (token === scene.hovered) return 'tok twin';
    return 'tok';
  }

  // --------------------------------------------------------------- context UI

  /** Write the controls of the current view: for the Space view the side bar and the layer slider. */
  renderContext() {
    if (!this.active) return;
    if (this.kind === 'tower') {
      this.tower.render();
      return;
    }
    if (!this.trace) {
      this.el.innerHTML = '<div class="row muted">Loading model activations…</div>';
      this.el.hidden = false;
      return;
    }
    this._renderSide();
    this._renderLayerBar();
    this._wireContext();
    this.syncReadouts(true);
  }

  /** The left side bar: what is being shown and how. */
  _renderSide() {
    const trace = this.trace;
    const scene = this.scene;
    const attentionState = scene.attention.on ? 'on' : 'off';
    const viewButtons = choiceButton('view', 'centred', scene.mode, 'Adjusted scale') + choiceButton('view', 'raw', scene.mode, 'Original scale');
    const pathButtons = choiceButton('traj', 'selected', scene.trajMode, 'Path: selected') + choiceButton('traj', 'all', scene.trajMode, 'all');
    const lensButton = choiceButton('lens', 'toggle', this.lensOpen ? 'toggle' : '', 'Guesses by layer');
    const attentionButtons = choiceButton('attn', 'off', attentionState, 'Off') + choiceButton('attn', 'on', attentionState, 'On');
    const headDisabled = scene.attention.on ? '' : 'disabled';
    this.side.innerHTML = `
      <h3>Space view</h3>
      <p>Each dot is a token: a word or part of a word. Colors show which sentence it belongs to.</p>
      <p>Press Play to follow the dots through the model’s layers. Click a dot to explore it. Nearby dots have similar model states, but this 3D map only shows part of the picture.</p>
      <h3>Example</h3>
      <select id="lab-example">${this._exampleOptions()}</select>
      <div class="sentences">${this._sentenceLegend()}</div>
      <details><summary>About this example</summary><p>${escapeHtml(trace.meta.note || '')}</p></details>
      <h3>View</h3>
      <div class="opts">
        <span class="seg" title="How each layer is placed in the shared projection">${viewButtons}</span>
        <span class="seg" title="Trajectories through the layers">${pathButtons}</span>
        <span class="seg">${lensButton}</span>
        <span class="seg"><button id="lab-frame" title="Fit every token in view. Double-click a token to zoom to its sentence.">Fit view</button></span>
        <span class="seg"><button id="lab-tower" title="Back to the tower: one floor per layer">Tower view</button></span>
      </div>
      <h3>Attention links</h3>
      <div class="opts">
        <span class="seg">${attentionButtons}</span>
        <select id="lab-head" ${headDisabled} aria-label="Attention head">${this._headOptions()}</select>
      </div>
      <h3>Your text</h3>
      ${this._ownTextHtml()}
      <details><summary>How this map is made</summary><p class="small" id="lab-caption"></p>
      <p class="small">${escapeHtml(trace.meta.model)} · ${trace.L} layers · ${trace.H} heads · ${trace.meta.dim} dimensions. Every value shown comes from a real forward pass.</p></details>`;
    this.side.hidden = false;
  }

  /** The choices of the example menu. Typed text is not an example, so it gets an entry of its own. */
  _exampleOptions() {
    const examples = this.index?.examples ?? [];
    let html = '';
    for (const example of examples) {
      const selected = example.id === this.exampleId ? ' selected' : '';
      html += `<option value="${escapeHtml(example.id)}"${selected}>${escapeHtml(example.title)}</option>`;
    }
    if (!this.exampleId) html += '<option value="" selected>Your text</option>';
    return html;
  }

  /** The choices of the attention-head menu: the mean of all heads, then every head. */
  _headOptions() {
    let html = '<option value="-1">all heads (mean)</option>';
    for (let head = 0; head < this.trace.H; head++) {
      const selected = head === this.scene.attention.head ? ' selected' : '';
      html += `<option value="${head}"${selected}>head ${head + 1}</option>`;
    }
    return html;
  }

  /** The sentences of the trace, each with a dot in its colour. */
  _sentenceLegend() {
    const sentences = this.trace.meta.sentences;
    let html = '';
    for (let sentence = 0; sentence < sentences.length; sentence++) {
      const info = sentences[sentence];
      let cutNote = '';
      if (info.truncated) {
        cutNote = ' <small style="color:var(--warn)">(cut to the first ' + info.tokens.length + ' tokens)</small>';
      }
      html += `<span class="sent"><span class="dot" style="color:${sentenceColor(sentence)}"></span>${escapeHtml(info.text)}${cutNote}</span>`;
    }
    return html;
  }

  /** The "Your text" part: a text box and a button if the local server is there, otherwise how to start it. */
  _ownTextHtml() {
    if (!this.server) {
      return '<p>The examples above are recorded runs. To trace your own sentences, start the local server and open the address it prints:</p><p><code>cd pipeline &amp;&amp; uv run python llm_server.py</code></p>';
    }
    const disabled = this.busy ? ' disabled' : '';
    const label = this.busy ? 'Running…' : 'Run the model';
    return `<textarea id="lab-text" rows="3" spellcheck="false" placeholder="Enter up to ${this.server.maxSentences} sentences, one per line."></textarea><button id="lab-run" class="primary"${disabled}>${label}</button>`;
  }

  /** The bottom bar: the layer slider and the play button. */
  _renderLayerBar() {
    this.el.innerHTML = `
      <div class="row">
        <label>Layer</label>
        <input type="range" id="lab-layer" min="0" max="${this.trace.L}" step="0.01" value="${this.layer}" aria-label="Transformer layer">
        <span class="title" id="lab-layer-n"></span>
        <button id="lab-play" class="primary"></button>
      </div>`;
    this.el.hidden = false;
  }

  /** One control of the Space view, looked for in the side bar first and then in the bottom bar. */
  _control(selector) {
    return this.side.querySelector(selector) ?? this.el.querySelector(selector);
  }

  /** Connect the controls that were just written to the actions they stand for. */
  _wireContext() {
    const textBox = this._control('#lab-text');
    if (textBox) {
      // the page is written again often: what was typed is kept and put back
      textBox.value = this._typed ?? '';
      textBox.addEventListener('input', (event) => { this._typed = event.target.value; });
    }
    this._control('#lab-example').addEventListener('change', (event) => this._chooseExample(event.target.value));
    this._control('#lab-layer').addEventListener('input', (event) => this.setLayer(Number(event.target.value)));
    this._control('#lab-play').addEventListener('click', () => this.play());
    this._control('#lab-frame').addEventListener('click', () => this.frame());
    this._control('#lab-tower').addEventListener('click', () => this.setKind('tower'));
    for (const button of this.side.querySelectorAll('[data-view]')) {
      button.addEventListener('click', () => this.setView(button.dataset.view));
    }
    for (const button of this.side.querySelectorAll('[data-traj]')) {
      button.addEventListener('click', () => this.setTrajectories(button.dataset.traj));
    }
    for (const button of this.side.querySelectorAll('[data-attn]')) {
      button.addEventListener('click', () => this.setAttention(button.dataset.attn === 'on'));
    }
    this._control('[data-lens]').addEventListener('click', () => this._toggleLens());
    this._control('#lab-head').addEventListener('change', (event) => this.setHead(Number(event.target.value)));
    this._control('#lab-run')?.addEventListener('click', () => this._runTypedText());
  }

  /** The example menu was changed. (The entry "Your text" has no id and does nothing.) */
  _chooseExample(id) {
    if (!id) return;
    this.loadExample(id).catch((err) => toast(err.message));
  }

  /** Open the logit-lens table, or close it if it is open. */
  _toggleLens() {
    this.lensOpen = !this.lensOpen;
    this.renderLens();
    this.renderContext();
  }

  /** Close the logit-lens table. */
  _closeLens() {
    this.lensOpen = false;
    this.renderLens();
    this.renderContext();
  }

  /** "Run the model": send the typed lines to the local server, one sentence per line. */
  _runTypedText() {
    const lines = [];
    for (const line of this._control('#lab-text').value.split('\n')) {
      const trimmed = line.trim();
      if (trimmed) lines.push(trimmed);
    }
    if (lines.length === 0) {
      toast('Type at least one sentence.');
      return;
    }
    this.runCustom(lines.slice(0, this.server.maxSentences));
  }

  /** Keep the slider, the layer name and the play button in step with the state. `force` also writes the caption. */
  syncReadouts(force = false) {
    const trace = this.trace;
    const range = this.el.querySelector('#lab-layer');
    if (!trace || !range) return;
    if (document.activeElement !== range) range.value = this.layer;      // not while the viewer is dragging it
    const wholeLayer = Math.round(this.layer);
    const layerName = wholeLayer === 0 ? 'embeddings' : `layer ${wholeLayer}`;
    const layerText = `${layerName} / ${trace.L}`;
    const layerLabel = this.el.querySelector('#lab-layer-n');
    if (layerLabel.textContent !== layerText) layerLabel.textContent = layerText;
    const playButton = this.el.querySelector('#lab-play');
    const playText = this.playing ? 'Pause' : `Play 0 → ${trace.L}`;
    if (playButton.textContent !== playText) playButton.textContent = playText;
    if (force) this.side.querySelector('#lab-caption').textContent = this._captionText();
  }

  /** The small print under the controls: what the projection is and what it leaves out. */
  _captionText() {
    let explained = 0;                // share of the variance that the three axes show together
    for (const share of this.trace.meta.explained) {
      explained += share;
    }
    let how = 'Layer-normalised view: each layer is centred and scaled as a whole; its axes never rotate.';
    if (this.scene.mode === 'raw') {
      how = 'Raw view: no per-layer adjustment, so you see the residual stream drift and grow.';
    }
    return `All layers and sentences share one projection (3 fixed axes, ${(explained * 100).toFixed(0)}% of the variance). ${how} Between whole layers the motion is interpolation for the eye only.${this._firstTokenNote()}`;
  }

  /**
   * One more sentence for the caption: where the first position is an outlier in THIS
   * trace, from its recorded norms. The norm of a state is its length. For every layer the
   * mean norm of the first tokens is divided by the mean norm of all other tokens; the
   * layers where that ratio is above 5 are named, with the largest ratio found.
   */
  _firstTokenNote() {
    const trace = this.trace;
    if (!trace.meta.fitExcludesFirst) return '';
    const firstTokens = [];
    for (const token of trace.tokens) {
      if (token.pos === 0) firstTokens.push(token);
    }
    const outlierLayers = [];
    let largestRatio = 0;
    for (let layer = 0; layer <= trace.L; layer++) {
      let sum = 0;
      for (const token of firstTokens) {
        sum += trace.norm(layer, token.index);
      }
      const ratio = sum / firstTokens.length / trace.meanNorm(layer);
      if (ratio > OUTLIER_RATIO) {
        outlierLayers.push(layer);
        largestRatio = Math.max(largestRatio, ratio);
      }
    }
    if (outlierLayers.length === 0) return ' The first token of each sentence is left out when fitting the axes.';
    const firstLayer = outlierLayers[0];
    const lastLayer = outlierLayers[outlierLayers.length - 1];
    return ` In layers ${firstLayer} to ${lastLayer} the first token of each sentence has a norm up to ${Math.round(largestRatio)} times the others; it is left out when fitting the axes and drawn small at the edge when off-scale.`;
  }

  // ----------------------------------------------------------------- panel UI

  /** Write the panel of the selected token: attention, logit lens, the same word elsewhere, nearest tokens. */
  renderPanel() {
    const trace = this.trace;
    const scene = this.scene;
    const selected = scene.selected;
    if (!this.active || !trace) return;
    if (selected < 0) {
      this.panel.hidden = true;
      return;
    }
    const layer = Math.round(this.layer);
    const token = trace.tokens[selected];
    const sentenceLength = trace.sentence(token.sentence).tokens.length;
    const where = layer === 0 ? 'before the first layer' : `after layer ${layer}`;
    const norm = trace.norm(layer, selected).toFixed(1);
    const meanNorm = trace.meanNorm(layer).toFixed(1);
    let offScaleNote = '';
    if (scene.offScale[selected]) {
      offScaleNote = '<p style="color:var(--warn)">Too far from the rest to draw to scale: shown at the edge.</p>';
    }
    const cosButtonValue = this.centredCos ? 'raw' : 'centred';
    const cosButtonText = this.centredCos ? 'Showing: layer mean removed' : 'Showing: raw cosine';
    const cosNote = this.centredCos ? ' The mean state of this layer (over the tokens shown) is subtracted first.' : '';

    this.panel.innerHTML = `
      <button class="x" aria-label="Close">×</button>
      <h2>${escapeHtml(showToken(token.text))}</h2>
      <div class="cat"><span class="dot" style="color:${sentenceColor(token.sentence)}"></span>sentence ${token.sentence + 1}, position ${token.pos + 1} of ${sentenceLength} · ${where}</div>
      <details><summary>Token measurements</summary><p>State norm ${norm} (others average ${meanNorm})</p></details>
      ${offScaleNote}
      ${this._attentionHtml(layer)}
      <h3>Next-token guesses</h3>
      ${this._lensHtml(layer)}
      ${this._twinsHtml(layer)}
      <h3>Similar tokens at this layer</h3><p class="small">Closer to 1 means more similar.</p>${this._nearestHtml(layer)}
      <details><summary>Similarity settings</summary><div class="actions"><button data-cos="${cosButtonValue}">${cosButtonText} · switch</button></div>
      <p class="small">Similarity is the cosine between ${trace.meta.dim}-dimensional hidden states, not distance in the 3D view.${cosNote}</p></details>`;
    this.panel.hidden = false;
    this._wirePanel();
    this.drawHeatmap();
  }

  /** Connect the panel that was just written: its close button, its rows (click selects, hover marks) and the cosine switch. */
  _wirePanel() {
    this.panel.querySelector('.x').addEventListener('click', () => this.select(-1));
    for (const row of this.panel.querySelectorAll('[data-i]')) {
      const token = Number(row.dataset.i);
      row.addEventListener('click', () => this.select(token));
      row.addEventListener('mouseenter', () => this.hover(token));
      row.addEventListener('mouseleave', () => this.hover(-1));
    }
    this.panel.querySelector('[data-cos]').addEventListener('click', () => this.setCentredCos(!this.centredCos));
  }

  /**
   * Panel, logit lens: the model's top guesses for the next token if it were read out at
   * this layer, and how likely it finds the token that really comes next.
   */
  _lensHtml(layer) {
    const trace = this.trace;
    const selected = this.scene.selected;
    const token = trace.tokens[selected];
    const actual = token.last ? null : trace.tokens[selected + 1];        // the token that really follows
    let rows = '';
    for (const guess of trace.lens(layer, selected)) {
      const hit = actual && guess.text === actual.text;
      const hitClass = hit ? ' hit' : '';
      const color = hit ? '#5ef0c8' : 'var(--purple)';
      const text = escapeHtml(showToken(guess.text));
      const percent = (guess.p * 100).toFixed(1);
      rows += `<div class="nb static${hitClass}" style="color:${color}"><span class="dot"></span><span class="l">${text}</span><span class="s">${percent}%</span>${barHtml(guess.p)}</div>`;
    }
    let note = 'An early estimate from this layer, not the final prediction.';
    if (layer === trace.L) note = 'This is the model’s real output.';
    else if (layer === 0) note = 'Before the first layer: these are not predictions yet.';
    let actualLine = '';
    if (actual) {
      const text = escapeHtml(showToken(actual.text));
      const percent = (trace.nextProb(layer, selected) * 100).toFixed(1);
      actualLine = `<p>The sentence continues with <b style="color:var(--text)">${text}</b>: ${percent}% at this layer.</p>`;
    }
    return `${rows}<p>${note}</p>${actualLine}`;
  }

  /** Panel, same token in other places: one row each, with a small chart of the cosine over all layers. */
  _twinsHtml(layer) {
    const trace = this.trace;
    const selected = this.scene.selected;
    const twins = trace.twins(selected);
    if (twins.length === 0) return '';
    let rows = '';
    for (const twin of twins) {
      const sentence = trace.tokens[twin].sentence;
      const cosine = trace.cos(layer, selected, twin, this.centredCos).toFixed(2);
      rows += `<div class="twin" data-i="${twin}"><span class="dot" style="color:${sentenceColor(sentence)}"></span>
        <span class="where">sentence ${sentence + 1}</span>${this._sparkline(selected, twin, layer)}<span class="s">${cosine}</span></div>`;
    }
    return `<h3>Same token, different sentences</h3>${rows}<p>These lines show how similarity changes across layers. Different surrounding words can change the same token’s state.</p>`;
  }

  /**
   * A small line chart (SVG): the cosine similarity of two tokens on every layer, with a
   * vertical line at the current layer. x runs from layer 0 on the left to layer L on the
   * right; y is the cosine, 1 at the top and 0 (or less) at the bottom.
   */
  _sparkline(tokenA, tokenB, currentLayer) {
    const trace = this.trace;
    const width = SPARK_WIDTH;
    const height = SPARK_HEIGHT;
    const points = [];
    for (let layer = 0; layer <= trace.L; layer++) {
      const cosine = Math.max(0, trace.cos(layer, tokenA, tokenB, this.centredCos));
      const x = (layer / trace.L * width).toFixed(1);
      const y = (height - SPARK_MARGIN - cosine * (height - 2 * SPARK_MARGIN)).toFixed(1);
      points.push(`${x},${y}`);
    }
    const nowX = (currentLayer / trace.L * width).toFixed(1);
    const curve = `<polyline points="${points.join(' ')}" fill="none" stroke="#78e5d7" stroke-width="1.6"/>`;
    const marker = `<line x1="${nowX}" x2="${nowX}" y1="0" y2="${height}" stroke="#b4a2ff" stroke-width="1.6"/>`;
    return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" role="img" aria-label="Cosine similarity by layer">${curve}${marker}</svg>`;
  }

  /** Panel, nearest tokens at this layer: the tokens whose states are most like the selected one's. */
  _nearestHtml(layer) {
    const trace = this.trace;
    let rows = '';
    for (const near of trace.nearest(layer, this.scene.selected, NEAREST_SHOWN, this.centredCos)) {
      const token = trace.tokens[near.i];
      const color = sentenceColor(token.sentence);
      const text = escapeHtml(showToken(token.text));
      const place = `s${token.sentence + 1}·${token.pos + 1}`;           // sentence · position
      const cosine = near.s.toFixed(2);
      const bar = barHtml(Math.max(0, near.s));
      rows += `<div class="nb" data-i="${near.i}" style="color:${color}"><span class="dot"></span><span class="l">${text} <small>${place}</small></span><span class="s">${cosine}</span>${bar}</div>`;
    }
    return rows;
  }

  /** Panel, attention: the tokens the selected token looks at most, and room for the heat map. Empty when attention is off. */
  _attentionHtml(layer) {
    const trace = this.trace;
    const scene = this.scene;
    if (!scene.attention.on) return '';
    const row = scene.attentionRow();
    if (!row) return '<h3>Attention</h3><p>Embeddings (layer 0) come before any attention. Move the slider to layer 1 or later.</p>';

    const color = sentenceColor(trace.tokens[scene.selected].sentence);
    const strongest = [...row].sort(largestWeightFirst).slice(0, ATTENTION_SHOWN);
    let rows = '';
    for (const entry of strongest) {
      const token = trace.tokens[entry.i];
      const text = escapeHtml(showToken(token.text));
      const itself = entry.i === scene.selected ? ', itself' : '';
      const percent = (entry.w * 100).toFixed(0);
      rows += `<div class="nb" data-i="${entry.i}" style="color:${color}"><span class="dot"></span><span class="l">${text} <small>position ${token.pos + 1}${itself}</small></span><span class="s">${percent}%</span>${barHtml(entry.w)}</div>`;
    }
    const which = scene.attention.head < 0 ? `mean of ${trace.H} heads` : `head ${scene.attention.head + 1}`;
    return `<h3>Attention · layer ${layer}, ${which}</h3>
          <p>Where this token looks when layer ${layer} builds its new state. A token can only look at itself and earlier tokens.</p>${rows}
          <canvas id="lab-heat" width="252" height="252" aria-label="Attention matrix of the sentence"></canvas>
          <p id="lab-heat-tip" class="small">Rows look at columns. The outlined row is this token.</p>`;
  }

  /**
   * Draw the attention of the whole sentence as a square picture: one small square per
   * (row, column), brighter the more the row's token looks at the column's token. Only the
   * lower-left half is filled, because a token cannot look at later tokens.
   */
  drawHeatmap() {
    const canvas = this.panel.querySelector('#lab-heat');
    if (!canvas) return;
    const trace = this.trace;
    const scene = this.scene;
    const token = trace.tokens[scene.selected];
    const matrix = trace.attention(token.sentence, Math.round(this.layer), scene.attention.head);
    if (!matrix) return;
    const length = matrix.T;
    const cell = Math.floor(canvas.width / length);            // side of one small square, in pixels
    const size = cell * length;

    const context = canvas.getContext('2d');
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = '#0c1322';
    context.fillRect(0, 0, size, size);
    for (let row = 0; row < length; row++) {
      for (let column = 0; column <= row; column++) {
        const weight = matrix.data[row * length + column];
        context.fillStyle = `rgba(${HEAT_COLOR}, ${Math.min(1, weight * HEAT_GAIN).toFixed(3)})`;
        context.fillRect(column * cell + 0.5, row * cell + 0.5, cell - 1, cell - 1);
      }
    }
    // outline the row of the selected token
    context.strokeStyle = '#b4a2ff';
    context.lineWidth = 2;
    context.strokeRect(1, token.pos * cell + 1, size - 2, cell - 2);

    // what the mouse handlers need to know about this picture
    const map = { canvas, matrix, cell, sentence: trace.sentence(token.sentence), tip: this.panel.querySelector('#lab-heat-tip') };
    canvas.onmousemove = (event) => this._heatmapMove(event, map);
    canvas.onclick = (event) => this._heatmapClick(event, map);
  }

  /**
   * The row and column of the heat map under the pointer. The canvas may be shown at
   * another size than it is drawn, so the pointer's place is first scaled to canvas pixels.
   */
  _heatmapCell(event, map) {
    const rect = map.canvas.getBoundingClientRect();
    const column = Math.floor((event.clientX - rect.left) / rect.width * map.canvas.width / map.cell);
    const row = Math.floor((event.clientY - rect.top) / rect.height * map.canvas.height / map.cell);
    return { row, column };
  }

  /** Pointer over the heat map: say in words what the square under it shows. */
  _heatmapMove(event, map) {
    const { row, column } = this._heatmapCell(event, map);
    const length = map.matrix.T;
    if (row < 0 || column < 0 || row >= length || column >= length) return;
    if (column > row) {
      map.tip.textContent = 'A token cannot look at later tokens.';
      return;
    }
    const tokens = map.sentence.tokens;
    const percent = (map.matrix.data[row * length + column] * 100).toFixed(0);
    map.tip.textContent = `${showToken(tokens[row])} looks at ${showToken(tokens[column])}: ${percent}%`;
  }

  /** Click in the heat map: select the token of that row. */
  _heatmapClick(event, map) {
    const { row } = this._heatmapCell(event, map);
    if (row >= 0 && row < map.matrix.T) this.select(map.sentence.start + row);
  }

  // ---------------------------------------------------------------- lens table

  /** Logit-lens table of one sentence: rows are layers, columns are positions, cells the top guess. */
  renderLens() {
    const trace = this.trace;
    if (!this.active || !trace || !this.lensOpen) {
      this.lensEl.hidden = true;
      return;
    }
    // the sentence of the selected token (the first sentence if nothing is selected)
    const selected = this.scene.selected;
    const sentence = selected >= 0 ? trace.tokens[selected].sentence : 0;
    this.lensEl.innerHTML = `
      <div class="lens-head"><b>Guesses by layer</b> · sentence ${sentence + 1} <button class="x" aria-label="Close">×</button></div>
      <p>Each cell is the model’s top guess for the <i>next</i> token if it were read out at that layer. Brighter means more confident; a green outline means the guess matches the token that really follows. The top row is the real output.</p>
      <div class="scroll"><table><thead><tr><th></th>${this._lensTableHead(sentence)}</tr></thead><tbody>${this._lensTableBody(sentence)}</tbody></table></div>`;
    this.lensEl.hidden = false;
    this._wireLens();
    this.markLensRow();
  }

  /** The heading of the lens table: the tokens of the sentence, the selected one marked. */
  _lensTableHead(sentence) {
    const info = this.trace.sentence(sentence);
    let html = '';
    for (let pos = 0; pos < info.tokens.length; pos++) {
      const token = info.start + pos;
      const cls = token === this.scene.selected ? 'on' : '';
      html += `<th data-i="${token}" class="${cls}">${escapeHtml(showToken(info.tokens[pos]))}</th>`;
    }
    return html;
  }

  /**
   * The rows of the lens table, the top layer first. A cell shows the top guess at that
   * layer and position; its background is stronger the more probable the guess is, and it
   * is marked "right" when the guess is the token that really comes next.
   */
  _lensTableBody(sentence) {
    const trace = this.trace;
    const info = trace.sentence(sentence);
    let html = '';
    for (let layer = trace.L; layer >= 0; layer--) {
      let cells = '';
      for (let pos = 0; pos < info.tokens.length; pos++) {
        const token = info.start + pos;
        const top = trace.lens(layer, token)[0];
        const right = pos + 1 < info.tokens.length && top.text === info.tokens[pos + 1];
        const cls = right ? 'right' : '';
        const shade = (top.p * LENS_SHADE).toFixed(3);
        const percent = (top.p * 100).toFixed(1);
        const text = escapeHtml(showToken(top.text));
        cells += `<td data-i="${token}" data-l="${layer}" class="${cls}" style="background:rgba(180,162,255,${shade})" title="${percent}%">${text}</td>`;
      }
      const layerName = layer === 0 ? 'emb' : layer;
      html += `<tr data-l="${layer}"><th>${layerName}</th>${cells}</tr>`;
    }
    return html;
  }

  /** Connect the lens table: its close button, its cells (go to that layer and token) and its headings (select that token). */
  _wireLens() {
    this.lensEl.querySelector('.x').addEventListener('click', () => this._closeLens());
    for (const cell of this.lensEl.querySelectorAll('td')) {
      cell.addEventListener('click', () => {
        this.setLayer(Number(cell.dataset.l), true);
        this.select(Number(cell.dataset.i));
      });
    }
    for (const heading of this.lensEl.querySelectorAll('thead th[data-i]')) {
      heading.addEventListener('click', () => this.select(Number(heading.dataset.i)));
    }
  }

  /** Mark the row of the lens table that belongs to the current layer. */
  markLensRow() {
    if (this.lensEl.hidden) return;
    const wholeLayer = String(Math.round(this.layer));
    for (const row of this.lensEl.querySelectorAll('tbody tr')) {
      row.classList.toggle('now', row.dataset.l === wholeLayer);
    }
  }
}
