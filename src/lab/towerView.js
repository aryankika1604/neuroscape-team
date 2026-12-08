// Controller for the tower view of the LLM Lab: camera poses, floor travel, input,
// the layer ruler, the sentence written along the bottom, the answer card at the end of
// the sentence, the short labels that say what things mean, the token drawer, the story
// ride (which also plays by itself on a first visit), removing an attention head, the
// control strip and the tower's part of the More menu.
// The 3D objects themselves are in tower.js.
//
// How to read this file. The class remembers what is shown (which floor, which word,
// which rows, which attention head) and is called in three situations:
//   a new example   setTrace -> _labels -> overview -> render
//   every frame     update -> _advanceRide, _followFloor, _updateScene, _updateLabels,
//                   _updateForFloor, _updatePlayButton
//   the viewer      keys (_onKey), scrolling (_onWheel), clicks in the picture (app.js
//                   calls pick and then select, through lab.js), and the buttons that
//                   render wrote
// The sections below follow that order: show/hide, camera, floors, selection, story,
// input, the things laid over the picture, the frame, and last the HTML of the controls.

import * as THREE from 'three';
import { bus, escapeHtml } from '../core/state.js';
import { Picker } from '../interact/picker.js';
import { toast } from '../ui/chrome.js';
import { plainToken, showToken } from './trace.js';
import { TowerScene, DY, DEPTH, TEXT } from './tower.js';
import { TILE_HEIGHT } from './tiles.js';
import { AnswerCards, guessWord, percent, screenPoint } from './card.js';
import { AlikeMeters } from './meters.js';

const DEG = Math.PI / 180;
const LENS = 28;                  // field of view in the tower, degrees: a long lens keeps the columns nearly parallel
const LENS_ELSEWHERE = 55;        // field of view the camera goes back to when the tower is hidden
// What the camera frames when it is parked at a floor, in world units around that floor.
const FLOOR_VIEW_BELOW = 3;
const FLOOR_VIEW_ABOVE = 9;
const FLOOR_VIEW_RIGHT = 14;      // room beside the last word, for the answer card
// What it frames around the whole tower, in world units outside the tower's own box.
const WHOLE_VIEW_BELOW = 6;       // the sentence is written under the tower
const WHOLE_VIEW_ABOVE = 4;
const WHOLE_VIEW_RIGHT = 14;      // room for the answer card
const WHOLE_VIEW_BEHIND = 4;
// From where a floor is looked at, in degrees: to the side (azimuth) and from above (elevation).
// Two rows are seen from higher up, so that the back row shows over the front row.
const ONE_ROW_AZIMUTH = 12, ONE_ROW_ELEVATION = 17;
const TWO_ROWS_AZIMUTH = 5, TWO_ROWS_ELEVATION = 34;
const WHOLE_AZIMUTH = 12, WHOLE_ELEVATION = 16;        // the whole tower
// Parts of the screen the camera keeps the tower out of, in CSS pixels (see _free).
const QUESTION_ROOM = 52;         // the question sits under the top bar
const CAPTION_ROOM = 70;          // a caption of the story sits above the control strip
const SIDE_ROOM = 56;             // left and right edge
const DRAWER_ROOM = 324;          // right edge when the token drawer may be open
const WIDE_SCREEN = 900;          // on a narrower window nothing is kept free at the sides
// Fitting a box into the free part of the screen (see _fitPose).
const FIT_PASSES = 20;            // how often distance and aim are corrected
const FIT_FILL = 0.95;            // the box fills this share of the free area
const NEAREST_DEPTH = 1e-3;       // a corner is never treated as closer to the camera than this
const REFIT_DELAY = 120;          // milliseconds to wait after a resize before fitting again
// Seconds a camera move takes.
const TRAVEL_FLOOR = 1.0;         // flying in to a floor
const TRAVEL_WHOLE = 1.3;         // back to the whole tower
const TRAVEL_SHOWN = 1.6;         // when the tower appears
const TRAVEL_NEW_TRACE = 1.2;     // when another example is loaded
const TRAVEL_ROWS = 1.1;          // when a second row appears or goes
const TRAVEL_REFIT = 0.6;         // after the free screen area changed
const TRAVEL_STORY_WHOLE = 1.2;   // a step of the story that shows the whole tower
const TRAVEL_AT_ONCE = 0.05;      // "no animation"
// Moving between floors.
const PLAY_RATE = 1.6;            // floors per second of the plain ride
const FLOOR_FOLLOW = 9;           // how quickly the shown floor follows the wanted one (per second)
const FOCUS_FOLLOW = 4;           // the same for the change between close-up and whole tower
const ARRIVED = 1e-3;             // floors: closer than this counts as there
// Scrolling. A mouse wheel sends a few large steps, a trackpad many small ones.
const WHEEL_LINE = 16;            // pixels per line, for wheels that report lines
const WHEEL_NOTCH = 50;           // a step at least this large is one notch of a mouse wheel
const WHEEL_NOTCH_GAP = 60;       // milliseconds between two notches that both count
const SWIPE_PAUSE = 180;          // milliseconds without scrolling that end a trackpad swipe
const SWIPE_STEP = 24;            // pixels of a swipe that move one floor
// Picking the small spheres of the whole tower.
const SPHERE_PICK_PIXELS = 5;
const SPHERE_PICK_RADIUS = 1.15;  // world units
const SENTENCE_Y = -3.4;          // height at which the sentence is written under the tower
const DEFAULT_MAX_SENTENCES = 4;  // how many typed sentences are run when the server does not say
const SERVER_TOAST = 6000;        // milliseconds the "needs the local server" message stays
// The token drawer.
const DRAWER_LOOKS = 4;           // how many "looks at" rows it lists
const SPARK_WIDTH = 150, SPARK_HEIGHT = 30, SPARK_PAD = 3;      // the small similarity chart, in its own units
const METER_PLACE = 0.66;        // a meter sits this far along the way from the front word to the back word
const CARD_GAP = 1.6;             // world units between the last word and the answer card
const CARD_GUESSES = 3;           // the top guess and up to two runner-ups
// Attention: the exact percentage is written on the floor in front of each lit tile, and
// the note about the first word one row further forward.
const SHARE_TEXT = 1.25;          // height of that text, world units
const SHARE_FRONT = 1.5;          // how far in front of the tile it is written
const NOTE_FRONT = DEPTH / 2 + 0.6;       // the note about the first word sits just in front of the floor's edge
const LINE_PICK_PIXELS = 9;       // a click this close to an attention line counts as a click on it
// Short labels that sit where the thing they explain is.
const HINT_TEXT = 1.0;            // height of a row's name, world units (kept between 11 and 13 pixels)
const ROW_HINT_LEFT = 8;          // the name of a row is centred this far left of the floor's left end
const KEY_FRONT = DEPTH / 2 + 0.6;        // the lines about brightness and amber sit just in front of the floor's edge
const KEY_LEFT_OF_TOWER = 6;      // on the whole tower the line ends this far left of the top floor
const KEY_CLOSE_UP = 'Brighter, higher tile = the word changed more on this floor';
const KEY_WHOLE_TOWER = 'Brighter ball, thicker line = the word changed more on that floor';
const KEY_BRIDGES = 'Bridge = the same word in both sentences; thicker = more alike';
const KEY_BRIDGES_REMOVED = 'Bridge = the same word before and after; thicker = more alike';
// The story ride. A caption appears when its floor is reached and is held for a moment;
// then the floor glides to the next step's floor. This is animation only: no value is
// interpolated, and every caption is checked against the model in pipeline/build_llm.py.
const HOLD = 3.0;                 // seconds a caption is held before the ride goes on (Play)
const HOLD_FIRST = 1.0;           // the same on a first visit, where the answer should be reached quickly
const GLIDE_PER_FLOOR = 0.13;     // seconds of gliding per floor between two steps ...
const GLIDE_MIN = 0.9, GLIDE_MAX = 2.2;      // ... kept within these limits
const QUIET_KEYS = ['Shift', 'Control', 'Alt', 'Meta', 'CapsLock', 'Escape', 'p', 'P'];   // do not end a ride (Esc and P are handled in chrome.js)
// Vectors that are used again on every frame, so that no new one has to be made each time.
const worldPoint = new THREE.Vector3();
const otherPoint = new THREE.Vector3();
const corner = new THREE.Vector3();

export class TowerView {
  constructor(lab) {
    this.lab = lab;
    this.app = lab.app;
    this.scene = new TowerScene(this.app.camera);
    this.app.scene.add(this.scene.group);
    this.picker = new Picker(this.scene.space, this.app.camera, this.app.view, this.app.canvas);
    this.picker.pixelTolerance = SPHERE_PICK_PIXELS;
    this.picker.sphereRadius = () => SPHERE_PICK_RADIUS;
    this.picker.imagesVisible = () => false;     // entries flagged as not drawn are skipped (see tower.js)

    this.visible = false;
    this.pose = 'overview';         // overview | floor
    this.floorTarget = 0;           // the floor we are going to (fractional only while playing)
    this.camFloor = 0;              // the floor the camera is framed on
    this.playing = false;
    this.playRate = PLAY_RATE;      // floors per second
    this.words = [];                // label entries: the sentence along the bottom
    this.drawerOpen = false;
    this.compare = false;           // a second sentence is shown as a second row
    this.sentenceLimit = Infinity;  // the tower offers only this many sentences of the trace (2 for a "two rows" example)
    this.compareWith = 1;           // which sentence that is
    // While the example's story is playing, or its last caption is up:
    // { i: number of the step, t: seconds spent on it, last: the step to stop at,
    //   hold: seconds a caption is held, done: the last caption has been held }.
    // (The browser tests read and set these fields, so they keep their short names.)
    this.story = null;
    this.textOpen = false;          // the "your text" row of the strip
    this.lineChoice = null;         // { from, layer, head, share, sentence }: the attention line that was clicked
    this.shares = [];               // label entries: the exact attention percentage in front of each lit tile
    this._attentionSeen = -1;       // the scene's attentionVersion these labels were made for
    this.hints = [];                // label entries: the names of the two rows after a head was removed
    this.cards = new AnswerCards(document.getElementById('cards'), this.app.camera, this.app.canvas);
    this._cardKey = '';
    this.meters = new AlikeMeters(document.getElementById('cards'), this.app.camera, this.app.canvas);
    this.meterPairs = [];           // [[token, token]]: the matching words that have a meter
    this._meterKey = '';
    this._whole = -1;               // the whole floor the read-outs were last written for
    this._drawerKey = '';
    this._wheel = { sum: 0, lastTime: 0, locked: false };      // see _onWheel
    this._refitTimer = 0;
    this._typed = '';               // what was typed into the text row, kept while the strip is written again

    this._findElements();
    this._listen();
  }

  /** Look up the parts of the page this view writes into. */
  _findElements() {
    this.el = document.getElementById('context');
    this.panel = document.getElementById('panel');
    this.moreSection = document.getElementById('more-tower');
    this.floorKey = document.getElementById('floor-key');
    this.caption = document.getElementById('caption');
    this.question = document.getElementById('question');
    this.firstNote = document.getElementById('first-note');
    this.ruler = document.getElementById('ruler');
  }

  /** Listen to the mouse, the keyboard and changes of the window. */
  _listen() {
    this.firstNote.addEventListener('click', () => {
      this.scene.showFirst = !this.scene.showFirst;
    });
    this.ruler.addEventListener('click', (event) => this._onRulerClick(event));

    // Scroll moves one floor. OrbitControls would turn the wheel into zoom, so the event is
    // taken in the capture phase before it reaches the canvas; zoom is pinch or Ctrl/Cmd + scroll.
    document.addEventListener('wheel', (event) => this._onWheel(event), { capture: true, passive: false });
    window.addEventListener('keydown', (event) => this._onKey(event));
    // Any click hands control to the viewer. Taken in the capture phase, so the ride has
    // already stopped when the click does its own work.
    document.addEventListener('pointerdown', (event) => this._onPointerDown(event), true);

    // the free screen area changes when the controls are hidden or the window is resized
    bus.on('present', () => this._refitSoon());
    window.addEventListener('resize', () => this._refitSoon());
  }

  /** The trace that is shown: everything recorded from one run of the model (see trace.js). */
  get trace() {
    return this.lab.trace;
  }

  /** The whole floor we are on, or going to. */
  get floor() {
    return Math.round(this.floorTarget);
  }

  // ------------------------------------------------------------ show / hide

  /** Show or hide everything the tower puts on screen. */
  setVisible(on) {
    const hasTrace = !!this.trace;
    this.visible = on;
    this.scene.group.visible = on && hasTrace;
    this.ruler.hidden = !on || !hasTrace;
    this.moreSection.hidden = !on || !hasTrace;
    // the camera reaches its lens smoothly during its next move
    if (on) this.app.rig.baseFov = LENS;
    else this.app.rig.baseFov = LENS_ELSEWHERE;
    this._question();
    if (!on) {
      this._clearScreen();
      return;
    }
    if (hasTrace) {
      this._labels();
      this.overview(TRAVEL_SHOWN);
    }
    this.render();
  }

  /** Stop any ride and take away what the tower lays over the picture. */
  _clearScreen() {
    this.playing = false;
    this.stopStory();
    this.cards.clear();
    this.meters.clear();
    this.firstNote.hidden = true;
    this.floorKey.hidden = true;
  }

  /** The one line above the tower that says what this example asks. */
  _question() {
    let text = '';
    if (this.visible) text = this.trace?.question ?? '';
    this.question.textContent = text;
    this.question.hidden = !text;
  }

  /**
   * Show a second sentence as a second row behind the first (true), or the first sentence
   * alone (false). `other` says which sentence the second row is.
   */
  setCompare(on, other = this.compareWith) {
    const trace = this.trace;
    const scene = this.scene;
    if (!trace) return;
    const sentenceCount = trace.meta.sentences.length;
    if (sentenceCount < 2 || trace.intervention) on = false;   // a removed head is already a comparison, with itself
    if (other < 1 || other >= sentenceCount) other = 1;
    if (on === this.compare && other === this.compareWith) return;
    this.compare = on;
    this.compareWith = other;
    scene.setTowers(on ? [0, other] : [0]);
    if (!scene.shown(scene.selected)) scene.selected = trace.lastOf(0);
    if (!this.visible) return;                                 // hidden: labels and camera are set when the tower is shown again
    this._labels();
    this._frameAgain(TRAVEL_ROWS);
    this.render();
  }

  /** Show another trace: one sentence, floor 0, its last word selected, the whole tower in view. */
  setTrace(trace) {
    this.compare = false;
    this.compareWith = 1;
    this.scene.setTrace(trace);
    this.floorTarget = 0;
    this.camFloor = 0;
    this.scene.floor = 0;
    this.playing = false;
    this.drawerOpen = false;
    this.lineChoice = null;
    this.stopStory();
    this.select(trace.lastOf(0));
    this._question();
    this.app.canvas.setAttribute('aria-label', `The tower of the sentence: ${trace.sentence(0).text}`);
    if (!this.visible) return;
    this.scene.group.visible = true;
    this._labels();
    this.overview(TRAVEL_NEW_TRACE);
    this.render();
  }

  // ----------------------------------------------------------------- camera

  /**
   * Screen space the page chrome leaves free, in CSS pixels: how much is taken at each
   * edge, and the size of the whole picture. `drawer` also keeps the right edge clear for
   * the token drawer and for the answer card, which hangs off the last word.
   */
  _free(drawer = false) {
    const topBar = document.getElementById('topbar');
    const dock = document.getElementById('dock');
    const width = this.app.view.width;
    const height = this.app.view.height;
    let top = 0;
    if (topBar) top = topBar.offsetHeight;
    if (!this.question.hidden) top += QUESTION_ROOM;
    let bottom = 0;
    if (dock) bottom = dock.offsetHeight;
    if (this.story) bottom += CAPTION_ROOM;
    // nothing to keep clear of at the sides on a narrow window or when presenting
    const presenting = document.body.classList.contains('present');
    let left = 0;
    let right = 0;
    if (width > WIDE_SCREEN && !presenting) {
      left = SIDE_ROOM;
      right = drawer ? DRAWER_ROOM : SIDE_ROOM;
    }
    return { top, bottom, left, right, width, height };
  }

  /**
   * Camera pose, seen from a given direction, in which the box min..max just fills the part
   * of the screen the chrome leaves free. Returns { position, target }.
   *
   * The maths. The camera looks at `target` from `distance` away, along the direction
   * `back` reversed. A corner of the box is written in the camera's own three axes (right,
   * up, back). Dividing its "right" and "up" parts by its depth times tan(half the field
   * of view) says where it lands in the picture, from -1 (left or bottom edge) to 1 (right
   * or top edge): that is the perspective projection, done by hand. The eight corners
   * together give the rectangle the box covers in the picture (see pictureBox).
   * Two corrections follow: the target slides until that rectangle is centred on the free
   * area, and the distance is scaled until it fills the free area.
   *
   * Why the loop repeats: with perspective the near corners of the box grow faster than
   * the far ones when the camera comes closer, so there is no formula that gives the
   * answer in one go. Each pass corrects what is left over from the one before, and the
   * left-over shrinks quickly.
   */
  _fitPose(min, max, azimuth, elevation, drawer = false) {
    const camera = this.app.camera;
    const tanHalfLens = Math.tan((LENS * DEG) / 2);
    const area = freePicture(this._free(drawer));
    // the camera's axes: back points from the target to the camera
    const back = directionFrom(azimuth, elevation);
    const right = new THREE.Vector3(Math.cos(azimuth), 0, -Math.sin(azimuth));
    const up = new THREE.Vector3().crossVectors(back, right);
    // first guess: aim at the middle of the box, from as far away as the box is long
    const target = min.clone().add(max).multiplyScalar(0.5);
    let distance = min.distanceTo(max);
    for (let pass = 0; pass < FIT_PASSES; pass++) {
      const box = pictureBox(min, max, target, back, right, up, distance, tanHalfLens, camera.aspect);
      // how far the box fills the free area, across and upwards: the larger one decides
      const fillAcross = (box.right - box.left) / (area.right - area.left);
      const fillUp = (box.top - box.bottom) / (area.top - area.bottom);
      const fill = Math.max(fillAcross, fillUp);
      // slide the aim so that the middle of the box comes to the middle of the free area
      const offCentreAcross = (box.left + box.right) / 2 - (area.left + area.right) / 2;
      const offCentreUp = (box.bottom + box.top) / 2 - (area.bottom + area.top) / 2;
      target.addScaledVector(right, offCentreAcross * distance * tanHalfLens * camera.aspect);
      target.addScaledVector(up, offCentreUp * distance * tanHalfLens);
      // then move nearer or further (at most half or double per pass, to keep it steady)
      distance *= Math.min(2, Math.max(0.5, fill / FIT_FILL));
    }
    return { position: target.clone().addScaledVector(back, distance), target };
  }

  /** The whole tower (or all towers) in view, with the sentence below and the guesses beside it. */
  overview(duration = TRAVEL_WHOLE) {
    if (!this.trace) return;
    const bounds = this.scene.bounds();
    const min = bounds.min.clone();
    min.y -= WHOLE_VIEW_BELOW;
    const max = bounds.max.clone();
    max.x += WHOLE_VIEW_RIGHT;
    max.y += WHOLE_VIEW_ABOVE;
    max.z += WHOLE_VIEW_BEHIND;
    const pose = this._fitPose(min, max, WHOLE_AZIMUTH * DEG, WHOLE_ELEVATION * DEG);
    this.pose = 'overview';
    this.app.rig.setMode('orbit');
    return this.app.rig.travelToPose(pose.position, pose.target, duration, 0);
  }

  /**
   * Camera pose that frames one floor from a little above: the row of word tiles, some room
   * over it for the lines between words, and room on the right for what the model guesses.
   */
  _floorPose(floor) {
    const bounds = this.scene.bounds();
    const floorY = floor * DY;
    const min = bounds.min.clone().setY(floorY - FLOOR_VIEW_BELOW);
    const max = bounds.max.clone().setY(floorY + FLOOR_VIEW_ABOVE);
    max.x += FLOOR_VIEW_RIGHT;
    let azimuth = ONE_ROW_AZIMUTH;
    let elevation = ONE_ROW_ELEVATION;
    if (this.scene.towers.length > 1) {
      azimuth = TWO_ROWS_AZIMUTH;
      elevation = TWO_ROWS_ELEVATION;
    }
    return this._fitPose(min, max, azimuth * DEG, elevation * DEG, true);
  }

  /** Fly to a floor and stay parked there. */
  _enterFloor(floor, duration = TRAVEL_FLOOR) {
    const pose = this._floorPose(floor);
    this.pose = 'floor';
    this.camFloor = floor;
    this.app.rig.setMode('orbit');
    return this.app.rig.travelToPose(pose.position, pose.target, duration, 0);
  }

  /** Frame what is shown now once more: the current floor, or the whole tower. */
  _frameAgain(duration) {
    if (this.pose === 'floor') this._enterFloor(this.floor, duration);
    else this.overview(duration);
  }

  /** Frame the current pose again (after the free screen area has changed). */
  refit() {
    if (!this.visible || !this.lab.active || !this.trace || this.app.rig.mode !== 'orbit') return;
    this._frameAgain(TRAVEL_REFIT);
  }

  /** Fit again a moment from now. Called many times in a row (a resize), it fits only once. */
  _refitSoon() {
    clearTimeout(this._refitTimer);
    this._refitTimer = setTimeout(() => this.refit(), REFIT_DELAY);
  }

  // ----------------------------------------------------------------- floors

  /** Go to a floor. From the overview the camera flies in; after that it glides one floor at a time. */
  setFloor(floor, options) {
    this.stopStory();                                          // the viewer has taken over
    this._setFloor(floor, options);
  }

  /** The same without ending the story. `animate: false` shows the floor at once. */
  _setFloor(floor, { animate = true } = {}) {
    if (!this.trace) return;
    const next = Math.min(this.trace.L, Math.max(0, Math.round(floor)));
    this.playing = false;
    this.floorTarget = next;
    if (!animate) this.scene.floor = next;
    if (this.pose === 'overview') this._enterFloor(next, animate ? TRAVEL_FLOOR : TRAVEL_AT_ONCE);
  }

  /** Go up (1) or down (-1) by a number of floors. */
  stepFloor(step) {
    this.setFloor(this.floor + step);
  }

  /** A ride is going on (the story, or the plain ride). */
  get riding() {
    const storyGoing = !!this.story && !this.story.done;
    return this.playing || storyGoing;
  }

  /**
   * Play / Pause. An example with a story plays it: a ride from floor to floor with one
   * caption each. A trace without one (your own text, a removed head) or `plain` gives a
   * steady ride from the bottom floor to the top.
   */
  play(rate = PLAY_RATE, plain = false) {
    if (!this.trace) return;
    const wasRiding = this.riding;
    this.stopStory();
    this.playing = false;
    if (wasRiding) return;                                     // it was Pause
    if (!plain && this.trace.story.length) {
      this.startStory();
      return;
    }
    this.playRate = rate;
    const atTop = this.floorTarget >= this.trace.L - ARRIVED;
    if (atTop) {                                               // start again from the bottom
      this.floorTarget = 0;
      this.pose = 'overview';
    }
    if (this.pose === 'overview') this._enterFloor(this.floor, TRAVEL_FLOOR);
    this.playing = true;
  }

  // -------------------------------------------------------------- selection

  /**
   * hit: { token, layer } from a click on a word (also opens the drawer), { line } from a
   * click on an attention line, a plain token index, or -1 / null for "nothing" (closes the
   * drawer; the selection itself stays, because the attention shown on every floor belongs
   * to it).
   */
  select(hit) {
    this._drawerKey = '';
    if (hit === null || hit === undefined || hit === -1) {
      this.drawerOpen = false;
      return;
    }
    if (hit.line !== undefined) {
      this._chooseLine(hit.line);
      return;
    }
    const isClick = typeof hit !== 'number';
    const token = isClick ? hit.token : hit;
    if (!this.scene.shown(token)) {
      // It lives in a sentence that is not shown: make that the second row. The token is
      // selected first, because setCompare writes the labels again for the selected token.
      this.scene.selected = token;
      this.setCompare(true, this.trace.tokens[token].sentence);
    }
    this.scene.selected = token;
    this._markSelectedWord(token);
    if (isClick) {
      this.stopStory();
      this.drawerOpen = false;
      if (hit.layer !== this.floor) this.setFloor(hit.layer);
    }
  }

  /** Give the selected word of the sentence under the tower its "selected" style. */
  _markSelectedWord(token) {
    for (const word of this.words) {
      if (word.token === token) word.cls = `${word.base} sel`;
      else word.cls = word.base;
    }
  }

  // ------------------------------------------------------------------ story

  /**
   * Play the example's story as a ride: a caption appears when its floor is reached, the
   * step's token is selected, and after a short hold the floor glides on to the next step.
   * The last caption stays up. Any click, key or scroll hands control back.
   * `last` is the step to stop at, `hold` the seconds per caption; `instant` starts with
   * the camera already in place.
   */
  startStory({ last = Infinity, hold = HOLD, instant = false } = {}) {
    const steps = this.trace?.story ?? [];
    if (!steps.length) return;
    this.playing = false;
    const lastStep = Math.min(steps.length - 1, last);
    this.story = { i: -1, t: 0, last: lastStep, hold, done: false };
    let travel = TRAVEL_FLOOR;
    if (instant) {
      // the first step's floor is shown at once, and the camera flies there almost at once
      const firstFloor = steps[0].layer;
      this.floorTarget = firstFloor;
      this.camFloor = firstFloor;
      this.scene.floor = firstFloor;
      this.pose = 'overview';
      travel = TRAVEL_AT_ONCE;
    }
    this._storyStep(0, travel);
  }

  /**
   * On a first visit the story plays by itself, quickly, up to the floor where the answer
   * appears (computed from the trace, see Trace.answer), and stops there.
   */
  firstLook() {
    const trace = this.trace;
    if (!this.visible || !trace) return;
    const answer = trace.answer(0);
    if (!answer || trace.intervention || !trace.story.length) return;
    // the ride stops at the first step about the first sentence that is on the answer's floor or above
    let lastStep = Infinity;
    for (let n = 0; n < trace.story.length; n++) {
      const step = trace.story[n];
      if (step.sentence === 0 && step.layer >= answer.floor) {
        lastStep = n;
        break;
      }
    }
    this.startStory({ last: lastStep, hold: HOLD_FIRST, instant: true });
  }

  /** Arrive at a step of the story: its rows, its token, its attention head, the camera on its floor, its caption. */
  _storyStep(stepNumber, travel = TRAVEL_FLOOR) {
    const trace = this.trace;
    const step = trace.story[stepNumber];
    this.story.i = stepNumber;
    this.story.t = 0;                                          // seconds here, counted once the camera has arrived
    // a step about another sentence needs that sentence as the second row
    const wantCompare = trace.meta.storyCompare || step.sentence > 0 || this.compare;
    let secondRow = this.compareWith;
    if (step.sentence > 0) secondRow = step.sentence;
    this.setCompare(wantCompare, secondRow);
    const token = trace.at(step.sentence, step.pos);
    this.select(token);
    // close up on a word that other sentences share, the drawer gives the exact similarities the caption talks about
    this.drawerOpen = !step.whole && this._hasShownTwin(token);
    this._drawerKey = '';
    this.setHead(step.head ?? -1);
    this.floorTarget = step.layer;
    // a step about "every floor" is shown on the whole tower; its floor is only highlighted
    if (step.whole) this.overview(TRAVEL_STORY_WHOLE);
    else if (this.pose !== 'floor') this._enterFloor(step.layer, travel);
    this._showCaption(step.text, stepNumber < this.story.last);
  }

  /** Is the same word also in another sentence that is shown now? */
  _hasShownTwin(token) {
    const trace = this.trace;
    const ownSentence = trace.tokens[token].sentence;
    for (const twin of trace.twins(token)) {
      if (trace.tokens[twin].sentence !== ownSentence && this.scene.shown(twin)) return true;
    }
    return false;
  }

  /** Write a caption of the story. Every caption but the last also says how to take over. */
  _showCaption(text, moreToCome) {
    let html = `<span>${escapeHtml(text)}</span>`;
    if (moreToCome) html += '<small>click or press a key to take over</small>';
    this.caption.innerHTML = html;
    this.caption.hidden = false;
  }

  /** One frame of the ride: hold the caption, then glide to the next step's floor. */
  _storyFrame(dt) {
    const story = this.story;
    const steps = this.trace.story;
    if (story.done || this.app.rig.travel) return;
    story.t += dt;
    if (story.t < story.hold) return;
    if (story.i >= story.last) {                               // the last caption stays until the viewer does something
      story.done = true;
      return;
    }
    const fromFloor = steps[story.i].layer;
    const toFloor = steps[story.i + 1].layer;
    const glide = glideSeconds(fromFloor, toFloor);
    // how much of the glide is over, from 0 to 1
    let progress = 1;
    if (glide > 0) progress = Math.min(1, (story.t - story.hold) / glide);
    // p * p * (3 - 2p) rises from 0 to 1 like p, but slowly at both ends: the ride starts and stops gently
    this.floorTarget = fromFloor + (toFloor - fromFloor) * progress * progress * (3 - 2 * progress);
    if (progress >= 1) this._storyStep(story.i + 1);
  }

  /** End the story: the caption goes, and the floor settles on a whole number. */
  stopStory() {
    if (!this.story) return;
    this.story = null;
    this.floorTarget = Math.round(this.floorTarget);           // stopped between two floors: settle on the nearer one
    this.caption.hidden = true;
    this.drawerOpen = false;                                   // the story opened it; the viewer did not
    this._drawerKey = '';
  }

  /** Esc: stop the story, else close the drawer or the text row. False if there was nothing to do. */
  escape() {
    if (this.story) {
      this.stopStory();
      return true;
    }
    if (this.lineChoice) {
      this._clearLine();
      return true;
    }
    if (this.textOpen) {
      this.textOpen = false;
      this.render();
      return true;
    }
    if (this.drawerOpen) {
      this.select(-1);
      return true;
    }
    return false;
  }

  /** Show the row where a sentence can be typed and run through the model (local server only). */
  openText() {
    if (!this.lab.server) {
      toast('Typing your own sentence needs the local server: cd pipeline && uv run python llm_server.py', SERVER_TOAST);
      return;
    }
    this.textOpen = true;
    this.render();
    this.el.querySelector('#tw-text')?.focus();
  }

  /** Which attention head is shown: 0-based, or -1 for the mean of all heads. */
  setHead(head) {
    if (!this.trace) return;
    this.scene.head = Math.min(this.trace.H - 1, Math.max(-1, head));
    this._drawerKey = '';
    const list = document.getElementById('tw-head');
    if (list) list.value = String(this.scene.head);
  }

  /** Select the neighbouring token in the same sentence: one to the right (1) or to the left (-1). */
  stepToken(step) {
    const trace = this.trace;
    const token = trace.tokens[this.scene.selected];
    if (!token) return;
    const sentence = trace.sentence(token.sentence);
    const lastPosition = sentence.tokens.length - 1;
    const position = Math.min(lastPosition, Math.max(0, token.pos + step));
    this.select(sentence.start + position);
  }

  /** The pointer is over `hit` (what pick returned, or null): mark the word and change the cursor. */
  hover(hit) {
    const isWord = hit && hit.line === undefined;
    this.scene.hovered = isWord ? hit : null;
    this.app.canvas.classList.toggle('pointing', !!hit);
  }

  /** What is under the pointer: a word tile or a sphere { token, layer }, else an attention line { line }, else null. */
  pick(x, y) {
    const tileToken = this.scene.tiles.pick(this.picker.ray(x, y));
    if (tileToken >= 0) return { token: tileToken, layer: Math.round(this.scene.floor) };
    const sphere = this.scene.hit(this.picker.pick(x, y));
    if (sphere) return sphere;
    return null;
  }

  /**
   * Which attention line is under a point of the screen? Returns its number in
   * scene.lineList, or -1. The lines are thin, so they are picked on screen: the sample
   * points of every line are projected with the camera, and the pointer has to be within
   * a few pixels of one of the straight pieces between them.
   */
  _pickLine(x, y) {
    const lines = this.scene.lineList;
    const liftY = this.scene.lines.mesh.position.y;
    let best = -1;
    let bestDistance = LINE_PICK_PIXELS;
    for (let k = 0; k < lines.length; k++) {
      const points = lines[k].points;
      let previous = null;
      for (let s = 0; s < points.length; s += 3) {
        worldPoint.fromArray(points, s);
        worldPoint.y += liftY;
        const here = screenPoint(worldPoint, this.app.camera, this.app.canvas);
        if (here && previous) {
          const distance = distanceToSegment(x, y, previous, here);
          if (distance < bestDistance) {
            bestDistance = distance;
            best = k;
          }
        }
        previous = here;
      }
    }
    return best;
  }

  // ----------------------------------------------------- removing a head

  /**
   * Clicking an attention line picks the head behind it. An averaged line is 16 heads at
   * once, so the head that carries most of it is chosen and the view switches to that head.
   */
  _chooseLine(lineNumber) {
    const trace = this.trace;
    const scene = this.scene;
    const line = scene.lineList[lineNumber];
    if (!line) return;
    this.stopStory();
    const layer = this.floor;
    let head = scene.head;
    if (head < 0) head = trace.strongestHead(scene.selected, line.from, layer);
    if (head !== scene.head) this.setHead(head);
    let share = 0;
    for (const entry of trace.attentionRow(scene.selected, layer, head)) {
      if (entry.i === line.from) share = entry.w;
    }
    // which sentence of the untouched trace this line belongs to (a shown removal is already one sentence of it)
    let sentence = trace.tokens[scene.selected].sentence;
    if (this.lab.base) sentence = this.lab.baseSentence;
    this.lineChoice = { from: line.from, layer, head, share, sentence };
    this.render();
  }

  /** Forget the attention line that was clicked. */
  _clearLine() {
    if (!this.lineChoice) return;
    this.lineChoice = null;
    this.render();
  }

  /** True while the line that was clicked is still what the view shows. */
  _lineChoiceStillShown() {
    const choice = this.lineChoice;
    if (choice.layer !== Math.round(this.scene.floor)) return false;
    if (choice.head !== this.scene.head) return false;
    for (const line of this.scene.lineList) {
      if (line.from === choice.from) return true;
    }
    return false;
  }

  /**
   * Run the model again with one attention head of one sentence switched off: the head of
   * the line that was clicked (Delete), or any head by number.
   */
  async removeHead(layer = this.lineChoice?.layer, head = this.lineChoice?.head, sentence = this.lineChoice?.sentence ?? 0) {
    if (layer === undefined || head === undefined) return;
    this.stopStory();
    await this.lab.removeHead(layer, head, sentence);
  }

  // ------------------------------------------------------------------ input

  /** A click on a mark of the ruler goes to that floor. */
  _onRulerClick(event) {
    const mark = event.target.closest('[data-f]');
    if (mark) this.setFloor(Number(mark.dataset.f));
  }

  /**
   * Any press of the mouse hands control to the viewer: it ends the story ride.
   * (Play and Present deal with the ride themselves.)
   */
  _onPointerDown(event) {
    if (!this.story) return;
    const onOwnButton = event.target.closest?.('#tw-play, #btn-present');
    if (!onOwnButton) this.stopStory();
  }

  /** True if the tower should react to this key or scroll: it is on screen, and the viewer is not typing. */
  _usable(event) {
    if (!this.visible || !this.lab.active || !this.trace) return false;
    if (this.app.rig.mode !== 'orbit') return false;
    const typing = event.target.matches?.('input, textarea, select');
    return !typing;
  }

  /** Scrolling over the picture moves one floor: up when scrolling up. */
  _onWheel(event) {
    if (!this._usable(event)) return;
    if (event.target !== this.app.canvas || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    event.stopPropagation();
    this.stopStory();                                          // the viewer has taken over
    const now = performance.now();
    let pixels = event.deltaY;
    if (event.deltaMode === 1) pixels = event.deltaY * WHEEL_LINE;      // this wheel reports lines
    if (Math.abs(pixels) >= WHEEL_NOTCH) this._wheelNotch(pixels, now);
    else this._wheelSwipe(pixels, now);
  }

  /** A notch of a mouse wheel: one floor each, unless it follows the last one too closely. */
  _wheelNotch(pixels, now) {
    const wheel = this._wheel;
    if (now - wheel.lastTime > WHEEL_NOTCH_GAP) this.stepFloor(floorStepOf(pixels));
    wheel.lastTime = now;
  }

  /**
   * A trackpad swipe arrives as many small steps, followed by more that fade out. They are
   * added up, and the swipe moves exactly one floor; after that it is locked until a pause
   * ends it.
   */
  _wheelSwipe(pixels, now) {
    const wheel = this._wheel;
    if (now - wheel.lastTime > SWIPE_PAUSE) {                  // a pause: a new swipe begins
      wheel.sum = 0;
      wheel.locked = false;
    }
    wheel.lastTime = now;
    if (wheel.locked) return;
    wheel.sum += pixels;
    if (Math.abs(wheel.sum) >= SWIPE_STEP) {
      this.stepFloor(floorStepOf(wheel.sum));
      wheel.locked = true;
    }
  }

  /** A key was pressed: first it may end the story ride, then it does its own work. */
  _onKey(event) {
    if (!this._usable(event) || event.metaKey || event.ctrlKey || event.altKey) return;
    if (this.story && this._keyEndsStory(event)) {             // any key hands control to the viewer
      const wasRiding = !this.story.done;
      this.stopStory();
      if (wasRiding && event.key === ' ') {                    // Space was Pause
        event.preventDefault();
        return;
      }
    }
    const used = this._moveKey(event) || this._commandKey(event);
    if (used) event.preventDefault();
  }

  /** Does this key end the story? Not the quiet keys, and not Space or Enter on a focused button (the button acts on it itself). */
  _keyEndsStory(event) {
    if (QUIET_KEYS.includes(event.key)) return false;
    const pressesButton = (event.key === ' ' || event.key === 'Enter') && event.target.matches?.('button');
    return !pressesButton;
  }

  /** The keys that move: the arrows, Home and End. Returns false for any other key. */
  _moveKey(event) {
    switch (event.key) {
      case 'ArrowUp':
        this.stepFloor(1);
        return true;
      case 'ArrowDown':
        this.stepFloor(-1);
        return true;
      case 'ArrowRight':
        this.stepToken(1);
        return true;
      case 'ArrowLeft':
        this.stepToken(-1);
        return true;
      case 'Home':
        this.setFloor(0);
        return true;
      case 'End':
        this.setFloor(this.trace.L);
        return true;
      default:
        return false;
    }
  }

  /** The other keys: play, the whole tower, the attention head, a second row, removing a head. Returns false if the key means nothing here. */
  _commandKey(event) {
    if (['[', ']', 'c', 'C', 'Delete', 'Backspace'].includes(event.key)) return false;
    switch (event.key) {
      case ' ':
        if (event.target.matches?.('button')) return false;    // a focused button handles Space itself
        this.play();
        return true;
      case 'o':
      case 'O':
        this.overview();
        return true;
      case ']':
        this.setHead(this.scene.head + 1);
        return true;
      case '[':
        this.setHead(this.scene.head - 1);
        return true;
      case 'c':
      case 'C':
        this.stopStory();
        this.setCompare(!this.compare);
        return true;
      case 'Delete':
      case 'Backspace':
        if (!this.lineChoice) return false;
        this.removeHead();
        return true;
      default:
        return false;
    }
  }

  // ----------------------------------------------------------------- labels

  /** The sentence, written along the bottom in reading order with the real tokens: one label entry per token. */
  _labels() {
    const trace = this.trace;
    const scene = this.scene;
    this.words = [];
    const ghostSentence = scene.ghost?.sentence;               // the untouched run behind a removed head: no text of its own
    for (const sentenceNumber of scene.towers) {
      if (sentenceNumber === ghostSentence) continue;
      const sentence = trace.sentence(sentenceNumber);
      const color = scene.colorOf(sentenceNumber);
      for (let position = 0; position < sentence.tokens.length; position++) {
        const token = sentence.start + position;
        scene.position(token, 0, worldPoint);
        this.words.push({
          text: plainToken(sentence.tokens[position]),
          center: true,
          size: TEXT,
          minPx: 7,
          maxPx: 22,
          color,
          token,
          pos: [worldPoint.x, SENTENCE_Y, worldPoint.z + DEPTH / 2],     // under the front edge of the token's column
          base: 'twr-word',
          cls: 'twr-word',
        });
      }
    }
    this.select(scene.selected);
    this._setLabels();
    this._cardKey = '';
  }

  /** Hand the label system everything the tower writes: the sentence, the attention percentages and the hints. */
  _setLabels() {
    this.app.labels.set('tags', [...this.words, ...this.shares, ...this.hints]);
  }

  // ------------------------------------------------------------------ hints

  /**
   * After a head was removed, each of the two rows gets a short name, written to the left
   * of its first word: "after" for the new run, "before" for the untouched one.
   */
  _makeHints() {
    const ghost = this.scene.ghost;
    this.hints = [];
    if (ghost) {
      this.hints.push(this._rowHint(0, 'after'));
      this.hints.push(this._rowHint(ghost.sentence, 'before'));
    }
    this._setLabels();
  }

  /** One label entry that names a row. */
  _rowHint(sentence, text) {
    return { cls: 'twr-hint', center: true, size: HINT_TEXT, minPx: 11, maxPx: 13, pos: [0, 0, 0], hide: true, sentence, text };
  }

  /** Keep the names of the rows beside their rows. They are only shown close up. */
  _placeHints() {
    const scene = this.scene;
    for (const hint of this.hints) {
      hint.hide = !scene.tilesOn;
      const firstWord = this.trace.at(hint.sentence, 0);
      scene.position(firstWord, scene.floor, worldPoint);
      hint.pos[0] = scene.x0 - ROW_HINT_LEFT;
      hint.pos[1] = worldPoint.y + TILE_HEIGHT / 2;
      hint.pos[2] = worldPoint.z;
    }
  }

  /**
   * Short lines that say what things mean. Close up they sit in front of the floor, at its
   * right end: what brightness means, and what amber means when a word is selected. On
   * the whole tower they sit to the left of the top floor: what brightness means, and
   * what a bridge means when there are two towers. The text ends at the anchor point.
   */
  _updateFloorKey() {
    const scene = this.scene;
    const key = this.floorKey;
    const frontRow = scene.towers[0];
    worldPoint.set(scene.x0 + scene.span, scene.floor * DY, scene.towerZ[frontRow] + KEY_FRONT);
    if (!scene.tilesOn) worldPoint.set(scene.x0 - KEY_LEFT_OF_TOWER, this.trace.L * DY, scene.towerZ[frontRow]);
    const point = screenPoint(worldPoint, this.app.camera, this.app.canvas);
    if (!point) {
      key.hidden = true;
      return;
    }
    let html = scene.tilesOn ? KEY_CLOSE_UP : KEY_WHOLE_TOWER;
    const somethingLit = scene.tilesOn && scene.selected >= 0 && scene.litWords().length > 0;
    if (somethingLit) {
      const word = escapeHtml(plainToken(this.trace.tokens[scene.selected].text));
      html += `<br><b>Amber</b> = the words “${word}” looks at`;
    }
    const bridgesShown = !scene.tilesOn && scene.towers.length === 2;
    if (bridgesShown) {
      html += '<br>' + (scene.ghost ? KEY_BRIDGES_REMOVED : KEY_BRIDGES);
    }
    if (key.dataset.html !== html) {
      key.dataset.html = html;
      key.innerHTML = html;
    }
    key.style.transform = `translate(${point.x.toFixed(1)}px, ${point.y.toFixed(1)}px) translate(-100%, 0)`;
    key.hidden = false;
  }

  // ----------------------------------------------------- "how alike" meters

  /** Decide which pairs of matching words get a meter, and give every meter its value for a floor. */
  _fillMeters(layer) {
    const scene = this.scene;
    this.meterPairs = [];
    if (scene.tilesOn && scene.towers.length === 2) this.meterPairs = scene.bridgePairs();
    this.meters.setCount(this.meterPairs.length);
    for (let n = 0; n < this.meterPairs.length; n++) {
      const pair = this.meterPairs[n];
      this.meters.setValue(n, this.trace.cos(layer, pair[0], pair[1]));
    }
  }

  /** Keep every meter between its two words, on the floor. */
  _placeMeters() {
    const scene = this.scene;
    for (let n = 0; n < this.meterPairs.length; n++) {
      const pair = this.meterPairs[n];
      scene.position(pair[0], scene.floor, worldPoint);
      scene.position(pair[1], scene.floor, otherPoint);
      worldPoint.lerp(otherPoint, METER_PLACE);                     // nearer the back row, where the front tiles do not cover it
      this.meters.place(n, worldPoint);
    }
  }

  // -------------------------------------------------------------- attention

  /** One label per lit tile with the exact share of attention, for example "12%". */
  _makeShareLabels() {
    this.shares = [];
    const firstToken = this.scene.attention.first?.token;
    for (const item of this.scene.litWords()) {
      if (item.token === firstToken) continue;                 // the note about the first word gives its share
      this.shares.push({ token: item.token, text: percent(item.share), cls: 'twr-share', center: true, size: SHARE_TEXT, minPx: 9, maxPx: 17, pos: [0, 0, 0], hide: true });
    }
    this._setLabels();
  }

  /** Keep every percentage on the floor in front of its tile while the floor moves. */
  _placeShareLabels() {
    const scene = this.scene;
    for (const label of this.shares) {
      label.hide = !scene.tilesOn || !scene.tiles.footOf(label.token, worldPoint);
      label.pos[0] = worldPoint.x;
      label.pos[1] = worldPoint.y;
      label.pos[2] = worldPoint.z + SHARE_FRONT;
    }
  }

  /**
   * The note about the first word, for example "62% resting on the first word". The first
   * word takes a large share of attention on most floors, so its tile is not lit unless
   * the viewer clicks this note.
   */
  _updateFirstNote() {
    const scene = this.scene;
    const first = scene.attention.first;
    const note = this.firstNote;
    // the note sits in front of the first word's tile; it is only there close up, and when the tile can be found
    let point = null;
    if (first && scene.tilesOn && scene.tiles.footOf(first.token, worldPoint)) {
      worldPoint.z += NOTE_FRONT;
      point = screenPoint(worldPoint, this.app.camera, this.app.canvas);
    }
    if (!point) {
      note.hidden = true;
      return;
    }
    const text = `${percent(first.share)} resting on the first word`;
    if (note.dataset.text !== text + this._headName()) {
      note.dataset.text = text + this._headName();
      note.innerHTML = `<span>${text}</span><small>${this._headName()}</small>`;
    }
    note.setAttribute('aria-pressed', scene.showFirst ? 'true' : 'false');
    note.title = scene.showFirst ? 'Click to stop lighting the first word' : 'Click to light the first word too';
    note.style.transform = `translate(${point.x.toFixed(1)}px, ${point.y.toFixed(1)}px) translate(-28px, 0)`;
    note.hidden = false;
  }

  // ------------------------------------------------------------ answer card

  /** The sentences that get an answer card: every one that is shown, except a ghost copy. */
  _cardSentences() {
    const ghost = this.scene.ghost?.sentence;
    const sentences = [];
    for (const sentence of this.scene.towers) {
      if (sentence !== ghost) sentences.push(sentence);
    }
    return sentences;
  }

  /** What the card of one sentence says on a floor (see card.js for the format). */
  _cardContent(sentence, layer) {
    const trace = this.trace;
    const content = { heading: 'Guess on this floor', final: false, compact: false, guesses: [], note: 'Only the top floor is the model’s real answer', before: '' };
    if (this._cardSentences().length > 1) content.compact = true;      // two rows, two cards: each shows its top guess only
    if (layer === 0) {
      // Floor 0 is the typed words themselves; reading a guess off it only gives the last word back.
      content.note = 'Floor 0 is the sentence as it was typed';
      return content;
    }
    if (layer === trace.L) {
      content.heading = 'The model’s answer';
      content.final = true;
      content.note = '';
    }
    const candidates = trace.lens(layer, trace.lastOf(sentence)).slice(0, CARD_GUESSES);
    for (const candidate of candidates) {
      const isRunnerUp = content.guesses.length > 0;
      if (isRunnerUp && Math.round(candidate.p * 100) === 0) continue;       // a runner-up at 0% says nothing
      content.guesses.push({ word: guessWord(candidate.text), share: candidate.p });
    }
    content.before = this._guessBefore(sentence, layer, content.guesses[0]);
    return content;
  }

  /**
   * After a head was removed: one line saying what the untouched model guessed on this
   * floor, if that differs from the guess that is shown. Otherwise an empty string.
   */
  _guessBefore(sentence, layer, shownGuess) {
    const ghost = this.scene.ghost;
    if (!ghost || sentence !== 0 || layer < ghost.from) return '';
    const original = this.trace.lens(layer, this.trace.lastOf(ghost.sentence))[0];
    const line = `${guessWord(original.text)} ${percent(original.p)}`;
    if (line === `${shownGuess.word} ${percent(shownGuess.share)}`) return '';
    return `Before the head was removed: ${line}`;
  }

  /** Fill the cards for a floor. */
  _fillCards(layer) {
    const sentences = this._cardSentences();
    this.cards.setCount(sentences.length);
    for (let n = 0; n < sentences.length; n++) {
      this.cards.setContent(n, this._cardContent(sentences[n], layer));
    }
  }

  /** Keep every card at the end of its sentence, level with the words of the current floor. */
  _placeCards() {
    const scene = this.scene;
    const sentences = this._cardSentences();
    const free = this._free();
    const area = { top: free.top, bottom: free.height - free.bottom };
    for (let n = 0; n < sentences.length; n++) {
      const lastToken = this.trace.lastOf(sentences[n]);
      scene.position(lastToken, 0, worldPoint);
      worldPoint.x += scene.tokW[lastToken] / 2 + CARD_GAP;
      worldPoint.y = scene.floor * DY;
      if (scene.tilesOn) worldPoint.y += TILE_HEIGHT / 2;             // level with the middle of the word tiles
      const cardTop = this.cards.place(n, worldPoint, area);
      // the next card belongs to the row behind, which is higher on screen: keep it above this one
      if (cardTop !== null) area.bottom = cardTop;
    }
  }

  // ------------------------------------------------------------------ frame

  /** Called once per frame: move on, then bring everything on screen up to date. */
  update(dt, time) {
    if (!this.trace || !this.visible) return;
    this._advanceRide(dt);
    this._followFloor(dt);
    this._updateScene(dt, time);
    this._updateLabels();
    this._updateForFloor();
    this._updatePlayButton();
  }

  /** Move the wanted floor on while a ride is going: the plain ride at a steady rate, or the story. */
  _advanceRide(dt) {
    const topFloor = this.trace.L;
    if (this.playing && !this.app.rig.travel) {
      this.floorTarget = Math.min(topFloor, this.floorTarget + dt * this.playRate);
      if (this.floorTarget >= topFloor) this.playing = false;
    }
    if (this.story) this._storyFrame(dt);
  }

  /**
   * Let the floor that is shown, and the camera, follow the wanted floor smoothly: each
   * frame they cover a share of what is left. 1 - exp(-rate * dt) is that share; it makes
   * the movement look the same at any frame rate.
   */
  _followFloor(dt) {
    const scene = this.scene;
    const rig = this.app.rig;
    const share = 1 - Math.exp(-dt * FLOOR_FOLLOW);
    scene.floor = approach(scene.floor, this.floorTarget, share);

    // Gliding between floors moves the camera and its orbit centre by the same amount, so
    // whatever angle the viewer has chosen is kept and orbiting keeps working on the way.
    if (this.pose === 'floor' && !rig.travel && rig.mode === 'orbit') {
      const next = approach(this.camFloor, this.floorTarget, share);
      const rise = (next - this.camFloor) * DY;
      if (rise !== 0) {
        this.app.camera.position.y += rise;
        rig.controls.target.y += rise;
      }
      this.camFloor = next;
    }
    // the scene fades between its two looks: 1 = close up on a floor, 0 = the whole tower
    const wantedFocus = this.pose === 'floor' ? 1 : 0;
    scene.focus += (wantedFocus - scene.focus) * (1 - Math.exp(-dt * FOCUS_FOLLOW));
  }

  /** Tell the 3D scene what to show (tiles or spheres) and let it bring its objects up to date. */
  _updateScene(dt, time) {
    const scene = this.scene;
    const closeUp = this.pose === 'floor';
    scene.tilesOn = closeUp;                                   // close up: word tiles; whole tower: spheres
    scene.update(dt, time);
    // Close up, only the current floor is drawn in full: its own guess, and the bridges on it.
    scene.slab = closeUp ? 0 : Infinity;
    for (const word of this.words) {
      word.hide = scene.tilesOn;                               // close up the tiles carry the words
    }
  }

  /** Keep the labels that sit in the picture where they belong, and make them again when the attention shown has changed. */
  _updateLabels() {
    const scene = this.scene;
    if (scene.attentionVersion !== this._attentionSeen) {
      this._attentionSeen = scene.attentionVersion;
      this._makeHints();
      this._makeShareLabels();
    }
    this._placeShareLabels();
    this._placeHints();
    this._updateFloorKey();
    this._updateFirstNote();
    if (this.lineChoice && !this._lineChoiceStillShown()) this._clearLine();
  }

  /**
   * The read-outs, the answer cards, the meters and the drawer only change when the whole
   * floor, the rows, the selection or the head change. Each has a "key", a short text made
   * of what it depends on, and is written again only when its key is a new one. Their
   * places on screen are set on every frame.
   */
  _updateForFloor() {
    const scene = this.scene;
    const floor = Math.round(scene.floor);
    if (floor !== this._whole) {
      this._whole = floor;
      this._readouts();
    }
    const cardKey = `${floor}|${scene.towers.join()}`;
    if (cardKey !== this._cardKey) {
      this._cardKey = cardKey;
      this._fillCards(floor);
    }
    this._placeCards();
    const meterKey = `${floor}|${scene.towers.join()}|${scene.selected}|${scene.tilesOn}`;
    if (meterKey !== this._meterKey) {
      this._meterKey = meterKey;
      this._fillMeters(floor);
    }
    this._placeMeters();
    const drawerKey = `${floor}|${scene.selected}|${scene.head}|${this.drawerOpen}|${scene.towers.join()}`;
    if (drawerKey !== this._drawerKey) {
      this._drawerKey = drawerKey;
      this._drawer();
    }
  }

  /** The Play button says Pause while a ride is going. */
  _updatePlayButton() {
    const button = this.el.querySelector('#tw-play');
    if (!button) return;
    const label = this.riding ? 'Pause' : 'Play';
    if (button.textContent !== label) button.textContent = label;
  }

  // --------------------------------------------------------------------- UI

  /**
   * Write the control strip, the tower's part of the More menu and the ruler. In order:
   * the HTML of the strip, then the listeners of its buttons, then the menu and the ruler.
   */
  render() {
    if (!this.visible || !this.lab.active) return;
    if (!this.trace) {
      this.el.innerHTML = '<div class="row muted">Loading the model’s activations…</div>';
      this.el.hidden = false;
      return;
    }
    this.el.innerHTML = this._stripHtml();
    this.el.hidden = false;
    this._listenToStrip();
    if (this.textOpen) this._listenToTextRow();
    this._renderMore();

    // the ruler: one mark per floor, the top floor at the top
    this.ruler.innerHTML = this._rulerHtml();
    this.ruler.hidden = false;
    // everything was written anew: have the next frame fill in the floor number and the drawer
    this._whole = -1;
    this._drawerKey = '';
  }

  /** The HTML of the strip: one row of buttons, then a note if there is one, then the text row if it is open. */
  _stripHtml() {
    return `
      <div class="row tower">
        <span id="tw-examples" role="group" aria-label="Examples">${this._exampleButtonsHtml()}</span>
        ${this._currentNameHtml()}
        <button id="tw-down" title="Down one floor (↓ or scroll)" aria-label="Down one floor">▼</button>
        <span class="title" id="tw-floor"></span>
        <button id="tw-up" title="Up one floor (↑ or scroll)" aria-label="Up one floor">▲</button>
        <button id="tw-play" class="primary" title="${this._playTitle()}">Play</button>
      </div>
      ${this._noteRowHtml()}
      ${this._textRowHtml()}`;
  }

  /** One button for every example that has its own button; the current one is marked. */
  _exampleButtonsHtml() {
    let html = '';
    for (const example of this.lab.index?.examples ?? []) {
      if (!example.button || example.id !== 'capital') continue;
      const isCurrent = example.id === this.lab.exampleId;
      let classes = 'example';
      if (isCurrent) classes += ' active';
      html += `<button class="${classes}" data-example="${escapeHtml(example.id)}" aria-pressed="${isCurrent}">${escapeHtml(example.title)}</button>`;
    }
    return html;
  }

  /**
   * The name of what is shown now, when it has no button of its own: an example from the
   * More menu, or the viewer's own text. Empty when the current example has a button.
   */
  _currentNameHtml() {
    for (const example of this.lab.index?.examples ?? []) {
      if (example.button && example.id === this.lab.exampleId) return '';
    }
    const entry = this.lab.exampleEntry();
    const name = entry ? entry.title : 'Your text';
    return `<span id="tw-name" title="What is shown now.">${escapeHtml(name)}</span>`;
  }

  /** What the Play button says it will do when the pointer rests on it. */
  _playTitle() {
    const captions = this.trace.story.length;
    if (captions === 0) return 'Ride from the bottom floor to the top (Space)';
    return `Ride up the tower with ${captions} short captions (Space). Every caption is checked against the model.`;
  }

  /**
   * One line under the buttons: what was removed and what that did to the answer, or what
   * the clicked attention line is. Empty when there is neither.
   */
  _noteRowHtml() {
    const removal = this.trace.intervention;
    let note = '';
    if (removal) note = removalNoteHtml(removal);
    else if (this.lineChoice) note = lineNoteHtml(this.lineChoice);
    if (!note) return '';
    return `<div class="row tower note">${note}</div>`;
  }

  /** The row where a sentence can be typed, if it is open. */
  _textRowHtml() {
    if (!this.textOpen) return '';
    const disabled = this.lab.busy ? ' disabled' : '';
    const runLabel = this.lab.busy ? 'Running…' : 'Run the model';
    return `<div class="row tower">
        <textarea id="tw-text" rows="2" spellcheck="false" placeholder="Enter one sentence"></textarea>
        <button id="tw-run" class="primary"${disabled}>${runLabel}</button>
        <button id="tw-text-close" aria-label="Close" title="Close (Esc)">×</button>
      </div>`;
  }

  /** How many typed sentences the model is run on. */
  _maxSentences() {
    return 1;
  }

  /** Say what the buttons of the strip do. */
  _listenToStrip() {
    const strip = this.el;
    for (const button of strip.querySelectorAll('[data-example]')) {
      button.addEventListener('click', () => this._openExample(button.dataset.example));
    }
    strip.querySelector('#tw-down').addEventListener('click', () => this.stepFloor(-1));
    strip.querySelector('#tw-up').addEventListener('click', () => this.stepFloor(1));
    strip.querySelector('#tw-play').addEventListener('click', () => this.play());
    strip.querySelector('#tw-reset')?.addEventListener('click', () => this.lab.resetIntervention());
    strip.querySelector('#tw-remove')?.addEventListener('click', () => this.removeHead());
  }

  /** The text row: remember what is typed (the strip is written again often), and its two buttons. */
  _listenToTextRow() {
    const strip = this.el;
    const text = strip.querySelector('#tw-text');
    text.value = this._typed;
    text.addEventListener('input', () => {
      this._typed = text.value;
    });
    strip.querySelector('#tw-text-close').addEventListener('click', () => {
      this.textOpen = false;
      this.render();
    });
    strip.querySelector('#tw-run').addEventListener('click', () => this._runTyped(text.value));
  }

  /** Run the model on what was typed: one sentence per line, empty lines left out. */
  _runTyped(typed) {
    const sentences = [];
    for (const line of typed.split('\n')) {
      const sentence = line.trim();
      if (sentence) sentences.push(sentence);
    }
    if (!sentences.length) {
      toast('Type at least one sentence.');
      return;
    }
    if (sentences.length > 1) {
      toast('Enter one sentence on a single line for this demo.');
      return;
    }
    this.lab.runCustom(sentences.slice(0, this._maxSentences()));
  }

  /** Load one of the recorded examples; say so if its file cannot be read. */
  _openExample(id) {
    this.lab.loadExample(id).catch((error) => toast(error.message));
  }

  /**
   * The tower's part of the More menu: the examples that have no button of their own, the
   * whole tower, a second sentence, which attention head is shown, and running the model
   * again without one head.
   */
  _renderMore() {
    const trace = this.trace;
    const removal = trace.intervention;
    const recorded = this.lab.recorded();
    const canCompare = trace.meta.sentences.length > 1 && !removal;

    let headOptions = `<option value="-1">Average of ${trace.H} heads</option>`;
    for (let head = 0; head < trace.H; head++) {
      headOptions += `<option value="${head}">Head ${head + 1}</option>`;
    }
    let removeList = '';
    if (recorded.length > 0) {
      let removeOptions = '<option value="">None</option>';
      for (let k = 0; k < recorded.length; k++) {
        const record = recorded[k];
        const isCurrent = removal && removal.layer === record.layer && removal.head === record.head;
        removeOptions += `<option value="${k}"${isCurrent ? ' selected' : ''}>Floor ${record.layer} · head ${record.head + 1} · ${escapeHtml(record.why)}</option>`;
      }
      removeList = `<label title="Run the model again with one attention head switched off. These runs are recorded; they were picked by measuring every head, not by how they look. With the local server you can remove any head: click an amber line, then press Delete.">Remove a head
        <select id="tw-cut" aria-label="Remove an attention head">${removeOptions}</select></label>`;
    }
    let moreExamples = '';
    for (const example of this.lab.index?.examples ?? []) {
      if (example.button) continue;
      const isCurrent = example.id === this.lab.exampleId;
      moreExamples += `<button role="menuitem" class="${isCurrent ? 'active' : ''}" data-example="${escapeHtml(example.id)}" title="${escapeHtml(example.sentences[0])}">${escapeHtml(example.title)}</button>`;
    }
    this.moreSection.innerHTML = `
      <div class="more-head">More examples</div>
      ${moreExamples}
      <div class="more-head">This example</div>
      <button id="tw-whole" role="menuitem" title="Show every floor at once (O)">Whole tower</button>
      <button id="tw-compare" role="menuitem" class="${this.compare ? 'active' : ''}"${canCompare ? '' : ' disabled'} title="Put a second sentence of this example behind the first, as a second row, and show how alike the words they share are (C)">Compare two sentences</button>
      <label title="Which of the ${trace.H} attention heads the amber highlighting shows ([ and ] step through them)">Attention head
        <select id="tw-head" aria-label="Attention head">${headOptions}</select></label>
      ${removeList}`;
    this.moreSection.hidden = false;

    const find = (id) => this.moreSection.querySelector(id);
    for (const button of this.moreSection.querySelectorAll('[data-example]')) {
      button.addEventListener('click', () => this._openExample(button.dataset.example));
    }
    find('#tw-whole').addEventListener('click', () => this.overview());
    find('#tw-compare').addEventListener('click', () => { this.stopStory(); this.setCompare(!this.compare); });
    find('#tw-head').value = String(this.scene.head);
    find('#tw-head').addEventListener('change', (event) => this.setHead(Number(event.target.value)));
    find('#tw-cut')?.addEventListener('change', (event) => {
      const record = recorded[Number(event.target.value)];
      if (event.target.value === '') this.lab.resetIntervention();
      else if (record) this.removeHead(record.layer, record.head, 0);       // recordings are of the first sentence
    });
  }

  /** The ruler: one button per floor, the top floor first. A dot marks a floor where the top guess changes. */
  _rulerHtml() {
    const trace = this.trace;
    const changes = trace.guessChanges(trace.lastOf(0));
    let html = '<span class="cap">floor</span>';
    for (let layer = trace.L; layer >= 0; layer--) {
      let title = `Go to floor ${layer}`;
      if (layer === 0) title += ' (the input)';
      if (layer === trace.L) title += ' (the output)';
      let cls = '';
      if (changes.includes(layer)) {
        cls = ' class="turn"';
        title += ' · the top guess changes here';
      }
      html += `<button data-f="${layer}"${cls} title="${title}">${layer}</button>`;
    }
    if (changes.length > 0) html += '<span class="cap key">● top guess changes</span>';
    return html;
  }

  /** The attention head that is shown, in words: "head 4", or "average of 16 heads". */
  _headName() {
    if (this.scene.head < 0) return `average of ${this.trace.H} heads`;
    return `head ${this.scene.head + 1}`;
  }

  /**
   * The drawer: details of the selected token on the current floor. Numbers and short
   * labels only. From top to bottom: how much the word changed, the next-word guesses,
   * where it looks, and the same word in other sentences.
   */
  _drawer() {
    const trace = this.trace;
    const scene = this.scene;
    const token = scene.selected;
    if (!this.visible || !this.lab.active || !trace || !this.drawerOpen || token < 0 || !scene.shown(token)) {
      this.panel.hidden = true;
      return;
    }
    const layer = Math.round(scene.floor);
    const info = trace.tokens[token];
    const sentence = trace.sentence(info.sentence);
    const color = scene.colorOf(info.sentence);
    const attentionRow = trace.attentionRow(token, layer, scene.head);       // nothing on floor 0
    const twins = this._twinsElsewhere(token);

    let guessNote = 'Rough on early floors';
    if (layer === trace.L) guessNote = 'Top floor: the model’s real output';
    let looksNote = '';
    if (attentionRow) looksNote = '<div class="note">Where it looks, not why</div>';
    let twinsPart = '';
    if (twins.length) {
      twinsPart = `<h3 title="How alike this token’s state is to the same token in the other sentence, measured in all 1,024 dimensions.">Same word elsewhere</h3>${this._twinsHtml(token, twins, layer)}`;
    }
    this.panel.innerHTML = `
      <button class="x" aria-label="Close">×</button>
      <h2>${escapeHtml(plainToken(info.text))}</h2>
      <div class="cat"><span class="dot" style="color:${color}"></span>sentence ${info.sentence + 1} · word ${info.pos + 1} of ${sentence.tokens.length} · floor ${layer}</div>
      ${this._changedHtml(token, layer, color)}
      <h3 title="The model’s read-out applied to this token on this floor: its five most likely next words.">Next-word guess</h3>
      ${this._guessesHtml(token, layer)}
      <div class="note">${guessNote}</div>
      <h3 title="The share of this token’s attention that goes to each earlier token on this floor.">Looks at · ${this._headName()}</h3>
      ${this._looksHtml(token, attentionRow, color)}
      ${looksNote}
      ${twinsPart}`;
    this.panel.hidden = false;
    this._listenToDrawer();
  }

  /** The close button of the drawer, and its rows that stand for a token: a click selects that token. */
  _listenToDrawer() {
    this.panel.querySelector('.x').addEventListener('click', () => this.select(-1));
    for (const row of this.panel.querySelectorAll('[data-i]')) {
      row.addEventListener('click', () => {
        this.select(Number(row.dataset.i));
        this.drawerOpen = true;
      });
    }
  }

  /** How much this word changed on its way up to this floor, as a bar (the same value as the tile's brightness). */
  _changedHtml(token, layer, color) {
    if (layer === 0) return '';                                // floor 0 is the input: nothing is below it
    const row = drawerRowHtml(`class="nb static change" style="color:${color}"`, 'since the floor below', '', this.trace.changeShare(layer, token));
    return `<h3 title="How much this word’s internal state changed between the floor below and this one.">Changed on this floor</h3>
        ${row}`;
  }

  /** The model's most likely next words after this token on this floor, one row each. */
  _guessesHtml(token, layer) {
    let html = '';
    for (const guess of this.trace.lens(layer, token)) {
      const share = `${(guess.p * 100).toFixed(0)}%`;
      html += drawerRowHtml('class="nb static" style="color:var(--purple)"', escapeHtml(showToken(guess.text)), share, guess.p);
    }
    return html;
  }

  /** The tokens this one looks at most, largest share first. A click on a row selects that token. */
  _looksHtml(token, attentionRow, color) {
    if (!attentionRow) return '<div class="note">Floor 0 is the input: no attention yet</div>';
    const largestFirst = [...attentionRow].sort((one, other) => other.w - one.w);      // a sorted copy; w is the share
    let html = '';
    for (const entry of largestFirst.slice(0, DRAWER_LOOKS)) {
      let name = 'itself';
      if (entry.i !== token) name = escapeHtml(showToken(this.trace.tokens[entry.i].text));
      const share = `${(entry.w * 100).toFixed(0)}%`;
      html += drawerRowHtml(`class="nb" data-i="${entry.i}" style="color:${color}"`, name, share, entry.w);
    }
    return html;
  }

  /**
   * The same word in other sentences. Only sentences that this example offers in the tower
   * count (see sentenceLimit), and any sentence that is shown now.
   */
  _twinsElsewhere(token) {
    const trace = this.trace;
    const ownSentence = trace.tokens[token].sentence;
    const twins = [];
    for (const twin of trace.twins(token)) {
      const sentence = trace.tokens[twin].sentence;
      if (sentence === ownSentence) continue;
      if (sentence < this.sentenceLimit || this.scene.shown(twin)) twins.push(twin);
    }
    return twins;
  }

  /** One row per twin: which sentence it is in, a small chart of the similarity on every floor, and the value on this floor. */
  _twinsHtml(token, twins, layer) {
    const trace = this.trace;
    let html = '';
    for (const twin of twins) {
      const sentence = trace.tokens[twin].sentence;
      const alike = trace.cos(layer, token, twin).toFixed(2);
      html += `<div class="twin" data-i="${twin}" title="Cosine similarity of the two 1,024-number states on every floor; the line marks this floor"><span class="dot" style="color:${this.scene.colorOf(sentence)}"></span>
        <span class="where">sentence ${sentence + 1}</span>${this._sparkline(token, twin, layer)}<span class="s">${alike}</span></div>`;
    }
    return html;
  }

  /**
   * A small line chart (SVG): the cosine similarity of two tokens on every floor, from floor
   * 0 on the left to the top floor on the right, 1 at the top and 0 (or less) at the bottom.
   * A vertical line marks the current floor.
   */
  _sparkline(token, twin, layer) {
    const trace = this.trace;
    const points = [];
    for (let floor = 0; floor <= trace.L; floor++) {
      const x = floor / trace.L * SPARK_WIDTH;
      const alike = Math.max(0, trace.cos(floor, token, twin));
      const y = SPARK_HEIGHT - SPARK_PAD - alike * (SPARK_HEIGHT - 2 * SPARK_PAD);
      points.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    const markX = (layer / trace.L * SPARK_WIDTH).toFixed(1);
    return `<svg width="100%" height="${SPARK_HEIGHT}" viewBox="0 0 ${SPARK_WIDTH} ${SPARK_HEIGHT}" preserveAspectRatio="none" role="img" aria-label="Similarity on every floor"><polyline points="${points.join(' ')}" fill="none" stroke="#78e5d7" stroke-width="1.6"/><line x1="${markX}" x2="${markX}" y1="0" y2="${SPARK_HEIGHT}" stroke="#b4a2ff" stroke-width="1.6"/></svg>`;
  }

  /** Write the floor number into the strip and mark that floor on the ruler. */
  _readouts() {
    const floor = this._whole;
    const label = this.el.querySelector('#tw-floor');
    if (label) label.textContent = `Floor ${floor} of ${this.trace.L}`;
    for (const mark of this.ruler.querySelectorAll('[data-f]')) {
      mark.classList.toggle('now', Number(mark.dataset.f) === floor);
    }
  }
}

/**
 * Distance in pixels from the point (x, y) to the straight piece from a to b.
 * The nearest point of the piece is found by projecting (x, y) onto it; `along` says
 * how far along the piece that is, from 0 (at a) to 1 (at b).
 */
function distanceToSegment(x, y, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lengthSquared = dx * dx + dy * dy || 1;
  let along = ((x - a.x) * dx + (y - a.y) * dy) / lengthSquared;
  along = Math.min(1, Math.max(0, along));
  return Math.hypot(x - (a.x + along * dx), y - (a.y + along * dy));
}

/**
 * The direction from a target towards a camera that stands at the given angles (radians):
 * azimuth is how far round to the side, elevation how far above. The vector has length 1.
 */
function directionFrom(azimuth, elevation) {
  return new THREE.Vector3(Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation));
}

/**
 * The free part of the screen in the units of the camera's picture, where -1 and 1 are the
 * edges: { left, right, bottom, top }. `free` is what _free returns, in pixels.
 */
function freePicture(free) {
  return {
    left: -1 + (2 * free.left) / free.width,
    right: 1 - (2 * free.right) / free.width,
    bottom: -1 + (2 * free.bottom) / free.height,
    top: 1 - (2 * free.top) / free.height,
  };
}

/**
 * The rectangle that the box min..max covers in the picture of a camera that looks at
 * `target` from `distance` away: { left, right, bottom, top }, where -1 and 1 are the edges
 * of the picture. `right`, `up` and `back` are the camera's three axes.
 */
function pictureBox(min, max, target, back, right, up, distance, tanHalfLens, aspect) {
  const box = { left: Infinity, right: -Infinity, bottom: Infinity, top: -Infinity };
  for (const x of [min.x, max.x]) {
    for (const y of [min.y, max.y]) {
      for (const z of [min.z, max.z]) {
        // the corner as seen from the camera, which stands at target + back * distance
        corner.set(x, y, z).sub(target).addScaledVector(back, -distance);
        const depth = Math.max(NEAREST_DEPTH, -corner.dot(back));
        // perspective: the further away a corner is, the nearer it lands to the middle
        const across = corner.dot(right) / (depth * tanHalfLens * aspect);
        const upwards = corner.dot(up) / (depth * tanHalfLens);
        box.left = Math.min(box.left, across);
        box.right = Math.max(box.right, across);
        box.bottom = Math.min(box.bottom, upwards);
        box.top = Math.max(box.top, upwards);
      }
    }
  }
  return box;
}

/** Which way a scroll goes: scrolling up (a negative number) is one floor up, scrolling down one floor down. */
function floorStepOf(scrolled) {
  if (scrolled < 0) return 1;
  return -1;
}

/** Seconds the story takes to glide from one floor to another: longer for more floors, within limits. */
function glideSeconds(fromFloor, toFloor) {
  if (fromFloor === toFloor) return 0;
  const seconds = Math.abs(toFloor - fromFloor) * GLIDE_PER_FLOOR;
  return Math.min(GLIDE_MAX, Math.max(GLIDE_MIN, seconds));
}

/** One step of a smooth approach: from `from`, cover `share` of the way to `to`. Once it is nearly there it lands exactly. */
function approach(from, to, share) {
  if (Math.abs(to - from) < ARRIVED) return to;
  return from + (to - from) * share;
}

/** A token as it is written in a sentence of the strip, safe to put into HTML. */
function wordHtml(text) {
  return escapeHtml(plainToken(text));
}

/**
 * The note after a head was removed, for example
 * "Floor 1 · head 4 removed: Tokyo 47% → a 14% · Tokyo now 0%", and the Reset button.
 * The last part is only there when the top guess became another word.
 */
function removalNoteHtml(removal) {
  const before = `${wordHtml(removal.before.text)} ${percent(removal.before.p)}`;
  const after = `${wordHtml(removal.after.text)} ${percent(removal.after.p)}`;
  let text = `Floor ${removal.layer} · head ${removal.head + 1} removed: <b>${before}</b> → <b>${after}</b>`;
  if (removal.after.text !== removal.before.text) {
    text += ` · ${wordHtml(removal.before.text)} now ${percent(removal.beforeNow)}`;
  }
  return `<span>${text}</span><button id="tw-reset" title="Back to the untouched model">Reset</button>`;
}

/** The note about the attention line that was clicked, and the button that removes its head. */
function lineNoteHtml(choice) {
  const headNumber = choice.head + 1;
  const text = `Head ${headNumber} carries ${percent(choice.share)} of this look`;
  return `<span>${text}</span><button id="tw-remove" title="Run the model again without this head (Delete)">Remove head ${headNumber}</button>`;
}

/**
 * One row of the drawer: a dot, a label, a value and a bar. `attributes` are the row's
 * own HTML attributes (its classes and colour), `share` (0 to 1) is the length of the bar.
 */
function drawerRowHtml(attributes, label, value, share) {
  return `<div ${attributes}><span class="dot"></span><span class="l">${label}</span><span class="s">${value}</span>${drawerBarHtml(share)}</div>`;
}

/** A bar of the drawer: its width is the share as a percentage, but never so short that it cannot be seen. */
function drawerBarHtml(share) {
  const width = Math.max(2, Math.min(100, share * 100));
  return `<i class="bar" style="width:${width.toFixed(0)}%"></i>`;
}
