// Application controller: builds the scene of the Related words tab, owns the chosen word
// and the tab that is open, and runs the frame loop. UI modules call into this; scene
// modules know nothing about the page.

import * as THREE from 'three';
import { bus, state } from './core/state.js';
import { createRenderer } from './core/renderer.js';
import { Universe, KIND, STATE, isImageKind } from './scene/universe.js';
import { ConceptCloud } from './scene/conceptCloud.js';
import { ImageCloud } from './scene/imageCloud.js';
import { Environment } from './scene/environment.js';
import { Labels } from './scene/labels.js';
import { Board, NEIGHBOUR_COUNT, percent } from './scene/board.js';
import { PhotoRow, PHOTO_COUNT } from './scene/photoRow.js';
import { Picker } from './interact/picker.js';
import { CameraRig } from './interact/cameraRig.js';
import { EmbedClient } from './ai/embedClient.js';

// Frame loop
const MAX_FRAME_SECONDS = 0.1;               // a long pause (another tab was in front) counts as one tenth of a second
const DIMMING_RATE = 5;                      // how quickly the map behind a board dims and brightens again

// The board
const BOARD_MORPH_SECONDS = 1.4;             // the neighbours take this long to move onto the board
const BOARD_TRAVEL_SECONDS = 1.6;            // the camera takes this long to fly to the board
const BOARD_FOV_KICK = 6;                    // degrees the view widens in the middle of that flight
const BOARD_CAMERA_OFFSET = new THREE.Vector3(0, 38, 72);   // from the point the camera looks at to the camera: above and in front
const BOARD_LOOK_BELOW = 8;                  // the camera looks at a point this far under the middle of the board
const REGION_NAMES_SHOWN = 5;                // region names written large on the dimmed map behind a board
const INPUT_EVENTS = ['pointerdown', 'keydown', 'wheel'];   // any of these stops the slow turn of the camera
const HEADING_HEIGHT = 195;                  // pixels at the top of the page taken by the line, the five words and the trail

// A phrase typed by the viewer
const MAX_PHRASE_LENGTH = 80;                // letters kept of a typed phrase
const TYPED_NOTE = 'computed in your browser';   // written beside a typed phrase in the middle of the board

// Pointer
const CLICK_MAX_MOVE = 5;                    // pixels; a press that moves further is a drag

export class App {
  /** `data` is what loadUniverse() returns, `canvas` the 3D picture, `labelRoot` the element the labels go into. */
  constructor(data, canvas, labelRoot) {
    this.canvas = canvas;
    const made = createRenderer(canvas);
    this.renderer = made.renderer;
    this.scene = made.scene;
    this.camera = made.camera;
    this.composer = made.composer;
    this.bloom = made.bloom;
    this.view = made.view;
    this.resize = made.resize;
    this.updateScale = made.updateScale;
    this.u = new Universe(data);
    this.layout = 'umap';
    this.state = state;                           // what is shown now (handy in the console and for the tests)

    // Uniforms shared by every material that draws universe items.
    this.shared = {
      uMix: { value: 1 }, uTime: { value: 0 }, uScale: { value: this.view.scale },
      uFocus: { value: 0 }, uHoverId: { value: -1 },
    };
    // uFocus says how much the map is dimmed (0 = not at all, 1 = fully). It changes smoothly:
    // each frame it moves a little towards this value.
    this.focusTarget = 0;

    this._buildScene();
    this._buildInteraction(labelRoot);

    this.embed = new EmbedClient(this.u, (status) => bus.emit('model', status));
    this.clock = new THREE.Clock();
    this.time = 0;
    this.bloomOn = true;
    this.lab = null;                              // LLM Lab (src/lab/lab.js), attached by main.js

    this._bindPointer();
    this._loop = this._loop.bind(this);
  }

  /** Create everything that is drawn on the Related words tab and add it to the scene. */
  _buildScene() {
    const u = this.u;
    this.env = new Environment(u);
    this.cloud = new ConceptCloud(u, this.shared);
    this.images = new ImageCloud(u, this.shared, this.renderer);
    this.board = new Board(u.capacity);
    this.photoRow = new PhotoRow(u, this.camera, this.canvas);
    this.scene.add(this.env.group, this.board.mesh, this.images.mesh, this.cloud.mesh, this.photoRow.group);
  }

  /** Labels, camera control and picking. */
  _buildInteraction(labelRoot) {
    this.labels = new Labels(this.u, this.camera, this.view, labelRoot);
    this.labels.regionNamesBelow = HEADING_HEIGHT;         // no region name behind the heading
    this.rig = new CameraRig(this.camera, this.canvas, () => this.updateScale());
    this.picker = new Picker(this.u, this.camera, this.view, this.canvas);
    // the picker asks the app which items may be hovered and clicked right now
    this.picker.canPick = (index) => this._canPick(index);
  }

  // ------------------------------------------------------------------ boot

  /** Start drawing. `onMap` is true when the page opens on the Related words tab and not on the LLM Lab. */
  start({ onMap = false } = {}) {
    if (onMap) this.rig.autoRotate = true;       // the map turns slowly until the viewer touches it
    requestAnimationFrame(this._loop);
  }

  /** One frame: move everything forward by the time that has passed, then draw. */
  _loop() {
    requestAnimationFrame(this._loop);
    const dt = Math.min(this.clock.getDelta(), MAX_FRAME_SECONDS);     // seconds since the last frame
    this.time += dt;
    state.time = this.time;
    const u = this.u;
    const shared = this.shared;

    u.update(dt);
    this.rig.update(dt);

    shared.uMix.value = u.mix;
    shared.uTime.value = this.time;
    shared.uScale.value = this.view.scale;
    // each frame the dimming covers a share of the remaining way to its target, so it eases in
    shared.uFocus.value += (this.focusTarget - shared.uFocus.value) * Math.min(1, dt * DIMMING_RATE);

    this.cloud.update();
    this.images.update();
    this.env.update(dt, this.time);
    this.board.update(dt);
    this.photoRow.update(dt, this.images.atlas);
    if (this.lab?.active) this.lab.update(dt, this.time);
    this.labels.update();
    u.moved = false;

    this.composer.render();
    bus.emit('frame', dt);
  }

  // --------------------------------------------------------------- pointer

  /** Mouse, pen and touch on the 3D picture: hover and click. (Dragging is the camera rig's job.) */
  _bindPointer() {
    this.pointer = {
      down: null,               // { x, y } where the button went down, while it is down
      lastMove: null,           // the latest move event
      hoverScheduled: false,    // true while a hover check is waiting for the next frame
    };
    const canvas = this.canvas;
    canvas.addEventListener('pointerdown', (event) => this._onPointerDown(event));
    canvas.addEventListener('pointermove', (event) => this._onPointerMove(event));
    canvas.addEventListener('pointerleave', () => this._onPointerLeave());
    canvas.addEventListener('pointerup', (event) => this._onPointerUp(event));
    // The camera turns slowly around the scene by itself. Any input, anywhere on the page, stops it.
    for (const name of INPUT_EVENTS) {
      window.addEventListener(name, () => { this.rig.autoRotate = false; }, { capture: true, passive: true });
    }
  }

  /** Remember where the button went down: a release near that point is a click. */
  _onPointerDown(event) {
    this.pointer.down = { x: event.clientX, y: event.clientY };
  }

  /** Picking is costly, so it runs at most once per frame, with the latest mouse position. */
  _onPointerMove(event) {
    const pointer = this.pointer;
    pointer.lastMove = event;
    if (pointer.hoverScheduled) return;
    pointer.hoverScheduled = true;
    requestAnimationFrame(() => {
      pointer.hoverScheduled = false;
      if (pointer.down || this.rig.busy) return;          // no hover while dragging or while the camera flies
      const { clientX, clientY } = pointer.lastMove;
      if (state.mode === 'llm') {
        this.lab.hover(this.lab.pick(clientX, clientY));
        return;
      }
      // a photo of the row shows its credit; otherwise the word under the pointer is highlighted
      const photoTile = this.photoRow.tileAt(clientX, clientY);
      this.photoRow.setHovered(photoTile);
      if (photoTile >= 0) this.hover(-1);
      else this.hover(this.picker.pick(clientX, clientY));
    });
  }

  /** The pointer left the picture: nothing is hovered any more. */
  _onPointerLeave() {
    if (state.mode === 'llm') {
      this.lab.hover(this.lab.kind === 'tower' ? null : -1);
      return;
    }
    this.hover(-1);
    this.photoRow.setHovered(-1);
  }

  /** A release without much movement is a click: the word under it becomes the middle of the board. */
  _onPointerUp(event) {
    const pointer = this.pointer;
    if (!pointer.down) return;
    const moved = Math.hypot(event.clientX - pointer.down.x, event.clientY - pointer.down.y);
    pointer.down = null;
    if (moved > CLICK_MAX_MOVE) return;                   // it was a drag, not a click
    if (state.mode === 'llm') {
      this.lab.select(this.lab.pick(event.clientX, event.clientY));
      return;
    }
    const index = this.picker.pick(event.clientX, event.clientY);
    if (index < 0) return;                                // empty space: nothing happens (Esc clears the board)
    this.select(index);
  }

  /**
   * May item `index` be hovered and clicked right now? Photos never (only a word can be the
   * middle). While a board is shown, only its 8 words: the dimmed map behind it is a backdrop.
   */
  _canPick(index) {
    if (isImageKind(this.u.kind[index])) return false;
    if (state.selected < 0) return true;
    for (const neighbour of state.neighbours) {
      if (neighbour.i === index) return true;
    }
    return false;
  }

  /** Highlight the item under the pointer (-1 for none) and show its label. */
  hover(index) {
    if (index === state.hovered) return;
    state.hovered = index;
    this.shared.uHoverId.value = index;
    this.canvas.classList.toggle('pointing', index >= 0);
    if (index >= 0) this.labels.set('hover', [{ i: index, cls: 'nb' }]);
    else this.labels.set('hover', []);
  }

  // ------------------------------------------------------------- selection

  /** Anything that acts on the Related words tab leaves the LLM Lab first. */
  _leaveLab() {
    if (state.mode === 'llm') this.setMode('explore');
  }

  /**
   * Choose word `index`. It becomes the middle of the board, and its 8 most similar words
   * (measured on the full stored vectors, not on the map) move from the map onto the board.
   */
  select(index) {
    if (index < 0 || index >= this.u.count) return;
    if (isImageKind(this.u.kind[index])) return;          // only a word can be the middle
    this._leaveLab();
    state.selected = index;
    const vector = this.u.space.vec(index);
    state.neighbours = this.u.nearestWords(vector, NEIGHBOUR_COUNT, index);
    state.photos = this.u.nearestPhotos(vector, PHOTO_COUNT);
    this._showBoard();
    bus.emit('select', index);
  }

  /** No word is chosen any more: the board goes and the map is bright again. */
  clearSelection() {
    if (state.selected < 0) return;
    this._hideBoard();
    state.selected = -1;
    state.neighbours = [];
    state.photos = [];
    this._refreshStates();
    bus.emit('select', -1);
  }

  /** Move the neighbours onto the board, light them up and fly the camera to its viewing place. */
  _showBoard() {
    const u = this.u;
    const layout = this.board.layoutFor(u.layouts[this.layout], state.selected, state.neighbours);
    u.morphTo(layout, BOARD_MORPH_SECONDS);
    this.board.show();
    this.photoRow.show(state.photos, this.board.centre);
    this.labels.set('board', [...this.board.ringLabels(), ...this.photoRow.labels()]);
    this.labels.regions = this._regionsNear(this.board.centre, REGION_NAMES_SHOWN);
    this._refreshStates();
    // The camera always ends at the same place relative to the board, so every board looks the
    // same size. It looks at a point straight under the middle: that lifts the board in the
    // picture and leaves room for the photos, and turning around that point keeps the board in place.
    const target = this.board.centre.clone();
    target.y -= BOARD_LOOK_BELOW;
    const position = target.clone().add(BOARD_CAMERA_OFFSET);
    this.rig.travelToPose(position, target, BOARD_TRAVEL_SECONDS, BOARD_FOV_KICK);
  }

  /** The `count` regions (category numbers) whose middles are nearest to `point`, nearest first. */
  _regionsNear(point, count) {
    const { pos } = this.u.centroids();
    const regions = [];
    for (let c = 0; c < this.u.categories.length; c++) {
      const distance = Math.hypot(pos[c * 3] - point.x, pos[c * 3 + 1] - point.y, pos[c * 3 + 2] - point.z);
      regions.push({ category: c, distance });
    }
    regions.sort((first, second) => first.distance - second.distance);
    const nearest = [];
    for (const region of regions.slice(0, count)) nearest.push(region.category);
    return nearest;
  }

  /** Send the neighbours back to their places on the map and let the rings fade. */
  _hideBoard() {
    this.u.morphTo(this.u.layouts[this.layout], BOARD_MORPH_SECONDS);
    this.board.hide();
    this.photoRow.hide();
    this.labels.set('board', []);
    this.labels.regions = null;
  }

  /** Light up the chosen word and its 8 words, label them, and dim everything else. */
  _refreshStates() {
    const itemStates = [];           // [[index, STATE.x]] for the star shader
    const labelled = [];             // label entries, the word in the middle first
    if (state.selected >= 0) {
      // the word in the middle is written centred under its star (the style sheet moves it down),
      // so a long word does not run into the words on one side
      labelled.push({ i: state.selected, text: this._middleLabel(state.selected), cls: 'sel', center: true });
      itemStates.push([state.selected, STATE.SELECTED]);
      // each neighbour is labelled with its word and how alike it is to the word in the middle
      for (const neighbour of state.neighbours) {
        itemStates.push([neighbour.i, STATE.NEIGHBOUR]);
        const text = `${this.u.labels[neighbour.i]} ${percent(neighbour.s)}`;
        // the label is written on the outer side of the word, away from the middle
        labelled.push({ i: neighbour.i, text, cls: 'word', awayFrom: state.selected });
      }
    }
    this.u.setStates(itemStates);
    this.labels.set('sel', labelled);
    // while a word is chosen, everything else is dimmed and the "near" labels are hidden
    const wordChosen = state.selected >= 0;
    this.focusTarget = wordChosen ? 1 : 0;
    this.labels.showNear = !wordChosen;
  }

  /** What is written beside the word in the middle. A typed phrase says where its numbers come from. */
  _middleLabel(index) {
    const label = this.u.labels[index];
    if (this.u.kind[index] === KIND.USER_TEXT) return `${label} · ${TYPED_NOTE}`;
    return label;
  }

  /**
   * A phrase typed by the viewer becomes the middle of the board. A stored word is simply
   * chosen. Anything else is turned into a vector by the CLIP model running in the browser,
   * and its 8 words are the stored words most similar to that vector. Nothing is saved:
   * the phrase is gone after a reload. Returns the item number of the phrase.
   */
  async choosePhrase(text) {
    const phrase = text.trim().slice(0, MAX_PHRASE_LENGTH);
    if (!phrase) return -1;
    this._leaveLab();
    const known = this.u.find(phrase);            // a stored word, or a phrase typed earlier
    if (known >= 0) {
      this.select(known);
      return known;
    }
    if (this.u.count >= this.u.capacity) throw new Error('there is no room for more phrases; reload the page to start again');
    const vector = await this.embed.text(phrase);
    const index = this.u.addPhrase(phrase, vector, this.time, this.layout);
    this.env.shockwave(index, this.u.categories[this.u.cats[index]].rgb);
    this.select(index);
    return index;
  }

  /** Switch the map layout while keeping the selected word and its similarity scores. */
  setLayout(layout) {
    if (layout !== 'umap' && layout !== 'pca') return;
    if (layout === this.layout) return;
    this.layout = layout;
    if (state.selected >= 0) this._showBoard();
    else this.u.morphTo(this.u.layouts[layout], BOARD_MORPH_SECONDS);
    bus.emit('layout', layout);
  }

  // ------------------------------------------------------------------ tabs

  /** Open one of the two tabs: 'llm' (the LLM Lab) or 'explore' (Related words). */
  setMode(mode) {
    if (mode !== 'llm') mode = 'explore';        // old links name modes that are gone; they open Related words
    if (mode === state.mode) return;
    state.mode = mode;
    if (mode === 'llm') {
      this.clearSelection();
      this.hover(-1);
      this._showUniverse(false);
      this.lab.enter();
    } else {
      this.lab.exit();
      this._showUniverse(true);
      this.rig.reset();
      this.rig.autoRotate = true;                // the map turns slowly until the viewer touches it
    }
    this.labels.showNear = mode === 'explore';
    this.labels.showClusters = mode === 'explore';
    bus.emit('mode', mode);
  }

  /** Show or hide the map: its stars, its photos and its coloured clouds (the sky stays). */
  _showUniverse(isVisible) {
    const parts = [this.cloud.mesh, this.images.mesh, this.env.nebulae];
    for (const part of parts) part.visible = isVisible;
  }

  /** Switch the camera between orbiting and free flight. */
  toggleFly() {
    this.rig.setMode(this.rig.mode === 'fly' ? 'orbit' : 'fly');
    this.rig.autoRotate = false;
  }

  /** Switch the glow around bright things on or off. */
  toggleBloom() {
    this.bloomOn = !this.bloomOn;
    this.bloom.enabled = this.bloomOn;
  }
}
