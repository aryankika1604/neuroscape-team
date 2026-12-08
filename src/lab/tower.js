// The tower: the language model's own structure as a 3D scene.
//
// Position is structural only and carries no measured quantity:
//   x  where the token is written in the sentence (pieces of one word sit together)
//   y  the layer ("floor"): 0 at the bottom is the input, L at the top is the output
//   z  which sentence the token belongs to: two sentences stand as two rows, one behind the other
//
// Everything measured is drawn on top of that frame, one visual channel per quantity:
//   glow of a sphere, and thickness + brightness of the column below it
//        how far the token's state turned since the floor below (0 .. trace.turnScale degrees)
//   close up, the floor in focus shows word tiles instead (tiles.js): the same value is
//        the brightness of a tile and how far it is lifted off the floor. This lift is the
//        one place where height inside a floor is data; it is much smaller than a floor.
//   attention on the current floor (close up): the word tiles the selected token looks at
//        turn amber, and a thin line joins each of them to the selected token. How amber =
//        its share of that token's attention (one head, or the mean of all heads), relative
//        to the strongest word other than the first. The exact shares are printed by the view.
//   bridges between towers, joining the same token in two sentences on every floor
//        thickness and brightness = cosine similarity of the two states in the full
//        hidden dimension (0 = unrelated, 1 = identical)
// Selection and hover are rings, so that brightness never means anything but data.
//
// An intervention trace holds the same sentence twice: re-run with one attention head
// switched off, and untouched. The changed run is the tower; the untouched one is drawn
// behind it as a faint "ghost" from the changed floor up, joined to it by bridges.
//
// Reuses TubeBatch for all generated tubes and the Picker for ray casting; the floor,
// sphere, column and ring shaders are in shaders/tower.glsl.js.
//
// In this file a "token" is a token's index in trace.tokens, a "layer" is a floor number
// (0..L) and a "sentence" is a sentence's index in the trace.

import * as THREE from 'three';
import { TubeBatch, sampleBezier } from '../scene/tube.js';
import {
  floorVertex, floorFragment, tokenVertex, tokenFragment, columnVertex, columnFragment, ringVertex, ringFragment,
} from '../shaders/tower.glsl.js';
import { continuesWord, plainToken } from './trace.js';
import { WordTiles } from './tiles.js';

// ---- the frame: sizes in world units
export const DY = 7;                  // world units between two floors
export const DEPTH = 9;               // front-to-back size of a floor
export const TEXT = 2.3;              // height of the sentence text, world units
const SPHERE_RADIUS = 1.0;            // every token sphere has the same size
const CHAR_WIDTH = 1.5;               // width given to one character of a token
const MIN_CHARS = 2;                  // a one-letter token still gets room for its sphere
const WORD_GAP = 2.4;                 // space between two words; pieces of one word get none
const MARGIN = 4;                     // floor overhang beyond the first and last token
const ROW_GAP = 13;                   // distance between the two rows when two sentences are shown

// ---- colours
// Colour of the front row and of the back row. Neither is amber: amber means attention.
export const ROW_COLORS = ['#78e5d7', '#b4a2ff'];
const GHOST_DIM = 0.3;                // the ghost is the same colour, this much darker
const AMBER = new THREE.Color(1.0, 0.7, 0.24);          // attention lines (the tiles have the same colour)
const PALE = new THREE.Color(0.86, 0.92, 1.0);          // bridges

// ---- columns: one straight tube from a sphere to the same token's sphere one floor up
const COLUMN_RADIUS = 0.06;           // radius of a column whose token did not change at all
const COLUMN_GAIN = 0.3;              // extra radius of a column whose token turned by the full scale
const TUBE_SIDES = 6;                 // every tube in the tower has six sides

// ---- bridges: one tube between the same word in two rows
const BRIDGE_SEGMENTS = 8;
const BRIDGE_GAIN = 0.5;              // bridge radius when the two states are identical (cosine 1)

// ---- attention lines
export const ATTENTION_MIN = 0.02;    // attention shares below this are not shown
const MAX_LINES = 32;                 // room in the line buffers
const LINE_SEGMENTS = 24;
const LINE_RADIUS = 0.001;            // radius of an attention line, as a share of the floor's width: every
                                      // line is equally thin, and a long sentence (seen from further away) gets
                                      // lines that are still wide enough to draw
const LINE_BOW = 1.2;                 // how far a line rises above the two tiles it joins ...
const LINE_BOW_PER_UNIT = 0.12;       // ... plus this much per world unit between them
const LINE_OPACITY = 1.6;

// ---- rings around the selected sphere and the sphere under the pointer
const RING_SIZE = 4.2;                // side of the ring's square, in sphere radii
const SELECT_RING = { inner: 0.72, outer: 0.86, opacity: 0.95 };
const HOVER_RING = { inner: 0.74, outer: 0.8, opacity: 0.6 };

// ---- which floors are drawn (see uCut in the shaders)
const CUT_NOT_SET = 1e5;              // a half-range above this means "no limit yet"
const CUT_NO_LIMIT = 1e6;             // the half-range before the first frame
const CUT_SLAB_EXTRA = 0.35;          // with a limit: this much of a floor is drawn beyond the last floor shown
const CUT_TOWER_EXTRA = 20;           // without a limit: the whole tower and this many world units more
const CUT_SPEED = 4;                  // how fast the range opens and closes, per second

// A head light a little above and to the left of the viewer, given in the camera's own axes
// (x = to the right, y = up, z = towards the viewer).
const HEAD_LIGHT = new THREE.Vector3(-0.35, 0.55, 1);

// The Picker skips entries of this kind when told to (see _updatePickable).
const KIND_PICKABLE = 0;
const KIND_HIDDEN = 1;

// Scratch objects that are reused, so that rebuilding the scene allocates nothing.
const scratchMatrix = new THREE.Matrix4();
const noRotation = new THREE.Quaternion();
const scratchScale = new THREE.Vector3();
const pointA = new THREE.Vector3();
const pointB = new THREE.Vector3();
const pointMiddle = new THREE.Vector3();
const scratchColor = new THREE.Color();

export class TowerScene {
  constructor(camera) {
    this.camera = camera;
    this.group = new THREE.Group();
    this.group.visible = false;

    this.trace = null;
    this.towers = [];               // sentence indices that are shown, front row first (two at most)
    this.floor = 0;                 // the floor the viewer is on; fractional while travelling
    this.focus = 0;                 // 0 = overview, 1 = parked at a floor (fades far floors)
    this.selected = -1;             // token index
    this.hovered = null;            // { token, layer } under the pointer
    this.ghost = null;              // { sentence, from } when the trace is an intervention
    this.head = -1;                 // attention head that is shown; -1 = mean of all heads
    this.showFirst = false;         // the viewer has asked to light the first word too
    this.attention = { list: [], first: null, strongest: 0 };     // see attentionOn()
    this.attentionVersion = 0;      // goes up every time `attention` is worked out again
    this.lineList = [];             // the thin lines that are drawn: [{ from, to, share, points }]
    this.bridges = null;            // TubeBatch, sized for the pairs that are shown
    this.bridgeList = [];           // [{ a, b, layer, cos }]

    // Each of these keys describes what one part of the scene was last built for.
    // update() builds that part again only when its key has changed.
    this._attentionKey = '';
    this._bridgeKey = '';
    this._pickKey = '';
    this._tileKey = '';
    this._linesBuiltAt = 0;         // the floor the attention lines were built on

    // The same shape the universe exposes, so the existing Picker can be reused unchanged:
    // one entry per visible sphere, mapped back to (token, layer) by the two arrays below.
    this.space = { count: 0, cur: new Float32Array(0), kind: new Float32Array(0) };
    this.pickToken = new Int32Array(0);
    this.pickLayer = new Int32Array(0);

    this.lightDir = new THREE.Vector3(0.3, 0.7, 0.6);
    // (height, half-range) outside which nothing is drawn; shared by every tower material
    this.cut = { value: new THREE.Vector2(0, CUT_NO_LIMIT) };
    this.slab = Infinity;           // floors whose bridges are drawn either side of the current one (Infinity = all)

    this._makeMaterials();
    this._makeRings();
    this._makeLines();

    // close up, the floor in focus shows word tiles and the spheres are not drawn
    this.tiles = new WordTiles(this.lightDir);
    this.group.add(this.tiles.group);
    this.tilesOn = false;           // set by the view: true while the camera is parked at a floor

    // made by setTrace, once the number of tokens and floors is known
    this.floors = null;
    this.spheres = null;
    this.columns = null;
  }

  // ------------------------------------------------------------------ set-up

  /** Make the materials of the floors, the spheres, the columns and the bridges. */
  _makeMaterials() {
    this.floorMaterial = new THREE.ShaderMaterial({
      vertexShader: floorVertex,
      fragmentShader: floorFragment,
      uniforms: { uCurrent: { value: 0 }, uFocus: { value: 0 }, uCell: { value: 2 }, uOpacity: { value: 1 } },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.tokenMaterial = new THREE.ShaderMaterial({
      vertexShader: tokenVertex,
      fragmentShader: tokenFragment,
      uniforms: {
        uLightDir: { value: this.lightDir },
        uAmbient: { value: 0.55 },
        uGlowGain: { value: 0.8 },
        uDim: { value: 1 },
        uCut: this.cut,
      },
    });
    // a column is faintly visible even when its token did not change; a bridge is not
    this.columnMaterial = this._makeTubeMaterial(0.1, 0.62);
    this.bridgeMaterial = this._makeTubeMaterial(0, 0.26);
  }

  /**
   * Material of the columns and of the bridges: light that is added to the picture, as
   * bright as base + gain * (the data value of the tube).
   */
  _makeTubeMaterial(base, gain) {
    return new THREE.ShaderMaterial({
      vertexShader: columnVertex,
      fragmentShader: columnFragment,
      uniforms: { uBase: { value: base }, uGain: { value: gain }, uDim: { value: 1 }, uCut: this.cut },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
  }

  /** Make the two rings. Selection is a ring, never extra brightness: brightness is reserved for data. */
  _makeRings() {
    this.selRing = this._makeRing(SELECT_RING);
    this.hoverRing = this._makeRing(HOVER_RING);
    this.group.add(this.selRing, this.hoverRing);
  }

  /** One ring: a flat square that always faces the camera; the shader draws the ring on it. */
  _makeRing(ring) {
    const square = new THREE.PlaneGeometry(1, 1);
    const material = new THREE.ShaderMaterial({
      vertexShader: ringVertex,
      fragmentShader: ringFragment,
      uniforms: {
        uColor: { value: new THREE.Color(1, 1, 1) },
        uInner: { value: ring.inner },
        uOuter: { value: ring.outer },
        uOpacity: { value: ring.opacity },
      },
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(square, material);
    mesh.scale.setScalar(SPHERE_RADIUS * RING_SIZE);
    mesh.renderOrder = 6;
    mesh.visible = false;
    return mesh;
  }

  /** Make the attention lines: thin generated tubes with the flow shader, drawn steady (no pulse). */
  _makeLines() {
    this.lines = new TubeBatch(MAX_LINES, LINE_SEGMENTS, TUBE_SIDES);
    this.lines.material.uniforms.uPulses.value = 0;
    this.lines.material.uniforms.uSpeed.value = 0;
    this.lines.material.uniforms.uOpacity.value = LINE_OPACITY;
    this.lines.mesh.renderOrder = 4;
    this.group.add(this.lines.mesh);
  }

  /** Show a new trace: lay out its tokens, make meshes of the right size, and draw its first sentence. */
  setTrace(trace) {
    this._dispose();
    this.trace = trace;
    this._layoutTokens();
    this._makeFloors();
    this._makeSpheres();
    this._makeColumns();
    this.group.add(this.floors, this.spheres, this.columns.mesh);
    this._makePickArrays();

    this.selected = -1;
    this.hovered = null;
    this.head = -1;
    this.showFirst = false;
    // An intervention trace holds the changed run as sentence 0 and the untouched run as
    // sentence 1: the second is drawn as a ghost, from the changed floor up.
    const intervention = trace.meta.intervention;
    if (intervention) {
      this.ghost = { sentence: 1, from: intervention.layer };
      this.setTowers([0, 1]);
    } else {
      this.ghost = null;
      this.setTowers([0]);
    }
  }

  /**
   * Work out where each token is written along its sentence (tokX = its centre, tokW = its
   * width, width[sentence] = the whole sentence). Only the text decides this: a token gets
   * room for its letters, and a gap comes before every token that starts a new word.
   */
  _layoutTokens() {
    const trace = this.trace;
    this.tokX = new Float32Array(trace.N);
    this.tokW = new Float32Array(trace.N);
    this.width = [];
    for (let sentence = 0; sentence < trace.meta.sentences.length; sentence++) {
      const info = trace.meta.sentences[sentence];
      let x = 0;
      for (let pos = 0; pos < info.tokens.length; pos++) {
        const text = info.tokens[pos];
        const letters = [...plainToken(text)].length;          // counts an accented letter or an emoji as one
        const tokenWidth = Math.max(MIN_CHARS, letters) * CHAR_WIDTH;
        if (pos > 0 && !continuesWord(text, pos)) x += WORD_GAP;
        this.tokX[info.start + pos] = x + tokenWidth / 2;
        this.tokW[info.start + pos] = tokenWidth;
        x += tokenWidth;
      }
      this.width[sentence] = x;
    }
  }

  /** Make the floors: one flat square per sentence per layer, all drawn as one instanced mesh. */
  _makeFloors() {
    const trace = this.trace;
    const maxFloors = trace.meta.sentences.length * (trace.L + 1);
    const plane = new THREE.PlaneGeometry(1, 1);
    plane.rotateX(-Math.PI / 2);                              // lie flat, uv kept
    this.floorInfo = new Float32Array(maxFloors * 3);         // per floor: its number, width and depth
    this.floorColor = new Float32Array(maxFloors * 3);
    plane.setAttribute('aInfo', new THREE.InstancedBufferAttribute(this.floorInfo, 3));
    plane.setAttribute('aColor', new THREE.InstancedBufferAttribute(this.floorColor, 3));
    this.floors = new THREE.InstancedMesh(plane, this.floorMaterial, maxFloors);
    this.floors.frustumCulled = false;
    this.floors.renderOrder = 1;
  }

  /** Make the spheres: one per token per layer, all drawn as one instanced mesh. */
  _makeSpheres() {
    const trace = this.trace;
    const maxSpheres = trace.N * (trace.L + 1);
    const ball = new THREE.IcosahedronGeometry(1, 2);
    this.sphereColor = new Float32Array(maxSpheres * 3);
    this.sphereGlow = new Float32Array(maxSpheres);           // per sphere: the data value, 0..1
    ball.setAttribute('aColor', new THREE.InstancedBufferAttribute(this.sphereColor, 3));
    ball.setAttribute('aGlow', new THREE.InstancedBufferAttribute(this.sphereGlow, 1));
    this.spheres = new THREE.InstancedMesh(ball, this.tokenMaterial, maxSpheres);
    this.spheres.frustumCulled = false;
  }

  /** Make the columns: one straight tube per token per step from a floor to the next. */
  _makeColumns() {
    const trace = this.trace;
    this.columns = new TubeBatch(trace.N * trace.L, 1, TUBE_SIDES);
    // a TubeBatch comes with the flow material; the columns use their own instead
    this.columns.mesh.material = this.columnMaterial;
    this.columns.material.dispose();
    this.columns.mesh.renderOrder = 2;
  }

  /** Make the arrays the Picker reads: room for one entry per sphere. */
  _makePickArrays() {
    const trace = this.trace;
    const maxSpheres = trace.N * (trace.L + 1);
    this.space.cur = new Float32Array(maxSpheres * 3);
    this.space.kind = new Float32Array(maxSpheres);
    this.pickToken = new Int32Array(maxSpheres);
    this.pickLayer = new Int32Array(maxSpheres);
  }

  /** Take the meshes of the previous trace out of the scene and free their geometry. */
  _dispose() {
    const meshes = [this.floors, this.spheres, this.columns?.mesh, this.bridges?.mesh];
    for (const mesh of meshes) {
      if (!mesh) continue;
      this.group.remove(mesh);
      mesh.geometry.dispose();
    }
    this.floors = null;
    this.spheres = null;
    this.columns = null;
    this.bridges = null;
    this.bridgeList = [];
    this.tiles.dispose();
  }

  /** Choose which sentences are drawn. Each gets its own row; they never share space. */
  setTowers(list) {
    this.towers = list.slice();
    this._rebuild();
  }

  // ------------------------------------------------------------------ layout

  /** Colour of a sentence: that of the row it stands in (a sentence that is not shown gets the back row's). */
  colorOf(sentence) {
    const row = this.towers.indexOf(sentence);
    if (row === 0) return ROW_COLORS[0];
    return ROW_COLORS[1];
  }

  /** Is this sentence the untouched run of an intervention, drawn as a ghost? */
  _isGhost(sentence) {
    return this.ghost?.sentence === sentence;
  }

  /**
   * The colour a sentence is drawn in, written into `out`. A ghost is the same sentence as
   * the tower in front of it: the same colour, darker.
   */
  _drawColor(sentence, out) {
    if (this._isGhost(sentence)) {
      return out.set(ROW_COLORS[0]).multiplyScalar(GHOST_DIM);
    }
    return out.set(this.colorOf(sentence));
  }

  /** Is this token part of a tower that is currently drawn? */
  shown(token) {
    const sentence = this.trace.tokens[token].sentence;
    return this.towerZ[sentence] !== undefined;
  }

  /**
   * Centre of a token's sphere on a floor. Purely structural: no data goes into it.
   *   x = where the token is written in its sentence
   *   y = the floor number times the distance between floors
   *   z = the row its sentence stands in
   */
  position(token, layer, out = new THREE.Vector3()) {
    const sentence = this.trace.tokens[token].sentence;
    return out.set(this.tokX[token] + this.x0, layer * DY, this.towerZ[sentence] ?? 0);
  }

  /** Box around everything drawn: { min, max, size, centre }. */
  bounds() {
    let frontZ = -Infinity;
    let backZ = Infinity;
    for (const sentence of this.towers) {
      frontZ = Math.max(frontZ, this.towerZ[sentence]);
      backZ = Math.min(backZ, this.towerZ[sentence]);
    }
    const min = new THREE.Vector3(this.x0 - MARGIN, 0, backZ - DEPTH / 2);
    const max = new THREE.Vector3(this.x0 + this.span + MARGIN, this.trace.L * DY, frontZ + DEPTH / 2);
    const size = max.clone().sub(min);
    const centre = min.clone().add(max).multiplyScalar(0.5);
    return { min, max, size, centre };
  }

  /** Write every floor, sphere and column of the sentences that are shown into the meshes. */
  _rebuild() {
    this._layoutRows();
    const written = { floors: 0, spheres: 0, columns: 0, pickable: 0 };
    for (const sentence of this.towers) {
      this._drawColor(sentence, scratchColor);
      // a ghost stands on the floors of the tower in front of it and has none of its own
      if (!this._isGhost(sentence)) this._writeFloors(sentence, scratchColor, written);
      this._writeSentence(sentence, scratchColor, written);
    }
    this._commit(written);
    this.tiles.setWords(this._tileWords());
    // everything that depends on the layout has to be built again in the next update()
    this._attentionKey = '';
    this._bridgeKey = '';
    this._pickKey = '';
    this._tileKey = '';
  }

  /**
   * Decide how wide the tower is and where each row stands. The sentences share their left
   * edge. They stand one behind the other, the first one in front, ROW_GAP apart and
   * centred on z = 0: one row is at 0, two rows are at +6.5 and -6.5.
   */
  _layoutRows() {
    this.span = -Infinity;
    for (const sentence of this.towers) {
      this.span = Math.max(this.span, this.width[sentence]);
    }
    this.x0 = -this.span / 2;                                  // the widest sentence is centred on x = 0
    this.towerZ = [];
    const middleRow = (this.towers.length - 1) / 2;
    for (let row = 0; row < this.towers.length; row++) {
      this.towerZ[this.towers[row]] = (middleRow - row) * ROW_GAP;
    }
  }

  /** Write the floors of one sentence: a rectangle as wide as the sentence plus a margin, on every layer. */
  _writeFloors(sentence, color, written) {
    const z = this.towerZ[sentence];
    const floorWidth = this.width[sentence] + 2 * MARGIN;
    const centreX = this.x0 + this.width[sentence] / 2;
    for (let layer = 0; layer <= this.trace.L; layer++) {
      pointA.set(centreX, layer * DY, z);
      scratchMatrix.compose(pointA, noRotation, scratchScale.set(floorWidth, 1, DEPTH));
      this.floors.setMatrixAt(written.floors, scratchMatrix);
      this.floorInfo.set([layer, floorWidth, DEPTH], written.floors * 3);
      this.floorColor.set([color.r, color.g, color.b], written.floors * 3);
      written.floors++;
    }
  }

  /** Write the spheres and columns of one sentence, and its entries for picking. */
  _writeSentence(sentence, color, written) {
    const trace = this.trace;
    const isGhost = this._isGhost(sentence);
    // a ghost is only drawn from the changed floor up: below it the two runs are the same
    const firstLayer = isGhost ? this.ghost.from : 0;
    const info = trace.sentence(sentence);
    for (let pos = 0; pos < info.tokens.length; pos++) {
      const token = info.start + pos;
      for (let layer = firstLayer; layer <= trace.L; layer++) {
        this.position(token, layer, pointA);
        scratchMatrix.compose(pointA, noRotation, scratchScale.setScalar(SPHERE_RADIUS));
        this.spheres.setMatrixAt(written.spheres, scratchMatrix);
        this.sphereColor.set([color.r, color.g, color.b], written.spheres * 3);
        this.sphereGlow[written.spheres] = this._glow(token, layer);
        written.spheres++;
        if (!isGhost) {                                        // only the real tower can be picked
          pointA.toArray(this.space.cur, written.pickable * 3);
          this.pickToken[written.pickable] = token;
          this.pickLayer[written.pickable] = layer;
          written.pickable++;
        }
        if (layer > firstLayer) {
          // one straight column from the sphere below to this one
          const column = this._column(token, layer);
          this.position(token, layer - 1, pointB);
          const ends = [pointB.x, pointB.y, pointB.z, pointA.x, pointA.y, pointA.z];
          this.columns.write(written.columns, ends, column.radius, color, color, column.strength, 0);
          written.columns++;
        }
      }
    }
  }

  /** Tell the meshes how much was written, and that their buffers have to be sent to the graphics card again. */
  _commit(written) {
    this.floors.count = written.floors;
    this.floors.instanceMatrix.needsUpdate = true;
    this.floors.geometry.attributes.aInfo.needsUpdate = true;
    this.floors.geometry.attributes.aColor.needsUpdate = true;
    this.spheres.count = written.spheres;
    this.spheres.instanceMatrix.needsUpdate = true;
    this.spheres.geometry.attributes.aColor.needsUpdate = true;
    this.spheres.geometry.attributes.aGlow.needsUpdate = true;
    this.columns.commit(written.columns);
    this.space.count = written.pickable;
  }

  /** One entry per token that is shown: what the word tiles need to know about it. */
  _tileWords() {
    const trace = this.trace;
    const words = [];
    for (const sentence of this.towers) {
      const color = this._drawColor(sentence, new THREE.Color());
      const info = trace.sentence(sentence);
      for (let pos = 0; pos < info.tokens.length; pos++) {
        const token = info.start + pos;
        words.push({
          token,
          text: plainToken(info.tokens[pos]),
          x: this.tokX[token] + this.x0,
          z: this.towerZ[sentence],
          width: this.tokW[token],
          color,
        });
      }
    }
    return words;
  }

  /** Give every tile the change value of its token on a floor. */
  _updateTiles(layer) {
    const shares = [];
    for (const word of this.tiles.words) {
      shares.push(this.trace.changeShare(layer, word.token));
    }
    this.tiles.setShares(shares);
  }

  /**
   * Where a line to a token on a floor should end: the top of its tile if that floor is
   * showing tiles, otherwise the centre of its sphere.
   */
  anchor(token, layer, out = new THREE.Vector3()) {
    const onTileFloor = this.tilesOn && layer === Math.round(this.floor);
    if (onTileFloor && this.tiles.topOf(token, out)) return out;
    return this.position(token, layer, out);
  }

  /** How much a token changed on its way up to `layer`, 0..1 (see Trace.changeShare). */
  changeShare(token, layer) {
    return this.trace.changeShare(layer, token);
  }

  /** Emitted light of a token's sphere on a floor, 0..1. */
  _glow(token, layer) {
    return this.changeShare(token, layer);
  }

  /**
   * Radius and brightness (0..1) of the column that reaches a token on floor `layer`.
   * Both follow the same value in a straight line: a token that did not change gets the
   * thinnest column, a token that changed by the full scale the thickest.
   */
  _column(token, layer) {
    const share = this.changeShare(token, layer);
    return { radius: COLUMN_RADIUS + COLUMN_GAIN * share, strength: share };
  }

  // ---------------------------------------------------------------- bridges

  /** Token id (which word it is) of the selected token, or -1 if nothing is selected. */
  _selectedId() {
    if (this.selected < 0) return -1;
    return this.trace.tokens[this.selected].id;
  }

  /**
   * Pairs of tokens to join: the same token id in two different towers that are both shown.
   * If the selected token has such a twin, only its word is joined (so one comparison can be
   * read clearly); otherwise every shared word is.
   */
  bridgePairs() {
    if (this.ghost) return this._ghostPairs();
    const trace = this.trace;
    const shown = [];
    for (const token of trace.tokens) {
      if (this.shown(token.index)) shown.push(token);
    }

    // every two shown tokens that are the same word in different sentences
    const all = [];
    for (let first = 0; first < shown.length; first++) {
      for (let second = first + 1; second < shown.length; second++) {
        const sameWord = shown[first].id === shown[second].id;
        const otherSentence = shown[first].sentence !== shown[second].sentence;
        if (sameWord && otherSentence) all.push([shown[first].index, shown[second].index]);
      }
    }
    // if the selected word is one of them, only its pairs are kept
    const selectedId = this._selectedId();
    const mine = [];
    for (const pair of all) {
      if (trace.tokens[pair[0]].id === selectedId) mine.push(pair);
    }
    if (mine.length > 0) return mine;
    return all;
  }

  /** Tower and ghost are the same sentence run twice: join the same position in both runs. */
  _ghostPairs() {
    const trace = this.trace;
    const pairs = [];
    for (let pos = 0; pos < trace.sentence(0).tokens.length; pos++) {
      pairs.push([trace.at(0, pos), trace.at(this.ghost.sentence, pos)]);
    }
    return pairs;
  }

  /** Take the bridges out of the scene. */
  _removeBridges() {
    if (this.bridges) {
      this.group.remove(this.bridges.mesh);
      this.bridges.geometry.dispose();
      this.bridges = null;
    }
    this.bridgeList = [];
  }

  /** Make the mesh that holds the bridges, with room for one bridge per pair per floor. */
  _makeBridges(pairCount) {
    this.bridges = new TubeBatch(pairCount * (this.trace.L + 1), BRIDGE_SEGMENTS, TUBE_SIDES);
    this.bridges.material.dispose();
    this.bridges.mesh.material = this.bridgeMaterial;
    this.bridges.mesh.renderOrder = 3;
    this.group.add(this.bridges.mesh);
  }

  /**
   * Draw the bridges again: for every pair, one bridge on every floor. The value shown is
   * the cosine similarity of the two states on that floor, read from the trace: it is both
   * the radius of the bridge (BRIDGE_GAIN * cosine) and its brightness.
   */
  _rebuildBridges() {
    const trace = this.trace;
    this._removeBridges();
    const pairs = this.towers.length > 1 ? this.bridgePairs() : [];
    if (pairs.length === 0) return;
    this._makeBridges(pairs.length);
    const points = new Float32Array((BRIDGE_SEGMENTS + 1) * 3);
    const firstLayer = this.ghost ? this.ghost.from : 0;
    let count = 0;
    for (const [tokenA, tokenB] of pairs) {
      for (let layer = firstLayer; layer <= trace.L; layer++) {
        const cos = trace.cos(layer, tokenA, tokenB);
        if (cos <= 0) continue;                                // nothing in common: no bridge at all
        this.position(tokenA, layer, pointA);
        this.position(tokenB, layer, pointB);
        pointMiddle.addVectors(pointA, pointB).multiplyScalar(0.5);     // a straight bridge from one row to the other
        sampleBezier(pointA, pointMiddle, pointB, BRIDGE_SEGMENTS, points);
        this.bridges.write(count, points, BRIDGE_GAIN * cos, PALE, PALE, cos, 0);
        count++;
        this.bridgeList.push({ a: tokenA, b: tokenB, layer, cos });
      }
    }
    this.bridges.commit(count);
  }

  // -------------------------------------------------------------- attention

  /**
   * What the selected token looks at on a floor. Returns { list, first, strongest }:
   *   list       [{ token, share, strength }]: every word of its sentence, itself included,
   *              that gets at least ATTENTION_MIN of its attention. The first word of the
   *              sentence is never in this list.
   *   first      { token, share, strength } for the first word of the sentence
   *   strongest  the largest share in `list`
   * `share` is the attention weight exactly as the model computed it. `strength` is
   * share / strongest (at most 1) and is only used for how amber a tile is drawn.
   * On floor 0 there is no attention: the list is empty and `first` is null.
   */
  attentionOn(layer) {
    const result = { list: [], first: null, strongest: 0 };
    const selected = this.selected;
    if (selected < 0 || !this.shown(selected)) return result;
    const row = this.trace.attentionRow(selected, layer, this.head);
    if (!row) return result;

    const firstToken = row[0].i;
    for (const entry of row) {
      if (entry.i === firstToken) continue;
      if (entry.w > result.strongest) result.strongest = entry.w;
    }
    for (const entry of row) {
      let strength = 1;
      if (result.strongest > 0) strength = Math.min(1, entry.w / result.strongest);
      const item = { token: entry.i, share: entry.w, strength };
      if (entry.i === firstToken) result.first = item;
      else if (entry.w >= ATTENTION_MIN) result.list.push(item);
    }
    return result;
  }

  /** The entries of `attention` whose tiles are lit: the list, and the first word if the viewer asked for it. */
  litWords() {
    const lit = this.attention.list.slice();
    if (this.showFirst && this.attention.first) lit.push(this.attention.first);
    return lit;
  }

  /** Work out the attention on a floor again, colour the tiles and draw the thin lines. */
  _rebuildAttention(layer) {
    this.attention = this.attentionOn(layer);
    this.attentionVersion++;
    this._linesBuiltAt = this.floor;
    const lit = this.litWords();
    this._colourTiles(lit);
    this._drawLines(lit, layer);
  }

  /** Turn the tiles of the lit words amber, each as strongly as its `strength` says; all others not at all. */
  _colourTiles(lit) {
    const amber = new Array(this.tiles.words.length).fill(0);
    for (const item of lit) {
      const index = this.tiles.indexOf(item.token);
      if (index >= 0) amber[index] = item.strength;
    }
    this.tiles.setAmber(amber);
  }

  /**
   * Draw one thin line from every lit tile to the selected tile. Lines join tiles, so there
   * are none on the whole tower, where the words are spheres.
   *
   * A line is a quadratic Bezier curve: it starts on one tile, ends on the other and is
   * pulled towards a third point above the middle of the two. The further apart the tiles
   * are, the higher that point is, so long lines bow over the short ones instead of
   * running through them. All lines have the same radius: thickness is not data here.
   */
  _drawLines(lit, layer) {
    let count = 0;
    this.lineList = [];
    if (this.tilesOn) {
      const points = new Float32Array((LINE_SEGMENTS + 1) * 3);
      const radius = LINE_RADIUS * (this.span + 2 * MARGIN);
      this.anchor(this.selected, layer, pointB);
      for (const item of lit) {
        if (item.token === this.selected) continue;            // a word needs no line to itself
        if (count >= this.lines.maxTubes) break;
        this.anchor(item.token, layer, pointA);
        pointMiddle.addVectors(pointA, pointB).multiplyScalar(0.5);
        pointMiddle.y += LINE_BOW + LINE_BOW_PER_UNIT * pointA.distanceTo(pointB);
        sampleBezier(pointA, pointMiddle, pointB, LINE_SEGMENTS, points);
        this.lines.write(count, points, radius, AMBER, AMBER, 1, 0);
        this.lineList.push({ from: item.token, to: this.selected, share: item.share, points: points.slice() });
        count++;
      }
    }
    this.lines.commit(count);
  }

  // ------------------------------------------------------------------- frame

  /** Once per frame: bring every part of the scene up to date with the current floor and selection. */
  update(dt, time) {
    if (!this.trace) return;
    this.floorMaterial.uniforms.uCurrent.value = this.floor;
    this.floorMaterial.uniforms.uFocus.value = this.focus;
    this._updateCut(dt);
    // the light turns with the camera, so shading never hides a sphere
    this.lightDir.copy(HEAD_LIGHT).applyQuaternion(this.camera.quaternion).normalize();

    const wholeFloor = Math.round(this.floor);
    this._updateTilesAndSpheres(wholeFloor);
    this._updatePickable(wholeFloor);
    this._updateAttention(wholeFloor);
    this._updateBridges();
    this._updateRings(wholeFloor);
  }

  /**
   * The range of floors that is drawn opens and closes smoothly around the current floor.
   * Each frame the half-range moves a part of the way from where it is to where it should be.
   */
  _updateCut(dt) {
    let wanted = this.trace.L * DY + CUT_TOWER_EXTRA;
    if (Number.isFinite(this.slab)) wanted = (this.slab + CUT_SLAB_EXTRA) * DY;

    const current = this.cut.value.y;
    let next;
    if (current > CUT_NOT_SET) {
      next = wanted;                                           // the very first frame: nothing to glide from
    } else {
      next = current + (wanted - current) * Math.min(1, dt * CUT_SPEED);
    }
    this.cut.value.set(this.floor * DY, next);
  }

  /** Close up, the floor in focus shows word tiles; the spheres and columns are for the whole tower. */
  _updateTilesAndSpheres(wholeFloor) {
    this.tiles.group.visible = this.tilesOn;
    this.spheres.visible = !this.tilesOn;
    this.columns.mesh.visible = !this.tilesOn;
    this.tiles.group.position.y = this.floor * DY;             // the tiles travel with the viewer

    const tileKey = `${wholeFloor}|${this.towers.join()}`;
    if (tileKey !== this._tileKey) {
      this._tileKey = tileKey;
      this._updateTiles(wholeFloor);                           // values of whole floors only: nothing is blended
    }
    let hoveredToken = -1;
    if (this.hovered && this.hovered.layer === wholeFloor) hoveredToken = this.hovered.token;
    this.tiles.setMarks(this.selected, hoveredToken);
  }

  /**
   * Spheres that are not drawn must not be picked either. The Picker skips entries of
   * kind 1 when told to (it uses that for hidden images); the same flag is used here.
   */
  _updatePickable(wholeFloor) {
    const pickKey = `${wholeFloor}|${this.slab}|${this.space.count}|${this.tilesOn}`;
    if (pickKey === this._pickKey) return;
    this._pickKey = pickKey;
    for (let n = 0; n < this.space.count; n++) {
      const outsideSlab = Math.abs(this.pickLayer[n] - wholeFloor) > this.slab;
      const hidden = this.tilesOn || outsideSlab;
      this.space.kind[n] = hidden ? KIND_HIDDEN : KIND_PICKABLE;
    }
  }

  /** Work the attention out again when the floor, the selection, the head or the view has changed. */
  _updateAttention(wholeFloor) {
    const attentionKey = `${wholeFloor}|${this.selected}|${this.head}|${this.tilesOn}|${this.showFirst}|${this.towers.join()}`;
    if (attentionKey !== this._attentionKey) {
      this._attentionKey = attentionKey;
      this._rebuildAttention(wholeFloor);
    }
    // the lines were built for one floor; while the viewer travels they move with the tiles
    this.lines.mesh.position.y = (this.floor - this._linesBuiltAt) * DY;
  }

  /** Draw the bridges again when other sentences are shown or another word is selected. */
  _updateBridges() {
    const bridgeKey = `${this.towers.join()}|${this._selectedId()}`;
    if (bridgeKey === this._bridgeKey) return;
    this._bridgeKey = bridgeKey;
    this._rebuildBridges();
  }

  /** On spheres, selection and hover are rings. On tiles they are frames (see setMarks). */
  _updateRings(wholeFloor) {
    const ringsOn = !this.tilesOn;

    let selectedAt = null;
    if (ringsOn && this.selected >= 0 && this.shown(this.selected)) {
      selectedAt = { token: this.selected, layer: wholeFloor };
    }
    this._ring(this.selRing, selectedAt);

    // no second ring when the pointer is on the sphere that is already selected
    let hoveredAt = null;
    const hovered = this.hovered;
    if (ringsOn && hovered) {
      const isSelected = hovered.token === this.selected && hovered.layer === wholeFloor;
      if (!isSelected) hoveredAt = hovered;
    }
    this._ring(this.hoverRing, hoveredAt);
  }

  /** Put a ring around the sphere at { token, layer }, or hide it if `at` is null. */
  _ring(mesh, at) {
    mesh.visible = !!at;
    if (!at) return;
    this.position(at.token, at.layer, mesh.position);
    mesh.quaternion.copy(this.camera.quaternion);              // always face the viewer
  }

  /** (token, layer) of pick-space entry n, as returned by the Picker. */
  hit(n) {
    if (n < 0) return null;
    return { token: this.pickToken[n], layer: this.pickLayer[n] };
  }
}
