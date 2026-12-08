// The 3D scene of the LLM Lab's Space view. Tokens are lit spheres whose positions come
// straight from a trace: for a slider value between two layers the position is a linear
// blend of the two real layer positions (animation only; the model has no "layer 7.4").
//
// Reuses the universe's building blocks: the hand-written planet/sun shaders, and the
// tube geometry + flow shader for trajectories, reading order and attention.
//
// In this file a "token" is a token's index in trace.tokens.

import * as THREE from 'three';
import { planetVertex, planetFragment, sunVertex, sunFragment } from '../shaders/planet.glsl.js';
import { TubeBatch, sampleBezier } from '../scene/tube.js';

export const SENTENCE_COLORS = ['#78e5d7', '#ffb879', '#b4a2ff', '#ff8fa3'];

const MAX_TOKENS = 96;                // room in the buffers
const EDGE = 1.75;                    // tokens further out than this many display radii are drawn at the edge
const AXIS_LENGTH = 80;               // half-length of each drawn axis, world units
const TUBE_SIDES = 5;                 // every tube here has five sides
const SEED_STEP = 0.6180339887;       // the golden ratio minus 1: its multiples spread evenly over 0..1,
                                      // so every token gets a different seed for the planet shader

// ---- size of a sphere. A sphere keeps the same size on screen: its radius grows with
// its distance from the camera.
const SIZE_PER_DISTANCE = 0.0115;     // sphere radius per world unit of distance from the camera
const SMALLEST_UNIT = 0.15;           // but never smaller than this
const OFF_SCALE_SIZE = 0.5;           // a token drawn at the edge is half size
const TWIN_SIZE = 1.3;                // the same word elsewhere is larger ...
const TWIN_PULSE = 0.1;               // ... and its size swings by this much
const HOVER_SIZE = 1.3;
const SUN_SIZE = 1.45;                // the selected token, drawn as a sun

// ---- reading order: one thin tube per sentence
const MAX_SENTENCE_TUBES = 4;
const SEQUENCE_SEGMENTS = 48;
const SEQUENCE_RADIUS = 0.1;

// ---- trajectories: the path of a token through the layers
const PATH_RADIUS = 0.08;             // radius of the faintest path
const PATH_RADIUS_GAIN = 0.24;        // extra radius of the most emphasised path
const EMPHASIS_ALL = 0.35;            // "all paths": every token
const EMPHASIS_TWIN = 0.8;            // the same word elsewhere
const EMPHASIS_SELECTED = 1;

// ---- attention arcs from the selected token
const MAX_ARCS = 32;
const ARC_SEGMENTS = 20;
const ARC_MIN_WEIGHT = 0.03;          // attention weights below this get no arc
const ARC_BOW = 0.28;                 // how far an arc bows out, as a share of its length
const ARC_RADIUS = 0.07;              // radius of the thinnest arc, in sphere sizes
const ARC_RADIUS_GAIN = 0.5;          // extra radius for an attention weight of 1

const WHITE = new THREE.Color(1, 1, 1);
const GOLD = new THREE.Color(1.0, 0.72, 0.25);

// Scratch objects that are reused every frame, so that drawing allocates as little as possible.
const scratchMatrix = new THREE.Matrix4();
const scratchRotation = new THREE.Quaternion();
const scratchScale = new THREE.Vector3();
const pointA = new THREE.Vector3();
const pointB = new THREE.Vector3();
const pointMiddle = new THREE.Vector3();
const bowDirection = new THREE.Vector3();
const chord = new THREE.Vector3();
const spinAxis = new THREE.Vector3();

/** Sorting order for attention arcs: the largest weight first. */
function largestWeightFirst(first, second) {
  return second.w - first.w;
}

export class TokenScene {
  constructor(camera) {
    this.camera = camera;
    this.group = new THREE.Group();
    this.group.visible = false;

    this._makeSpheres();
    this._makeSun();
    this._makeTubes();
    this._makeAxes();
    this.group.add(this.axes, this.spheres, this.sun, this.seq.mesh, this.arcs.mesh);

    this.trace = null;
    this.mode = 'centred';          // which projection: centred | raw
    this.layer = 0;                 // may be fractional while animating
    this.selected = -1;             // token index, or -1
    this.hovered = -1;
    this.attention = { on: false, head: -1 };       // head -1 = mean of all heads
    this.trajMode = 'selected';     // which trajectories are drawn: selected | all
    this.cur = new Float32Array(MAX_TOKENS * 3);    // where every token is drawn right now (xyz)
    this.offScale = new Uint8Array(MAX_TOKENS);     // 1 = too far out to draw to scale: drawn at the edge
    this.radius = new Float32Array(MAX_TOKENS);     // radius used for picking
    // the same shape the universe exposes, so the existing Picker can be reused unchanged
    this.space = { count: 0, cur: this.cur, kind: new Float32Array(MAX_TOKENS) };
    this._trajKey = '';             // what the trajectories were last built for
  }

  // ------------------------------------------------------------------ set-up

  /** The tokens: lit spheres, all drawn as one instanced mesh with the planet shader. */
  _makeSpheres() {
    const ball = new THREE.IcosahedronGeometry(1, 3);
    this.colors = new Float32Array(MAX_TOKENS * 3);
    this.seeds = new Float32Array(MAX_TOKENS);
    this.attrColor = new THREE.InstancedBufferAttribute(this.colors, 3).setUsage(THREE.DynamicDrawUsage);
    ball.setAttribute('aColor', this.attrColor);
    ball.setAttribute('aSeed', new THREE.InstancedBufferAttribute(this.seeds, 1));
    this.lightPos = new THREE.Vector3();
    this.material = new THREE.ShaderMaterial({
      vertexShader: planetVertex,
      fragmentShader: planetFragment,
      uniforms: {
        uLightPos: { value: this.lightPos },
        uLightColor: { value: new THREE.Color(1, 1, 1) },
        uLightPower: { value: 4.0 },
        uAmbient: { value: 0.3 },
      },
    });
    this.spheres = new THREE.InstancedMesh(ball, this.material, MAX_TOKENS);
    this.spheres.count = 0;
    this.spheres.frustumCulled = false;
    this.spheres.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  }

  /** The selected token is drawn as a small sun, which is also where the light comes from. */
  _makeSun() {
    this.sunMaterial = new THREE.ShaderMaterial({
      vertexShader: sunVertex,
      fragmentShader: sunFragment,
      uniforms: { uColor: { value: new THREE.Color(1, 1, 1) }, uTime: { value: 0 } },
    });
    this.sun = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 4), this.sunMaterial);
    this.sun.visible = false;
  }

  /** The generated tubes: reading order and attention arcs. (Trajectories are made per trace.) */
  _makeTubes() {
    this.seq = new TubeBatch(MAX_SENTENCE_TUBES, SEQUENCE_SEGMENTS, TUBE_SIDES);       // reading order of each sentence
    this.seq.material.uniforms.uPulses.value = 5;
    this.seq.material.uniforms.uSpeed.value = 0.2;
    this.seq.material.uniforms.uOpacity.value = 0.5;
    this.arcs = new TubeBatch(MAX_ARCS, ARC_SEGMENTS, TUBE_SIDES);                      // attention from the selected token
    this.arcs.material.uniforms.uPulses.value = 2;
    this.arcs.material.uniforms.uSpeed.value = 0.9;
    this.traj = null;                                        // built per trace (depends on layer count)
  }

  /** The three axes of the shared projection, as plain lines through the origin. */
  _makeAxes() {
    const length = AXIS_LENGTH;
    const ends = new Float32Array([
      -length, 0, 0, length, 0, 0,
      0, -length, 0, 0, length, 0,
      0, 0, -length, 0, 0, length,
    ]);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(ends, 3));
    const material = new THREE.LineBasicMaterial({ color: 0x3d4f6e, transparent: true, opacity: 0.7 });
    this.axes = new THREE.LineSegments(geometry, material);
    this.axisLength = length;
  }

  /** Show a new trace: colour its tokens by sentence and make room for their trajectories. */
  setTrace(trace) {
    this.trace = trace;
    this.space.count = trace.N;
    const color = new THREE.Color();
    for (let token = 0; token < trace.tokens.length; token++) {
      const sentence = trace.tokens[token].sentence;
      color.set(SENTENCE_COLORS[sentence % SENTENCE_COLORS.length]);
      this.colors.set([color.r, color.g, color.b], token * 3);
      this.seeds[token] = (token * SEED_STEP) % 1;
    }
    this.attrColor.needsUpdate = true;
    this.spheres.geometry.attributes.aSeed.needsUpdate = true;

    this._makeTrajectories();
    this.selected = -1;
    this.hovered = -1;
    this._trajKey = '';
  }

  /** Replace the trajectory tubes: one per token, with two segments per layer. */
  _makeTrajectories() {
    const trace = this.trace;
    if (this.traj) {
      this.group.remove(this.traj.mesh);
      this.traj.geometry.dispose();
      this.traj.material.dispose();
    }
    this.traj = new TubeBatch(trace.N, trace.L * 2, TUBE_SIDES);
    this.traj.material.uniforms.uPulses.value = 6;
    this.traj.material.uniforms.uSpeed.value = 0.22;
    this.group.add(this.traj.mesh);
  }

  // --------------------------------------------------------------- positions

  /**
   * Display position of a token at an integer layer, written into `out`. Returns true if
   * the token is "off scale": further from the centre than EDGE times the trace's radius.
   * Such a token is pulled back onto that distance, in the same direction, so that one
   * far outlier does not shrink everything else to a dot.
   */
  layerPosition(token, layer, out) {
    const positions = this.trace.positions(this.mode);
    const tokenCount = this.trace.N;
    out.fromArray(positions, (layer * tokenCount + token) * 3);
    const limit = EDGE * this.trace.radius;
    const distance = out.length();
    if (distance > limit) out.multiplyScalar(limit / distance);
    return distance > limit;
  }

  /**
   * Work out where every token is drawn for the current (possibly fractional) layer: a
   * straight blend between its positions on the whole layer below and the one above.
   */
  _computeCurrent() {
    const trace = this.trace;
    const layerBelow = Math.floor(this.layer);
    const layerAbove = Math.min(trace.L, layerBelow + 1);
    const fraction = this.layer - layerBelow;
    for (let token = 0; token < trace.N; token++) {
      const offBelow = this.layerPosition(token, layerBelow, pointA);
      const offAbove = this.layerPosition(token, layerAbove, pointB);
      pointA.lerp(pointB, fraction).toArray(this.cur, token * 3);
      // off scale is decided by the nearer of the two whole layers
      const offScale = fraction < 0.5 ? offBelow : offAbove;
      this.offScale[token] = offScale ? 1 : 0;
    }
  }

  /** Where a token is drawn right now. */
  position(token, out = new THREE.Vector3()) {
    return out.fromArray(this.cur, token * 3);
  }

  /**
   * The size of one sphere at a point: proportional to the point's distance from the
   * camera, so that it covers the same number of pixels wherever it is.
   */
  _unitAt(point) {
    return Math.max(SMALLEST_UNIT, point.distanceTo(this.camera.position) * SIZE_PER_DISTANCE);
  }

  // ------------------------------------------------------------ trajectories

  /**
   * Which tokens get a trajectory, and how strongly it is drawn: a Map token -> emphasis.
   * "All paths" gives every token a faint one (except tokens that are off scale on more
   * than half the layers); the selected token and its twins always get a strong one.
   */
  _trajectoriesWanted() {
    const trace = this.trace;
    const wanted = new Map();
    if (this.trajMode === 'all') {
      for (const token of trace.tokens) {
        let layersOffScale = 0;
        for (let layer = 0; layer <= trace.L; layer++) {
          if (this.layerPosition(token.index, layer, pointA)) layersOffScale++;
        }
        if (layersOffScale <= trace.L / 2) wanted.set(token.index, EMPHASIS_ALL);
      }
    }
    if (this.selected >= 0) {
      for (const twin of trace.twins(this.selected)) {
        wanted.set(twin, EMPHASIS_TWIN);
      }
      wanted.set(this.selected, EMPHASIS_SELECTED);
    }
    return wanted;
  }

  /** Draw the trajectories again: for each wanted token, one tube through its position on every layer. */
  _rebuildTrajectories() {
    const trace = this.trace;
    const segments = trace.L * 2;
    const points = new Float32Array((segments + 1) * 3);
    const startColor = new THREE.Color();
    const endColor = new THREE.Color();
    let count = 0;
    for (const [token, emphasis] of this._trajectoriesWanted()) {
      // straight segments between the real layer positions: nothing is smoothed
      for (let step = 0; step <= segments; step++) {
        const layer = (step / segments) * trace.L;             // 0, 0.5, 1, 1.5, ... L
        const layerBelow = Math.floor(layer);
        const layerAbove = Math.min(trace.L, layerBelow + 1);
        this.layerPosition(token, layerBelow, pointA);
        this.layerPosition(token, layerAbove, pointB);
        pointA.lerp(pointB, layer - layerBelow).toArray(points, step * 3);
      }
      // the path runs from a dark version of the sentence's colour to the full colour
      endColor.fromArray(this.colors, token * 3);
      startColor.copy(endColor).multiplyScalar(0.25);
      const radius = PATH_RADIUS + PATH_RADIUS_GAIN * emphasis;
      this.traj.write(count, points, radius, startColor, endColor, emphasis, token * 0.13);
      count++;
    }
    this.traj.commit(count);
  }

  // --------------------------------------------------------------- attention

  /** Attention row of the selected token at the nearest whole layer: [{ i, w }] (token index, weight) or null. */
  attentionRow() {
    const trace = this.trace;
    if (this.selected < 0) return null;
    const layer = Math.round(this.layer);
    const selected = trace.tokens[this.selected];
    const matrix = trace.attention(selected.sentence, layer, this.attention.head);
    if (!matrix) return null;
    const start = trace.sentence(selected.sentence).start;
    const row = [];
    for (let column = 0; column < matrix.T; column++) {
      row.push({ i: start + column, w: matrix.data[selected.pos * matrix.T + column] });
    }
    return row;
  }

  /** The tokens that get an arc: every other token with enough attention, the strongest first. */
  _arcLinks(row) {
    const links = [];
    for (const entry of row) {
      if (entry.i !== this.selected && entry.w >= ARC_MIN_WEIGHT) links.push(entry);
    }
    links.sort(largestWeightFirst);
    return links.slice(0, this.arcs.maxTubes);
  }

  /**
   * Draw the attention arcs again: one from the selected token to every token it looks at.
   *
   * An arc is a quadratic Bezier curve from one token to the other, pulled towards a third
   * point: the middle of the two, moved sideways by a share of their distance. "Sideways"
   * is straight up with the part along the arc's own direction taken out, so every arc bows
   * upwards at a right angle to itself. The radius and the brightness of an arc grow with
   * the attention weight.
   */
  _rebuildArcs() {
    const row = this.attention.on ? this.attentionRow() : null;
    if (!row) {
      this.arcs.commit(0);
      return;
    }
    const points = new Float32Array((ARC_SEGMENTS + 1) * 3);
    this.position(this.selected, pointA);
    const unit = this._unitAt(pointA);
    let count = 0;
    for (const link of this._arcLinks(row)) {
      const weight = link.w;
      this.position(link.i, pointB);
      const length = pointA.distanceTo(pointB);
      pointMiddle.addVectors(pointA, pointB).multiplyScalar(0.5);
      chord.subVectors(pointB, pointA).normalize();
      bowDirection.set(0, 1, 0).addScaledVector(chord, -chord.y);
      if (bowDirection.lengthSq() < 1e-6) bowDirection.set(1, 0, 0);     // the arc itself points straight up: bow sideways
      pointMiddle.addScaledVector(bowDirection.normalize(), length * ARC_BOW);
      sampleBezier(pointA, pointMiddle, pointB, ARC_SEGMENTS, points);
      // thickness follows the attention weight, in screen-constant units like the spheres
      const radius = unit * (ARC_RADIUS + ARC_RADIUS_GAIN * weight);
      const strength = Math.min(1, 0.25 + weight * 2);
      const phase = (count + 1) * 0.21;                        // each arc pulses a little out of step with the others
      this.arcs.write(count, points, radius, WHITE, GOLD, strength, phase);
      count++;
    }
    this.arcs.commit(count);
  }

  // ------------------------------------------------------------------ frame

  /** Once per frame: move everything to where the current layer puts it. */
  update(dt, time) {
    const trace = this.trace;
    if (!trace) return;
    this._computeCurrent();
    this._updateSpheres(time);
    this._updateSun(time);
    this._updateReadingOrder(time);

    const trajKey = `${this.mode}|${this.selected}|${this.trajMode}`;
    if (trajKey !== this._trajKey) {
      this._rebuildTrajectories();
      this._trajKey = trajKey;
    }
    this.traj.material.uniforms.uTime.value = time;
    this.traj.material.uniforms.uOpacity.value = this.attention.on ? 0.3 : 1;   // let the attention arcs read clearly
    this.traj.material.uniforms.uMarker.value = this.layer / trace.L;   // u along a trajectory is layer / L

    this._rebuildArcs();                                             // positions move with the slider
    this.arcs.material.uniforms.uTime.value = time;
  }

  /** Place every sphere and choose its size. */
  _updateSpheres(time) {
    const trace = this.trace;
    let twins = new Set();                                     // the same word elsewhere
    if (this.selected >= 0) twins = new Set(trace.twins(this.selected));
    for (let token = 0; token < trace.N; token++) {
      pointA.fromArray(this.cur, token * 3);
      // Spheres keep a constant size on screen (radius proportional to distance from the
      // camera), so zooming in pulls a tight group of tokens apart instead of merging it.
      const unit = this._unitAt(pointA);
      let size = unit;
      if (this.offScale[token]) size = unit * OFF_SCALE_SIZE;
      if (twins.has(token)) size = unit * (TWIN_SIZE + TWIN_PULSE * Math.sin(time * 3));
      if (token === this.hovered) size *= HOVER_SIZE;
      if (token === this.selected) size = 0.001;               // drawn as the sun instead
      // the radius used for picking: the selected token is as large as its sun
      this.radius[token] = token === this.selected ? unit * SUN_SIZE : size;
      // every sphere turns slowly about a tilted axis, each starting at a different angle
      scratchRotation.setFromAxisAngle(spinAxis.set(0.3, 1, 0.2).normalize(), time * 0.3 + token);
      scratchMatrix.compose(pointA, scratchRotation, scratchScale.setScalar(size));
      this.spheres.setMatrixAt(token, scratchMatrix);
    }
    this.spheres.count = trace.N;
    this.spheres.instanceMatrix.needsUpdate = true;
  }

  /** Put the sun on the selected token and the light inside it. With nothing selected the light is a head light. */
  _updateSun(time) {
    if (this.selected >= 0) {
      this.position(this.selected, this.sun.position);
      this.sun.visible = true;
      this.sun.scale.setScalar(this.radius[this.selected]);
      this.sunMaterial.uniforms.uColor.value.fromArray(this.colors, this.selected * 3);
      this.sunMaterial.uniforms.uTime.value = time;
      this.lightPos.copy(this.sun.position);
    } else {
      this.sun.visible = false;
      // a little to the right of and above the camera
      pointA.set(20, 30, 0).applyQuaternion(this.camera.quaternion);
      this.lightPos.copy(this.camera.position).add(pointA);
    }
  }

  /** Reading order: one thin tube per sentence through its tokens, skipping off-scale ones. */
  _updateReadingOrder(time) {
    const trace = this.trace;
    const points = new Float32Array((SEQUENCE_SEGMENTS + 1) * 3);
    const color = new THREE.Color();
    const darkColor = new THREE.Color();
    let count = 0;
    for (let sentence = 0; sentence < trace.meta.sentences.length; sentence++) {
      const info = trace.meta.sentences[sentence];
      const drawn = [];                                        // the tokens of this sentence that are on scale
      for (let pos = 0; pos < info.tokens.length; pos++) {
        if (!this.offScale[info.start + pos]) drawn.push(info.start + pos);
      }
      if (drawn.length < 2 || count >= this.seq.maxTubes) continue;
      // walk along the tokens in equal steps; each sample lies on the straight line between two neighbours
      for (let step = 0; step <= SEQUENCE_SEGMENTS; step++) {
        const along = (step / SEQUENCE_SEGMENTS) * (drawn.length - 1);
        const before = Math.min(drawn.length - 2, Math.floor(along));
        pointA.fromArray(this.cur, drawn[before] * 3);
        pointB.fromArray(this.cur, drawn[before + 1] * 3);
        pointA.lerp(pointB, along - before).toArray(points, step * 3);
      }
      color.set(SENTENCE_COLORS[sentence % SENTENCE_COLORS.length]);
      darkColor.copy(color).multiplyScalar(0.5);
      this.seq.write(count, points, SEQUENCE_RADIUS, darkColor, color, 0.6, sentence * 0.3);
      count++;
    }
    this.seq.commit(count);
    this.seq.material.uniforms.uTime.value = time;
  }

  /** Radius of a token's sphere, for picking. */
  radiusOf(token) {
    return this.radius[token];
  }
}
