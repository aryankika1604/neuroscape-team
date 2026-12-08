// Word tiles for the tower's floor in focus.
//
// Every token of the sentence stands on the floor as an upright slab with its word
// written on the front. Two things about a tile are data, and both show the same value,
// "how much this token changed on its way up to this floor" (0 = not at all, 1 = the most):
//   - how bright the tile is
//   - how far it is lifted off the floor
// A third value can be shown as well: how strongly the selected word looks at this word
// (its attention). That turns the tile amber and gives it an amber edge.
// Everything else (where a tile stands, how wide it is, its own colour) only says which
// word of which sentence it is.
//
// The words are drawn once with the 2D canvas into one picture (an "atlas"). That
// picture is the texture of every tile; each tile shows its own rectangle of it.
// All tiles are one instanced mesh, so the whole floor is a single draw call.

import * as THREE from 'three';
import { tileVertex, tileFragment } from '../shaders/tower.glsl.js';

export const TILE_HEIGHT = 2.8;        // world units
const TILE_DEPTH = 0.5;                // thickness, front to back
const TILE_GAP = 0.3;                  // free space between two neighbouring tiles
const TILE_REST = 0.15;                // how far above the floor a tile that did not change stands
export const TILE_LIFT = 1.6;          // extra height of a tile that changed the most

const ATLAS_WIDTH = 2048;              // pixels
const PIXELS_PER_UNIT = 40;            // atlas pixels for one world unit of tile
const FONT_SIZE = 72;                  // pixels
const FONT = `600 ${FONT_SIZE}px ui-monospace, "SF Mono", Menlo, Consolas, monospace`;
const INK_COLOR = '#f2fbff';
const INK_OUTLINE = 'rgba(3, 9, 20, 0.9)';
const AMBER = '#ffb23e';               // colour of a tile the selected word looks at

const MARK_NONE = 0;
const MARK_HOVER = 1;
const MARK_SELECTED = 2;

const scratchMatrix = new THREE.Matrix4();
const scratchPosition = new THREE.Vector3();
const scratchScale = new THREE.Vector3();
const noRotation = new THREE.Quaternion();
const hitPoint = new THREE.Vector3();

export class WordTiles {
  constructor(lightDirection) {
    this.group = new THREE.Group();
    this.group.visible = false;
    this.words = [];                   // [{ token, text, x, z, width, color }]
    this.shares = [];                  // per word: the value last given to setShares
    this.mesh = null;
    this.texture = null;
    this.material = new THREE.ShaderMaterial({
      vertexShader: tileVertex,
      fragmentShader: tileFragment,
      uniforms: {
        uWords: { value: null },
        uLightDir: { value: lightDirection },
        uAmbient: { value: 0.6 },
        uDarkest: { value: 0.14 },
        uBrightest: { value: 0.5 },
        uGlow: { value: 0.06 },
        uAmber: { value: new THREE.Color(AMBER) },
      },
    });
  }

  /**
   * Build the tiles for a list of words: [{ token, text, x, z, width, color }].
   * x and z say where the word stands on the floor, width how much room it has.
   */
  setWords(words) {
    this.dispose();
    this.words = words;
    this.shares = new Array(words.length).fill(0);
    if (words.length === 0) return;

    const atlas = drawWordAtlas(words);
    this.texture = new THREE.CanvasTexture(atlas.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 8;       // keeps the letters sharp when a tile is seen at an angle
    this.material.uniforms.uWords.value = this.texture;

    const box = new THREE.BoxGeometry(1, 1, 1);
    this.cellAttribute = new THREE.InstancedBufferAttribute(new Float32Array(words.length * 4), 4);
    this.colorAttribute = new THREE.InstancedBufferAttribute(new Float32Array(words.length * 3), 3);
    this.shareAttribute = new THREE.InstancedBufferAttribute(new Float32Array(words.length), 1);
    this.markAttribute = new THREE.InstancedBufferAttribute(new Float32Array(words.length), 1);
    this.amberAttribute = new THREE.InstancedBufferAttribute(new Float32Array(words.length), 1);
    box.setAttribute('aAmber', this.amberAttribute);
    box.setAttribute('aCell', this.cellAttribute);
    box.setAttribute('aColor', this.colorAttribute);
    box.setAttribute('aShare', this.shareAttribute);
    box.setAttribute('aMark', this.markAttribute);

    const color = new THREE.Color();
    for (let n = 0; n < words.length; n++) {
      const cell = atlas.cells[n];
      this.cellAttribute.setXYZW(n, cell.left, cell.bottom, cell.right, cell.top);
      color.set(words[n].color);
      this.colorAttribute.setXYZ(n, color.r, color.g, color.b);
    }

    this.mesh = new THREE.InstancedMesh(box, this.material, words.length);
    this.mesh.frustumCulled = false;
    this.group.add(this.mesh);
    this.setShares(this.shares);
  }

  /** Free the mesh and the texture of the previous sentence. */
  dispose() {
    if (this.mesh) {
      this.group.remove(this.mesh);
      this.mesh.geometry.dispose();
      this.mesh = null;
    }
    if (this.texture) {
      this.texture.dispose();
      this.texture = null;
    }
    this.words = [];
    this.shares = [];
  }

  /**
   * Give every tile its value for the floor that is shown (one number from 0 to 1 per
   * word, in the order of setWords). The value sets the brightness and the lift.
   */
  setShares(shares) {
    if (!this.mesh) return;
    for (let n = 0; n < this.words.length; n++) {
      const word = this.words[n];
      const share = shares[n];
      this.shares[n] = share;
      this.shareAttribute.setX(n, share);
      scratchPosition.set(word.x, this.centreHeight(share), word.z);
      scratchScale.set(tileWidth(word), TILE_HEIGHT, TILE_DEPTH);
      scratchMatrix.compose(scratchPosition, noRotation, scratchScale);
      this.mesh.setMatrixAt(n, scratchMatrix);
    }
    this.shareAttribute.needsUpdate = true;
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  /**
   * Say how amber every tile is: one number from 0 (not at all) to 1 (fully) per word,
   * in the order of setWords.
   */
  setAmber(strengths) {
    if (!this.mesh) return;
    for (let n = 0; n < this.words.length; n++) {
      this.amberAttribute.setX(n, strengths[n]);
    }
    this.amberAttribute.needsUpdate = true;
  }

  /** Height of a tile's centre above the floor, for a value from 0 to 1. */
  centreHeight(share) {
    return TILE_REST + share * TILE_LIFT + TILE_HEIGHT / 2;
  }

  /** Frame the selected tile and the tile under the pointer (token indices, or -1). */
  setMarks(selectedToken, hoveredToken) {
    if (!this.mesh) return;
    for (let n = 0; n < this.words.length; n++) {
      let mark = MARK_NONE;
      if (this.words[n].token === hoveredToken) mark = MARK_HOVER;
      if (this.words[n].token === selectedToken) mark = MARK_SELECTED;
      this.markAttribute.setX(n, mark);
    }
    this.markAttribute.needsUpdate = true;
  }

  /** Position of the word list entry for a token, or -1 if that token has no tile. */
  indexOf(token) {
    for (let n = 0; n < this.words.length; n++) {
      if (this.words[n].token === token) return n;
    }
    return -1;
  }

  /** World position of the middle of a tile's top edge: lines to a tile end here. */
  topOf(token, out) {
    const n = this.indexOf(token);
    if (n < 0) return null;
    const word = this.words[n];
    const top = this.centreHeight(this.shares[n]) + TILE_HEIGHT / 2;
    return out.set(word.x, this.group.position.y + top, word.z);
  }

  /** World position of a point on the floor just in front of a tile: a note about the tile goes here. */
  footOf(token, out) {
    const n = this.indexOf(token);
    if (n < 0) return null;
    const word = this.words[n];
    return out.set(word.x, this.group.position.y, word.z + TILE_DEPTH / 2);
  }

  /** World position of the centre of a tile's front face. */
  centreOf(token, out) {
    const n = this.indexOf(token);
    if (n < 0) return null;
    const word = this.words[n];
    return out.set(word.x, this.group.position.y + this.centreHeight(this.shares[n]), word.z + TILE_DEPTH / 2);
  }

  /**
   * Which tile does a ray from the camera hit? Returns the token index, or -1.
   * Every tile faces +z, so its front is a rectangle in the plane z = constant. The ray
   * origin + t * direction reaches that plane at t = (planeZ - origin.z) / direction.z;
   * the tile is hit if that point lies inside the rectangle. The nearest hit wins.
   */
  pick(ray) {
    if (!this.mesh || !this.group.visible) return -1;
    if (Math.abs(ray.direction.z) < 1e-6) return -1;           // looking exactly along the tiles: no hit
    let bestToken = -1;
    let bestDistance = Infinity;
    for (let n = 0; n < this.words.length; n++) {
      const word = this.words[n];
      const planeZ = word.z + TILE_DEPTH / 2;
      const distance = (planeZ - ray.origin.z) / ray.direction.z;
      if (distance <= 0 || distance >= bestDistance) continue;
      hitPoint.copy(ray.direction).multiplyScalar(distance).add(ray.origin);
      const centreY = this.group.position.y + this.centreHeight(this.shares[n]);
      const insideWidth = Math.abs(hitPoint.x - word.x) <= tileWidth(word) / 2;
      const insideHeight = Math.abs(hitPoint.y - centreY) <= TILE_HEIGHT / 2;
      if (insideWidth && insideHeight) {
        bestToken = word.token;
        bestDistance = distance;
      }
    }
    return bestToken;
  }
}

/** A tile is a little narrower than the room its word has, so neighbours do not touch. */
function tileWidth(word) {
  return word.width - TILE_GAP;
}

/**
 * Draw every word into one canvas, row after row, and remember where each one went.
 * Returns { canvas, cells } with one cell per word: { left, bottom, right, top } in
 * texture coordinates (0..1, with 0 at the bottom, as WebGL counts).
 */
function drawWordAtlas(words) {
  const cellHeight = Math.round(TILE_HEIGHT * PIXELS_PER_UNIT);

  // first pass: decide where every word goes
  const boxes = [];
  let penX = 0;
  let penY = 0;
  for (const word of words) {
    const cellWidth = Math.round(tileWidth(word) * PIXELS_PER_UNIT);
    if (penX + cellWidth > ATLAS_WIDTH) {      // this row is full: start the next one
      penX = 0;
      penY += cellHeight;
    }
    boxes.push({ x: penX, y: penY, width: cellWidth, height: cellHeight });
    penX += cellWidth;
  }

  const canvas = document.createElement('canvas');
  canvas.width = ATLAS_WIDTH;
  canvas.height = penY + cellHeight;
  const context = canvas.getContext('2d');
  context.font = FONT;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.lineJoin = 'round';
  context.lineWidth = 9;
  context.strokeStyle = INK_OUTLINE;
  context.fillStyle = INK_COLOR;

  // second pass: draw the words and note their rectangles
  const cells = [];
  for (let n = 0; n < words.length; n++) {
    const box = boxes[n];
    const centreX = box.x + box.width / 2;
    const centreY = box.y + box.height / 2;
    // a word that is too wide for its tile is squeezed to fit (maxWidth does that)
    const maxWidth = box.width - 16;
    context.strokeText(words[n].text, centreX, centreY, maxWidth);
    context.fillText(words[n].text, centreX, centreY, maxWidth);
    cells.push({
      left: box.x / canvas.width,
      right: (box.x + box.width) / canvas.width,
      top: 1 - box.y / canvas.height,
      bottom: 1 - (box.y + box.height) / canvas.height,
    });
  }
  return { canvas, cells };
}
