// The target board: the chosen word in the middle and its most similar words around it.
//
// How far a word sits from the middle says how alike the model finds the two words:
//   distance = BOARD_RADIUS x (1 - similarity)
// The scale is the same for every word. 100% alike would be the middle, 0% the rim.
// The direction (the angle around the middle) means nothing: the words are spread
// evenly, and which spot a word gets is chosen only so that the labels have room.
//
// The board lies flat (in the horizontal plane); the camera looks down on it at an angle.

import * as THREE from 'three';
import { boardVertex, boardFragment } from '../shaders/board.glsl.js';

export const NEIGHBOUR_COUNT = 8;                 // words shown around the middle
export const BOARD_RADIUS = 30;                   // world units from the middle (100% alike) to the rim (0% alike)
export const RING_STEP = 0.2;                     // one ring every 20% of similarity
const RING_COLOR = 0x9fd8e8;
const RING_LABEL_ANGLE = 0;                       // the ring values are written at the far side, between two words
const DEGREES = Math.PI / 180;                    // one degree in radians

// The spot of each word, by rank (0 = the most similar word). Angles in degrees: 0 is the
// far side of the board as the camera first sees it, positive is to the right.
// No spot is on the middle line, so four words are on the left and four on the right, and
// each label is written on the outer side of its word. The four most similar words are the
// closest to the middle, where labels would crowd. They get the spots at the left and the
// right, which are the furthest apart on the tilted board; the other four get the far and
// the near side.
const WORD_ANGLES = [-67.5, 67.5, -112.5, 112.5, -22.5, 22.5, -157.5, 157.5];
const FADE_RATE = 4;                              // how quickly the rings fade in and out

/** How far from the middle a word with this similarity (0..1) sits, in world units. */
export function distanceFor(similarity) {
  return BOARD_RADIUS * (1 - similarity);
}

/** A similarity (0..1) as the text shown on screen, for example 0.687 -> "69%". */
export function percent(similarity) {
  return `${Math.round(similarity * 100)}%`;
}

/**
 * The point on the board at `distance` from the middle, in the direction `angle`.
 * Angle 0 is the far side of the board as the camera first sees it; angles grow clockwise.
 */
function pointOnBoard(centre, distance, angle) {
  return [
    centre.x + distance * Math.sin(angle),
    centre.y,
    centre.z - distance * Math.cos(angle),
  ];
}

export class Board {
  /** `itemCapacity` is how many items the universe has room for (the size of a layout). */
  constructor(itemCapacity) {
    this.centre = new THREE.Vector3();
    this.layout = new Float32Array(itemCapacity * 3);     // where every item goes while the board is shown
    this.shown = false;

    // One flat square, turned to lie in the horizontal plane. The shader draws the rings on it.
    const square = new THREE.PlaneGeometry(BOARD_RADIUS * 2, BOARD_RADIUS * 2);
    square.rotateX(-Math.PI / 2);
    this.material = new THREE.ShaderMaterial({
      vertexShader: boardVertex,
      fragmentShader: boardFragment,
      uniforms: {
        uRingStep: { value: RING_STEP },
        uOpacity: { value: 0 },
        uColor: { value: new THREE.Color(RING_COLOR) },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.mesh = new THREE.Mesh(square, this.material);
    this.mesh.visible = false;
  }

  /**
   * Build the layout for a board around item `centreIndex`.
   * `home` is the map layout (flat xyz per item). Every item keeps its place on the map,
   * except the neighbours: each one moves to its spot on the board.
   * `neighbours` is a list of { i, s }: item index and similarity, most similar first.
   */
  layoutFor(home, centreIndex, neighbours) {
    this.layout.set(home);
    this.centre.fromArray(home, centreIndex * 3);
    for (let rank = 0; rank < neighbours.length; rank++) {
      const neighbour = neighbours[rank];
      const angle = WORD_ANGLES[rank] * DEGREES;
      const spot = pointOnBoard(this.centre, distanceFor(neighbour.s), angle);
      this.layout.set(spot, neighbour.i * 3);
    }
    return this.layout;
  }

  /** Show the rings around the centre that layoutFor() was last called with. */
  show() {
    this.mesh.position.copy(this.centre);
    this.mesh.visible = true;
    this.shown = true;
  }

  /** Let the rings fade out. */
  hide() {
    this.shown = false;
  }

  /** One label per ring with its similarity, for example "80%". The rim is 0%. */
  ringLabels() {
    const labels = [];
    for (let similarity = 1 - RING_STEP; similarity > -0.001; similarity -= RING_STEP) {
      labels.push({
        pos: pointOnBoard(this.centre, distanceFor(similarity), RING_LABEL_ANGLE),
        text: percent(Math.max(0, similarity)),
        cls: 'ring',
        center: true,
      });
    }
    return labels;
  }

  /** Called every frame: fade the rings towards shown or hidden. */
  update(dt) {
    const opacity = this.material.uniforms.uOpacity;
    const wanted = this.shown ? 1 : 0;
    opacity.value += (wanted - opacity.value) * Math.min(1, dt * FADE_RATE);
    if (!this.shown && opacity.value < 0.01) this.mesh.visible = false;
  }
}
