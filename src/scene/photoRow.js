// The row of photos under the board: up to three stored photos that the model finds most
// similar to the chosen word. They are flat tiles in the 3D scene, textured from the atlas.
//
// The photos are not placed on the board, because the similarity between a word and a photo
// is on a lower scale than between two words: the two cannot share one ruler.
//
// The row always hangs just below the board as the camera sees it, and the tiles always
// face the camera. So their place is worked out again every frame from the camera.

import * as THREE from 'three';
import { photoVertex, photoFragment } from '../shaders/board.glsl.js';
import { BOARD_RADIUS } from './board.js';

export const PHOTO_COUNT = 3;                // the most photos shown
const TILE_SIZE = 8.5;                       // side of a photo, in world units
const TILE_STEP = 10;                        // from the middle of one photo to the middle of the next
const GAP_BELOW_BOARD = 3.2;                 // from the lowest point of the board to the heading
const HEADING_HEIGHT = 2.6;                  // room for the heading above the photos
const CREDIT_DROP = 1.6;                     // the credit is written this far below a photo
const FADE_RATE = 4;                         // how quickly the photos fade in and out
const HEADING = 'Photos the AI matches';
const LICENCE_NAMES = { cc0: 'CC0', pdm: 'Public Domain Mark' };

// Shared temporaries, reused every frame.
const right = new THREE.Vector3();
const up = new THREE.Vector3();
const flatUp = new THREE.Vector3();
const rim = new THREE.Vector3();
const middle = new THREE.Vector3();
const corner = new THREE.Vector3();
const spot = new THREE.Vector3();

/** One line of text that names the photo, its maker, its licence and where it is from. */
export function creditText(credit) {
  if (!credit) return '';
  const licence = LICENCE_NAMES[credit.license] ?? credit.license;
  return `“${credit.title}” by ${credit.creator} · ${licence} · ${credit.source}`;
}

export class PhotoRow {
  /** `universe` holds the atlas rectangle and the credit of every photo; `canvas` is the 3D picture. */
  constructor(universe, camera, canvas) {
    this.u = universe;
    this.camera = camera;
    this.canvas = canvas;
    this.centre = new THREE.Vector3();        // the middle of the board the row hangs under
    this.photos = [];                         // item numbers of the photos shown, best match first
    this.hovered = -1;                        // which tile the pointer is over, or -1
    this.shown = false;

    this.group = new THREE.Group();
    this.tiles = [];
    const square = new THREE.PlaneGeometry(TILE_SIZE, TILE_SIZE);
    for (let n = 0; n < PHOTO_COUNT; n++) {
      const material = new THREE.ShaderMaterial({
        vertexShader: photoVertex,
        fragmentShader: photoFragment,
        uniforms: {
          uAtlas: { value: null },
          uTile: { value: new THREE.Vector4() },
          uOpacity: { value: 0 },
          uLit: { value: 0 },
        },
        transparent: true,
        depthTest: false,                      // the row is always readable, whatever floats in front of it
      });
      const tile = new THREE.Mesh(square, material);
      tile.visible = false;
      tile.renderOrder = 5;
      this.tiles.push(tile);
      this.group.add(tile);
    }

    // Two labels that the label system draws: the heading, and the credit of the photo under the pointer.
    this.headingLabel = { pos: [0, 0, 0], text: HEADING, cls: 'photos-head', center: true, hide: true };
    this.creditLabel = { pos: [0, 0, 0], text: '', cls: 'credit', center: true, hide: true };
  }

  /** The labels of the row, to be handed to the label system once. */
  labels() {
    return [this.headingLabel, this.creditLabel];
  }

  /**
   * Show these photos under the board whose middle is `centre`.
   * `photos` is a list of { i }: item numbers, best match first. An empty list hides the row.
   */
  show(photos, centre) {
    this.centre.copy(centre);
    this.photos = [];
    for (const photo of photos.slice(0, PHOTO_COUNT)) this.photos.push(photo.i);
    for (let n = 0; n < PHOTO_COUNT; n++) {
      const tile = this.tiles[n];
      tile.visible = n < this.photos.length;
      if (!tile.visible) continue;
      // which part of the atlas this photo is: left, bottom, width, height
      tile.material.uniforms.uTile.value.fromArray(this.u.tile, this.photos[n] * 4);
    }
    this.shown = this.photos.length > 0;
    this.headingLabel.hide = !this.shown;
    this.setHovered(-1);
  }

  /** Let the row fade out. */
  hide() {
    this.shown = false;
    this.headingLabel.hide = true;
    this.setHovered(-1);
  }

  /** Light the frame of tile `n` and show its credit below it (-1: none). */
  setHovered(n) {
    this.hovered = n;
    for (let k = 0; k < PHOTO_COUNT; k++) {
      this.tiles[k].material.uniforms.uLit.value = k === n ? 1 : 0;
    }
    this.creditLabel.hide = n < 0;
    if (n >= 0) this.creditLabel.text = creditText(this.u.credits[this.photos[n] - this.u.nText]);
  }

  /**
   * How far below the middle of the board its lowest point appears, as the camera sees it now.
   * The answer is in world units at the depth of the middle of the board.
   */
  _boardBottom() {
    // The rim point that is lowest in the picture: from the middle, go against the flat
    // (horizontal) part of the camera's "up" direction.
    flatUp.set(up.x, 0, up.z);
    if (flatUp.lengthSq() < 1e-6) return 0;                    // the board is seen exactly edge-on
    rim.copy(this.centre).addScaledVector(flatUp.normalize(), -BOARD_RADIUS);
    // In camera space x is right, y is up and -z is the distance in front of the camera.
    rim.applyMatrix4(this.camera.matrixWorldInverse);
    middle.copy(this.centre).applyMatrix4(this.camera.matrixWorldInverse);
    // Perspective: the rim is nearer than the middle, so it looks bigger. Multiplying by
    // (depth of the middle / depth of the rim) gives its height at the depth of the middle.
    const rimHeight = rim.y * (middle.z / rim.z);
    return Math.max(0, middle.y - rimHeight);
  }

  /** Called every frame: hang the row under the board, facing the camera, and fade it. */
  update(dt, atlas) {
    const camera = this.camera;
    // the camera's own "right" and "up" directions are the first two columns of its matrix
    right.setFromMatrixColumn(camera.matrixWorld, 0);
    up.setFromMatrixColumn(camera.matrixWorld, 1);

    const headingDrop = this._boardBottom() + GAP_BELOW_BOARD;
    const tileDrop = headingDrop + HEADING_HEIGHT + TILE_SIZE / 2;
    spot.copy(this.centre).addScaledVector(up, -headingDrop);
    spot.toArray(this.headingLabel.pos);

    let anyVisible = false;
    for (let n = 0; n < PHOTO_COUNT; n++) {
      const tile = this.tiles[n];
      const uniforms = tile.material.uniforms;
      uniforms.uAtlas.value = atlas;
      const wanted = this.shown && n < this.photos.length ? 1 : 0;
      uniforms.uOpacity.value += (wanted - uniforms.uOpacity.value) * Math.min(1, dt * FADE_RATE);
      if (wanted === 0 && uniforms.uOpacity.value < 0.01) tile.visible = false;
      if (!tile.visible) continue;
      anyVisible = true;
      // tiles are spread along the camera's "right", centred under the board
      const sideways = (n - (this.photos.length - 1) / 2) * TILE_STEP;
      tile.position.copy(this.centre).addScaledVector(up, -tileDrop).addScaledVector(right, sideways);
      tile.quaternion.copy(camera.quaternion);                 // face the camera
      if (n === this.hovered) {
        spot.copy(tile.position).addScaledVector(up, -(TILE_SIZE / 2 + CREDIT_DROP));
        spot.toArray(this.creditLabel.pos);
      }
    }
    this.group.visible = anyVisible;
  }

  /** Which tile is under this point of the page (CSS pixels)? Returns its number, or -1. */
  tileAt(clientX, clientY) {
    if (!this.shown) return -1;
    const rect = this.canvas.getBoundingClientRect();
    for (let n = 0; n < this.photos.length; n++) {
      const tile = this.tiles[n];
      // project the middle of the tile and the middle of its right edge: 3D point -> -1..1 across the picture
      spot.copy(tile.position).project(this.camera);
      corner.copy(tile.position).addScaledVector(right, TILE_SIZE / 2).project(this.camera);
      const x = rect.left + (spot.x * 0.5 + 0.5) * rect.width;
      const y = rect.top + (-spot.y * 0.5 + 0.5) * rect.height;
      const halfSide = Math.abs(corner.x - spot.x) * 0.5 * rect.width;       // half the tile, in pixels
      if (Math.abs(clientX - x) <= halfSide && Math.abs(clientY - y) <= halfSide) return n;
    }
    return -1;
  }
}
