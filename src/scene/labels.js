// Text labels as a small, capped pool of DOM elements positioned by projecting
// world positions with the camera matrices each frame. Labelling thousands of
// points would be unreadable and slow, so only what matters gets a label:
// cluster names, the selection, its neighbours, the hovered item, and a few
// items nearest the camera.
//
// An entry is { i } (a universe item) or { pos: [x, y, z], text }, with optional:
//   cls      CSS class            color    text colour
//   center   centre the text on the point instead of starting beside it
//   awayFrom an item: the text is written on the side of its point that faces away from
//            that item on screen (to the left if the point is left of the item)
//   size     text height in WORLD units: the label then grows and shrinks with distance
//            like an object in the scene (clamped to minPx..maxPx on screen)
//   opacity  0..1                 hide     skip this entry

import * as THREE from 'three';
import { isImageKind } from './universe.js';

const POOL_SIZE = 288;               // the most labels that can be on screen at once

// "Near" labels: names of a few stars right in front of the camera.
const NEAR_EVERY_FRAMES = 10;        // they are looked for again every 10th frame
const NEAR_MAX_DISTANCE = 70;
const NEAR_MIN_DISTANCE = 2;
const NEAR_MIN_FACING = 0.82;        // cosine of the widest angle away from the view direction
const NEAR_FACING_BONUS = 1.6;       // stars in the middle of the view are preferred over stars at its edge
const NEAR_COUNT = 14;
const NEAR_FADE_RANGE = 25;          // a near label fades in over the last 25 units before NEAR_MAX_DISTANCE

// Cluster names: one per category, a little above the middle of its stars.
const CLUSTER_LIFT = 6;
const CLUSTER_MAX_OPACITY = 0.85;
const CLUSTER_FADE_START = 90;       // closer to the camera than this, a cluster name is invisible
const CLUSTER_FADE_RANGE = 160;
const CLUSTER_TOO_CLOSE_X = 120;     // two names closer than this on screen (CSS pixels) would overlap...
const CLUSTER_ROW_HEIGHT = 17;       // ...so the later one is moved down by one row at a time
const CLUSTER_MAX_MOVES = 6;
const BIG_REGION_OPACITY = 0.5;      // the few large region names behind a board are dim and do not fade with distance

const OFF_SCREEN_MARGIN = 1.05;      // labels just outside the edge of the picture are still drawn
const BASE_FONT_PX = 16;             // the size the label CSS is written for
const DEFAULT_MIN_PX = 8;            // limits for labels that have a size in world units
const DEFAULT_MAX_PX = 20;
const SMALLEST_DEPTH = 1e-3;

// Shared temporaries, reused every frame.
const point = new THREE.Vector3();
const forward = new THREE.Vector3();
const otherPoint = new THREE.Vector3();
const spot = { x: 0, y: 0, distance: 0, depth: 0 };      // where the current label goes on screen

export class Labels {
  /** `root` is the page element that holds the labels. The whole pool of elements is created here, hidden. */
  constructor(universe, camera, view, root) {
    this.u = universe;
    this.camera = camera;
    this.view = view;
    this.root = root;
    this.pool = [];
    for (let n = 0; n < POOL_SIZE; n++) {
      const el = document.createElement('div');
      el.style.display = 'none';
      root.appendChild(el);
      // what the element shows now is remembered, so the page is only touched when something changes
      this.pool.push({ el, text: null, cls: null, shown: false });
    }
    this.groups = { sel: [], board: [], hover: [], near: [], tags: [] };   // entries: { i | pos, text?, cls, color? }
    this.showClusters = true;
    this.regions = null;          // null: every region gets its name. A list of category numbers: only those, written large.
    this.regionNamesBelow = 0;    // region names higher on the page than this (CSS pixels from the top) are left out
    this.showNear = true;
    this.frame = 0;
  }

  /** Replace the entries of one group ('sel', 'board', 'hover', 'tags'). */
  set(group, entries) {
    this.groups[group] = entries;
  }

  /** Choose the text items that are close to the camera and roughly in the middle of the view. */
  _findNear() {
    const u = this.u;
    const eye = this.camera.position;
    const viewDirection = this.camera.getWorldDirection(point).clone();
    const found = [];
    for (let i = 0; i < u.count; i++) {
      if (isImageKind(u.kind[i])) continue;
      const dx = u.cur[i * 3] - eye.x;
      const dy = u.cur[i * 3 + 1] - eye.y;
      const dz = u.cur[i * 3 + 2] - eye.z;
      const distance = Math.hypot(dx, dy, dz);
      if (distance > NEAR_MAX_DISTANCE || distance < NEAR_MIN_DISTANCE) continue;
      // cosine of the angle between the view direction and the direction to the item (1 = straight ahead)
      const facing = (dx * viewDirection.x + dy * viewDirection.y + dz * viewDirection.z) / distance;
      if (facing < NEAR_MIN_FACING) continue;                 // roughly in front of the camera
      found.push({ score: distance * (NEAR_FACING_BONUS - facing), index: i });
    }
    found.sort((first, second) => first.score - second.score);

    const near = [];
    if (this.showNear) {
      for (const item of found.slice(0, NEAR_COUNT)) near.push({ i: item.index, cls: 'near' });
    }
    this.groups.near = near;
  }

  /** Everything that wants a label this frame, most important first. An item is listed once only. */
  _collectEntries() {
    const entries = [];
    const seenItems = new Set();
    addGroup(entries, seenItems, this.groups.sel);
    addGroup(entries, seenItems, this.groups.board);
    addGroup(entries, seenItems, this.groups.tags);
    addGroup(entries, seenItems, this.groups.hover);
    if (this.showClusters) {
      const { pos } = this.u.centroids();
      const onlySome = this.regions !== null;
      for (let c = 0; c < this.u.categories.length; c++) {
        if (onlySome && !this.regions.includes(c)) continue;
        const category = this.u.categories[c];
        entries.push({
          pos: [pos[c * 3], pos[c * 3 + 1] + CLUSTER_LIFT, pos[c * 3 + 2]],
          text: category.name, cls: onlySome ? 'cluster big' : 'cluster', color: category.color, cluster: true, big: onlySome,
        });
      }
    }
    addGroup(entries, seenItems, this.groups.near);
    return entries;
  }

  /** Called every frame: put every label where its point is on screen. */
  update() {
    if (this.frame % NEAR_EVERY_FRAMES === 0) this._findNear();
    this.frame += 1;

    const entries = this._collectEntries();
    const placedClusters = [];                     // screen positions of cluster names already shown
    this.camera.getWorldDirection(forward);
    let used = 0;
    for (const entry of entries) {
      if (used >= POOL_SIZE) break;
      if (entry.hide) continue;
      const onScreen = this._project(entry);
      if (!onScreen) continue;
      if (entry.cluster) {
        if (spot.y < this.regionNamesBelow) continue;      // it would sit behind the heading of the page
        spot.y = clearOfOtherClusters(spot.x, spot.y, placedClusters);
        placedClusters.push({ x: spot.x, y: spot.y });
      }
      this._show(this.pool[used], entry);
      used += 1;
    }
    // hide the elements that are not needed this frame
    for (let n = used; n < POOL_SIZE; n++) {
      const slot = this.pool[n];
      if (slot.shown) {
        slot.el.style.display = 'none';
        slot.shown = false;
      }
    }
  }

  /**
   * Work out where an entry's point is on screen and store it in `spot`.
   * Returns false when the point is outside the picture or behind the camera.
   */
  _project(entry) {
    const eye = this.camera.position;
    if (entry.i !== undefined) point.fromArray(this.u.cur, entry.i * 3);
    else point.fromArray(entry.pos);
    spot.distance = point.distanceTo(eye);
    // depth = how far the point is in front of the camera, measured along the view direction (a dot product)
    spot.depth = (point.x - eye.x) * forward.x + (point.y - eye.y) * forward.y + (point.z - eye.z) * forward.z;

    // world -> normalised device coordinates: x and y from -1 to 1 across the picture, z from -1 to 1 in depth
    point.project(this.camera);
    if (point.z > 1 || point.z < -1) return false;
    if (Math.abs(point.x) > OFF_SCREEN_MARGIN || Math.abs(point.y) > OFF_SCREEN_MARGIN) return false;
    // -1..1 -> CSS pixels (y is flipped: on the page it grows downwards)
    spot.x = (point.x * 0.5 + 0.5) * this.view.width;
    spot.y = (-point.y * 0.5 + 0.5) * this.view.height;
    return true;
  }

  /** Where item `index` is on screen, left to right, in CSS pixels. */
  _screenX(index) {
    otherPoint.fromArray(this.u.cur, index * 3).project(this.camera);
    return (otherPoint.x * 0.5 + 0.5) * this.view.width;
  }

  /** Make one pooled element show one entry at `spot`. */
  _show(slot, entry) {
    const style = slot.el.style;
    const text = entry.text ?? this.u.labels[entry.i];
    if (slot.text !== text) {
      slot.el.textContent = text;
      slot.text = text;
    }
    if (slot.cls !== entry.cls) {
      slot.el.className = entry.cls;
      slot.cls = entry.cls;
    }

    const position = `translate3d(${spot.x.toFixed(1)}px, ${spot.y.toFixed(1)}px, 0)`;
    let opacity = 1;
    if (entry.cluster) {
      // cluster names fade as you fly in; the few large ones behind a board keep one dim value
      if (entry.big) opacity = BIG_REGION_OPACITY;
      else opacity = Math.min(CLUSTER_MAX_OPACITY, Math.max(0, (spot.distance - CLUSTER_FADE_START) / CLUSTER_FADE_RANGE));
      style.color = entry.color;
      style.transform = `${position} translate(-50%, 0)`;
    } else {
      if (entry.cls === 'near') opacity = Math.min(1, Math.max(0, (NEAR_MAX_DISTANCE - spot.distance) / NEAR_FADE_RANGE));
      else if (entry.opacity !== undefined) opacity = entry.opacity;
      style.color = entry.color ?? '';
      let transform = position;
      if (entry.center) transform += ' translate(-50%, -50%)';
      // a label that must point away from an item to its right ends at its point instead of starting there
      else if (entry.awayFrom !== undefined && spot.x < this._screenX(entry.awayFrom)) transform += ' translate(-100%, 0)';
      if (entry.size) transform += ` scale(${this._scaleFor(entry).toFixed(3)})`;
      style.transform = transform;
    }
    style.opacity = opacity.toFixed(2);
    if (!slot.shown) {
      style.display = '';
      slot.shown = true;
    }
  }

  /**
   * How much to scale a label whose text height is given in world units.
   * Perspective: a thing of world size s at depth d covers s * scale / d device pixels, where
   * `view.scale` is the projection scale the point shader also uses (see core/renderer.js).
   * Dividing by the pixel ratio turns device pixels into CSS pixels.
   */
  _scaleFor(entry) {
    const depth = Math.max(spot.depth, SMALLEST_DEPTH);
    const heightPx = (entry.size * this.view.scale) / (depth * this.view.dpr);
    const smallest = entry.minPx ?? DEFAULT_MIN_PX;
    const largest = entry.maxPx ?? DEFAULT_MAX_PX;
    const clampedPx = Math.min(largest, Math.max(smallest, heightPx));
    return clampedPx / BASE_FONT_PX;
  }
}

/** Add the entries of one group to the list, leaving out universe items that are already in it. */
function addGroup(entries, seenItems, group) {
  for (const entry of group) {
    if (entry.i !== undefined) {
      if (seenItems.has(entry.i)) continue;
      seenItems.add(entry.i);
    }
    entries.push(entry);
  }
}

/** Cluster names that would sit on top of each other are pushed apart vertically. Returns the new y. */
function clearOfOtherClusters(x, y, placedClusters) {
  let moves = 0;
  while (moves < CLUSTER_MAX_MOVES && overlapsACluster(x, y, placedClusters)) {
    y += CLUSTER_ROW_HEIGHT;
    moves += 1;
  }
  return y;
}

/** True if a cluster name at (x, y) would cover one that is already placed. */
function overlapsACluster(x, y, placedClusters) {
  for (const placed of placedClusters) {
    if (Math.abs(placed.x - x) < CLUSTER_TOO_CLOSE_X && Math.abs(placed.y - y) < CLUSTER_ROW_HEIGHT) return true;
  }
  return false;
}
