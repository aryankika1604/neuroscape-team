// 3D picking by ray casting, written out by hand.
//
// A ray is built from the camera through the mouse position. For every item we
// compute how far its centre is from that ray. A point sprite has no real size in
// the world, so its tolerance is "N pixels at that depth": pixels are converted to
// world units with the same projection scale the point shader uses. Billboards and
// spheres use their real world radius. The best candidate is the one closest to the
// ray, with a small preference for items nearer the camera.

import * as THREE from 'three';
import { isImageKind } from '../scene/universe.js';

const NEAREST_PICK = 1;              // items closer to the camera than this (or behind it) cannot be picked
const IMAGE_POINT_SHARE = 0.6;       // an image is picked within 60% of the point tolerance, or within its own size
const NEARER_WINS = 0.0025;          // how much each unit of distance from the camera counts against a candidate

// Shared temporaries.
const pointer = new THREE.Vector2();
const forward = new THREE.Vector3();

export class Picker {
  /** `universe` is anything with `count`, `cur` (flat xyz positions) and `kind` (one number per item). */
  constructor(universe, camera, view, canvas) {
    this.u = universe;
    this.camera = camera;
    this.view = view;
    this.canvas = canvas;
    this.raycaster = new THREE.Raycaster();
    this.pixelTolerance = 11;       // CSS pixels
    // Four questions the owner of the picker answers by replacing these functions:
    this.imageRadius = () => 2;     // world half-size of an image billboard (set by main)
    this.sphereRadius = () => 0;    // world radius if the item is currently a sphere
    this.imagesVisible = () => true;
    this.canPick = () => true;      // may item i be picked at all right now?
  }

  /** The ray from the camera through a point of the page (in CSS pixels). */
  ray(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    // page pixels -> -1..1 across the canvas, with y pointing up (normalised device coordinates)
    const x = ((clientX - rect.left) / rect.width) * 2 - 1;
    const y = -((clientY - rect.top) / rect.height) * 2 + 1;
    pointer.set(x, y);
    this.raycaster.setFromCamera(pointer, this.camera);
    return this.raycaster.ray;
  }

  /** Index of the item under a point of the page (in CSS pixels), or -1 if there is none. */
  pick(clientX, clientY) {
    const { origin, direction } = this.ray(clientX, clientY);
    this.camera.getWorldDirection(forward);
    // converts distance along the ray to view depth (the ray leans away from the view direction near the edges)
    const cosToForward = direction.dot(forward);

    const u = this.u;
    const cur = u.cur;
    // the tolerance in device pixels, divided by "pixels per world unit at depth 1"
    const toleranceAtDepthOne = (this.pixelTolerance * this.view.dpr) / this.view.scale;
    const showImages = this.imagesVisible();
    const imageRadius = this.imageRadius();

    let best = -1;
    let bestScore = Infinity;
    for (let i = 0; i < u.count; i++) {
      const isImage = isImageKind(u.kind[i]);
      if (isImage && !showImages) continue;
      if (!this.canPick(i)) continue;

      // Ray-to-point distance. With `toItem` = the vector from the ray's start to the item and the
      // ray's direction of length 1, the dot product gives how far along the ray the closest point
      // is. By Pythagoras, (distance from the ray)^2 = |toItem|^2 - along^2.
      const toItemX = cur[i * 3] - origin.x;
      const toItemY = cur[i * 3 + 1] - origin.y;
      const toItemZ = cur[i * 3 + 2] - origin.z;
      const along = toItemX * direction.x + toItemY * direction.y + toItemZ * direction.z;
      if (along < NEAREST_PICK) continue;            // behind the camera
      const offRaySquared = toItemX * toItemX + toItemY * toItemY + toItemZ * toItemZ - along * along;

      // How close to the ray counts as a hit: N pixels, expressed in world units at this depth
      // (things twice as deep look half as big, so the same pixels cover twice the world distance).
      let radius = toleranceAtDepthOne * along * cosToForward;
      if (isImage) {
        radius = Math.max(radius * IMAGE_POINT_SHARE, imageRadius);
      } else {
        const sphereRadius = this.sphereRadius(i);
        if (sphereRadius > radius) radius = sphereRadius;
      }
      if (offRaySquared > radius * radius) continue;

      // lower is better: close to the ray (as a share of the allowed radius), and near the camera
      const score = Math.sqrt(Math.max(offRaySquared, 0)) / radius + along * NEARER_WINS;
      if (score < bestScore) {
        bestScore = score;
        best = i;
      }
    }
    return best;
  }
}
