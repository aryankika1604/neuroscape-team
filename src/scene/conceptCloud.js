// Every item in the universe as one THREE.Points draw call.

import * as THREE from 'three';
import { pointVertex, pointFragment } from '../shaders/point.glsl.js';

const STAR_SIZE = 1.25;      // size of an ordinary star in world units (the shader varies it a little per star)

export class ConceptCloud {
  /** `shared` holds the uniforms that every material of the universe uses (see app.js). */
  constructor(universe, shared) {
    this.u = universe;

    // One vertex per item. The arrays belong to the universe; the shader blends
    // `position` (layout a) and `posB` (layout b) to find where each star is drawn.
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', universe.attribute('a'));
    geometry.setAttribute('posB', universe.attribute('b'));
    geometry.setAttribute('aColor', universe.attribute('color'));
    geometry.setAttribute('aKind', universe.attribute('kind'));
    geometry.setAttribute('aState', universe.attribute('state'));
    geometry.setAttribute('aSeed', universe.attribute('seed'));
    geometry.setAttribute('aBirth', universe.attribute('birth'));
    geometry.setAttribute('aId', universe.attribute('id'));
    this.geometry = geometry;

    // Additive blending: where stars overlap their light adds up, like glowing dots.
    this.material = new THREE.ShaderMaterial({
      vertexShader: pointVertex,
      fragmentShader: pointFragment,
      uniforms: { ...shared, uSize: { value: STAR_SIZE } },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });

    this.mesh = new THREE.Points(geometry, this.material);
    this.mesh.frustumCulled = false;   // positions are computed in the shader
    this.mesh.renderOrder = 2;
  }

  /** Called every frame: draw exactly as many points as there are items. */
  update() {
    this.geometry.setDrawRange(0, this.u.count);
  }
}
