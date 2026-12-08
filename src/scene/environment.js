// Skybox, category nebulae and birth shockwaves.

import * as THREE from 'three';
import {
  skyVertex, skyFragment, nebulaVertex, nebulaFragment, ringVertex, ringFragment,
} from '../shaders/env.glsl.js';

const NEBULA_MIN_SIZE = 30;          // a nebula is at least this wide (world units)...
const NEBULA_SIZE_FACTOR = 3.4;      // ...and otherwise this many times the spread of its category
const RING_COUNT = 4;                // shockwaves that can be on screen at once
const RING_SECONDS = 1.8;            // lifetime of one shockwave
const RING_START_RADIUS = 2;
const RING_GROWTH = 26;              // how much the radius grows over the lifetime

export class Environment {
  /** Build the sky, one nebula per category and the shockwave rings, all inside `this.group`. */
  constructor(universe) {
    this.u = universe;
    this.group = new THREE.Group();
    const quad = new THREE.PlaneGeometry(1, 1);      // one flat square, shared by the nebulae and the rings

    this._createSky();
    this._createNebulae(universe, quad);
    this._createRings(quad);

    this._stamp = -1;
  }

  /** Skybox: a cube drawn at infinite distance with a procedural shader. */
  _createSky() {
    this.skyMaterial = new THREE.ShaderMaterial({
      vertexShader: skyVertex,
      fragmentShader: skyFragment,
      uniforms: { uTime: { value: 0 } },
      side: THREE.BackSide,
      depthWrite: false,
    });
    this.sky = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), this.skyMaterial);
    this.sky.frustumCulled = false;
    this.sky.renderOrder = -10;
    this.group.add(this.sky);
  }

  /** Nebulae: one soft billboard per category, at the category's centroid. */
  _createNebulae(universe, quad) {
    const categoryCount = universe.categories.length;
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = quad.index;
    geometry.setAttribute('position', quad.attributes.position);
    this.centres = new Float32Array(categoryCount * 3);
    this.sizeSeed = new Float32Array(categoryCount * 2);     // per category: its size, and a number that makes each cloud look different
    const colors = new Float32Array(categoryCount * 3);
    for (let c = 0; c < categoryCount; c++) {
      const rgb = universe.categories[c].rgb;
      colors.set([rgb.r, rgb.g, rgb.b], c * 3);
      this.sizeSeed[c * 2 + 1] = c * 0.37 + 0.1;
    }
    this.attrCentre = new THREE.InstancedBufferAttribute(this.centres, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrSize = new THREE.InstancedBufferAttribute(this.sizeSeed, 2).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('aCentre', this.attrCentre);
    geometry.setAttribute('aSizeSeed', this.attrSize);
    geometry.setAttribute('aColor', new THREE.InstancedBufferAttribute(colors, 3));
    geometry.instanceCount = categoryCount;
    this.nebulaMaterial = new THREE.ShaderMaterial({
      vertexShader: nebulaVertex,
      fragmentShader: nebulaFragment,
      uniforms: { uTime: { value: 0 } },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    this.nebulae = new THREE.Mesh(geometry, this.nebulaMaterial);
    this.nebulae.frustumCulled = false;
    this.nebulae.renderOrder = -5;
    this.group.add(this.nebulae);
  }

  /** Shockwave rings: a small pool that is used again and again. */
  _createRings(quad) {
    this.rings = [];
    for (let n = 0; n < RING_COUNT; n++) {
      const material = new THREE.ShaderMaterial({
        vertexShader: ringVertex,
        fragmentShader: ringFragment,
        uniforms: { uCentre: { value: new THREE.Vector3() }, uRadius: { value: 1 }, uColor: { value: new THREE.Color() }, uLife: { value: 1 } },
        blending: THREE.AdditiveBlending, transparent: true, depthWrite: false,
      });
      const mesh = new THREE.Mesh(quad, material);
      mesh.frustumCulled = false;
      mesh.visible = false;
      mesh.renderOrder = 4;
      this.group.add(mesh);
      // life runs from 0 (just started) to 1 (finished); index is the item the ring is centred on
      this.rings.push({ mesh, mat: material, life: 1, index: -1 });
    }
  }

  /** Expanding ring at item `index` (follows it while the universe morphs). */
  shockwave(index, color) {
    // take the ring that is furthest through its life (a finished one if there is any)
    let ring = this.rings[0];
    for (const candidate of this.rings) {
      if (candidate.life >= ring.life) ring = candidate;
    }
    ring.life = 0;
    ring.index = index;
    ring.mat.uniforms.uColor.value.copy(color);
    ring.mesh.visible = true;
  }

  /** Called every frame. */
  update(dt, time) {
    const u = this.u;
    this.skyMaterial.uniforms.uTime.value = time;
    this.nebulaMaterial.uniforms.uTime.value = time;

    // the items moved: put every nebula back on the middle of its category
    if (this._stamp !== u.stamp) {
      const { pos, spread } = u.centroids();
      this.centres.set(pos);
      for (let c = 0; c < spread.length; c++) {
        this.sizeSeed[c * 2] = Math.max(NEBULA_MIN_SIZE, spread[c] * NEBULA_SIZE_FACTOR);
      }
      this.attrCentre.needsUpdate = true;
      this.attrSize.needsUpdate = true;
      this._stamp = u.stamp;
    }

    for (const ring of this.rings) {
      if (ring.life >= 1) {
        ring.mesh.visible = false;
        continue;
      }
      ring.life = Math.min(1, ring.life + dt / RING_SECONDS);
      u.position(ring.index, ring.mat.uniforms.uCentre.value);
      // the ring grows fast at first and then slows down
      ring.mat.uniforms.uRadius.value = RING_START_RADIUS + RING_GROWTH * (1 - Math.pow(1 - ring.life, 3));
      ring.mat.uniforms.uLife.value = ring.life;
    }
  }
}
