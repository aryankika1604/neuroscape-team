// Textured billboards for the photos. One instanced quad; the instance index is the
// item index, so it shares the universe's arrays (instances that are not photos are
// clipped away in the vertex shader).

import * as THREE from 'three';
import { imageVertex, imageFragment } from '../shaders/image.glsl.js';
import { DATA_URL } from '../data/loader.js';

const IMAGE_SIZE = 3.4;                        // side of a photo in world units
const BLANK_PIXEL = [20, 28, 44, 255];         // dark blue, shown until the atlas has loaded
const MAX_ANISOTROPY = 8;                      // keeps photos sharp when seen at a slant

export class ImageCloud {
  /** `shared` holds the uniforms that every material of the universe uses (see app.js). */
  constructor(universe, shared, renderer) {
    this.u = universe;
    this.geometry = this._buildGeometry(universe);
    this._loadAtlas(universe, renderer);

    this.material = new THREE.ShaderMaterial({
      vertexShader: imageVertex,
      fragmentShader: imageFragment,
      uniforms: {
        ...shared,
        uImgSize: { value: IMAGE_SIZE },
        uAtlas: { value: this.atlas },
      },
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1;
  }

  /** One square, drawn once per item ("instanced"), with the universe's arrays as per-item data. */
  _buildGeometry(universe) {
    const quad = new THREE.PlaneGeometry(1, 1);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = quad.index;
    geometry.setAttribute('position', quad.attributes.position);
    geometry.setAttribute('uv', quad.attributes.uv);
    geometry.setAttribute('iA', universe.attribute('a', true));
    geometry.setAttribute('iB', universe.attribute('b', true));
    geometry.setAttribute('iColor', universe.attribute('color', true));
    geometry.setAttribute('iTile', universe.attribute('tile', true));
    geometry.setAttribute('iKind', universe.attribute('kind', true));
    return geometry;
  }

  /** The atlas (built by pipeline/build.py): one big picture with every photo as a tile. */
  _loadAtlas(universe, renderer) {
    const blank = new THREE.DataTexture(new Uint8Array(BLANK_PIXEL), 1, 1);
    blank.needsUpdate = true;
    this.atlas = blank;
    const atlasInfo = universe.meta.atlas;
    if (!atlasInfo) return;
    // The picture arrives later; until then the blank texture is shown.
    new THREE.TextureLoader().load(new URL(atlasInfo.file, DATA_URL).href, (texture) => {
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = Math.min(MAX_ANISOTROPY, renderer.capabilities.getMaxAnisotropy());
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      this.material.uniforms.uAtlas.value = texture;
      this.atlas = texture;
    });
  }

  /** Called every frame: one instance per item. */
  update() {
    this.geometry.instanceCount = this.u.count;
  }
}
