// Hand-built tube geometry. A ring of vertices is swept along a list of points using
// parallel-transport frames, and written straight into pre-allocated buffers so the
// tubes can be rebuilt every frame (while the universe morphs) without allocating.

import * as THREE from 'three';
import { flowVertex, flowFragment } from '../shaders/flow.glsl.js';

const TOO_SHORT = 1e-10;            // a squared length below this counts as zero

// Shared temporary vectors (made once, so that writing a tube allocates nothing).
// At each sample of a tube: where its centre is, which way the tube runs, and two
// directions across it. Each ring of vertices lies in the plane of the last two.
const centre = new THREE.Vector3();
const tangent = new THREE.Vector3();        // along the tube
const normal = new THREE.Vector3();         // across the tube
const binormal = new THREE.Vector3();       // across the tube, at a right angle to both
const before = new THREE.Vector3();
const alongTangent = new THREE.Vector3();

export class TubeBatch {
  /**
   * @param maxTubes  how many tubes fit in the buffers
   * @param segments  samples along each tube (segments + 1 rings)
   * @param radial    vertices per ring
   */
  constructor(maxTubes, segments, radial = 6) {
    this.maxTubes = maxTubes;
    this.segments = segments;
    this.radial = radial;
    // Each ring has one more vertex than `radial`: the first is repeated so the texture can wrap round.
    this.vertsPerTube = (segments + 1) * (radial + 1);
    this.indicesPerTube = segments * radial * 6;
    const vertexCount = maxTubes * this.vertsPerTube;

    this.position = new Float32Array(vertexCount * 3);
    this.uv = new Float32Array(vertexCount * 2);
    this.colorA = new Float32Array(vertexCount * 3);
    this.colorB = new Float32Array(vertexCount * 3);
    this.param = new Float32Array(vertexCount * 2);

    const index = this._buildIndexAndUv();
    this.geometry = this._buildGeometry(index);
    this.material = new THREE.ShaderMaterial({
      vertexShader: flowVertex,
      fragmentShader: flowFragment,
      uniforms: {
        uTime: { value: 0 }, uReveal: { value: 1 }, uOpacity: { value: 1 },
        uPulses: { value: 3 }, uSpeed: { value: 0.55 }, uMarker: { value: -1 },
      },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 3;
    this.count = 0;
  }

  /**
   * The index buffer and the uvs never change: build them once.
   * Two neighbouring rings are joined by a band of squares, and each square is two triangles.
   * uv.x runs along the tube (0 to 1), uv.y around it.
   */
  _buildIndexAndUv() {
    const { maxTubes, segments, radial } = this;
    const ringSize = radial + 1;
    const index = new Uint32Array(maxTubes * segments * radial * 6);
    let next = 0;
    for (let tube = 0; tube < maxTubes; tube++) {
      const firstVertex = tube * this.vertsPerTube;
      for (let ring = 0; ring <= segments; ring++) {
        for (let corner = 0; corner <= radial; corner++) {
          const vertex = firstVertex + ring * ringSize + corner;
          this.uv[vertex * 2] = ring / segments;
          this.uv[vertex * 2 + 1] = corner / radial;
          if (ring < segments && corner < radial) {
            // the four corners of one square: two on this ring, two on the next ring
            const here = vertex;
            const onNextRing = vertex + ringSize;
            const beside = vertex + 1;
            const besideOnNextRing = onNextRing + 1;
            index[next++] = here;
            index[next++] = onNextRing;
            index[next++] = beside;
            index[next++] = beside;
            index[next++] = onNextRing;
            index[next++] = besideOnNextRing;
          }
        }
      }
    }
    return index;
  }

  /** Wrap the arrays as GPU attributes. The ones that change every rebuild are marked as dynamic. */
  _buildGeometry(index) {
    const geometry = new THREE.BufferGeometry();
    this.attrPos = new THREE.BufferAttribute(this.position, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrA = new THREE.BufferAttribute(this.colorA, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrB = new THREE.BufferAttribute(this.colorB, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrParam = new THREE.BufferAttribute(this.param, 2).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('position', this.attrPos);
    geometry.setAttribute('uv', new THREE.BufferAttribute(this.uv, 2));
    geometry.setAttribute('aColorA', this.attrA);
    geometry.setAttribute('aColorB', this.attrB);
    geometry.setAttribute('aParam', this.attrParam);
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    geometry.setDrawRange(0, 0);
    return geometry;
  }

  /**
   * Write tube number `slot` from `points` (flat xyz array with segments + 1 samples).
   * `radius` may be a number or a function of the place along the tube, from 0 to 1.
   * `strength` (0..1) and `phase` are passed on to the shader: brightness, and where the pulses start.
   */
  write(slot, points, radius, colorA, colorB, strength = 1, phase = 0) {
    const { segments, radial } = this;
    const firstVertex = slot * this.vertsPerTube;

    for (let ring = 0; ring <= segments; ring++) {
      centre.fromArray(points, ring * 3);
      updateFrame(points, ring, segments);

      const ringRadius = radiusAt(radius, ring / segments);
      for (let corner = 0; corner <= radial; corner++) {
        // a point on a circle of this radius, in the plane of `normal` and `binormal`
        const angle = (corner / radial) * Math.PI * 2;
        const alongNormal = Math.cos(angle) * ringRadius;
        const alongBinormal = Math.sin(angle) * ringRadius;
        const vertex = firstVertex + ring * (radial + 1) + corner;
        this.position[vertex * 3] = centre.x + normal.x * alongNormal + binormal.x * alongBinormal;
        this.position[vertex * 3 + 1] = centre.y + normal.y * alongNormal + binormal.y * alongBinormal;
        this.position[vertex * 3 + 2] = centre.z + normal.z * alongNormal + binormal.z * alongBinormal;
        this.colorA[vertex * 3] = colorA.r;
        this.colorA[vertex * 3 + 1] = colorA.g;
        this.colorA[vertex * 3 + 2] = colorA.b;
        this.colorB[vertex * 3] = colorB.r;
        this.colorB[vertex * 3 + 1] = colorB.g;
        this.colorB[vertex * 3 + 2] = colorB.b;
        this.param[vertex * 2] = strength;
        this.param[vertex * 2 + 1] = phase;
      }
    }
  }

  /** Draw the first `count` tubes and send the changed arrays to the GPU. */
  commit(count) {
    this.count = count;
    this.geometry.setDrawRange(0, count * this.indicesPerTube);
    this.attrPos.needsUpdate = true;
    this.attrA.needsUpdate = true;
    this.attrB.needsUpdate = true;
    this.attrParam.needsUpdate = true;
  }
}

/** The radius of a tube at one place along it (`along` runs from 0 to 1). */
function radiusAt(radius, along) {
  if (typeof radius === 'function') return radius(along);
  return radius;
}

/**
 * Set `tangent`, `normal` and `binormal` for sample number `ring` of a line of points.
 *
 * Parallel transport: the first ring may use any direction across the tube as its normal.
 * Every later ring keeps the normal of the ring before it and only removes the part that
 * now points along the tube. The frame is carried along the curve without being turned
 * around it, so the tube does not twist. (Taking a fresh normal at every ring could flip
 * from one ring to the next and pinch the tube.)
 */
function updateFrame(points, ring, segments) {
  // tangent by central differences: from the sample before to the sample after
  const previous = Math.max(0, ring - 1);
  const following = Math.min(segments, ring + 1);
  tangent.fromArray(points, following * 3).sub(before.fromArray(points, previous * 3));
  if (tangent.lengthSq() < TOO_SHORT) tangent.set(0, 0, 1);
  tangent.normalize();

  if (ring === 0) {
    // any vector perpendicular to the first tangent: start from "up", or from "right" if the tube itself runs up
    normal.set(0, 1, 0);
    if (Math.abs(tangent.y) > 0.9) normal.set(1, 0, 0);
    removePartAlongTangent();
    normal.normalize();
  } else {
    // `normal` still holds the previous ring's normal: project it onto the plane across the new tangent
    removePartAlongTangent();
    if (normal.lengthSq() < TOO_SHORT) normal.set(1, 0, 0);
    normal.normalize();
  }
  // the cross product gives the third direction, at a right angle to the other two
  binormal.crossVectors(tangent, normal);
}

/** normal = normal - (normal . tangent) * tangent, which leaves only the part across the tube. */
function removePartAlongTangent() {
  alongTangent.copy(tangent).multiplyScalar(normal.dot(tangent));
  normal.sub(alongTangent);
}

/**
 * Sample a quadratic Bezier (p0, control, p1) into `out` as segments + 1 points.
 * point(t) = (1 - t)^2 * p0 + 2 * (1 - t) * t * control + t^2 * p1: a curve that starts at p0,
 * ends at p1 and is pulled towards the control point on the way.
 */
export function sampleBezier(p0, control, p1, segments, out) {
  for (let sample = 0; sample <= segments; sample++) {
    const t = sample / segments;
    const rest = 1 - t;
    out[sample * 3] = rest * rest * p0.x + 2 * rest * t * control.x + t * t * p1.x;
    out[sample * 3 + 1] = rest * rest * p0.y + 2 * rest * t * control.y + t * t * p1.y;
    out[sample * 3 + 2] = rest * rest * p0.z + 2 * rest * t * control.z + t * t * p1.z;
  }
  return out;
}
