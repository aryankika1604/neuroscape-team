// Procedural environment: a skybox with hashed stars and a galactic band,
// noise nebulae marking each category, and the shockwave used when a concept is born.

import { noise } from './noise.glsl.js';

// Sky, vertex shader: a cube around the camera. Each corner passes its own position on as
// the direction in which that part of the sky lies.
export const skyVertex = /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = position;
  // rotation only: the sky follows the camera, so it is infinitely far away
  // (mat3 keeps the rotation of the view matrix and drops the movement of the camera)
  vec4 clipPosition = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0);
  gl_Position = clipPosition.xyww;   // depth = 1.0, behind everything
}
`;

// Sky, fragment shader: nothing is stored. Every pixel computes its colour from the
// direction it looks in: a dark blue base, a band of dust, and three layers of stars.
export const skyFragment = /* glsl */ `
uniform float uTime;
varying vec3 vDir;

${noise}

// One layer of stars. The sky is cut into small cells; a hash decides for each cell whether
// it holds a star (density = the share of cells that do) and where in the cell it sits.
float starLayer(vec3 dir, float scale, float density) {
  vec3 scaled = dir * scale;
  vec3 cell = floor(scaled);
  vec3 inCell = fract(scaled) - 0.5;          // position inside the cell, -0.5..0.5
  vec3 random = hash33(cell);                 // three random numbers that stay the same for this cell
  if (random.x > density) return 0.0;         // an empty cell
  vec3 offset = (random - 0.5) * 0.7;
  float starDistance = length(inCell - offset);
  // each star brightens and dims on its own rhythm
  float twinkle = 0.75 + 0.25 * sin(uTime * (0.6 + random.y * 2.0) + random.z * 40.0);
  // a small soft dot: full brightness at the centre of the star, nothing beyond its radius
  return smoothstep(0.09 * (0.4 + random.z), 0.0, starDistance) * twinkle;
}

void main() {
  vec3 dir = normalize(vDir);
  vec3 colour = vec3(0.012, 0.018, 0.035);

  // galactic band: a tilted great circle thickened with noise
  // (the dot product with the axis is 0 on the circle, and exp(-x*x) makes a soft stripe around it)
  vec3 bandAxis = normalize(vec3(0.35, 0.9, 0.25));
  float band = exp(-pow(dot(dir, bandAxis) * 3.2, 2.0));
  float dust = fbm(dir * 3.5 + 4.0);          // fractal noise: uneven clouds inside the band
  colour += band * (0.25 + 0.75 * dust) * vec3(0.035, 0.045, 0.09);
  colour += band * pow(dust, 3.0) * vec3(0.12, 0.06, 0.15);     // brighter purple knots where the dust is thickest

  // three layers of stars: few large ones, then more and smaller ones (more of them inside the band)
  float stars = starLayer(dir, 60.0, 0.12) + 0.7 * starLayer(dir, 120.0, 0.16) + 0.45 * starLayer(dir, 240.0, 0.22 + band * 0.25);
  // each star is tinted somewhere between blue-white and warm white
  colour += stars * mix(vec3(0.7, 0.8, 1.0), vec3(1.0, 0.9, 0.75), hash13(floor(dir * 60.0)));

  gl_FragColor = vec4(colour, 1.0);
}
`;

// Nebula, vertex shader: one flat square per category that always faces the camera.
export const nebulaVertex = /* glsl */ `
attribute vec3 aCentre, aColor;
attribute vec2 aSizeSeed;
varying vec2 vUv;
varying vec3 vColor;
varying float vSeed;
varying float vFade;
void main() {
  // billboard: move the centre into view space, then push the corner out along the screen axes
  vec4 viewPosition = modelViewMatrix * vec4(aCentre, 1.0);
  viewPosition.xy += position.xy * aSizeSeed.x;
  gl_Position = projectionMatrix * viewPosition;
  vUv = position.xy * 2.0;
  vColor = aColor;
  vSeed = aSizeSeed.y;
  // fade out when the camera is inside the cloud so it never whites out the view
  // (-viewPosition.z is the distance in front of the camera)
  vFade = smoothstep(aSizeSeed.x * 0.25, aSizeSeed.x * 1.1, -viewPosition.z);
}
`;

// Nebula, fragment shader: a soft round cloud made of fractal noise.
export const nebulaFragment = /* glsl */ `
uniform float uTime;
varying vec2 vUv;
varying vec3 vColor;
varying float vSeed;
varying float vFade;

${noise}

void main() {
  float radius = length(vUv);
  if (radius > 1.0) discard;
  // the third coordinate differs per cloud (seed) and moves slowly with time, so the cloud drifts
  vec3 samplePoint = vec3(vUv * 1.6, vSeed * 10.0 + uTime * 0.02);
  // domain warping: noise looked up at a position that is itself shifted by noise, which
  // gives wisps and swirls and not just round blobs
  float cloud = fbm(samplePoint + fbm(samplePoint * 1.7 + 3.0));
  // densest in the middle, nothing at the rim, and only where the noise is high enough
  float alpha = pow(1.0 - radius, 1.6) * smoothstep(0.25, 0.8, cloud);
  gl_FragColor = vec4(vColor, alpha * 0.085 * vFade);
}
`;

// Shockwave ring, vertex shader: a square that faces the camera, centred on the new concept.
export const ringVertex = /* glsl */ `
uniform vec3 uCentre;
uniform float uRadius;
varying vec2 vUv;
void main() {
  vec4 viewPosition = modelViewMatrix * vec4(uCentre, 1.0);
  viewPosition.xy += position.xy * uRadius * 2.0;
  gl_Position = projectionMatrix * viewPosition;
  vUv = position.xy * 2.0;
}
`;

// Shockwave ring, fragment shader: a thin bright circle with a fainter one inside it.
export const ringFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uLife;    // 0 at birth, 1 when gone
varying vec2 vUv;
void main() {
  float radius = length(vUv);
  // each smoothstep is 1 exactly on its circle and falls to 0 a little way off it
  float ring = smoothstep(0.12, 0.0, abs(radius - 0.85)) + 0.35 * smoothstep(0.3, 0.0, abs(radius - 0.6));
  float alpha = ring * (1.0 - uLife) * (1.0 - uLife);       // fades out, faster at first
  if (alpha < 0.002) discard;
  gl_FragColor = vec4(mix(uColor, vec3(1.0), 0.4), alpha);
}
`;
