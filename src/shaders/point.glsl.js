// Star shader: every concept is one GL point.
//  - position is a blend of two layouts (the morph mechanism)
//  - size is attenuated by perspective by hand: world size * (viewport px / 2 tan(fov/2)) / view depth
//  - state (selected / neighbour / dimmed) is a per-vertex attribute

// Vertex shader: decides where each star is, how big it is on screen and how bright.
export const pointVertex = /* glsl */ `
attribute vec3 posB;
attribute vec3 aColor;
attribute float aKind, aState, aSeed, aBirth, aId;

uniform float uMix, uTime, uScale, uSize, uFocus, uHoverId;

varying vec3 vColor;
varying float vAlpha;
varying float vCore;

void main() {
  // The morph: every star has two positions (position = layout a, posB = layout b) and is
  // drawn at a blend of them. uMix runs from 0 to 1 while a layout change animates.
  vec3 blended = mix(position, posB, uMix);
  // slow drift so the universe never looks frozen
  // (each star sways a third of a unit on its own rhythm, set by its seed).
  // Highlighted stars stand still: on the board their distance from the middle is a measurement.
  if (aState < 0.5) {
    blended += 0.35 * vec3(sin(uTime * 0.41 + aSeed * 40.0), cos(uTime * 0.37 + aSeed * 71.0), sin(uTime * 0.29 + aSeed * 113.0));
  }

  // view space: the camera sits at the origin and looks down -z
  vec4 viewPosition = modelViewMatrix * vec4(blended, 1.0);
  gl_Position = projectionMatrix * viewPosition;

  bool isImage = aKind == 1.0;      // a photo
  bool isTyped = aKind == 2.0;      // a phrase typed by the viewer

  float size = uSize * (0.8 + 0.5 * aSeed);     // world size, a little different for every star
  float alpha = 0.6;
  float core = 0.6;                             // strength of the white centre

  if (isTyped) { core = 1.0; size *= 1.3; }

  // aState: 0 normal, 1 neighbour, 2 selected (compared with a margin, because the number
  // arrives as a float)
  float dim = 1.0;
  if (aState < 0.5) dim = mix(1.0, 0.14, uFocus);                // normal stars fade while a word is chosen
  if (aState > 0.5 && aState < 1.5) { size *= 1.8; core = 1.0; alpha = 1.0; }
  if (aState > 1.5) { size *= 3.6; core = 1.0; alpha = 1.0; }
  if (abs(aId - uHoverId) < 0.5) { size *= 1.9; core = 1.0; dim = max(dim, 0.9); alpha = max(alpha, 0.8); }

  // a newly added star starts five times too big and shrinks to its size in 1.6 seconds
  float born = clamp((uTime - aBirth) / 1.6, 0.0, 1.0);
  size *= mix(5.0, 1.0, born);

  // An image is drawn by its billboard (imageCloud.js), so its point is switched off.
  if (isImage) { alpha = 0.0; core = 0.0; }

  float twinkle = 0.86 + 0.14 * sin(uTime * (1.3 + aSeed * 2.0) + aSeed * 90.0);
  // Perspective size attenuation, done by hand because GL points have a fixed size in pixels.
  // uScale is the number of pixels that one world unit covers at depth 1, and -viewPosition.z is
  // the depth of this star. Dividing by the depth makes a star twice as far look half as big.
  float pixelSize = size * uScale / max(-viewPosition.z, 0.1);
  gl_PointSize = clamp(pixelSize, 1.8, 260.0);

  vColor = aColor;
  // a star that would be smaller than 1.8 pixels is drawn at 1.8 pixels but fainter instead,
  // so distant stars fade out and do not flicker
  vAlpha = alpha * dim * twinkle * clamp(pixelSize / 1.8, 0.3, 1.0);
  vCore = core * (0.4 + 0.6 * dim);
}
`;

// Fragment shader: paints each point as a round, soft star (a GL point is a square).
export const pointFragment = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
varying float vCore;

void main() {
  // gl_PointCoord runs from 0 to 1 across the square; move the origin to its centre
  vec2 fromCentre = gl_PointCoord * 2.0 - 1.0;
  float radius = length(fromCentre);
  if (radius > 1.0 || vAlpha < 0.004) discard;      // outside the circle, or invisible anyway
  float halo = pow(1.0 - radius, 3.0);              // soft glow that falls off quickly towards the edge
  float core = smoothstep(0.34, 0.0, radius);       // bright centre
  vec3 colour = vColor * halo + mix(vColor, vec3(1.0), 0.75) * core * vCore;
  gl_FragColor = vec4(colour, vAlpha);
}
`;
