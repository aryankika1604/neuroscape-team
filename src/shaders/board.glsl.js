// Shaders of the target board (src/scene/board.js): the faint rings that show how alike
// a word is to the word in the middle.

// Vertex shader: the board is one flat square. Nothing special happens here; the place
// inside the square (uv, from 0 to 1) is handed on to the fragment shader.
export const boardVertex = /* glsl */ `
varying vec2 vUv;

void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// Fragment shader: draws thin rings at equal steps from the middle to the rim, and a very
// faint disc under them. uRingStep is the step as a share of the radius (0.2 = five rings).
export const boardFragment = /* glsl */ `
uniform float uRingStep;
uniform float uOpacity;
uniform vec3 uColor;

varying vec2 vUv;

void main() {
  vec2 fromCentre = vUv * 2.0 - 1.0;          // -1..1 across the square
  float radius = length(fromCentre);          // 0 in the middle, 1 at the rim
  // fwidth = how much the radius changes from one pixel to the next, so "onePixel" is the
  // width of a pixel in the same units as radius. The lines keep the same thickness on
  // screen however far away or tilted the board is.
  float onePixel = fwidth(radius);
  if (radius > 1.0 + onePixel) discard;

  // distance to the nearest ring: fract() repeats the pattern once per step
  float steps = radius / uRingStep;
  float toRing = abs(fract(steps + 0.5) - 0.5) * uRingStep;
  // 1 on the line, fading to 0 over one pixel on each side (this is the anti-aliasing)
  float line = 1.0 - smoothstep(onePixel * 0.6, onePixel * 1.6, toRing);
  if (steps < 0.5) line = 0.0;                // no ring in the very middle

  float disc = 0.05 * (1.0 - radius);         // faint fill, a little brighter towards the middle
  float alpha = (line * 0.2 + disc) * uOpacity;
  gl_FragColor = vec4(uColor, alpha);
}
`;

// Vertex shader of one photo tile under the board: a flat square that shows one picture of
// the atlas (the big image that holds every photo). uTile says which part of the atlas:
// left, bottom, width, height, each from 0 to 1.
export const photoVertex = /* glsl */ `
uniform vec4 uTile;

varying vec2 vUv;
varying vec2 vQuad;

void main() {
  // the 0.97 and 0.015 keep a thin margin, so the neighbouring pictures do not bleed in at the edges
  vUv = uTile.xy + (uv * 0.97 + 0.015) * uTile.zw;
  vQuad = uv * 2.0 - 1.0;                    // -1..1 across the square
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// Fragment shader of a photo tile: the picture with rounded corners and a thin light frame.
export const photoFragment = /* glsl */ `
uniform sampler2D uAtlas;
uniform float uOpacity;
uniform float uLit;                          // 1 while the pointer is over this tile

varying vec2 vUv;
varying vec2 vQuad;

void main() {
  // Rounded rectangle as a signed distance: negative inside the shape, 0 on its edge, positive outside.
  float cornerRadius = 0.16;
  vec2 fromCorner = abs(vQuad) - (1.0 - cornerRadius);
  float edgeDistance = length(max(fromCorner, 0.0)) + min(max(fromCorner.x, fromCorner.y), 0.0) - cornerRadius;
  if (edgeDistance > 0.0) discard;

  vec3 texel = texture2D(uAtlas, vUv).rgb;
  // kept under the glow threshold, so a bright sky in a photo does not bloom into a white blob
  vec3 photo = min(texel * 0.72, vec3(0.55));
  float frame = smoothstep(-0.07, -0.04, edgeDistance);        // 1 in a band just inside the edge
  vec3 frameColour = mix(vec3(0.22, 0.3, 0.36), vec3(0.42, 0.62, 0.6), uLit);
  gl_FragColor = vec4(mix(photo, frameColour, frame), uOpacity);
}
`;
