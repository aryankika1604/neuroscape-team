// Image billboards: one instanced quad per item, expanded in view space so it always
// faces the camera, textured from an atlas with a per-instance UV rectangle.

// Vertex shader: runs for the four corners of one square per item. Items that are not
// images are thrown away; for the others the square is placed and sized.
export const imageVertex = /* glsl */ `
attribute vec3 iA, iB, iColor;
attribute vec4 iTile;
attribute float iKind;

uniform float uMix, uImgSize, uFocus;

varying vec2 vUv;
varying vec2 vQuad;
varying vec3 vColor;
varying float vDim;
varying float vDepth;

void main() {
  // not a photo: move the corner outside the visible volume, so nothing is drawn
  if (iKind != 1.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }

  // the same morph as the stars: a blend of the two layouts
  vec3 centre = mix(iA, iB, uMix);
  vec4 viewPosition = modelViewMatrix * vec4(centre, 1.0);

  // billboard: offset in view space, so the quad faces the camera
  // (in view space x is right and y is up on the screen; the projection that follows makes
  // the square smaller with distance, so no size attenuation is needed here).
  // uImgSize is the side of a photo in world units.
  viewPosition.xy += position.xy * uImgSize;
  gl_Position = projectionMatrix * viewPosition;

  // iTile = left, bottom, width, height of this picture in the atlas; the 0.97 and 0.015
  // keep a thin margin so that neighbouring pictures do not bleed in at the edges
  vUv = iTile.xy + (uv * 0.97 + 0.015) * iTile.zw;
  vQuad = position.xy * 2.0;        // -1..1 across the square
  vColor = iColor;
  vDim = mix(1.0, 0.1, uFocus);     // photos fade far back while a board is shown
  vDepth = -viewPosition.z;         // distance in front of the camera
}
`;

// Fragment shader: a photo with rounded corners and a coloured frame.
export const imageFragment = /* glsl */ `
uniform sampler2D uAtlas;

varying vec2 vUv;
varying vec2 vQuad;
varying vec3 vColor;
varying float vDim;
varying float vDepth;

void main() {
  // rounded rectangle (signed distance), discard outside
  // edgeDistance is negative inside the shape, 0 on its edge and positive outside
  float cornerRadius = 0.22;
  vec2 fromCorner = abs(vQuad) - (1.0 - cornerRadius);
  float edgeDistance = length(max(fromCorner, 0.0)) + min(max(fromCorner.x, fromCorner.y), 0.0) - cornerRadius;
  if (edgeDistance > 0.0) discard;

  vec3 texel = texture2D(uAtlas, vUv).rgb;
  float frame = smoothstep(-0.11, -0.07, edgeDistance);      // 1 in a band just inside the edge
  // Photos are kept under the bloom threshold so they stay readable (bright backgrounds
  // would otherwise glow white), and fade with distance so the stars carry the overview.
  vec3 photo = min(texel * 0.62, vec3(0.5));
  vec3 colour = mix(photo, vColor * 0.75, frame);
  colour *= vDim * mix(1.0, 0.4, smoothstep(110.0, 420.0, vDepth));
  gl_FragColor = vec4(colour, 1.0);
}
`;
