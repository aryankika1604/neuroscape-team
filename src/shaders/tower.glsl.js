// Shaders for the LLM Lab's tower view, written by hand.
//
//   floor   one translucent plane per layer: faint grid, brighter edge, the current floor
//           highlighted. Close up, only the current floor keeps its grid; every other
//           floor is reduced to a faint outline
//   token   one lit sphere per token per floor. The lighting is the same Lambert +
//           Blinn-Phong + Fresnel-rim model as the planet shader, but without its noise
//           bands: here every visible difference between two spheres has to be data, so
//           the only thing that varies is emitted light, driven by one attribute
//   column  the tube joining a token's spheres on neighbouring floors
//   ring    a flat ring that marks the selected or hovered sphere
//   tile    one upright slab per token on the floor in focus, with the token's word on
//           its front face (the words come from one texture, see lab/tiles.js)
//
// uCut = (height, half-range): fragments further than half-range from that height are not
// drawn at all. Close up, the lines between floors are limited to the current floor this
// way. Nothing that shows data is ever dimmed by distance: there, brightness is data.
//
// Two words used below:
//   fwidth(x)   how much x changes from one pixel to the next. Dividing a distance by it
//               turns the distance into pixels, which is what a smooth (anti-aliased)
//               edge needs: the edge is then blended over about one pixel at any zoom.
//   smoothstep(a, b, x)   0 below a, 1 above b, and a smooth ramp in between.

// Floor, vertex shader: places one flat rectangle per floor (the rectangles are instances
// of one unit square) and hands its size, its floor number and its colour to the fragment shader.
export const floorVertex = /* glsl */ `
attribute vec3 aColor;
attribute vec3 aInfo;        // x = floor number, y = width, z = depth (world units)

varying vec2 vPos;           // position on the floor in world units, from its corner
varying vec2 vSize;
varying float vFloor;
varying vec3 vColor;

void main() {
  vSize = aInfo.yz;
  vPos = uv * vSize;
  vFloor = aInfo.x;
  vColor = aColor;
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * instanceMatrix * vec4(position, 1.0);
}
`;

// Floor, fragment shader: a see-through surface with a grid and a border. The floor the
// viewer is on is drawn brighter; close up, the other floors keep only a faint border.
export const floorFragment = /* glsl */ `
uniform float uCurrent;      // the floor the viewer is on (fractional while travelling)
uniform float uFocus;        // 0 = whole tower (all floors equal), 1 = parked at a floor
uniform float uCell;         // grid spacing, world units
uniform float uOpacity;

varying vec2 vPos;
varying vec2 vSize;
varying float vFloor;
varying vec3 vColor;

void main() {
  // anti-aliased grid lines: distance to the nearest line, measured in pixels
  // (fract gives the place inside one grid cell; dividing by fwidth turns it into pixels).
  // grid is 1 on a line and falls to 0 one pixel away, so a line is about a pixel wide at any distance.
  vec2 cell = vPos / uCell;
  vec2 lineDistance = abs(fract(cell - 0.5) - 0.5) / max(fwidth(cell), vec2(1e-5));
  float grid = 1.0 - min(min(lineDistance.x, lineDistance.y), 1.0);

  // edge: distance to the border of the rectangle, in world units.
  // edge is 1 on the border and fades out over 0.3 world units, so close up the border is a soft band.
  vec2 toBorder = min(vPos, vSize - vPos);
  float edge = 1.0 - smoothstep(0.0, 0.3, min(toBorder.x, toBorder.y));
  // Far away that border is thinner than a pixel and would break up into dashes, so it
  // is also drawn at least one and a half pixels wide.
  vec2 borderPixels = toBorder / max(fwidth(vPos), vec2(1e-5));
  float thinEdge = 1.0 - smoothstep(0.0, 1.5, min(borderPixels.x, borderPixels.y));
  edge = max(edge, thinEdge);

  float floorsAway = abs(vFloor - uCurrent);
  float here = 1.0 - smoothstep(0.0, 1.0, floorsAway);         // 1 on the current floor, 0 on the others

  // A floor that is not the current one: surface, grid and edge on the whole tower,
  // only a faint edge when the viewer is parked at a floor.
  float surface = (0.03 + 0.07 * grid) * (1.0 - uFocus);
  float outline = edge * mix(0.4, 0.16, uFocus);
  float alpha = surface + outline;
  // The current floor is drawn in full on top of that.
  alpha += here * (0.07 + 0.14 * grid + 0.45 * edge);

  // the current floor is also a little whiter than the others
  vec3 color = mix(vColor * 0.85, vec3(1.0), here * 0.3);
  gl_FragColor = vec4(color, alpha * uOpacity);
}
`;

// Token, vertex shader: places one sphere per token per floor (instances of one sphere)
// and hands its world position, its surface direction, its colour and its data value on.
export const tokenVertex = /* glsl */ `
attribute vec3 aColor;
attribute float aGlow;       // 0..1, data: see tower.js

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vColor;
varying float vGlow;

void main() {
  vec4 worldPosition = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vWorld = worldPosition.xyz;
  // instance matrices are translation * uniform scale, so the upper 3x3 is enough for normals
  vNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
  vColor = aColor;
  vGlow = aGlow;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

// Token, fragment shader: a dark lit sphere plus light it gives off itself. The lighting
// only gives the sphere its round look; the emitted light is the data.
export const tokenFragment = /* glsl */ `
uniform vec3 uLightDir;      // direction towards the light, world space
uniform float uAmbient;
uniform float uGlowGain;     // emitted light per unit of aGlow
uniform float uDim;          // 1 = normal, below 1 = a faint "ghost" copy
uniform vec2 uCut;

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vColor;
varying float vGlow;

void main() {
  // outside the range of floors that is drawn: nothing at all
  if (abs(vWorld.y - uCut.x) > uCut.y) discard;
  vec3 normal = normalize(vNormal);
  vec3 toCamera = normalize(cameraPosition - vWorld);
  vec3 toLight = normalize(uLightDir);
  // the direction half-way between the light and the camera, used for the highlight
  vec3 halfway = normalize(toLight + toCamera);

  // Lambert: the surface is brighter the more directly it faces the light.
  float diffuse = max(dot(normal, toLight), 0.0);
  // Blinn-Phong: a small highlight where the surface mirrors the light towards the camera.
  // The power of 40 makes it small and sharp; step() removes it on the side facing away from the light.
  float highlight = pow(max(dot(normal, halfway), 0.0), 40.0) * step(0.0, dot(normal, toLight));
  // Fresnel rim: a faint glow where the surface is seen edge-on, so the outline of a
  // sphere stays visible against the dark background.
  float rim = pow(1.0 - max(dot(normal, toCamera), 0.0), 3.0);

  // The surface is deliberately dark and identical for every sphere of a sentence ...
  vec3 base = vColor * 0.34;
  vec3 lit = base * (uAmbient + diffuse) + vec3(highlight) * 0.1 + vColor * rim * 0.1;
  // ... so that emitted light, which is linear in the data value, is what the eye compares.
  vec3 glow = vColor * vGlow * uGlowGain;
  gl_FragColor = vec4((lit + glow) * uDim, 1.0);
}
`;

// Column, vertex shader: passes on what a tube was given when it was built.
// Uses the vertex layout of TubeBatch (scene/tube.js): aColorA, aColorB, aParam.
export const columnVertex = /* glsl */ `
attribute vec3 aColorA, aColorB;
attribute vec2 aParam;       // x = strength (0..1, data), y = unused

varying vec2 vUv;
varying vec3 vColor;
varying float vStrength;
varying float vY;

void main() {
  vUv = uv;
  vColor = aColorB;
  vStrength = aParam.x;
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vY = worldPosition.y;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

// Column, fragment shader (also used for the bridges): light that is added to the
// picture. Its brightness is uBase + uGain * strength, a straight line in the data value.
export const columnFragment = /* glsl */ `
uniform float uBase;         // brightness of a column that carries no change at all
uniform float uGain;         // extra brightness per unit of strength
uniform float uDim;
uniform vec2 uCut;

varying vec2 vUv;
varying vec3 vColor;
varying float vStrength;
varying float vY;

void main() {
  // outside the range of floors that is drawn: nothing at all
  if (abs(vY - uCut.x) > uCut.y) discard;
  // Cheap cylindrical shading: vUv.y runs once around the tube, so the sine makes one
  // side lighter and the other darker (between 0.24 and 1). No light direction is used;
  // it only makes the tube look round, and is the same for every tube.
  float shade = 0.62 + 0.38 * sin(vUv.y * 6.28318);
  gl_FragColor = vec4(vColor * (uBase + uGain * vStrength) * shade * uDim, 1.0);
}
`;

// Ring, vertex shader: a flat square (tower.js keeps it turned towards the camera).
export const ringVertex = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// Ring, fragment shader: a ring drawn on that square. Only the pixels whose distance
// from the centre lies between uInner and uOuter are coloured.
export const ringFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uInner, uOuter, uOpacity;
varying vec2 vUv;
void main() {
  // distance from the centre of the square: 0 in the middle, 1 at the middle of a side
  float fromCentre = length(vUv - 0.5) * 2.0;
  // anti-aliasing: how much that distance changes over one pixel. The two edges of the
  // ring are blended over that width instead of being cut hard, so they are not jagged.
  float onePixel = fwidth(fromCentre);
  // 1 between the inner and the outer radius, 0 outside, with soft edges
  float alpha = smoothstep(uInner - onePixel, uInner + onePixel, fromCentre) * (1.0 - smoothstep(uOuter - onePixel, uOuter + onePixel, fromCentre));
  if (alpha < 0.01) discard;
  gl_FragColor = vec4(uColor, alpha * uOpacity);
}
`;

// ---------------------------------------------------------------------------- word tiles

// Tile, vertex shader: places one upright box per word (instances of one unit box) and
// works out which part of the word texture belongs to this tile.
export const tileVertex = /* glsl */ `
attribute vec4 aCell;        // where this tile's word is in the texture: left, bottom, right, top
attribute vec3 aColor;       // colour of the sentence
attribute float aShare;      // data: how much the token changed on this floor, 0..1
attribute float aMark;       // 0 = nothing, 1 = under the pointer, 2 = selected
attribute float aAmber;      // data: how strongly the selected word looks at this word, 0..1

varying vec2 vUv;
varying vec2 vWordUv;
varying vec2 vSize;          // width and height of the tile in world units
varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vColor;
varying float vShare;
varying float vMark;
varying float vAmber;
varying float vFront;        // 1 on the face that carries the word, 0 on the other faces

void main() {
  vUv = uv;
  // uv runs from 0 to 1 across a face; this stretches it over the tile's own rectangle of the texture
  vWordUv = mix(aCell.xy, aCell.zw, uv);
  // The instance matrix only moves and stretches the box, so the length of its first two
  // columns is the tile's width and height.
  vSize = vec2(length(instanceMatrix[0].xyz), length(instanceMatrix[1].xyz));
  vColor = aColor;
  vShare = aShare;
  vMark = aMark;
  vAmber = aAmber;
  // the front face is the one whose normal points along +z
  vFront = step(0.5, normal.z);

  vec4 worldPosition = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vWorld = worldPosition.xyz;
  // A box that is only stretched along its own axes keeps its face directions.
  vNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

// Tile, fragment shader: a lit slab whose brightness is the data value, with its word
// printed on the front, an amber tint for attention and a frame for selection and hover.
export const tileFragment = /* glsl */ `
uniform sampler2D uWords;    // every word of the sentence, drawn once into one texture
uniform vec3 uLightDir;      // direction towards the light, world space
uniform float uAmbient;      // light that reaches every face
uniform float uDarkest;      // surface brightness of a tile whose token did not change
uniform float uBrightest;    // surface brightness of a tile whose token changed the most
uniform float uGlow;         // light a tile gives off itself, per unit of change
uniform vec3 uAmber;         // colour of a tile the selected word looks at

varying vec2 vUv;
varying vec2 vWordUv;
varying vec2 vSize;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vColor;
varying float vShare;
varying float vMark;
varying float vAmber;
varying float vFront;

void main() {
  vec3 normal = normalize(vNormal);
  vec3 toCamera = normalize(cameraPosition - vWorld);
  vec3 toLight = normalize(uLightDir);

  // Lambert: a face is brighter the more directly it faces the light.
  float diffuse = max(dot(normal, toLight), 0.0);
  // Blinn-Phong: a small highlight where the surface mirrors the light towards the camera.
  vec3 halfway = normalize(toLight + toCamera);
  float highlight = pow(max(dot(normal, halfway), 0.0), 40.0);

  // The data: the more the token changed, the brighter the tile. This is linear in the value.
  float brightness = mix(uDarkest, uBrightest, vShare);
  // Attention: the tile's own colour turns amber, linearly in the value. Only the colour
  // changes here; how bright the face is still says how much the token changed.
  vec3 tileColor = mix(vColor, uAmber, vAmber);
  vec3 surface = tileColor * brightness;
  // ambient light reaches every face in full; the rest of the light depends on the angle
  vec3 color = surface * (uAmbient + (1.0 - uAmbient) * diffuse) + vec3(highlight) * 0.12;
  // a little light of its own, again linear in the value
  color += tileColor * vShare * uGlow;

  // The word, on the front face only. Its ink has the same colour on every tile, so a
  // dark tile is as easy to read as a bright one.
  vec4 ink = texture2D(uWords, vWordUv);
  color = mix(color, ink.rgb, ink.a * vFront);

  // The distance to the nearest edge of the face, in world units.
  vec2 fromEdge = min(vUv, 1.0 - vUv) * vSize;
  // frame is 1 within 0.10 world units of the edge and fades to 0 at 0.16: a soft-edged border
  float frame = 1.0 - smoothstep(0.10, 0.16, min(fromEdge.x, fromEdge.y));
  // An amber edge whose strength is the same attention value, so that a dark tile
  // that is looked at can still be seen to be lit.
  color = mix(color, uAmber, frame * vAmber * vFront);
  // A white frame marks the selected tile, a fainter one the tile under the pointer.
  float frameStrength = 0.0;
  if (vMark > 0.5) frameStrength = 0.5;
  if (vMark > 1.5) frameStrength = 1.0;
  color = mix(color, vec3(1.0), frame * frameStrength * vFront);

  gl_FragColor = vec4(color, 1.0);
}
`;
