// Planets and suns. Lighting is written out by hand rather than using a built-in
// material: ambient + Lambert diffuse + Blinn-Phong specular + Fresnel rim, lit by a
// point light at the selected concept.

import { noise } from './noise.glsl.js';

// Vertex shader of a planet: one sphere mesh drawn many times, each copy with its own
// matrix (position, spin, size), colour and seed.
export const planetVertex = /* glsl */ `
attribute vec3 aColor;
attribute float aSeed;

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vObj;
varying vec3 vColor;
varying float vSeed;

void main() {
  vec4 worldPosition = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vWorld = worldPosition.xyz;
  // instance matrices are rotation * uniform scale, so the upper 3x3 is enough for normals
  vNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
  vObj = position;      // the point on the unit sphere, used to paint the surface pattern
  vColor = aColor;
  vSeed = aSeed;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

// Fragment shader of a planet: a painted surface, lit by one point light.
export const planetFragment = /* glsl */ `
uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uLightPower;
uniform float uAmbient;

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vObj;
varying vec3 vColor;
varying float vSeed;

${noise}

void main() {
  // The four directions every lighting formula needs, all of length 1:
  vec3 normalDir = normalize(vNormal);                   // straight out of the surface
  vec3 viewDir = normalize(cameraPosition - vWorld);     // from the surface to the camera
  vec3 toLight = uLightPos - vWorld;
  float lightDistance = length(toLight);
  vec3 lightDir = toLight / max(lightDistance, 1e-4);    // from the surface to the light
  vec3 halfDir = normalize(lightDir + viewDir);          // halfway between light and camera

  // procedural surface: latitude bands warped by noise, unique per planet
  vec3 surfacePoint = vObj * 2.2 + vSeed * 50.0;
  float warp = fbm(surfacePoint);
  float bands = 0.5 + 0.5 * sin(vObj.y * 7.0 + warp * 6.0 + vSeed * 20.0);
  // albedo = the colour of the surface itself, before any light falls on it
  vec3 albedo = mix(vColor * 0.45, mix(vColor, vec3(1.0), 0.25), bands);
  albedo *= 0.8 + 0.4 * fbm(surfacePoint * 2.7);         // a finer layer of noise, as mottling

  // Attenuation: a point light gets weaker with the square of the distance.
  float attenuation = uLightPower / (1.0 + 0.0009 * lightDistance * lightDistance);
  // Lambert diffuse: a surface facing the light is bright, one turned away gets nothing.
  // The dot product of two unit vectors is the cosine of the angle between them.
  float diffuse = max(dot(normalDir, lightDir), 0.0);
  // Blinn-Phong specular: a small shiny highlight where the surface faces halfway between
  // the light and the camera. The power of 48 makes it tight; the step switches it off on
  // the side that faces away from the light.
  float specular = pow(max(dot(normalDir, halfDir), 0.0), 48.0) * step(0.0, dot(normalDir, lightDir));
  // Fresnel rim: surfaces seen at a grazing angle (near the outline) glow a little, which
  // gives the planet an atmosphere and keeps its dark side readable.
  float rim = pow(1.0 - max(dot(normalDir, viewDir), 0.0), 3.0);

  // ambient (a little light everywhere) + diffuse, both tinted by the surface colour;
  // then the highlight in the colour of the light; then the rim in the colour of the planet itself
  vec3 colour = albedo * (uAmbient + diffuse * attenuation * uLightColor)
           + uLightColor * specular * 0.45 * attenuation
           + vColor * rim * 0.55;
  gl_FragColor = vec4(colour, 1.0);
}
`;

// Vertex shader of a sun (the selected concept, and the probe of a fusion): an ordinary mesh.
export const sunVertex = /* glsl */ `
varying vec3 vObj;
varying vec3 vNormal;
varying vec3 vWorld;
void main() {
  vObj = position;
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vWorld = worldPosition.xyz;
  vNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

// Fragment shader of a sun: it gives off light itself, so there is no lighting formula,
// only a moving noise pattern for the surface.
export const sunFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uTime;
varying vec3 vObj;
varying vec3 vNormal;
varying vec3 vWorld;

${noise}

void main() {
  vec3 viewDir = normalize(cameraPosition - vWorld);
  // two layers of fractal noise that drift at different speeds, multiplied: bright cells that boil
  float swirl = fbm(vObj * 3.0 + vec3(0.0, uTime * 0.35, uTime * 0.2));
  float cells = fbm(vObj * 7.0 - vec3(uTime * 0.25));
  float heat = 0.55 + 0.9 * swirl * cells * 2.0;
  // limb darkening: like the real sun, the disc is brightest in the middle (where the
  // surface faces the camera) and darker towards the edge
  float limb = pow(max(dot(normalize(vNormal), viewDir), 0.0), 0.6);
  vec3 colour = mix(uColor, vec3(1.0, 0.97, 0.9), 0.45) * heat * (0.55 + 0.75 * limb) * 1.05;
  gl_FragColor = vec4(colour, 1.0);
}
`;
