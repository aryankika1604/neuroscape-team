// Small hash / value-noise / fbm helpers shared by several shaders.
// Hash functions follow the well known "hash without sine" construction by Dave Hoskins (MIT).
//
// A shader has no random number generator. A "hash" stands in for one: it scrambles a
// position into a number that looks random but is always the same for the same position.

export const noise = /* glsl */ `
// One pseudo-random number between 0 and 1 for a 3D point.
// Multiply, keep only the fractional part, mix the three coordinates, and repeat:
// nearby inputs end up far apart, which is what makes the result look random.
float hash13(vec3 point) {
  point = fract(point * 0.1031);
  point += dot(point, point.zyx + 31.32);
  return fract((point.x + point.y) * point.z);
}

// Three pseudo-random numbers between 0 and 1 for a 3D point (same idea as hash13).
vec3 hash33(vec3 point) {
  point = fract(point * vec3(0.1031, 0.1030, 0.0973));
  point += dot(point, point.yxz + 33.33);
  return fract((point.xxy + point.yxx) * point.zyx);
}

// Value noise: smooth random values between 0 and 1.
// Space is cut into unit cubes. Each corner of a cube gets a random number (hash13), and a
// point inside the cube gets a blend of its 8 corners, so the value changes without jumps.
float vnoise(vec3 point) {
  vec3 cell = floor(point);      // which cube the point is in
  vec3 blend = fract(point);     // where it is inside that cube, 0..1 on each axis
  // smoothstep curve: the blend starts and ends flat, so the edges of the cubes do not show
  blend = blend * blend * (3.0 - 2.0 * blend);
  // blend along x on the four edges, then along y, then along z
  return mix(
    mix(mix(hash13(cell), hash13(cell + vec3(1, 0, 0)), blend.x), mix(hash13(cell + vec3(0, 1, 0)), hash13(cell + vec3(1, 1, 0)), blend.x), blend.y),
    mix(mix(hash13(cell + vec3(0, 0, 1)), hash13(cell + vec3(1, 0, 1)), blend.x), mix(hash13(cell + vec3(0, 1, 1)), hash13(cell + vec3(1, 1, 1)), blend.x), blend.y),
    blend.z);
}

// Fractal noise (fbm): four layers of value noise added up. Each layer has about twice
// the detail and half the strength of the one before. This gives the cloudy look, with
// large shapes and small detail at once.
float fbm(vec3 point) {
  float amplitude = 0.5, sum = 0.0;
  for (int i = 0; i < 4; i++) {
    sum += amplitude * vnoise(point);
    point = point * 2.03 + 17.1;     // finer detail, shifted so the layers do not line up
    amplitude *= 0.5;
  }
  return sum;
}
`;
