// Energy-flow shader for generated tube geometry (connections, fusion path, lens axis).
// uv.x runs along the tube, uv.y around it. Pulses travel along uv.x.

// Vertex shader: the tube's vertices are already in world space (scene/tube.js computes
// them), so this only projects them and passes the per-vertex data on.
export const flowVertex = /* glsl */ `
attribute vec3 aColorA, aColorB;
attribute vec2 aParam;        // x = strength (0..1), y = phase

varying vec2 vUv;
varying vec3 vColorA, vColorB;
varying vec2 vParam;

void main() {
  vUv = uv;
  vColorA = aColorA;
  vColorB = aColorB;
  vParam = aParam;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// Fragment shader: the colour runs from colour A at one end to colour B at the other, and
// the brightness is the sum of a steady glow, travelling pulses, a bright growing tip and
// an optional marker. The tubes are drawn with additive blending, so "alpha" here means
// how much light the tube adds.
export const flowFragment = /* glsl */ `
uniform float uTime, uReveal, uOpacity, uPulses, uSpeed, uMarker;

varying vec2 vUv;
varying vec3 vColorA, vColorB;
varying vec2 vParam;

void main() {
  float along = vUv.x;                            // 0 at the start of the tube, 1 at its end
  if (along > uReveal) discard;                   // grows out from the source
  vec3 colour = mix(vColorA, vColorB, smoothstep(0.0, 1.0, along));

  // travelling pulses: a wave that repeats uPulses times along the tube and moves with time
  // (fract makes a sawtooth 0..1; the two smoothsteps turn each tooth into a soft bump)
  float wave = fract(along * uPulses - uTime * uSpeed + vParam.y);
  float pulse = smoothstep(0.0, 0.12, wave) * smoothstep(0.5, 0.12, wave);
  // cheap cylindrical shading: brighter on one side of the tube than on the other, so it
  // looks round without computing any real lighting
  float shade = 0.65 + 0.35 * sin(vUv.y * 6.28318);
  // fade out over the first and last 4% so the tube has no hard ends
  float ends = smoothstep(0.0, 0.04, along) * smoothstep(1.0, 0.96, along);
  // a bright tip while the tube is still growing (switched off once it is fully revealed)
  float head = smoothstep(0.06, 0.0, uReveal - along) * step(uReveal, 0.999);

  // optional bright marker at position uMarker along the tube (fusion probe)
  float mark = uMarker >= 0.0 ? smoothstep(0.02, 0.0, abs(along - uMarker)) : 0.0;

  // vParam.x is the strength of this tube (similarity): weak links are drawn fainter
  float alpha = (0.28 + 0.9 * pulse + 1.5 * head + 2.0 * mark) * shade * ends * (0.35 + 0.65 * vParam.x) * uOpacity;
  gl_FragColor = vec4(colour + vec3(pulse * 0.25 + mark), alpha);
}
`;
