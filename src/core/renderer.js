// WebGL renderer, camera and the bloom post-processing chain.

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const BACKGROUND_COLOR = 0x050810;
const EXPOSURE = 1.05;
const FIELD_OF_VIEW = 55;          // degrees, top to bottom
const NEAR_PLANE = 0.5;
const FAR_PLANE = 6000;
const BLOOM_STRENGTH = 0.55;       // how strong the glow around bright things is
const BLOOM_RADIUS = 0.5;
const BLOOM_THRESHOLD = 0.32;      // only pixels brighter than this glow
const MAX_PIXEL_RATIO = 2;         // sharper screens are drawn at 2x at most, to stay fast

/** Create the renderer, the scene, the camera and the bloom chain for one canvas. */
export function createRenderer(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setClearColor(BACKGROUND_COLOR, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = EXPOSURE;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(FIELD_OF_VIEW, 1, NEAR_PLANE, FAR_PLANE);
  camera.position.set(0, 45, 270);

  // The picture is drawn in three passes: the scene, then the glow, then the final colours.
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), BLOOM_STRENGTH, BLOOM_RADIUS, BLOOM_THRESHOLD);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // Size of the drawing area in CSS pixels, the pixel ratio, and the projection scale (see updateScale).
  const view = { width: 1, height: 1, dpr: 1, scale: 1 };

  /** Fit the renderer and the camera to the current size of the canvas. */
  function resize() {
    const width = canvas.clientWidth || window.innerWidth;
    const height = canvas.clientHeight || window.innerHeight;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(width, height, false);
    composer.setPixelRatio(pixelRatio);
    composer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    view.width = width;
    view.height = height;
    view.dpr = pixelRatio;
    updateScale();
  }

  /**
   * Pixels covered by one world unit at view depth 1. Point sizes and the picker both use it.
   * Perspective: at depth 1 the screen shows 2 * tan(fov / 2) world units from top to bottom,
   * so one unit covers (screen height in pixels) / (2 * tan(fov / 2)) pixels. At depth d it is that divided by d.
   */
  function updateScale() {
    const halfFovRadians = THREE.MathUtils.degToRad(camera.fov) / 2;
    view.scale = (view.height * view.dpr) / (2 * Math.tan(halfFovRadians));
  }

  window.addEventListener('resize', resize);
  resize();

  return { renderer, scene, camera, composer, bloom, view, resize, updateScale };
}
