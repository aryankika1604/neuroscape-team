// Camera control: orbit (OrbitControls), free flight (hand-written) and animated
// flights to a new viewpoint.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { easeInOut } from '../core/state.js';

const HOME = { position: new THREE.Vector3(0, 45, 270), target: new THREE.Vector3(0, 0, 0) };
const BASE_FOV = 55;
const UP = new THREE.Vector3(0, 1, 0);

// Travel (an animated flight to a new viewpoint)
const TURN_AHEAD = 1.25;             // the camera finishes turning when 1 / 1.25 = 80% of the flight is done
const POSE_SECONDS = 2.0;
const POSE_FOV_KICK = 8;

// Orbit
const ORBIT_PIVOT_DISTANCE = 60;     // after flying, orbit around a point this far in front of the camera
const AUTO_ROTATE_SPEED = 0.35;

// Fly mode
const LOOK_SPEED = 0.0028;           // radians turned per pixel of mouse movement
const MAX_PITCH = 1.5;               // looking up or down stops just short of straight up (radians)
const WHEEL_PUSH = 0.25;             // speed added per unit of wheel scroll
const FLY_ACCELERATION = 190;
const FLY_BOOST = 3.2;               // with Shift held
const FLY_DRAG = 2.6;                // higher = the camera stops sooner when the keys are released

// Shared temporaries (made once, so nothing is allocated per frame).
const direction = new THREE.Vector3();
const lookMatrix = new THREE.Matrix4();

export class CameraRig {
  /** `onFovChange` is called whenever the field of view changes (the app then works out its pixel scale again). */
  constructor(camera, canvas, onFovChange = () => {}) {
    this.camera = camera;
    this.canvas = canvas;
    this.onFovChange = onFovChange;

    this.controls = new OrbitControls(camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.6;
    this.controls.zoomSpeed = 0.9;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 1400;
    this.controls.target.copy(HOME.target);

    this.baseFov = BASE_FOV;      // field of view at rest; a view may ask for a longer lens (see lab/towerView.js)
    this.mode = 'orbit';          // orbit | fly
    this.travel = null;           // the flight in progress, if any (see travelToPose)
    this.autoRotate = false;
    this.onModeChange = () => {};

    // ---- fly state
    this.keys = new Set();                           // codes of the keys that are held down
    this.velocity = new THREE.Vector3();
    this.euler = new THREE.Euler(0, 0, 0, 'YXZ');    // the view direction as turn (y) and tilt (x) angles
    this.looking = false;                            // true while the mouse button is held in fly mode
    this._bindFlyControls();
  }

  /** Keyboard and mouse for fly mode. */
  _bindFlyControls() {
    const canvas = this.canvas;
    window.addEventListener('keydown', (event) => {
      if (event.target.matches?.('input, textarea')) return;      // typing in a field is not flying
      this.keys.add(event.code);
    });
    window.addEventListener('keyup', (event) => this.keys.delete(event.code));
    window.addEventListener('blur', () => this.keys.clear());
    canvas.addEventListener('pointerdown', (event) => {
      if (this.mode === 'fly' && event.button === 0) {
        this.looking = true;
        canvas.setPointerCapture(event.pointerId);
      }
    });
    canvas.addEventListener('pointerup', () => { this.looking = false; });
    canvas.addEventListener('pointermove', (event) => {
      if (this.mode !== 'fly' || !this.looking || this.travel) return;
      // drag to look around: change the turn and tilt angles, then build the rotation from them again
      this.euler.setFromQuaternion(this.camera.quaternion);
      this.euler.y -= event.movementX * LOOK_SPEED;
      this.euler.x = THREE.MathUtils.clamp(this.euler.x - event.movementY * LOOK_SPEED, -MAX_PITCH, MAX_PITCH);
      this.camera.quaternion.setFromEuler(this.euler);
    });
    canvas.addEventListener('wheel', (event) => {
      if (this.mode !== 'fly') return;
      event.preventDefault();
      // the wheel pushes the camera forwards or backwards along the view direction
      this.camera.getWorldDirection(direction);
      this.velocity.addScaledVector(direction, -event.deltaY * WHEEL_PUSH);
    }, { passive: false });
  }

  /** True while the camera is being moved by a flight, not by the user. */
  get busy() { return this.travel !== null; }

  /** Switch between 'orbit' and 'fly'. */
  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    if (mode === 'fly') {
      this.controls.enabled = false;
      this.velocity.set(0, 0, 0);
    } else {
      // hand control back to OrbitControls, pivoting around a point in front of the camera
      this.camera.getWorldDirection(direction);
      this.controls.target.copy(this.camera.position).addScaledVector(direction, ORBIT_PIVOT_DISTANCE);
      this.controls.enabled = true;
    }
    this.onModeChange(mode);
  }

  /** Fly back to the opening view. */
  reset() {
    this.setMode('orbit');
    return this.travelToPose(HOME.position, HOME.target);
  }

  /**
   * Fly the camera in a straight line to `position`, ending up looking at `target`.
   * The orientation is a quaternion slerp from the current view to the final one, and the
   * field of view widens by `kick` degrees mid-flight for a sense of speed.
   * Returns a promise that resolves when the flight is over.
   */
  travelToPose(position, target, duration = POSE_SECONDS, kick = POSE_FOV_KICK) {
    const from = this.camera.position.clone();
    const to = position.clone();
    const startRotation = this.camera.quaternion.clone();
    // the rotation the camera has when it stands at `to` and looks at `target`
    const endRotation = new THREE.Quaternion().setFromRotationMatrix(lookMatrix.lookAt(to, target, UP));
    return new Promise((resolve) => {
      // a flight that is still going on ends here: whoever waits for it may carry on
      if (this.travel) this.travel.resolve();
      this.controls.enabled = false;
      this.travel = {
        from, to, startRotation, endRotation,
        target: target.clone(),
        progress: 0,                      // 0 at the start, 1 on arrival
        duration,
        resolve,
        fovKick: kick,
        startFov: this.camera.fov,
      };
    });
  }

  /** End the flight in progress where the camera is now (also called when a flight arrives). */
  cancelTravel() {
    if (!this.travel) return;
    const travel = this.travel;
    this.travel = null;
    this._setFov(this.baseFov);
    this.controls.target.copy(travel.target);
    this.controls.enabled = this.mode === 'orbit';
    travel.resolve();
  }

  /** Change the field of view (in degrees) and tell whoever depends on it. */
  _setFov(fov) {
    if (Math.abs(this.camera.fov - fov) < 1e-3) return;
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
    this.onFovChange();
  }

  /** Called every frame: exactly one of the three ways of moving the camera is active. */
  update(dt) {
    if (this.travel) {
      this._updateTravel(dt);
      return;
    }
    if (this.mode === 'fly') {
      this._updateFly(dt);
      return;
    }
    this.controls.autoRotate = this.autoRotate;
    this.controls.autoRotateSpeed = AUTO_ROTATE_SPEED;
    this.controls.update();
  }

  /** Move a flight forward by `dt` seconds. */
  _updateTravel(dt) {
    const camera = this.camera;
    const travel = this.travel;
    travel.progress = Math.min(1, travel.progress + dt / travel.duration);
    const eased = easeInOut(travel.progress);
    // Position: a straight line from `from` to `to`, slow at both ends (linear interpolation)
    camera.position.lerpVectors(travel.from, travel.to, eased);
    // Orientation: quaternion slerp. A quaternion stores a rotation as a point on a 4D sphere;
    // slerp walks along the arc between two of them, which turns the camera at an even rate
    // and by the shortest way. The turn runs a little ahead of the movement.
    const turned = easeInOut(Math.min(1, travel.progress * TURN_AHEAD));
    camera.quaternion.slerpQuaternions(travel.startRotation, travel.endRotation, turned);
    // Field of view: from where it was to the base value, plus a bump that is largest mid-flight (half a sine wave)
    this._setFov(travel.startFov + (this.baseFov - travel.startFov) * eased + travel.fovKick * Math.sin(Math.PI * travel.progress));
    if (travel.progress >= 1) this.cancelTravel();
  }

  /** Free flight: W A S D or the arrow keys to move, Q / E down and up, Shift to go faster. */
  _updateFly(dt) {
    const camera = this.camera;
    const keys = this.keys;
    const boost = keys.has('ShiftLeft') || keys.has('ShiftRight') ? FLY_BOOST : 1;
    const acceleration = FLY_ACCELERATION * boost;
    // the direction the keys ask for, as seen from the camera (-z is forwards)
    direction.set(0, 0, 0);
    if (keys.has('KeyW') || keys.has('ArrowUp')) direction.z -= 1;
    if (keys.has('KeyS') || keys.has('ArrowDown')) direction.z += 1;
    if (keys.has('KeyA') || keys.has('ArrowLeft')) direction.x -= 1;
    if (keys.has('KeyD') || keys.has('ArrowRight')) direction.x += 1;
    if (keys.has('KeyE') || keys.has('Space')) direction.y += 1;
    if (keys.has('KeyQ')) direction.y -= 1;
    if (direction.lengthSq() > 0) {
      direction.normalize().applyQuaternion(camera.quaternion);       // camera space -> world space
      this.velocity.addScaledVector(direction, acceleration * dt);
    }
    this.velocity.multiplyScalar(Math.exp(-dt * FLY_DRAG));           // drag: the speed dies away
    camera.position.addScaledVector(this.velocity, dt);
  }
}
