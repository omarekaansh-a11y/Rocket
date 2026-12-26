import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import {
  createRocketHullTextures,
  createCarbonFiberTexture,
  createEngineBellTextures,
  createGridFinTexture,
  createLandingPadTextures,
  createSmokePuffTexture,
  createSparkTexture,
} from './textures.js';
import {
  createExhaustPlumeMaterial,
  createVaporConeMaterial,
  createWingtipVortexMaterial,
  createRcsJetMaterial,
  createRayleighSkyMaterial,
  createCrepuscularRaysMaterial,
} from './shaders.js';
import { buildClipmapTerrain } from './terrain.js';
import { buildWfcInteriorCity } from './wfc_city.js';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const PAD_TOP_Y = 7.5;
const PAD_THICKNESS = 1.45;
const PAD_RADIUS = 14.5;
const WORLD_X_SCALE = 18.0;
const WORLD_Y_SCALE = 22.0;

// ---------------------------------------------------------------------------
// Sequential Training Runs Loader (window.TRAINING_RUNS -> runs.js -> synth)
// ---------------------------------------------------------------------------

function normalizeFrame(f) {
  if (Array.isArray(f)) {
    return {
      x: f[0] ?? 0,
      y: f[1] ?? 0,
      vx: f[2] ?? 0,
      vy: f[3] ?? 0,
      angle: f[4] ?? 0,
      omega: f[5] ?? 0,
      left_leg: f[6] ?? 0,
      right_leg: f[7] ?? 0,
      action: f[8] ?? 0,
      reward: f[9] ?? 0,
    };
  }
  return {
    x: f.x ?? 0,
    y: f.y ?? 0,
    vx: f.vx ?? 0,
    vy: f.vy ?? 0,
    angle: f.angle ?? 0,
    omega: f.omega ?? 0,
    left_leg: f.left_leg ?? 0,
    right_leg: f.right_leg ?? 0,
    action: f.action ?? 0,
    reward: f.reward ?? 0,
  };
}

function makeSyntheticLearningRun(runNum, totalRuns) {
  const progress = (runNum - 1) / Math.max(1, totalRuns - 1);
  const dt = 1 / 40;
  let x = (Math.sin(runNum * 1.7) * 0.32) * (1.0 - progress * 0.35);
  let y = 1.24;
  let vx = Math.cos(runNum * 2.3) * 0.08;
  let vy = -0.14;
  let angle = Math.sin(runNum * 3.1) * 0.14;
  let omega = (1.0 - progress) * Math.sin(runNum * 1.3) * 0.25;
  let ll = 0;
  let rl = 0;
  const frames = [];
  const maxSteps = progress < 0.25 ? 120 : 210;

  for (let t = 0; t < maxSteps; t++) {
    let action = 0;
    if (progress < 0.22) {
      // Early random tumbling runs
      const r = Math.sin(t * 1.7 + runNum * 0.9) * 0.5 + 0.5;
      action = r < 0.2 ? 1 : r < 0.4 ? 3 : r < 0.62 ? 2 : 0;
    } else {
      // Progressively tighter PPO-like control
      const kp = 0.6 + progress * 0.95;
      const desiredAngle = Math.max(-0.28, Math.min(0.28, -x * kp - vx * 0.6));
      const err = angle - desiredAngle;
      const targetVy = -Math.max(0.07, Math.min(0.5, y * (0.62 - progress * 0.14)));
      if (Math.abs(err) > 0.09 - progress * 0.06) action = err > 0 ? 1 : 3;
      else if (vy < targetVy - 0.02 || (y < 0.18 && vy < -0.16)) action = 2;
    }

    let ax = 0;
    let ay = -0.78;
    let alpha = 0;
    if (action === 2) {
      ax += -Math.sin(angle) * 1.72;
      ay += Math.cos(angle) * 1.72;
    } else if (action === 1) {
      ax += 0.30;
      alpha -= 2.1;
    } else if (action === 3) {
      ax -= 0.30;
      alpha += 2.1;
    }

    omega = omega * 0.94 + alpha * dt;
    angle += omega * dt;
    vx = vx * 0.992 + ax * dt;
    vy = vy * 0.992 + ay * dt;
    x += vx * dt;
    y += vy * dt;

    if (y <= 0) {
      y = 0;
      if (progress < 0.22) {
        ll = angle < 0 ? 1 : 0;
        rl = angle >= 0 ? 1 : 0;
        frames.push([x, 0, vx, vy, angle, omega, ll, rl, action, -100]);
        break;
      }
      ll = 1;
      rl = 1;
      frames.push([x, 0, 0, 0, angle * 0.2, 0, 1, 1, 0, 100]);
      for (let h = 0; h < 24; h++) {
        frames.push([x, 0, 0, 0, 0, 0, 1, 1, 0, 0]);
      }
      break;
    }
    frames.push([x, y, vx, vy, angle, omega, ll, rl, action, 0]);
  }

  return { run: runNum, frames, landed: progress >= 0.22 };
}

function loadTrainingSequence() {
  // 1. Prefer real sequential PPO training episodes from capture_training_runs.py
  if (window.TRAINING_RUNS && Array.isArray(window.TRAINING_RUNS.runs) && window.TRAINING_RUNS.runs.length > 0) {
    const data = window.TRAINING_RUNS;
    const total = data.total_runs || data.runs[data.runs.length - 1].run || data.runs.length;
    return { totalRuns: total, runs: data.runs };
  }

  // 2. Fallback to exported scenario runs (window.ROCKET_RUNS) arranged as sequential runs
  if (window.ROCKET_RUNS && typeof window.ROCKET_RUNS === 'object') {
    const src = window.ROCKET_RUNS.scenarios || window.ROCKET_RUNS;
    const order = [
      'random_crash',
      'time_penalty',
      'stage1_proximity',
      'stage2_upright',
      'hover_hack',
      'fixed_potential',
      'stage3_mistakes',
      'baseline_ppo',
      'baseline',
    ];
    const picked = [];
    let num = 1;
    for (const k of order) {
      const r = src[k];
      if (r && Array.isArray(r.frames) && r.frames.length > 0) {
        picked.push({ run: num++, frames: r.frames, landed: !!r.landed });
      }
    }
    if (picked.length > 0) {
      return { totalRuns: picked.length, runs: picked };
    }
  }

  // 3. Built-in procedural learning progression fallback
  const totalRuns = 120;
  const runs = [];
  for (let i = 1; i <= totalRuns; i++) {
    runs.push(makeSyntheticLearningRun(i, totalRuns));
  }
  return { totalRuns, runs };
}

// ---------------------------------------------------------------------------
// Scene Builders (Elevated Circular Pad & Detailed Industrial Rocket)
// ---------------------------------------------------------------------------

function buildElevatedCircularPad(scene, padTex) {
  const padGroup = new THREE.Group();

  const baseApron = new THREE.Mesh(
    new THREE.CylinderGeometry(20.5, 22.5, 0.7, 48),
    new THREE.MeshStandardMaterial({ color: '#2c3036', roughness: 0.9, metalness: 0.15 })
  );
  baseApron.position.y = 0.25;
  baseApron.receiveShadow = true;
  padGroup.add(baseApron);

  const deflector = new THREE.Mesh(
    new THREE.ConeGeometry(7.2, 3.8, 32),
    new THREE.MeshStandardMaterial({ color: '#22201f', roughness: 0.52, metalness: 0.78 })
  );
  deflector.position.y = 2.0;
  deflector.castShadow = true;
  deflector.receiveShadow = true;
  padGroup.add(deflector);

  const steelMat = new THREE.MeshStandardMaterial({ color: '#323842', roughness: 0.46, metalness: 0.84 });
  const concreteMat = new THREE.MeshStandardMaterial({ color: '#484d54', roughness: 0.88, metalness: 0.08 });
  const hazardMat = new THREE.MeshStandardMaterial({ color: '#d99924', roughness: 0.52, metalness: 0.25 });

  // Main elevated circular deck cylinder
  const deckBody = new THREE.Mesh(
    new THREE.CylinderGeometry(PAD_RADIUS, PAD_RADIUS - 0.55, PAD_THICKNESS, 64),
    steelMat
  );
  deckBody.position.y = PAD_TOP_Y - PAD_THICKNESS / 2;
  deckBody.castShadow = true;
  deckBody.receiveShadow = true;
  padGroup.add(deckBody);

  const rimRing = new THREE.Mesh(new THREE.TorusGeometry(PAD_RADIUS + 0.08, 0.28, 12, 64), steelMat);
  rimRing.rotation.x = Math.PI / 2;
  rimRing.position.y = PAD_TOP_Y - 0.12;
  padGroup.add(rimRing);

  const lowerRim = new THREE.Mesh(new THREE.TorusGeometry(PAD_RADIUS - 0.45, 0.22, 10, 64), hazardMat);
  lowerRim.rotation.x = Math.PI / 2;
  lowerRim.position.y = PAD_TOP_Y - PAD_THICKNESS + 0.1;
  padGroup.add(lowerRim);

  // Planar metallic reflection disc inset in the inner blast apron
  const deckReflector = new Reflector(new THREE.CircleGeometry(9.6, 48), {
    clipBias: 0.004,
    textureWidth: 512,
    textureHeight: 512,
    color: 0x626b75,
  });
  deckReflector.rotation.x = -Math.PI / 2;
  deckReflector.position.y = PAD_TOP_Y + 0.015;
  padGroup.add(deckReflector);

  // High-detail painted bullseye top deck overlay
  const topDeckMat = new THREE.MeshStandardMaterial({
    map: padTex.map,
    bumpMap: padTex.bumpMap,
    bumpScale: 0.14,
    roughnessMap: padTex.roughnessMap,
    roughness: 0.62,
    metalness: 0.44,
    transparent: true,
    opacity: 0.84,
  });
  const topDeck = new THREE.Mesh(new THREE.CircleGeometry(PAD_RADIUS - 0.05, 64), topDeckMat);
  topDeck.rotation.x = -Math.PI / 2;
  topDeck.position.y = PAD_TOP_Y + 0.032;
  topDeck.receiveShadow = true;
  padGroup.add(topDeck);

  // 8 angled steel truss support piers with concrete footings & cross-bracing
  const upAxis = new THREE.Vector3(0, 1, 0);
  const numPiers = 8;
  for (let i = 0; i < numPiers; i++) {
    const ang = (i / numPiers) * Math.PI * 2 + Math.PI / 8;
    const topX = Math.cos(ang) * (PAD_RADIUS - 2.6);
    const topZ = Math.sin(ang) * (PAD_RADIUS - 2.6);
    const botX = Math.cos(ang) * (PAD_RADIUS + 2.2);
    const botZ = Math.sin(ang) * (PAD_RADIUS + 2.2);

    const footing = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 2.05, 1.35, 8), concreteMat);
    footing.position.set(botX, 0.72, botZ);
    footing.castShadow = true;
    footing.receiveShadow = true;
    padGroup.add(footing);

    const pTop = new THREE.Vector3(topX, PAD_TOP_Y - PAD_THICKNESS + 0.15, topZ);
    const pBot = new THREE.Vector3(botX, 1.1, botZ);
    const dir = new THREE.Vector3().subVectors(pTop, pBot);
    const col = new THREE.Mesh(new THREE.CylinderGeometry(0.58, 0.72, dir.length(), 12), steelMat);
    col.position.copy(pBot).addScaledVector(dir, 0.5);
    col.quaternion.setFromUnitVectors(upAxis, dir.normalize());
    col.castShadow = true;
    col.receiveShadow = true;
    padGroup.add(col);

    const nextAng = ((i + 1) / numPiers) * Math.PI * 2 + Math.PI / 8;
    const midA = new THREE.Vector3(Math.cos(ang) * (PAD_RADIUS - 0.1), PAD_TOP_Y * 0.48, Math.sin(ang) * (PAD_RADIUS - 0.1));
    const midB = new THREE.Vector3(Math.cos(nextAng) * (PAD_RADIUS - 0.1), PAD_TOP_Y * 0.48, Math.sin(nextAng) * (PAD_RADIUS - 0.1));
    const sDir = new THREE.Vector3().subVectors(midB, midA);
    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, sDir.length(), 8), steelMat);
    strut.position.copy(midA).addScaledVector(sDir, 0.5);
    strut.quaternion.setFromUnitVectors(upAxis, sDir.normalize());
    padGroup.add(strut);

    const gA = new THREE.Vector3(Math.cos(ang) * 7.5, PAD_TOP_Y - PAD_THICKNESS, Math.sin(ang) * 7.5);
    const gB = new THREE.Vector3(botX, 1.35, botZ);
    const gDir = new THREE.Vector3().subVectors(gB, gA);
    const gusset = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, gDir.length(), 8), steelMat);
    gusset.position.copy(gA).addScaledVector(gDir, 0.5);
    gusset.quaternion.setFromUnitVectors(upAxis, gDir.normalize());
    padGroup.add(gusset);
  }

  // Perimeter service catwalk & railings
  const catwalk = new THREE.Mesh(new THREE.RingGeometry(PAD_RADIUS + 0.1, PAD_RADIUS + 1.15, 64), steelMat);
  catwalk.rotation.x = -Math.PI / 2;
  catwalk.position.y = PAD_TOP_Y - 0.58;
  padGroup.add(catwalk);

  const railRing = new THREE.Mesh(new THREE.TorusGeometry(PAD_RADIUS + 1.12, 0.055, 8, 64), hazardMat);
  railRing.rotation.x = Math.PI / 2;
  railRing.position.y = PAD_TOP_Y + 0.35;
  padGroup.add(railRing);

  const postGeo = new THREE.CylinderGeometry(0.05, 0.05, 0.98, 6);
  for (let i = 0; i < 32; i++) {
    const ang = (i / 32) * Math.PI * 2;
    const post = new THREE.Mesh(postGeo, steelMat);
    post.position.set(Math.cos(ang) * (PAD_RADIUS + 1.12), PAD_TOP_Y - 0.12, Math.sin(ang) * (PAD_RADIUS + 1.12));
    padGroup.add(post);
  }

  // 24 pulsing perimeter LED strobe beacons
  const beacons = [];
  const beaconGeo = new THREE.SphereGeometry(0.18, 8, 8);
  for (let i = 0; i < 24; i++) {
    const ang = (i / 24) * Math.PI * 2;
    const isAmber = i % 2 === 0;
    const b = new THREE.Mesh(beaconGeo, new THREE.MeshBasicMaterial({ color: isAmber ? '#ffaa38' : '#ff3f32' }));
    b.position.set(Math.cos(ang) * (PAD_RADIUS - 0.15), PAD_TOP_Y + 0.19, Math.sin(ang) * (PAD_RADIUS - 0.15));
    b.userData = { phase: i * 0.45, isAmber };
    padGroup.add(b);
    beacons.push(b);
  }

  // 4 Floodlight stanchion masts
  const floodPanelMat = new THREE.MeshBasicMaterial({ color: '#fff0d8' });
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2 + Math.PI / 4;
    const rx = Math.cos(ang) * (PAD_RADIUS + 0.9);
    const rz = Math.sin(ang) * (PAD_RADIUS + 0.9);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.16, 4.4, 8), steelMat);
    mast.position.set(rx, PAD_TOP_Y + 1.65, rz);
    mast.castShadow = true;
    padGroup.add(mast);

    const head = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.42, 0.35), steelMat);
    head.position.set(rx, PAD_TOP_Y + 3.8, rz);
    head.lookAt(0, PAD_TOP_Y + 2.5, 0);
    padGroup.add(head);

    const panel = new THREE.Mesh(new THREE.PlaneGeometry(0.98, 0.3), floodPanelMat);
    panel.position.set(0, 0, 0.19);
    head.add(panel);
  }

  scene.add(padGroup);
  return { padGroup, beacons };
}

function buildHeroRocket(scene, hullTex, carbonTex, bellTex, gridFinTex) {
  const rocketRoot = new THREE.Group();

  const hullMat = new THREE.MeshStandardMaterial({
    map: hullTex.map,
    bumpMap: hullTex.bumpMap,
    bumpScale: 0.12,
    roughnessMap: hullTex.roughnessMap,
    metalnessMap: hullTex.metalnessMap,
    roughness: 0.38,
    metalness: 0.90,
  });

  const carbonMat = new THREE.MeshStandardMaterial({
    map: carbonTex.map,
    bumpMap: carbonTex.bumpMap,
    bumpScale: 0.08,
    roughness: 0.46,
    metalness: 0.35,
  });

  const darkAlloyMat = new THREE.MeshStandardMaterial({ color: '#252930', roughness: 0.44, metalness: 0.85 });
  const chromeMat = new THREE.MeshStandardMaterial({ color: '#dce4ec', roughness: 0.12, metalness: 0.98 });

  // Main fuselage stage
  const mainBody = new THREE.Mesh(new THREE.CylinderGeometry(1.52, 1.52, 10.4, 36), hullMat);
  mainBody.position.y = 8.2;
  mainBody.castShadow = true;
  mainBody.receiveShadow = true;
  rocketRoot.add(mainBody);

  // Aft thrust structure skirt
  const aftSkirt = new THREE.Mesh(new THREE.CylinderGeometry(1.54, 1.62, 1.45, 36), darkAlloyMat);
  aftSkirt.position.y = 2.65;
  aftSkirt.castShadow = true;
  rocketRoot.add(aftSkirt);

  // Bolted flange rings
  for (const fy of [3.35, 5.9, 8.6, 11.4, 13.4]) {
    const flange = new THREE.Mesh(new THREE.TorusGeometry(1.545, 0.055, 8, 36), darkAlloyMat);
    flange.rotation.x = Math.PI / 2;
    flange.position.y = fy;
    rocketRoot.add(flange);

    for (let b = 0; b < 16; b++) {
      const a = (b / 16) * Math.PI * 2;
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.12, 6), chromeMat);
      bolt.position.set(Math.cos(a) * 1.58, fy, Math.sin(a) * 1.58);
      bolt.quaternion.setFromEuler(new THREE.Euler(0, -a, Math.PI / 2));
      rocketRoot.add(bolt);
    }
  }

  // Carbon-fiber interstage
  const interstage = new THREE.Mesh(new THREE.CylinderGeometry(1.535, 1.535, 2.05, 36), carbonMat);
  interstage.position.y = 14.42;
  interstage.castShadow = true;
  rocketRoot.add(interstage);

  // Ogive nose fairing
  const nosePts = [
    new THREE.Vector2(1.52, 0.0),
    new THREE.Vector2(1.50, 0.65),
    new THREE.Vector2(1.36, 1.35),
    new THREE.Vector2(1.06, 2.05),
    new THREE.Vector2(0.62, 2.62),
    new THREE.Vector2(0.18, 2.95),
    new THREE.Vector2(0.0, 3.05),
  ];
  const noseMesh = new THREE.Mesh(new THREE.LatheGeometry(nosePts, 32), hullMat);
  noseMesh.position.y = 15.42;
  noseMesh.castShadow = true;
  rocketRoot.add(noseMesh);

  // Mast & strobe beacon
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.05, 1.4, 8), darkAlloyMat);
  mast.position.y = 19.05;
  rocketRoot.add(mast);

  const noseBeacon = new THREE.Mesh(new THREE.SphereGeometry(0.11, 8, 8), new THREE.MeshBasicMaterial({ color: '#ff4232' }));
  noseBeacon.position.y = 19.78;
  rocketRoot.add(noseBeacon);

  // External avionics cable raceways & COPV pipes
  for (const side of [-1, 1]) {
    const raceway = new THREE.Mesh(new THREE.BoxGeometry(0.24, 9.6, 0.22), darkAlloyMat);
    raceway.position.set(0, 8.3, side * 1.56);
    raceway.castShadow = true;
    rocketRoot.add(raceway);

    const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, 7.6, 10), chromeMat);
    pipe.position.set(side * 1.57, 7.2, 0.22);
    rocketRoot.add(pipe);
  }

  // 4 Hinged Waffle Grid Fins + Wingtip Vortex Ribbons
  const gridFins = [];
  const vortexMat = createWingtipVortexMaterial(THREE);
  const finMat = new THREE.MeshStandardMaterial({
    map: gridFinTex.map,
    bumpMap: gridFinTex.bumpMap,
    bumpScale: 0.14,
    alphaTest: 0.3,
    roughness: 0.45,
    metalness: 0.88,
    side: THREE.DoubleSide,
  });

  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2 + Math.PI / 4;
    const pivot = new THREE.Group();
    pivot.position.set(Math.cos(ang) * 1.56, 13.75, Math.sin(ang) * 1.56);
    pivot.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -ang);

    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.56, 0.36), darkAlloyMat);
    housing.position.x = 0.08;
    pivot.add(housing);

    const finArtic = new THREE.Group();
    pivot.add(finArtic);

    const fin = new THREE.Mesh(new THREE.PlaneGeometry(1.52, 1.12), finMat);
    fin.rotation.x = Math.PI / 2;
    fin.position.set(0.95, 0.06, 0);
    finArtic.add(fin);

    const finLower = fin.clone();
    finLower.position.y = -0.06;
    finArtic.add(finLower);

    const outerBar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.18, 1.16), darkAlloyMat);
    outerBar.position.set(1.71, 0, 0);
    finArtic.add(outerBar);
    const sideBarA = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.18, 0.08), darkAlloyMat);
    sideBarA.position.set(0.95, 0, 0.56);
    finArtic.add(sideBarA);
    const sideBarB = sideBarA.clone();
    sideBarB.position.z = -0.56;
    finArtic.add(sideBarB);

    // Helical wingtip vortex condensation ribbon trailing upward/aft of each grid fin tip
    const vGeo = new THREE.PlaneGeometry(0.75, 7.6, 1, 16);
    vGeo.translate(0, 3.8, 0);
    const vRibbon = new THREE.Mesh(vGeo, vortexMat);
    vRibbon.position.set(1.72, 0.08, 0);
    finArtic.add(vRibbon);

    const vRibbonCross = vRibbon.clone();
    vRibbonCross.rotation.y = Math.PI / 2;
    finArtic.add(vRibbonCross);

    rocketRoot.add(pivot);
    gridFins.push(finArtic);
  }

  // 4 Articulated Hydraulic Landing Legs
  const landingLegs = [];
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2;
    const mount = new THREE.Group();
    mount.position.set(Math.cos(ang) * 1.56, 2.55, Math.sin(ang) * 1.56);
    mount.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -ang);

    const legPivot = new THREE.Group();
    mount.add(legPivot);

    const mainStrut = new THREE.Mesh(new THREE.BoxGeometry(0.26, 3.85, 0.52), carbonMat);
    mainStrut.position.set(0.45, -1.72, 0);
    mainStrut.rotation.z = 0.24;
    mainStrut.castShadow = true;
    legPivot.add(mainStrut);

    const piston = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.085, 3.25, 10), chromeMat);
    piston.position.set(0.22, -0.55, 0);
    piston.rotation.z = 0.48;
    legPivot.add(piston);

    const footpad = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.48, 0.16, 12), darkAlloyMat);
    footpad.position.set(0.94, -3.58, 0);
    footpad.rotation.z = 0.24;
    footpad.castShadow = true;
    legPivot.add(footpad);

    rocketRoot.add(mount);
    landingLegs.push(legPivot);
  }

  // Gimbaled Main Engine Bell + Shock-Diamond Volumetric Plume
  const gimbalPivot = new THREE.Group();
  gimbalPivot.position.y = 2.45;
  rocketRoot.add(gimbalPivot);

  const bellPts = [
    new THREE.Vector2(0.32, 0.2),
    new THREE.Vector2(0.26, -0.05),
    new THREE.Vector2(0.48, -0.45),
    new THREE.Vector2(0.72, -0.95),
    new THREE.Vector2(0.90, -1.42),
    new THREE.Vector2(0.98, -1.78),
  ];
  const bellMat = new THREE.MeshStandardMaterial({
    map: bellTex.map,
    bumpMap: bellTex.bumpMap,
    bumpScale: 0.16,
    roughness: 0.36,
    metalness: 0.9,
    side: THREE.DoubleSide,
  });
  const engineBell = new THREE.Mesh(new THREE.LatheGeometry(bellPts, 32), bellMat);
  engineBell.castShadow = true;
  gimbalPivot.add(engineBell);

  const turboPipe = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.16, 1.35, 12), darkAlloyMat);
  turboPipe.position.set(0.74, -0.65, 0.42);
  turboPipe.rotation.z = -0.18;
  gimbalPivot.add(turboPipe);

  const throatMat = new THREE.MeshBasicMaterial({ color: '#ffae52', transparent: true, opacity: 0.0 });
  const throatDisk = new THREE.Mesh(new THREE.CircleGeometry(0.78, 24), throatMat);
  throatDisk.rotation.x = Math.PI / 2;
  throatDisk.position.y = -1.48;
  gimbalPivot.add(throatDisk);

  const plumeHeight = 11.5;
  const plumeGeo = new THREE.CylinderGeometry(0.72, 2.55, plumeHeight, 32, 24, true);
  plumeGeo.translate(0, -plumeHeight / 2 - 1.68, 0);
  const plumeMat = createExhaustPlumeMaterial(THREE);
  const plumeMesh = new THREE.Mesh(plumeGeo, plumeMat);
  gimbalPivot.add(plumeMesh);

  // Prandtl-Glauert condensation vapor shock cone
  const vaporGeo = new THREE.ConeGeometry(4.2, 7.6, 32, 8, true);
  vaporGeo.translate(0, -4.0, 0);
  const vaporMat = createVaporConeMaterial(THREE);
  const vaporMesh = new THREE.Mesh(vaporGeo, vaporMat);
  vaporMesh.position.y = 6.3;
  rocketRoot.add(vaporMesh);

  // RCS cold-gas nitrogen side thruster pods
  const rcsLeftMat = createRcsJetMaterial(THREE);
  const rcsRightMat = createRcsJetMaterial(THREE);
  const buildRcsPod = (side, mat) => {
    const pod = new THREE.Group();
    pod.position.set(side * 1.56, 12.6, 0);
    pod.add(new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.45, 0.34), darkAlloyMat));
    const jetGeo = new THREE.PlaneGeometry(0.95, 4.2);
    jetGeo.translate(0, 2.1, 0);
    const jetA = new THREE.Mesh(jetGeo, mat);
    jetA.rotation.z = side > 0 ? -Math.PI / 2 : Math.PI / 2;
    pod.add(jetA);
    const jetB = jetA.clone();
    jetB.rotation.x = Math.PI / 2;
    pod.add(jetB);
    rocketRoot.add(pod);
  };
  buildRcsPod(-1, rcsLeftMat);
  buildRcsPod(1, rcsRightMat);

  const engineLight = new THREE.PointLight('#ff8d38', 0, 62, 1.5);
  engineLight.position.set(0, -2.6, 0);
  gimbalPivot.add(engineLight);

  scene.add(rocketRoot);
  return {
    rocketRoot,
    gimbalPivot,
    plumeMesh,
    plumeMat,
    vaporMesh,
    vaporMat,
    vortexMat,
    throatMat,
    engineLight,
    rcsLeftMat,
    rcsRightMat,
    landingLegs,
    gridFins,
    noseBeacon,
  };
}

// ---------------------------------------------------------------------------
// Multi-Layer Particle Engine (Ground-Effect Smoke, Fire Billows, Sparks, RCS)
// ---------------------------------------------------------------------------

class RocketParticleSystem {
  constructor(scene, smokeTex, sparkTex) {
    this.smokePool = this._createPool(scene, 360, smokeTex, THREE.NormalBlending, 0.65);
    this.firePool = this._createPool(scene, 140, smokeTex, THREE.AdditiveBlending, 0.9);
    this.rcsPool = this._createPool(scene, 90, smokeTex, THREE.NormalBlending, 0.55);
    this.sparks = this._createSparks(scene, 240, sparkTex);
    this.smokeIdx = 0;
    this.fireIdx = 0;
    this.rcsIdx = 0;
    this.sparkIdx = 0;
  }

  _createPool(scene, count, texture, blending, baseOpacity) {
    const group = new THREE.Group();
    const items = [];
    for (let i = 0; i < count; i++) {
      const mat = new THREE.SpriteMaterial({
        map: texture,
        color: '#ffffff',
        transparent: true,
        opacity: 0,
        depthWrite: false,
        blending,
      });
      const sprite = new THREE.Sprite(mat);
      sprite.visible = false;
      group.add(sprite);
      items.push({
        sprite,
        mat,
        life: 0,
        maxLife: 1,
        vel: new THREE.Vector3(),
        growRate: 1,
        baseSize: 1,
        baseOpacity,
      });
    }
    scene.add(group);
    return items;
  }

  _createSparks(scene, count, sparkTex) {
    const positions = new Float32Array(count * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      map: sparkTex,
      size: 0.72,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      color: '#ffbe66',
    });
    const points = new THREE.Points(geo, mat);
    points.frustumCulled = false;
    scene.add(points);

    const data = [];
    for (let i = 0; i < count; i++) {
      data.push({ life: 0, maxLife: 0.6, pos: new THREE.Vector3(0, -100, 0), vel: new THREE.Vector3() });
      positions[i * 3 + 1] = -100;
    }
    return { points, geo, positions, data, count };
  }

  emitEngine(nozzleWorldPos, thrustDir, throttle, dt, heightAbovePad) {
    if (throttle <= 0.05) return;
    const impingement = Math.max(0, 1.0 - heightAbovePad / 18.0);

    const fireSpawns = Math.max(1, Math.floor((3 + impingement * 3) * throttle * (dt * 60)));
    for (let i = 0; i < fireSpawns; i++) {
      const p = this.firePool[this.fireIdx % this.firePool.length];
      this.fireIdx++;
      p.life = 0;
      p.maxLife = 0.28 + Math.random() * 0.28;
      p.sprite.visible = true;
      p.sprite.position.copy(nozzleWorldPos).add(
        new THREE.Vector3((Math.random() - 0.5) * 0.8, -0.2, (Math.random() - 0.5) * 0.8)
      );
      p.vel.copy(thrustDir).multiplyScalar(13 + Math.random() * 9);
      p.vel.x += (Math.random() - 0.5) * 3.5;
      p.vel.z += (Math.random() - 0.5) * 3.5;
      p.baseSize = 2.0 + Math.random() * 1.4;
      p.growRate = 6.5;
      p.mat.color.setHex(Math.random() > 0.35 ? 0xff9a3c : 0xffe49e);
    }

    const smokeSpawns = Math.max(1, Math.floor((4 + impingement * 6) * throttle * (dt * 60)));
    for (let i = 0; i < smokeSpawns; i++) {
      const p = this.smokePool[this.smokeIdx % this.smokePool.length];
      this.smokeIdx++;
      p.life = 0;
      p.maxLife = 1.65 + Math.random() * 1.85;
      p.sprite.visible = true;

      if (impingement > 0.15 && Math.random() < 0.72) {
        const ang = Math.random() * Math.PI * 2;
        const r = 0.8 + Math.random() * 2.2;
        p.sprite.position.set(nozzleWorldPos.x + Math.cos(ang) * r, PAD_TOP_Y + 0.35 + Math.random() * 0.5, nozzleWorldPos.z + Math.sin(ang) * r);
        const radSpeed = (7.5 + Math.random() * 9.5) * (0.65 + impingement * 0.65);
        p.vel.set(Math.cos(ang) * radSpeed, 0.8 + Math.random() * 2.2, Math.sin(ang) * radSpeed);
      } else {
        p.sprite.position.copy(nozzleWorldPos).add(
          new THREE.Vector3((Math.random() - 0.5) * 1.2, -1.6 - Math.random() * 2.2, (Math.random() - 0.5) * 1.2)
        );
        p.vel.copy(thrustDir).multiplyScalar(7.5 + Math.random() * 4.5);
        p.vel.x += (Math.random() - 0.5) * 4.2;
        p.vel.z += (Math.random() - 0.5) * 4.2;
      }

      p.baseSize = 2.6 + Math.random() * 1.8;
      p.growRate = 5.4 + Math.random() * 3.2;
      p.mat.color.set(Math.random() < impingement * 0.65 ? '#c8a58a' : '#b8c0c8');
    }

    const sparkSpawns = Math.max(1, Math.floor((4 + impingement * 6) * throttle * (dt * 60)));
    for (let i = 0; i < sparkSpawns; i++) {
      const s = this.sparks.data[this.sparkIdx % this.sparks.count];
      this.sparkIdx++;
      s.life = 0;
      s.maxLife = 0.45 + Math.random() * 0.65;
      s.pos.copy(nozzleWorldPos).add(new THREE.Vector3((Math.random() - 0.5) * 0.6, -0.5, (Math.random() - 0.5) * 0.6));
      s.vel.copy(thrustDir).multiplyScalar(16 + Math.random() * 12);
      s.vel.x += (Math.random() - 0.5) * 6;
      s.vel.z += (Math.random() - 0.5) * 6;
    }
  }

  emitRcs(worldPos, dir, dt) {
    const spawns = Math.max(1, Math.floor(3 * (dt * 60)));
    for (let i = 0; i < spawns; i++) {
      const p = this.rcsPool[this.rcsIdx % this.rcsPool.length];
      this.rcsIdx++;
      p.life = 0;
      p.maxLife = 0.45 + Math.random() * 0.35;
      p.sprite.visible = true;
      p.sprite.position.copy(worldPos);
      p.vel.copy(dir).multiplyScalar(11 + Math.random() * 5);
      p.vel.x += (Math.random() - 0.5) * 1.8;
      p.vel.y += (Math.random() - 0.5) * 1.8;
      p.baseSize = 0.9 + Math.random() * 0.5;
      p.growRate = 3.8;
      p.mat.color.set('#e8f4ff');
    }
  }

  update(dt) {
    const updatePool = (pool, isSmoke) => {
      for (const p of pool) {
        if (p.life >= p.maxLife) {
          p.sprite.visible = false;
          continue;
        }
        p.life += dt;
        const u = p.life / p.maxLife;
        if (u >= 1) {
          p.sprite.visible = false;
          continue;
        }

        p.sprite.position.addScaledVector(p.vel, dt);

        if (isSmoke) {
          const pos = p.sprite.position;
          const distXZ = Math.hypot(pos.x, pos.z);
          if (pos.y < PAD_TOP_Y + 1.2 && distXZ < PAD_RADIUS + 1.2) {
            pos.y = Math.max(PAD_TOP_Y + 0.35, pos.y);
            if (p.vel.y < 0) {
              const push = Math.abs(p.vel.y) * 0.85;
              const inv = distXZ > 0.05 ? 1 / distXZ : 0;
              p.vel.x += pos.x * inv * push;
              p.vel.z += pos.z * inv * push;
              p.vel.y = 0.8 + Math.random() * 0.9;
            }
          }
          if (distXZ > PAD_RADIUS - 0.8) p.vel.y += 2.6 * dt;
          p.vel.multiplyScalar(0.965);
        } else {
          p.vel.multiplyScalar(0.94);
        }

        const sz = p.baseSize + p.growRate * u * (isSmoke ? 1.8 : 0.7);
        p.sprite.scale.set(sz, sz, 1);
        p.mat.opacity = Math.max(0, Math.sin(u * Math.PI) * (1 - u * 0.45) * p.baseOpacity);
      }
    };

    updatePool(this.smokePool, true);
    updatePool(this.firePool, false);
    updatePool(this.rcsPool, false);

    const posArr = this.sparks.positions;
    for (let i = 0; i < this.sparks.count; i++) {
      const s = this.sparks.data[i];
      if (s.life >= s.maxLife) {
        posArr[i * 3 + 1] = -100;
        continue;
      }
      s.life += dt;
      s.vel.y -= 18 * dt;
      s.pos.addScaledVector(s.vel, dt);

      if (s.pos.y < PAD_TOP_Y + 0.12 && Math.hypot(s.pos.x, s.pos.z) < PAD_RADIUS + 0.5) {
        s.pos.y = PAD_TOP_Y + 0.12;
        s.vel.y = Math.abs(s.vel.y) * 0.35 + 1.5;
        s.vel.x *= 1.35;
        s.vel.z *= 1.35;
      }
      posArr[i * 3] = s.pos.x;
      posArr[i * 3 + 1] = s.pos.y;
      posArr[i * 3 + 2] = s.pos.z;
    }
    this.sparks.geo.attributes.position.needsUpdate = true;
  }

  clear() {
    for (const pool of [this.smokePool, this.firePool, this.rcsPool]) {
      for (const p of pool) {
        p.life = p.maxLife;
        p.sprite.visible = false;
      }
    }
    for (const s of this.sparks.data) s.life = s.maxLife;
  }
}

// ---------------------------------------------------------------------------
// Main Application (Locked Hero Pad Camera + Sequential Run Playback)
// ---------------------------------------------------------------------------

function initApp() {
  const viewport = document.getElementById('viewport');
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  viewport.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2('#28252b', 0.0036);

  // Hero Pad Camera with smooth drag (angle/elevation) and scroll/pinch zoom
  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.3, 950);
  const heroBasePos = new THREE.Vector3(21.5, 16.0, 33.5);
  camera.position.copy(heroBasePos);
  const heroTarget = new THREE.Vector3(0, PAD_TOP_Y + 5.8, 0);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(heroTarget);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.enableZoom = true;
  controls.minDistance = 12;
  controls.maxDistance = 135;
  controls.minPolarAngle = 0.12;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.rotateSpeed = 0.65;
  controls.zoomSpeed = 0.85;
  controls.update();
  renderer.domElement.style.cursor = 'grab';
  renderer.domElement.addEventListener('pointerdown', () => {
    renderer.domElement.style.cursor = 'grabbing';
  });
  window.addEventListener('pointerup', () => {
    renderer.domElement.style.cursor = 'grab';
  });

  // Lighting: golden-hour rim sun behind rocket + sky hemisphere + subtle cool fill
  const sunDir = new THREE.Vector3(-0.62, 0.24, -0.75).normalize();
  const sunLight = new THREE.DirectionalLight('#ffbe82', 2.95);
  sunLight.position.copy(sunDir).multiplyScalar(95);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 20;
  sunLight.shadow.camera.far = 220;
  const sc = 42;
  sunLight.shadow.camera.left = -sc;
  sunLight.shadow.camera.right = sc;
  sunLight.shadow.camera.top = sc;
  sunLight.shadow.camera.bottom = -sc;
  sunLight.shadow.bias = -0.0005;
  scene.add(sunLight);

  scene.add(new THREE.HemisphereLight('#8cb8e8', '#443228', 0.92));

  const fillLight = new THREE.DirectionalLight('#7ba4d6', 0.85);
  fillLight.position.set(38, 24, 42);
  scene.add(fillLight);

  // Physical Rayleigh + Mie Scattering Sky Dome + Volumetric Clouds
  const skyMat = createRayleighSkyMaterial(THREE, sunDir);
  const skyMesh = new THREE.Mesh(new THREE.SphereGeometry(540, 40, 24), skyMat);
  scene.add(skyMesh);

  // Volumetric Crepuscular Rays radiating from the low sun behind the rocket & smoke
  const crepuscularGroup = new THREE.Group();
  crepuscularGroup.position.copy(sunDir).multiplyScalar(225);
  const rayMat = createCrepuscularRaysMaterial(THREE);
  for (let i = 0; i < 3; i++) {
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(195 + i * 35, 195 + i * 35), rayMat);
    plane.rotation.z = i * 0.72;
    plane.position.z = -i * 2.5;
    crepuscularGroup.add(plane);
  }
  scene.add(crepuscularGroup);

  // Image-Based Lighting (IBL): PMREM environment generated directly from Rayleigh sky dome
  try {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    envScene.add(new THREE.Mesh(new THREE.SphereGeometry(60, 24, 16), createRayleighSkyMaterial(THREE, sunDir)));
    scene.environment = pmrem.fromScene(envScene, 0.04).texture;
    pmrem.dispose();
  } catch (err) {
    console.warn('IBL PMREM skipped:', err);
  }

  // Procedural PBR textures
  const hullTex = createRocketHullTextures(THREE);
  const carbonTex = createCarbonFiberTexture(THREE);
  const bellTex = createEngineBellTextures(THREE);
  const gridFinTex = createGridFinTexture(THREE);
  const padTex = createLandingPadTextures(THREE);
  const smokeTex = createSmokePuffTexture(THREE);
  const sparkTex = createSparkTexture(THREE);

  // Terrain (Hydraulic Erosion + Geometry Clipmaps + Texture Splatting)
  const terrain = buildClipmapTerrain(THREE, scene, sunDir);

  // Distant Launch Complex / Skyline (Wave Function Collapse + GLSL Interior Mapping)
  buildWfcInteriorCity(THREE, scene, sunDir);

  // Hero Elevated Circular Landing Platform & Detailed Industrial Rocket
  const pad = buildElevatedCircularPad(scene, padTex);
  const rocket = buildHeroRocket(scene, hullTex, carbonTex, bellTex, gridFinTex);
  const particles = new RocketParticleSystem(scene, smokeTex, sparkTex);

  // Load sequential PPO training runs
  const { totalRuns, runs } = loadTrainingSequence();
  const runNumberEl = document.getElementById('runNumber');
  const runTotalEl = document.getElementById('runTotal');
  const jumpForm = document.getElementById('jumpForm');
  const jumpInput = document.getElementById('jumpInput');
  const obsEls = Array.from({ length: 8 }, (_, i) => document.getElementById(`obs${i}`));

  const padDigits = Math.max(3, String(totalRuns).length);
  runTotalEl.textContent = `OF ${String(totalRuns).padStart(padDigits, '0')}`;
  jumpInput.max = String(totalRuns);

  let runIdx = 0;
  let frameFloat = 0;
  let smoothedThrottle = 0;
  let smoothedLeft = 0;
  let smoothedRight = 0;
  let legDeploy = 0.2;

  function setRunIndex(idx) {
    runIdx = ((idx % runs.length) + runs.length) % runs.length;
    frameFloat = 0;
    particles.clear();
    const displayNum = runs[runIdx].run ?? (runIdx + 1);
    runNumberEl.textContent = String(displayNum).padStart(padDigits, '0');
  }

  // Jump-to-Run-X input handler (finds exact run or closest sampled episode)
  jumpForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const targetNum = parseInt(jumpInput.value, 10);
    if (!Number.isFinite(targetNum) || targetNum < 1) return;
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < runs.length; i++) {
      const rNum = runs[i].run ?? (i + 1);
      const diff = Math.abs(rNum - targetNum);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    setRunIndex(bestIdx);
    jumpInput.value = '';
    jumpInput.blur();
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  setRunIndex(0);

  // Reusable math objects for strict Quaternion orientation (zero gimbal lock)
  const clock = new THREE.Clock();
  const zAxis = new THREE.Vector3(0, 0, 1);
  const xAxis = new THREE.Vector3(1, 0, 0);
  const qTarget = new THREE.Quaternion();
  const qMicro = new THREE.Quaternion();
  const qGimbal = new THREE.Quaternion();
  const qLeg = new THREE.Quaternion();
  const qFin = new THREE.Quaternion();
  const qWorldBell = new THREE.Quaternion();
  const tmpVec = new THREE.Vector3();
  const tmpDir = new THREE.Vector3();
  const tmpTarget = new THREE.Vector3();
  const tmpCamPos = new THREE.Vector3();

  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, clock.getDelta());
    const elapsed = clock.elapsedTime;

    const currentRun = runs[runIdx];
    const frames = currentRun.frames;

    frameFloat += dt * 32;
    if (frameFloat >= frames.length - 1) {
      setRunIndex(runIdx + 1);
    }
    const fIdx = Math.min(frames.length - 1, Math.max(0, Math.floor(frameFloat)));
    const frame = normalizeFrame(frames[fIdx]);

    // Map LunarLander coordinates onto elevated circular pad
    const wx = frame.x * WORLD_X_SCALE;
    const wy = PAD_TOP_Y + Math.max(0, frame.y) * WORLD_Y_SCALE;
    rocket.rocketRoot.position.set(wx, wy, 0);

    // Strict Quaternion orientation (Z-axis tilt + subtle aerodynamic pitch micro-buffet)
    qTarget.setFromAxisAngle(zAxis, frame.angle);
    qMicro.setFromAxisAngle(xAxis, Math.sin(elapsed * 2.1) * 0.014 * Math.min(1, Math.abs(frame.vy)));
    qTarget.multiply(qMicro);
    rocket.rocketRoot.quaternion.slerp(qTarget, 0.35);

    // Landing leg deployment via Quaternion slerp
    const wantDeploy = (frame.left_leg > 0 || frame.right_leg > 0 || frame.y < 0.72) ? 1.0 : 0.08;
    legDeploy += (wantDeploy - legDeploy) * Math.min(1, dt * 4.5);
    qLeg.setFromAxisAngle(zAxis, THREE.MathUtils.lerp(-0.92, 0.24, legDeploy));
    for (const pivot of rocket.landingLegs) {
      pivot.quaternion.slerp(qLeg, 0.35);
    }

    // Grid fin deflection via Quaternion slerp
    qFin.setFromAxisAngle(zAxis, THREE.MathUtils.clamp(frame.omega * 0.35 + frame.vx * 0.12, -0.35, 0.35));
    for (const finArtic of rocket.gridFins) {
      finArtic.quaternion.slerp(qFin, 0.25);
    }

    // Engine throttle & RCS smoothing
    const targetThrottle = frame.action === 2 ? 1.0 : (frame.y > 0.02 && (frame.action === 1 || frame.action === 3) ? 0.14 : 0.0);
    smoothedThrottle += (targetThrottle - smoothedThrottle) * Math.min(1, dt * 16);
    smoothedLeft += ((frame.action === 1 ? 1.0 : 0.0) - smoothedLeft) * Math.min(1, dt * 20);
    smoothedRight += ((frame.action === 3 ? 1.0 : 0.0) - smoothedRight) * Math.min(1, dt * 20);

    // Gimbaled engine bell via Quaternion slerp
    const gimbalAng = (frame.action === 1 ? 0.14 : frame.action === 3 ? -0.14 : 0) + THREE.MathUtils.clamp(frame.omega * 0.08, -0.12, 0.12);
    qGimbal.setFromAxisAngle(zAxis, gimbalAng);
    rocket.gimbalPivot.quaternion.slerp(qGimbal, 0.25);

    // Update shaders: Mach shock diamonds, Prandtl-Glauert vapor cone, Wingtip vortices, RCS
    rocket.plumeMat.uniforms.uTime.value = elapsed;
    rocket.plumeMat.uniforms.uThrottle.value = smoothedThrottle;
    rocket.plumeMesh.visible = smoothedThrottle > 0.02;

    const speedMag = Math.hypot(frame.vx, frame.vy);
    const vaporStrength = Math.min(1.0, smoothedThrottle * 0.85 + speedMag * 0.58);
    rocket.vaporMat.uniforms.uTime.value = elapsed;
    rocket.vaporMat.uniforms.uIntensity.value = vaporStrength;
    rocket.vaporMesh.visible = vaporStrength > 0.02;

    const vortexStrength = Math.min(1.0, speedMag * 0.95 + Math.abs(frame.omega) * 0.45);
    rocket.vortexMat.uniforms.uTime.value = elapsed;
    rocket.vortexMat.uniforms.uStrength.value = vortexStrength;

    rocket.throatMat.opacity = smoothedThrottle * 0.96;
    const flicker = 0.88 + 0.16 * Math.sin(elapsed * 53) * Math.cos(elapsed * 29);
    rocket.engineLight.intensity = smoothedThrottle * 52.0 * flicker;

    rocket.rcsLeftMat.uniforms.uTime.value = elapsed;
    rocket.rcsLeftMat.uniforms.uStrength.value = smoothedLeft;
    rocket.rcsRightMat.uniforms.uTime.value = elapsed;
    rocket.rcsRightMat.uniforms.uStrength.value = smoothedRight;

    // Emit GPU particles (smoke wash, fire billows, sparks, RCS cold gas)
    rocket.gimbalPivot.getWorldPosition(tmpVec);
    rocket.gimbalPivot.getWorldQuaternion(qWorldBell);
    tmpDir.set(0, -1, 0).applyQuaternion(qWorldBell).normalize();
    tmpVec.addScaledVector(tmpDir, 1.75);
    particles.emitEngine(tmpVec, tmpDir, smoothedThrottle, dt, Math.max(0, wy - PAD_TOP_Y));

    if (smoothedLeft > 0.3) {
      const rcsPos = new THREE.Vector3(-1.65, 12.6, 0).applyMatrix4(rocket.rocketRoot.matrixWorld);
      const rcsDir = new THREE.Vector3(-1, 0, 0).applyQuaternion(rocket.rocketRoot.quaternion).normalize();
      particles.emitRcs(rcsPos, rcsDir, dt);
    }
    if (smoothedRight > 0.3) {
      const rcsPos = new THREE.Vector3(1.65, 12.6, 0).applyMatrix4(rocket.rocketRoot.matrixWorld);
      const rcsDir = new THREE.Vector3(1, 0, 0).applyQuaternion(rocket.rocketRoot.quaternion).normalize();
      particles.emitRcs(rcsPos, rcsDir, dt);
    }
    particles.update(dt);

    // Update Rayleigh sky, crepuscular rays, and terrain engine bounce
    skyMat.uniforms.uTime.value = elapsed;
    skyMat.uniforms.uEngineGlow.value = smoothedThrottle;
    rayMat.uniforms.uTime.value = elapsed;
    crepuscularGroup.lookAt(camera.position);
    terrain.material.uniforms.uEngineGlow.value = smoothedThrottle;
    terrain.material.uniforms.uEnginePos.value.copy(tmpVec);

    // Pulse pad perimeter beacons & nose strobe
    for (const b of pad.beacons) {
      const on = Math.sin(elapsed * 4.2 + b.userData.phase) > -0.25;
      b.material.color.setHex(
        b.userData.isAmber ? (on ? 0xffb347 : 0x5c3610) : (on ? 0xff4538 : 0x4f1210)
      );
    }
    rocket.noseBeacon.material.color.setHex(Math.sin(elapsed * 6.5) > 0.2 ? 0xff3b30 : 0x4d1010);

    // Smoothly track rocket target while preserving user's drag angle and zoom distance
    tmpTarget.set(wx * 0.28, Math.max(PAD_TOP_Y + 5.2, PAD_TOP_Y + 5.2 + Math.max(0, frame.y) * 5.2), 0);
    controls.target.lerp(tmpTarget, 0.06);
    controls.update();

    // Update ONLY the 8 Observations live readout
    obsEls[0].textContent = frame.x.toFixed(3);
    obsEls[1].textContent = frame.y.toFixed(3);
    obsEls[2].textContent = frame.vx.toFixed(3);
    obsEls[3].textContent = frame.vy.toFixed(3);
    obsEls[4].textContent = frame.angle.toFixed(3);
    obsEls[5].textContent = frame.omega.toFixed(3);
    obsEls[6].textContent = String(Math.round(frame.left_leg));
    obsEls[7].textContent = String(Math.round(frame.right_leg));

    renderer.render(scene, camera);
  }

  animate();
}

initApp();
