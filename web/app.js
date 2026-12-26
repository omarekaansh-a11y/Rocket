import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import {
  createRocketHullTextures,
  createCarbonFiberTexture,
  createEngineBellTextures,
  createGridFinTexture,
  createLandingPadTextures,
  createCityWindowTexture,
  createSmokePuffTexture,
  createSparkTexture,
  createRockBumpTexture,
} from './textures.js';
import {
  createExhaustPlumeMaterial,
  createVaporConeMaterial,
  createRcsJetMaterial,
  createSkyDomeMaterial,
  createGodRayMaterial,
} from './shaders.js';

// ---------------------------------------------------------------------------
// Constants & Scenario Registry
// ---------------------------------------------------------------------------

const PAD_TOP_Y = 7.5;
const PAD_THICKNESS = 1.45;
const PAD_RADIUS = 14.5;
const ROCKET_NOZZLE_OFFSET = 2.05; // height from deployed footpad bottom to nozzle exit
const WORLD_X_SCALE = 18.0; // LunarLander x [-1..1] -> meters
const WORLD_Y_SCALE = 22.0; // LunarLander y [0..1.4] -> meters above pad

const ACTION_NAMES = ['NONE', 'LEFT', 'MAIN', 'RIGHT'];

const SCENARIO_META = [
  {
    key: 'random_crash',
    label: 'Random Crash',
    summary: 'Untrained random actions. Tumbles rapidly and impacts the pad deck at high vertical speed.',
  },
  {
    key: 'baseline_ppo',
    label: 'Baseline PPO',
    summary: 'Vanilla PPO on LunarLander-v3 with default reward. Learns descent control but takes longer to settle.',
  },
  {
    key: 'time_penalty',
    label: 'Time Penalty',
    summary: 'Adds a tiny -0.05/frame time fee so the agent stops loitering and descends decisively.',
  },
  {
    key: 'stage1_proximity',
    label: 'Stage 1: Prox',
    summary: 'Curriculum Stage 1: heavy potential shaping toward pad center (0, 0).',
  },
  {
    key: 'stage2_upright',
    label: 'Stage 2: Upright',
    summary: 'Curriculum Stage 2: adds upright angle, low omega, and soft leg-contact shaping.',
  },
  {
    key: 'stage3_mistakes',
    label: 'Stage 3: Finesse',
    summary: 'Curriculum Stage 3: penalizes hard landings, drift, tilt near pad, and fuel waste for crisp touchdown.',
  },
  {
    key: 'hover_hack',
    label: 'Hover Hack',
    summary: 'Broken +1.0/frame hover bonus! PPO exploits the reward and hovers indefinitely instead of landing.',
  },
  {
    key: 'fixed_potential',
    label: 'Fixed Potential',
    summary: 'Ng-style potential-based shaping: 0.5*(Phi(s\') - Phi(s)) - 0.05. Fixes hover hacking cleanly.',
  },
];

// ---------------------------------------------------------------------------
// Built-in Physics / Trajectory Fallback Generators
// ---------------------------------------------------------------------------

function makeFallbackTrajectory(key) {
  const frames = [];
  let x = 0.0;
  let y = 1.28;
  let vx = 0.0;
  let vy = -0.18;
  let angle = 0.0;
  let omega = 0.0;
  let leftLeg = 0;
  let rightLeg = 0;
  let cumReward = 0;
  let landed = false;
  let hovered = false;

  const dt = 1 / 42;
  const maxSteps = key === 'hover_hack' ? 320 : key === 'random_crash' ? 135 : 230;

  if (key === 'random_crash') {
    x = 0.22;
    vx = 0.14;
    angle = 0.16;
    omega = 0.35;
  } else if (key === 'baseline_ppo') {
    x = -0.28;
    vx = 0.08;
    angle = -0.1;
  } else if (key === 'time_penalty') {
    x = 0.32;
    vx = -0.05;
    angle = 0.09;
  } else if (key === 'stage1_proximity') {
    x = -0.45;
    vx = 0.06;
    angle = -0.14;
  } else if (key === 'stage2_upright') {
    x = 0.26;
    vx = -0.04;
    angle = 0.08;
  } else if (key === 'stage3_mistakes') {
    x = -0.34;
    vx = 0.02;
    angle = -0.07;
  } else if (key === 'hover_hack') {
    x = 0.08;
    y = 1.15;
    vx = 0.0;
    vy = -0.12;
  } else if (key === 'fixed_potential') {
    x = 0.28;
    vx = -0.03;
    angle = 0.06;
  }

  for (let t = 0; t < maxSteps; t++) {
    let action = 0;
    let reward = -0.05;

    if (key === 'random_crash') {
      const r = Math.sin(t * 1.9 + 0.7) * 0.5 + 0.5;
      if (r < 0.22) action = 1;
      else if (r < 0.42) action = 3;
      else if (r < 0.62) action = 2;
      else action = 0;
      reward = -0.45;
    } else if (key === 'hover_hack') {
      // Deliberately exploits upright+slow+elevated bonus by hovering around y=0.52
      const targetY = 0.52 + 0.04 * Math.sin(t * 0.08);
      if (y < targetY || vy < -0.06) action = 2;
      else if (angle > 0.06) action = 3;
      else if (angle < -0.06) action = 1;
      else if (x > 0.09) action = 1;
      else if (x < -0.09) action = 3;
      else action = (t % 3 === 0) ? 2 : 0;
      reward = y > 0.25 && Math.abs(angle) < 0.2 ? 0.85 : -0.1;
    } else {
      // Controlled PD-like landing profile scaled by scenario maturity
      const kpX = key === 'stage3_mistakes' || key === 'fixed_potential' ? 1.45 : key === 'stage2_upright' ? 1.2 : 0.9;
      const kpY = key === 'stage3_mistakes' ? 0.28 : key === 'time_penalty' ? 0.36 : 0.30;
      const desiredAngle = Math.max(-0.28, Math.min(0.28, -x * kpX - vx * 0.65));
      const angleErr = angle - desiredAngle;

      const targetVy = key === 'stage3_mistakes' || key === 'fixed_potential'
        ? -Math.max(0.06, Math.min(0.45, y * 0.48))
        : -Math.max(0.11, Math.min(0.55, y * 0.58 + (key === 'time_penalty' ? 0.08 : 0)));

      if (Math.abs(angleErr) > (key === 'stage3_mistakes' ? 0.025 : 0.05)) {
        action = angleErr > 0 ? 1 : 3;
      } else if (vy < targetVy - 0.015 || (y < 0.16 && vy < -0.14)) {
        action = 2;
      } else if (y < 0.4 && Math.abs(x) > 0.12 && t % 2 === 0) {
        action = x > 0 ? 1 : 3;
      } else {
        action = 0;
      }

      // Compute shaped-ish reward progression
      const distPenalty = Math.sqrt(x * x + y * y);
      const speedPenalty = Math.sqrt(vx * vx + vy * vy);
      reward = (1.15 - distPenalty) * 0.6 + (0.6 - speedPenalty) * 0.5;
      if (key === 'stage1_proximity') reward += (1.0 - Math.abs(x)) * 0.45;
      if (key === 'stage2_upright') reward += (0.4 - Math.abs(angle)) * 0.7;
      if (key === 'stage3_mistakes' || key === 'fixed_potential') reward += 0.35;
      if (action === 2) reward -= 0.08;
      if (action === 1 || action === 3) reward -= 0.02;
    }

    // Integrate simple 2D LunarLander rigid-body physics
    const gravity = -0.78;
    let ax = 0;
    let ay = gravity;
    let alpha = 0;

    if (action === 2) {
      const thrust = key === 'hover_hack' ? 1.52 : 1.72;
      ax += -Math.sin(angle) * thrust;
      ay += Math.cos(angle) * thrust;
    } else if (action === 1) {
      // Left side thruster pushes right & torques clockwise/right
      ax += 0.32;
      alpha -= 2.2;
      if (key === 'random_crash') alpha -= 2.4;
    } else if (action === 3) {
      ax -= 0.32;
      alpha += 2.2;
      if (key === 'random_crash') alpha += 2.4;
    }

    // Mild damping
    omega = omega * 0.94 + alpha * dt;
    angle += omega * dt;
    vx = vx * 0.992 + ax * dt;
    vy = vy * 0.992 + ay * dt;
    x += vx * dt;
    y += vy * dt;

    // Ground contact
    if (y <= 0.0) {
      y = 0.0;
      const impactSpeed = Math.abs(vy);
      if (key === 'random_crash') {
        leftLeg = angle < 0 ? 1 : 0;
        rightLeg = angle >= 0 ? 1 : 0;
        reward = -100.0;
        cumReward += reward;
        frames.push({
          t,
          x: round4(x),
          y: 0,
          vx: round4(vx),
          vy: round4(vy),
          angle: round4(angle),
          omega: round4(omega),
          left_leg: leftLeg,
          right_leg: rightLeg,
          action,
          reward: round4(reward),
          cum_reward: round4(cumReward),
        });
        landed = false;
        break;
      } else {
        leftLeg = 1;
        rightLeg = 1;
        vx *= 0.2;
        vy = 0;
        omega *= 0.1;
        angle *= 0.3;
        action = 0;
        if (t > 45 && impactSpeed < 0.45 && Math.abs(angle) < 0.25) {
          landed = true;
          reward = 100.0;
          cumReward += reward;
          frames.push({
            t,
            x: round4(x),
            y: 0,
            vx: 0,
            vy: 0,
            angle: 0,
            omega: 0,
            left_leg: 1,
            right_leg: 1,
            action: 0,
            reward: round4(reward),
            cum_reward: round4(cumReward),
          });
          // Add brief settled hold frames so user can admire the landed rocket
          for (let h = 1; h <= 26; h++) {
            frames.push({
              t: t + h,
              x: round4(x),
              y: 0,
              vx: 0,
              vy: 0,
              angle: 0,
              omega: 0,
              left_leg: 1,
              right_leg: 1,
              action: 0,
              reward: 0,
              cum_reward: round4(cumReward),
            });
          }
          break;
        }
      }
    }

    cumReward += reward;
    frames.push({
      t,
      x: round4(x),
      y: round4(y),
      vx: round4(vx),
      vy: round4(vy),
      angle: round4(angle),
      omega: round4(omega),
      left_leg: leftLeg,
      right_leg: rightLeg,
      action,
      reward: round4(reward),
      cum_reward: round4(cumReward),
    });
  }

  if (key === 'hover_hack') {
    hovered = true;
    landed = false;
  }

  return {
    scenario: key,
    episode_reward: round4(cumReward),
    raw_reward: round4(cumReward),
    steps: frames.length,
    landed,
    hovered,
    source: 'synth',
    frames,
  };
}

function round4(n) {
  return Math.round(n * 10000) / 10000;
}

/**
 * Normalizes window.ROCKET_RUNS regardless of whether it's a dict by scenario,
 * an array of runs, or nested under `.runs` / `.scenarios`.
 */
function loadAllScenarios() {
  const map = {};
  const raw = window.ROCKET_RUNS;
  let realCount = 0;

  const insertRun = (entry, fallbackKey) => {
    if (!entry || !Array.isArray(entry.frames) || entry.frames.length === 0) return;
    const key = entry.scenario || fallbackKey;
    if (!key) return;
    map[key] = { ...entry, scenario: key, source: 'real' };
    realCount++;
  };

  if (raw) {
    if (Array.isArray(raw)) {
      for (const r of raw) insertRun(r);
    } else if (typeof raw === 'object') {
      if (raw.scenarios && typeof raw.scenarios === 'object') {
        for (const [k, v] of Object.entries(raw.scenarios)) insertRun(v, k);
      } else if (Array.isArray(raw.runs)) {
        for (const r of raw.runs) insertRun(r);
      } else {
        for (const [k, v] of Object.entries(raw)) {
          if (v && typeof v === 'object') insertRun(v, k);
        }
      }
    }
  }

  for (const meta of SCENARIO_META) {
    if (!map[meta.key]) {
      map[meta.key] = makeFallbackTrajectory(meta.key);
    }
  }

  return { scenarios: map, realCount };
}

// ---------------------------------------------------------------------------
// Procedural Ridged Multifractal Noise (Terrain)
// ---------------------------------------------------------------------------

function hash2(x, z) {
  const n = Math.sin(x * 127.1 + z * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function vnoise2(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function ridgedFbm(x, z) {
  let sum = 0;
  let amp = 0.55;
  let freq = 0.014;
  let prev = 1.0;
  for (let i = 0; i < 5; i++) {
    let n = vnoise2(x * freq, z * freq);
    n = 1.0 - Math.abs(n * 2.0 - 1.0);
    n = n * n;
    sum += n * amp * prev;
    prev = Math.min(1.0, Math.max(0.15, n * 1.4));
    freq *= 2.12;
    amp *= 0.48;
  }
  return sum;
}

// ---------------------------------------------------------------------------
// Scene Construction Helpers
// ---------------------------------------------------------------------------

function buildSkyAndGodRays(scene, sunDir) {
  const skyGeo = new THREE.SphereGeometry(520, 40, 24);
  const skyMat = createSkyDomeMaterial(THREE, sunDir);
  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  scene.add(skyMesh);

  // Volumetric God-Ray light shaft planes radiating from the low sun behind the pad
  const godRayGroup = new THREE.Group();
  const sunPos = sunDir.clone().normalize().multiplyScalar(220);
  godRayGroup.position.copy(sunPos);

  const rayMat = createGodRayMaterial(THREE);
  for (let i = 0; i < 3; i++) {
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(190 + i * 35, 190 + i * 35), rayMat);
    plane.rotation.z = i * 0.72;
    plane.position.z = -i * 2.5;
    godRayGroup.add(plane);
  }
  scene.add(godRayGroup);

  return { skyMesh, skyMat, godRayGroup, rayMat };
}

function buildTerrain(scene, rockBumpMap) {
  const size = 460;
  const segs = 136;
  const geo = new THREE.PlaneGeometry(size, size, segs, segs);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const colLow = new THREE.Color('#2c2a2a');
  const colMid = new THREE.Color('#463f3b');
  const colHigh = new THREE.Color('#6b5e54');
  const colTmp = new THREE.Color();

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const dist = Math.hypot(x, z);

    // Flatten cleanly inside the pad compound apron
    const blend = Math.min(1, Math.max(0, (dist - 24) / 48));
    const smooth = blend * blend * (3 - 2 * blend);
    const ridge = ridgedFbm(x + 17.3, z - 41.9);
    const h = smooth * (ridge * 46.0 - 2.2) - (1 - smooth) * 0.25;
    pos.setY(i, h);

    const t = Math.min(1, Math.max(0, (h + 2) / 36));
    if (t < 0.45) {
      colTmp.copy(colLow).lerp(colMid, t / 0.45);
    } else {
      colTmp.copy(colMid).lerp(colHigh, (t - 0.45) / 0.55);
    }
    // Slight darker blast dust ring directly under the elevated pad
    if (dist < 22) {
      colTmp.multiplyScalar(0.55 + (dist / 22) * 0.45);
    }
    colors[i * 3] = colTmp.r;
    colors[i * 3 + 1] = colTmp.g;
    colors[i * 3 + 2] = colTmp.b;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.94,
    metalness: 0.08,
    bumpMap: rockBumpMap,
    bumpScale: 0.45,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.receiveShadow = true;
  scene.add(mesh);
  return mesh;
}

function buildProceduralCity(scene, cityTex) {
  const cityGroup = new THREE.Group();
  const towerCount = 115;
  const geo = new THREE.BoxGeometry(1, 1, 1);
  const mat = new THREE.MeshStandardMaterial({
    map: cityTex.map,
    emissive: new THREE.Color('#ffcf92'),
    emissiveMap: cityTex.emissiveMap,
    emissiveIntensity: 0.72,
    roughness: 0.65,
    metalness: 0.45,
  });

  const inst = new THREE.InstancedMesh(geo, mat, towerCount);
  const dummy = new THREE.Object3D();
  const beaconsGeo = new THREE.SphereGeometry(0.45, 6, 6);
  const beaconsMat = new THREE.MeshBasicMaterial({ color: '#ff4433' });
  const beaconPositions = [];

  for (let i = 0; i < towerCount; i++) {
    // Frame the distant horizon arc behind the pad without blocking hero view
    const angle = -Math.PI * 0.88 + (i / (towerCount - 1)) * Math.PI * 1.15;
    const dist = 138 + ((i * 53) % 62);
    const x = Math.cos(angle) * dist;
    const z = Math.sin(angle) * dist - 42;
    const w = 4.2 + ((i * 19) % 7);
    const d = 4.2 + ((i * 29) % 7);
    const clusterBoost = Math.exp(-Math.pow((angle + 0.9) * 2.2, 2)) * 34;
    const h = 11 + ((i * 37) % 28) + clusterBoost;

    dummy.position.set(x, h * 0.5 - 1.5, z);
    dummy.scale.set(w, h, d);
    dummy.rotation.y = (i * 0.37) % 0.6;
    dummy.updateMatrix();
    inst.setMatrixAt(i, dummy.matrix);

    if (h > 36) {
      beaconPositions.push(new THREE.Vector3(x, h - 1.0, z));
    }
  }
  inst.instanceMatrix.needsUpdate = true;
  cityGroup.add(inst);

  for (const p of beaconPositions) {
    const b = new THREE.Mesh(beaconsGeo, beaconsMat);
    b.position.copy(p);
    cityGroup.add(b);
  }

  scene.add(cityGroup);
  return cityGroup;
}

function buildElevatedCircularPad(scene, padTex) {
  const padGroup = new THREE.Group();

  // Concrete apron foundation on the ground beneath the elevated platform
  const baseApronMat = new THREE.MeshStandardMaterial({
    color: '#2c3036',
    roughness: 0.9,
    metalness: 0.15,
  });
  const baseApron = new THREE.Mesh(new THREE.CylinderGeometry(20.5, 22.5, 0.7, 48), baseApronMat);
  baseApron.position.y = 0.25;
  baseApron.receiveShadow = true;
  padGroup.add(baseApron);

  // Central flame / blast deflector cone directly beneath the elevated pad
  const deflectorMat = new THREE.MeshStandardMaterial({
    color: '#22201f',
    roughness: 0.55,
    metalness: 0.75,
  });
  const deflector = new THREE.Mesh(new THREE.ConeGeometry(7.2, 3.8, 32), deflectorMat);
  deflector.position.y = 2.0;
  deflector.castShadow = true;
  deflector.receiveShadow = true;
  padGroup.add(deflector);

  // Structural dark steel material for piers & trusses
  const steelMat = new THREE.MeshStandardMaterial({
    color: '#323842',
    roughness: 0.48,
    metalness: 0.82,
  });
  const concreteMat = new THREE.MeshStandardMaterial({
    color: '#484d54',
    roughness: 0.88,
    metalness: 0.08,
  });
  const hazardMat = new THREE.MeshStandardMaterial({
    color: '#d99924',
    roughness: 0.52,
    metalness: 0.25,
  });

  // Main elevated circular deck cylinder (side & bottom structural steel)
  const deckGeo = new THREE.CylinderGeometry(PAD_RADIUS, PAD_RADIUS - 0.55, PAD_THICKNESS, 64);
  const deckBody = new THREE.Mesh(deckGeo, steelMat);
  deckBody.position.y = PAD_TOP_Y - PAD_THICKNESS / 2;
  deckBody.castShadow = true;
  deckBody.receiveShadow = true;
  padGroup.add(deckBody);

  // Outer chamfered rim ring / blast bumper
  const rimRing = new THREE.Mesh(new THREE.TorusGeometry(PAD_RADIUS + 0.08, 0.28, 12, 64), steelMat);
  rimRing.rotation.x = Math.PI / 2;
  rimRing.position.y = PAD_TOP_Y - 0.12;
  padGroup.add(rimRing);

  const lowerRim = new THREE.Mesh(new THREE.TorusGeometry(PAD_RADIUS - 0.45, 0.22, 10, 64), hazardMat);
  lowerRim.rotation.x = Math.PI / 2;
  lowerRim.position.y = PAD_TOP_Y - PAD_THICKNESS + 0.1;
  padGroup.add(lowerRim);

  // Planar metallic reflection disc inset in the inner blast apron
  const reflectorGeo = new THREE.CircleGeometry(9.6, 48);
  const deckReflector = new Reflector(reflectorGeo, {
    clipBias: 0.004,
    textureWidth: 512,
    textureHeight: 512,
    color: 0x626b75,
  });
  deckReflector.rotation.x = -Math.PI / 2;
  deckReflector.position.y = PAD_TOP_Y + 0.015;
  padGroup.add(deckReflector);

  // High-detail painted bullseye top deck overlay (semi-transparent over center so reflections show!)
  const topDeckMat = new THREE.MeshStandardMaterial({
    map: padTex.map,
    bumpMap: padTex.bumpMap,
    bumpScale: 0.14,
    roughnessMap: padTex.roughnessMap,
    roughness: 0.65,
    metalness: 0.42,
    transparent: true,
    opacity: 0.84,
  });
  const topDeck = new THREE.Mesh(new THREE.CircleGeometry(PAD_RADIUS - 0.05, 64), topDeckMat);
  topDeck.rotation.x = -Math.PI / 2;
  topDeck.position.y = PAD_TOP_Y + 0.032;
  topDeck.receiveShadow = true;
  padGroup.add(topDeck);

  // 8 angled heavy steel truss support piers with concrete footings & X-bracing
  const numPiers = 8;
  for (let i = 0; i < numPiers; i++) {
    const ang = (i / numPiers) * Math.PI * 2 + Math.PI / 8;
    const topX = Math.cos(ang) * (PAD_RADIUS - 2.6);
    const topZ = Math.sin(ang) * (PAD_RADIUS - 2.6);
    const botX = Math.cos(ang) * (PAD_RADIUS + 2.2);
    const botZ = Math.sin(ang) * (PAD_RADIUS + 2.2);

    // Concrete footing pier
    const footing = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 2.05, 1.35, 8), concreteMat);
    footing.position.set(botX, 0.72, botZ);
    footing.castShadow = true;
    footing.receiveShadow = true;
    padGroup.add(footing);

    // Main inclined column
    const pTop = new THREE.Vector3(topX, PAD_TOP_Y - PAD_THICKNESS + 0.15, topZ);
    const pBot = new THREE.Vector3(botX, 1.1, botZ);
    const dir = new THREE.Vector3().subVectors(pTop, pBot);
    const len = dir.length();
    const col = new THREE.Mesh(new THREE.CylinderGeometry(0.58, 0.72, len, 12), steelMat);
    col.position.copy(pBot).addScaledVector(dir, 0.5);
    col.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    col.castShadow = true;
    col.receiveShadow = true;
    padGroup.add(col);

    // Horizontal cross-strut to neighboring pier
    const nextAng = ((i + 1) / numPiers) * Math.PI * 2 + Math.PI / 8;
    const midA = new THREE.Vector3(
      Math.cos(ang) * (PAD_RADIUS - 0.1),
      PAD_TOP_Y * 0.48,
      Math.sin(ang) * (PAD_RADIUS - 0.1)
    );
    const midB = new THREE.Vector3(
      Math.cos(nextAng) * (PAD_RADIUS - 0.1),
      PAD_TOP_Y * 0.48,
      Math.sin(nextAng) * (PAD_RADIUS - 0.1)
    );
    const sDir = new THREE.Vector3().subVectors(midB, midA);
    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, sDir.length(), 8), steelMat);
    strut.position.copy(midA).addScaledVector(sDir, 0.5);
    strut.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), sDir.normalize());
    padGroup.add(strut);

    // Diagonal blast deflector gusset under the deck
    const gA = new THREE.Vector3(Math.cos(ang) * 7.5, PAD_TOP_Y - PAD_THICKNESS, Math.sin(ang) * 7.5);
    const gB = new THREE.Vector3(botX, 1.35, botZ);
    const gDir = new THREE.Vector3().subVectors(gB, gA);
    const gusset = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, gDir.length(), 8), steelMat);
    gusset.position.copy(gA).addScaledVector(gDir, 0.5);
    gusset.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), gDir.normalize());
    padGroup.add(gusset);
  }

  // Perimeter service catwalk & safety railing posts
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
    post.position.set(
      Math.cos(ang) * (PAD_RADIUS + 1.12),
      PAD_TOP_Y - 0.12,
      Math.sin(ang) * (PAD_RADIUS + 1.12)
    );
    padGroup.add(post);
  }

  // 24 pulsing perimeter LED strobe beacons
  const beacons = [];
  const beaconGeo = new THREE.SphereGeometry(0.18, 8, 8);
  for (let i = 0; i < 24; i++) {
    const ang = (i / 24) * Math.PI * 2;
    const isAmber = i % 2 === 0;
    const bMat = new THREE.MeshBasicMaterial({ color: isAmber ? '#ffaa38' : '#ff3f32' });
    const b = new THREE.Mesh(beaconGeo, bMat);
    b.position.set(
      Math.cos(ang) * (PAD_RADIUS - 0.15),
      PAD_TOP_Y + 0.19,
      Math.sin(ang) * (PAD_RADIUS - 0.15)
    );
    b.userData = { phase: i * 0.45, isAmber };
    padGroup.add(b);
    beacons.push(b);
  }

  // 4 Floodlight stanchion masts framing the elevated circular deck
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
  return { padGroup, deckReflector, topDeckMat, beacons };
}

function buildHeroRocket(scene, hullTex, carbonTex, bellTex, gridFinTex) {
  const rocketRoot = new THREE.Group();

  const hullMat = new THREE.MeshStandardMaterial({
    map: hullTex.map,
    bumpMap: hullTex.bumpMap,
    bumpScale: 0.12,
    roughnessMap: hullTex.roughnessMap,
    metalnessMap: hullTex.metalnessMap,
    roughness: 0.42,
    metalness: 0.88,
  });

  const carbonMat = new THREE.MeshStandardMaterial({
    map: carbonTex.map,
    bumpMap: carbonTex.bumpMap,
    bumpScale: 0.08,
    roughness: 0.46,
    metalness: 0.35,
  });

  const darkAlloyMat = new THREE.MeshStandardMaterial({
    color: '#252930',
    roughness: 0.44,
    metalness: 0.85,
  });

  const chromeMat = new THREE.MeshStandardMaterial({
    color: '#d8e0e8',
    roughness: 0.14,
    metalness: 0.98,
  });

  // Main fuselage stage (from y=3.0 to y=13.4 in rocketRoot local coords)
  const mainBody = new THREE.Mesh(new THREE.CylinderGeometry(1.52, 1.52, 10.4, 36, 1), hullMat);
  mainBody.position.y = 8.2;
  mainBody.castShadow = true;
  mainBody.receiveShadow = true;
  rocketRoot.add(mainBody);

  // Aft thrust structure skirt (heavily scorched dark alloy)
  const aftSkirt = new THREE.Mesh(new THREE.CylinderGeometry(1.54, 1.62, 1.45, 36), darkAlloyMat);
  aftSkirt.position.y = 2.65;
  aftSkirt.castShadow = true;
  rocketRoot.add(aftSkirt);

  // Bolted structural flange rings along the hull
  for (const fy of [3.35, 5.9, 8.6, 11.4, 13.4]) {
    const flange = new THREE.Mesh(new THREE.TorusGeometry(1.545, 0.055, 8, 36), darkAlloyMat);
    flange.rotation.x = Math.PI / 2;
    flange.position.y = fy;
    rocketRoot.add(flange);

    // Individual flange bolts
    for (let b = 0; b < 16; b++) {
      const a = (b / 16) * Math.PI * 2;
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.12, 6), chromeMat);
      bolt.rotation.z = Math.PI / 2;
      bolt.position.set(Math.cos(a) * 1.58, fy, Math.sin(a) * 1.58);
      bolt.rotation.y = -a;
      rocketRoot.add(bolt);
    }
  }

  // Carbon-fiber interstage section
  const interstage = new THREE.Mesh(new THREE.CylinderGeometry(1.535, 1.535, 2.05, 36), carbonMat);
  interstage.position.y = 14.42;
  interstage.castShadow = true;
  rocketRoot.add(interstage);

  // Nose fairing / avionics ogive cap
  const nosePts = [
    new THREE.Vector2(1.52, 0.0),
    new THREE.Vector2(1.50, 0.65),
    new THREE.Vector2(1.36, 1.35),
    new THREE.Vector2(1.06, 2.05),
    new THREE.Vector2(0.62, 2.62),
    new THREE.Vector2(0.18, 2.95),
    new THREE.Vector2(0.0, 3.05),
  ];
  const noseGeo = new THREE.LatheGeometry(nosePts, 32);
  const noseMesh = new THREE.Mesh(noseGeo, hullMat);
  noseMesh.position.y = 15.42;
  noseMesh.castShadow = true;
  rocketRoot.add(noseMesh);

  // Telemetry whip antenna & strobe beacon at nose tip
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.05, 1.4, 8), darkAlloyMat);
  mast.position.y = 19.05;
  rocketRoot.add(mast);

  const noseBeacon = new THREE.Mesh(
    new THREE.SphereGeometry(0.11, 8, 8),
    new THREE.MeshBasicMaterial({ color: '#ff4232' })
  );
  noseBeacon.position.y = 19.78;
  rocketRoot.add(noseBeacon);

  // External avionics cable raceways & COPV pipe fairings (2 opposite sides)
  for (const side of [-1, 1]) {
    const raceway = new THREE.Mesh(new THREE.BoxGeometry(0.24, 9.6, 0.22), darkAlloyMat);
    raceway.position.set(0, 8.3, side * 1.56);
    raceway.castShadow = true;
    rocketRoot.add(raceway);

    const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, 7.6, 10), chromeMat);
    pipe.position.set(side * 1.57, 7.2, 0.22);
    rocketRoot.add(pipe);
  }

  // 4 Hinged Waffle Grid Fins near interstage
  const gridFins = [];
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
    pivot.rotation.y = -ang;

    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.56, 0.36), darkAlloyMat);
    housing.position.x = 0.08;
    pivot.add(housing);

    // Dual-layer waffle plate for authentic 3D thickness
    const frameGeo = new THREE.BoxGeometry(1.55, 0.16, 1.15);
    const fin = new THREE.Mesh(new THREE.PlaneGeometry(1.52, 1.12), finMat);
    fin.rotation.x = Math.PI / 2;
    fin.position.set(0.95, 0.06, 0);
    pivot.add(fin);

    const finLower = fin.clone();
    finLower.position.y = -0.06;
    pivot.add(finLower);

    // Outer frame rails around grid fin
    const outerBar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.18, 1.16), darkAlloyMat);
    outerBar.position.set(1.71, 0, 0);
    pivot.add(outerBar);
    const sideBarA = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.18, 0.08), darkAlloyMat);
    sideBarA.position.set(0.95, 0, 0.56);
    pivot.add(sideBarA);
    const sideBarB = sideBarA.clone();
    sideBarB.position.z = -0.56;
    pivot.add(sideBarB);

    // Subtle decorative edge reference (unused variable avoided)
    void frameGeo;

    rocketRoot.add(pivot);
    gridFins.push(pivot);
  }

  // 4 Articulated Hydraulic Landing Legs
  const landingLegs = [];
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2;
    const mount = new THREE.Group();
    mount.position.set(Math.cos(ang) * 1.56, 2.55, Math.sin(ang) * 1.56);
    mount.rotation.y = -ang;

    const legPivot = new THREE.Group();
    mount.add(legPivot);

    // Main tapered composite leg blade
    const mainStrut = new THREE.Mesh(new THREE.BoxGeometry(0.26, 3.85, 0.52), carbonMat);
    mainStrut.position.set(0.45, -1.72, 0);
    mainStrut.rotation.z = 0.24;
    mainStrut.castShadow = true;
    legPivot.add(mainStrut);

    // Secondary chrome telescoping hydraulic piston
    const piston = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.085, 3.25, 10), chromeMat);
    piston.position.set(0.22, -0.55, 0);
    piston.rotation.z = 0.48;
    legPivot.add(piston);

    // Beveled circular footpad
    const footpad = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.48, 0.16, 12), darkAlloyMat);
    footpad.position.set(0.94, -3.58, 0);
    footpad.rotation.z = 0.24;
    footpad.castShadow = true;
    legPivot.add(footpad);

    rocketRoot.add(mount);
    landingLegs.push(legPivot);
  }

  // Gimbaled Main Engine Bell with regenerative cooling channels + glowing throat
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

  // Turbopump exhaust stub pipe alongside the main bell
  const turboPipe = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.16, 1.35, 12), darkAlloyMat);
  turboPipe.position.set(0.74, -0.65, 0.42);
  turboPipe.rotation.z = -0.18;
  gimbalPivot.add(turboPipe);

  // Glowing incandescent engine throat disk
  const throatMat = new THREE.MeshBasicMaterial({
    color: '#ffae52',
    transparent: true,
    opacity: 0.0,
  });
  const throatDisk = new THREE.Mesh(new THREE.CircleGeometry(0.78, 24), throatMat);
  throatDisk.rotation.x = Math.PI / 2;
  throatDisk.position.y = -1.48;
  gimbalPivot.add(throatDisk);

  // Ray-marched volumetric exhaust plume cone attached directly to the gimbaled engine bell
  const plumeHeight = 11.5;
  const plumeGeo = new THREE.CylinderGeometry(0.72, 2.55, plumeHeight, 32, 24, true);
  plumeGeo.translate(0, -plumeHeight / 2 - 1.68, 0);
  const plumeMat = createExhaustPlumeMaterial(THREE);
  const plumeMesh = new THREE.Mesh(plumeGeo, plumeMat);
  gimbalPivot.add(plumeMesh);

  // Supersonic / condensation vapor shock cone
  const vaporGeo = new THREE.ConeGeometry(4.1, 7.2, 32, 8, true);
  vaporGeo.translate(0, -3.9, 0);
  const vaporMat = createVaporConeMaterial(THREE);
  const vaporMesh = new THREE.Mesh(vaporGeo, vaporMat);
  vaporMesh.position.y = 6.2;
  rocketRoot.add(vaporMesh);

  // RCS Side Thruster Pods (Left & Right) with GLSL cold-gas jets
  const rcsLeftMat = createRcsJetMaterial(THREE);
  const rcsRightMat = createRcsJetMaterial(THREE);

  const buildRcsPod = (side, mat) => {
    const pod = new THREE.Group();
    pod.position.set(side * 1.56, 12.6, 0);
    const housing = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.45, 0.34), darkAlloyMat);
    pod.add(housing);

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

  // Dynamic flickering engine fire light illuminating hull, pad deck, and trusses
  const engineLight = new THREE.PointLight('#ff8d38', 0, 58, 1.55);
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
      data.push({
        life: 0,
        maxLife: 0.6,
        pos: new THREE.Vector3(0, -100, 0),
        vel: new THREE.Vector3(),
      });
      positions[i * 3 + 1] = -100;
    }
    return { points, geo, positions, data, count };
  }

  emitEngine(nozzleWorldPos, thrustDir, throttle, dt, heightAbovePad) {
    if (throttle <= 0.05) return;

    const impingement = Math.max(0, 1.0 - heightAbovePad / 18.0);

    // 1. Fire billows pouring down from engine exit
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
      const speed = 13 + Math.random() * 9;
      p.vel.copy(thrustDir).multiplyScalar(speed);
      p.vel.x += (Math.random() - 0.5) * 3.5;
      p.vel.z += (Math.random() - 0.5) * 3.5;
      p.baseSize = 2.0 + Math.random() * 1.4;
      p.growRate = 6.5;
      p.mat.color.setHex(Math.random() > 0.35 ? 0xff9a3c : 0xffe49e);
    }

    // 2. Heavy expanding ground-effect smoke plumes
    const smokeSpawns = Math.max(1, Math.floor((4 + impingement * 6) * throttle * (dt * 60)));
    for (let i = 0; i < smokeSpawns; i++) {
      const p = this.smokePool[this.smokeIdx % this.smokePool.length];
      this.smokeIdx++;
      p.life = 0;
      p.maxLife = 1.65 + Math.random() * 1.85;
      p.sprite.visible = true;

      if (impingement > 0.15 && Math.random() < 0.72) {
        // Spawn right on the circular elevated pad blast zone for dramatic radial wash
        const ang = Math.random() * Math.PI * 2;
        const r = 0.8 + Math.random() * 2.2;
        p.sprite.position.set(
          nozzleWorldPos.x + Math.cos(ang) * r,
          PAD_TOP_Y + 0.35 + Math.random() * 0.5,
          nozzleWorldPos.z + Math.sin(ang) * r
        );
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
      const warmTint = Math.random() < impingement * 0.65;
      p.mat.color.set(warmTint ? '#c8a58a' : '#b8c0c8');
    }

    // 3. Incandescent core embers / sparks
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
          // Ground-effect impingement wash: curl smoke radially outward across the elevated pad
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
          // After clearing the elevated deck edge, billow upward gently
          if (distXZ > PAD_RADIUS - 0.8) {
            p.vel.y += 2.6 * dt;
          }
          p.vel.multiplyScalar(0.965);
        } else {
          p.vel.multiplyScalar(0.94);
        }

        const sz = p.baseSize + p.growRate * u * (isSmoke ? 1.8 : 0.7);
        p.sprite.scale.set(sz, sz, 1);
        const fade = Math.sin(u * Math.PI) * (1 - u * 0.45);
        p.mat.opacity = Math.max(0, fade * p.baseOpacity);
      }
    };

    updatePool(this.smokePool, true);
    updatePool(this.firePool, false);
    updatePool(this.rcsPool, false);

    // Update embers / sparks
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

      // Bounce radially off the elevated circular pad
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
    for (const s of this.sparks.data) {
      s.life = s.maxLife;
    }
  }
}

// ---------------------------------------------------------------------------
// Main Application Controller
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
  scene.fog = new THREE.FogExp2('#24262e', 0.0042);

  const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.3, 900);
  camera.position.set(22, 16.5, 34);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, PAD_TOP_Y + 5.8, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.minDistance = 8;
  controls.maxDistance = 120;
  controls.update();

  // Lighting: golden-hour rim sun behind rocket + cool sky hemisphere + subtle front fill
  const sunDir = new THREE.Vector3(-0.62, 0.24, -0.75).normalize();
  const sunLight = new THREE.DirectionalLight('#ffbe82', 2.85);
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

  const hemiLight = new THREE.HemisphereLight('#8cb8e8', '#443228', 0.9);
  scene.add(hemiLight);

  const fillLight = new THREE.DirectionalLight('#7ba4d6', 0.85);
  fillLight.position.set(38, 24, 42);
  scene.add(fillLight);

  // Build procedural PBR textures
  const hullTex = createRocketHullTextures(THREE);
  const carbonTex = createCarbonFiberTexture(THREE);
  const bellTex = createEngineBellTextures(THREE);
  const gridFinTex = createGridFinTexture(THREE);
  const padTex = createLandingPadTextures(THREE);
  const cityTex = createCityWindowTexture(THREE);
  const smokeTex = createSmokePuffTexture(THREE);
  const sparkTex = createSparkTexture(THREE);
  const rockBump = createRockBumpTexture(THREE);

  // Build environment & hero assemblies
  const sky = buildSkyAndGodRays(scene, sunDir);
  buildTerrain(scene, rockBump);
  const cityGroup = buildProceduralCity(scene, cityTex);
  const pad = buildElevatedCircularPad(scene, padTex);
  const rocket = buildHeroRocket(scene, hullTex, carbonTex, bellTex, gridFinTex);
  const particles = new RocketParticleSystem(scene, smokeTex, sparkTex);

  // Generate procedural PMREM environment map from sky dome for realistic metallic reflections
  try {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    const envSky = new THREE.Mesh(
      new THREE.SphereGeometry(60, 24, 16),
      createSkyDomeMaterial(THREE, sunDir)
    );
    envScene.add(envSky);
    scene.environment = pmrem.fromScene(envScene, 0.04).texture;
    pmrem.dispose();
  } catch (err) {
    console.warn('PMREM environment map skipped:', err);
  }

  // Load scenarios (real data from window.ROCKET_RUNS + built-in fallback)
  const { scenarios, realCount } = loadAllScenarios();
  const dataSourceBadge = document.getElementById('dataSourceBadge');
  if (realCount > 0) {
    dataSourceBadge.textContent = `REAL (${realCount})`;
    dataSourceBadge.className = 'badge badge-real';
  } else {
    dataSourceBadge.textContent = 'SYNTH';
    dataSourceBadge.className = 'badge badge-muted';
  }

  // ---------------------------------------------------------------------------
  // Playback & Manual Fly State
  // ---------------------------------------------------------------------------
  const state = {
    activeKey: 'stage3_mistakes',
    playing: true,
    loop: true,
    speed: 1.0,
    frameFloat: 0,
    cameraPreset: 'hero',
    manualMode: false,
    keys: new Set(),
    manual: {
      t: 0, x: 0.08, y: 1.15, vx: 0, vy: -0.1, angle: 0.03, omega: 0,
      left_leg: 0, right_leg: 0, action: 0, reward: 0, cum_reward: 0,
      history: [],
    },
    smoothedThrottle: 0,
    smoothedLeft: 0,
    smoothedRight: 0,
    legDeploy: 0.2,
    orbitAngle: 0.55,
    spectrumBars: new Float32Array(28),
  };

  // UI elements
  const scenarioTabsEl = document.getElementById('scenarioTabs');
  const statusBadgeEl = document.getElementById('statusBadge');
  const summaryEl = document.getElementById('scenarioSummary');
  const scrubberEl = document.getElementById('scrubber');
  const frameCounterEl = document.getElementById('frameCounter');
  const playPauseBtn = document.getElementById('playPauseBtn');
  const loopBtn = document.getElementById('loopBtn');
  const restartBtn = document.getElementById('restartBtn');
  const manualFlyBtn = document.getElementById('manualFlyBtn');
  const actionPillEl = document.getElementById('actionPill');
  const stepRewardEl = document.getElementById('stepReward');
  const cumRewardEl = document.getElementById('cumReward');
  const obsStepEl = document.getElementById('obsStep');
  const obsEls = Array.from({ length: 8 }, (_, i) => document.getElementById(`obs${i}`));
  const tempReadoutEl = document.getElementById('tempReadout');
  const bbCursorEl = document.getElementById('blackbodyCursor');
  const sparkCanvas = document.getElementById('sparklineCanvas');
  const sparkCtx = sparkCanvas.getContext('2d');
  const specCanvas = document.getElementById('spectrumCanvas');
  const specCtx = specCanvas.getContext('2d');

  // FX Toggle bindings
  const fx = {
    godRays: document.getElementById('fxGodRays'),
    clouds: document.getElementById('fxClouds'),
    city: document.getElementById('fxCity'),
    vapor: document.getElementById('fxVapor'),
    reflections: document.getElementById('fxReflections'),
  };

  fx.godRays.addEventListener('change', () => {
    sky.godRayGroup.visible = fx.godRays.checked;
  });
  fx.clouds.addEventListener('change', () => {
    sky.skyMat.uniforms.uCloudsEnabled.value = fx.clouds.checked ? 1.0 : 0.0;
  });
  fx.city.addEventListener('change', () => {
    cityGroup.visible = fx.city.checked;
  });
  fx.reflections.addEventListener('change', () => {
    pad.deckReflector.visible = fx.reflections.checked;
    pad.topDeckMat.opacity = fx.reflections.checked ? 0.84 : 1.0;
  });

  // Build scenario tabs
  const tabButtons = {};
  for (const meta of SCENARIO_META) {
    const btn = document.createElement('button');
    btn.className = 'tab-btn';
    btn.textContent = meta.label;
    btn.addEventListener('click', () => selectScenario(meta.key));
    scenarioTabsEl.appendChild(btn);
    tabButtons[meta.key] = btn;
  }

  function resetManual() {
    state.manual = {
      t: 0,
      x: (Math.random() - 0.5) * 0.35,
      y: 1.18,
      vx: (Math.random() - 0.5) * 0.12,
      vy: -0.06,
      angle: (Math.random() - 0.5) * 0.1,
      omega: 0,
      left_leg: 0,
      right_leg: 0,
      action: 0,
      reward: 0,
      cum_reward: 0,
      history: [],
    };
    particles.clear();
  }

  function selectScenario(key) {
    state.manualMode = false;
    manualFlyBtn.classList.remove('active');
    manualFlyBtn.textContent = 'Enter Manual Fly';
    state.activeKey = key;
    state.frameFloat = 0;
    state.playing = true;
    playPauseBtn.textContent = 'PAUSE';
    particles.clear();

    for (const [k, btn] of Object.entries(tabButtons)) {
      btn.classList.toggle('active', k === key);
    }

    const meta = SCENARIO_META.find((m) => m.key === key);
    const run = scenarios[key];
    summaryEl.textContent = meta ? meta.summary : '';
    scrubberEl.max = Math.max(0, run.frames.length - 1);
    scrubberEl.value = 0;
  }

  manualFlyBtn.addEventListener('click', () => {
    state.manualMode = !state.manualMode;
    manualFlyBtn.classList.toggle('active', state.manualMode);
    manualFlyBtn.textContent = state.manualMode ? 'Exit Manual Fly' : 'Enter Manual Fly';
    if (state.manualMode) {
      resetManual();
      summaryEl.textContent = 'Manual thruster sandbox active. Use W/Space/Up (Main) and A/D/Arrows (RCS).';
      for (const btn of Object.values(tabButtons)) btn.classList.remove('active');
    } else {
      selectScenario(state.activeKey);
    }
  });

  // Playback controls
  playPauseBtn.addEventListener('click', () => {
    state.playing = !state.playing;
    playPauseBtn.textContent = state.playing ? 'PAUSE' : 'PLAY';
  });

  restartBtn.addEventListener('click', () => {
    if (state.manualMode) resetManual();
    else {
      state.frameFloat = 0;
      particles.clear();
    }
  });

  loopBtn.addEventListener('click', () => {
    state.loop = !state.loop;
    loopBtn.classList.toggle('active', state.loop);
  });

  document.querySelectorAll('.speed-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.speed-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.speed = parseFloat(btn.dataset.speed);
    });
  });

  scrubberEl.addEventListener('input', () => {
    if (state.manualMode) return;
    state.frameFloat = parseFloat(scrubberEl.value);
  });

  // Camera presets
  const camButtons = document.querySelectorAll('#cameraButtons .chip-btn');
  camButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      camButtons.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.cameraPreset = btn.dataset.cam;
      if (state.cameraPreset === 'hero') {
        camera.position.set(22, 16.5, 34);
        controls.target.set(0, PAD_TOP_Y + 5.8, 0);
      } else if (state.cameraPreset === 'overview') {
        camera.position.set(42, 34, 48);
        controls.target.set(0, PAD_TOP_Y + 3.0, 0);
      }
    });
  });

  // HUD toggle
  const toggleHudBtn = document.getElementById('toggleHudBtn');
  toggleHudBtn.addEventListener('click', () => document.body.classList.toggle('hud-collapsed'));

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    state.keys.add(e.code);
    if (e.code === 'KeyH') document.body.classList.toggle('hud-collapsed');
    if (e.code === 'KeyR') {
      if (state.manualMode) resetManual();
      else {
        state.frameFloat = 0;
        particles.clear();
      }
    }
    if (e.code === 'KeyP' && !state.manualMode) {
      state.playing = !state.playing;
      playPauseBtn.textContent = state.playing ? 'PAUSE' : 'PLAY';
    }
  });
  window.addEventListener('keyup', (e) => state.keys.delete(e.code));

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // Initialize default scenario
  selectScenario('stage3_mistakes');

  // ---------------------------------------------------------------------------
  // Manual Fly Physics Step
  // ---------------------------------------------------------------------------
  function stepManualPhysics(dt) {
    const m = state.manual;
    const clampedDt = Math.min(0.05, dt);
    const mainOn = state.keys.has('KeyW') || state.keys.has('ArrowUp') || state.keys.has('Space');
    const leftOn = state.keys.has('KeyA') || state.keys.has('ArrowLeft');
    const rightOn = state.keys.has('KeyD') || state.keys.has('ArrowRight');

    if (mainOn) m.action = 2;
    else if (leftOn) m.action = 1;
    else if (rightOn) m.action = 3;
    else m.action = 0;

    let ax = 0;
    let ay = -0.82;
    let alpha = 0;

    if (mainOn) {
      ax += -Math.sin(m.angle) * 1.95;
      ay += Math.cos(m.angle) * 1.95;
    }
    if (leftOn) {
      ax += 0.36;
      alpha -= 2.3;
    }
    if (rightOn) {
      ax -= 0.36;
      alpha += 2.3;
    }

    m.omega = m.omega * 0.94 + alpha * clampedDt;
    m.angle += m.omega * clampedDt;
    m.vx = m.vx * 0.994 + ax * clampedDt;
    m.vy = m.vy * 0.994 + ay * clampedDt;
    m.x += m.vx * clampedDt;
    m.y += m.vy * clampedDt;

    if (m.y <= 0) {
      m.y = 0;
      const safe = Math.abs(m.vy) < 0.48 && Math.abs(m.angle) < 0.32;
      m.vx *= 0.25;
      m.vy = 0;
      m.omega = 0;
      m.angle *= 0.5;
      m.left_leg = 1;
      m.right_leg = 1;
      m.reward = safe ? 1.0 : -1.0;
    } else {
      m.left_leg = 0;
      m.right_leg = 0;
      m.reward = -0.05 - Math.hypot(m.x, m.y) * 0.1;
    }

    m.t += 1;
    m.cum_reward += m.reward;
    m.history.push(m.cum_reward);
    if (m.history.length > 260) m.history.shift();

    return {
      t: m.t, x: m.x, y: m.y, vx: m.vx, vy: m.vy, angle: m.angle, omega: m.omega,
      left_leg: m.left_leg, right_leg: m.right_leg, action: m.action,
      reward: m.reward, cum_reward: m.cum_reward,
    };
  }

  // ---------------------------------------------------------------------------
  // Sparkline & Live Exhaust/Telemetry Spectrum Renderers
  // ---------------------------------------------------------------------------
  function drawSparkline(frames, currentIdx, manualHistory) {
    const w = sparkCanvas.width;
    const h = sparkCanvas.height;
    sparkCtx.clearRect(0, 0, w, h);

    const values = manualHistory || frames.map((f) => f.cum_reward);
    if (!values || values.length < 2) return;

    let minV = Infinity;
    let maxV = -Infinity;
    for (const v of values) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const span = Math.max(1e-3, maxV - minV);

    // Zero reference line
    if (minV < 0 && maxV > 0) {
      const zy = h - ((0 - minV) / span) * (h - 8) - 4;
      sparkCtx.strokeStyle = 'rgba(255,255,255,0.12)';
      sparkCtx.lineWidth = 1;
      sparkCtx.beginPath();
      sparkCtx.moveTo(0, zy);
      sparkCtx.lineTo(w, zy);
      sparkCtx.stroke();
    }

    sparkCtx.strokeStyle = '#ff9c42';
    sparkCtx.lineWidth = 1.6;
    sparkCtx.beginPath();
    const limit = manualHistory ? values.length : Math.max(2, currentIdx + 1);
    for (let i = 0; i < limit; i++) {
      const px = (i / (values.length - 1)) * w;
      const py = h - ((values[i] - minV) / span) * (h - 8) - 4;
      if (i === 0) sparkCtx.moveTo(px, py);
      else sparkCtx.lineTo(px, py);
    }
    sparkCtx.stroke();
  }

  function drawSpectrum(elapsed, frame, throttle) {
    const w = specCanvas.width;
    const h = specCanvas.height;
    specCtx.clearRect(0, 0, w, h);

    const bars = state.spectrumBars;
    const speedMag = Math.hypot(frame.vx, frame.vy);
    const omegaMag = Math.abs(frame.omega);
    const groundImpinge = Math.max(0, 1.0 - frame.y / 0.65);

    const bw = w / bars.length;
    for (let i = 0; i < bars.length; i++) {
      const fn = i / bars.length;
      const target =
        throttle * (0.35 + 0.55 * Math.exp(-Math.pow((fn - 0.25) * 3.0, 2))) +
        speedMag * 0.28 * Math.sin(elapsed * 14 + i * 0.7) * 0.5 +
        omegaMag * 0.16 +
        groundImpinge * throttle * 0.35 * (0.5 + 0.5 * Math.sin(elapsed * 32 + i * 1.4)) +
        0.04;
      bars[i] += (Math.min(1, Math.max(0.03, target)) - bars[i]) * 0.22;

      const bh = bars[i] * (h - 6);
      const hue = 18 + (1 - fn) * 32 + throttle * 16;
      specCtx.fillStyle = throttle > 0.15
        ? `hsla(${hue}, 96%, ${52 + bars[i] * 26}%, 0.92)`
        : `rgba(94, 200, 255, ${0.35 + bars[i] * 0.55})`;
      specCtx.fillRect(i * bw + 1, h - bh - 2, bw - 2.5, bh);
    }

    // Blackbody temperature indicator cursor (1200K idle -> ~3550K full burn)
    const tempK = Math.round(1200 + throttle * 2150 + groundImpinge * throttle * 260);
    tempReadoutEl.textContent = throttle > 0.05 ? `${tempK} K` : 'IDLE';
    const pct = Math.min(98, Math.max(2, ((tempK - 1200) / 2600) * 100));
    bbCursorEl.style.left = `${pct}%`;
  }

  // ---------------------------------------------------------------------------
  // Main Render Loop
  // ---------------------------------------------------------------------------
  const clock = new THREE.Clock();
  const tmpVec = new THREE.Vector3();
  const tmpDir = new THREE.Vector3();
  let lastSparkUpdate = 0;

  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, clock.getDelta());
    const elapsed = clock.elapsedTime;

    let frame;
    let run = scenarios[state.activeKey];

    if (state.manualMode) {
      frame = stepManualPhysics(dt);
    } else {
      const frames = run.frames;
      if (state.playing) {
        state.frameFloat += dt * 30 * state.speed;
        if (state.frameFloat >= frames.length - 1) {
          if (state.loop) {
            state.frameFloat = 0;
            particles.clear();
          } else {
            state.frameFloat = frames.length - 1;
            state.playing = false;
            playPauseBtn.textContent = 'PLAY';
          }
        }
      }
      const idx = Math.min(frames.length - 1, Math.max(0, Math.floor(state.frameFloat)));
      frame = frames[idx];
      scrubberEl.value = idx;
      frameCounterEl.textContent = `${idx + 1} / ${frames.length}`;
    }

    // Map LunarLander coordinates onto elevated circular pad
    const wx = frame.x * WORLD_X_SCALE;
    const wy = PAD_TOP_Y + Math.max(0, frame.y) * WORLD_Y_SCALE;
    rocket.rocketRoot.position.set(wx, wy, 0);
    rocket.rocketRoot.rotation.z = frame.angle;

    // Smooth landing leg deployment on approach/contact
    const targetLeg = (frame.left_leg > 0 || frame.right_leg > 0 || frame.y < 0.72) ? 1.0 : 0.08;
    state.legDeploy += (targetLeg - state.legDeploy) * Math.min(1, dt * 4.5);
    for (const pivot of rocket.landingLegs) {
      // Pivot rotates outward when deploying
      pivot.rotation.z = THREE.MathUtils.lerp(-0.92, 0.24, state.legDeploy);
    }

    // Grid fin subtle aero deflection
    for (let i = 0; i < rocket.gridFins.length; i++) {
      rocket.gridFins[i].rotation.z = THREE.MathUtils.clamp(frame.omega * 0.35 + frame.vx * 0.12, -0.35, 0.35);
    }

    // Engine throttle & RCS smoothing
    const targetThrottle = frame.action === 2 ? 1.0 : (frame.y > 0.02 && (frame.action === 1 || frame.action === 3) ? 0.12 : 0.0);
    state.smoothedThrottle += (targetThrottle - state.smoothedThrottle) * Math.min(1, dt * 16);
    state.smoothedLeft += ((frame.action === 1 ? 1.0 : 0.0) - state.smoothedLeft) * Math.min(1, dt * 20);
    state.smoothedRight += ((frame.action === 3 ? 1.0 : 0.0) - state.smoothedRight) * Math.min(1, dt * 20);

    // Gimbal main engine bell smoothly
    const gimbalTarget = (frame.action === 1 ? 0.14 : frame.action === 3 ? -0.14 : 0) + THREE.MathUtils.clamp(frame.omega * 0.08, -0.12, 0.12);
    rocket.gimbalPivot.rotation.z = THREE.MathUtils.lerp(rocket.gimbalPivot.rotation.z, gimbalTarget, 0.25);

    // Update volumetric ray-marched exhaust plume & vapor cone shaders
    rocket.plumeMat.uniforms.uTime.value = elapsed;
    rocket.plumeMat.uniforms.uThrottle.value = state.smoothedThrottle;
    rocket.plumeMesh.visible = state.smoothedThrottle > 0.02;

    const speedMag = Math.hypot(frame.vx, frame.vy);
    const vaporStrength = fx.vapor.checked
      ? Math.min(1.0, state.smoothedThrottle * 0.85 + speedMag * 0.55)
      : 0.0;
    rocket.vaporMat.uniforms.uTime.value = elapsed;
    rocket.vaporMat.uniforms.uIntensity.value = vaporStrength;
    rocket.vaporMesh.visible = vaporStrength > 0.02;

    rocket.throatMat.opacity = state.smoothedThrottle * 0.95;
    const flicker = 0.88 + 0.16 * Math.sin(elapsed * 53) * Math.cos(elapsed * 29);
    rocket.engineLight.intensity = state.smoothedThrottle * 48.0 * flicker;

    // Update RCS shader jets
    rocket.rcsLeftMat.uniforms.uTime.value = elapsed;
    rocket.rcsLeftMat.uniforms.uStrength.value = state.smoothedLeft;
    rocket.rcsRightMat.uniforms.uTime.value = elapsed;
    rocket.rcsRightMat.uniforms.uStrength.value = state.smoothedRight;

    // Emit GPU particles from engine nozzle & RCS pods
    rocket.gimbalPivot.getWorldPosition(tmpVec);
    tmpDir.set(0, -1, 0).applyQuaternion(rocket.gimbalPivot.getWorldQuaternion(new THREE.Quaternion())).normalize();
    tmpVec.addScaledVector(tmpDir, 1.75);
    particles.emitEngine(tmpVec, tmpDir, state.smoothedThrottle, dt, Math.max(0, wy - PAD_TOP_Y));

    if (state.smoothedLeft > 0.3) {
      const rcsPos = new THREE.Vector3(-1.65, 12.6, 0).applyMatrix4(rocket.rocketRoot.matrixWorld);
      const rcsDir = new THREE.Vector3(-1, 0, 0).applyQuaternion(rocket.rocketRoot.quaternion).normalize();
      particles.emitRcs(rcsPos, rcsDir, dt);
    }
    if (state.smoothedRight > 0.3) {
      const rcsPos = new THREE.Vector3(1.65, 12.6, 0).applyMatrix4(rocket.rocketRoot.matrixWorld);
      const rcsDir = new THREE.Vector3(1, 0, 0).applyQuaternion(rocket.rocketRoot.quaternion).normalize();
      particles.emitRcs(rcsPos, rcsDir, dt);
    }
    particles.update(dt);

    // Update sky dome volumetric clouds + engine fire underglow + god rays
    sky.skyMat.uniforms.uTime.value = elapsed;
    sky.skyMat.uniforms.uEngineGlow.value = state.smoothedThrottle;
    sky.skyMat.uniforms.uEnginePos.value.copy(tmpVec);
    sky.rayMat.uniforms.uTime.value = elapsed;
    sky.godRayGroup.lookAt(camera.position);

    // Pulse perimeter pad beacons & nose strobe
    for (const b of pad.beacons) {
      const on = Math.sin(elapsed * 4.2 + b.userData.phase) > -0.25;
      b.material.color.setHex(
        b.userData.isAmber ? (on ? 0xffb347 : 0x5c3610) : (on ? 0xff4538 : 0x4f1210)
      );
    }
    rocket.noseBeacon.material.color.setHex(Math.sin(elapsed * 6.5) > 0.2 ? 0xff3b30 : 0x4d1010);

    // Dynamic camera presets
    if (state.cameraPreset === 'engine') {
      const tgt = new THREE.Vector3(wx, wy + 2.6, 0);
      const desiredPos = new THREE.Vector3(wx + 9.5, wy + 1.8, 13.5);
      camera.position.lerp(desiredPos, 0.08);
      controls.target.lerp(tgt, 0.12);
    } else if (state.cameraPreset === 'chase') {
      const tgt = new THREE.Vector3(wx, wy + 6.5, 0);
      const desiredPos = new THREE.Vector3(wx * 0.7 + 16, Math.max(PAD_TOP_Y + 6, wy + 8.5), 26);
      camera.position.lerp(desiredPos, 0.06);
      controls.target.lerp(tgt, 0.1);
    } else if (state.cameraPreset === 'orbit') {
      state.orbitAngle += dt * 0.22;
      const r = 34;
      camera.position.set(Math.cos(state.orbitAngle) * r, PAD_TOP_Y + 12.5, Math.sin(state.orbitAngle) * r);
      controls.target.lerp(new THREE.Vector3(wx * 0.4, Math.max(PAD_TOP_Y + 4.5, wy * 0.65), 0), 0.08);
    }
    controls.update();

    // Update HUD readouts
    obsStepEl.textContent = `t=${frame.t}`;
    obsEls[0].textContent = frame.x.toFixed(3);
    obsEls[1].textContent = frame.y.toFixed(3);
    obsEls[2].textContent = frame.vx.toFixed(3);
    obsEls[3].textContent = frame.vy.toFixed(3);
    obsEls[4].textContent = frame.angle.toFixed(3);
    obsEls[5].textContent = frame.omega.toFixed(3);
    obsEls[6].textContent = String(Math.round(frame.left_leg));
    obsEls[7].textContent = String(Math.round(frame.right_leg));

    actionPillEl.textContent = ACTION_NAMES[frame.action] || 'NONE';
    actionPillEl.className = `action-pill act-${frame.action}`;
    stepRewardEl.textContent = frame.reward.toFixed(2);
    cumRewardEl.textContent = frame.cum_reward.toFixed(1);

    // Status badge
    if (state.manualMode) {
      statusBadgeEl.textContent = 'MANUAL';
      statusBadgeEl.className = 'badge badge-flight';
    } else if (run.hovered && frame.t > 20) {
      statusBadgeEl.textContent = 'HOVER HACK';
      statusBadgeEl.className = 'badge badge-hover';
    } else if (frame.y <= 0.01 && run.landed) {
      statusBadgeEl.textContent = 'LANDED';
      statusBadgeEl.className = 'badge badge-landed';
    } else if (frame.y <= 0.01 && !run.landed) {
      statusBadgeEl.textContent = 'CRASHED';
      statusBadgeEl.className = 'badge badge-crashed';
    } else {
      statusBadgeEl.textContent = 'IN FLIGHT';
      statusBadgeEl.className = 'badge badge-flight';
    }

    // Update canvases
    if (elapsed - lastSparkUpdate > 0.06) {
      drawSparkline(run.frames, Math.floor(state.frameFloat), state.manualMode ? state.manual.history : null);
      lastSparkUpdate = elapsed;
    }
    drawSpectrum(elapsed, frame, state.smoothedThrottle);

    renderer.render(scene, camera);
  }

  animate();
}

initApp();
