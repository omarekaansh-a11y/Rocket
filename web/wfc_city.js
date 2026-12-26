/**
 * Procedural Launch-Complex / Distant City Module:
 * 1. Real Wave Function Collapse (WFC) entropy-based constraint solver generating
 *    a coherent sector layout (road, plaza, tank_farm, tower_mid, tower_high, cooling).
 * 2. Custom GLSL Ray-Box Interior Mapping parallax shader on tower facades revealing
 *    3D recessed rooms, floor slabs, ceilings, and warm/cool lit interiors from any angle!
 */

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Tile definitions for the WFC launch-complex / skyline grid
const TILES = {
  ROAD: 0,
  PLAZA: 1,
  TANK: 2,
  MID_TOWER: 3,
  HIGH_TOWER: 4,
  COOLING: 5,
};

const ALL_TILES = [0, 1, 2, 3, 4, 5];

// Symmetric adjacency rules: which neighbor tiles may sit next to each tile
const ADJACENCY = {
  [TILES.ROAD]: [TILES.ROAD, TILES.PLAZA, TILES.MID_TOWER, TILES.HIGH_TOWER, TILES.TANK, TILES.COOLING],
  [TILES.PLAZA]: [TILES.ROAD, TILES.PLAZA, TILES.MID_TOWER, TILES.HIGH_TOWER],
  [TILES.TANK]: [TILES.ROAD, TILES.TANK, TILES.COOLING],
  [TILES.MID_TOWER]: [TILES.ROAD, TILES.PLAZA, TILES.MID_TOWER, TILES.HIGH_TOWER],
  [TILES.HIGH_TOWER]: [TILES.PLAZA, TILES.MID_TOWER, TILES.HIGH_TOWER],
  [TILES.COOLING]: [TILES.ROAD, TILES.TANK, TILES.COOLING],
};

const TILE_WEIGHTS = {
  [TILES.ROAD]: 1.4,
  [TILES.PLAZA]: 1.2,
  [TILES.TANK]: 1.0,
  [TILES.MID_TOWER]: 2.2,
  [TILES.HIGH_TOWER]: 1.8,
  [TILES.COOLING]: 0.9,
};

/**
 * Entropy-based Wave Function Collapse solver on a cols x rows grid.
 */
export function solveWaveFunctionCollapse(cols = 14, rows = 6, seed = 4096) {
  const rand = mulberry32(seed);
  const grid = Array.from({ length: cols * rows }, () => new Set(ALL_TILES));
  const idx = (x, y) => y * cols + x;

  function propagate(startX, startY) {
    const queue = [[startX, startY]];
    while (queue.length > 0) {
      const [cx, cy] = queue.shift();
      const allowedFromCurrent = new Set();
      for (const t of grid[idx(cx, cy)]) {
        for (const n of ADJACENCY[t]) allowedFromCurrent.add(n);
      }
      const dirs = [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ];
      for (const [dx, dy] of dirs) {
        const nx = cx + dx;
        const ny = cy + dy;
        if (nx < 0 || nx >= cols || ny < 0 || ny >= rows) continue;
        const nSet = grid[idx(nx, ny)];
        let changed = false;
        for (const val of Array.from(nSet)) {
          if (!allowedFromCurrent.has(val)) {
            nSet.delete(val);
            changed = true;
          }
        }
        if (nSet.size === 0) {
          // Graceful contradiction recovery
          nSet.add(TILES.PLAZA);
        } else if (changed) {
          queue.push([nx, ny]);
        }
      }
    }
  }

  for (let iter = 0; iter < cols * rows; iter++) {
    let minEntropy = Infinity;
    let candidates = [];
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const sz = grid[idx(x, y)].size;
        if (sz <= 1) continue;
        const jitter = rand() * 0.05;
        if (sz + jitter < minEntropy) {
          minEntropy = sz + jitter;
          candidates = [[x, y]];
        } else if (Math.abs(sz - Math.floor(minEntropy)) < 0.1) {
          candidates.push([x, y]);
        }
      }
    }
    if (candidates.length === 0) break;

    const [px, py] = candidates[Math.floor(rand() * candidates.length)];
    const options = Array.from(grid[idx(px, py)]);
    let totalW = 0;
    for (const o of options) totalW += TILE_WEIGHTS[o] || 1;
    let pick = rand() * totalW;
    let chosen = options[0];
    for (const o of options) {
      pick -= TILE_WEIGHTS[o] || 1;
      if (pick <= 0) {
        chosen = o;
        break;
      }
    }

    grid[idx(px, py)] = new Set([chosen]);
    propagate(px, py);
  }

  return grid.map((s) => Array.from(s)[0]);
}

/**
 * Custom GLSL Ray-Box Interior Mapping shader!
 * Projects the camera view ray into virtual 3D room cells behind each facade quad,
 * drawing recessed ceilings, floors, side walls, window mullions, and warm/cool lit rooms.
 */
export function createInteriorMappingMaterial(THREE) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uFogColor: { value: new THREE.Color('#28252b') },
      uFogDensity: { value: 0.0036 },
      uSunDir: { value: new THREE.Vector3(-0.62, 0.24, -0.75).normalize() },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec2 vUv;
      varying float vDist;
      varying float vFloorScale;

      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        // Support vertical scale aspect so rooms stay realistic proportions
        vec3 colY = modelMatrix[1].xyz;
        vFloorScale = max(4.0, length(colY) * 0.48);
        vWorldPos = worldPos.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vDist = length(worldPos.xyz - cameraPosition);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform vec3 uSunDir;

      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec2 vUv;
      varying float vDist;
      varying float vFloorScale;

      float hash21(vec2 p) {
        p = fract(p * vec2(234.34, 435.345));
        p += dot(p, p + 34.23);
        return fract(p.x * p.y);
      }

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(vWorldPos - cameraPosition);

        // Roof cap: dark architectural concrete/steel
        if (N.y > 0.7) {
          vec3 roofCol = vec3(0.08, 0.09, 0.12);
          float fogR = 1.0 - exp(-pow(vDist * uFogDensity, 1.45));
          gl_FragColor = vec4(mix(roofCol, uFogColor, clamp(fogR, 0.0, 0.92)), 1.0);
          return;
        }

        // Build tangent frame on the vertical building facade
        vec3 up = vec3(0.0, 1.0, 0.0);
        vec3 T = normalize(cross(up, N));
        vec3 B = up;

        // Tile facade into virtual room grid
        vec2 gridScale = vec2(4.0, vFloorScale);
        vec2 p = vUv * gridScale;
        vec2 roomId = floor(p);
        vec2 local = fract(p);

        // Subtle exterior architectural mullions / structural columns
        float frame = step(0.07, local.x) * step(local.x, 0.93) * step(0.11, local.y) * step(local.y, 0.89);

        float rnd = hash21(roomId + floor(vWorldPos.xz * 0.12));
        float lit = step(0.46, rnd);
        float warm = step(0.32, hash21(roomId * 3.17 + 2.4));

        // Ray-box intersection inside the virtual room cube [0..1]x[0..1]x[0..1]
        vec3 rd = vec3(dot(V, T), dot(V, B), dot(V, -N));
        vec3 ro = vec3(local, 0.001);
        vec3 invRd = 1.0 / (rd + vec3(1e-4) * sign(rd + 1e-5));

        vec3 tMax = (step(0.0, rd) - ro) * invRd;
        float tHit = min(min(tMax.x, tMax.y), (1.0 - ro.z) * invRd.z);
        vec3 hit = ro + rd * max(0.0, tHit);

        vec3 roomBase = mix(vec3(0.03, 0.04, 0.06), vec3(0.14, 0.15, 0.18), lit);
        vec3 emitTint = warm > 0.5 ? vec3(1.0, 0.72, 0.42) : vec3(0.58, 0.82, 1.0);

        // Shade back wall, ceiling glow, and floor slab differently for 3D parallax depth
        vec3 wallCol = roomBase;
        if (hit.z > 0.96) {
          // Back wall
          wallCol = mix(roomBase, emitTint * 0.85, lit * (0.45 + 0.55 * hit.y));
        } else if (hit.y > 0.96) {
          // Ceiling light strip
          float lamp = smoothstep(0.25, 0.05, length(hit.xz - vec2(0.5, 0.45)));
          wallCol = mix(roomBase, emitTint * 1.45, lit * (0.25 + 0.75 * lamp));
        } else if (hit.y < 0.04) {
          // Floor slab darker
          wallCol = mix(roomBase * 0.65, emitTint * 0.25, lit * 0.35);
        } else {
          // Side wall
          wallCol = mix(roomBase * 0.85, emitTint * 0.55, lit * 0.55);
        }

        // Exterior glass Fresnel reflection of the warm horizon/sky
        float fresnel = pow(1.0 - clamp(abs(dot(N, -V)), 0.0, 1.0), 3.0);
        vec3 glassRefl = vec3(0.42, 0.34, 0.32) * fresnel * 0.7;

        float ndl = max(0.0, dot(N, normalize(uSunDir)));
        vec3 facadeSteel = vec3(0.11, 0.13, 0.17) * (0.65 + ndl * 0.65);

        vec3 col = mix(facadeSteel, wallCol + glassRefl, frame);

        // Atmospheric Rayleigh haze distance blend
        float fogFactor = 1.0 - exp(-pow(vDist * uFogDensity, 1.45));
        col = mix(col, uFogColor, clamp(fogFactor, 0.0, 0.92));

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}

/**
 * Generates the WFC industrial launch complex & distant skyline around the far horizon arc.
 */
export function buildWfcInteriorCity(THREE, scene, sunDir) {
  const cityGroup = new THREE.Group();
  const cols = 15;
  const rows = 5;
  const layout = solveWaveFunctionCollapse(cols, rows, 8821);
  const rand = mulberry32(8821);

  const interiorMat = createInteriorMappingMaterial(THREE);
  interiorMat.uniforms.uSunDir.value.copy(sunDir).normalize();

  const tankMat = new THREE.MeshStandardMaterial({
    color: '#c8cfd6',
    roughness: 0.38,
    metalness: 0.75,
  });
  const coolingMat = new THREE.MeshStandardMaterial({
    color: '#4f555e',
    roughness: 0.82,
    metalness: 0.18,
  });
  const beaconMat = new THREE.MeshBasicMaterial({ color: '#ff3b30' });
  const beaconGeo = new THREE.SphereGeometry(0.42, 6, 6);

  const arcCenterZ = -18;
  for (let r = 0; r < rows; r++) {
    const radius = 128 + r * 18;
    for (let c = 0; c < cols; c++) {
      const tile = layout[r * cols + c];
      if (tile === TILES.ROAD || tile === TILES.PLAZA) continue;

      const angle = -Math.PI * 0.82 + (c / (cols - 1)) * Math.PI * 0.64;
      const wx = Math.cos(angle) * radius;
      const wz = Math.sin(angle) * radius + arcCenterZ;

      if (tile === TILES.HIGH_TOWER || tile === TILES.MID_TOWER) {
        const w = 6.2 + rand() * 4.5;
        const d = 6.2 + rand() * 4.5;
        const h = tile === TILES.HIGH_TOWER ? 26 + rand() * 26 : 12 + rand() * 14;
        const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), interiorMat);
        mesh.position.set(wx, h * 0.5 - 1.5, wz);
        mesh.rotation.y = -angle + Math.PI * 0.5 + (rand() - 0.5) * 0.25;
        cityGroup.add(mesh);

        if (h > 34) {
          const b = new THREE.Mesh(beaconGeo, beaconMat);
          b.position.set(wx, h - 0.8, wz);
          cityGroup.add(b);
        }
      } else if (tile === TILES.TANK) {
        const tankR = 2.6 + rand() * 1.4;
        const tankH = 4.2 + rand() * 2.5;
        const tank = new THREE.Mesh(new THREE.CylinderGeometry(tankR, tankR, tankH, 16), tankMat);
        tank.position.set(wx, tankH * 0.5 - 1.0, wz);
        cityGroup.add(tank);
      } else if (tile === TILES.COOLING) {
        const pts = [
          new THREE.Vector2(4.2, 0),
          new THREE.Vector2(2.8, 6.5),
          new THREE.Vector2(2.6, 10.5),
          new THREE.Vector2(3.4, 14.5),
        ];
        const tower = new THREE.Mesh(new THREE.LatheGeometry(pts, 18), coolingMat);
        tower.position.set(wx, -1.2, wz);
        cityGroup.add(tower);
      }
    }
  }

  scene.add(cityGroup);
  return { cityGroup, interiorMat, layout };
}
