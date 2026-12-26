/**
 * Procedural Terrain Module:
 * 1. Ridged multifractal base heightmap flattened cleanly around the elevated pad apron
 * 2. Real droplet-based Hydraulic Erosion pass (`erodeHeightmap`) carving gullies & depositing sediment
 * 3. Geometry Clipmaps (nested concentric LOD rings covering near-to-horizon seamlessly)
 * 4. Custom GLSL Texture Splatting shader blending 4 procedural PBR layers
 *    (scorched gravel, stratified cliff rock, eroded sediment silt, alpine dust)
 *    by height, surface slope, and erosion deposition map.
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
  let amp = 0.56;
  let freq = 0.0135;
  let prev = 1.0;
  for (let i = 0; i < 5; i++) {
    let n = vnoise2(x * freq, z * freq);
    n = 1.0 - Math.abs(n * 2.0 - 1.0);
    n = n * n;
    sum += n * amp * prev;
    prev = Math.min(1.0, Math.max(0.18, n * 1.4));
    freq *= 2.12;
    amp *= 0.48;
  }
  return sum;
}

/**
 * Generates base ridged multifractal heightmap and runs real droplet-based
 * hydraulic erosion (particle velocity, inertia, carrying capacity, sediment deposit).
 */
export function generateErodedTerrainData(size = 160, worldSpan = 520, droplets = 14000) {
  const heights = new Float32Array(size * size);
  const sedimentMap = new Float32Array(size * size);
  const half = worldSpan * 0.5;
  const cellToWorld = worldSpan / (size - 1);

  for (let gz = 0; gz < size; gz++) {
    const wz = gz * cellToWorld - half;
    for (let gx = 0; gx < size; gx++) {
      const wx = gx * cellToWorld - half;
      const dist = Math.hypot(wx, wz);
      const blend = Math.min(1, Math.max(0, (dist - 24) / 46));
      const smooth = blend * blend * (3 - 2 * blend);
      const ridge = ridgedFbm(wx + 23.4, wz - 51.8);
      heights[gz * size + gx] = smooth * (ridge * 48.0 - 1.8) - (1 - smooth) * 0.25;
    }
  }

  erodeHeightmap(heights, sedimentMap, size, droplets, cellToWorld, half);

  // Re-enforce flat pad apron after erosion so support piers always sit flush
  for (let gz = 0; gz < size; gz++) {
    const wz = gz * cellToWorld - half;
    for (let gx = 0; gx < size; gx++) {
      const wx = gx * cellToWorld - half;
      const dist = Math.hypot(wx, wz);
      if (dist < 26) {
        const idx = gz * size + gx;
        const t = Math.min(1, Math.max(0, (dist - 19) / 7));
        const s = t * t * (3 - 2 * t);
        heights[idx] = heights[idx] * s - 0.25 * (1 - s);
      }
    }
  }

  return { size, worldSpan, heights, sedimentMap };
}

/**
 * Droplet-based hydraulic erosion pass (Hans Beyer / Sebastian Lague style).
 */
export function erodeHeightmap(heights, sedimentMap, size, numDroplets, cellToWorld, half) {
  const rand = mulberry32(202612);
  const inertia = 0.08;
  const sedimentCapacityFactor = 3.8;
  const minSedimentCapacity = 0.02;
  const erodeSpeed = 0.28;
  const depositSpeed = 0.32;
  const evaporateSpeed = 0.025;
  const gravity = 4.0;
  const maxLifetime = 36;

  function sampleHeightAndGrad(posX, posZ) {
    const cx = Math.floor(posX);
    const cz = Math.floor(posZ);
    const u = posX - cx;
    const v = posZ - cz;

    const i00 = cz * size + cx;
    const h00 = heights[i00];
    const h10 = heights[i00 + 1];
    const h01 = heights[i00 + size];
    const h11 = heights[i00 + size + 1];

    const gx = (h10 - h00) * (1 - v) + (h11 - h01) * v;
    const gz = (h01 - h00) * (1 - u) + (h11 - h10) * u;
    const h = h00 * (1 - u) * (1 - v) + h10 * u * (1 - v) + h01 * (1 - u) * v + h11 * u * v;
    return { h, gx, gz, cx, cz, u, v };
  }

  for (let d = 0; d < numDroplets; d++) {
    let posX = 2 + rand() * (size - 4);
    let posZ = 2 + rand() * (size - 4);

    // Skip spawning directly inside the concrete pad apron
    const wx0 = posX * cellToWorld - half;
    const wz0 = posZ * cellToWorld - half;
    if (wx0 * wx0 + wz0 * wz0 < 23 * 23) continue;

    let dirX = 0;
    let dirZ = 0;
    let speed = 1.0;
    let water = 1.0;
    let sediment = 0.0;

    for (let step = 0; step < maxLifetime; step++) {
      if (posX < 2 || posX >= size - 3 || posZ < 2 || posZ >= size - 3) break;

      const s = sampleHeightAndGrad(posX, posZ);
      dirX = dirX * inertia - s.gx * (1 - inertia);
      dirZ = dirZ * inertia - s.gz * (1 - inertia);

      const len = Math.hypot(dirX, dirZ);
      if (len < 1e-5) break;
      dirX /= len;
      dirZ /= len;

      const newX = posX + dirX;
      const newZ = posZ + dirZ;
      if (newX < 1 || newX >= size - 2 || newZ < 1 || newZ >= size - 2) break;

      const newS = sampleHeightAndGrad(newX, newZ);
      const deltaH = newS.h - s.h;
      const capacity = Math.max(-deltaH * speed * water * sedimentCapacityFactor, minSedimentCapacity);

      const i00 = s.cz * size + s.cx;
      const w00 = (1 - s.u) * (1 - s.v);
      const w10 = s.u * (1 - s.v);
      const w01 = (1 - s.u) * s.v;
      const w11 = s.u * s.v;

      if (sediment > capacity || deltaH > 0) {
        const deposit = deltaH > 0
          ? Math.min(deltaH, sediment)
          : (sediment - capacity) * depositSpeed;
        sediment -= deposit;

        heights[i00] += deposit * w00;
        heights[i00 + 1] += deposit * w10;
        heights[i00 + size] += deposit * w01;
        heights[i00 + size + 1] += deposit * w11;

        sedimentMap[i00] += deposit * w00;
        sedimentMap[i00 + 1] += deposit * w10;
        sedimentMap[i00 + size] += deposit * w01;
        sedimentMap[i00 + size + 1] += deposit * w11;
      } else {
        const erode = Math.min((capacity - sediment) * erodeSpeed, -deltaH);
        heights[i00] -= erode * w00;
        heights[i00 + 1] -= erode * w10;
        heights[i00 + size] -= erode * w01;
        heights[i00 + size + 1] -= erode * w11;
        sediment += erode;
      }

      speed = Math.sqrt(Math.max(0.05, speed * speed - deltaH * gravity));
      water *= 1.0 - evaporateSpeed;
      posX = newX;
      posZ = newZ;
    }
  }
}

function sampleFieldBilinear(field, size, worldSpan, wx, wz) {
  const half = worldSpan * 0.5;
  const fx = ((wx + half) / worldSpan) * (size - 1);
  const fz = ((wz + half) / worldSpan) * (size - 1);
  const cx = Math.min(size - 2, Math.max(0, Math.floor(fx)));
  const cz = Math.min(size - 2, Math.max(0, Math.floor(fz)));
  const u = Math.min(1, Math.max(0, fx - cx));
  const v = Math.min(1, Math.max(0, fz - cz));
  const i00 = cz * size + cx;
  const v00 = field[i00];
  const v10 = field[i00 + 1];
  const v01 = field[i00 + size];
  const v11 = field[i00 + size + 1];
  return v00 * (1 - u) * (1 - v) + v10 * u * (1 - v) + v01 * (1 - u) * v + v11 * u * v;
}

/**
 * Builds a custom GLSL texture-splatting ShaderMaterial blending 4 procedural rock/silt/gravel/dust
 * layers using elevation, surface slope, and hydraulic erosion sediment deposition.
 */
function createTextureSplattingMaterial(THREE, sunDir) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSunDir: { value: sunDir.clone().normalize() },
      uFogColor: { value: new THREE.Color('#28252b') },
      uFogDensity: { value: 0.0036 },
      uEngineGlow: { value: 0.0 },
      uEnginePos: { value: new THREE.Vector3(0, 10, 0) },
    },
    vertexShader: /* glsl */ `
      attribute float aSediment;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying float vSediment;
      varying float vDist;

      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vSediment = aSediment;
        vDist = length(wp.xyz - cameraPosition);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunDir;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform float uEngineGlow;
      uniform vec3 uEnginePos;

      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying float vSediment;
      varying float vDist;

      float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }

      float noise2(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = hash21(i);
        float b = hash21(i + vec2(1.0, 0.0));
        float c = hash21(i + vec2(0.0, 1.0));
        float d = hash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
      }

      float fbm(vec2 p) {
        float v = 0.0;
        float a = 0.5;
        for (int i = 0; i < 4; i++) {
          v += a * noise2(p);
          p *= 2.07;
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 N = normalize(vWorldNormal);
        float slope = 1.0 - clamp(N.y, 0.0, 1.0);
        float height = vWorldPos.y;
        float distPad = length(vWorldPos.xz);

        // Micro-detail procedural noise for each splatted layer
        float nGravel = fbm(vWorldPos.xz * 0.42);
        float nStrata = sin(height * 1.15 + fbm(vWorldPos.xz * 0.08) * 3.8) * 0.5 + 0.5;
        float nSilt = fbm(vWorldPos.xz * 0.19 + 11.7);
        float nDust = fbm(vWorldPos.xz * 0.09 - 7.3);

        // 4 Splat layers
        vec3 layerGravel = mix(vec3(0.14, 0.13, 0.13), vec3(0.24, 0.21, 0.19), nGravel);
        vec3 layerCliff = mix(vec3(0.16, 0.14, 0.15), vec3(0.35, 0.28, 0.24), nStrata);
        vec3 layerSediment = mix(vec3(0.34, 0.26, 0.20), vec3(0.49, 0.37, 0.28), nSilt);
        vec3 layerAlpine = mix(vec3(0.38, 0.35, 0.33), vec3(0.54, 0.48, 0.44), nDust);

        // Splat weights from slope, height, and hydraulic erosion sediment deposition
        float wCliff = smoothstep(0.14, 0.44, slope);
        float wSediment = clamp(vSediment * 2.8, 0.0, 1.0) * (1.0 - wCliff * 0.65);
        float wAlpine = smoothstep(14.0, 32.0, height) * (1.0 - wCliff * 0.5);

        vec3 albedo = layerGravel;
        albedo = mix(albedo, layerSediment, wSediment * 0.85);
        albedo = mix(albedo, layerAlpine, wAlpine * 0.72);
        albedo = mix(albedo, layerCliff, wCliff * 0.92);

        // Scorched dark blast dust halo directly beneath the elevated circular pad
        float scorch = smoothstep(28.0, 8.0, distPad);
        albedo = mix(albedo, vec3(0.08, 0.07, 0.07), scorch * 0.7);

        // Micro normal perturbation
        vec3 microN = normalize(N + vec3(nGravel - 0.5, 0.0, nSilt - 0.5) * 0.16);
        float ndl = max(0.0, dot(microN, normalize(uSunDir)));
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 H = normalize(normalize(uSunDir) + V);
        float spec = pow(max(0.0, dot(microN, H)), 18.0) * (0.04 + wCliff * 0.06);

        vec3 ambient = mix(vec3(0.08, 0.09, 0.13), vec3(0.19, 0.16, 0.15), microN.y * 0.5 + 0.5);
        vec3 color = albedo * (ambient + vec3(1.18, 0.78, 0.48) * ndl * 1.15) + vec3(1.0, 0.78, 0.55) * spec;

        // Warm engine exhaust bounce illumination across terrain & gullies
        float dEng = length(vWorldPos - uEnginePos);
        float engAtten = 1.0 / (1.0 + dEng * dEng * 0.0022);
        color += albedo * vec3(1.0, 0.45, 0.12) * uEngineGlow * engAtten * 2.2;

        // Exponential atmospheric haze matching Rayleigh horizon
        float fogFactor = 1.0 - exp(-pow(vDist * uFogDensity, 1.45));
        color = mix(color, uFogColor, clamp(fogFactor, 0.0, 0.94));

        gl_FragColor = vec4(color, 1.0);
      }
    `,
  });
}

/**
 * Builds concentric Geometry Clipmap LOD rings centered on the elevated circular pad:
 * - Ring 0 (inner high-detail): [-64..64]
 * - Ring 1 (mid-detail hollow ring): [-128..128]
 * - Ring 2 (outer horizon hollow ring): [-256..256]
 */
export function buildClipmapTerrain(THREE, scene, sunDir) {
  const terrainData = generateErodedTerrainData(160, 520, 14000);
  const { size, worldSpan, heights, sedimentMap } = terrainData;
  const mat = createTextureSplattingMaterial(THREE, sunDir);
  const group = new THREE.Group();

  const rings = [
    { outer: 68, inner: 0, segs: 96 },
    { outer: 142, inner: 64, segs: 84 },
    { outer: 256, inner: 136, segs: 68 },
  ];

  for (let rIdx = 0; rIdx < rings.length; rIdx++) {
    const { outer, inner, segs } = rings[rIdx];
    const span = outer * 2;
    const geo = new THREE.PlaneGeometry(span, span, segs, segs);
    geo.rotateX(-Math.PI / 2);

    const pos = geo.attributes.position;
    const sedAttr = new Float32Array(pos.count);

    for (let i = 0; i < pos.count; i++) {
      const wx = pos.getX(i);
      const wz = pos.getZ(i);
      const h = sampleFieldBilinear(heights, size, worldSpan, wx, wz);
      const sed = sampleFieldBilinear(sedimentMap, size, worldSpan, wx, wz);
      // Tiny outer-ring vertical skirt offset avoids z-fighting at clipmap seams
      pos.setY(i, h - rIdx * 0.06);
      sedAttr[i] = sed;
    }

    // Cull triangles fully inside the inner clipmap hole for true hollow LOD rings
    if (inner > 0 && geo.index) {
      const src = geo.index.array;
      const kept = [];
      const hole = inner - 1.5;
      for (let i = 0; i < src.length; i += 3) {
        const a = src[i];
        const b = src[i + 1];
        const c = src[i + 2];
        const inA = Math.abs(pos.getX(a)) < hole && Math.abs(pos.getZ(a)) < hole;
        const inB = Math.abs(pos.getX(b)) < hole && Math.abs(pos.getZ(b)) < hole;
        const inC = Math.abs(pos.getX(c)) < hole && Math.abs(pos.getZ(c)) < hole;
        if (!(inA && inB && inC)) {
          kept.push(a, b, c);
        }
      }
      geo.setIndex(kept);
    }

    geo.setAttribute('aSediment', new THREE.BufferAttribute(sedAttr, 1));
    geo.computeVertexNormals();

    const mesh = new THREE.Mesh(geo, mat);
    mesh.receiveShadow = true;
    mesh.name = `Terrain_Clipmap_LOD${rIdx}`;
    group.add(mesh);
  }

  scene.add(group);
  return { group, material: mat, terrainData };
}
