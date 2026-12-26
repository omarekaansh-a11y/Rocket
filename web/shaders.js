/**
 * Custom GLSL shaders for the 3D Rocket Landing Viewer:
 * 1. Ray-marched volumetric exhaust plume with Mach diamonds, turbulent advection & blackbody ramp
 * 2. Condensation / vapor shock cone shader
 * 3. Volumetric fBM clouds sky dome with Rayleigh/Mie sun scattering & engine fire underglow
 * 4. Volumetric radial god-ray light shafts
 * 5. RCS cold-gas nitrogen thruster jet shader
 */

const NOISE_GLSL = /* glsl */ `
float hash31(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}

float noise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);

  float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));

  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);
  float nxy0 = mix(nx00, nx10, f.y);
  float nxy1 = mix(nx01, nx11, f.y);
  return mix(nxy0, nxy1, f.z);
}

float fbm3(vec3 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise3(p);
    p = p * 2.03 + vec3(17.1, 31.7, 11.3);
    a *= 0.5;
  }
  return v;
}

vec3 blackbodyColor(float t) {
  // t in [0..1] from smoky crimson -> amber -> gold-white -> blue-white core
  vec3 c0 = vec3(0.18, 0.04, 0.01);
  vec3 c1 = vec3(0.95, 0.25, 0.04);
  vec3 c2 = vec3(1.00, 0.68, 0.18);
  vec3 c3 = vec3(1.00, 0.94, 0.78);
  vec3 c4 = vec3(0.76, 0.90, 1.00);
  if (t < 0.25) return mix(c0, c1, t / 0.25);
  if (t < 0.55) return mix(c1, c2, (t - 0.25) / 0.30);
  if (t < 0.82) return mix(c2, c3, (t - 0.55) / 0.27);
  return mix(c3, c4, (t - 0.82) / 0.18);
}
`;

/**
 * Ray-marched volumetric exhaust plume shader rendered on a local cone/cylinder volume
 * with Mach diamonds, turbulent fBM advection, and blackbody color ramp.
 */
export function createExhaustPlumeMaterial(THREE) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uThrottle: { value: 0 },
      uHeight: { value: 11.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      varying vec3 vNormalW;
      void main() {
        vLocalPos = position;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uThrottle;
      uniform float uHeight;
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      varying vec3 vNormalW;

      ${NOISE_GLSL}

      void main() {
        if (uThrottle <= 0.01) discard;

        // Convert camera position into object local space using inverse view/model approximation
        // Ray-march across the cone thickness directly along the view ray in local-ish coords
        vec3 viewDir = normalize(vWorldPos - cameraPosition);
        float ndotv = abs(dot(normalize(vNormalW), -viewDir));
        float edgeSoft = pow(clamp(ndotv, 0.0, 1.0), 0.72);

        // Normalized axial coordinate along plume (0 at nozzle exit -> 1 at tip)
        float h = clamp((-vLocalPos.y) / uHeight, 0.0, 1.0);
        float radial = length(vLocalPos.xz) / mix(0.68, 2.35, pow(h, 0.78));

        vec3 accumColor = vec3(0.0);
        float accumAlpha = 0.0;

        // 14-step volumetric ray march inward through the plume volume
        const int STEPS = 14;
        float stepLen = 0.14;
        vec3 p = vLocalPos;

        for (int i = 0; i < STEPS; i++) {
          float fi = float(i) / float(STEPS);
          float sampleH = clamp((-p.y) / uHeight, 0.0, 1.0);
          float maxR = mix(0.68, 2.45, pow(sampleH, 0.78));
          float rNorm = length(p.xz) / maxR;

          // Advected turbulent noise traveling downward rapidly
          vec3 np = vec3(p.x * 1.4, p.y * 0.75 + uTime * 22.0, p.z * 1.4);
          float n = fbm3(np);
          float warp = (n - 0.5) * 0.42 * (0.25 + sampleH);

          float coreMask = smoothstep(1.05, 0.0, rNorm + warp);
          float axialFade = smoothstep(0.0, 0.04, sampleH) * smoothstep(1.0, 0.15, sampleH);

          // Mach shock diamonds (standing compression cells near core)
          float machWave = pow(max(0.0, sin(sampleH * 28.0 - 0.4 - uTime * 10.0)), 6.0);
          float machMask = machWave * smoothstep(0.58, 0.0, rNorm) * smoothstep(0.75, 0.05, sampleH);

          float density = coreMask * axialFade * (0.55 + n * 0.85) * uThrottle;
          density += machMask * 1.35 * uThrottle;

          float temp = clamp(
            (1.0 - sampleH * 0.78) * 0.85 +
            (1.0 - rNorm) * 0.35 +
            machMask * 0.55 +
            (n - 0.5) * 0.18,
            0.0,
            1.0
          );

          vec3 col = blackbodyColor(temp) * (1.2 + machMask * 1.8 + (1.0 - sampleH) * 0.9);
          float a = density * 0.17 * (1.0 - fi * 0.35);

          accumColor += col * a * (1.0 - accumAlpha);
          accumAlpha += a * (1.0 - accumAlpha);

          // Step along inward ray bias
          p += vec3(-sign(p.x) * 0.06, -0.08, -sign(p.z) * 0.06) * stepLen * 5.0;
        }

        // Slight flicker driven by combustion instability
        float flicker = 0.9 + 0.1 * sin(uTime * 57.0) * cos(uTime * 31.0);
        accumColor *= flicker * edgeSoft;
        accumAlpha = clamp(accumAlpha * edgeSoft * 1.35, 0.0, 0.98);

        if (accumAlpha < 0.01) discard;
        gl_FragColor = vec4(accumColor, accumAlpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}

/**
 * Supersonic / condensation vapor shock cone shader synced to thrust & velocity.
 */
export function createVaporConeMaterial(THREE) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uIntensity;
      varying vec2 vUv;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;

      ${NOISE_GLSL}

      void main() {
        if (uIntensity <= 0.02) discard;
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        float fresnel = pow(1.0 - abs(dot(normalize(vNormalW), viewDir)), 1.6);
        float n = fbm3(vec3(vUv.x * 12.0, vUv.y * 5.0 + uTime * 3.8, uTime * 0.4));
        float band = smoothstep(0.0, 0.35, vUv.y) * smoothstep(1.0, 0.4, vUv.y);
        float alpha = band * (0.28 + 0.72 * n) * (0.35 + fresnel * 0.65) * uIntensity * 0.48;
        vec3 col = mix(vec3(0.75, 0.84, 0.96), vec3(1.0, 0.88, 0.72), 0.25 + 0.25 * n);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    side: THREE.DoubleSide,
  });
}

/**
 * RCS cold-gas nitrogen thruster jet shader.
 */
export function createRcsJetMaterial(THREE) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uStrength: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uStrength;
      varying vec2 vUv;
      ${NOISE_GLSL}
      void main() {
        if (uStrength <= 0.02) discard;
        float n = fbm3(vec3(vUv.x * 6.0, vUv.y * 10.0 - uTime * 28.0, 2.1));
        float axial = smoothstep(1.0, 0.85, vUv.y) * smoothstep(0.0, 0.65, vUv.y);
        float edge = 1.0 - abs(vUv.x - 0.5) * 2.0;
        float a = axial * smoothstep(0.0, 0.5, edge) * (0.45 + 0.75 * n) * uStrength;
        vec3 col = mix(vec3(0.68, 0.84, 1.0), vec3(0.98, 0.99, 1.0), axial);
        gl_FragColor = vec4(col * 1.15, clamp(a * 0.75, 0.0, 0.85));
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}

/**
 * Procedural GLSL sky dome with atmospheric scattering, low golden sun, and
 * multi-octave volumetric fBM clouds illuminated by sun + rocket engine fire glow.
 */
export function createSkyDomeMaterial(THREE, sunDir) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: sunDir.clone().normalize() },
      uCloudsEnabled: { value: 1.0 },
      uEngineGlow: { value: 0.0 },
      uEnginePos: { value: new THREE.Vector3(0, 12, 0) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vDir = normalize(position);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform float uCloudsEnabled;
      uniform float uEngineGlow;
      uniform vec3 uEnginePos;
      varying vec3 vDir;
      varying vec3 vWorldPos;

      ${NOISE_GLSL}

      void main() {
        vec3 d = normalize(vDir);
        float elev = clamp(d.y, 0.0, 1.0);
        float sunAmt = max(0.0, dot(d, normalize(uSunDir)));

        // Atmospheric twilight-to-golden-hour gradient
        vec3 zenith = vec3(0.06, 0.11, 0.22);
        vec3 midSky = vec3(0.18, 0.26, 0.40);
        vec3 horizon = vec3(0.76, 0.48, 0.30);
        vec3 col = mix(horizon, midSky, smoothstep(0.0, 0.28, elev));
        col = mix(col, zenith, smoothstep(0.22, 0.85, elev));

        // Mie scattering halo + crisp sun disk
        col += vec3(1.0, 0.58, 0.26) * pow(sunAmt, 6.0) * 0.45;
        col += vec3(1.0, 0.84, 0.62) * pow(sunAmt, 64.0) * 0.85;
        col += vec3(1.0, 0.96, 0.88) * smoothstep(0.9985, 0.9996, sunAmt) * 2.4;

        // Multi-octave volumetric fBM clouds layer
        if (uCloudsEnabled > 0.5 && d.y > 0.015) {
          float planeT = 0.22 / (d.y + 0.045);
          vec2 uv = d.xz * planeT * 0.95 + vec2(uTime * 0.008, uTime * 0.003);

          float cBase = fbm3(vec3(uv * 1.15, 1.2));
          float cDetail = fbm3(vec3(uv * 3.1 + 4.2, 2.7));
          float density = smoothstep(0.46, 0.82, cBase * 0.78 + cDetail * 0.28);

          // Approximate forward sun scattering inside cloud bank
          vec2 sunStep = normalize(uSunDir.xz + 0.0001) * 0.18;
          float cLitSample = fbm3(vec3((uv + sunStep) * 1.15, 1.2));
          float lightTrans = clamp(1.0 - (cLitSample - cBase) * 2.6, 0.25, 1.0);

          vec3 cloudShadow = vec3(0.18, 0.20, 0.28);
          vec3 cloudLit = mix(vec3(0.88, 0.76, 0.68), vec3(1.0, 0.74, 0.48), pow(sunAmt, 2.0));
          vec3 cloudCol = mix(cloudShadow, cloudLit, lightTrans);

          // Subtle orange engine fire underglow on clouds above pad
          float engineDir = max(0.0, 1.0 - length(d.xz));
          cloudCol += vec3(1.0, 0.42, 0.10) * uEngineGlow * pow(engineDir, 2.5) * 0.35 * (1.0 - elev * 0.5);

          float horizonFade = smoothstep(0.015, 0.16, d.y);
          col = mix(col, cloudCol, density * horizonFade * 0.86);
        }

        // Below horizon dark atmospheric haze
        if (d.y < 0.0) {
          col = mix(horizon * 0.48, vec3(0.05, 0.06, 0.08), smoothstep(0.0, -0.35, d.y));
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `,
    side: THREE.BackSide,
    depthWrite: false,
  });
}

/**
 * Volumetric god-ray light shafts radiating from the low sun behind the rocket & smoke.
 */
export function createGodRayMaterial(THREE) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 0.22 },
      uColor: { value: new THREE.Color('#ffbe78') },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uOpacity;
      uniform vec3 uColor;
      varying vec2 vUv;
      void main() {
        vec2 p = vUv - vec2(0.5, 0.5);
        float r = length(p) * 2.0;
        float ang = atan(p.y, p.x);

        float rays = 0.5 + 0.5 * sin(ang * 9.0 + uTime * 0.12);
        rays *= 0.55 + 0.45 * sin(ang * 17.0 - uTime * 0.08 + 1.4);
        rays = pow(rays, 2.2);

        float radial = smoothstep(1.0, 0.08, r) * smoothstep(0.0, 0.22, r);
        float alpha = rays * radial * uOpacity;
        gl_FragColor = vec4(uColor * (0.9 + 0.3 * rays), alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}
