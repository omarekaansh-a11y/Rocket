/**
 * Custom GLSL shaders for the Live 3D Rocket Landing Viewer:
 * 1. Exhaust plume shader with ray-marched volumetric advection, blackbody ramp & Mach shock diamonds
 * 2. Prandtl-Glauert condensation vapor cone shader
 * 3. Wingtip vortex helical filament ribbon shader (trailing off the 4 grid fins)
 * 4. Physical Rayleigh + Mie atmospheric scattering sky dome with volumetric fBM clouds & engine glow
 * 5. Atmospheric crepuscular rays light-shaft shader
 * 6. RCS cold-gas nitrogen thruster jet shader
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
 * Ray-marched volumetric exhaust plume shader with multi-node supersonic
 * Mach shock diamonds, turbulent fBM advection, and blackbody color ramp.
 */
export function createExhaustPlumeMaterial(THREE) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uThrottle: { value: 0 },
      uHeight: { value: 11.5 },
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

        vec3 viewDir = normalize(vWorldPos - cameraPosition);
        float ndotv = abs(dot(normalize(vNormalW), -viewDir));
        float edgeSoft = pow(clamp(ndotv, 0.0, 1.0), 0.72);

        vec3 accumColor = vec3(0.0);
        float accumAlpha = 0.0;

        const int STEPS = 14;
        float stepLen = 0.14;
        vec3 p = vLocalPos;

        for (int i = 0; i < STEPS; i++) {
          float fi = float(i) / float(STEPS);
          float sampleH = clamp((-p.y) / uHeight, 0.0, 1.0);
          float maxR = mix(0.68, 2.45, pow(sampleH, 0.78));
          float rNorm = length(p.xz) / maxR;

          vec3 np = vec3(p.x * 1.4, p.y * 0.75 + uTime * 24.0, p.z * 1.4);
          float n = fbm3(np);
          float warp = (n - 0.5) * 0.42 * (0.25 + sampleH);

          float coreMask = smoothstep(1.05, 0.0, rNorm + warp);
          float axialFade = smoothstep(0.0, 0.04, sampleH) * smoothstep(1.0, 0.14, sampleH);

          // Multi-node supersonic Mach shock diamonds (crisp standing diamond cells)
          float cellFreq = 34.0 - uThrottle * 6.0;
          float wave = abs(cos(sampleH * cellFreq * 0.5));
          float diamondRadius = max(0.06, 0.36 * (1.0 - wave));
          float machNode = smoothstep(diamondRadius * 1.65, 0.0, rNorm)
            * pow(max(0.0, sin(sampleH * cellFreq - 0.55 - uTime * 8.0)), 5.0)
            * smoothstep(0.82, 0.04, sampleH);

          float density = coreMask * axialFade * (0.55 + n * 0.85) * uThrottle;
          density += machNode * 1.65 * uThrottle;

          float temp = clamp(
            (1.0 - sampleH * 0.75) * 0.84 +
            (1.0 - rNorm) * 0.32 +
            machNode * 0.62 +
            (n - 0.5) * 0.16,
            0.0,
            1.0
          );

          vec3 col = blackbodyColor(temp) * (1.18 + machNode * 2.25 + (1.0 - sampleH) * 0.9);
          float a = density * 0.175 * (1.0 - fi * 0.35);

          accumColor += col * a * (1.0 - accumAlpha);
          accumAlpha += a * (1.0 - accumAlpha);

          p += vec3(-sign(p.x) * 0.06, -0.08, -sign(p.z) * 0.06) * stepLen * 5.0;
        }

        float flicker = 0.91 + 0.09 * sin(uTime * 57.0) * cos(uTime * 31.0);
        accumColor *= flicker * edgeSoft;
        accumAlpha = clamp(accumAlpha * edgeSoft * 1.38, 0.0, 0.98);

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
 * Prandtl-Glauert condensation vapor cone shell driven by airspeed & throttle.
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
        float fresnel = pow(1.0 - abs(dot(normalize(vNormalW), viewDir)), 1.5);
        float n = fbm3(vec3(vUv.x * 12.0, vUv.y * 5.5 + uTime * 4.5, uTime * 0.5));
        float band = smoothstep(0.0, 0.30, vUv.y) * smoothstep(1.0, 0.36, vUv.y);
        float alpha = band * (0.28 + 0.72 * n) * (0.35 + fresnel * 0.65) * uIntensity * 0.52;
        vec3 col = mix(vec3(0.76, 0.86, 0.98), vec3(1.0, 0.90, 0.76), 0.25 + 0.25 * n);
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
 * Wingtip vortex filament ribbon shader (helical swirling condensation ribbons
 * trailing off the 4 grid fins proportional to velocity & tilt).
 */
export function createWingtipVortexMaterial(THREE) {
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
        if (uStrength <= 0.03) discard;
        float t = vUv.y;
        float swirl = sin(vUv.x * 18.0 + t * 14.0 - uTime * 16.0) * 0.5 + 0.5;
        float n = fbm3(vec3(vUv.x * 4.0, t * 5.0 - uTime * 7.0, 1.7));
        float edge = sin(vUv.x * 3.14159265);
        float fade = smoothstep(0.0, 0.14, t) * smoothstep(1.0, 0.15, t);
        float alpha = edge * fade * (0.35 + 0.65 * swirl) * (0.45 + 0.55 * n) * uStrength * 0.42;
        vec3 col = mix(vec3(0.75, 0.87, 0.98), vec3(1.0, 0.97, 0.92), swirl);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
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
 * Physical Rayleigh + Mie atmospheric scattering sky dome GLSL shader
 * (real beta_R wavelength-dependent scattering, Henyey-Greenstein Mie phase,
 * solar disk, multi-octave volumetric fBM clouds, and engine fire underglow).
 */
export function createRayleighSkyMaterial(THREE, sunDir) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: sunDir.clone().normalize() },
      uEngineGlow: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform float uEngineGlow;
      varying vec3 vDir;

      ${NOISE_GLSL}

      void main() {
        vec3 d = normalize(vDir);
        vec3 s = normalize(uSunDir);
        float mu = dot(d, s);
        float elev = max(0.0, d.y);

        // Physical Rayleigh scattering coefficients (wavelength^-4 at sea level)
        const vec3 betaR = vec3(5.8e-6, 13.5e-6, 33.1e-6);
        const float betaM = 21.0e-6;
        const float g = 0.76;

        // Rayleigh phase function
        float phaseR = 0.0596831 * (1.0 + mu * mu);
        // Henyey-Greenstein Mie phase function
        float g2 = g * g;
        float phaseM = 0.0795775 * ((1.0 - g2) / pow(max(0.001, 1.0 + g2 - 2.0 * g * mu), 1.5));

        // Optical depth approximation toward view ray and sun ray
        float zenithFactor = 1.0 / (elev + 0.14);
        float sunElev = max(0.02, s.y);
        float sunAirMass = 1.0 / (sunElev + 0.18);

        vec3 tauR = betaR * 8400.0 * zenithFactor;
        vec3 tauM = vec3(betaM * 1200.0 * zenithFactor);
        vec3 sunTransmittance = exp(-(betaR * 8400.0 + betaM * 1200.0) * sunAirMass);
        vec3 viewTransmittance = exp(-(tauR + tauM));

        vec3 scatterR = betaR * phaseR * 18500.0;
        vec3 scatterM = vec3(betaM) * phaseM * 2600.0;

        vec3 col = (scatterR + scatterM) * sunTransmittance * (1.0 - viewTransmittance * 0.55) * 4.2;

        // Deep twilight zenith fill so sky retains crisp contrast
        vec3 zenithFill = vec3(0.04, 0.09, 0.19);
        col = max(col, zenithFill * (0.4 + elev * 0.6));

        // Warm golden horizon haze band
        col += vec3(0.55, 0.30, 0.16) * exp(-elev * 7.5) * (0.55 + 0.45 * max(0.0, mu));

        // Crisp solar disc
        col += vec3(1.0, 0.94, 0.82) * smoothstep(0.9986, 0.9996, mu) * 2.8;

        // Multi-octave volumetric fBM clouds catching Rayleigh/Mie light
        if (d.y > 0.015) {
          float planeT = 0.22 / (d.y + 0.045);
          vec2 uv = d.xz * planeT * 0.95 + vec2(uTime * 0.008, uTime * 0.003);

          float cBase = fbm3(vec3(uv * 1.15, 1.2));
          float cDetail = fbm3(vec3(uv * 3.1 + 4.2, 2.7));
          float density = smoothstep(0.47, 0.82, cBase * 0.78 + cDetail * 0.28);

          vec2 sunStep = normalize(s.xz + 0.0001) * 0.18;
          float cLit = fbm3(vec3((uv + sunStep) * 1.15, 1.2));
          float lightTrans = clamp(1.0 - (cLit - cBase) * 2.6, 0.22, 1.0);

          vec3 cloudShadow = vec3(0.16, 0.19, 0.26);
          vec3 cloudLit = mix(vec3(0.86, 0.74, 0.66), vec3(1.0, 0.74, 0.48), pow(max(0.0, mu), 2.0));
          vec3 cloudCol = mix(cloudShadow, cloudLit, lightTrans);

          float engineDir = max(0.0, 1.0 - length(d.xz));
          cloudCol += vec3(1.0, 0.42, 0.10) * uEngineGlow * pow(engineDir, 2.5) * 0.38 * (1.0 - elev * 0.45);

          float horizonFade = smoothstep(0.015, 0.16, d.y);
          col = mix(col, cloudCol, density * horizonFade * 0.84);
        }

        if (d.y < 0.0) {
          col = mix(col, vec3(0.05, 0.06, 0.08), smoothstep(0.0, -0.35, d.y));
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `,
    side: THREE.BackSide,
    depthWrite: false,
  });
}

/**
 * Volumetric crepuscular rays light-shaft shader radiating from the low sun.
 */
export function createCrepuscularRaysMaterial(THREE) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 0.24 },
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

        float rays = 0.5 + 0.5 * sin(ang * 9.0 + uTime * 0.11);
        rays *= 0.55 + 0.45 * sin(ang * 17.0 - uTime * 0.07 + 1.4);
        rays = pow(rays, 2.2);

        float radial = smoothstep(1.0, 0.08, r) * smoothstep(0.0, 0.20, r);
        float alpha = rays * radial * uOpacity;
        gl_FragColor = vec4(uColor * (0.9 + 0.35 * rays), alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
}
