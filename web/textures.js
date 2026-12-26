/**
 * Procedural PBR CanvasTexture generators for the 3D Rocket Landing Viewer.
 * Generates high-detail industrial textures: riveted stainless steel, carbon fiber
 * interstage, scorched landing pad bullseye deck, ridged rock, lit city windows,
 * soft smoke/spark sprites, and tileable noise LUTs.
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

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

function configureTexture(THREE, canvas, { repeatX = 1, repeatY = 1, srgb = true, wrap = true } = {}) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.anisotropy = 8;
  if (srgb && THREE.SRGBColorSpace) {
    tex.colorSpace = THREE.SRGBColorSpace;
  }
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates riveted, heat-tinted stainless steel hull PBR set with weld seams,
 * LOX cryogenic frost band, mission stripes, hazard stencils, and soot streaks.
 */
export function createRocketHullTextures(THREE) {
  const w = 1024;
  const h = 1024;
  const rand = mulberry32(1042);

  const albedoC = makeCanvas(w, h);
  const bumpC = makeCanvas(w, h);
  const roughC = makeCanvas(w, h);
  const metalC = makeCanvas(w, h);

  const aCtx = albedoC.getContext('2d');
  const bCtx = bumpC.getContext('2d');
  const rCtx = roughC.getContext('2d');
  const mCtx = metalC.getContext('2d');

  // Base brushed stainless steel gradient (top bright, mid frost, base scorched)
  const baseGrad = aCtx.createLinearGradient(0, 0, 0, h);
  baseGrad.addColorStop(0.0, '#c8cfd6');
  baseGrad.addColorStop(0.18, '#b6bec6');
  baseGrad.addColorStop(0.32, '#dce6ef'); // subtle LOX frost upper
  baseGrad.addColorStop(0.55, '#cfd8e0'); // LOX tank mid
  baseGrad.addColorStop(0.68, '#9fa6ad');
  baseGrad.addColorStop(0.84, '#6a6561'); // heat tint / soot transition
  baseGrad.addColorStop(1.0, '#2c2724'); // heavy aft scorch
  aCtx.fillStyle = baseGrad;
  aCtx.fillRect(0, 0, w, h);

  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, w, h);

  rCtx.fillStyle = '#5e5e5e';
  rCtx.fillRect(0, 0, w, h);

  mCtx.fillStyle = '#dedede';
  mCtx.fillRect(0, 0, w, h);

  // Fine horizontal brushed metal grain
  for (let i = 0; i < 2400; i++) {
    const y = rand() * h;
    const alpha = 0.02 + rand() * 0.04;
    const light = rand() > 0.5 ? 255 : 40;
    aCtx.strokeStyle = `rgba(${light},${light},${light},${alpha})`;
    aCtx.lineWidth = 1;
    aCtx.beginPath();
    aCtx.moveTo(0, y);
    aCtx.lineTo(w, y);
    aCtx.stroke();

    const bv = rand() > 0.5 ? 140 : 115;
    bCtx.strokeStyle = `rgba(${bv},${bv},${bv},0.16)`;
    bCtx.beginPath();
    bCtx.moveTo(0, y);
    bCtx.lineTo(w, y);
    bCtx.stroke();
  }

  // Painted industrial tank bands & LOX frost mottling
  aCtx.fillStyle = 'rgba(235, 244, 255, 0.22)';
  aCtx.fillRect(0, h * 0.27, w, h * 0.34);
  for (let i = 0; i < 420; i++) {
    const x = rand() * w;
    const y = h * (0.26 + rand() * 0.36);
    const rx = 8 + rand() * 34;
    const ry = 4 + rand() * 14;
    aCtx.fillStyle = `rgba(240, 248, 255, ${0.04 + rand() * 0.08})`;
    aCtx.beginPath();
    aCtx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    aCtx.fill();

    rCtx.fillStyle = `rgba(210, 210, 210, ${0.05 + rand() * 0.08})`;
    rCtx.beginPath();
    rCtx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    rCtx.fill();

    mCtx.fillStyle = `rgba(45, 45, 45, ${0.04 + rand() * 0.09})`;
    mCtx.beginPath();
    mCtx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    mCtx.fill();
  }

  // Mission stripes & orange/black hazard band
  aCtx.fillStyle = '#1d2228';
  aCtx.fillRect(0, h * 0.075, w, h * 0.032);
  aCtx.fillStyle = '#d95826';
  aCtx.fillRect(0, h * 0.112, w, h * 0.016);
  aCtx.fillStyle = '#1b2026';
  aCtx.fillRect(0, h * 0.65, w, h * 0.022);

  // Diagonal hazard ticks inside lower band
  aCtx.save();
  aCtx.beginPath();
  aCtx.rect(0, h * 0.65, w, h * 0.022);
  aCtx.clip();
  aCtx.fillStyle = '#e3a82b';
  for (let x = -40; x < w + 40; x += 48) {
    aCtx.beginPath();
    aCtx.moveTo(x, h * 0.672);
    aCtx.lineTo(x + 22, h * 0.672);
    aCtx.lineTo(x + 38, h * 0.65);
    aCtx.lineTo(x + 16, h * 0.65);
    aCtx.closePath();
    aCtx.fill();
  }
  aCtx.restore();

  // Horizontal & vertical weld seams + rivets
  const ringYs = [0.075, 0.13, 0.24, 0.36, 0.48, 0.60, 0.675, 0.78, 0.89];
  for (const ry of ringYs) {
    const y = Math.round(ry * h);
    aCtx.fillStyle = 'rgba(20, 22, 26, 0.55)';
    aCtx.fillRect(0, y - 2, w, 4);
    aCtx.fillStyle = 'rgba(220, 225, 232, 0.25)';
    aCtx.fillRect(0, y + 2, w, 2);

    bCtx.fillStyle = '#252525';
    bCtx.fillRect(0, y - 2, w, 3);
    bCtx.fillStyle = '#b8b8b8';
    bCtx.fillRect(0, y + 1, w, 2);

    // Rivets along both sides of weld ring
    for (let x = 8; x < w; x += 18) {
      for (const offset of [-7, 7]) {
        aCtx.fillStyle = 'rgba(40,42,46,0.55)';
        aCtx.beginPath();
        aCtx.arc(x, y + offset, 2.0, 0, Math.PI * 2);
        aCtx.fill();

        bCtx.fillStyle = '#dcdcdc';
        bCtx.beginPath();
        bCtx.arc(x, y + offset, 2.2, 0, Math.PI * 2);
        bCtx.fill();
      }
    }
  }

  const colXs = [0, 128, 256, 384, 512, 640, 768, 896];
  for (const x of colXs) {
    aCtx.fillStyle = 'rgba(30, 32, 36, 0.35)';
    aCtx.fillRect(x, 0, 2, h);
    bCtx.fillStyle = '#383838';
    bCtx.fillRect(x, 0, 2, h);
  }

  // Slight panel-to-panel tonal variation
  for (let i = 0; i < ringYs.length - 1; i++) {
    for (let j = 0; j < colXs.length; j++) {
      const y0 = ringYs[i] * h;
      const y1 = ringYs[i + 1] * h;
      const x0 = colXs[j];
      const pw = 128;
      const tint = (rand() - 0.5) * 28;
      aCtx.fillStyle = tint > 0 ? `rgba(255,255,255,${tint / 255})` : `rgba(20,18,16,${-tint / 255})`;
      aCtx.fillRect(x0 + 2, y0 + 2, pw - 4, y1 - y0 - 4);
    }
  }

  // Vertical soot / reentry scorch streaks rising from aft base
  for (let i = 0; i < 160; i++) {
    const x = rand() * w;
    const streakH = h * (0.18 + rand() * 0.42);
    const sw = 4 + rand() * 24;
    const sg = aCtx.createLinearGradient(0, h, 0, h - streakH);
    sg.addColorStop(0, `rgba(22, 16, 12, ${0.35 + rand() * 0.38})`);
    sg.addColorStop(0.55, `rgba(55, 38, 26, ${0.12 + rand() * 0.16})`);
    sg.addColorStop(1, 'rgba(30, 22, 18, 0)');
    aCtx.fillStyle = sg;
    aCtx.fillRect(x - sw / 2, h - streakH, sw, streakH);

    rCtx.fillStyle = `rgba(230, 230, 230, ${0.15 + rand() * 0.25})`;
    rCtx.fillRect(x - sw / 2, h - streakH * 0.65, sw, streakH * 0.65);

    mCtx.fillStyle = `rgba(40, 40, 40, ${0.22 + rand() * 0.35})`;
    mCtx.fillRect(x - sw / 2, h - streakH * 0.6, sw, streakH * 0.6);
  }

  // Crisp aerospace stencils
  aCtx.save();
  aCtx.fillStyle = 'rgba(20, 26, 32, 0.78)';
  aCtx.font = '700 28px monospace';
  aCtx.fillText('RL-03 // PPO', 56, h * 0.205);
  aCtx.fillText('RL-03 // PPO', 568, h * 0.205);
  aCtx.font = '600 18px monospace';
  aCtx.fillStyle = 'rgba(180, 58, 30, 0.85)';
  aCtx.fillText('LOX  -183°C', 60, h * 0.44);
  aCtx.fillText('LOX  -183°C', 572, h * 0.44);
  aCtx.fillStyle = 'rgba(20, 24, 28, 0.65)';
  aCtx.fillText('NO STEP // VENT', 300, h * 0.56);
  aCtx.fillText('NO STEP // VENT', 810, h * 0.56);
  aCtx.restore();

  return {
    map: configureTexture(THREE, albedoC, { srgb: true }),
    bumpMap: configureTexture(THREE, bumpC, { srgb: false }),
    roughnessMap: configureTexture(THREE, roughC, { srgb: false }),
    metalnessMap: configureTexture(THREE, metalC, { srgb: false }),
  };
}

/**
 * Generates woven carbon-fiber composite texture for the interstage.
 */
export function createCarbonFiberTexture(THREE) {
  const s = 256;
  const c = makeCanvas(s, s);
  const b = makeCanvas(s, s);
  const ctx = c.getContext('2d');
  const bCtx = b.getContext('2d');
  const step = 16;

  for (let y = 0; y < s; y += step) {
    for (let x = 0; x < s; x += step) {
      const parity = ((x + y) / step) % 2 === 0;
      const g = ctx.createLinearGradient(x, y, x + step, y + step);
      if (parity) {
        g.addColorStop(0, '#14171c');
        g.addColorStop(0.5, '#2b3038');
        g.addColorStop(1, '#101216');
      } else {
        g.addColorStop(0, '#22262d');
        g.addColorStop(0.5, '#13161b');
        g.addColorStop(1, '#2a2f38');
      }
      ctx.fillStyle = g;
      ctx.fillRect(x, y, step, step);

      bCtx.fillStyle = parity ? '#b4b4b4' : '#4c4c4c';
      bCtx.fillRect(x + 1, y + 1, step - 2, step - 2);
    }
  }

  return {
    map: configureTexture(THREE, c, { repeatX: 6, repeatY: 2, srgb: true }),
    bumpMap: configureTexture(THREE, b, { repeatX: 6, repeatY: 2, srgb: false }),
  };
}

/**
 * Generates engine bell regenerative cooling channel ribs + heat-blueing tint.
 */
export function createEngineBellTextures(THREE) {
  const w = 512;
  const h = 512;
  const aC = makeCanvas(w, h);
  const bC = makeCanvas(w, h);
  const aCtx = aC.getContext('2d');
  const bCtx = bC.getContext('2d');

  // Vertical heat tint (throat incandescent dark bronze -> bell blue-steel -> scorched rim)
  const g = aCtx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0.0, '#624838');
  g.addColorStop(0.28, '#4f4a55');
  g.addColorStop(0.55, '#3b4250');
  g.addColorStop(0.82, '#2b2826');
  g.addColorStop(1.0, '#181514');
  aCtx.fillStyle = g;
  aCtx.fillRect(0, 0, w, h);

  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, w, h);

  // Fine vertical regenerative cooling tubes
  for (let x = 0; x < w; x += 6) {
    aCtx.fillStyle = 'rgba(210, 220, 235, 0.14)';
    aCtx.fillRect(x, 0, 2, h);
    aCtx.fillStyle = 'rgba(10, 10, 12, 0.35)';
    aCtx.fillRect(x + 3, 0, 2, h);

    bCtx.fillStyle = '#d8d8d8';
    bCtx.fillRect(x, 0, 3, h);
    bCtx.fillStyle = '#2c2c2c';
    bCtx.fillRect(x + 3, 0, 3, h);
  }

  // Structural stiffening hoop bands
  for (const ry of [0.22, 0.48, 0.72, 0.94]) {
    const y = ry * h;
    aCtx.fillStyle = 'rgba(18, 18, 22, 0.8)';
    aCtx.fillRect(0, y - 5, w, 10);
    bCtx.fillStyle = '#f0f0f0';
    bCtx.fillRect(0, y - 4, w, 8);
  }

  return {
    map: configureTexture(THREE, aC, { srgb: true }),
    bumpMap: configureTexture(THREE, bC, { srgb: false }),
  };
}

/**
 * Generates perforated waffle grid fin alpha/bump map so grid fins look authentic.
 */
export function createGridFinTexture(THREE) {
  const s = 256;
  const aC = makeCanvas(s, s);
  const bC = makeCanvas(s, s);
  const aCtx = aC.getContext('2d');
  const bCtx = bC.getContext('2d');

  aCtx.fillStyle = '#2a2e33';
  aCtx.fillRect(0, 0, s, s);
  bCtx.fillStyle = '#f0f0f0';
  bCtx.fillRect(0, 0, s, s);

  const cells = 6;
  const cellSize = s / cells;
  const pad = 6;
  for (let y = 0; y < cells; y++) {
    for (let x = 0; x < cells; x++) {
      aCtx.clearRect(x * cellSize + pad, y * cellSize + pad, cellSize - pad * 2, cellSize - pad * 2);
      bCtx.fillStyle = '#202020';
      bCtx.fillRect(x * cellSize + pad, y * cellSize + pad, cellSize - pad * 2, cellSize - pad * 2);
    }
  }

  return {
    map: configureTexture(THREE, aC, { srgb: true, wrap: false }),
    bumpMap: configureTexture(THREE, bC, { srgb: false, wrap: false }),
  };
}

/**
 * Generates the elevated circular landing platform hero deck textures:
 * aggregate concrete, concentric target bullseye, hazard chevrons, expansion joints,
 * scorched central blast patina, and matching roughness/bump maps.
 */
export function createLandingPadTextures(THREE) {
  const s = 1024;
  const cx = s / 2;
  const cy = s / 2;
  const rand = mulberry32(9901);

  const aC = makeCanvas(s, s);
  const bC = makeCanvas(s, s);
  const rC = makeCanvas(s, s);

  const aCtx = aC.getContext('2d');
  const bCtx = bC.getContext('2d');
  const rCtx = rC.getContext('2d');

  // Base dark reinforced concrete
  aCtx.fillStyle = '#383c42';
  aCtx.fillRect(0, 0, s, s);
  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, s, s);
  rCtx.fillStyle = '#b8b8b8';
  rCtx.fillRect(0, 0, s, s);

  // Aggregate concrete speckle
  for (let i = 0; i < 14000; i++) {
    const x = rand() * s;
    const y = rand() * s;
    const sz = 1 + rand() * 3.5;
    const v = 35 + Math.floor(rand() * 68);
    aCtx.fillStyle = `rgba(${v},${v + 2},${v + 5},${0.18 + rand() * 0.25})`;
    aCtx.fillRect(x, y, sz, sz);

    const bv = 90 + Math.floor(rand() * 80);
    bCtx.fillStyle = `rgba(${bv},${bv},${bv},0.35)`;
    bCtx.fillRect(x, y, sz, sz);
  }

  // Radial steel expansion joints
  for (let i = 0; i < 16; i++) {
    const ang = (i / 16) * Math.PI * 2;
    aCtx.strokeStyle = 'rgba(18, 20, 24, 0.72)';
    aCtx.lineWidth = 3;
    aCtx.beginPath();
    aCtx.moveTo(cx + Math.cos(ang) * 90, cy + Math.sin(ang) * 90);
    aCtx.lineTo(cx + Math.cos(ang) * 490, cy + Math.sin(ang) * 490);
    aCtx.stroke();

    bCtx.strokeStyle = '#1c1c1c';
    bCtx.lineWidth = 4;
    bCtx.beginPath();
    bCtx.moveTo(cx + Math.cos(ang) * 90, cy + Math.sin(ang) * 90);
    bCtx.lineTo(cx + Math.cos(ang) * 490, cy + Math.sin(ang) * 490);
    bCtx.stroke();
  }

  // Outer perimeter yellow/black hazard chevron ring
  const outerR = 486;
  const innerHazR = 440;
  aCtx.save();
  aCtx.beginPath();
  aCtx.arc(cx, cy, outerR, 0, Math.PI * 2);
  aCtx.arc(cx, cy, innerHazR, 0, Math.PI * 2, true);
  aCtx.clip();

  aCtx.fillStyle = '#1b1d20';
  aCtx.fillRect(0, 0, s, s);
  const segs = 48;
  for (let i = 0; i < segs; i += 2) {
    const a0 = (i / segs) * Math.PI * 2;
    const a1 = ((i + 1) / segs) * Math.PI * 2;
    aCtx.fillStyle = '#e0a524';
    aCtx.beginPath();
    aCtx.arc(cx, cy, outerR + 4, a0, a1);
    aCtx.arc(cx, cy, innerHazR - 4, a1 + 0.04, a0 + 0.04, true);
    aCtx.closePath();
    aCtx.fill();
  }
  aCtx.restore();

  // Concentric painted bullseye rings
  const drawRing = (r, lineW, color, dash = []) => {
    aCtx.save();
    aCtx.strokeStyle = color;
    aCtx.lineWidth = lineW;
    aCtx.setLineDash(dash);
    aCtx.beginPath();
    aCtx.arc(cx, cy, r, 0, Math.PI * 2);
    aCtx.stroke();
    aCtx.restore();
  };

  drawRing(428, 6, 'rgba(235, 238, 240, 0.78)');
  drawRing(340, 14, 'rgba(224, 165, 36, 0.85)', [42, 22]);
  drawRing(258, 12, 'rgba(240, 244, 248, 0.88)');
  drawRing(175, 10, 'rgba(218, 86, 38, 0.90)');
  drawRing(96, 8, 'rgba(242, 246, 250, 0.82)');

  // Cardinal alignment crosshairs
  aCtx.strokeStyle = 'rgba(240, 244, 248, 0.72)';
  aCtx.lineWidth = 10;
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2;
    aCtx.beginPath();
    aCtx.moveTo(cx + Math.cos(ang) * 112, cy + Math.sin(ang) * 112);
    aCtx.lineTo(cx + Math.cos(ang) * 412, cy + Math.sin(ang) * 412);
    aCtx.stroke();
  }

  // Painted "X" / target center emblem
  aCtx.save();
  aCtx.translate(cx, cy);
  aCtx.fillStyle = 'rgba(242, 245, 248, 0.85)';
  aCtx.font = '800 54px sans-serif';
  aCtx.textAlign = 'center';
  aCtx.textBaseline = 'middle';
  aCtx.fillText('PAD 01', 0, -214);
  aCtx.fillText('RL-PPO', 0, 214);
  aCtx.restore();

  // Heavy central scorch blast patina + wet/metallic sheen patch in roughness map
  const scorch = aCtx.createRadialGradient(cx, cy, 12, cx, cy, 310);
  scorch.addColorStop(0.0, 'rgba(10, 9, 8, 0.88)');
  scorch.addColorStop(0.28, 'rgba(22, 18, 15, 0.68)');
  scorch.addColorStop(0.55, 'rgba(34, 26, 20, 0.36)');
  scorch.addColorStop(0.85, 'rgba(40, 34, 28, 0.14)');
  scorch.addColorStop(1.0, 'rgba(40, 34, 28, 0)');
  aCtx.fillStyle = scorch;
  aCtx.fillRect(0, 0, s, s);

  // Lower roughness (more reflective wet/glazed steel) in the center blast apron
  const wetRough = rCtx.createRadialGradient(cx, cy, 10, cx, cy, 290);
  wetRough.addColorStop(0.0, 'rgba(42, 42, 42, 0.95)');
  wetRough.addColorStop(0.5, 'rgba(78, 78, 78, 0.8)');
  wetRough.addColorStop(1.0, 'rgba(184, 184, 184, 0)');
  rCtx.fillStyle = wetRough;
  rCtx.fillRect(0, 0, s, s);

  // Radial blast soot streaks outward from center
  for (let i = 0; i < 240; i++) {
    const ang = rand() * Math.PI * 2;
    const len = 80 + rand() * 320;
    aCtx.strokeStyle = `rgba(18, 15, 13, ${0.06 + rand() * 0.14})`;
    aCtx.lineWidth = 2 + rand() * 8;
    aCtx.beginPath();
    aCtx.moveTo(cx + Math.cos(ang) * 18, cy + Math.sin(ang) * 18);
    aCtx.lineTo(cx + Math.cos(ang) * len, cy + Math.sin(ang) * len);
    aCtx.stroke();
  }

  return {
    map: configureTexture(THREE, aC, { srgb: true, wrap: false }),
    bumpMap: configureTexture(THREE, bC, { srgb: false, wrap: false }),
    roughnessMap: configureTexture(THREE, rC, { srgb: false, wrap: false }),
  };
}

/**
 * Generates procedural lit city window facade texture for distant skyline towers.
 */
export function createCityWindowTexture(THREE) {
  const w = 256;
  const h = 512;
  const rand = mulberry32(4242);

  const aC = makeCanvas(w, h);
  const eC = makeCanvas(w, h);
  const aCtx = aC.getContext('2d');
  const eCtx = eC.getContext('2d');

  aCtx.fillStyle = '#141923';
  aCtx.fillRect(0, 0, w, h);
  eCtx.fillStyle = '#000000';
  eCtx.fillRect(0, 0, w, h);

  const cols = 16;
  const rows = 44;
  const cw = w / cols;
  const rh = h / rows;

  for (let r = 1; r < rows - 1; r++) {
    const floorLitProb = 0.15 + rand() * 0.42;
    for (let c = 0; c < cols; c++) {
      if (rand() < floorLitProb) {
        const warm = rand() > 0.3;
        const col = warm
          ? `rgba(255, ${188 + Math.floor(rand() * 55)}, ${120 + Math.floor(rand() * 60)}, ${0.55 + rand() * 0.45})`
          : `rgba(${150 + Math.floor(rand() * 50)}, ${205 + Math.floor(rand() * 45)}, 255, ${0.4 + rand() * 0.45})`;
        aCtx.fillStyle = col;
        aCtx.fillRect(c * cw + 3, r * rh + 2, cw - 6, rh - 4);
        eCtx.fillStyle = col;
        eCtx.fillRect(c * cw + 3, r * rh + 2, cw - 6, rh - 4);
      } else {
        aCtx.fillStyle = 'rgba(28, 36, 48, 0.7)';
        aCtx.fillRect(c * cw + 3, r * rh + 2, cw - 6, rh - 4);
      }
    }
  }

  return {
    map: configureTexture(THREE, aC, { repeatX: 1, repeatY: 1, srgb: true }),
    emissiveMap: configureTexture(THREE, eC, { repeatX: 1, repeatY: 1, srgb: true }),
  };
}

/**
 * Generates radial soft smoke/fire puff sprite texture with organic wispy edges.
 */
export function createSmokePuffTexture(THREE) {
  const s = 256;
  const c = makeCanvas(s, s);
  const ctx = c.getContext('2d');
  const rand = mulberry32(7711);

  ctx.clearRect(0, 0, s, s);

  for (let i = 0; i < 18; i++) {
    const ox = s / 2 + (rand() - 0.5) * 64;
    const oy = s / 2 + (rand() - 0.5) * 64;
    const rad = 42 + rand() * 58;
    const g = ctx.createRadialGradient(ox, oy, 2, ox, oy, rad);
    g.addColorStop(0, 'rgba(255, 255, 255, 0.24)');
    g.addColorStop(0.45, 'rgba(230, 232, 238, 0.12)');
    g.addColorStop(1, 'rgba(200, 204, 212, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(ox, oy, rad, 0, Math.PI * 2);
    ctx.fill();
  }

  return configureTexture(THREE, c, { srgb: true, wrap: false });
}

/**
 * Generates crisp incandescent ember/spark sprite texture.
 */
export function createSparkTexture(THREE) {
  const s = 64;
  const c = makeCanvas(s, s);
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(s / 2, s / 2, 1, s / 2, s / 2, s / 2);
  g.addColorStop(0, 'rgba(255, 255, 245, 1)');
  g.addColorStop(0.28, 'rgba(255, 195, 92, 0.9)');
  g.addColorStop(0.65, 'rgba(255, 92, 24, 0.35)');
  g.addColorStop(1, 'rgba(255, 40, 0, 0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, s, s);
  return configureTexture(THREE, c, { srgb: true, wrap: false });
}

/**
 * Generates subtle procedural rock bump texture for the ridged fractal terrain.
 */
export function createRockBumpTexture(THREE) {
  const s = 256;
  const c = makeCanvas(s, s);
  const ctx = c.getContext('2d');
  const rand = mulberry32(31337);
  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, s, s);
  for (let i = 0; i < 6500; i++) {
    const x = rand() * s;
    const y = rand() * s;
    const r = 1 + rand() * 5;
    const v = 60 + Math.floor(rand() * 140);
    ctx.fillStyle = `rgba(${v},${v},${v},0.22)`;
    ctx.fillRect(x, y, r, r * 0.7);
  }
  return configureTexture(THREE, c, { repeatX: 16, repeatY: 16, srgb: false });
}
