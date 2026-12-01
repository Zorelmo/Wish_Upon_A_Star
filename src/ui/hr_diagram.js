/**
 * Celestial Gold Interactive Hertzsprung–Russell (H-R) Diagram.
 *
 * Lightweight high-DPI Canvas2D widget:
 * - Pre-renders fine gold grid, axes, glowing gold-amber evolutionary regions
 *   (Supergiants, Giants, Main Sequence, White Dwarfs), and procedural stellar
 *   population scatter to an offscreen cache canvas (zero per-frame overhead).
 * - Dynamically plots both the Reference Sun (5,778 K, 1.0 L_sun) and the
 *   currently selected star with a distinct highlighted target reticle.
 * - Supports hover telemetry, smart collision-free label placement, and
 *   graceful edge-clamping for ultra-cool / dim brown dwarfs (L/T).
 */

const SOLAR_TEFF = 5778.0;
const SOLAR_LUM = 1.0;

// Log-scale axis extents
const LOG_T_MAX = Math.log10(46000); // left  (hottest O stars)
const LOG_T_MIN = Math.log10(2150);  // right (coolest M stars)
const LOG_L_MIN = -4.35;             // bottom (< 10^-4 L_sun)
const LOG_L_MAX = 6.35;              // top    (> 10^6 L_sun)

const TEMP_TICKS = [40000, 20000, 10000, 6000, 4000, 2500];
const LUM_DECADES = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6];

const SPECTRAL_BANDS = [
  { cls: 'O', teff: 34500, color: '#8eb6ff' },
  { cls: 'B', teff: 18500, color: '#aec9ff' },
  { cls: 'A', teff: 9300,  color: '#dce6ff' },
  { cls: 'F', teff: 6850,  color: '#f5efe0' },
  { cls: 'G', teff: 5600,  color: '#f2d99b' },
  { cls: 'K', teff: 4350,  color: '#e5a45c' },
  { cls: 'M', teff: 3000,  color: '#d97348' },
];

// Deterministic PRNG so the stellar population cloud looks organic & consistent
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

function gaussianRand(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

// Piece-wise astrophysical Main Sequence ridge: log10(T) -> log10(L)
function mainSequenceLogL(logT) {
  const knots = [
    [Math.log10(40000), 5.35],
    [Math.log10(25000), 4.10],
    [Math.log10(15000), 2.75],
    [Math.log10(9800),  1.65],
    [Math.log10(7200),  0.75],
    [Math.log10(5778),  0.00],
    [Math.log10(4600), -0.78],
    [Math.log10(3700), -1.65],
    [Math.log10(2900), -2.75],
    [Math.log10(2350), -3.70],
  ];
  if (logT >= knots[0][0]) return knots[0][1];
  if (logT <= knots[knots.length - 1][0]) return knots[knots.length - 1][1];
  for (let i = 0; i < knots.length - 1; i++) {
    const [t0, l0] = knots[i];
    const [t1, l1] = knots[i + 1];
    if (logT <= t0 && logT >= t1) {
      const f = (t0 - logT) / (t0 - t1);
      return l0 + (l1 - l0) * f;
    }
  }
  return 0;
}

function generatePopulationPoints() {
  const rng = mulberry32(20261201);
  const pts = [];

  // 1. Main Sequence (dense luminous diagonal band)
  for (let i = 0; i < 620; i++) {
    // Concentrate slightly more around A-K stars like real SDSS distributions
    const u = rng();
    const logT = LOG_T_MIN + 0.04 + (LOG_T_MAX - LOG_T_MIN - 0.08) * Math.pow(u, 1.18);
    const centerL = mainSequenceLogL(logT);
    const spread = 0.24 + 0.14 * rng();
    const logL = centerL + gaussianRand(rng) * spread;
    if (logL < LOG_L_MIN + 0.1 || logL > LOG_L_MAX - 0.15) continue;

    // Warm gold-amber gradient: cooler stars richer amber, hotter brighter champagne
    const hotFrac = (logT - LOG_T_MIN) / (LOG_T_MAX - LOG_T_MIN);
    pts.push({
      logT,
      logL,
      r: 0.65 + rng() * 1.15,
      alpha: 0.26 + rng() * 0.52,
      warm: 1.0 - hotFrac,
      group: 'ms',
    });
  }

  // 2. Giants (Red Giant Branch + Red Clump)
  for (let i = 0; i < 140; i++) {
    const logT = Math.log10(3100) + rng() * (Math.log10(5500) - Math.log10(3100));
    const ridgeL = 1.65 + (Math.log10(5500) - logT) * 5.2;
    const logL = ridgeL + gaussianRand(rng) * 0.42;
    if (logL < 1.1 || logL > 3.65) continue;
    pts.push({
      logT,
      logL,
      r: 0.75 + rng() * 1.1,
      alpha: 0.28 + rng() * 0.46,
      warm: 0.85,
      group: 'giant',
    });
  }

  // 3. Supergiants (sparse luminous upper strip)
  for (let i = 0; i < 55; i++) {
    const logT = Math.log10(3200) + rng() * (Math.log10(30000) - Math.log10(3200));
    const logL = 4.65 + gaussianRand(rng) * 0.42;
    if (logL < 3.85 || logL > 5.85) continue;
    pts.push({
      logT,
      logL,
      r: 0.9 + rng() * 1.2,
      alpha: 0.34 + rng() * 0.48,
      warm: 0.45,
      group: 'supergiant',
    });
  }

  // 4. White Dwarfs (lower-left cooling sequence)
  for (let i = 0; i < 65; i++) {
    const logT = Math.log10(6400) + rng() * (Math.log10(30000) - Math.log10(6400));
    const ridgeL = -3.35 + (logT - Math.log10(6400)) * 3.1;
    const logL = ridgeL + gaussianRand(rng) * 0.32;
    if (logL < -4.1 || logL > -0.75) continue;
    pts.push({
      logT,
      logL,
      r: 0.7 + rng() * 0.95,
      alpha: 0.32 + rng() * 0.48,
      warm: 0.25,
      group: 'wd',
    });
  }

  return pts;
}

function fmtLumShort(lum) {
  if (lum === null || lum === undefined || Number.isNaN(lum)) return '—';
  if (lum >= 1e5) return `${(lum / 1e3).toFixed(0)}k L☉`;
  if (lum >= 1000) return `${Math.round(lum).toLocaleString()} L☉`;
  if (lum >= 10) return `${lum.toFixed(1)} L☉`;
  if (lum >= 0.1) return `${lum.toFixed(2)} L☉`;
  if (lum >= 0.001) return `${lum.toFixed(3)} L☉`;
  return `${lum.toExponential(1)} L☉`;
}

export class HRDiagram {
  constructor(canvas, hoverEl = null) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.hoverEl = hoverEl;

    this.points = generatePopulationPoints();
    this.cacheCanvas = document.createElement('canvas');
    this.cacheCtx = this.cacheCanvas.getContext('2d');

    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.plot = { left: 48, right: 16, top: 18, bottom: 54, w: 200, h: 200 };

    this.star = null;
    this.hoverCoords = null;

    this._bindEvents();
    this.resize();
  }

  _bindEvents() {
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(this.canvas);

    this.canvas.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const p = this.plot;
      if (x >= p.left && x <= p.left + p.w && y >= p.top && y <= p.top + p.h) {
        const logT = LOG_T_MAX - ((x - p.left) / p.w) * (LOG_T_MAX - LOG_T_MIN);
        const logL = LOG_L_MAX - ((y - p.top) / p.h) * (LOG_L_MAX - LOG_L_MIN);
        this.hoverCoords = {
          x,
          y,
          teff: Math.pow(10, logT),
          lum: Math.pow(10, logL),
        };
        if (this.hoverEl) {
          this.hoverEl.textContent = `${Math.round(this.hoverCoords.teff).toLocaleString()} K · ${fmtLumShort(this.hoverCoords.lum)}`;
        }
        this.draw();
      } else if (this.hoverCoords) {
        this.hoverCoords = null;
        if (this.hoverEl) this.hoverEl.textContent = 'HOVER PLOT TO PROBE';
        this.draw();
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      if (this.hoverCoords) {
        this.hoverCoords = null;
        if (this.hoverEl) this.hoverEl.textContent = 'HOVER PLOT TO PROBE';
        this.draw();
      }
    });
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 40) return;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.round(rect.width);
    this.height = Math.round(rect.height);

    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.cacheCanvas.width = this.canvas.width;
    this.cacheCanvas.height = this.canvas.height;

    const compact = this.width < 340;
    const left = compact ? 46 : 52;
    const right = 14;
    const top = 14;
    const bottom = compact ? 52 : 58;
    this.plot = {
      left,
      right,
      top,
      bottom,
      w: Math.max(80, this.width - left - right),
      h: Math.max(80, this.height - top - bottom),
    };

    this._renderStaticCache();
    this.draw();
  }

  _tx(teff) {
    const logT = Math.log10(Math.max(100, teff));
    const frac = (LOG_T_MAX - logT) / (LOG_T_MAX - LOG_T_MIN);
    return this.plot.left + frac * this.plot.w;
  }

  _ty(lum) {
    const logL = Math.log10(Math.max(1e-8, lum));
    const frac = (LOG_L_MAX - logL) / (LOG_L_MAX - LOG_L_MIN);
    return this.plot.top + frac * this.plot.h;
  }

  _txLog(logT) {
    const frac = (LOG_T_MAX - logT) / (LOG_T_MAX - LOG_T_MIN);
    return this.plot.left + frac * this.plot.w;
  }

  _tyLog(logL) {
    const frac = (LOG_L_MAX - logL) / (LOG_L_MAX - LOG_L_MIN);
    return this.plot.top + frac * this.plot.h;
  }

  _drawRegionGlow(ctx, cx, cy, rx, ry, angleRad, innerRGBA, midRGBA) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angleRad);
    ctx.scale(rx, ry);
    const g = ctx.createRadialGradient(0, 0, 0.05, 0, 0, 1.0);
    g.addColorStop(0, innerRGBA);
    g.addColorStop(0.58, midRGBA);
    g.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, 1.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _renderStaticCache() {
    const ctx = this.cacheCtx;
    const p = this.plot;
    const compact = this.width < 340;

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    // Subtle deep-midnight plot interior gradient
    const bgGrad = ctx.createLinearGradient(p.left, p.top, p.left, p.top + p.h);
    bgGrad.addColorStop(0, 'rgba(9, 13, 24, 0.78)');
    bgGrad.addColorStop(1, 'rgba(5, 7, 14, 0.88)');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(p.left, p.top, p.w, p.h);

    // Clip to plot interior for grid, glowing regions, and star scatter
    ctx.save();
    ctx.beginPath();
    ctx.rect(p.left, p.top, p.w, p.h);
    ctx.clip();

    // 1. Fine hairline champagne-gold grid
    ctx.strokeStyle = 'rgba(218, 185, 118, 0.11)';
    ctx.lineWidth = 1;
    for (const dec of LUM_DECADES) {
      const y = Math.round(this._tyLog(dec)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(p.left, y);
      ctx.lineTo(p.left + p.w, y);
      ctx.stroke();
    }
    for (const t of TEMP_TICKS) {
      const x = Math.round(this._tx(t)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, p.top);
      ctx.lineTo(x, p.top + p.h);
      ctx.stroke();
    }

    // 2. Soft glowing gold-amber evolutionary regions
    // Supergiants
    this._drawRegionGlow(
      ctx,
      this._tx(8800),
      this._tyLog(4.85),
      p.w * 0.38,
      p.h * 0.085,
      -0.02,
      'rgba(226, 187, 112, 0.24)',
      'rgba(204, 154, 78, 0.09)'
    );

    // Giants
    this._drawRegionGlow(
      ctx,
      this._tx(4200),
      this._tyLog(2.25),
      p.w * 0.16,
      p.h * 0.125,
      -0.32,
      'rgba(224, 142, 74, 0.28)',
      'rgba(196, 112, 52, 0.10)'
    );

    // Main Sequence glow band (3 overlapping soft ellipses along the diagonal)
    this._drawRegionGlow(
      ctx,
      this._tx(18000),
      this._tyLog(3.15),
      p.w * 0.22,
      p.h * 0.06,
      0.78,
      'rgba(232, 206, 142, 0.15)',
      'rgba(214, 180, 112, 0.04)'
    );
    this._drawRegionGlow(
      ctx,
      this._tx(6800),
      this._tyLog(0.55),
      p.w * 0.25,
      p.h * 0.065,
      0.78,
      'rgba(235, 200, 126, 0.20)',
      'rgba(214, 174, 96, 0.06)'
    );
    this._drawRegionGlow(
      ctx,
      this._tx(3400),
      this._tyLog(-2.1),
      p.w * 0.18,
      p.h * 0.055,
      0.86,
      'rgba(224, 152, 78, 0.18)',
      'rgba(196, 118, 52, 0.05)'
    );

    // White Dwarfs
    this._drawRegionGlow(
      ctx,
      this._tx(13500),
      this._tyLog(-2.15),
      p.w * 0.23,
      p.h * 0.055,
      0.46,
      'rgba(224, 198, 138, 0.22)',
      'rgba(196, 168, 110, 0.07)'
    );

    // 3. Delicate golden stellar population scatter
    for (const pt of this.points) {
      const x = this._txLog(pt.logT);
      const y = this._tyLog(pt.logL);
      const r = pt.r * (compact ? 0.85 : 1.0);
      const red = Math.round(245 - pt.warm * 14);
      const grn = Math.round(226 - pt.warm * 66);
      const blu = Math.round(176 - pt.warm * 98);
      ctx.fillStyle = `rgba(${red}, ${grn}, ${blu}, ${pt.alpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Region Labels (warm parchment gold)
    ctx.font = compact
      ? '500 10.5px "IBM Plex Sans", sans-serif'
      : '500 11.5px "IBM Plex Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(243, 232, 204, 0.90)';
    ctx.shadowColor = 'rgba(6, 8, 16, 0.95)';
    ctx.shadowBlur = 5;

    ctx.fillText('Supergiants', this._tx(6200), this._tyLog(4.82));
    ctx.fillText('Giants', this._tx(5050), this._tyLog(2.45));
    ctx.fillText('Main Sequence', this._tx(10800), this._tyLog(-0.15));
    ctx.fillText('White Dwarfs', this._tx(18500), this._tyLog(-2.75));
    ctx.shadowBlur = 0;

    // 5. Spectral Class letters along bottom interior border (O B A F G K M)
    ctx.font = compact
      ? '500 10px "IBM Plex Mono", monospace'
      : '500 11px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    for (const band of SPECTRAL_BANDS) {
      const x = this._tx(band.teff);
      ctx.fillStyle = band.color;
      ctx.fillText(band.cls, x, p.top + p.h - 5);
    }

    ctx.restore();

    // 6. Crisp hairline champagne-gold plot frame
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.42)';
    ctx.lineWidth = 1;
    ctx.strokeRect(p.left + 0.5, p.top + 0.5, p.w - 1, p.h - 1);

    // 7. Y-Axis ticks (10^-4 .. 10^6)
    ctx.fillStyle = 'rgba(210, 196, 166, 0.86)';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const supMap = {
      '-4': '⁻⁴', '-3': '⁻³', '-2': '⁻²', '-1': '⁻¹',
      '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶',
    };
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    for (const dec of LUM_DECADES) {
      if (compact && Math.abs(dec) % 2 === 1) continue;
      const y = this._tyLog(dec);
      ctx.fillText(`10${supMap[String(dec)]}`, p.left - 6, y);
      // tiny tick mark
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.36)';
      ctx.beginPath();
      ctx.moveTo(p.left - 3, Math.round(y) + 0.5);
      ctx.lineTo(p.left, Math.round(y) + 0.5);
      ctx.stroke();
    }

    // Y-Axis title (rotated)
    ctx.save();
    ctx.translate(13, p.top + p.h * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '500 10.5px "IBM Plex Sans", sans-serif';
    ctx.fillStyle = 'rgba(223, 191, 125, 0.88)';
    ctx.fillText('Luminosity  L / L☉', 0, 0);
    ctx.restore();

    // 8. X-Axis temperature ticks
    ctx.fillStyle = 'rgba(210, 196, 166, 0.84)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.font = '400 9px "IBM Plex Mono", monospace';
    const xTicks = compact ? [40000, 15000, 6000, 3000] : [40000, 20000, 10000, 6000, 4000, 2500];
    for (const t of xTicks) {
      const x = this._tx(t);
      ctx.fillText(t >= 10000 ? `${t / 1000}k` : t.toLocaleString(), x, p.top + p.h + 5);
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.36)';
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, p.top + p.h);
      ctx.lineTo(Math.round(x) + 0.5, p.top + p.h + 3);
      ctx.stroke();
    }

    // X-Axis title
    ctx.font = '500 10.5px "IBM Plex Sans", sans-serif';
    ctx.fillStyle = 'rgba(223, 191, 125, 0.88)';
    ctx.fillText('Surface Temperature (K)  ·  Spectral Class', p.left + p.w * 0.5, p.top + p.h + 23);
  }

  setStar(star) {
    this.star = star;
    this.draw();
  }

  draw() {
    if (!this.width || !this.height) return;
    const ctx = this.ctx;
    const p = this.plot;

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    // Blit cached static H-R background
    ctx.drawImage(this.cacheCanvas, 0, 0, this.width, this.height);

    // Subtle hover crosshair
    if (this.hoverCoords) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(p.left, p.top, p.w, p.h);
      ctx.clip();
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.22)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(this.hoverCoords.x, p.top);
      ctx.lineTo(this.hoverCoords.x, p.top + p.h);
      ctx.moveTo(p.left, this.hoverCoords.y);
      ctx.lineTo(p.left + p.w, this.hoverCoords.y);
      ctx.stroke();
      ctx.restore();
    }

    // Compute Sun position
    const sunX = this._tx(SOLAR_TEFF);
    const sunY = this._ty(SOLAR_LUM);

    // Compute Target Star position (if loaded)
    let tx = null;
    let ty = null;
    let clamped = false;
    if (this.star && this.star.physics) {
      const teff = this.star.physics.teff_k || SOLAR_TEFF;
      const lum = Math.max(1e-8, this.star.physics.luminosity_solar || SOLAR_LUM);
      const rawX = this._tx(teff);
      const rawY = this._ty(lum);
      tx = Math.max(p.left + 8, Math.min(p.left + p.w - 8, rawX));
      ty = Math.max(p.top + 8, Math.min(p.top + p.h - 20, rawY));
      clamped = Math.abs(tx - rawX) > 2 || Math.abs(ty - rawY) > 2;
    }

    // Subtle dashed comparison line between Sun and Target Star
    if (tx !== null && Math.hypot(tx - sunX, ty - sunY) > 16) {
      ctx.save();
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.30)';
      ctx.setLineDash([3, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sunX, sunY);
      ctx.lineTo(tx, ty);
      ctx.stroke();
      ctx.restore();
    }

    // Draw Reference Sun marker (5,778 K, 1.0 L_sun)
    this._drawSunMarker(ctx, sunX, sunY, tx, ty);

    // Draw Live Target Star reticle & callout
    if (tx !== null && this.star) {
      this._drawTargetMarker(ctx, tx, ty, clamped);
    }
  }

  _drawSunMarker(ctx, sx, sy, tx, ty) {
    ctx.save();
    // Soft warm glow
    const glow = ctx.createRadialGradient(sx, sy, 1, sx, sy, 11);
    glow.addColorStop(0, 'rgba(255, 240, 195, 0.65)');
    glow.addColorStop(1, 'rgba(255, 210, 120, 0)');
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(sx, sy, 11, 0, Math.PI * 2);
    ctx.fill();

    // Crisp outer ring & center solar dot
    ctx.strokeStyle = '#f2d99b';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.arc(sx, sy, 5.2, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = '#fff5dc';
    ctx.beginPath();
    ctx.arc(sx, sy, 2.2, 0, Math.PI * 2);
    ctx.fill();

    // Place Sun label cleanly away from target if target is nearby
    const targetCloseBelow = tx !== null && Math.abs(tx - sx) < 42 && ty > sy && ty - sy < 34;
    const ly = targetCloseBelow ? sy - 13 : sy + 14;
    ctx.font = '500 9.5px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const label = 'SUN ☉';
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = 'rgba(7, 10, 18, 0.82)';
    ctx.fillRect(sx - tw * 0.5 - 4, ly - 7, tw + 8, 14);
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.35)';
    ctx.lineWidth = 0.8;
    ctx.strokeRect(sx - tw * 0.5 - 4, ly - 7, tw + 8, 14);
    ctx.fillStyle = '#f2d99b';
    ctx.fillText(label, sx, ly + 0.5);
    ctx.restore();
  }

  _drawTargetMarker(ctx, tx, ty, clamped) {
    const p = this.plot;
    const starColor = this.star.physics.color_hex || '#f2d99b';
    const trueCls = this.star.classification.true_class;
    const sizeShort = this.star.size.short || this.star.size.label || '';

    ctx.save();

    // Luminous halo behind reticle
    const glow = ctx.createRadialGradient(tx, ty, 2, tx, ty, 20);
    glow.addColorStop(0, 'rgba(242, 217, 155, 0.55)');
    glow.addColorStop(0.45, 'rgba(223, 191, 125, 0.18)');
    glow.addColorStop(1, 'rgba(223, 191, 125, 0)');
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(tx, ty, 20, 0, Math.PI * 2);
    ctx.fill();

    // Outer target reticle circle
    ctx.strokeStyle = '#f2d99b';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(tx, ty, 9.5, 0, Math.PI * 2);
    ctx.stroke();

    // 4 compass crosshair ticks around reticle
    ctx.strokeStyle = 'rgba(242, 217, 155, 0.92)';
    ctx.lineWidth = 1.2;
    const tickIn = 10.5;
    const tickOut = 15.0;
    ctx.beginPath();
    ctx.moveTo(tx - tickOut, ty); ctx.lineTo(tx - tickIn, ty);
    ctx.moveTo(tx + tickIn, ty);  ctx.lineTo(tx + tickOut, ty);
    ctx.moveTo(tx, ty - tickOut); ctx.lineTo(tx, ty - tickIn);
    ctx.moveTo(tx, ty + tickIn);  ctx.lineTo(tx, ty + tickOut);
    ctx.stroke();

    // Core star dot in its real blackbody color
    ctx.fillStyle = starColor;
    ctx.beginPath();
    ctx.arc(tx, ty, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#060810';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Smart collision-free callout plaque (flips left/right/up/down inside plot bounds)
    const line1 = `TARGET #${this.star.index}`;
    const line2 = clamped
      ? `${trueCls} · OFF-SCALE`
      : `${trueCls} · ${sizeShort.toUpperCase()}`;

    ctx.font = '500 9px "IBM Plex Mono", monospace';
    const w1 = ctx.measureText(line1).width;
    ctx.font = '500 9.5px "IBM Plex Sans", sans-serif';
    const w2 = ctx.measureText(line2).width;
    const boxW = Math.max(w1, w2) + 16;
    const boxH = 30;

    // Decide side
    const spaceRight = (p.left + p.w) - (tx + 18);
    const placeLeft = spaceRight < boxW + 6;
    let bx = placeLeft ? tx - 18 - boxW : tx + 18;
    let by = ty - boxH * 0.5;

    // Clamp box cleanly inside plot area
    bx = Math.max(p.left + 6, Math.min(p.left + p.w - boxW - 6, bx));
    by = Math.max(p.top + 6, Math.min(p.top + p.h - boxH - 22, by));

    // Short leader line from reticle to callout plaque
    const anchorX = placeLeft ? bx + boxW : bx;
    const anchorY = by + boxH * 0.5;
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.72)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(tx + (placeLeft ? -11 : 11), ty);
    ctx.lineTo(anchorX, anchorY);
    ctx.stroke();

    // Callout plaque background + hairline gold border
    ctx.fillStyle = 'rgba(7, 10, 19, 0.90)';
    ctx.fillRect(bx, by, boxW, boxH);
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.65)';
    ctx.lineWidth = 1;
    ctx.strokeRect(bx + 0.5, by + 0.5, boxW - 1, boxH - 1);

    // Accent bar on leading edge of plaque
    ctx.fillStyle = starColor;
    ctx.fillRect(bx + 1, by + 1, 2.5, boxH - 2);

    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '500 8.5px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#dfbf7d';
    ctx.fillText(line1, bx + 8, by + 4);

    ctx.font = '500 9.5px "IBM Plex Sans", sans-serif';
    ctx.fillStyle = '#f3efe4';
    ctx.fillText(line2, bx + 8, by + 15.5);

    ctx.restore();
  }
}
