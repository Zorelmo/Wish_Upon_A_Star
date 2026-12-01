/**
 * Celestial Gold Interactive Hertzsprung–Russell (H-R) Diagram.
 *
 * Lightweight high-DPI Canvas2D widget:
 * - Renders fine gold grid, Stefan–Boltzmann constant-radius lines (0.01..100 R☉),
 *   glowing gold-amber evolutionary regions (Supergiants, Giants, Main Sequence,
 *   White Dwarfs), and real stratified SDSS catalog stars (with procedural fallback).
 * - Click anywhere inside the plot to select and display the nearest catalog star.
 * - Dynamically plots both the Reference Sun (5,778 K, 1.0 L☉) and the currently
 *   selected star with a highlighted target reticle and collision-free callout.
 * - Scales fonts, ticks, margins, and markers smoothly with the UI resolution scale.
 */

const SOLAR_TEFF = 5778.0;
const SOLAR_LUM = 1.0;

// Log-scale axis extents (kept in sync with src/app.py)
const LOG_T_MAX = Math.log10(46000); // left  (hottest O stars)
const LOG_T_MIN = Math.log10(2150);  // right (coolest M stars)
const LOG_L_MIN = -4.35;             // bottom (< 10^-4 L_sun)
const LOG_L_MAX = 6.35;              // top    (> 10^6 L_sun)

const TEMP_TICKS = [40000, 20000, 10000, 6000, 4000, 2500];
const LUM_DECADES = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6];
const ISO_RADII = [0.01, 0.1, 1, 10, 100];

// Standard MK spectral class log-midpoints & boundary temperatures
const SPECTRAL_BANDS = [
  { cls: 'O', teff: 36500, color: '#8eb6ff' },
  { cls: 'B', teff: 17300, color: '#aec9ff' },
  { cls: 'A', teff: 8660,  color: '#dce6ff' },
  { cls: 'F', teff: 6710,  color: '#f5efe0' },
  { cls: 'G', teff: 5585,  color: '#f2d99b' },
  { cls: 'K', teff: 4385,  color: '#e5a45c' },
  { cls: 'M', teff: 2950,  color: '#d97348' },
];
const SPECTRAL_BOUNDARIES = [30000, 10000, 7500, 6000, 5200, 3700];

// Deterministic PRNG for procedural fallback before catalog points arrive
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

// Piece-wise empirical Main Sequence ridge (Pecaut & Mamajek): log10(T) -> log10(L)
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

function generateProceduralFallbackPoints() {
  const rng = mulberry32(20261201);
  const pts = [];

  for (let i = 0; i < 620; i++) {
    const u = rng();
    const logT = LOG_T_MIN + 0.04 + (LOG_T_MAX - LOG_T_MIN - 0.08) * Math.pow(u, 1.18);
    const centerL = mainSequenceLogL(logT);
    const logL = centerL + gaussianRand(rng) * (0.24 + 0.14 * rng());
    if (logL < LOG_L_MIN + 0.1 || logL > LOG_L_MAX - 0.15) continue;
    const hotFrac = (logT - LOG_T_MIN) / (LOG_T_MAX - LOG_T_MIN);
    pts.push({ logT, logL, r: 0.65 + rng() * 1.1, alpha: 0.25 + rng() * 0.48, warm: 1.0 - hotFrac, idx: null });
  }

  for (let i = 0; i < 140; i++) {
    const logT = Math.log10(3100) + rng() * (Math.log10(5500) - Math.log10(3100));
    const ridgeL = 1.65 + (Math.log10(5500) - logT) * 5.2;
    const logL = ridgeL + gaussianRand(rng) * 0.42;
    if (logL < 1.1 || logL > 3.65) continue;
    pts.push({ logT, logL, r: 0.75 + rng() * 1.0, alpha: 0.28 + rng() * 0.44, warm: 0.85, idx: null });
  }

  for (let i = 0; i < 55; i++) {
    const logT = Math.log10(3200) + rng() * (Math.log10(30000) - Math.log10(3200));
    const logL = 4.65 + gaussianRand(rng) * 0.42;
    if (logL < 3.85 || logL > 5.85) continue;
    pts.push({ logT, logL, r: 0.85 + rng() * 1.1, alpha: 0.32 + rng() * 0.46, warm: 0.45, idx: null });
  }

  // White Dwarfs: Stefan-Boltzmann constant-radius slope d(log L)/d(log T) = 4.0
  for (let i = 0; i < 65; i++) {
    const logT = Math.log10(6400) + rng() * (Math.log10(30000) - Math.log10(6400));
    const ridgeL = -3.60 + (logT - Math.log10(6400)) * 4.0;
    const logL = ridgeL + gaussianRand(rng) * 0.24;
    if (logL < -4.1 || logL > -0.75) continue;
    pts.push({ logT, logL, r: 0.7 + rng() * 0.9, alpha: 0.30 + rng() * 0.46, warm: 0.25, idx: null });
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

function getUiScale() {
  const rootPx = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  return Math.max(0.85, Math.min(2.4, rootPx / 16));
}

export class HRDiagram {
  constructor(canvas, hoverEl = null, onPointSelect = null) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.hoverEl = hoverEl;
    this.onPointSelect = onPointSelect;

    this.points = generateProceduralFallbackPoints();
    this.usingRealCatalog = false;
    this.cacheCanvas = document.createElement('canvas');
    this.cacheCtx = this.cacheCanvas.getContext('2d');

    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.uiScale = 1.0;
    this.plot = { left: 48, right: 16, top: 18, bottom: 54, w: 200, h: 200 };

    this.star = null;
    this.hoverCoords = null;
    this.nearestHoverPt = null;
    this.clickRipple = null;
    this._rippleRaf = null;

    this._bindEvents();
    this.resize();
  }

  setCatalogPoints(rawPoints) {
    if (!Array.isArray(rawPoints) || rawPoints.length === 0) return;
    const rng = mulberry32(991177);
    this.points = rawPoints.map((entry) => {
      const logT = Number(entry[0]);
      const logL = Number(entry[1]);
      const idx = entry.length > 2 ? Number(entry[2]) : null;
      const hotFrac = Math.max(0, Math.min(1, (logT - LOG_T_MIN) / (LOG_T_MAX - LOG_T_MIN)));
      return {
        logT,
        logL,
        idx,
        r: 0.72 + rng() * 0.78,
        alpha: 0.34 + rng() * 0.44,
        warm: 1.0 - hotFrac,
      };
    });
    this.usingRealCatalog = true;
    this._renderStaticCache();
    this.draw();
  }

  _findNearestPlottedPoint(x, y, maxPx = 22) {
    if (!this.points.length) return null;
    const maxDist2 = (maxPx * this.uiScale) ** 2;
    let best = null;
    let bestD2 = maxDist2;
    for (const pt of this.points) {
      const px = this._txLog(pt.logT);
      const py = this._tyLog(pt.logL);
      const dx = px - x;
      const dy = py - y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = { pt, x: px, y: py };
      }
    }
    return best;
  }

  _triggerClickRipple(x, y) {
    this.clickRipple = { x, y, start: performance.now(), duration: 420 };
    if (this._rippleRaf) cancelAnimationFrame(this._rippleRaf);
    const step = (now) => {
      if (!this.clickRipple) return;
      const elapsed = now - this.clickRipple.start;
      if (elapsed >= this.clickRipple.duration) {
        this.clickRipple = null;
        this._rippleRaf = null;
        this.draw();
        return;
      }
      this.draw();
      this._rippleRaf = requestAnimationFrame(step);
    };
    this._rippleRaf = requestAnimationFrame(step);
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
        this.nearestHoverPt = this.usingRealCatalog ? this._findNearestPlottedPoint(x, y, 22) : null;
        this.canvas.style.cursor = 'pointer';
        if (this.hoverEl) {
          this.hoverEl.textContent = `${Math.round(this.hoverCoords.teff).toLocaleString()} K · ${fmtLumShort(this.hoverCoords.lum)} · CLICK TO SELECT`;
        }
        this.draw();
      } else if (this.hoverCoords) {
        this.hoverCoords = null;
        this.nearestHoverPt = null;
        this.canvas.style.cursor = 'crosshair';
        if (this.hoverEl) this.hoverEl.textContent = 'CLICK PLOT TO SELECT NEAREST STAR';
        this.draw();
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      if (this.hoverCoords || this.nearestHoverPt) {
        this.hoverCoords = null;
        this.nearestHoverPt = null;
        this.canvas.style.cursor = 'crosshair';
        if (this.hoverEl) this.hoverEl.textContent = 'CLICK PLOT TO SELECT NEAREST STAR';
        this.draw();
      }
    });

    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const p = this.plot;
      if (x < p.left || x > p.left + p.w || y < p.top || y > p.top + p.h) return;

      const logT = LOG_T_MAX - ((x - p.left) / p.w) * (LOG_T_MAX - LOG_T_MIN);
      const logL = LOG_L_MAX - ((y - p.top) / p.h) * (LOG_L_MAX - LOG_L_MIN);
      const teff = Math.pow(10, logT);
      const lum = Math.pow(10, logL);

      this._triggerClickRipple(x, y);
      if (typeof this.onPointSelect === 'function') {
        this.onPointSelect(teff, lum);
      }
    });
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 40) return;

    this.uiScale = getUiScale();
    const s = this.uiScale;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.round(rect.width);
    this.height = Math.round(rect.height);

    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.cacheCanvas.width = this.canvas.width;
    this.cacheCanvas.height = this.canvas.height;

    const compact = this.width < 340 * s;
    const left = Math.round((compact ? 46 : 52) * s);
    const right = Math.round(14 * s);
    const top = Math.round(14 * s);
    const bottom = Math.round((compact ? 52 : 58) * s);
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

  _drawIsoRadiusLines(ctx, compact) {
    const p = this.plot;
    const s = this.uiScale;
    const logSunT = Math.log10(SOLAR_TEFF);

    ctx.save();
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.13)';
    ctx.setLineDash([2 * s, 4 * s]);
    ctx.lineWidth = Math.max(0.8, 0.9 * s);

    for (const rSolar of ISO_RADII) {
      // Stefan-Boltzmann: log10(L) = 2*log10(R) + 4*(log10(T) - log10(5778))
      const twoLogR = 2.0 * Math.log10(rSolar);
      const yLeft = this._tyLog(twoLogR + 4.0 * (LOG_T_MAX - logSunT));
      const yRight = this._tyLog(twoLogR + 4.0 * (LOG_T_MIN - logSunT));

      ctx.beginPath();
      ctx.moveTo(p.left, yLeft);
      ctx.lineTo(p.left + p.w, yRight);
      ctx.stroke();

      // Discreet inline radius label near right or top edge of plot
      const label = `${rSolar} R☉`;
      ctx.save();
      ctx.setLineDash([]);
      ctx.font = `400 ${(compact ? 8 : 8.5) * s}px "IBM Plex Mono", monospace`;
      ctx.fillStyle = 'rgba(218, 185, 118, 0.42)';

      // Compute slope angle in screen pixels
      const dxPx = p.w;
      const dyPx = yRight - yLeft;
      const angle = Math.atan2(dyPx, dxPx);

      // Find an unobtrusive point along the line inside the plot box
      let tParam = 0.86;
      if (rSolar === 100) tParam = 0.36;
      else if (rSolar === 10) tParam = 0.72;
      else if (rSolar === 1) tParam = 0.88;
      else if (rSolar === 0.1) tParam = 0.88;
      else if (rSolar === 0.01) tParam = 0.50;

      const lx = p.left + dxPx * tParam;
      const ly = yLeft + dyPx * tParam;
      if (lx > p.left + 20 * s && lx < p.left + p.w - 14 * s && ly > p.top + 12 * s && ly < p.top + p.h - 22 * s) {
        ctx.translate(lx, ly - 4 * s);
        ctx.rotate(angle);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(label, 0, 0);
      }
      ctx.restore();
    }
    ctx.restore();
  }

  _renderStaticCache() {
    const ctx = this.cacheCtx;
    const p = this.plot;
    const s = this.uiScale;
    const compact = this.width < 340 * s;

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    // Subtle deep-midnight plot interior gradient
    const bgGrad = ctx.createLinearGradient(p.left, p.top, p.left, p.top + p.h);
    bgGrad.addColorStop(0, 'rgba(9, 13, 24, 0.78)');
    bgGrad.addColorStop(1, 'rgba(5, 7, 14, 0.88)');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(p.left, p.top, p.w, p.h);

    // Clip to plot interior for grid, iso-radius lines, glowing regions, and star scatter
    ctx.save();
    ctx.beginPath();
    ctx.rect(p.left, p.top, p.w, p.h);
    ctx.clip();

    // 1. Fine hairline champagne-gold grid
    ctx.strokeStyle = 'rgba(218, 185, 118, 0.10)';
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

    // 1b. Constant-radius Stefan-Boltzmann iso-radius diagonals
    this._drawIsoRadiusLines(ctx, compact);

    // 2. Soft glowing gold-amber evolutionary regions
    this._drawRegionGlow(
      ctx,
      this._tx(8800),
      this._tyLog(4.85),
      p.w * 0.38,
      p.h * 0.085,
      -0.02,
      'rgba(226, 187, 112, 0.20)',
      'rgba(204, 154, 78, 0.07)'
    );

    this._drawRegionGlow(
      ctx,
      this._tx(4200),
      this._tyLog(2.25),
      p.w * 0.16,
      p.h * 0.125,
      -0.32,
      'rgba(224, 142, 74, 0.24)',
      'rgba(196, 112, 52, 0.08)'
    );

    // Main Sequence glow band
    this._drawRegionGlow(
      ctx,
      this._tx(18000),
      this._tyLog(3.15),
      p.w * 0.22,
      p.h * 0.06,
      0.78,
      'rgba(232, 206, 142, 0.13)',
      'rgba(214, 180, 112, 0.03)'
    );
    this._drawRegionGlow(
      ctx,
      this._tx(6800),
      this._tyLog(0.55),
      p.w * 0.25,
      p.h * 0.065,
      0.78,
      'rgba(235, 200, 126, 0.17)',
      'rgba(214, 174, 96, 0.05)'
    );
    this._drawRegionGlow(
      ctx,
      this._tx(3400),
      this._tyLog(-2.1),
      p.w * 0.18,
      p.h * 0.055,
      0.86,
      'rgba(224, 152, 78, 0.15)',
      'rgba(196, 118, 52, 0.04)'
    );

    // White Dwarfs
    this._drawRegionGlow(
      ctx,
      this._tx(13500),
      this._tyLog(-2.15),
      p.w * 0.23,
      p.h * 0.055,
      0.56,
      'rgba(224, 198, 138, 0.19)',
      'rgba(196, 168, 110, 0.06)'
    );

    // 3. Real SDSS catalog scatter (or fallback) in Celestial Gold-Amber spectrum
    const dotScale = (compact ? 0.85 : 1.0) * s;
    for (const pt of this.points) {
      const x = this._txLog(pt.logT);
      const y = this._tyLog(pt.logL);
      const r = pt.r * dotScale;
      const red = Math.round(246 - pt.warm * 14);
      const grn = Math.round(228 - pt.warm * 68);
      const blu = Math.round(180 - pt.warm * 102);
      ctx.fillStyle = `rgba(${red}, ${grn}, ${blu}, ${pt.alpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Region Labels (accurately anchored to their evolutionary branches)
    ctx.font = `500 ${(compact ? 10 : 11) * s}px "IBM Plex Sans", sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(243, 232, 204, 0.90)';
    ctx.shadowColor = 'rgba(6, 8, 16, 0.96)';
    ctx.shadowBlur = 5 * s;

    ctx.fillText('Supergiants', this._tx(6800), this._tyLog(4.95));
    ctx.fillText('Giants', this._tx(4550), this._tyLog(2.55));
    ctx.fillText('White Dwarfs', this._tx(16500), this._tyLog(-2.85));

    // Rotate "Main Sequence" gently along the actual Main Sequence ridge
    ctx.save();
    const msX0 = this._tx(14000);
    const msY0 = this._tyLog(mainSequenceLogL(Math.log10(14000)));
    const msX1 = this._tx(4500);
    const msY1 = this._tyLog(mainSequenceLogL(Math.log10(4500)));
    const msAngle = Math.atan2(msY1 - msY0, msX1 - msX0);
    const msMidX = this._tx(8800);
    const msMidY = this._tyLog(mainSequenceLogL(Math.log10(8800)));
    ctx.translate(msMidX, msMidY - 12 * s);
    ctx.rotate(msAngle);
    ctx.fillText('Main Sequence', 0, 0);
    ctx.restore();
    ctx.shadowBlur = 0;

    // 5. Spectral Class letters & subtle boundary dividers along bottom interior border
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.22)';
    ctx.lineWidth = 1;
    for (const bt of SPECTRAL_BOUNDARIES) {
      const bx = Math.round(this._tx(bt)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(bx, p.top + p.h - Math.round(16 * s));
      ctx.lineTo(bx, p.top + p.h);
      ctx.stroke();
    }

    ctx.font = `500 ${(compact ? 9.5 : 10.5) * s}px "IBM Plex Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    for (const band of SPECTRAL_BANDS) {
      const x = this._tx(band.teff);
      ctx.fillStyle = band.color;
      ctx.fillText(band.cls, x, p.top + p.h - 4 * s);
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
    ctx.font = `400 ${9.5 * s}px "IBM Plex Mono", monospace`;
    for (const dec of LUM_DECADES) {
      if (compact && Math.abs(dec) % 2 === 1) continue;
      const y = this._tyLog(dec);
      ctx.fillText(`10${supMap[String(dec)]}`, p.left - 6 * s, y);
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.36)';
      ctx.beginPath();
      ctx.moveTo(p.left - 3 * s, Math.round(y) + 0.5);
      ctx.lineTo(p.left, Math.round(y) + 0.5);
      ctx.stroke();
    }

    // Y-Axis title (rotated)
    ctx.save();
    ctx.translate(13 * s, p.top + p.h * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `500 ${10.5 * s}px "IBM Plex Sans", sans-serif`;
    ctx.fillStyle = 'rgba(223, 191, 125, 0.88)';
    ctx.fillText('Luminosity  L / L☉', 0, 0);
    ctx.restore();

    // 8. X-Axis temperature ticks
    ctx.fillStyle = 'rgba(210, 196, 166, 0.84)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.font = `400 ${9 * s}px "IBM Plex Mono", monospace`;
    const xTicks = compact ? [40000, 15000, 6000, 3000] : [40000, 20000, 10000, 6000, 4000, 2500];
    for (const t of xTicks) {
      const x = this._tx(t);
      ctx.fillText(t >= 10000 ? `${t / 1000}k` : t.toLocaleString(), x, p.top + p.h + 5 * s);
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.36)';
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, p.top + p.h);
      ctx.lineTo(Math.round(x) + 0.5, p.top + p.h + 3 * s);
      ctx.stroke();
    }

    // X-Axis title
    ctx.font = `500 ${10.5 * s}px "IBM Plex Sans", sans-serif`;
    ctx.fillStyle = 'rgba(223, 191, 125, 0.88)';
    ctx.fillText('Surface Temperature (K)  ·  Spectral Class', p.left + p.w * 0.5, p.top + p.h + 23 * s);
  }

  setStar(star) {
    this.star = star;
    this.draw();
  }

  draw() {
    if (!this.width || !this.height) return;
    const ctx = this.ctx;
    const p = this.plot;
    const s = this.uiScale;

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    // Blit cached static H-R background
    ctx.drawImage(this.cacheCanvas, 0, 0, this.width, this.height);

    // Subtle hover crosshair & nearest-dot snap preview
    if (this.hoverCoords) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(p.left, p.top, p.w, p.h);
      ctx.clip();
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.24)';
      ctx.setLineDash([3 * s, 3 * s]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(this.hoverCoords.x, p.top);
      ctx.lineTo(this.hoverCoords.x, p.top + p.h);
      ctx.moveTo(p.left, this.hoverCoords.y);
      ctx.lineTo(p.left + p.w, this.hoverCoords.y);
      ctx.stroke();

      if (this.nearestHoverPt) {
        ctx.setLineDash([]);
        ctx.strokeStyle = 'rgba(242, 217, 155, 0.72)';
        ctx.lineWidth = 1.1 * s;
        ctx.beginPath();
        ctx.arc(this.nearestHoverPt.x, this.nearestHoverPt.y, 4.8 * s, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Expanding gold click ripple
    if (this.clickRipple) {
      const prog = Math.min(1, (performance.now() - this.clickRipple.start) / this.clickRipple.duration);
      const ease = 1 - Math.pow(1 - prog, 3);
      ctx.save();
      ctx.beginPath();
      ctx.rect(p.left, p.top, p.w, p.h);
      ctx.clip();
      ctx.strokeStyle = `rgba(242, 217, 155, ${(0.85 * (1 - prog)).toFixed(3)})`;
      ctx.lineWidth = 1.4 * s;
      ctx.beginPath();
      ctx.arc(this.clickRipple.x, this.clickRipple.y, (4 + 22 * ease) * s, 0, Math.PI * 2);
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
      tx = Math.max(p.left + 8 * s, Math.min(p.left + p.w - 8 * s, rawX));
      ty = Math.max(p.top + 8 * s, Math.min(p.top + p.h - 20 * s, rawY));
      clamped = Math.abs(tx - rawX) > 2 || Math.abs(ty - rawY) > 2;
    }

    // Subtle dashed comparison line between Sun and Target Star
    if (tx !== null && Math.hypot(tx - sunX, ty - sunY) > 16 * s) {
      ctx.save();
      ctx.strokeStyle = 'rgba(223, 191, 125, 0.30)';
      ctx.setLineDash([3 * s, 4 * s]);
      ctx.lineWidth = Math.max(1, s);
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
    const s = this.uiScale;
    ctx.save();

    const glow = ctx.createRadialGradient(sx, sy, 1 * s, sx, sy, 11 * s);
    glow.addColorStop(0, 'rgba(255, 240, 195, 0.65)');
    glow.addColorStop(1, 'rgba(255, 210, 120, 0)');
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(sx, sy, 11 * s, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#f2d99b';
    ctx.lineWidth = 1.25 * s;
    ctx.beginPath();
    ctx.arc(sx, sy, 5.2 * s, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = '#fff5dc';
    ctx.beginPath();
    ctx.arc(sx, sy, 2.2 * s, 0, Math.PI * 2);
    ctx.fill();

    const targetCloseBelow = tx !== null && Math.abs(tx - sx) < 42 * s && ty > sy && ty - sy < 34 * s;
    const ly = targetCloseBelow ? sy - 13 * s : sy + 14 * s;
    ctx.font = `500 ${9.5 * s}px "IBM Plex Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const label = 'SUN ☉';
    const tw = ctx.measureText(label).width;
    const padX = 4 * s;
    const boxH = 14 * s;
    ctx.fillStyle = 'rgba(7, 10, 18, 0.82)';
    ctx.fillRect(sx - tw * 0.5 - padX, ly - boxH * 0.5, tw + padX * 2, boxH);
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.35)';
    ctx.lineWidth = Math.max(0.8, 0.8 * s);
    ctx.strokeRect(sx - tw * 0.5 - padX, ly - boxH * 0.5, tw + padX * 2, boxH);
    ctx.fillStyle = '#f2d99b';
    ctx.fillText(label, sx, ly + 0.5 * s);
    ctx.restore();
  }

  _drawTargetMarker(ctx, tx, ty, clamped) {
    const p = this.plot;
    const s = this.uiScale;
    const starColor = this.star.physics.color_hex || '#f2d99b';
    const trueCls = this.star.classification.true_class;
    const sizeShort = this.star.size.short || this.star.size.label || '';

    ctx.save();

    const glow = ctx.createRadialGradient(tx, ty, 2 * s, tx, ty, 20 * s);
    glow.addColorStop(0, 'rgba(242, 217, 155, 0.55)');
    glow.addColorStop(0.45, 'rgba(223, 191, 125, 0.18)');
    glow.addColorStop(1, 'rgba(223, 191, 125, 0)');
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(tx, ty, 20 * s, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#f2d99b';
    ctx.lineWidth = 1.4 * s;
    ctx.beginPath();
    ctx.arc(tx, ty, 9.5 * s, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(242, 217, 155, 0.92)';
    ctx.lineWidth = 1.2 * s;
    const tickIn = 10.5 * s;
    const tickOut = 15.0 * s;
    ctx.beginPath();
    ctx.moveTo(tx - tickOut, ty); ctx.lineTo(tx - tickIn, ty);
    ctx.moveTo(tx + tickIn, ty);  ctx.lineTo(tx + tickOut, ty);
    ctx.moveTo(tx, ty - tickOut); ctx.lineTo(tx, ty - tickIn);
    ctx.moveTo(tx, ty + tickIn);  ctx.lineTo(tx, ty + tickOut);
    ctx.stroke();

    ctx.fillStyle = starColor;
    ctx.beginPath();
    ctx.arc(tx, ty, 4.2 * s, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#060810';
    ctx.lineWidth = 1 * s;
    ctx.stroke();

    // Smart collision-free callout plaque
    const line1 = `TARGET #${this.star.index}`;
    const line2 = clamped
      ? `${trueCls} · OFF-SCALE`
      : `${trueCls} · ${sizeShort.toUpperCase()}`;

    ctx.font = `500 ${9 * s}px "IBM Plex Mono", monospace`;
    const w1 = ctx.measureText(line1).width;
    ctx.font = `500 ${9.5 * s}px "IBM Plex Sans", sans-serif`;
    const w2 = ctx.measureText(line2).width;
    const boxW = Math.max(w1, w2) + 16 * s;
    const boxH = 30 * s;

    const spaceRight = (p.left + p.w) - (tx + 18 * s);
    const placeLeft = spaceRight < boxW + 6 * s;
    let bx = placeLeft ? tx - 18 * s - boxW : tx + 18 * s;
    let by = ty - boxH * 0.5;

    bx = Math.max(p.left + 6 * s, Math.min(p.left + p.w - boxW - 6 * s, bx));
    by = Math.max(p.top + 6 * s, Math.min(p.top + p.h - boxH - 22 * s, by));

    const anchorX = placeLeft ? bx + boxW : bx;
    const anchorY = by + boxH * 0.5;
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.72)';
    ctx.lineWidth = Math.max(1, s);
    ctx.beginPath();
    ctx.moveTo(tx + (placeLeft ? -11 * s : 11 * s), ty);
    ctx.lineTo(anchorX, anchorY);
    ctx.stroke();

    ctx.fillStyle = 'rgba(7, 10, 19, 0.92)';
    ctx.fillRect(bx, by, boxW, boxH);
    ctx.strokeStyle = 'rgba(223, 191, 125, 0.65)';
    ctx.lineWidth = 1;
    ctx.strokeRect(bx + 0.5, by + 0.5, boxW - 1, boxH - 1);

    ctx.fillStyle = starColor;
    ctx.fillRect(bx + 1, by + 1, 2.5 * s, boxH - 2);

    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = `500 ${8.5 * s}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = '#dfbf7d';
    ctx.fillText(line1, bx + 8 * s, by + 4 * s);

    ctx.font = `500 ${9.5 * s}px "IBM Plex Sans", sans-serif`;
    ctx.fillStyle = '#f3efe4';
    ctx.fillText(line2, bx + 8 * s, by + 15.5 * s);

    ctx.restore();
  }
}
