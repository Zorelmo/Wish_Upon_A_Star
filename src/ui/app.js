/**
 * Wish Upon A Star — Celestial Gold UI Controller & PyWebView Bridge
 */
import { StarScene } from './star_scene.js';
import { HRDiagram } from './hr_diagram.js';

const STORAGE_KEY_WISH_FX = 'wishUponAStar.wishAnimations';

function loadInitialWishAnimationsPref() {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY_WISH_FX);
    if (saved === 'true') return true;
    if (saved === 'false') return false;
  } catch {
    // Ignore storage access errors in restricted WebView contexts
  }
  return !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

const state = {
  catalog: null,
  model: null,
  star: null,
  uiScale: 1.0,
  panelCollapsed: false,
  hrMinimized: window.innerWidth < 1260,
  hrExpanded: false,
  paused: false,
  sunRef: false,
  wishAnimations: loadInitialWishAnimationsPref(),
  wishInProgress: false,
  classFilter: 'ALL',
  sizeFilter: 'ALL',
  showAllProbs: false,
  toastTimer: null,
};

const $ = (id) => document.getElementById(id);

const dom = {
  app: $('app'),
  viewport: $('viewport-container'),
  canvas: $('star-canvas'),
  inspector: $('inspector'),
  viewportHud: $('viewport-hud'),
  wishCtaDock: $('wish-cta-dock'),
  labelPrimary: $('label-primary'),
  labelPrimaryText: $('label-primary-text'),
  labelSun: $('label-sun'),
  headerCrumb: $('header-crumb'),
  indexForm: $('index-form'),
  indexInput: $('star-index-input'),
  btnPrev: $('btn-prev'),
  btnNext: $('btn-next'),
  btnRandom: $('btn-random'),
  btnToggleHR: $('btn-toggle-hr'),
  btnShortcuts: $('btn-shortcuts'),
  btnTogglePanel: $('btn-toggle-panel'),
  togglePanelLabel: $('toggle-panel-label'),

  hrWidget: $('hr-widget'),
  hrPanel: $('hr-panel'),
  hrCanvas: $('hr-canvas'),
  btnHRRestore: $('btn-hr-restore'),
  btnHRMinimize: $('btn-hr-minimize'),
  btnHRExpand: $('btn-hr-expand'),
  hrTabSummary: $('hr-tab-summary'),
  hrLegendTargetDot: $('hr-legend-target-dot'),
  hrTargetReadout: $('hr-target-readout'),
  hrHoverReadout: $('hr-hover-readout'),

  hudSwatch: $('hud-swatch'),
  hudClassLabel: $('hud-class-label'),
  hudSizeLabel: $('hud-size-label'),
  hudMetaLine: $('hud-meta-line'),
  btnHudPlay: $('btn-hud-play'),
  simIndicator: $('sim-indicator'),
  simStatusText: $('sim-status-text'),
  hudScaleReadout: $('hud-scale-readout'),
  hudSunNote: $('hud-sun-note'),

  truthBadge: $('truth-badge'),
  starColorBar: $('star-color-bar'),
  valPredClass: $('val-pred-class'),
  valClassSuffix: $('val-class-suffix'),
  valPredName: $('val-pred-name'),
  valConfidence: $('val-confidence'),
  valSizeLabel: $('val-size-label'),
  valSizeSub: $('val-size-sub'),
  modelCaption: $('model-caption'),
  btnProbExpand: $('btn-prob-expand'),
  probBars: $('prob-bars'),

  teffSourceNote: $('teff-source-note'),
  valTeff: $('val-teff'),
  valLogg: $('val-logg'),
  valFeh: $('val-feh'),
  valRadius: $('val-radius'),
  valLuminosity: $('val-luminosity'),
  valSn: $('val-sn'),

  magU: $('mag-u'),
  magG: $('mag-g'),
  magR: $('mag-r'),
  magI: $('mag-i'),
  magZ: $('mag-z'),
  colUG: $('col-ug'),
  colGR: $('col-gr'),
  colRI: $('col-ri'),
  colIZ: $('col-iz'),
  valCoords: $('val-coords'),
  valSubclass: $('val-subclass'),

  filterCount: $('filter-count'),
  filterClass: $('filter-class'),
  filterSize: $('filter-size'),

  sliderRotation: $('slider-rotation'),
  valRotation: $('val-rotation'),
  sliderConvection: $('slider-convection'),
  valConvection: $('val-convection'),
  sliderBloom: $('slider-bloom'),
  valBloom: $('val-bloom'),
  btnWishFx: $('btn-wish-fx'),
  wishFxState: $('wish-fx-state'),
  btnPlayPause: $('btn-play-pause'),
  playPauseLabel: $('play-pause-label'),
  btnSunRef: $('btn-sun-ref'),
  btnResetView: $('btn-reset-view'),

  footerCatalog: $('footer-catalog'),
  toast: $('toast'),
  loadingOverlay: $('loading-overlay'),
  loadingMessage: $('loading-message'),
  shortcutsModal: $('shortcuts-modal'),
  btnCloseShortcuts: $('btn-close-shortcuts'),

  wishOverlay: $('wish-overlay'),
  wishParticles: $('wish-particles'),
  wishText: $('wish-text'),

  uiTooltip: $('ui-tooltip'),
  uiTooltipTitle: $('ui-tooltip-title'),
  uiTooltipSub: $('ui-tooltip-sub'),
  uiTooltipDesc: $('ui-tooltip-desc'),
};

let scene = null;
let hrDiagram = null;
let stardust = null;
let activeWishController = null;

// ---------------------------------------------------------------------------
// Color Legibility Boost (Ensures dark classes like L/T glow vividly on black)
// ---------------------------------------------------------------------------
function hexToRgb(hex) {
  const clean = String(hex || '#f2d99b').replace('#', '').trim();
  const full = clean.length === 3
    ? clean.split('').map((c) => c + c).join('')
    : clean.padEnd(6, '0').slice(0, 6);
  const num = parseInt(full, 16);
  if (Number.isNaN(num)) return { r: 242, g: 217, b: 155 };
  return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 };
}

function rgbToHsl(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const l = (max + min) / 2;
  let h = 0;
  let s = 0;
  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    switch (max) {
      case rn: h = (gn - bn) / d + (gn < bn ? 6 : 0); break;
      case gn: h = (bn - rn) / d + 2; break;
      default: h = (rn - gn) / d + 4; break;
    }
    h /= 6;
  }
  return { h, s, l };
}

function hslToRgb(h, s, l) {
  if (s === 0) {
    const v = Math.round(l * 255);
    return { r: v, g: v, b: v };
  }
  const hue2rgb = (p, q, t) => {
    let tt = t;
    if (tt < 0) tt += 1;
    if (tt > 1) tt -= 1;
    if (tt < 1 / 6) return p + (q - p) * 6 * tt;
    if (tt < 1 / 2) return q;
    if (tt < 2 / 3) return p + (q - p) * (2 / 3 - tt) * 6;
    return p;
  };
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  return {
    r: Math.round(hue2rgb(p, q, h + 1 / 3) * 255),
    g: Math.round(hue2rgb(p, q, h) * 255),
    b: Math.round(hue2rgb(p, q, h - 1 / 3) * 255),
  };
}

function boostColorForDarkBg(hex) {
  const { r, g, b } = hexToRgb(hex);
  const hsl = rgbToHsl(r, g, b);
  // Lift very dark star colors (e.g., T/L brown dwarfs) while preserving authentic hue
  const boostedL = Math.max(hsl.l, 0.66);
  const boostedS = hsl.s > 0.08 ? Math.max(hsl.s, 0.58) : hsl.s;
  const out = hslToRgb(hsl.h, boostedS, Math.min(0.92, boostedL));
  return {
    r: out.r,
    g: out.g,
    b: out.b,
    textColor: `rgb(${out.r}, ${out.g}, ${out.b})`,
    glowColor: `rgba(${out.r}, ${out.g}, ${out.b}, 0.80)`,
    glowSoft: `rgba(${out.r}, ${out.g}, ${out.b}, 0.36)`,
  };
}

// ---------------------------------------------------------------------------
// Lightweight Stardust Particle Engine (Runs ONLY While Wish Overlay Is Active)
// ---------------------------------------------------------------------------
class WishStardustEngine {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.particles = [];
    this.running = false;
    this.spawningEnabled = true;
    this.globalAlpha = 1.0;
    this._fadeOut = null;
    this.rafId = null;
    this.lastTime = 0;
    this.dpr = 1;
    this.width = 0;
    this.height = 0;
    this.starRgb = { r: 242, g: 217, b: 155 };
    this._ambientAcc = 0;
  }

  resize() {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
  }

  start(starRgb) {
    this.starRgb = starRgb || { r: 242, g: 217, b: 155 };
    this.resize();
    this.particles = [];
    this._ambientAcc = 0;
    this.spawningEnabled = true;
    this.globalAlpha = 1.0;
    this._fadeOut = null;

    // Seed gentle ambient stardust drifting across the cosmic dark veil
    const seedCount = 38;
    for (let i = 0; i < seedCount; i++) {
      this._spawnAmbient(true);
    }

    this.running = true;
    this.lastTime = performance.now();
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = requestAnimationFrame(this._tick);
  }

  beginFadeOut(durationMs = 900) {
    this.spawningEnabled = false;
    if (!this.running) return;
    this._fadeOut = {
      start: performance.now(),
      duration: Math.max(120, durationMs),
      startAlpha: this.globalAlpha,
    };
  }

  stop() {
    this.running = false;
    this.spawningEnabled = false;
    this._fadeOut = null;
    this.globalAlpha = 1.0;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.particles = [];
    if (this.ctx && this.canvas.width && this.canvas.height) {
      this.ctx.setTransform(1, 0, 0, 1, 0, 0);
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  _pickColor(starBias = 0.25) {
    if (Math.random() < starBias) {
      return this.starRgb;
    }
    const golds = [
      { r: 255, g: 244, b: 212 },
      { r: 242, g: 217, b: 155 },
      { r: 223, g: 191, b: 125 },
      { r: 205, g: 162, b: 92 },
    ];
    return golds[Math.floor(Math.random() * golds.length)];
  }

  _spawnAmbient(initial = false) {
    const s = state.uiScale || 1;
    const col = this._pickColor(0.28);
    const life = 3.0 + Math.random() * 3.4;
    this.particles.push({
      x: Math.random() * this.width,
      y: Math.random() * this.height,
      vx: (Math.random() - 0.5) * 11 * s,
      vy: -(4.5 + Math.random() * 10.5) * s,
      size: (0.9 + Math.random() * 1.9) * s,
      age: initial ? Math.random() * life * 0.45 : 0,
      life,
      alpha: 0.28 + Math.random() * 0.45,
      twinkleSpeed: 2.0 + Math.random() * 3.8,
      phase: Math.random() * Math.PI * 2,
      sparkle: Math.random() < 0.22,
      col,
    });
  }

  burstAtRect(rect, { count = 18, starBias = 0.25 } = {}) {
    if (!this.running || !this.spawningEnabled || !rect || rect.width <= 0) return;
    const s = state.uiScale || 1;
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const rx = Math.max(18 * s, rect.width * 0.55);
    const ry = Math.max(12 * s, rect.height * 0.36);

    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const dist = 0.25 + Math.random() * 0.85;
      const x = cx + Math.cos(ang) * rx * dist;
      const y = cy + Math.sin(ang) * ry * dist;
      const speed = (12 + Math.random() * 40) * s;
      const col = this._pickColor(starBias);
      this.particles.push({
        x,
        y,
        vx: Math.cos(ang) * speed * 0.82 + (Math.random() - 0.5) * 10 * s,
        vy: Math.sin(ang) * speed * 0.52 - (8 + Math.random() * 20) * s,
        size: (1.1 + Math.random() * 2.3) * s,
        age: 0,
        life: 1.55 + Math.random() * 1.65,
        alpha: 0.62 + Math.random() * 0.38,
        twinkleSpeed: 3.8 + Math.random() * 4.8,
        phase: Math.random() * Math.PI * 2,
        sparkle: Math.random() < (starBias > 0.5 ? 0.44 : 0.26),
        col,
      });
    }
  }

  _drawSparkle(ctx, x, y, r, colorStr) {
    ctx.fillStyle = colorStr;
    ctx.beginPath();
    ctx.moveTo(x, y - r * 2.2);
    ctx.lineTo(x + r * 0.42, y - r * 0.42);
    ctx.lineTo(x + r * 2.2, y);
    ctx.lineTo(x + r * 0.42, y + r * 0.42);
    ctx.lineTo(x, y + r * 2.2);
    ctx.lineTo(x - r * 0.42, y + r * 0.42);
    ctx.lineTo(x - r * 2.2, y);
    ctx.lineTo(x - r * 0.42, y - r * 0.42);
    ctx.closePath();
    ctx.fill();
  }

  _tick = (now) => {
    if (!this.running) return;
    const dt = Math.min((now - this.lastTime) / 1000, 0.05);
    this.lastTime = now;

    if (this._fadeOut) {
      const prog = Math.min(1, (now - this._fadeOut.start) / this._fadeOut.duration);
      // Smooth ease-in-out cubic decay so stardust evaporates gently
      const eased = prog < 0.5
        ? 4 * prog * prog * prog
        : 1 - Math.pow(-2 * prog + 2, 3) / 2;
      this.globalAlpha = Math.max(0, this._fadeOut.startAlpha * (1 - eased));
    }

    if (this.spawningEnabled) {
      this._ambientAcc += dt;
      if (this._ambientAcc > 0.11 && this.particles.length < 185) {
        this._ambientAcc = 0;
        this._spawnAmbient(false);
      }
    }

    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    if (this.globalAlpha > 0.004) {
      ctx.globalCompositeOperation = 'lighter';
      const alive = [];
      for (let i = 0; i < this.particles.length; i++) {
        const p = this.particles[i];
        p.age += dt;
        if (p.age >= p.life) continue;

        p.vx *= Math.pow(0.58, dt);
        p.vy *= Math.pow(0.72, dt);
        p.x += p.vx * dt;
        p.y += p.vy * dt;

        const t = p.age / p.life;
        const fadeIn = Math.min(1, t / 0.15);
        const fadeOut = Math.pow(1 - t, 1.35);
        const twinkle = 0.68 + 0.32 * Math.sin(p.age * p.twinkleSpeed + p.phase);
        const a = p.alpha * fadeIn * fadeOut * twinkle * this.globalAlpha;
        if (a <= 0.006) {
          alive.push(p);
          continue;
        }

        const { r, g, b } = p.col;
        const haloR = p.size * 3.1;
        const grad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, haloR);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${(a * 0.72).toFixed(3)})`);
        grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(p.x, p.y, haloR, 0, Math.PI * 2);
        ctx.fill();

        if (p.sparkle) {
          this._drawSparkle(ctx, p.x, p.y, p.size * 0.95, `rgba(255, 250, 236, ${(a * 0.95).toFixed(3)})`);
        } else {
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${Math.min(1, a * 1.15).toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.size * 0.65, 0, Math.PI * 2);
          ctx.fill();
        }
        alive.push(p);
      }

      this.particles = alive;
      ctx.globalCompositeOperation = 'source-over';
    }

    this.rafId = requestAnimationFrame(this._tick);
  };
}

// ---------------------------------------------------------------------------
// Resolution Scaling (1080p Maximized Baseline = 1.0x -> 1440p ~1.33x -> 4K 2.0x)
// ---------------------------------------------------------------------------
function computeUiScale() {
  const wScale = window.innerWidth / 1920;
  const hScale = window.innerHeight / 1008;
  return Math.max(1.0, Math.min(2.25, Math.min(wScale, hScale)));
}

function applyResolutionScale() {
  const scale = computeUiScale();
  state.uiScale = scale;
  document.documentElement.style.fontSize = `${(16 * scale).toFixed(3)}px`;
  document.documentElement.style.setProperty('--ui-scale', scale.toFixed(4));
  if (scene) scene.setUiScale(scale);
  if (stardust && stardust.running) stardust.resize();
  if (hrDiagram && !state.hrMinimized) {
    requestAnimationFrame(() => hrDiagram.resize());
  }
  requestAnimationFrame(updateSceneCentering);
}

// ---------------------------------------------------------------------------
// Formatting Helpers
// ---------------------------------------------------------------------------
function fmtNum(val, decimals = 2, suffix = '') {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${Number(val).toFixed(decimals)}${suffix}`;
}

function fmtSigned(val, decimals = 2, suffix = '') {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  const n = Number(val);
  return `${n >= 0 ? '+' : ''}${n.toFixed(decimals)}${suffix}`;
}

function fmtLuminosity(lum) {
  if (lum === null || lum === undefined) return '—';
  if (lum >= 1000) return `${Math.round(lum).toLocaleString()} L☉`;
  if (lum >= 10) return `${lum.toFixed(1)} L☉`;
  if (lum >= 0.1) return `${lum.toFixed(2)} L☉`;
  if (lum >= 0.001) return `${lum.toFixed(4)} L☉`;
  return `${lum.toExponential(1)} L☉`;
}

function showToast(msg, isError = false) {
  dom.toast.textContent = msg;
  dom.toast.classList.toggle('error', isError);
  dom.toast.classList.add('visible');
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    dom.toast.classList.remove('visible');
  }, 2400);
}

function syncSliderFill(inputEl) {
  const min = parseFloat(inputEl.min) || 0;
  const max = parseFloat(inputEl.max) || 1;
  const val = parseFloat(inputEl.value) || 0;
  const pct = Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
  inputEl.style.setProperty('--pct', `${pct.toFixed(1)}%`);
}

function computeCameraOffsetPx() {
  const panelW = state.panelCollapsed
    ? 0
    : (dom.inspector?.getBoundingClientRect().width || Math.round(368 * state.uiScale));

  let hrShift = 0;
  if (!state.hrMinimized && window.innerWidth >= 1180) {
    const hrRectW = dom.hrPanel?.getBoundingClientRect().width || Math.round((state.hrExpanded ? 476 : 352) * state.uiScale);
    const maxSafeShift = Math.max(0, (window.innerWidth - panelW) * 0.42);
    hrShift = Math.min(hrRectW + 20 * state.uiScale, maxSafeShift);
  }
  return panelW + hrShift;
}

function updateWishCtaLayout() {
  const s = state.uiScale;
  const panelW = state.panelCollapsed
    ? 0
    : (dom.inspector?.getBoundingClientRect().width || Math.round(368 * s));
  const openW = Math.max(320, window.innerWidth - panelW);
  const idealCenter = openW * 0.5;

  const ctaW = dom.wishCtaDock?.getBoundingClientRect().width || 248 * s;
  const halfCta = ctaW * 0.5;
  const pad = 16 * s;

  // Measure bottom-left HUD right edge and bottom-right H-R widget left edge
  const hudRect = dom.viewportHud?.getBoundingClientRect();
  const minLeftEdge = hudRect ? hudRect.right + pad : 28 * s;

  const hrRect = dom.hrWidget?.getBoundingClientRect();
  const maxRightEdge = (hrRect && hrRect.width > 0)
    ? hrRect.left - pad
    : openW - 24 * s;

  const availW = maxRightEdge - minLeftEdge;
  let targetCenter = idealCenter;
  let bottomPx = 24 * s;

  if (availW >= ctaW + 8 * s) {
    // Keep optically centered in the open 3D viewport, nudging only if needed to avoid HUD or H-R
    targetCenter = Math.max(minLeftEdge + halfCta, Math.min(maxRightEdge - halfCta, idealCenter));
  } else {
    // On tight windows with expanded H-R, lift CTA neatly above the bottom-left HUD line
    const fallbackRight = (hrRect && hrRect.width > 0 && !state.hrMinimized)
      ? Math.max(halfCta + 20 * s, hrRect.left - pad)
      : openW - 20 * s;
    targetCenter = Math.max(halfCta + 20 * s, Math.min(fallbackRight - halfCta, idealCenter));
    bottomPx = (hudRect ? hudRect.height + 34 * s : 64 * s);
  }

  document.documentElement.style.setProperty('--wish-cta-left', `${Math.round(targetCenter)}px`);
  document.documentElement.style.setProperty('--wish-cta-bottom', `${Math.round(bottomPx)}px`);
}

function updateSceneCentering() {
  if (scene) {
    scene.setPanelOffset(computeCameraOffsetPx());
  }
  updateWishCtaLayout();
}

// ---------------------------------------------------------------------------
// Instant Celestial Gold Hover Tooltips (SDSS Photometry Bands & Color Indices)
// ---------------------------------------------------------------------------
function bindPhotometryTooltips() {
  const tip = dom.uiTooltip;
  if (!tip) return;

  const positionTip = (anchorRect) => {
    const pad = 10 * state.uiScale;
    const tipRect = tip.getBoundingClientRect();
    let left = anchorRect.left + anchorRect.width * 0.5 - tipRect.width * 0.5;
    left = Math.max(pad, Math.min(window.innerWidth - tipRect.width - pad, left));
    let top = anchorRect.top - tipRect.height - 10 * state.uiScale;
    if (top < pad) {
      top = anchorRect.bottom + 10 * state.uiScale;
    }
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
  };

  const showTip = (el) => {
    const title = el.dataset.tipTitle;
    if (!title) return;
    dom.uiTooltipTitle.textContent = title;
    dom.uiTooltipSub.textContent = el.dataset.tipSub || '';
    dom.uiTooltipDesc.textContent = el.dataset.tipDesc || '';
    tip.classList.remove('hidden');
    positionTip(el.getBoundingClientRect());
  };

  const hideTip = () => {
    tip.classList.add('hidden');
  };

  document.querySelectorAll('.has-tip[data-tip-title]').forEach((el) => {
    el.addEventListener('mouseenter', () => showTip(el));
    el.addEventListener('focus', () => showTip(el));
    el.addEventListener('mouseleave', hideTip);
    el.addEventListener('blur', hideTip);
  });
}

// ---------------------------------------------------------------------------
// Render Star Telemetry into UI, 3D Scene & H-R Diagram
// ---------------------------------------------------------------------------
function renderProbabilityBars(cls) {
  dom.probBars.innerHTML = '';
  const allItems = cls.probabilities || [];
  const canCollapse = allItems.length > 6;

  dom.btnProbExpand.classList.toggle('hidden', !canCollapse);
  if (canCollapse) {
    dom.btnProbExpand.textContent = state.showAllProbs ? 'Top 5' : `All ${allItems.length}`;
  }

  let items = allItems;
  if (canCollapse && !state.showAllProbs) {
    items = [...allItems].sort((a, b) => b.prob - a.prob).slice(0, 5);
    if (!items.some((x) => x.cls === cls.predicted)) {
      const predItem = allItems.find((x) => x.cls === cls.predicted);
      if (predItem) items[items.length - 1] = predItem;
    }
  }

  for (const item of items) {
    const pct = Math.max(0, Math.min(100, item.prob * 100));
    const isPred = item.cls === cls.predicted;

    const row = document.createElement('div');
    row.className = `prob-row${isPred ? ' is-predicted' : ''}`;

    const label = document.createElement('span');
    label.className = 'prob-cls mono';
    label.textContent = item.cls;

    const track = document.createElement('div');
    track.className = 'prob-track';

    const fill = document.createElement('div');
    fill.className = 'prob-fill';
    fill.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(fill);

    if (item.threshold !== null && item.threshold !== undefined) {
      const mark = document.createElement('div');
      mark.className = 'prob-threshold-mark';
      mark.style.left = `${(item.threshold * 100).toFixed(1)}%`;
      mark.title = `Tuned threshold for ${item.cls}: ${(item.threshold * 100).toFixed(0)}%`;
      track.appendChild(mark);
    }

    const pctEl = document.createElement('span');
    pctEl.className = 'prob-pct mono';
    pctEl.textContent = `${pct.toFixed(1)}%`;

    row.append(label, track, pctEl);
    dom.probBars.appendChild(row);
  }
}

function renderStar(star) {
  state.star = star;

  dom.labelPrimaryText.textContent = `#${star.index}`;
  if (scene) {
    scene.setStarPhysics(star.physics);
  }

  const p = star.physics;
  const teffStr = `${Math.round(p.teff_k).toLocaleString()} K`;
  const lumStr = fmtLuminosity(p.luminosity_solar);
  dom.hrTabSummary.textContent = `${teffStr} · ${lumStr}`;
  dom.hrTargetReadout.textContent = `TARGET ${teffStr} · ${lumStr}`;
  dom.hrLegendTargetDot.style.backgroundColor = p.color_hex;
  if (hrDiagram) {
    hrDiagram.setStar(star);
  }

  const id = star.sdss_id;
  const plateStr = id.plate !== null ? `PLATE ${id.plate} · MJD ${id.mjd} · FIBER ${id.fiber}` : 'SDSS DR17';
  dom.headerCrumb.textContent = `STAR #${star.index.toLocaleString()} · ${plateStr}`;
  dom.indexInput.value = String(star.index);

  const cls = star.classification;
  dom.valPredClass.textContent = cls.predicted;
  dom.valPredClass.classList.toggle('is-long', cls.predicted.length > 2);
  dom.valClassSuffix.textContent = cls.predicted.length === 1 ? 'TYPE' : 'CLASS';
  dom.valPredName.textContent = cls.predicted_name || cls.predicted;
  dom.valConfidence.textContent = `Confidence ${(cls.confidence * 100).toFixed(1)}%`;
  dom.starColorBar.style.backgroundColor = p.color_hex;

  dom.truthBadge.textContent = cls.match
    ? `MATCH · SDSS ${cls.true_class}`
    : `MISS · SDSS ${cls.true_class}`;
  dom.truthBadge.className = `truth-tag mono ${cls.match ? 'match' : 'miss'}`;

  dom.valSizeLabel.textContent = star.size.label;
  dom.valSizeSub.textContent = `Class ${star.size.roman}`;

  renderProbabilityBars(cls);

  dom.teffSourceNote.textContent = p.teff_measured ? 'SDSS SPPPARAMS' : 'COLOR / CLASS EST.';
  dom.valTeff.textContent = teffStr;
  dom.valLogg.textContent = fmtNum(p.logg, 2, ' dex');
  dom.valFeh.textContent = fmtSigned(p.feh, 2, ' dex');
  dom.valRadius.textContent = `${fmtNum(p.radius_solar, p.radius_solar < 0.1 ? 3 : 2)} R☉`;
  dom.valLuminosity.textContent = lumStr;
  dom.valSn.textContent = fmtNum(p.sn_median, 1);

  const m = star.photometry.mags;
  dom.magU.textContent = fmtNum(m.u, 2);
  dom.magG.textContent = fmtNum(m.g, 2);
  dom.magR.textContent = fmtNum(m.r, 2);
  dom.magI.textContent = fmtNum(m.i, 2);
  dom.magZ.textContent = fmtNum(m.z, 2);

  const c = star.photometry.colors;
  dom.colUG.textContent = fmtSigned(c.u_g, 2);
  dom.colGR.textContent = fmtSigned(c.g_r, 2);
  dom.colRI.textContent = fmtSigned(c.r_i, 2);
  dom.colIZ.textContent = fmtSigned(c.i_z, 2);

  const ra = fmtNum(star.coordinates.ra, 4, '°');
  const dec = fmtSigned(star.coordinates.dec, 4, '°');
  dom.valCoords.textContent = `${ra}, ${dec}`;
  dom.valSubclass.textContent = cls.subclass;

  dom.hudSwatch.style.backgroundColor = p.color_hex;
  dom.hudClassLabel.textContent = `Class ${cls.predicted}`;
  dom.hudSizeLabel.textContent = star.size.label;
  dom.hudMetaLine.textContent = `STAR #${star.index.toLocaleString()} · ${teffStr} · log g ${fmtNum(p.logg, 2)}`;
  dom.hudScaleReadout.textContent = `EST. ${fmtNum(p.radius_solar, p.radius_solar < 0.1 ? 3 : 2)} R☉ · ${lumStr}`;

  requestAnimationFrame(updateWishCtaLayout);
}

// ---------------------------------------------------------------------------
// Cinematic Wish Transition Sequence
// ---------------------------------------------------------------------------
function buildWishWordNodes(star) {
  const trueClass = star.classification?.true_class || star.physics?.spec_class || 'G';
  const colorInfo = boostColorForDarkBg(star.physics?.color_hex || '#f2d99b');

  dom.wishText.innerHTML = '';
  const tokens = [
    { text: 'You', isClass: false },
    { text: 'wish', isClass: false },
    { text: 'for', isClass: false },
    { text: 'a', isClass: false },
    { cls: trueClass, suffix: '-class', isClass: true },
    { text: 'star...', isClass: false },
  ];

  const nodes = [];
  for (const tok of tokens) {
    const span = document.createElement('span');
    span.className = 'wish-word';
    if (tok.isClass) {
      const clsSpan = document.createElement('span');
      clsSpan.className = 'wish-class-token';
      clsSpan.textContent = tok.cls;
      clsSpan.style.setProperty('--wish-class-color', colorInfo.textColor);
      clsSpan.style.setProperty('--wish-class-glow', colorInfo.glowColor);
      clsSpan.style.setProperty('--wish-class-glow-soft', colorInfo.glowSoft);
      span.appendChild(clsSpan);
      span.appendChild(document.createTextNode(tok.suffix));
      span.dataset.isClass = 'true';
    } else {
      span.textContent = tok.text;
    }
    dom.wishText.appendChild(span);
    nodes.push(span);
  }
  return { nodes, colorInfo };
}

function skipActiveWish() {
  if (activeWishController) {
    activeWishController.skip();
  }
}

async function runWishTransition(fetchStarFn, onAfterReveal = null) {
  if (!window.pywebview?.api) return;
  if (state.wishInProgress) return;

  // Instant path when cinematic wish animations are disabled
  if (!state.wishAnimations) {
    const res = await fetchStarFn();
    if (!res?.ok) {
      showToast(res?.error || 'Unable to select star.', true);
      return;
    }
    renderStar(res.star);
    if (typeof onAfterReveal === 'function') onAfterReveal(res.star);
    return;
  }

  state.wishInProgress = true;
  dom.btnRandom.disabled = true;

  const timers = new Set();
  const pendingResolvers = new Set();
  let skipped = false;

  const clearAllTimers = () => {
    for (const id of timers) clearTimeout(id);
    timers.clear();
  };

  const resolveAllPending = () => {
    const list = [...pendingResolvers];
    pendingResolvers.clear();
    for (const fn of list) fn();
  };

  // Interruptible wait: resolves immediately if user clicks or presses Escape
  const wait = (ms) => new Promise((resolve) => {
    if (skipped) {
      resolve();
      return;
    }
    const done = () => {
      pendingResolvers.delete(done);
      resolve();
    };
    pendingResolvers.add(done);
    const id = setTimeout(() => {
      timers.delete(id);
      done();
    }, ms);
    timers.add(id);
  });

  const controller = {
    skip() {
      if (skipped) return;
      skipped = true;
      clearAllTimers();
      resolveAllPending();
    },
  };
  activeWishController = controller;

  const overlay = dom.wishOverlay;
  const resetOverlay = () => {
    if (stardust) stardust.stop();
    overlay.classList.add('hidden');
    overlay.classList.remove(
      'is-visible',
      'is-text-exiting',
      'is-fading-out',
      'is-quick-exit',
      'is-ornament-shown'
    );
    overlay.setAttribute('aria-hidden', 'true');
    dom.wishText.innerHTML = '';
    activeWishController = null;
    state.wishInProgress = false;
    dom.btnRandom.disabled = false;
  };

  dom.wishText.innerHTML = '';
  overlay.classList.remove(
    'hidden',
    'is-text-exiting',
    'is-fading-out',
    'is-quick-exit',
    'is-visible',
    'is-ornament-shown'
  );
  overlay.setAttribute('aria-hidden', 'false');

  // Force reflow so curtain fades in smoothly from 0 -> 1 (~640ms)
  void overlay.offsetWidth;
  overlay.classList.add('is-visible');

  // Fetch the new star in parallel while fading into cosmic black
  const [res] = await Promise.all([
    fetchStarFn().catch((err) => ({ ok: false, error: String(err) })),
    wait(640),
  ]);

  if (!res?.ok || !res.star) {
    clearAllTimers();
    resolveAllPending();
    overlay.classList.add('is-text-exiting', 'is-quick-exit');
    await new Promise((r) => setTimeout(r, 310));
    resetOverlay();
    showToast(res?.error || 'Unable to select star.', true);
    return;
  }

  // Apply the newly chosen star behind the dark veil so the 3D scene & UI are ready
  renderStar(res.star);

  if (!skipped) {
    const { nodes, colorInfo } = buildWishWordNodes(res.star);
    if (stardust) {
      stardust.start({ r: colorInfo.r, g: colorInfo.g, b: colorInfo.b });
    }

    // Wait a frame so word bounding boxes are measured accurately for stardust bursts
    await new Promise((r) => requestAnimationFrame(r));

    const wordGapMs = 330;
    for (let i = 0; i < nodes.length; i++) {
      if (skipped) break;
      const node = nodes[i];
      node.classList.add('is-shown');
      if (i === 1) {
        overlay.classList.add('is-ornament-shown');
      }
      if (stardust) {
        const isClassNode = node.dataset.isClass === 'true';
        stardust.burstAtRect(node.getBoundingClientRect(), {
          count: isClassNode ? 32 : 15,
          starBias: isClassNode ? 0.72 : 0.22,
        });
      }
      if (i < nodes.length - 1) {
        await wait(wordGapMs);
      }
    }

    // Comfortable cinematic read hold after the full wish line has appeared
    if (!skipped) {
      await wait(1450);
    }
  }

  // Staged, gentle dissolve back into the live observatory UI
  clearAllTimers();
  resolveAllPending();

  if (skipped) {
    if (stardust) stardust.beginFadeOut(260);
    overlay.classList.add('is-text-exiting', 'is-quick-exit');
    await new Promise((resolve) => setTimeout(resolve, 310));
  } else {
    // Stage 1: Gently lift & soften the text + ornament while stardust stops spawning and decays
    overlay.classList.add('is-text-exiting');
    if (stardust) stardust.beginFadeOut(900);
    await wait(260);

    // Stage 2: Overlap the smooth ease-in-out cosmic veil dissolve (or quick exit if skipped mid-exit)
    if (skipped) {
      if (stardust) stardust.beginFadeOut(260);
      overlay.classList.add('is-quick-exit');
      await new Promise((resolve) => setTimeout(resolve, 310));
    } else {
      overlay.classList.add('is-fading-out');
      await new Promise((resolve) => setTimeout(resolve, 1080));
    }
  }

  resetOverlay();

  if (typeof onAfterReveal === 'function') {
    onAfterReveal(res.star);
  }
}

// ---------------------------------------------------------------------------
// Backend API Wrappers
// ---------------------------------------------------------------------------
async function loadRandomStar(useCinematic = true) {
  if (!window.pywebview?.api) return;
  const fetchFn = () => window.pywebview.api.get_random_star(
    state.classFilter,
    state.sizeFilter,
    state.star ? state.star.index : null
  );

  if (useCinematic) {
    await runWishTransition(fetchFn);
    return;
  }

  const res = await fetchFn();
  if (!res.ok) {
    showToast(res.error || 'Unable to sample star.', true);
    return;
  }
  renderStar(res.star);
}

async function loadStarByIndex(rawIndex) {
  if (!window.pywebview?.api) return;
  const cleaned = String(rawIndex).replace(/[,\s#]/g, '');
  if (!/^\d+$/.test(cleaned)) {
    showToast('Enter a valid non-negative star index.', true);
    return;
  }
  const res = await window.pywebview.api.get_star_by_index(parseInt(cleaned, 10));
  if (!res.ok) {
    showToast(res.error || 'Star not found.', true);
    return;
  }
  renderStar(res.star);
}

async function selectNearestHRStar(teff, lum) {
  if (!window.pywebview?.api?.get_nearest_hr_star) return;
  await runWishTransition(
    () => window.pywebview.api.get_nearest_hr_star(teff, lum),
    (s) => {
      showToast(
        `Selected #${s.index.toLocaleString()} · ${s.classification.true_class} ${s.size.short} (${Math.round(s.physics.teff_k).toLocaleString()} K)`
      );
    }
  );
}

async function stepStar(delta) {
  if (!window.pywebview?.api || !state.star) return;
  const res = await window.pywebview.api.step_star(
    state.star.index,
    delta,
    state.classFilter,
    state.sizeFilter
  );
  if (!res.ok) {
    showToast(res.error || 'No matching star.', true);
    return;
  }
  renderStar(res.star);
}

async function updateFilterCount() {
  if (!window.pywebview?.api) return;
  const res = await window.pywebview.api.get_filter_count(state.classFilter, state.sizeFilter);
  if (res.ok) {
    dom.filterCount.textContent = `${res.count.toLocaleString()} / ${res.total.toLocaleString()}`;
  }
}

// ---------------------------------------------------------------------------
// UI Actions & State Toggles
// ---------------------------------------------------------------------------
function togglePanel() {
  state.panelCollapsed = !state.panelCollapsed;
  dom.app.classList.toggle('panel-collapsed', state.panelCollapsed);
  dom.btnTogglePanel.setAttribute('aria-expanded', String(!state.panelCollapsed));
  dom.togglePanelLabel.textContent = state.panelCollapsed ? 'Show Panel' : 'Hide Panel';
  requestAnimationFrame(updateSceneCentering);
  setTimeout(updateSceneCentering, 250);
}

function applyHRState() {
  dom.hrWidget.classList.toggle('is-minimized', state.hrMinimized);
  dom.hrWidget.classList.toggle('is-expanded', state.hrExpanded && !state.hrMinimized);
  dom.btnToggleHR.setAttribute('aria-pressed', String(!state.hrMinimized));
  dom.btnHRExpand.setAttribute('aria-pressed', String(state.hrExpanded));

  if (!state.hrMinimized && hrDiagram) {
    requestAnimationFrame(() => hrDiagram.resize());
  }
  requestAnimationFrame(updateSceneCentering);
  setTimeout(updateSceneCentering, 240);
}

function toggleHRMinimized(force) {
  state.hrMinimized = typeof force === 'boolean' ? force : !state.hrMinimized;
  applyHRState();
}

function toggleHRExpanded() {
  state.hrExpanded = !state.hrExpanded;
  applyHRState();
}

function applyWishFxToggleUI() {
  if (!dom.btnWishFx) return;
  dom.btnWishFx.setAttribute('aria-checked', String(state.wishAnimations));
  if (dom.wishFxState) {
    dom.wishFxState.textContent = state.wishAnimations ? 'ON' : 'OFF';
  }
}

function toggleWishAnimations() {
  state.wishAnimations = !state.wishAnimations;
  applyWishFxToggleUI();
  try {
    window.localStorage.setItem(STORAGE_KEY_WISH_FX, String(state.wishAnimations));
  } catch {
    // Ignore storage access errors
  }
  showToast(state.wishAnimations ? 'Wish animations enabled' : 'Wish animations disabled (instant mode)');
}

function togglePause() {
  state.paused = !state.paused;
  if (scene) scene.setPaused(state.paused);
  dom.simIndicator.classList.toggle('running', !state.paused);
  dom.simStatusText.textContent = state.paused ? 'SIMULATION PAUSED' : 'SIMULATION LIVE';
  dom.playPauseLabel.textContent = state.paused ? 'Resume Simulation' : 'Pause Simulation';
  showToast(state.paused ? 'Simulation paused' : 'Simulation resumed');
}

function toggleSunRef() {
  state.sunRef = !state.sunRef;
  dom.btnSunRef.setAttribute('aria-pressed', String(state.sunRef));
  dom.hudSunNote.classList.toggle('hidden', !state.sunRef);
  if (scene) scene.setSunComparison(state.sunRef);
  requestAnimationFrame(updateWishCtaLayout);
}

function toggleShortcuts(force) {
  const show = typeof force === 'boolean' ? force : dom.shortcutsModal.classList.contains('hidden');
  dom.shortcutsModal.classList.toggle('hidden', !show);
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
function bindEvents() {
  dom.btnRandom.addEventListener('click', () => loadRandomStar(true));
  dom.btnPrev.addEventListener('click', () => stepStar(-1));
  dom.btnNext.addEventListener('click', () => stepStar(1));

  dom.wishOverlay.addEventListener('click', skipActiveWish);

  dom.indexForm.addEventListener('submit', (e) => {
    e.preventDefault();
    loadStarByIndex(dom.indexInput.value);
    dom.indexInput.blur();
  });

  dom.btnTogglePanel.addEventListener('click', togglePanel);
  dom.btnToggleHR.addEventListener('click', () => toggleHRMinimized());
  dom.btnHRRestore.addEventListener('click', () => toggleHRMinimized(false));
  dom.btnHRMinimize.addEventListener('click', () => toggleHRMinimized(true));
  dom.btnHRExpand.addEventListener('click', toggleHRExpanded);

  dom.btnWishFx.addEventListener('click', toggleWishAnimations);
  dom.btnPlayPause.addEventListener('click', togglePause);
  dom.btnHudPlay.addEventListener('click', togglePause);
  dom.btnSunRef.addEventListener('click', toggleSunRef);

  dom.btnProbExpand.addEventListener('click', () => {
    state.showAllProbs = !state.showAllProbs;
    if (state.star) renderProbabilityBars(state.star.classification);
  });

  dom.btnResetView.addEventListener('click', () => {
    if (scene) scene.resetCamera();
    showToast('Camera view reset');
  });

  dom.btnShortcuts.addEventListener('click', () => toggleShortcuts());
  dom.btnCloseShortcuts.addEventListener('click', () => toggleShortcuts(false));
  dom.shortcutsModal.addEventListener('click', (e) => {
    if (e.target === dom.shortcutsModal) toggleShortcuts(false);
  });

  dom.filterClass.addEventListener('change', async () => {
    state.classFilter = dom.filterClass.value;
    await updateFilterCount();
    await loadRandomStar(false);
  });

  dom.filterSize.addEventListener('change', async () => {
    state.sizeFilter = dom.filterSize.value;
    await updateFilterCount();
    await loadRandomStar(false);
  });

  dom.sliderRotation.addEventListener('input', () => {
    const v = parseFloat(dom.sliderRotation.value);
    dom.valRotation.textContent = `${v.toFixed(1)}×`;
    syncSliderFill(dom.sliderRotation);
    if (scene) scene.setRotationSpeed(v);
  });

  dom.sliderConvection.addEventListener('input', () => {
    const v = parseFloat(dom.sliderConvection.value);
    dom.valConvection.textContent = `${v.toFixed(1)}×`;
    syncSliderFill(dom.sliderConvection);
    if (scene) scene.setConvectionSpeed(v);
  });

  dom.sliderBloom.addEventListener('input', () => {
    const v = parseFloat(dom.sliderBloom.value);
    dom.valBloom.textContent = `${v.toFixed(2)}×`;
    syncSliderFill(dom.sliderBloom);
    if (scene) scene.setBloomMultiplier(v);
  });

  window.addEventListener('resize', () => {
    applyResolutionScale();
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.wishInProgress) {
      e.preventDefault();
      skipActiveWish();
      return;
    }

    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') {
      if (e.key === 'Escape') document.activeElement.blur();
      return;
    }

    if (e.key === 'Escape') {
      toggleShortcuts(false);
      return;
    }

    if (e.metaKey || e.ctrlKey || e.altKey) return;

    switch (e.key) {
      case 'r':
      case 'R':
        e.preventDefault();
        loadRandomStar(true);
        break;
      case 'h':
      case 'H':
        e.preventDefault();
        toggleHRMinimized();
        break;
      case ' ':
        e.preventDefault();
        togglePause();
        break;
      case 'i':
      case 'I':
        e.preventDefault();
        togglePanel();
        break;
      case 's':
      case 'S':
        e.preventDefault();
        toggleSunRef();
        break;
      case '0':
        e.preventDefault();
        if (scene) scene.resetCamera();
        showToast('Camera view reset');
        break;
      case '[':
      case 'ArrowLeft':
        e.preventDefault();
        stepStar(-1);
        break;
      case ']':
      case 'ArrowRight':
        e.preventDefault();
        stepStar(1);
        break;
      case '/':
        e.preventDefault();
        dom.indexInput.focus();
        dom.indexInput.select();
        break;
      case '?':
        e.preventDefault();
        toggleShortcuts();
        break;
    }
  });
}

// ---------------------------------------------------------------------------
// Initialization Lifecycle
// ---------------------------------------------------------------------------
async function bootstrap() {
  applyResolutionScale();
  applyWishFxToggleUI();
  bindEvents();
  bindPhotometryTooltips();

  stardust = new WishStardustEngine(dom.wishParticles);

  scene = new StarScene(dom.canvas, dom.viewport);
  scene.setUiScale(state.uiScale);
  scene.setLabelElements(dom.labelPrimary, dom.labelSun);

  hrDiagram = new HRDiagram(dom.hrCanvas, dom.hrHoverReadout, selectNearestHRStar);
  applyHRState();

  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    dom.sliderRotation.value = '0.2';
    dom.valRotation.textContent = '0.2×';
    dom.sliderConvection.value = '0.2';
    dom.valConvection.textContent = '0.2×';
  }
  syncSliderFill(dom.sliderRotation);
  syncSliderFill(dom.sliderConvection);
  syncSliderFill(dom.sliderBloom);

  if (!window.pywebview?.api) {
    dom.loadingMessage.textContent = 'Launch via Python (python -m src.app) to connect the SDSS catalog.';
    return;
  }

  dom.loadingMessage.textContent = 'Loading SDSS DR17 catalog & Random Forest model…';
  const res = await window.pywebview.api.initialize();
  if (!res.ok) {
    dom.loadingMessage.textContent = `Startup error: ${res.error}`;
    return;
  }

  state.catalog = res.catalog;
  state.model = res.model;

  if (Array.isArray(res.catalog.hr_points) && res.catalog.hr_points.length > 0) {
    hrDiagram.setCatalogPoints(res.catalog.hr_points);
  }

  for (const cls of res.catalog.classes) {
    const opt = document.createElement('option');
    opt.value = cls;
    const count = res.catalog.class_counts[cls] || 0;
    opt.textContent = `${cls} (${count.toLocaleString()})`;
    dom.filterClass.appendChild(opt);
  }

  for (const sz of (res.catalog.size_options || [])) {
    const opt = document.createElement('option');
    opt.value = sz.key;
    opt.textContent = `${sz.label} (${sz.count.toLocaleString()})`;
    dom.filterSize.appendChild(opt);
  }

  const hasThresh = Object.keys(res.model.thresholds || {}).length > 0;
  dom.modelCaption.textContent = `${res.model.model_name.toUpperCase()} · SC.${res.model.scenario}${hasThresh ? ' · TUNED' : ''}`;
  dom.footerCatalog.textContent = `${res.catalog.total.toLocaleString()} STARS · ${res.catalog.data_file}`;
  dom.filterCount.textContent = `${res.catalog.total.toLocaleString()} / ${res.catalog.total.toLocaleString()}`;

  renderStar(res.initial_star);

  dom.loadingOverlay.classList.add('fade-out');
  setTimeout(() => dom.loadingOverlay.classList.add('hidden'), 340);
}

if (window.pywebview && window.pywebview.api) {
  bootstrap();
} else {
  window.addEventListener('pywebviewready', bootstrap, { once: true });
}
