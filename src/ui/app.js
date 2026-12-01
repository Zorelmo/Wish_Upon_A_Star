/**
 * Wish Upon A Star — Celestial Gold UI Controller & PyWebView Bridge
 */
import { StarScene } from './star_scene.js';
import { HRDiagram } from './hr_diagram.js';

const state = {
  catalog: null,
  model: null,
  star: null,
  panelCollapsed: false,
  hrMinimized: window.innerWidth < 1260,
  hrExpanded: false,
  paused: false,
  sunRef: false,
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
};

let scene = null;
let hrDiagram = null;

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
    : (parseInt(getComputedStyle(document.documentElement).getPropertyValue('--panel-width'), 10) || 368);

  // When the H-R diagram is open on wide screens, shift the 3D star optically
  // left so the star and H-R diagram share the observatory harmoniously.
  let hrShift = 0;
  if (!state.hrMinimized && window.innerWidth >= 1180) {
    const hrW = dom.hrPanel?.offsetWidth || (state.hrExpanded ? 476 : 352);
    const maxSafeShift = Math.max(0, (window.innerWidth - panelW) * 0.42);
    hrShift = Math.min(hrW + 20, maxSafeShift);
  }
  return panelW + hrShift;
}

function updateSceneCentering() {
  if (scene) {
    scene.setPanelOffset(computeCameraOffsetPx());
  }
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

  // Update 3D visualization & floating star label
  dom.labelPrimaryText.textContent = `#${star.index}`;
  if (scene) {
    scene.setStarPhysics(star.physics);
  }

  // Update live H-R Diagram target marker & readouts
  const p = star.physics;
  const teffStr = `${Math.round(p.teff_k).toLocaleString()} K`;
  const lumStr = fmtLuminosity(p.luminosity_solar);
  dom.hrTabSummary.textContent = `${teffStr} · ${lumStr}`;
  dom.hrTargetReadout.textContent = `TARGET ${teffStr} · ${lumStr}`;
  dom.hrLegendTargetDot.style.backgroundColor = p.color_hex;
  if (hrDiagram) {
    hrDiagram.setStar(star);
  }

  // Header breadcrumb & index input
  const id = star.sdss_id;
  const plateStr = id.plate !== null ? `PLATE ${id.plate} · MJD ${id.mjd} · FIBER ${id.fiber}` : 'SDSS DR17';
  dom.headerCrumb.textContent = `STAR #${star.index.toLocaleString()} · ${plateStr}`;
  dom.indexInput.value = String(star.index);

  // Classification hero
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

  // Physical properties
  dom.teffSourceNote.textContent = p.teff_measured ? 'SDSS SPPPARAMS' : 'COLOR / CLASS EST.';
  dom.valTeff.textContent = teffStr;
  dom.valLogg.textContent = fmtNum(p.logg, 2, ' dex');
  dom.valFeh.textContent = fmtSigned(p.feh, 2, ' dex');
  dom.valRadius.textContent = `${fmtNum(p.radius_solar, p.radius_solar < 0.1 ? 3 : 2)} R☉`;
  dom.valLuminosity.textContent = lumStr;
  dom.valSn.textContent = fmtNum(p.sn_median, 1);

  // Photometry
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

  // Bottom-left HUD
  dom.hudSwatch.style.backgroundColor = p.color_hex;
  dom.hudClassLabel.textContent = `Class ${cls.predicted}`;
  dom.hudSizeLabel.textContent = star.size.label;
  dom.hudMetaLine.textContent = `STAR #${star.index.toLocaleString()} · ${teffStr} · log g ${fmtNum(p.logg, 2)}`;
  dom.hudScaleReadout.textContent = `EST. ${fmtNum(p.radius_solar, p.radius_solar < 0.1 ? 3 : 2)} R☉ · ${lumStr}`;
}

// ---------------------------------------------------------------------------
// Backend API Wrappers
// ---------------------------------------------------------------------------
async function loadRandomStar() {
  if (!window.pywebview?.api) return;
  const res = await window.pywebview.api.get_random_star(
    state.classFilter,
    state.sizeFilter,
    state.star ? state.star.index : null
  );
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
  updateSceneCentering();
}

function applyHRState() {
  dom.hrWidget.classList.toggle('is-minimized', state.hrMinimized);
  dom.hrWidget.classList.toggle('is-expanded', state.hrExpanded && !state.hrMinimized);
  dom.btnToggleHR.setAttribute('aria-pressed', String(!state.hrMinimized));
  dom.btnHRExpand.setAttribute('aria-pressed', String(state.hrExpanded));

  if (!state.hrMinimized && hrDiagram) {
    requestAnimationFrame(() => hrDiagram.resize());
  }
  // Re-evaluate camera offset after CSS transition settles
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
}

function toggleShortcuts(force) {
  const show = typeof force === 'boolean' ? force : dom.shortcutsModal.classList.contains('hidden');
  dom.shortcutsModal.classList.toggle('hidden', !show);
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
function bindEvents() {
  dom.btnRandom.addEventListener('click', loadRandomStar);
  dom.btnPrev.addEventListener('click', () => stepStar(-1));
  dom.btnNext.addEventListener('click', () => stepStar(1));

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
    await loadRandomStar();
  });

  dom.filterSize.addEventListener('change', async () => {
    state.sizeFilter = dom.filterSize.value;
    await updateFilterCount();
    await loadRandomStar();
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
    updateSceneCentering();
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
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
        loadRandomStar();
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
  bindEvents();

  // Initialize Three.js observatory scene & interactive H-R Diagram
  scene = new StarScene(dom.canvas, dom.viewport);
  scene.setLabelElements(dom.labelPrimary, dom.labelSun);

  hrDiagram = new HRDiagram(dom.hrCanvas, dom.hrHoverReadout);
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

  // Populate spectral class filter dropdown from model classes
  for (const cls of res.catalog.classes) {
    const opt = document.createElement('option');
    opt.value = cls;
    const count = res.catalog.class_counts[cls] || 0;
    opt.textContent = `${cls} (${count.toLocaleString()})`;
    dom.filterClass.appendChild(opt);
  }

  // Populate size class filter dropdown dynamically from catalog contents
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
