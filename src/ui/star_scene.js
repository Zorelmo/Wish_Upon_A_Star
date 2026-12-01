/**
 * High-fidelity 3D Stellar Renderer (Three.js + Custom GLSL + HDR Bloom).
 *
 * Features:
 * - 3D object-space simplex fBM photosphere granulation (zero pole seams)
 * - Physically informed Planckian blackbody color & temperature-coupled starspots
 * - Quadratic astrophysical limb darkening + delicate chromospheric rim
 * - Volumetric multi-layer corona with slow coronal plasma streamers
 * - ACES Filmic tone mapping + selective HDR UnrealBloomPass
 * - Smooth damped transitions between stars and optional 1 R_sun scale reference
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------------------------------------------------------------------------
// Blackbody Color Conversion (Kelvin -> linear/sRGB THREE.Color)
// ---------------------------------------------------------------------------
function kelvinToColor(kelvin, specClass = null) {
  const c = new THREE.Color();
  // Ultra-cool T-type brown dwarfs (methane absorption -> deep magenta-ember tint)
  if (specClass === 'T' || kelvin < 1350) {
    const f = THREE.MathUtils.clamp((kelvin - 700) / 650, 0, 1);
    c.setRGB(
      THREE.MathUtils.lerp(0.42, 0.68, f),
      THREE.MathUtils.lerp(0.10, 0.22, f),
      THREE.MathUtils.lerp(0.26, 0.36, f),
      THREE.SRGBColorSpace
    );
    return c;
  }
  // L-type brown dwarfs (warm crimson-rust silicate atmosphere)
  if (specClass === 'L' || kelvin < 2200) {
    const f = THREE.MathUtils.clamp((kelvin - 1350) / 850, 0, 1);
    c.setRGB(
      THREE.MathUtils.lerp(0.72, 0.94, f),
      THREE.MathUtils.lerp(0.18, 0.34, f),
      THREE.MathUtils.lerp(0.10, 0.14, f),
      THREE.SRGBColorSpace
    );
    return c;
  }
  // Carbon stars (C2/CN bands produce deep ruby-orange photospheres)
  if (specClass === 'CARBON') {
    const f = THREE.MathUtils.clamp((kelvin - 2200) / 1400, 0, 1);
    c.setRGB(
      THREE.MathUtils.lerp(0.88, 1.0, f),
      THREE.MathUtils.lerp(0.24, 0.44, f),
      THREE.MathUtils.lerp(0.10, 0.16, f),
      THREE.SRGBColorSpace
    );
    return c;
  }

  const t = Math.max(2200, Math.min(36000, kelvin)) / 100.0;
  let r, g, b;
  if (t <= 66.0) {
    r = 255.0;
    g = 99.4708025861 * Math.log(Math.max(t, 1.0)) - 161.1195681661;
    b = t <= 19.0 ? 0.0 : 138.5177312231 * Math.log(t - 10.0) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(t - 60.0, -0.1332047592);
    g = 288.1221695283 * Math.pow(t - 60.0, -0.0755148492);
    b = 255.0;
  }
  c.setRGB(
    Math.max(0, Math.min(255, r)) / 255.0,
    Math.max(0, Math.min(255, g)) / 255.0,
    Math.max(0, Math.min(255, b)) / 255.0,
    THREE.SRGBColorSpace
  );
  return c;
}

// ---------------------------------------------------------------------------
// Shared GLSL 3D Simplex Noise (Ashima Arts / Stefan Gustavson)
// ---------------------------------------------------------------------------
const SIMPLEX_NOISE_GLSL = `
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

  vec3 i  = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);

  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);

  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;

  i = mod289(i);
  vec4 p = permute(permute(permute(
             i.z + vec4(0.0, i1.z, i2.z, 1.0))
           + i.y + vec4(0.0, i1.y, i2.y, 1.0))
           + i.x + vec4(0.0, i1.x, i2.x, 1.0));

  float n_ = 0.142857142857;
  vec3 ns = n_ * D.wyz - D.xzx;

  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);

  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);

  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);

  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));

  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);

  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;

  vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}
`;

// ---------------------------------------------------------------------------
// Photosphere Shader (Animated Convection + Limb Darkening + Starspots)
// ---------------------------------------------------------------------------
const PHOTOSPHERE_VERT = `
varying vec3 vObjNormal;
varying vec3 vViewNormal;
varying vec3 vViewPos;

void main() {
  vObjNormal = normalize(position);
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vViewPos = mvPos.xyz;
  vViewNormal = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mvPos;
}
`;

const PHOTOSPHERE_FRAG = `
uniform float uTime;
uniform vec3 uColorHot;
uniform vec3 uColorMid;
uniform vec3 uColorCool;
uniform vec3 uColorLimb;
uniform float uGranuleScale;
uniform float uConvectionContrast;
uniform float uSpotAmount;
uniform float uLimb1;
uniform float uLimb2;
uniform float uRadiance;

varying vec3 vObjNormal;
varying vec3 vViewNormal;
varying vec3 vViewPos;

${SIMPLEX_NOISE_GLSL}

float fbm(vec3 p) {
  float sum = 0.0;
  float amp = 0.52;
  float freq = 1.0;
  for (int i = 0; i < 4; i++) {
    sum += amp * snoise(p * freq);
    freq *= 2.08;
    amp *= 0.48;
  }
  return sum;
}

void main() {
  vec3 N = normalize(vViewNormal);
  vec3 V = normalize(-vViewPos);
  float mu = clamp(dot(N, V), 0.0, 1.0);

  vec3 p = normalize(vObjNormal);
  float t = uTime;

  // Large-scale supergranulation velocity warp
  vec3 warp = vec3(
    snoise(p * 2.1 + vec3(t * 0.09, -t * 0.06, 0.0)),
    snoise(p * 2.1 + vec3(4.3, t * 0.08, -t * 0.07)),
    snoise(p * 2.1 + vec3(-2.7, 1.9, t * 0.085))
  );

  // Primary convective cells: bright rounded granules + dark intergranular lanes
  vec3 q = p * (4.8 * uGranuleScale) + warp * 0.65;
  float n1 = snoise(q + vec3(t * 0.14, -t * 0.11, t * 0.08));
  float cells = 1.0 - abs(n1);
  cells = pow(clamp(cells, 0.0, 1.0), 1.45);

  // Secondary boiling granulation detail
  float n2 = fbm(p * (11.5 * uGranuleScale) + warp * 1.15 - vec3(t * 0.20, t * 0.13, -t * 0.17));
  float fineCells = 1.0 - abs(snoise(p * (23.0 * uGranuleScale) + warp * 0.8 + vec3(-t * 0.25, t * 0.19, 0.0)));

  float granule = clamp(cells * 0.58 + (n2 * 0.5 + 0.5) * 0.28 + fineCells * 0.14, 0.0, 1.0);
  granule = mix(0.5, granule, uConvectionContrast);

  // Subtle magnetic starspots (stronger for cooler F/G stars, minimal for hot B/A)
  float spotField = snoise(p * 2.9 + warp * 0.35 + vec3(0.0, t * 0.02, 0.0));
  float spotMask = smoothstep(0.64, 0.84, spotField) * uSpotAmount;

  // Subtle bright faculae rings surrounding active regions
  float faculae = smoothstep(0.50, 0.64, spotField) * (1.0 - smoothstep(0.64, 0.78, spotField)) * uSpotAmount * 0.35;

  // Physical temperature-to-color mapping across convective relief
  vec3 baseCol = mix(uColorCool, uColorMid, smoothstep(0.18, 0.62, granule));
  baseCol = mix(baseCol, uColorHot, smoothstep(0.60, 0.96, granule));
  baseCol = mix(baseCol, uColorCool * 0.36, spotMask);
  baseCol += uColorHot * faculae;

  // Quadratic astrophysical limb darkening: I(mu) = 1 - u1(1-mu) - u2(1-mu)^2
  float om = 1.0 - mu;
  float limbIntensity = clamp(1.0 - uLimb1 * om - uLimb2 * om * om, 0.16, 1.0);
  vec3 limbTinted = mix(uColorLimb, baseCol, pow(mu, 0.38));

  // Delicate chromospheric rim at grazing angle
  float rim = pow(om, 4.2) * 0.52;
  vec3 col = limbTinted * limbIntensity * uRadiance + uColorHot * rim * (0.55 + 0.45 * uRadiance);

  gl_FragColor = vec4(col, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Inner Atmospheric Fresnel Halo (BackSide Shell)
// ---------------------------------------------------------------------------
const ATMO_VERT = `
varying vec3 vViewNormal;
varying vec3 vViewPos;

void main() {
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vViewPos = mvPos.xyz;
  vViewNormal = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mvPos;
}
`;

const ATMO_FRAG = `
uniform vec3 uColor;
uniform float uIntensity;

varying vec3 vViewNormal;
varying vec3 vViewPos;

void main() {
  vec3 N = normalize(vViewNormal);
  vec3 V = normalize(-vViewPos);
  // On BackSide, N points inward; use dot(-N, V)
  float viewDot = clamp(dot(-N, V), 0.0, 1.0);
  float glow = pow(viewDot, 3.2) * uIntensity;
  gl_FragColor = vec4(uColor * glow, glow);
}
`;

// ---------------------------------------------------------------------------
// Volumetric Corona Billboard Shader (Radial Falloff + Subtle Streamers)
// ---------------------------------------------------------------------------
const CORONA_VERT = `
varying vec2 vUv;

void main() {
  vUv = uv;
  // Always orient quad toward camera in view space, preserving object scale
  vec4 mvOrigin = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  float scaleX = length(vec3(modelMatrix[0][0], modelMatrix[0][1], modelMatrix[0][2]));
  float scaleY = length(vec3(modelMatrix[1][0], modelMatrix[1][1], modelMatrix[1][2]));
  mvOrigin.xy += position.xy * vec2(scaleX, scaleY);
  gl_Position = projectionMatrix * mvOrigin;
}
`;

const CORONA_FRAG = `
uniform float uTime;
uniform vec3 uColorInner;
uniform vec3 uColorOuter;
uniform float uCoronaStrength;
uniform float uStarRadiusUv;

varying vec2 vUv;

${SIMPLEX_NOISE_GLSL}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float r = length(p);
  if (r >= 1.0) discard;

  // Distance outside photosphere limb
  float d = max(r - uStarRadiusUv, 0.0) / max(1.0 - uStarRadiusUv, 0.001);

  // Soft mask inside star body so corona doesn't wash out granulation
  float limbMask = smoothstep(uStarRadiusUv * 0.88, uStarRadiusUv * 1.01, r);

  // Subtle animated radial coronal streamers
  vec2 dir = p / max(r, 0.0001);
  float streamerNoise = snoise(vec3(dir * 2.8, uTime * 0.08 - d * 1.1));
  float fineStreamers = snoise(vec3(dir * 6.5, uTime * 0.13 - d * 1.8));
  float streamers = 0.78 + 0.22 * streamerNoise + 0.10 * fineStreamers;

  // Astrophysical K-corona (tight inner) + F-corona (soft extended halo)
  float innerGlow = exp(-d * 7.5) * 0.92;
  float outerGlow = pow(max(1.0 - d, 0.0), 3.6) * 0.34 * streamers;

  // Smooth fade to zero well before quad edge
  float edgeFade = smoothstep(1.0, 0.72, r);
  float intensity = (innerGlow + outerGlow) * limbMask * edgeFade * uCoronaStrength;

  vec3 col = mix(uColorInner, uColorOuter, smoothstep(0.0, 0.55, d));
  gl_FragColor = vec4(col * intensity, intensity);
}
`;


// ---------------------------------------------------------------------------
// Subtle Accretion Disk Shader (Cataclysmic Variable / CV Systems)
// ---------------------------------------------------------------------------
const DISK_VERT = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const DISK_FRAG = `
uniform float uTime;
uniform vec3 uColorInner;
uniform vec3 uColorOuter;
uniform float uOpacity;
varying vec2 vUv;

${SIMPLEX_NOISE_GLSL}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float r = length(p);
  if (r < 0.34 || r > 1.0) discard;

  float angle = atan(p.y, p.x);
  // Keplerian differential swirl
  float swirl = angle + 4.2 / max(r, 0.25) - uTime * 0.55;
  vec3 sampleP = vec3(cos(swirl) * r * 3.0, sin(swirl) * r * 3.0, uTime * 0.12);
  float bands = 0.62 + 0.38 * snoise(sampleP);

  float innerEdge = smoothstep(0.34, 0.44, r);
  float outerEdge = smoothstep(1.0, 0.52, r);
  float radial = innerEdge * outerEdge;

  vec3 col = mix(uColorInner, uColorOuter, smoothstep(0.36, 0.90, r));
  float alpha = radial * bands * uOpacity;
  gl_FragColor = vec4(col * (1.25 * alpha), alpha);
}
`;

// ---------------------------------------------------------------------------
// StarAssembly Helper (Photosphere + Inner Atmosphere + Corona)
// ---------------------------------------------------------------------------
function createStarAssembly(initialTeff = 5778) {
  const group = new THREE.Group();

  const photoGeo = new THREE.SphereGeometry(1.0, 112, 112);
  const photoMat = new THREE.ShaderMaterial({
    vertexShader: PHOTOSPHERE_VERT,
    fragmentShader: PHOTOSPHERE_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uColorHot: { value: kelvinToColor(initialTeff * 1.14) },
      uColorMid: { value: kelvinToColor(initialTeff) },
      uColorCool: { value: kelvinToColor(initialTeff * 0.76) },
      uColorLimb: { value: kelvinToColor(initialTeff * 0.80) },
      uGranuleScale: { value: 1.0 },
      uConvectionContrast: { value: 1.0 },
      uSpotAmount: { value: 0.28 },
      uLimb1: { value: 0.48 },
      uLimb2: { value: 0.22 },
      uRadiance: { value: 1.25 },
    },
  });
  const photosphere = new THREE.Mesh(photoGeo, photoMat);
  group.add(photosphere);

  const atmoGeo = new THREE.SphereGeometry(1.075, 64, 64);
  const atmoMat = new THREE.ShaderMaterial({
    vertexShader: ATMO_VERT,
    fragmentShader: ATMO_FRAG,
    uniforms: {
      uColor: { value: kelvinToColor(initialTeff * 1.05) },
      uIntensity: { value: 0.55 },
    },
    side: THREE.BackSide,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const atmosphere = new THREE.Mesh(atmoGeo, atmoMat);
  group.add(atmosphere);

  // Quad spans [-3.2, 3.2] -> star radius 1.0 corresponds to 1/3.2 = 0.3125 in UV radius
  const coronaSize = 6.4;
  const coronaGeo = new THREE.PlaneGeometry(coronaSize, coronaSize);
  const coronaMat = new THREE.ShaderMaterial({
    vertexShader: CORONA_VERT,
    fragmentShader: CORONA_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uColorInner: { value: kelvinToColor(initialTeff * 1.08) },
      uColorOuter: { value: kelvinToColor(initialTeff * 0.96) },
      uCoronaStrength: { value: 0.85 },
      uStarRadiusUv: { value: 1.0 / (coronaSize * 0.5) },
    },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const corona = new THREE.Mesh(coronaGeo, coronaMat);
  corona.renderOrder = 2;
  group.add(corona);

  // Optional accretion disk (visible only for Cataclysmic Variables)
  const diskGeo = new THREE.PlaneGeometry(5.6, 5.6);
  const diskMat = new THREE.ShaderMaterial({
    vertexShader: DISK_VERT,
    fragmentShader: DISK_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uColorInner: { value: kelvinToColor(18000) },
      uColorOuter: { value: kelvinToColor(7500) },
      uOpacity: { value: 0.0 },
    },
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const disk = new THREE.Mesh(diskGeo, diskMat);
  disk.rotation.x = Math.PI * 0.41;
  disk.rotation.y = 0.18;
  disk.visible = false;
  disk.renderOrder = 1;
  group.add(disk);

  return { group, photosphere, photoMat, atmoMat, coronaMat, disk, diskMat };
}

function applyTemperaturePalette(assembly, teff, radiance, coronaStrength, granuleScale, specClass = null) {
  const hot = kelvinToColor(teff * 1.14, specClass);
  const mid = kelvinToColor(teff, specClass);
  const cool = kelvinToColor(teff * 0.75, specClass);
  const limb = kelvinToColor(teff * 0.78, specClass);

  assembly.photoMat.uniforms.uColorHot.value.copy(hot);
  assembly.photoMat.uniforms.uColorMid.value.copy(mid);
  assembly.photoMat.uniforms.uColorCool.value.copy(cool);
  assembly.photoMat.uniforms.uColorLimb.value.copy(limb);
  assembly.photoMat.uniforms.uGranuleScale.value = granuleScale;
  assembly.photoMat.uniforms.uRadiance.value = radiance;

  // Cooler K/M/L/T stars have stronger limb darkening & spots; hot O/B/A/WD are smoother
  const coolFactor = THREE.MathUtils.clamp((8500 - teff) / 4800, 0.0, 1.0);
  const isDegenerate = specClass === 'WD' || specClass === 'CV';
  assembly.photoMat.uniforms.uLimb1.value = isDegenerate ? 0.26 : THREE.MathUtils.lerp(0.28, 0.58, coolFactor);
  assembly.photoMat.uniforms.uLimb2.value = isDegenerate ? 0.12 : THREE.MathUtils.lerp(0.14, 0.26, coolFactor);
  assembly.photoMat.uniforms.uSpotAmount.value = isDegenerate ? 0.03 : THREE.MathUtils.lerp(0.05, 0.48, coolFactor);

  assembly.atmoMat.uniforms.uColor.value.copy(hot);
  assembly.atmoMat.uniforms.uIntensity.value = 0.42 * coronaStrength;

  assembly.coronaMat.uniforms.uColorInner.value.copy(hot);
  assembly.coronaMat.uniforms.uColorOuter.value.copy(mid);
  assembly.coronaMat.uniforms.uCoronaStrength.value = coronaStrength;
}

// ---------------------------------------------------------------------------
// Restrained Deep-Space Background Starfield
// ---------------------------------------------------------------------------
function createStarfield(count = 1600) {
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);

  const palette = [
    new THREE.Color(0xc6d6f8),
    new THREE.Color(0xeef1fa),
    new THREE.Color(0xf5e6c8),
    new THREE.Color(0xdfc082),
  ];

  for (let i = 0; i < count; i++) {
    const u = Math.random();
    const v = Math.random();
    const theta = 2.0 * Math.PI * u;
    const phi = Math.acos(2.0 * v - 1.0);
    const r = 75.0 + Math.random() * 55.0;

    positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
    positions[i * 3 + 2] = r * Math.cos(phi);

    const c = palette[Math.floor(Math.random() * palette.length)];
    const brightness = 0.16 + Math.pow(Math.random(), 2.6) * 0.55;
    colors[i * 3] = c.r * brightness;
    colors[i * 3 + 1] = c.g * brightness;
    colors[i * 3 + 2] = c.b * brightness;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const mat = new THREE.PointsMaterial({
    size: 1.35,
    sizeAttenuation: false,
    vertexColors: true,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
  });

  return new THREE.Points(geo, mat);
}

// ---------------------------------------------------------------------------
// Main StarScene Controller
// ---------------------------------------------------------------------------
export class StarScene {
  constructor(canvas, container) {
    this.canvas = canvas;
    this.container = container;

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    this.paused = false;
    this.rotationSpeed = prefersReduced ? 0.15 : 1.0;
    this.convectionSpeed = prefersReduced ? 0.2 : 1.0;
    this.bloomMultiplier = 1.0;
    this.showSunRef = false;
    this.panelOffsetPx = 364;
    this.currentOffsetPx = 364;

    this.simTime = 0;
    this.lastFrameTime = performance.now();

    // Smoothly interpolated stellar state
    this.current = {
      teff: 5778,
      visualRadius: 1.25,
      radiusSolar: 1.0,
      radiance: 1.25,
      corona: 0.85,
      granuleScale: 1.0,
      sunVisualRadius: 1.0,
      diskOpacity: 0.0,
      specClass: 'G',
    };
    this.target = { ...this.current };

    this.primaryLabelEl = null;
    this.sunLabelEl = null;
    this.primaryLabelReady = false;
    this._camUp = new THREE.Vector3();
    this._projVec = new THREE.Vector3();

    this._initRenderer();
    this._initScene();
    this._initPostProcessing();
    this._initControls();
    this._bindResize();
    this._animate();
  }

  _initRenderer() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
  }

  _initScene() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x060810);

    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera = new THREE.PerspectiveCamera(38, w / h, 0.1, 300);
    this.camera.position.set(0, 0.55, 5.4);

    this.starfield = createStarfield(1600);
    this.scene.add(this.starfield);

    this.primary = createStarAssembly(5778);
    this.scene.add(this.primary.group);

    this.sunRef = createStarAssembly(5778);
    applyTemperaturePalette(this.sunRef, 5778, 1.20, 0.72, 1.05);
    this.sunRef.group.visible = false;
    this.scene.add(this.sunRef.group);
  }

  _initPostProcessing() {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    try {
      const renderTarget = new THREE.WebGLRenderTarget(w, h, {
        type: THREE.HalfFloatType,
        samples: 4,
      });
      this.composer = new EffectComposer(this.renderer, renderTarget);
      this.composer.addPass(new RenderPass(this.scene, this.camera));

      this.bloomPass = new UnrealBloomPass(
        new THREE.Vector2(w, h),
        0.58,   // strength (tasteful, preserves granulation)
        0.62,   // radius
        0.84    // luminance threshold
      );
      this.composer.addPass(this.bloomPass);
      this.composer.addPass(new OutputPass());
      this.useComposer = true;
    } catch {
      this.useComposer = false;
    }
  }

  _initControls() {
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.055;
    this.controls.enablePan = false;
    this.controls.rotateSpeed = 0.65;
    this.controls.zoomSpeed = 0.85;
    this.controls.minDistance = 2.2;
    this.controls.maxDistance = 16.0;
  }

  _bindResize() {
    this._onResize = () => {
      const w = this.container.clientWidth || window.innerWidth;
      const h = this.container.clientHeight || window.innerHeight;
      this.renderer.setSize(w, h, false);
      if (this.useComposer) {
        this.composer.setSize(w, h);
        this.bloomPass.setSize(w, h);
      }
      this._updateCameraProjection();
    };
    this._resizeObserver = new ResizeObserver(this._onResize);
    this._resizeObserver.observe(this.container);
    this._onResize();
  }

  _updateCameraProjection() {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    if (w <= 0 || h <= 0) return;

    // Shift frustum horizontally so the star stays optically centered
    // in the open viewport area when the right inspector panel is open.
    const shiftX = this.currentOffsetPx * 0.5;
    this.camera.aspect = w / h;
    if (Math.abs(shiftX) > 0.5) {
      this.camera.setViewOffset(w, h, shiftX, 0, w, h);
    } else {
      this.camera.clearViewOffset();
    }
    this.camera.updateProjectionMatrix();
  }

  setPanelOffset(pixels) {
    this.panelOffsetPx = pixels;
  }

  setLabelElements(primaryEl, sunEl) {
    this.primaryLabelEl = primaryEl;
    this.sunLabelEl = sunEl;
  }

  _minSurfaceGap(primaryRadius) {
    // Surface-to-surface distance is ALWAYS at least half the primary star's
    // diameter (= primaryRadius), with extra clearance for the 1.075x limb shell.
    return Math.max(primaryRadius * 1.15, 0.9);
  }

  _computeIdealDistance(includeSun) {
    const r = this.target.visualRadius;
    const sr = this.target.sunVisualRadius;
    if (!includeSun) {
      return r * 4.35;
    }
    const gap = this._minSurfaceGap(r);
    const totalHalfWidth = r + sr + gap * 0.5;
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    const openW = Math.max(360, w - this.panelOffsetPx);
    const effectiveAspect = openW / Math.max(h, 1);

    const vFovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const tanHalfV = Math.tan(vFovRad * 0.5);
    const tanHalfH = tanHalfV * effectiveAspect;

    const distForWidth = (totalHalfWidth * 1.38) / Math.max(tanHalfH, 0.25);
    const distForHeight = (Math.max(r, sr) * 1.75) / Math.max(tanHalfV, 0.25);
    return Math.max(distForWidth, distForHeight, 5.2);
  }

  setStarPhysics(physics) {
    const specClass = physics.spec_class || 'G';
    const teff = physics.teff_k || 5778;
    const radiusSolar = Math.max(0.007, physics.radius_solar || 1.0);
    const lumSolar = Math.max(1e-5, physics.luminosity_solar || 1.0);

    // Smooth monotonic log mapping across 4.5+ decades (0.008 R_sun WD -> 350 R_sun Supergiant)
    // without hard-clamping individual stars inside T/L/WD or O/Giant classes.
    const logR = Math.log2(radiusSolar); // ~ -7.0 (WD) .. 0 (Sun) .. +8.5 (Supergiant)
    const visualRadius = THREE.MathUtils.clamp(1.18 + 0.115 * logR, 0.36, 2.28);

    // Sun reference relative visual size (strictly monotonic with 1 / radiusSolar)
    const sunVisualRadius = THREE.MathUtils.clamp(1.18 - 0.115 * logR, 0.22, 1.98);

    // Intrinsic luminosity drives radiance and coronal extent (brown dwarfs stay dim & ember-like)
    const logL = Math.log10(lumSolar);
    const isSubstellar = specClass === 'L' || specClass === 'T';
    const radiance = isSubstellar
      ? (specClass === 'T' ? 0.68 : 0.84)
      : THREE.MathUtils.clamp(1.18 + 0.075 * logL, 0.96, 1.54);
    const corona = isSubstellar
      ? (specClass === 'T' ? 0.22 : 0.34)
      : THREE.MathUtils.clamp(0.76 + 0.12 * logL, 0.45, 1.42);

    // Giants have larger convective cells; compact white dwarfs have fine/smooth surfaces
    const granuleScale = specClass === 'WD'
      ? 1.55
      : THREE.MathUtils.clamp(1.12 - 0.10 * Math.max(0, logR), 0.48, 1.45);

    const diskOpacity = physics.has_accretion_disk ? 0.72 : 0.0;

    this.target = {
      teff,
      visualRadius,
      radiusSolar,
      radiance,
      corona,
      granuleScale,
      sunVisualRadius,
      diskOpacity,
      specClass,
    };
    this.primaryLabelReady = true;

    // Update zoom limits smoothly for star scale (and comparison framing)
    this.controls.minDistance = visualRadius * 1.75;
    this.controls.maxDistance = Math.max(visualRadius * 10.5, this._computeIdealDistance(true) * 2.4);

    // If Sun comparison is active and the new star expands the pair, pull camera back to frame both
    if (this.showSunRef) {
      const neededDist = this._computeIdealDistance(true);
      if (this.camera.position.length() < neededDist * 0.92) {
        this._cameraTargetPos = this.camera.position.clone().normalize().multiplyScalar(neededDist);
      }
    }
  }

  setPaused(paused) {
    this.paused = paused;
  }

  setRotationSpeed(speed) {
    this.rotationSpeed = speed;
  }

  setConvectionSpeed(speed) {
    this.convectionSpeed = speed;
  }

  setBloomMultiplier(mult) {
    this.bloomMultiplier = mult;
  }

  setSunComparison(enabled) {
    this.showSunRef = enabled;
    this.sunRef.group.visible = enabled;
    if (enabled) {
      // Immediately place Sun beyond the minimum non-overlap gap so it never appears inside the primary star
      const r = this.current.visualRadius;
      const sr = this.current.sunVisualRadius;
      const gap = this._minSurfaceGap(r);
      this.sunRef.group.position.x = this.primary.group.position.x + r + gap + sr;

      const neededDist = this._computeIdealDistance(true);
      this.controls.maxDistance = Math.max(this.controls.maxDistance, neededDist * 2.4);
      if (this.camera.position.length() < neededDist) {
        this._cameraTargetPos = this.camera.position.clone().normalize().multiplyScalar(neededDist);
      }
    }
  }

  resetCamera() {
    const dist = this._computeIdealDistance(this.showSunRef);
    this._cameraTargetPos = new THREE.Vector3(0, dist * 0.10, dist);
  }

  _positionLabel(el, worldCenter, radius, visible) {
    if (!el) return;
    if (!visible) {
      el.classList.add('hidden');
      return;
    }

    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    if (w <= 0 || h <= 0) return;

    // Anchor directly above the visual upper limb in camera-up direction
    this._projVec.copy(worldCenter).addScaledVector(this._camUp, radius * 1.12);
    this._projVec.project(this.camera);

    // Hide if behind camera or far outside viewport
    if (this._projVec.z < -1 || this._projVec.z > 1) {
      el.classList.add('hidden');
      return;
    }

    const x = (this._projVec.x * 0.5 + 0.5) * w;
    const y = (-this._projVec.y * 0.5 + 0.5) * h - 10;

    if (x < -120 || x > w + 120 || y < -60 || y > h + 60) {
      el.classList.add('hidden');
      return;
    }

    el.classList.remove('hidden');
    el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) translate(-50%, -100%)`;
  }

  _updateLabels() {
    this.camera.updateMatrixWorld();
    this._camUp.set(0, 1, 0).applyQuaternion(this.camera.quaternion).normalize();
    this._positionLabel(
      this.primaryLabelEl,
      this.primary.group.position,
      this.current.visualRadius,
      this.primaryLabelReady
    );
    this._positionLabel(
      this.sunLabelEl,
      this.sunRef.group.position,
      this.current.sunVisualRadius,
      this.showSunRef
    );
  }

  _animate = () => {
    requestAnimationFrame(this._animate);

    const now = performance.now();
    const dt = Math.min((now - this.lastFrameTime) / 1000, 0.05);
    this.lastFrameTime = now;

    // Smoothly damp star physical parameters between selections
    const k = 1.0 - Math.exp(-dt * 4.8);
    this.current.teff += (this.target.teff - this.current.teff) * k;
    this.current.visualRadius += (this.target.visualRadius - this.current.visualRadius) * k;
    this.current.radiance += (this.target.radiance - this.current.radiance) * k;
    this.current.corona += (this.target.corona - this.current.corona) * k;
    this.current.granuleScale += (this.target.granuleScale - this.current.granuleScale) * k;
    this.current.sunVisualRadius += (this.target.sunVisualRadius - this.current.sunVisualRadius) * k;
    this.current.diskOpacity += (this.target.diskOpacity - this.current.diskOpacity) * k;
    this.current.specClass = this.target.specClass;

    // Smoothly slide camera frustum offset as right panel opens/collapses
    if (Math.abs(this.currentOffsetPx - this.panelOffsetPx) > 0.25) {
      this.currentOffsetPx += (this.panelOffsetPx - this.currentOffsetPx) * (1.0 - Math.exp(-dt * 12.0));
      this._updateCameraProjection();
    }

    // Smooth optional camera reset glide
    if (this._cameraTargetPos) {
      const ck = 1.0 - Math.exp(-dt * 6.5);
      this.camera.position.lerp(this._cameraTargetPos, ck);
      this.controls.target.lerp(new THREE.Vector3(0, 0, 0), ck);
      if (this.camera.position.distanceTo(this._cameraTargetPos) < 0.03) {
        this._cameraTargetPos = null;
      }
    }

    // Advance simulation time and axial rotation when unpaused
    if (!this.paused) {
      this.simTime += dt * this.convectionSpeed;
      this.primary.photosphere.rotation.y += dt * 0.11 * this.rotationSpeed;
      if (this.showSunRef) {
        this.sunRef.photosphere.rotation.y += dt * 0.11 * this.rotationSpeed;
      }
      this.starfield.rotation.y += dt * 0.0025;
    }

    // Apply physical state to primary star
    const r = this.current.visualRadius;
    this.primary.group.scale.setScalar(r);
    this.primary.photoMat.uniforms.uTime.value = this.simTime;
    this.primary.coronaMat.uniforms.uTime.value = this.simTime;

    applyTemperaturePalette(
      this.primary,
      this.current.teff,
      this.current.radiance,
      this.current.corona * this.bloomMultiplier,
      this.current.granuleScale,
      this.current.specClass
    );

    // Accretion disk visibility for Cataclysmic Variables (CV)
    const showDisk = this.current.diskOpacity > 0.015;
    this.primary.disk.visible = showDisk;
    if (showDisk) {
      this.primary.diskMat.uniforms.uTime.value = this.simTime;
      this.primary.diskMat.uniforms.uOpacity.value = this.current.diskOpacity;
    }

    // Position comparison Sun to the right of the primary star.
    // Surface-to-surface separation is strictly >= half the primary star's diameter (r).
    if (this.showSunRef) {
      const sr = this.current.sunVisualRadius;
      const gap = this._minSurfaceGap(r);
      const primaryTargetX = -(sr + gap * 0.5);
      const sunTargetX = r + gap * 0.5;

      this.primary.group.position.x += (primaryTargetX - this.primary.group.position.x) * k;
      // Enforce non-overlap invariant on every frame, including during transitions
      const minSunX = this.primary.group.position.x + r + gap + sr;
      this.sunRef.group.position.x = Math.max(minSunX, sunTargetX);

      this.sunRef.group.scale.setScalar(sr);
      this.sunRef.photoMat.uniforms.uTime.value = this.simTime * 0.9;
      this.sunRef.coronaMat.uniforms.uTime.value = this.simTime * 0.9;
    } else {
      this.primary.group.position.x += (0 - this.primary.group.position.x) * k;
    }

    if (this.useComposer) {
      this.bloomPass.strength = THREE.MathUtils.clamp(0.54 * this.bloomMultiplier, 0.12, 1.15);
    }

    this.controls.update();
    this._updateLabels();

    if (this.useComposer) {
      this.composer.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
  };
}
