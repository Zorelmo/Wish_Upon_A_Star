/**
 * High-fidelity 3D Stellar Observatory Renderer (Three.js + Custom GLSL + Calibrated HDR Bloom).
 *
 * Features:
 * - Calibrated luminosity-driven radiance, corona & selective HDR bloom so dim dwarfs,
 *   the Reference Sun, giants, and O/B supergiants show unmistakable brightness differences
 * - 3D object-space simplex fBM photosphere granulation with differential rotation,
 *   two-tier umbra/penumbra starspots, faculae, and subtle supergiant convective billowing
 * - Zonal banded cloud atmosphere with glowing thermal rifts for L/T brown dwarfs
 * - Animated chromospheric spicule rim + subtle volumetric limb prominences
 * - Volumetric corona with coronal streamers & luminosity-gated optical diffraction spikes
 * - Enhanced Cataclysmic Variable (CV) Keplerian accretion disk with outer impact hot spot
 * - Anti-aliased circular Airy-disk twinkling starfield & subtle Milky Way galactic sky dome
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
// Deep-Space Galactic Sky Dome Shader (Ultra-Subtle Cosmic Backdrop)
// ---------------------------------------------------------------------------
const SKY_VERT = `
varying vec3 vDir;
void main() {
  vDir = normalize(position);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const SKY_FRAG = `
varying vec3 vDir;
${SIMPLEX_NOISE_GLSL}

float fbm3(vec3 p) {
  float s = 0.0;
  float a = 0.5;
  for (int i = 0; i < 3; i++) {
    s += a * snoise(p);
    p *= 2.15;
    a *= 0.5;
  }
  return s;
}

void main() {
  vec3 d = normalize(vDir);
  // Tilted galactic plane normal
  vec3 galNormal = normalize(vec3(0.32, 0.88, -0.35));
  float galLat = abs(dot(d, galNormal));
  float band = exp(-galLat * galLat * 14.0);

  float cloud1 = fbm3(d * 3.2 + vec3(1.7, -0.9, 2.4)) * 0.5 + 0.5;
  float dustLane = smoothstep(0.38, 0.72, fbm3(d * 6.5 - vec3(0.4, 2.1, -1.2)) * 0.5 + 0.5);

  vec3 voidCol = vec3(0.011, 0.015, 0.032);
  vec3 indigoNeb = vec3(0.030, 0.044, 0.088);
  vec3 goldDust = vec3(0.062, 0.049, 0.030);

  vec3 col = voidCol;
  col += indigoNeb * band * cloud1 * 0.85;
  col += goldDust * band * pow(cloud1, 2.0) * (1.0 - dustLane * 0.65) * 0.42;
  // Subtle dark interstellar dust rifts along the galactic equator
  col *= (1.0 - band * dustLane * 0.36);

  gl_FragColor = vec4(col, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Circular Anti-Aliased Twinkling Starfield Shader
// ---------------------------------------------------------------------------
const STARFIELD_VERT = `
attribute float aSize;
attribute float aPhase;
attribute float aSpiky;

uniform float uTime;
uniform float uPixelRatio;

varying vec3 vColor;
varying float vTwinkle;
varying float vSpiky;

void main() {
  vColor = color;
  vSpiky = aSpiky;
  float tw = 0.86 + 0.14 * sin(uTime * (0.9 + fract(aPhase) * 1.4) + aPhase * 6.2831);
  vTwinkle = tw;

  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mvPos;
  gl_PointSize = clamp(aSize * uPixelRatio, 1.2, 11.0);
}
`;

const STARFIELD_FRAG = `
varying vec3 vColor;
varying float vTwinkle;
varying float vSpiky;

void main() {
  vec2 uv = gl_PointCoord * 2.0 - 1.0;
  float r = length(uv);
  if (r > 1.0) discard;

  // Crisp Airy-disk core + soft circular halo
  float core = exp(-r * r * 14.0);
  float halo = exp(-r * 3.4) * 0.42;

  // Delicate 4-point optical glint on only the brightest few background stars
  float spikeH = exp(-abs(uv.y) * 18.0) * exp(-abs(uv.x) * 3.0);
  float spikeV = exp(-abs(uv.x) * 18.0) * exp(-abs(uv.y) * 3.0);
  float spikes = (spikeH + spikeV) * 0.38 * vSpiky;

  float alpha = clamp((core + halo + spikes) * vTwinkle, 0.0, 1.0);
  vec3 col = vColor * (core * 1.25 + halo + spikes) * vTwinkle;
  gl_FragColor = vec4(col, alpha);
}
`;

// ---------------------------------------------------------------------------
// Photosphere Shader (Convection + Starspots + Brown Dwarf Bands + Billowing)
// ---------------------------------------------------------------------------
const PHOTOSPHERE_VERT = `
uniform float uTime;
uniform float uDisplaceAmp;

varying vec3 vObjNormal;
varying vec3 vViewNormal;
varying vec3 vViewPos;

${SIMPLEX_NOISE_GLSL}

void main() {
  vec3 objN = normalize(position);
  vObjNormal = objN;

  // Gentle convective plume billowing on low-gravity giants & supergiants
  vec3 displaced = position;
  if (uDisplaceAmp > 0.0005) {
    float boil = snoise(objN * 2.8 + vec3(uTime * 0.14, -uTime * 0.10, uTime * 0.09));
    displaced += objN * (boil * uDisplaceAmp);
  }

  vec4 mvPos = modelViewMatrix * vec4(displaced, 1.0);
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
uniform float uBandAmount;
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

  // Subtle solar-like differential rotation (equator rotates faster than poles)
  float lat2 = p.y * p.y;
  float diffAngle = t * 0.045 * (1.0 - 0.65 * lat2);
  float ca = cos(diffAngle);
  float sa = sin(diffAngle);
  vec3 pr = vec3(p.x * ca - p.z * sa, p.y, p.x * sa + p.z * ca);

  // Large-scale supergranulation velocity warp
  vec3 warp = vec3(
    snoise(pr * 2.1 + vec3(t * 0.09, -t * 0.06, 0.0)),
    snoise(pr * 2.1 + vec3(4.3, t * 0.08, -t * 0.07)),
    snoise(pr * 2.1 + vec3(-2.7, 1.9, t * 0.085))
  );

  // Primary convective cells: bright rounded granules + dark intergranular lanes
  vec3 q = pr * (4.8 * uGranuleScale) + warp * 0.62;
  float n1 = snoise(q + vec3(t * 0.14, -t * 0.11, t * 0.08));
  float cells = pow(clamp(1.0 - abs(n1), 0.0, 1.0), 1.48);

  // Secondary boiling granulation detail
  float n2 = fbm(pr * (11.5 * uGranuleScale) + warp * 1.12 - vec3(t * 0.20, t * 0.13, -t * 0.17));
  float fineCells = 1.0 - abs(snoise(pr * (24.0 * uGranuleScale) + warp * 0.78 + vec3(-t * 0.25, t * 0.19, 0.0)));

  float granule = clamp(cells * 0.56 + (n2 * 0.5 + 0.5) * 0.28 + fineCells * 0.16, 0.0, 1.0);
  granule = mix(0.5, granule, uConvectionContrast);

  // Zonal atmospheric cloud bands + glowing deep thermal rifts for L/T brown dwarfs
  if (uBandAmount > 0.01) {
    float eddy = fbm(vec3(pr.x * 3.0, pr.y * 9.0, pr.z * 3.0) + warp * 0.55 + vec3(t * 0.06, 0.0, -t * 0.05));
    float latWave = sin(pr.y * 19.0 + eddy * 3.2) * 0.5 + 0.5;
    float fineCloud = fbm(vec3(pr.x * 7.5, pr.y * 16.0, pr.z * 7.5) + vec3(-t * 0.09, 0.0, t * 0.07)) * 0.5 + 0.5;
    // Glowing hot lower-atmosphere rifts peeking between cooler dark cloud decks
    float cloudCover = clamp(latWave * 0.62 + fineCloud * 0.38, 0.0, 1.0);
    float thermalRift = smoothstep(0.68, 0.94, 1.0 - cloudCover);
    float banded = clamp((1.0 - cloudCover) * 0.75 + thermalRift * 0.45, 0.0, 1.0);
    granule = mix(granule, banded, uBandAmount);
  }

  // Two-tier magnetic starspots (dark umbra + warm penumbra + bright faculae network)
  float spotField = snoise(pr * 2.85 + warp * 0.34 + vec3(0.0, t * 0.02, 0.0));
  float spotMask = (1.0 - uBandAmount) * uSpotAmount;
  float umbra = smoothstep(0.70, 0.86, spotField) * spotMask;
  float penumbra = smoothstep(0.58, 0.72, spotField) * (1.0 - umbra) * spotMask * 0.55;
  float faculae = smoothstep(0.46, 0.58, spotField) * (1.0 - smoothstep(0.58, 0.70, spotField)) * spotMask * 0.40;

  // Physical temperature-to-color mapping across convective relief
  vec3 baseCol = mix(uColorCool, uColorMid, smoothstep(0.16, 0.60, granule));
  baseCol = mix(baseCol, uColorHot, smoothstep(0.58, 0.96, granule));
  baseCol = mix(baseCol, uColorCool * 0.58, penumbra);
  baseCol = mix(baseCol, uColorCool * 0.24, umbra);
  baseCol += uColorHot * faculae;

  // Quadratic astrophysical limb darkening: I(mu) = 1 - u1(1-mu) - u2(1-mu)^2
  float om = 1.0 - mu;
  float limbIntensity = clamp(1.0 - uLimb1 * om - uLimb2 * om * om, 0.14, 1.0);
  vec3 limbTinted = mix(uColorLimb, baseCol, pow(mu, 0.40));

  // Animated chromospheric spicule shimmer strictly along the grazing limb
  float spiculeNoise = 0.72 + 0.28 * snoise(p * 18.0 + vec3(t * 0.45, -t * 0.35, t * 0.30));
  float rim = pow(om, 4.4) * 0.36 * spiculeNoise * (1.0 - 0.65 * uBandAmount);
  vec3 col = limbTinted * limbIntensity * uRadiance + uColorHot * rim * uRadiance;

  gl_FragColor = vec4(col, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Volumetric Limb Prominences / Coronal Plasma Loops Shell
// ---------------------------------------------------------------------------
const PROM_VERT = `
varying vec3 vObjPos;
varying vec3 vViewNormal;
varying vec3 vViewPos;

void main() {
  vObjPos = normalize(position);
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vViewPos = mvPos.xyz;
  vViewNormal = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mvPos;
}
`;

const PROM_FRAG = `
uniform float uTime;
uniform vec3 uColor;
uniform float uStrength;

varying vec3 vObjPos;
varying vec3 vViewNormal;
varying vec3 vViewPos;

${SIMPLEX_NOISE_GLSL}

void main() {
  if (uStrength <= 0.005) discard;
  vec3 N = normalize(vViewNormal);
  vec3 V = normalize(-vViewPos);
  // Strictly hug the grazing silhouette so prominences never muddy the star face
  float edge = 1.0 - abs(dot(N, V));
  float limbBand = pow(clamp(edge, 0.0, 1.0), 3.4);

  vec3 p = vObjPos;
  // Favor active mid-latitude belts for coronal loops
  float belt = 0.45 + 0.55 * exp(-pow((abs(p.y) - 0.28) * 3.0, 2.0));
  float w1 = snoise(p * 5.2 + vec3(uTime * 0.14, -uTime * 0.10, uTime * 0.11));
  float w2 = snoise(p * 11.5 - vec3(uTime * 0.22, uTime * 0.17, -uTime * 0.15));
  float arcs = smoothstep(0.28, 0.82, w1 * 0.65 + w2 * 0.35);

  float intensity = limbBand * arcs * belt * uStrength;
  gl_FragColor = vec4(uColor * intensity, intensity);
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
  float viewDot = clamp(dot(-N, V), 0.0, 1.0);
  float glow = pow(viewDot, 3.6) * uIntensity;
  gl_FragColor = vec4(uColor * glow, glow);
}
`;

// ---------------------------------------------------------------------------
// Volumetric Corona Billboard Shader (Streamers + Luminosity-Gated Diffraction)
// ---------------------------------------------------------------------------
const CORONA_VERT = `
varying vec2 vUv;

void main() {
  vUv = uv;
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
uniform float uCoronaExtent;
uniform float uDiffraction;
uniform float uStarRadiusUv;

varying vec2 vUv;

${SIMPLEX_NOISE_GLSL}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float r = length(p);
  if (r >= 1.0) discard;

  // Distance outside photosphere limb, modulated by luminosity-driven corona extent
  float d = max(r - uStarRadiusUv, 0.0) / max((1.0 - uStarRadiusUv) * uCoronaExtent, 0.001);

  // Clean limb mask so corona does not wash out photosphere granulation
  float limbMask = smoothstep(uStarRadiusUv * 0.94, uStarRadiusUv * 1.02, r);

  // Subtle animated radial coronal streamers
  vec2 dir = p / max(r, 0.0001);
  float streamerNoise = snoise(vec3(dir * 2.9, uTime * 0.075 - d * 1.15));
  float fineStreamers = snoise(vec3(dir * 6.8, uTime * 0.12 - d * 1.85));
  float streamers = 0.76 + 0.24 * streamerNoise + 0.11 * fineStreamers;

  // Astrophysical K-corona (tight inner) + F-corona (extended soft halo)
  float innerGlow = exp(-d * 9.0) * 0.68;
  float outerGlow = pow(max(1.0 - d, 0.0), 3.8) * 0.24 * streamers;

  // Restrained 4-point optical telescope diffraction spikes ONLY for truly luminous stars
  float spikes = 0.0;
  if (uDiffraction > 0.005) {
    float ax = abs(p.x);
    float ay = abs(p.y);
    float spH = exp(-ay * 52.0) * exp(-max(ax - uStarRadiusUv, 0.0) * 4.4);
    float spV = exp(-ax * 52.0) * exp(-max(ay - uStarRadiusUv, 0.0) * 4.4);
    // Faint secondary diagonal glints
    vec2 diag = vec2(p.x + p.y, p.x - p.y) * 0.70710678;
    float spD = (exp(-abs(diag.y) * 68.0) * exp(-max(abs(diag.x) - uStarRadiusUv, 0.0) * 6.8)
               + exp(-abs(diag.x) * 68.0) * exp(-max(abs(diag.y) - uStarRadiusUv, 0.0) * 6.8)) * 0.32;
    spikes = (spH + spV + spD) * uDiffraction * limbMask;
  }

  float edgeFade = smoothstep(1.0, 0.74, r);
  float coronaInt = (innerGlow + outerGlow) * limbMask * edgeFade * uCoronaStrength;
  float totalInt = coronaInt + spikes * edgeFade;

  vec3 col = mix(uColorInner, uColorOuter, smoothstep(0.0, 0.55, d));
  vec3 finalCol = col * coronaInt + mix(uColorInner, vec3(1.0), 0.35) * spikes * edgeFade;
  gl_FragColor = vec4(finalCol, totalInt);
}
`;

// ---------------------------------------------------------------------------
// Enhanced Accretion Disk Shader (Cataclysmic Variable / CV Systems)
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
  if (r < 0.33 || r > 1.0) discard;

  float angle = atan(p.y, p.x);
  // Differential Keplerian spiral shear
  float swirl = angle + 5.0 / max(r, 0.24) - uTime * 0.62;
  vec3 sampleP = vec3(cos(swirl) * r * 3.4, sin(swirl) * r * 3.4, uTime * 0.14);
  float bands = 0.55 + 0.45 * snoise(sampleP);
  float fineRings = 0.84 + 0.16 * sin(r * 42.0 - uTime * 1.4 + snoise(sampleP * 2.0) * 2.2);

  float innerEdge = smoothstep(0.33, 0.43, r);
  float outerEdge = smoothstep(1.0, 0.50, r);
  float radial = innerEdge * outerEdge;

  // Hot luminous inner boundary layer near white dwarf surface
  float boundaryLayer = exp(-pow((r - 0.39) * 14.0, 2.0)) * 0.55;

  // Classic CV mass-transfer impact hot spot on outer disk rim
  vec2 spotDir = vec2(cos(0.75 + uTime * 0.18), sin(0.75 + uTime * 0.18));
  float spotDist = length(p - spotDir * 0.76);
  float hotSpot = exp(-spotDist * spotDist * 42.0) * 0.72;

  vec3 col = mix(uColorInner, uColorOuter, smoothstep(0.35, 0.90, r));
  col += vec3(0.85, 0.93, 1.0) * (boundaryLayer + hotSpot);

  float alpha = (radial * bands * fineRings + boundaryLayer * 0.45 + hotSpot * 0.45) * uOpacity;
  gl_FragColor = vec4(col * (1.05 * alpha), alpha);
}
`;

// ---------------------------------------------------------------------------
// StarAssembly Helper (Photosphere + Prominences + Inner Atmosphere + Corona)
// ---------------------------------------------------------------------------
function createStarAssembly(initialTeff = 5778) {
  const group = new THREE.Group();

  const photoGeo = new THREE.SphereGeometry(1.0, 120, 120);
  const photoMat = new THREE.ShaderMaterial({
    vertexShader: PHOTOSPHERE_VERT,
    fragmentShader: PHOTOSPHERE_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uDisplaceAmp: { value: 0.0 },
      uColorHot: { value: kelvinToColor(initialTeff * 1.14) },
      uColorMid: { value: kelvinToColor(initialTeff) },
      uColorCool: { value: kelvinToColor(initialTeff * 0.76) },
      uColorLimb: { value: kelvinToColor(initialTeff * 0.80) },
      uGranuleScale: { value: 1.0 },
      uConvectionContrast: { value: 1.0 },
      uSpotAmount: { value: 0.28 },
      uBandAmount: { value: 0.0 },
      uLimb1: { value: 0.48 },
      uLimb2: { value: 0.22 },
      uRadiance: { value: 1.0 },
    },
  });
  const photosphere = new THREE.Mesh(photoGeo, photoMat);
  group.add(photosphere);

  // Subtle limb prominence / coronal loop shell
  const promGeo = new THREE.SphereGeometry(1.045, 72, 72);
  const promMat = new THREE.ShaderMaterial({
    vertexShader: PROM_VERT,
    fragmentShader: PROM_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: kelvinToColor(initialTeff * 1.06) },
      uStrength: { value: 0.28 },
    },
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const prominences = new THREE.Mesh(promGeo, promMat);
  prominences.renderOrder = 1;
  group.add(prominences);

  const atmoGeo = new THREE.SphereGeometry(1.075, 64, 64);
  const atmoMat = new THREE.ShaderMaterial({
    vertexShader: ATMO_VERT,
    fragmentShader: ATMO_FRAG,
    uniforms: {
      uColor: { value: kelvinToColor(initialTeff * 1.05) },
      uIntensity: { value: 0.24 },
    },
    side: THREE.BackSide,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const atmosphere = new THREE.Mesh(atmoGeo, atmoMat);
  group.add(atmosphere);

  // Quad spans [-3.6, 3.6] -> star radius 1.0 corresponds to 1/3.6 in UV radius
  const coronaSize = 7.2;
  const coronaGeo = new THREE.PlaneGeometry(coronaSize, coronaSize);
  const coronaMat = new THREE.ShaderMaterial({
    vertexShader: CORONA_VERT,
    fragmentShader: CORONA_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uColorInner: { value: kelvinToColor(initialTeff * 1.08) },
      uColorOuter: { value: kelvinToColor(initialTeff * 0.96) },
      uCoronaStrength: { value: 0.42 },
      uCoronaExtent: { value: 0.85 },
      uDiffraction: { value: 0.0 },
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
  const diskGeo = new THREE.PlaneGeometry(5.8, 5.8);
  const diskMat = new THREE.ShaderMaterial({
    vertexShader: DISK_VERT,
    fragmentShader: DISK_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uColorInner: { value: kelvinToColor(20000) },
      uColorOuter: { value: kelvinToColor(7800) },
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

  return { group, photosphere, photoMat, promMat, atmoMat, coronaMat, disk, diskMat };
}

function applyTemperaturePalette(assembly, params) {
  const {
    teff,
    radiance,
    coronaStrength,
    coronaExtent = 0.85,
    diffraction = 0.0,
    granuleScale = 1.0,
    bandAmount = 0.0,
    displaceAmp = 0.0,
    promStrength = 0.25,
    specClass = null,
  } = params;

  const hot = kelvinToColor(teff * 1.14, specClass);
  const mid = kelvinToColor(teff, specClass);
  const cool = kelvinToColor(teff * 0.74, specClass);
  const limb = kelvinToColor(teff * 0.77, specClass);

  assembly.photoMat.uniforms.uColorHot.value.copy(hot);
  assembly.photoMat.uniforms.uColorMid.value.copy(mid);
  assembly.photoMat.uniforms.uColorCool.value.copy(cool);
  assembly.photoMat.uniforms.uColorLimb.value.copy(limb);
  assembly.photoMat.uniforms.uGranuleScale.value = granuleScale;
  assembly.photoMat.uniforms.uRadiance.value = radiance;
  assembly.photoMat.uniforms.uBandAmount.value = bandAmount;
  assembly.photoMat.uniforms.uDisplaceAmp.value = displaceAmp;

  const coolFactor = THREE.MathUtils.clamp((8500 - teff) / 4800, 0.0, 1.0);
  const isDegenerate = specClass === 'WD' || specClass === 'CV';
  assembly.photoMat.uniforms.uLimb1.value = isDegenerate ? 0.26 : THREE.MathUtils.lerp(0.28, 0.58, coolFactor);
  assembly.photoMat.uniforms.uLimb2.value = isDegenerate ? 0.12 : THREE.MathUtils.lerp(0.14, 0.28, coolFactor);
  assembly.photoMat.uniforms.uSpotAmount.value = isDegenerate ? 0.03 : THREE.MathUtils.lerp(0.05, 0.50, coolFactor);

  assembly.promMat.uniforms.uColor.value.copy(hot);
  assembly.promMat.uniforms.uStrength.value = promStrength;

  assembly.atmoMat.uniforms.uColor.value.copy(hot);
  assembly.atmoMat.uniforms.uIntensity.value = 0.26 * coronaStrength;

  assembly.coronaMat.uniforms.uColorInner.value.copy(hot);
  assembly.coronaMat.uniforms.uColorOuter.value.copy(mid);
  assembly.coronaMat.uniforms.uCoronaStrength.value = coronaStrength;
  assembly.coronaMat.uniforms.uCoronaExtent.value = coronaExtent;
  assembly.coronaMat.uniforms.uDiffraction.value = diffraction;
}

// ---------------------------------------------------------------------------
// Subtle Galactic Sky Dome & Anti-Aliased Circular Twinkling Starfield
// ---------------------------------------------------------------------------
function createGalacticSkyDome() {
  const geo = new THREE.SphereGeometry(185, 48, 32);
  const mat = new THREE.ShaderMaterial({
    vertexShader: SKY_VERT,
    fragmentShader: SKY_FRAG,
    side: THREE.BackSide,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = -10;
  return mesh;
}

function createStarfield(count = 2400) {
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const sizes = new Float32Array(count);
  const phases = new Float32Array(count);
  const spikies = new Float32Array(count);

  const palette = [
    new THREE.Color(0xb8ceff),
    new THREE.Color(0xeef2fc),
    new THREE.Color(0xf6e8cb),
    new THREE.Color(0xe6c382),
    new THREE.Color(0xdca270),
  ];

  for (let i = 0; i < count; i++) {
    const u = Math.random();
    const v = Math.random();
    const theta = 2.0 * Math.PI * u;
    const phi = Math.acos(2.0 * v - 1.0);
    const r = 80.0 + Math.random() * 65.0;

    positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
    positions[i * 3 + 2] = r * Math.cos(phi);

    const c = palette[Math.floor(Math.random() * palette.length)];
    const mag = Math.pow(Math.random(), 3.2);
    const brightness = 0.16 + mag * 0.72;
    colors[i * 3] = c.r * brightness;
    colors[i * 3 + 1] = c.g * brightness;
    colors[i * 3 + 2] = c.b * brightness;

    sizes[i] = 1.6 + mag * 5.2;
    phases[i] = Math.random() * 10.0;
    spikies[i] = mag > 0.62 ? (mag - 0.62) / 0.38 : 0.0;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
  geo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
  geo.setAttribute('aSpiky', new THREE.BufferAttribute(spikies, 1));

  const mat = new THREE.ShaderMaterial({
    vertexShader: STARFIELD_VERT,
    fragmentShader: STARFIELD_FRAG,
    uniforms: {
      uTime: { value: 0 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
    },
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });

  return { points: new THREE.Points(geo, mat), mat };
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
    this.uiScale = 1.0;
    this.showSunRef = false;
    this.panelOffsetPx = 368;
    this.currentOffsetPx = 368;

    this.simTime = 0;
    this.lastFrameTime = performance.now();

    // Smoothly interpolated stellar state (anchored to Sun = 1.00 radiance, 0.42 corona)
    this.current = {
      teff: 5778,
      logL: 0.0,
      visualRadius: 1.18,
      radiusSolar: 1.0,
      radiance: 1.00,
      corona: 0.42,
      coronaExtent: 0.85,
      diffraction: 0.0,
      granuleScale: 1.0,
      bandAmount: 0.0,
      displaceAmp: 0.0,
      promStrength: 0.28,
      sunVisualRadius: 1.18,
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
    this.renderer.toneMappingExposure = 0.96;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
  }

  _initScene() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x060810);

    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera = new THREE.PerspectiveCamera(38, w / h, 0.1, 400);
    this.camera.position.set(0, 0.55, 5.4);

    this.skyDome = createGalacticSkyDome();
    this.scene.add(this.skyDome);

    const sf = createStarfield(2400);
    this.starfield = sf.points;
    this.starfieldMat = sf.mat;
    this.scene.add(this.starfield);

    this.primary = createStarAssembly(5778);
    this.scene.add(this.primary.group);

    // Calibrated Solar Reference (G2V: 5,778 K, 1.0 L_sun, radiance = 1.00, corona = 0.42)
    this.sunRef = createStarAssembly(5778);
    applyTemperaturePalette(this.sunRef, {
      teff: 5778,
      radiance: 1.00,
      coronaStrength: 0.42,
      coronaExtent: 0.82,
      diffraction: 0.0,
      granuleScale: 1.05,
      bandAmount: 0.0,
      displaceAmp: 0.0,
      promStrength: 0.26,
      specClass: 'G',
    });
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

      // Selective HDR threshold > 1.0 so dim dwarfs stay crisp with zero washout,
      // the Sun blooms delicately, and high-luminosity giants/O/B stars glow vividly.
      this.bloomPass = new UnrealBloomPass(
        new THREE.Vector2(w, h),
        0.32,   // restrained base strength
        0.52,   // tighter optical radius
        1.04    // selective HDR luminance threshold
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
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(w, h, false);
      if (this.starfieldMat) {
        this.starfieldMat.uniforms.uPixelRatio.value = dpr * Math.pow(this.uiScale, 0.55);
      }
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

  setUiScale(scale) {
    this.uiScale = Math.max(1.0, scale || 1.0);
    if (this.starfieldMat) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.starfieldMat.uniforms.uPixelRatio.value = dpr * Math.pow(this.uiScale, 0.55);
    }
  }

  setLabelElements(primaryEl, sunEl) {
    this.primaryLabelEl = primaryEl;
    this.sunLabelEl = sunEl;
  }

  _minSurfaceGap(primaryRadius) {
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
    const logg = physics.logg;
    const radiusSolar = Math.max(0.007, physics.radius_solar || 1.0);
    const lumSolar = Math.max(1e-6, physics.luminosity_solar || 1.0);

    // Smooth monotonic log mapping across 4.5+ decades (0.008 R_sun WD -> 350 R_sun Supergiant)
    const logR = Math.log2(radiusSolar);
    const visualRadius = THREE.MathUtils.clamp(1.18 + 0.115 * logR, 0.36, 2.28);
    const sunVisualRadius = THREE.MathUtils.clamp(1.18 - 0.115 * logR, 0.22, 1.98);

    // Wide calibrated perceptual brightness hierarchy anchored at Sun (logL = 0 -> radiance 1.00, corona 0.42)
    const logL = Math.log10(lumSolar);
    const tempBias = THREE.MathUtils.clamp(Math.log2(Math.max(teff, 600) / 5778) * 0.12, -0.18, 0.28);
    const isSubstellar = specClass === 'L' || specClass === 'T';

    const radiance = isSubstellar
      ? (specClass === 'T' ? 0.36 : 0.50)
      : THREE.MathUtils.clamp(1.00 + 0.135 * logL + tempBias * 0.50, 0.54, 1.88);

    const corona = isSubstellar
      ? (specClass === 'T' ? 0.06 : 0.13)
      : THREE.MathUtils.clamp(0.42 + 0.115 * logL + tempBias * 0.22, 0.14, 1.12);

    // Corona radial reach scales with intrinsic luminosity (tight for dwarfs, sweeping for supergiants)
    const coronaExtent = isSubstellar
      ? 0.45
      : THREE.MathUtils.clamp(0.82 + 0.08 * logL, 0.52, 1.18);

    // Optical telescope 4-point diffraction spikes appear ONLY on genuinely luminous stars (> ~6 L_sun)
    const diffraction = isSubstellar
      ? 0.0
      : THREE.MathUtils.clamp((logL - 0.8) / 3.8, 0.0, 1.0) * 0.42;

    // Convective granulation scale (giants have huge super-cells, WDs are smooth & fine)
    const granuleScale = specClass === 'WD'
      ? 1.55
      : THREE.MathUtils.clamp(1.12 - 0.10 * Math.max(0, logR), 0.46, 1.45);

    // Brown dwarf atmospheric cloud bands (L/T classes)
    const bandAmount = specClass === 'T' ? 0.95 : (specClass === 'L' ? 0.82 : 0.0);

    // Subtle photospheric billowing for inflated low-gravity giants & supergiants
    const isInflatedGiant = !isSubstellar && specClass !== 'WD' && specClass !== 'CV'
      && ((logg !== null && logg !== undefined && logg < 2.2) || radiusSolar > 22.0);
    const displaceAmp = isInflatedGiant
      ? THREE.MathUtils.clamp((radiusSolar > 22 ? Math.log10(radiusSolar / 15) * 0.011 : 0.008), 0.004, 0.018)
      : 0.0;

    // Limb prominence intensity (active convective stars & giants; muted on WDs & dim brown dwarfs)
    let promStrength = 0.26;
    if (isSubstellar) {
      promStrength = 0.0;
    } else if (specClass === 'WD') {
      promStrength = 0.04;
    } else if (specClass === 'M' || specClass === 'K' || specClass === 'G' || specClass === 'CARBON') {
      promStrength = THREE.MathUtils.clamp(0.20 + 0.06 * Math.max(0, logL + 1.5), 0.16, 0.48);
    } else {
      promStrength = THREE.MathUtils.clamp(0.14 + 0.05 * Math.max(0, logL), 0.14, 0.42);
    }

    const diskOpacity = physics.has_accretion_disk ? 0.72 : 0.0;

    this.target = {
      teff,
      logL,
      visualRadius,
      radiusSolar,
      radiance,
      corona,
      coronaExtent,
      diffraction,
      granuleScale,
      bandAmount,
      displaceAmp,
      promStrength,
      sunVisualRadius,
      diskOpacity,
      specClass,
    };
    this.primaryLabelReady = true;

    this.controls.minDistance = visualRadius * 1.75;
    this.controls.maxDistance = Math.max(visualRadius * 10.5, this._computeIdealDistance(true) * 2.4);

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

    this._projVec.copy(worldCenter).addScaledVector(this._camUp, radius * 1.12);
    this._projVec.project(this.camera);

    if (this._projVec.z < -1 || this._projVec.z > 1) {
      el.classList.add('hidden');
      return;
    }

    const x = (this._projVec.x * 0.5 + 0.5) * w;
    const y = (-this._projVec.y * 0.5 + 0.5) * h - 10 * this.uiScale;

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
    this.current.logL += (this.target.logL - this.current.logL) * k;
    this.current.visualRadius += (this.target.visualRadius - this.current.visualRadius) * k;
    this.current.radiance += (this.target.radiance - this.current.radiance) * k;
    this.current.corona += (this.target.corona - this.current.corona) * k;
    this.current.coronaExtent += (this.target.coronaExtent - this.current.coronaExtent) * k;
    this.current.diffraction += (this.target.diffraction - this.current.diffraction) * k;
    this.current.granuleScale += (this.target.granuleScale - this.current.granuleScale) * k;
    this.current.bandAmount += (this.target.bandAmount - this.current.bandAmount) * k;
    this.current.displaceAmp += (this.target.displaceAmp - this.current.displaceAmp) * k;
    this.current.promStrength += (this.target.promStrength - this.current.promStrength) * k;
    this.current.sunVisualRadius += (this.target.sunVisualRadius - this.current.sunVisualRadius) * k;
    this.current.diskOpacity += (this.target.diskOpacity - this.current.diskOpacity) * k;
    this.current.specClass = this.target.specClass;

    // Smoothly slide camera frustum offset as right panel / H-R widget opens/collapses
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
      this.starfield.rotation.y += dt * 0.0020;
      this.skyDome.rotation.y += dt * 0.0008;
    }

    if (this.starfieldMat) {
      this.starfieldMat.uniforms.uTime.value = now * 0.001;
    }

    // Apply physical state to primary star
    const r = this.current.visualRadius;
    this.primary.group.scale.setScalar(r);
    this.primary.photoMat.uniforms.uTime.value = this.simTime;
    this.primary.promMat.uniforms.uTime.value = this.simTime;
    this.primary.coronaMat.uniforms.uTime.value = this.simTime;

    applyTemperaturePalette(this.primary, {
      teff: this.current.teff,
      radiance: this.current.radiance,
      coronaStrength: this.current.corona * this.bloomMultiplier,
      coronaExtent: this.current.coronaExtent,
      diffraction: this.current.diffraction * this.bloomMultiplier,
      granuleScale: this.current.granuleScale,
      bandAmount: this.current.bandAmount,
      displaceAmp: this.current.displaceAmp,
      promStrength: this.current.promStrength * Math.min(1.5, this.bloomMultiplier),
      specClass: this.current.specClass,
    });

    // Accretion disk visibility for Cataclysmic Variables (CV)
    const showDisk = this.current.diskOpacity > 0.015;
    this.primary.disk.visible = showDisk;
    if (showDisk) {
      this.primary.diskMat.uniforms.uTime.value = this.simTime;
      this.primary.diskMat.uniforms.uOpacity.value = this.current.diskOpacity;
    }

    // Position comparison Sun to the right of the primary star
    if (this.showSunRef) {
      const sr = this.current.sunVisualRadius;
      const gap = this._minSurfaceGap(r);
      const primaryTargetX = -(sr + gap * 0.5);
      const sunTargetX = r + gap * 0.5;

      this.primary.group.position.x += (primaryTargetX - this.primary.group.position.x) * k;
      const minSunX = this.primary.group.position.x + r + gap + sr;
      this.sunRef.group.position.x = Math.max(minSunX, sunTargetX);

      this.sunRef.group.scale.setScalar(sr);
      this.sunRef.photoMat.uniforms.uTime.value = this.simTime * 0.9;
      this.sunRef.promMat.uniforms.uTime.value = this.simTime * 0.9;
      this.sunRef.coronaMat.uniforms.uTime.value = this.simTime * 0.9;
      // Keep Sun's corona synchronized with user's Corona & Bloom slider for honest comparison
      this.sunRef.coronaMat.uniforms.uCoronaStrength.value = 0.42 * this.bloomMultiplier;
      this.sunRef.atmoMat.uniforms.uIntensity.value = 0.26 * 0.42 * this.bloomMultiplier;
      this.sunRef.promMat.uniforms.uStrength.value = 0.26 * Math.min(1.5, this.bloomMultiplier);
    } else {
      this.primary.group.position.x += (0 - this.primary.group.position.x) * k;
    }

    if (this.useComposer) {
      // During Sun comparison, hold bloom strength constant so optical brightness is 100% honest.
      // When viewing solo, scale gently with luminosity so faint dwarfs never blow out.
      const baseBloom = this.showSunRef
        ? 0.34
        : THREE.MathUtils.clamp(0.20 + 0.055 * Math.max(0, this.current.logL), 0.16, 0.46);
      this.bloomPass.strength = THREE.MathUtils.clamp(baseBloom * this.bloomMultiplier, 0.0, 0.92);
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
