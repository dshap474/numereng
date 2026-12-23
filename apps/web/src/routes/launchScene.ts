// --------------------------------------------------------------------------- //
// Launch scene: a ray-traced black hole with a gravitationally lensed disk
// --------------------------------------------------------------------------- //
// Each pixel's light ray is integrated through Schwarzschild spacetime, so the
// far side of the disk bends over and under the shadow and the background starfield
// lenses around it.
//
// The bending never changes, only the disk turns. So the rays are traced once per
// resize ("bake") into two textures:
//   - sky:  the lensed starfield, dust lane, photon ring and shadow (one byte per pixel)
//   - map:  where each pixel's ray crosses the disk plane the first time (top face) and
//           the second (underside), as disk coordinates (x1, z1, x2, z2), half res
// Each frame then only looks those up and turns the disk: a few texture reads and
// two point lookups per pixel instead of a 160-step ray march.

const VERTEX = `#version 300 es
in vec2 p;
void main() { gl_Position = vec4(p, 0.0, 1.0); }`;

const SHARED = `
const vec3 BG = vec3(15.0, 15.0, 17.0) / 255.0;
const vec3 INK = vec3(218.0) / 255.0;
const float R_IN = 3.0;        // inner edge of the disk (scene units)
const float R_OUT = 16.0;       // ~4 shadow radii, like the NASA Goddard visualization
const float NONE = 1.0e4;      // "no crossing" marker in the map
const float RS = 1.576;        // Schwarzschild radius: puts the shadow (2.598 RS) at 4.095
const float RG = 24.0;         // gravity is integrated inside this sphere, straight outside
const float CAM_DIST = 400.0;
const float INCL = 0.08;       // camera height above the disk plane (radians)

float hash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Camera ray through a pixel (bottom-left origin) of a target centred on the hole.
vec3 cameraRay(vec2 off, float focal, out vec3 cam) {
  cam = vec3(0.0, sin(INCL), cos(INCL)) * CAM_DIST;
  vec3 fwd = normalize(-cam);
  vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
  vec3 up = cross(right, fwd);
  return normalize(fwd * focal + right * off.x + up * off.y);
}

// Sky coordinates of a direction, in CSS pixels on an unlensed screen.
vec2 skyCoord(vec3 v, float focal, float dpr) {
  return vec2(atan(v.x, -v.z), asin(clamp(v.y, -1.0, 1.0))) * focal / dpr;
}

// Distance along a straight ray to the gravity sphere (1e6 if it misses).
float sphereEntry(vec3 p, vec3 v) {
  float b = dot(p, v);
  float disc = b * b - (dot(p, p) - RG * RG);
  return disc > 0.0 && (-b - sqrt(disc)) > 0.0 ? -b - sqrt(disc) : 1.0e6;
}`;

// --------------------------------------------------------------------------- //
// Bake: trace every ray once
// --------------------------------------------------------------------------- //
const BAKE = `#version 300 es
precision highp float;
out vec4 outColor;
${SHARED}

uniform vec2 u_center;   // black hole on screen, in this target's pixels (bottom-left origin)
uniform vec2 u_origin;   // this target's bottom-left corner within the full frame
uniform float u_focal;   // this target's pixels per radian
uniform float u_dpr;     // this target's pixels per CSS pixel
uniform int u_mode;      // 0 = photon ring + shadow, 1 = disk crossing map

// Crossings are kept by order, whatever their radius: the first always lands on the disk's
// top face, the second on its underside. Each image then varies smoothly over the whole
// screen, so neighbouring texels blend without seams.
vec4 crossings;
int found;
void record(vec3 q) {
  // Far outside the disk only the direction matters; keep it in half-float range.
  vec2 c = q.xz * min(1.0, 60.0 / length(q.xz));
  if (found == 0) crossings.xy = c; else if (found == 1) crossings.zw = c;
  found++;
}

void main() {
  vec3 p;
  vec3 v = cameraRay(gl_FragCoord.xy + u_origin - u_center, u_focal, p);
  crossings = vec4(NONE);
  found = 0;
  float tEnter = sphereEntry(p, v);
  if (v.y < 0.0) {
    float t = -p.y / v.y;
    if (t < tEnter) record(p + v * t);
  }
  bool captured = false;
  float minR = 1e6;
  if (tEnter < 1.0e5) {
    p += v * tEnter;
    vec3 L = cross(p, v);
    float h2 = dot(L, L);
    // x'' = -1.5 RS h^2 x / r^5 is the exact light path only while h stays constant, so v
    // must be free to speed up near the hole. Renormalizing it bends light far too much.
    for (int i = 0; i < 480; i++) {
      float r = length(p);
      minR = min(minR, r);
      if (r < RS * 1.02) { captured = true; break; }
      if (i > 4 && r > RG && dot(p, v) > 0.0) break;
      // Finer steps than a live tracer could afford: this runs once per resize.
      float dt = clamp(r * 0.03, 0.01, 0.6) / length(v);
      float w1 = smoothstep(RG, RG * 0.7, r);
      vec3 a1 = (-1.5 * RS * h2 * w1 / pow(r, 5.0)) * p;
      vec3 pn = p + v * dt + 0.5 * a1 * dt * dt;
      float rn = length(pn);
      float w2 = smoothstep(RG, RG * 0.7, rn);
      vec3 a2 = (-1.5 * RS * h2 * w2 / pow(rn, 5.0)) * pn;
      if (p.y * pn.y <= 0.0 && abs(p.y - pn.y) > 1e-7) {
        record(mix(p, pn, abs(p.y) / (abs(p.y) + abs(pn.y))));
      }
      p = pn;
      v += 0.5 * (a1 + a2) * dt;
    }
    // After leaving the sphere the ray is straight again.
    if (!captured && abs(v.y) > 1e-6) {
      float t = -p.y / v.y;
      if (t > 0.0) record(p + v * t);
    }
  }

  if (u_mode == 1) {
    outColor = crossings;
    return;
  }
  // 0 marks the shadow; otherwise sqrt-encoded luminance (finer steps where it is dim).
  if (captured) {
    outColor = vec4(0.0);
    return;
  }
  // Photon ring: light that skimmed the photon sphere (r = 1.5 rs) on its way out.
  float lum = exp(-pow((minR - 1.5 * RS) / 0.4, 2.0)) * 0.2;
  outColor = vec4((1.0 + sqrt(clamp(lum, 0.0, 1.0)) * 254.0) / 255.0, 0.0, 0.0, 1.0);
}`;

// --------------------------------------------------------------------------- //
// Display: turn the disk over the baked lensing every frame
// --------------------------------------------------------------------------- //
const DISPLAY = `#version 300 es
precision highp float;
out vec4 outColor;
${SHARED}

uniform sampler2D u_sky;
uniform sampler2D u_map;
uniform float u_dpr;
uniform vec2 u_res;
uniform vec2 u_center;
uniform float u_shadowPx;
uniform float u_time;

const float SHADOW_FIT = 1.05;  // traced shadow radius / u_shadowPx
const float DR = 0.2;          // ring spacing of disk streaks
const float DS = 0.9;          // slot length along a ring
const float OMEGA_IN = 0.55;   // angular speed at the inner edge (rad/s)
const float CHANCE = 0.55;     // share of slots holding a streak

// 1D box of half-width w at offset x, averaged over a pixel footprint f.
float box(float x, float w, float f) {
  f = max(f, 1e-4);
  return max(0.0, min(x + 0.5 * f, w) - max(x - 0.5 * f, -w)) / f;
}

// Orbiting streaks of light, one candidate per (ring, slot) cell, each ring turning at
// its own Keplerian rate. qx/qy are the screen derivatives of q: they size the pixel's
// footprint along and across the orbit, and once a pixel spans whole cells the streaks
// are replaced by their average so distant, foreshortened disk reads as smooth light.
// Brightness of the clumps along one lane of sin(r * f + c), mean ~1. The whole lane
// turns at its centre radius's Kepler rate; fades to the mean once a pixel spans a clump.
float clumps(float r, float f, float c, float theta, float fa, float seed) {
  float id = floor((r * f + c + 1.5707963) / 6.2831853);
  float lr = max(R_IN, (id * 6.2831853 + 1.5707963 - c) / f);
  float m = 2.0 + floor(hash(vec2(id, 7.0 + seed)) * 4.0);
  float ph = hash(vec2(id + seed, 3.0)) * 6.2831853;
  float spin = OMEGA_IN * pow(R_IN / lr, 1.5) * u_time;
  float c2 = 0.25 + 1.5 * smoothstep(-0.2, 0.9, sin(m * (theta - spin) + ph));
  return mix(1.0, c2, exp(-0.5 * pow(m * fa, 2.0)));
}

// One scale of streaks: cells DR*S wide and DS*S long, each ring at its Kepler rate.
float streaks(vec2 q, float r, float fr, float fs, float S) {
  float dr = DR * S;
  float ds = DS * S;
  float ring = floor(r / dr);
  float rc = (ring + 0.5) * dr;
  float n = max(6.0, floor(6.2831853 * rc / ds));
  float slotLen = 6.2831853 * rc / n;
  float omega = OMEGA_IN * pow(R_IN / max(rc, R_IN), 1.5);
  float u = fract((atan(q.y, q.x) - omega * u_time) / 6.2831853) * n;
  float slot = floor(u);
  float salt = S * 13.7;
  float h1 = hash(vec2(ring + salt, slot));
  float h2 = hash(vec2(slot, ring + 17.0 + salt));
  float h3 = hash(vec2(ring + 3.1, slot + 9.7 + salt));
  float h4 = hash(vec2(slot + 5.3 + salt, ring + 2.9));
  float half_ = (0.2 + 0.25 * h2);       // half-length in slot units
  float along = (u - (slot + 0.5 + (h3 - 0.5) * (1.0 - 2.0 * half_))) * slotLen;
  float len = half_ * slotLen;
  float across = r - (rc + (h4 - 0.5) * dr * 0.4);
  float wr = (0.014 + 0.01 * h4) * S;
  float tail = 0.2 + 0.8 * smoothstep(-len, len, along);   // fades behind the leading edge
  float cover = box(across, wr, fr) * box(along, len, fs);
  return step(h1, CHANCE) * cover * tail * (0.45 + 0.55 * h3);
}

// How much gas there is at radius r: a sharp inner edge and a long outer fade.
float diskDensity(float r) {
  return smoothstep(R_IN - 0.2, R_IN + 0.8, r) * (1.0 - smoothstep(9.5, R_OUT, r));
}

vec2 shadeDisk(vec2 q, vec2 qx, vec2 qy) {
  float r = length(q);
  if (r < R_IN - 0.2 || r > R_OUT) return vec2(0.0);
  vec2 radial = q / r;
  vec2 tang = vec2(-radial.y, radial.x);
  float fr = abs(dot(qx, radial)) + abs(dot(qy, radial));
  float fs = abs(dot(qx, tang)) + abs(dot(qy, tang));

  float density = diskDensity(r);
  float beam = 0.75 - 0.3 * radial.x;    // Doppler: the approaching side is brighter
  // Level of detail: where lensing squeezes the disk so a pixel spans several rings
  // (the arc below the shadow), draw coarser streak cells instead of averaging them
  // away, so every part of the disk still reads as streaks. Like mipmapping.
  float lod = clamp(log2(max(fr / (DR * 0.45), 1.0)), 0.0, 3.0);
  float l0 = floor(lod);
  float s0 = exp2(l0);
  float sample_ = mix(streaks(q, r, fr, fs, s0), streaks(q, r, fr, fs, s0 * 2.0), fract(lod));
  float slotLen = DS * s0 * exp2(fract(lod));
  float frl = fr / (DR * s0 * exp2(fract(lod)));
  // Expected value of the same, for pixels too coarse to resolve single streaks.
  float mean = CHANCE * (2.0 * 0.019 / DR) * (2.0 * 0.325) * 0.6 * 0.72;
  // A streak foreshortened along its length to a few pixels reads as glitter, so blend
  // those early. Radial squeeze (the thin lensed arcs) stays sharp until rings merge.
  // Judge by how long a typical streak looks on screen: where the orbit points at the
  // camera (the left and right edges of the shadow) streaks shrink to dots, so they
  // blend into smooth light there instead of breaking up.
  float streakPx = 0.325 * slotLen / fs;
  float k = max(1.0 - smoothstep(3.0, 9.0, streakPx), smoothstep(0.4, 1.5, frl));
  // Hotter, brighter gas toward the inner edge, as in a real accretion disk.
  float heat = 1.0 + 2.5 * pow(R_IN / r, 2.0);
  // Unresolved streaks average out dimmer than the eye expects of lit gas; lift them.
  // Concentric gas lanes: where streaks blend away (the shadow's sides) the light keeps
  // its orbital texture as fine lines instead of a flat glow. Each term fades once the
  // pixel footprint spans its wavelength, so the lanes never alias.
  // Thin bright lanes (sharpened sines) over a dimmer floor, mean kept near 1.
  // Each lane is broken into a few long clumps that orbit at the lane's Kepler speed,
  // so the lines visibly flow even where the orbit is foreshortened at the sides.
  float theta = atan(q.y, q.x);
  float fa = fs / r;   // angular footprint of the pixel
  // Thin, bright lines over a dark floor. Each pow-16 peak averages ~0.14, so dividing
  // by that keeps the mean at 1; where a pixel spans a line it falls back to the mean.
  float e1 = exp(-0.5 * pow(22.0 * fr * 1.4, 2.0));
  float e2 = exp(-0.5 * pow(13.3 * fr * 1.4, 2.0));
  float p1 = pow(0.5 + 0.5 * sin(r * 22.0 + 1.3), 16.0) / 0.14 * clumps(r, 22.0, 1.3, theta, fa, 0.0);
  float p2 = pow(0.5 + 0.5 * sin(r * 13.3 + 4.1), 16.0) / 0.14 * clumps(r, 13.3, 4.1, theta, fa, 31.0);
  // Where lensing packs the fine lines below a pixel, wider-spaced lines take over, so
  // the texture stays line-like all the way to the shadow instead of melting into glow.
  float e3 = exp(-0.5 * pow(7.1 * fr * 1.4, 2.0));
  float e4 = exp(-0.5 * pow(3.9 * fr * 1.4, 2.0));
  float p3 = pow(0.5 + 0.5 * sin(r * 7.1 + 2.6), 16.0) / 0.14 * clumps(r, 7.1, 2.6, theta, fa, 57.0);
  float p4 = pow(0.5 + 0.5 * sin(r * 3.9 + 5.3), 16.0) / 0.14 * clumps(r, 3.9, 5.3, theta, fa, 83.0);
  float lane = 0.15 + 0.45 * mix(mix(1.0, p3, e3), p1, e1) + 0.4 * mix(mix(1.0, p4, e4), p2, e2);
  // Outer gas is fainter; give its lines more contrast so they stay crisp to the tip.
  lane = max(0.0, mix(1.0, lane, 1.0 + 0.7 * smoothstep(7.0, 13.0, r)));
  float light = mix(sample_, mean * 2.2 * lane, k) * density * heat;
  // The glowing gas the streaks ride in: bright at the inner edge, faint further out.
  float haze = density * (0.012 + 0.25 * pow(R_IN / r, 2.5)) * mix(1.0, lane, 0.9);
  return vec2((light + haze) * beam, clamp(light * 1.2 + haze, 0.0, 1.0));
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
             mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0)), f.x), f.y);
}
float fbm(vec2 p) {
  float s = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; }
  return s;
}

// One star layer: at most one star per cell of cellPx CSS pixels, each glimmering at
// its own slow rate.
float starLayer(vec2 P, float cellPx, float chance, float sizePx, float peak, float halo, float salt) {
  vec2 g = P / cellPx;
  vec2 cell = floor(g);
  if (hash(cell + salt) >= chance) return 0.0;
  vec2 at = cell + 0.15 + 0.7 * vec2(hash(cell + salt + 7.0), hash(cell + salt + 13.0));
  float d = length(g - at) * cellPx * u_dpr;           // device pixels from the star
  float b = peak * pow(hash(cell + salt + 29.0), 2.2);  // many faint, few bright
  float h = hash(cell + salt + 41.0);
  b *= 1.0 + 0.35 * sin(u_time * (0.6 + 1.8 * h) + 6.2831853 * hash(cell + salt + 53.0));
  float s = sizePx * u_dpr;
  return b * (exp(-(d * d) / (s * s)) + halo * exp(-d / (5.0 * u_dpr)));
}

// The galaxy turns slowly about a centre far off to the lower left; nearer layers drift
// faster, which gives the field depth.
const vec2 PIVOT = vec2(-2600.0, -1400.0);
const float SPIN = 4.5e-4;     // rad/s for the nearest layer (~1.4 CSS px/s on screen)
vec2 turn(vec2 P, float rate) {
  float a = SPIN * rate * u_time;
  float c = cos(a), s = sin(a);
  vec2 d = P - PIVOT;
  return PIVOT + vec2(c * d.x - s * d.y, s * d.x + c * d.y);
}

// The background sky at lensed sky coordinates P (CSS pixels), so density is size-independent.
float sky(vec2 P0) {
  vec2 P = turn(P0, 0.45);
  // A faint dust lane crossing the frame diagonally, like a galactic plane behind the hole.
  // Steep and off to the right, so it never runs along the disk.
  float across = dot(P, normalize(vec2(1.0, -0.45))) - 650.0;
  float band = exp(-pow(across / 300.0, 2.0));
  float dust = fbm(P / 260.0);
  float lane = band * (0.012 + 0.035 * smoothstep(0.42, 0.85, dust));
  lane *= 1.0 - 0.6 * smoothstep(0.5, 0.75, fbm(P / 90.0 + 4.0)) * band;  // dark filaments
  float crowd = 1.0 + 2.5 * band;
  float lum = lane;
  lum += starLayer(P, 9.0, 0.22 * crowd, 0.55, 0.35, 0.0, 0.0);
  lum += starLayer(turn(P0, 0.7), 34.0, 0.35, 0.8, 0.75, 0.0, 51.0);
  lum += starLayer(turn(P0, 1.0), 140.0, 0.45, 1.1, 1.0, 0.12, 97.0);
  return lum;
}

// Bilinear lookup that never blends a crossing with a "no crossing" texel (that would
// invent far-away points and leave dark seams at the edges of each lensed image).
vec4 sampleMap(vec2 frag) {
  vec2 size = vec2(textureSize(u_map, 0));
  vec2 g = frag * size / u_res - 0.5;
  ivec2 i = ivec2(floor(g));
  vec2 f = fract(g);
  ivec2 hi = ivec2(size) - 1;
  vec4 a = texelFetch(u_map, clamp(i, ivec2(0), hi), 0);
  vec4 b = texelFetch(u_map, clamp(i + ivec2(1, 0), ivec2(0), hi), 0);
  vec4 c = texelFetch(u_map, clamp(i + ivec2(0, 1), ivec2(0), hi), 0);
  vec4 d = texelFetch(u_map, clamp(i + ivec2(1, 1), ivec2(0), hi), 0);
  vec4 lin = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  // Blend only when all four texels hold a crossing. The first image is continuous, however
  // steep on a small screen; the second can wind up faster than the map resolves.
  vec4 lo = min(min(a, b), min(c, d));
  vec4 hi4 = max(max(a, b), max(c, d));
  bvec2 ok = bvec2(hi4.x < NONE * 0.5,
                   hi4.z < NONE * 0.5 && max(hi4.z - lo.z, hi4.w - lo.w) < 4.0);
  // At the first image's edge take the nearest texel that has a crossing, so the half-res
  // map never leaves a gap against the shadow.
  vec2 near = vec2(NONE);
  float best = 9.0;
  vec2 taps[4] = vec2[4](vec2(0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(1.0));
  vec4 vals[4] = vec4[4](a, b, c, d);
  for (int k = 0; k < 4; k++) {
    float dist = dot(f - taps[k], f - taps[k]);
    if (vals[k].x < NONE * 0.5 && dist < best) { best = dist; near = vals[k].xy; }
  }
  // The second image changes faster than a texel only in the hairline ring hugging the
  // shadow, where a nearest texel would glitter; leave that to the photon rim.
  return vec4(ok.x ? lin.xy : near, ok.y ? lin.zw : vec2(NONE));
}

void main() {
  vec4 m = sampleMap(gl_FragCoord.xy);
  vec4 mx = dFdx(m), my = dFdy(m);
  ivec2 px = ivec2(gl_FragCoord.xy);
  float raw = texelFetch(u_sky, px, 0).r * 255.0;
  // The traced capture edge is stair-stepped by the integrator; a Schwarzschild shadow is
  // a perfect circle, so draw it as one (radius measured from the trace), antialiased.
  float edge = length(gl_FragCoord.xy - u_center) - u_shadowPx * SHADOW_FIT;
  float lit = smoothstep(-0.75, 0.75, edge);
  float lum = raw < 0.5 ? 0.0 : pow((raw - 1.0) / 254.0, 2.0);
  // Soft glow around the hole, computed here so it stays a smooth gradient.
  lum += exp(-length(gl_FragCoord.xy - u_center) / (u_shadowPx * 1.6)) * 0.07;
  // The far sky is lensed as by a point mass (beta = theta - thetaE^2 / theta): smooth
  // everywhere, with stars sliding into arcs along the Einstein ring. The traced
  // geodesics stop at a finite sphere, which would leave a visible seam in the sky.
  vec2 d = gl_FragCoord.xy - u_center;
  float theta = max(length(d), 1.0);
  float thetaE = u_shadowPx * 1.45;
  vec2 P = d * ((theta - thetaE * thetaE / theta) / theta) / u_dpr;
  // Seen this close to edge-on, the near side of the disk is a long path through gas: it
  // glows brighter and hides what is behind it. The lower arc therefore runs into the
  // disk's front edge and disappears there, instead of showing through it.
  bool near = m.x < NONE * 0.5 && m.y > 0.0;
  float gas = near ? diskDensity(length(m.xy)) : 0.0;
  float veil = 1.0 - smoothstep(0.05, 0.9, gas);
  lum += sky(P);
  // Thin bright rim hugging the shadow: light that orbited near the photon sphere.
  lum += 0.55 * exp(-max(theta - u_shadowPx * SHADOW_FIT, 0.0) / (2.5 * u_dpr));
  vec3 bg = (BG + INK * lum * veil) * lit;

  vec3 col = vec3(0.0);
  float trans = 1.0;
  // First crossing: the disk's top face. Its near side (z > 0) passes in front of the
  // shadow; the far side, lensed up over the hole, is cut off by it.
  if (m.x < NONE * 0.5) {
    vec2 s = shadeDisk(m.xy, mx.xy, my.xy) * (near ? 1.0 : lit) * vec2(1.0 + 0.7 * gas, 1.0);
    col += INK * s.x;
    trans *= 1.0 - s.y;
  }
  // Second crossing: the far underside, lensed under the hole. It tucks in behind the near
  // side of the disk, so the gas there hides it.
  if (m.z < NONE * 0.5) {
    vec2 s = shadeDisk(m.zw, mx.zw, my.zw) * lit * veil;
    col += trans * INK * s.x;
    trans *= 1.0 - s.y;
  }
  // Dither below one 8-bit step so the dark gradients never band.
  col += trans * bg + (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  outColor = vec4(col, 1.0);
}`;

const CAM_DIST = 400; // keep in sync with the shaders
const MAP_SCALE = 0.5; // crossing map resolution relative to a high-density screen
const FRAME_MS = 1000 / 60; // the disk moves slowly; 60fps is plenty on 120Hz screens

export function startLaunchScene(canvas: HTMLCanvasElement, reducedMotion: () => boolean) {
  const noop = Object.assign(() => {}, { update: () => {} });
  const gl = canvas.getContext('webgl2', {
    antialias: false,
    alpha: false,
    depth: false,
    stencil: false,
  });
  // Half-float render targets hold the crossing map.
  if (!gl?.getExtension('EXT_color_buffer_float')) return noop;

  const compile = (type: number, source: string) => {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(shader));
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  };
  const link = (fragment: string) => {
    const vs = compile(gl.VERTEX_SHADER, VERTEX);
    const fs = compile(gl.FRAGMENT_SHADER, fragment);
    const program = gl.createProgram();
    if (!vs || !fs || !program) return null;
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.bindAttribLocation(program, 0, 'p');
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
    return program;
  };
  const bake = link(BAKE);
  const display = link(DISPLAY);
  if (!bake || !display) return noop;

  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
    gl.STATIC_DRAW,
  );
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const u = (program: WebGLProgram, name: string) => gl.getUniformLocation(program, name);
  const bakeU = {
    center: u(bake, 'u_center'),
    origin: u(bake, 'u_origin'),
    focal: u(bake, 'u_focal'),
    dpr: u(bake, 'u_dpr'),
    mode: u(bake, 'u_mode'),
  };
  const displayU = {
    sky: u(display, 'u_sky'),
    map: u(display, 'u_map'),
    dpr: u(display, 'u_dpr'),
    res: u(display, 'u_res'),
    center: u(display, 'u_center'),
    shadow: u(display, 'u_shadowPx'),
    time: u(display, 'u_time'),
  };

  const sky = gl.createTexture();
  const map = gl.createTexture();
  const fbo = gl.createFramebuffer();
  type Format = 'r8' | 'rg16f' | 'rgba16f';
  const allocate = (texture: WebGLTexture | null, w: number, h: number, format: Format) => {
    gl.bindTexture(gl.TEXTURE_2D, texture);
    if (format === 'rgba16f') {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else if (format === 'rg16f') {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, w, h, 0, gl.RG, gl.HALF_FLOAT, null);
    } else gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, null);
    const filter = format === 'rgba16f' ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  };

  let started = performance.now();
  let width = 0;
  let height = 0;
  let shadow = 1;
  let dprNow = 1;
  const draw = (now: number) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    // biome-ignore lint/correctness/useHookAtTopLevel: WebGL API, not a React hook.
    gl.useProgram(display);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sky);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, map);
    gl.uniform1i(displayU.sky, 0);
    gl.uniform1i(displayU.map, 1);
    gl.uniform1f(displayU.dpr, dprNow);
    gl.uniform2f(displayU.res, width, height);
    gl.uniform2f(displayU.center, width * 0.5, height * (1 - 0.56));
    gl.uniform1f(displayU.shadow, shadow);
    gl.uniform1f(displayU.time, (now - started) / 1000);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  };

  // Trace every ray once for this size: sky at full resolution, crossings at half.
  const resize = () => {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(canvas.clientWidth * dpr);
    const h = Math.round(canvas.clientHeight * dpr);
    if (!w || !h || (w === width && h === height)) return;
    width = w;
    height = h;
    dprNow = dpr;
    canvas.width = w;
    canvas.height = h;
    // The hole sits a little below centre; its shadow is ~14% of the page height.
    shadow = Math.min(canvas.clientWidth * 0.1, canvas.clientHeight * 0.14) * dpr;
    // Scene units per nominal shadow radius; the traced edge lands at SHADOW_FIT times it.
    const focal = shadow / (3.9 / CAM_DIST);
    // biome-ignore lint/correctness/useHookAtTopLevel: WebGL API, not a React hook.
    gl.useProgram(bake);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const cx = w * 0.5;
    const cy = h * (1 - 0.56);
    const pass = (
      texture: WebGLTexture | null,
      s: number,
      mode: number,
      format: Format,
      box = [0, 0, w, h],
    ) => {
      const tw = Math.max(1, Math.round((box[2] - box[0]) * s));
      const th = Math.max(1, Math.round((box[3] - box[1]) * s));
      allocate(texture, tw, th, format);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      gl.viewport(0, 0, tw, th);
      gl.uniform2f(bakeU.center, cx * s, cy * s);
      gl.uniform2f(bakeU.origin, box[0] * s, box[1] * s);
      gl.uniform1f(bakeU.focal, focal * s);
      gl.uniform1f(bakeU.dpr, dpr * s);
      gl.uniform1i(bakeU.mode, mode);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    };
    pass(sky, 1, 0, 'r8');
    pass(map, dpr > 1 ? MAP_SCALE : 1, 1, 'rgba16f');
    draw(reducedMotion() ? started : performance.now());
  };

  let frame = 0;
  let last = 0;
  const loop = (now: number) => {
    frame = requestAnimationFrame(loop);
    if (now - last < FRAME_MS - 1) return;
    last = now;
    draw(now);
  };
  const update = () => {
    cancelAnimationFrame(frame);
    if (document.hidden) return;
    if (reducedMotion()) draw(started);
    else frame = requestAnimationFrame(loop);
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  started = performance.now();
  resize();
  update();
  document.addEventListener('visibilitychange', update);
  return Object.assign(
    () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      document.removeEventListener('visibilitychange', update);
      gl.deleteTexture(sky);
      gl.deleteTexture(map);
      gl.deleteFramebuffer(fbo);
      gl.deleteBuffer(buffer);
      gl.deleteProgram(bake);
      gl.deleteProgram(display);
    },
    { update },
  );
}
