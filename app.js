/* ============================================================
   성대·발성 랩 — engine
   Source-filter vocal synthesizer, YIN pitch tracking,
   LPC formant analysis, spectrogram, and 2D anatomy rendering.
   All code original to this app; no external libraries.
   ============================================================ */
(() => {
'use strict';

/* MediaPipe WASM이 INFO 로그를 console.error로 흘려 브라우저 콘솔에 빨간 줄로 남는다.
   앱 오류가 아닌 정보성 줄만 걸러 낸다(다른 오류는 그대로 통과). */
try {
  const __ce55 = console.error.bind(console);
  console.error = function () {
    try {
      const m = Array.prototype.map.call(arguments, (x) => String(x)).join(' ');
      if (/^INFO:\s|XNNPACK delegate|TensorFlow Lite/i.test(m) && !/\berror\b|\bfail/i.test(m.replace(/^INFO:[\s\S]*/, ''))) return;
    } catch (e) { /* ignore */ }
    __ce55.apply(null, arguments);
  };
} catch (e) { /* ignore */ }

/* ---------------- small helpers ---------------- */
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const lerp = (a, b, t) => a + (b - a) * t;
const TAU = Math.PI * 2;

const SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

function freqToMidi(f) { return 69 + 12 * Math.log2(f / 440); }
function midiToFreq(m) { return 440 * Math.pow(2, (m - 69) / 12); }
function noteInfo(f) {
  const m = freqToMidi(f);
  const near = Math.round(m);
  const cents = Math.round((m - near) * 100);
  const name = SHARP[((near % 12) + 12) % 12];
  const oct = Math.floor(near / 12) - 1;
  return { name, oct, cents, midi: near, label: name + oct };
}
function noteLabel(f) { return !f || !isFinite(f) ? '—' : noteInfo(f).label; }
function fmtHz(f) { return !f || !isFinite(f) ? '—' : (f < 100 ? f.toFixed(1) : f.toFixed(0)) + ' Hz'; }
function fmtTime(t) {
  if (!isFinite(t) || t < 0) t = 0;
  const m = Math.floor(t / 60), s = t - m * 60;
  return m + ':' + (s < 10 ? '0' : '') + s.toFixed(1);
}
function rmsOf(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, x.length));
}
function median(arr) {
  const a = Array.from(arr).filter((v) => isFinite(v)).sort((p, q) => p - q);
  return a.length ? a[a.length >> 1] : 0;
}
function std(arr) {
  if (arr.length < 2) return 0;
  let m = 0;
  for (const v of arr) m += v;
  m /= arr.length;
  let s = 0;
  for (const v of arr) s += (v - m) * (v - m);
  return Math.sqrt(s / (arr.length - 1));
}
const tick = () => new Promise((r) => setTimeout(r, 0));

/* ---------------- voice model constants ---------------- */
const VOWELS = {
  a: { sym: 'ɑ', kr: '아', f: [730, 1090, 2440, 3300, 4200], height: 0.10, front: 0.05, round: 0.00, jaw: 1.00 },
  e: { sym: 'e', kr: '에', f: [530, 1840, 2480, 3300, 4200], height: 0.55, front: 0.85, round: 0.00, jaw: 0.55 },
  i: { sym: 'i', kr: '이', f: [270, 2290, 3010, 3400, 4200], height: 0.95, front: 1.00, round: 0.00, jaw: 0.22 },
  o: { sym: 'o', kr: '오', f: [570, 840, 2410, 3200, 4200], height: 0.50, front: 0.12, round: 0.92, jaw: 0.50 },
  u: { sym: 'u', kr: '우', f: [300, 870, 2240, 3200, 4200], height: 0.90, front: 0.08, round: 1.00, jaw: 0.18 },
};
const BWS = [78, 96, 128, 160, 200];
const FAMP = [1.0, 0.72, 0.46, 0.28, 0.18];

const REGISTERS = {
  M1: { name: '흉성', code: 'M1', oq: 0.58, tilt: 1.05, breath: 0.008, amp: 1.00, thin: 0.38, shift: 0.000, bw: 0.00 },
  M2: { name: '두성', code: 'M2', oq: 0.78, tilt: 1.45, breath: 0.022, amp: 0.84, thin: 0.66, shift: 0.045, bw: 0.12 },
  F:  { name: '가성', code: 'F',  oq: 0.93, tilt: 2.00, breath: 0.060, amp: 0.56, thin: 0.88, shift: 0.085, bw: 0.26 },
};
const REG_KR = { M1: '흉성 M1', M2: '두성 M2', F: '가성' };

/* ---------------- voice types (성종) ----------------
   The vowel formants above are adult-male reference values. A singer's own
   tract length (and the vowel they actually make) is estimated from the
   spectral envelope, so the vowel targets are scaled to the voice type and to
   the individual by one factor. The passaggio bands are the register-change
   zones used for that voice; they are practice guides, not fixed rules. */
const VOICE_TYPES = {
  baritone: {
    key: 'baritone', kr: '바리톤', sex: '남성', tract: 1.00, f0Lo: 98, f0Hi: 350,
    primo: [220, 247], sec: [294, 330], primoC: 233, secC: 311,
    primoLabel: 'Bb3', secLabel: 'Eb4',
    hint: '1차 Bb3 부근에서 모음을 [ɔ] 쪽으로 살짝 어둡게, 2차 Eb4에서 더 좁혀 커버링합니다.',
  },
  tenor: {
    key: 'tenor', kr: '테너', sex: '남성', tract: 0.95, f0Lo: 130, f0Hi: 520,
    primo: [262, 294], sec: [349, 392], primoC: 277, secC: 370,
    primoLabel: 'C#4', secLabel: 'F#4',
    hint: '1차 C#4–D4에서 모음을 살짝 좁히고, 2차 F#4–G4에서 성문 과압 없이 커버링합니다.',
  },
  bass: {
    key: 'bass', kr: '베이스', sex: '남성', tract: 1.07, f0Lo: 82, f0Hi: 262,
    primo: [165, 196], sec: [220, 247], primoC: 175, secC: 233,
    primoLabel: 'F3', secLabel: 'Bb3',
    hint: '1차 F3–G3, 2차 A3–B3에서 공명을 아래로 유지하며 모음을 좁힙니다.',
  },
  mezzo: {
    key: 'mezzo', kr: '메조소프라노', sex: '여성', tract: 1.12, f0Lo: 175, f0Hi: 700,
    primo: [392, 440], sec: [523, 587], primoC: 415, secC: 554,
    primoLabel: 'G4–A4', secLabel: 'C5–D5',
    hint: '1차 G4–A4, 2차 C5–D5에서 모음을 둥글게 유지하며 성문을 가볍게 유지합니다.',
  },
  soprano: {
    key: 'soprano', kr: '소프라노', sex: '여성', tract: 1.18, f0Lo: 220, f0Hi: 1046,
    primo: [466, 523], sec: [622, 698], primoC: 494, secC: 659,
    primoLabel: 'B4–C5', secLabel: 'Eb5–F5',
    hint: '1차 B4–C5, 2차 Eb5–F5에서 모음을 수정(aggiustamento)해 공명을 위로 옮깁니다.',
  },
};
const VOICE_ORDER = ['baritone', 'tenor', 'bass', 'mezzo', 'soprano'];
const VOWEL_KEYS = ['a', 'e', 'i', 'o', 'u'];

/* envelope grid for the vowel fit */
const ENV_FREQS = [];
for (let f = 200; f <= 3600; f += 20) ENV_FREQS.push(f);
const ENV_N = ENV_FREQS.length;
const ENV_W = new Float32Array(ENV_N);
let ENV_WSUM = 0;
for (let i = 0; i < ENV_N; i++) {
  ENV_W[i] = ENV_FREQS[i] < 1000 ? 1.7 : 1.0;
  ENV_WSUM += ENV_W[i];
}

function formantEnvelopeDB(formants, scale, out) {
  for (let i = 0; i < ENV_N; i++) {
    const f = ENV_FREQS[i];
    let g = 0;
    for (let k = 0; k < 5; k++) {
      const fc = formants[k] * scale;
      const bw = BWS[k] * scale;
      const r = f / fc;
      const den = Math.sqrt((1 - r * r) * (1 - r * r) + (r * bw / fc) * (r * bw / fc));
      g += FAMP[k] / Math.max(den, 1e-3);
    }
    out[i] = 20 * Math.log10(g + 1e-9);
  }
  return out;
}

function envNormalize(src, out) {
  let m = 0;
  for (let i = 0; i < ENV_N; i++) m += src[i] * ENV_W[i];
  m /= ENV_WSUM;
  let s = 0;
  for (let i = 0; i < ENV_N; i++) {
    const d = src[i] - m;
    s += d * d * ENV_W[i];
  }
  s = Math.sqrt(s / ENV_WSUM) || 1e-6;
  for (let i = 0; i < ENV_N; i++) out[i] = (src[i] - m) / s;
  return out;
}

/* reference envelope per vowel per frequency scale (cached once) */
const ENV_SCALES = [];
for (let s = 0.72; s <= 1.4201; s += 0.02) ENV_SCALES.push(Math.round(s * 100) / 100);
const ENV_REF = {};
(() => {
  const raw = new Float32Array(ENV_N);
  for (const key of VOWEL_KEYS) {
    ENV_REF[key] = ENV_SCALES.map((s) => {
      const y = new Float32Array(ENV_N);
      formantEnvelopeDB(VOWELS[key].f, s, raw);
      envNormalize(raw, y);
      return y;
    });
  }
})();

/* Fit the measured LPC envelope to the five reference vowel shapes, letting the
   whole formant set slide in frequency (scale) so a singer's own tract length
   and vowel modification are absorbed instead of being read as a wrong vowel.
   Returns softly blended formants (continuous, stable) and a confidence. */
const FIT_ENV = new Float32Array(ENV_N);
const FIT_TMP = new Float32Array(ENV_N);
function fitVowelEnvelope(envDb, priorCenter, priorLambda) {
  envNormalize(envDb, FIT_ENV);
  let bestErr = 1e9, secondVowelErr = 1e9;
  let bestKey = 'a', bestScale = 1, bestRaw = 1;
  const vowelMin = {};
  const cands = [];
  for (const key of VOWEL_KEYS) {
    let vMin = 1e9;
    for (let i = 0; i < ENV_SCALES.length; i++) {
      const s = ENV_SCALES[i];
      const ref = ENV_REF[key][i];
      let e = 0;
      for (let j = 0; j < ENV_N; j++) {
        const d = FIT_ENV[j] - ref[j];
        e += d * d * ENV_W[j];
      }
      e = Math.sqrt(e / ENV_WSUM);
      const pen = priorLambda ? priorLambda * Math.abs(Math.log2(s / priorCenter)) : 0;
      const score = e + pen;
      if (score < vMin) vMin = score;
      if (score < bestErr) { bestErr = score; bestKey = key; bestScale = s; bestRaw = e; }
      cands.push({ key, s, e: score });
    }
    vowelMin[key] = vMin;
  }
  for (const key of VOWEL_KEYS) {
    if (key === bestKey) continue;
    if (vowelMin[key] < secondVowelErr) secondVowelErr = vowelMin[key];
  }
  /* soft blend of the candidates that are nearly as good as the best, so the
     display moves continuously with the fitted tract scale instead of snapping */
  const cutoff = bestErr + 0.06;
  let wsum = 0, f1 = 0, f2 = 0, f3 = 0, scale = 0;
  for (const c of cands) {
    if (c.e > cutoff) continue;
    const w = Math.exp(-Math.pow((c.e - bestErr) / 0.035, 2));
    const v = VOWELS[c.key].f;
    wsum += w;
    f1 += v[0] * c.s * w;
    f2 += v[1] * c.s * w;
    f3 += v[2] * c.s * w;
    scale += c.s * w;
  }
  if (!wsum) return null;
  const margin = secondVowelErr - bestErr;
  const conf = clamp(margin / 0.16, 0, 1) * clamp(1.25 - bestErr * 0.55, 0, 1);
  return {
    key: bestKey,
    f1: f1 / wsum,
    f2: f2 / wsum,
    f3: f3 / wsum,
    scale: scale / wsum,
    err: bestRaw,
    margin,
    conf: clamp(conf, 0, 1),
  };
}

/* state-side voice helpers */
let VOICE = VOICE_TYPES.baritone;
let TGT = VOWELS;
function voiceType() { return VOICE_TYPES[S.voice] || VOICE_TYPES.baritone; }
function tractScale() { return voiceType().tract * S.cal.factor; }
function scaleVowels(k) {
  const out = {};
  for (const key of VOWEL_KEYS) {
    const v = VOWELS[key];
    out[key] = { ...v, f: v.f.map((f) => f * k) };
  }
  return out;
}
function refreshVoice() {
  VOICE = voiceType();
  TGT = scaleVowels(tractScale());
}

/* the singer's own voice type and tract calibration are remembered locally;
   a sandboxed frame may block storage, so every access is guarded */
const PREF_KEY = 'vtl.prefs.v2';
function savePrefs() {
  try {
    localStorage.setItem(PREF_KEY, JSON.stringify({ voice: S.voice, cal: S.cal.factor, locked: S.cal.locked, style: S.style }));
  } catch (e) { /* storage unavailable */ }
}
function loadPrefs() {
  try {
    const raw = localStorage.getItem(PREF_KEY);
    if (!raw) return;
    const p = JSON.parse(raw);
    if (p && VOICE_TYPES[p.voice]) S.voice = p.voice;
    if (p && (p.style === 'classical' || p.style === 'belting')) S.style = p.style;
    if (p && isFinite(p.cal)) { S.cal.factor = clamp(p.cal, 0.82, 1.22); S.cal.locked = !!p.locked; }
  } catch (e) { /* storage unavailable */ }
}

/* ---------------- math: sine table, FFT, resample ---------------- */
const SIN_N = 4096;
const SIN_TAB = new Float32Array(SIN_N + 1);
for (let i = 0; i <= SIN_N; i++) SIN_TAB[i] = Math.sin((TAU * i) / SIN_N);
function fsin(x) {
  let p = x * (SIN_N / TAU);
  p -= Math.floor(p / SIN_N) * SIN_N;
  const i = p | 0, fr = p - i;
  return SIN_TAB[i] + (SIN_TAB[i + 1] - SIN_TAB[i]) * fr;
}

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -TAU / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < half; k++) {
        const ai = i + k, bi = ai + half;
        const xr = re[bi] * cr - im[bi] * ci;
        const xi = re[bi] * ci + im[bi] * cr;
        re[bi] = re[ai] - xr; im[bi] = im[ai] - xi;
        re[ai] += xr; im[ai] += xi;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nr;
      }
    }
  }
}

function hamming(n) {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.54 - 0.46 * Math.cos((TAU * i) / (n - 1));
  return w;
}

function resample(x, srIn, srOut) {
  if (Math.abs(srIn - srOut) < 1) return x;
  const ratio = srOut / srIn;
  const outLen = Math.max(1, Math.floor(x.length * ratio));
  const out = new Float32Array(outLen);
  if (ratio < 1) {
    const taps = 33, fc = 0.45 * ratio;
    const h = new Float32Array(taps);
    let sum = 0;
    for (let i = 0; i < taps; i++) {
      const n = i - (taps - 1) / 2;
      const s = n === 0 ? 2 * fc : Math.sin(TAU * fc * n) / (Math.PI * n);
      const w = 0.54 - 0.46 * Math.cos((TAU * i) / (taps - 1));
      h[i] = s * w; sum += h[i];
    }
    for (let i = 0; i < taps; i++) h[i] /= sum;
    const mid = (taps - 1) / 2;
    for (let i = 0; i < outLen; i++) {
      const center = i / ratio;
      const base = Math.floor(center - mid);
      let acc = 0;
      for (let k = 0; k < taps; k++) {
        const idx = base + k;
        if (idx >= 0 && idx < x.length) acc += x[idx] * h[k];
      }
      out[i] = acc;
    }
  } else {
    for (let i = 0; i < outLen; i++) {
      const pos = i / ratio, i0 = pos | 0, fr = pos - i0;
      out[i] = lerp(x[i0] || 0, x[i0 + 1] || 0, fr);
    }
  }
  return out;
}

/* ---------------- LPC (Levinson–Durbin) ---------------- */
function lpcCoeffs(x, order) {
  const r = new Float64Array(order + 1);
  for (let k = 0; k <= order; k++) {
    let s = 0;
    for (let i = k; i < x.length; i++) s += x[i] * x[i - k];
    r[k] = s;
  }
  if (r[0] < 1e-9) return null;
  const a = new Float64Array(order + 1);
  const tmp = new Float64Array(order + 1);
  a[0] = 1;
  let err = r[0];
  for (let i = 1; i <= order; i++) {
    let acc = r[i];
    for (let j = 1; j < i; j++) acc += a[j] * r[i - j];
    const k = acc / err;
    if (!isFinite(k)) break;
    for (let j = 0; j < i; j++) tmp[j] = a[j];
    for (let j = 1; j < i; j++) a[j] = tmp[j] - k * tmp[i - j];
    a[i] = -k;
    err *= 1 - k * k;
    if (err <= 1e-12) break;
  }
  return a;
}

/* LPC envelope in dB over a frequency grid */
function lpcEnvelope(a, freqs, sr, out) {
  for (let fi = 0; fi < freqs.length; fi++) {
    const w = (TAU * freqs[fi]) / sr;
    let re = 0, im = 0;
    for (let k = 0; k < a.length; k++) {
      const ph = w * k;
      re += a[k] * Math.cos(ph);
      im -= a[k] * Math.sin(ph);
    }
    const mag = Math.hypot(re, im);
    out[fi] = -20 * Math.log10(Math.max(mag, 1e-9));
  }
  return out;
}

/* ---------------- LPC roots -> formant poles (Durand–Kerner) ---------------- */
function polyRoots(coefs) {
  const p = coefs.length - 1;
  const roots = [];
  for (let k = 0; k < p; k++) {
    const ang = (TAU * k) / p + 0.35;
    roots.push({ re: 0.86 * Math.cos(ang), im: 0.86 * Math.sin(ang) });
  }
  const evalPoly = (z) => {
    let re = 0, im = 0;
    for (let i = 0; i < coefs.length; i++) {
      const c = coefs[i];
      const nr = re * z.re - im * z.im + c;
      const ni = re * z.im + im * z.re;
      re = nr; im = ni;
    }
    return { re, im };
  };
  for (let iter = 0; iter < 40; iter++) {
    let maxd = 0;
    for (let i = 0; i < p; i++) {
      const num = evalPoly(roots[i]);
      let dr = 1, di = 0;
      for (let j = 0; j < p; j++) {
        if (j === i) continue;
        const ar = roots[i].re - roots[j].re, ai = roots[i].im - roots[j].im;
        const nr = dr * ar - di * ai, ni = dr * ai + di * ar;
        dr = nr; di = ni;
      }
      const den = dr * dr + di * di;
      if (den < 1e-18) continue;
      const qr = (num.re * dr + num.im * di) / den;
      const qi = (num.im * dr - num.re * di) / den;
      roots[i].re -= qr;
      roots[i].im -= qi;
      const d = Math.hypot(qr, qi);
      if (d > maxd) maxd = d;
    }
    if (maxd < 1e-7) break;
  }
  return roots;
}

function formantPoles(a, sr) {
  const coefs = Array.from(a);
  const roots = polyRoots(coefs);
  const poles = [];
  for (const z of roots) {
    const mag = Math.hypot(z.re, z.im);
    if (mag <= 0.35 || mag >= 1.0) continue;
    let f = (Math.atan2(z.im, z.re) * sr) / TAU;
    if (f < 0) f = -f;
    if (f > sr / 2 - 100) continue;
    const bw = (-Math.log(mag) * sr) / Math.PI;
    if (f > 140 && f < 4800 && bw < 900) {
      if (!poles.length || Math.abs(poles[poles.length - 1].f - f) > 1) poles.push({ f, bw });
    }
  }
  poles.sort((p, q) => p.f - q.f);
  return poles;
}

/* cepstrally smoothed spectral envelope -> formants (robust on harmonic voices) */
function cepstralFormants(seg, sr, f0) {
  const N = seg.length;
  if (N < 512) return null;
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let i = 0; i < N; i++) { re[i] = seg[i]; im[i] = 0; }
  fft(re, im);
  const half = N / 2;
  const cr = new Float64Array(N), ci = new Float64Array(N);
  for (let b = 0; b < half; b++) {
    const v = Math.log(Math.hypot(re[b], im[b]) + 1e-9);
    cr[b] = v; ci[b] = 0;
    if (b > 0) cr[N - b] = v;
  }
  fft(cr, ci); /* this is the (real) cepstrum times N */
  const q = Math.round(clamp(sr * 0.45 / Math.max(70, f0 || 200), sr * 0.0007, sr * 0.0022));
  for (let i = q; i < N - q; i++) { cr[i] = 0; ci[i] = 0; }
  fft(cr, ci);
  const env = new Float32Array(half);
  for (let b = 0; b < half; b++) env[b] = cr[b] / N;
  const freqs = new Float32Array(half);
  for (let b = 0; b < half; b++) freqs[b] = (b * sr) / N;
  return pickFormants(env, freqs);
}


/* pick the candidate triple that best matches a vowel prototype and the previous frame */
function tripleScore(t, prev) {
  let dmin = Infinity;
  const TG = TGT || VOWELS;
  for (const k in TG) {
    const v = TG[k];
    const d =
      Math.pow(Math.log2(t[0] / v.f[0]) / 0.24, 2) +
      Math.pow(Math.log2(t[1] / v.f[1]) / 0.24, 2) +
      0.45 * Math.pow(Math.log2(t[2] / v.f[2]) / 0.24, 2);
    if (d < dmin) dmin = d;
  }
  let dp = 0;
  if (prev) {
    dp = Math.pow(Math.log2(t[0] / prev.f1) / 0.3, 2) + Math.pow(Math.log2(t[1] / prev.f2) / 0.3, 2);
  }
  return Math.sqrt(dmin) + 0.45 * Math.sqrt(dp);
}

function chooseTriple(cands, prev) {
  let best = null, bs = Infinity;
  for (const c of cands) {
    if (!c) continue;
    const s = tripleScore(c, prev);
    if (s < bs) { bs = s; best = c; }
  }
  return best;
}

/* choose F1..F3 from the pole set, staying close to the previous frame */
function selectFormants(poles, prev) {
  if (!poles.length) return null;
  const cand = poles.filter((p) => p.bw < 900 && p.f > 170 && p.f < 4300);
  if (cand.length < 3) return null;
  let best = null, bs = Infinity;
  for (let a = 0; a < cand.length - 2; a++) {
    const f1 = cand[a].f;
    if (f1 > 1200) continue;
    for (let b = a + 1; b < cand.length - 1; b++) {
      const f2 = cand[b].f;
      if (f2 < f1 + 150 || f2 > 3400) continue;
      for (let c = b + 1; c < cand.length; c++) {
        const f3 = cand[c].f;
        if (f3 < f2 + 160 || f3 > 4400) continue;
        const t = [f1, f2, f3];
        let s = tripleScore(t, prev);
        s += (cand[a].bw + cand[b].bw + cand[c].bw) / 3000;
        if (s < bs) { bs = s; best = t; }
      }
    }
  }
  return best;
}

/* pick formants F1..F3 from an LPC envelope */
function pickFormants(env, freqs) {
  const n = env.length;
  const peaks = [];
  for (let i = 1; i < n - 1; i++) {
    const rising = env[i] > env[i - 1];
    const falling = env[i] >= env[i + 1];
    const plateau = env[i] === env[i - 1] && env[i] > env[i + 1];
    if ((rising && falling) || plateau) {
      let lo = env[i], hi = env[i];
      for (let j = Math.max(0, i - 12); j <= Math.min(n - 1, i + 12); j++) {
        if (env[j] < lo) lo = env[j];
        if (env[j] > hi) hi = env[j];
      }
      const y0 = env[i - 1], y1 = env[i], y2 = env[i + 1];
      const den = y0 - 2 * y1 + y2;
      const d = Math.abs(den) > 1e-9 ? clamp((0.5 * (y0 - y2)) / den, -0.5, 0.5) : 0;
      const df = freqs[1] - freqs[0];
      peaks.push({ f: freqs[i] + d * df, db: y1, prom: hi - lo });
    }
  }
  const best = (lo, hi, minProm) => {
    let b = null;
    for (const p of peaks) {
      if (p.f >= lo && p.f <= hi && p.prom >= minProm && (!b || p.db > b.db)) b = p;
    }
    return b;
  };
  let p1 = best(180, 1150, 1.2);
  let p2 = best(Math.max(650, p1 ? p1.f + 150 : 650), 3300, 1.2);
  let p3 = best(Math.max(1400, p2 ? p2.f + 180 : 1400), 4400, 1.0);
  if (!p1 || !p2 || !p3) {
    const bandMax = (lo, hi) => {
      let bi = -1, bv = -Infinity;
      for (let i = 0; i < n; i++) {
        if (freqs[i] >= lo && freqs[i] <= hi && env[i] > bv) { bv = env[i]; bi = i; }
      }
      return bi >= 0 ? { f: freqs[bi], db: bv } : null;
    };
    if (!p1) p1 = bandMax(180, 1150);
    if (!p1) return null;
    if (!p2) p2 = bandMax(Math.max(650, p1.f + 150), 3300);
    if (!p2) return null;
    if (!p3) p3 = bandMax(Math.max(1400, p2.f + 180), 4400);
    if (!p3) return null;
  }
  return [p1.f, p2.f, p3.f];
}

/* ---------------- YIN pitch detection ---------------- */
function yinFrame(x, off, W, sr, fmin, fmax) {
  const tauMin = Math.max(2, Math.floor(sr / fmax));
  const tauMax = Math.min(W - 6, Math.ceil(sr / fmin));
  const d = new Float64Array(tauMax + 2);
  for (let tau = 1; tau <= tauMax + 1; tau++) {
    let s = 0;
    const n = Math.min(W - tau, x.length - off - tau);
    for (let j = 0; j < n; j++) {
      const df = x[off + j] - x[off + j + tau];
      s += df * df;
    }
    d[tau] = s;
  }
  const cm = new Float64Array(tauMax + 2);
  cm[0] = 1;
  let running = 0;
  for (let tau = 1; tau <= tauMax + 1; tau++) {
    running += d[tau];
    cm[tau] = running > 1e-12 ? (d[tau] * tau) / running : 1;
  }
  let best = -1;
  for (let tau = tauMin; tau <= tauMax; tau++) {
    if (cm[tau] < 0.14) {
      while (tau + 1 <= tauMax && cm[tau + 1] < cm[tau]) tau++;
      best = tau;
      break;
    }
  }
  if (best < 0) {
    let m = Infinity;
    for (let tau = tauMin; tau <= tauMax; tau++) {
      if (cm[tau] < m) { m = cm[tau]; best = tau; }
    }
  }
  if (best < tauMin) return { f0: 0, clarity: 0 };
  const y0 = cm[best - 1], y1 = cm[best], y2 = cm[best + 1];
  const den = y0 - 2 * y1 + y2;
  const shift = Math.abs(den) > 1e-9 ? clamp((0.5 * (y0 - y2)) / den, -0.6, 0.6) : 0;
  const tau = best + shift;
  return { f0: sr / tau, clarity: clamp(1 - y1, 0, 1) };
}

/* pitch for one frame: YIN, then a narrow re-run around the candidate
   to keep high sung notes from folding to a neighbour harmonic */
function trackPitch(x, off, W, sr, fmin, fmax) {
  const y = yinFrame(x, off, W, sr, fmin, fmax);
  if (!(y.clarity > 0.45) || !(y.f0 > 0)) return { f0: 0, clarity: 0 };
  let f0 = y.f0, conf = y.clarity;
  if (f0 > 320) {
    const lo = Math.max(140, f0 / 1.5);
    const hi = Math.min(1400, f0 * 1.5);
    const y2 = yinFrame(x, off, W, sr, lo, hi);
    if (y2.clarity > conf * 0.82 && Math.abs(1200 * Math.log2(y2.f0 / f0)) < 90) {
      f0 = y2.f0;
      conf = Math.max(conf, y2.clarity);
    }
  }
  return { f0, clarity: conf };
}

/* v6.3 — 서브하모닉(한 옥타브 아래) 보정.
   YIN이 실제 음의 절반을 기본주파수로 잡는 경우(A3 220Hz → A2 110Hz)에만 작게 개입한다.
   배음 여섯 개를 재어 홀수배(1f·3f·5f)가 짝수배(2f·4f·6f)보다 크게 약하면 —
   소리는 2f가 기본인데 110Hz 쪽에 아주 약간의 에너지가 있어 주기가 두 배로 잡힌 것이다. */
function octaveDownVerdict(h) {
  if (!h || h.length < 4 || h[0] == null || h[1] == null || h[2] == null || h[3] == null) return { fixed: false, od: 0, odd: null, even: null };
  const h5 = h[4] == null ? -160 : h[4], h6 = h[5] == null ? -160 : h[5];
  const odd = Math.max(h[0], h[2], h5);
  const even = Math.max(h[1], h[3], h6);
  const od = even - odd;
  const fixed = od >= 15 && h[1] > -110 && (h[0] - h[1]) <= -12 && (h[2] - h[3]) <= -12;
  return { fixed, od, odd, even };
}

function octaveDownGuard(f0, spec, binHz) {
  if (!(f0 > 0) || f0 < 60 || f0 > 210 || !spec || !(binHz > 0)) return { f0, fixed: false, od: 0, h: null };
  const n = spec.length;
  const at = (f) => {
    if (!(f > 0) || f > (n - 2) * binHz) return null;
    const lo = Math.max(1, Math.floor(f / binHz) - 1);
    const hi = Math.min(n - 1, Math.ceil(f / binHz) + 1);
    let mx = -160;
    for (let b = lo; b <= hi; b++) if (spec[b] > mx) mx = spec[b];
    return mx;
  };
  const h = [];
  for (let k = 1; k <= 6; k++) h.push(at(f0 * k));
  const v = octaveDownVerdict(h);
  return { f0: v.fixed ? f0 * 2 : f0, fixed: v.fixed, od: v.od, h };
}

/* H1-H2: level difference (dB) between the first two harmonics of a voiced frame */
function h1h2FromSpectrum(spec, col, bins, binHz, f0) {
  if (!(f0 > 0) || col < 0) return null;
  if (f0 * 2 > (bins - 2) * binHz) return null;
  const peak = (f) => {
    const b0 = Math.max(1, Math.round(f / binHz));
    let mx = -200;
    for (let b = b0 - 1; b <= b0 + 1; b++) {
      if (b < 1 || b >= bins) continue;
      const v = spec[col * bins + b];
      if (v > mx) mx = v;
    }
    return mx;
  };
  const a1 = peak(f0), a2 = peak(f0 * 2);
  if (a1 < -180 || a2 < -180) return null;
  return clamp(a1 - a2, -30, 40);
}

/* ---------------- vibrato / stability ---------------- */
function vibratoStats(frames, fps) {
  const runs = [];
  let cur = [];
  for (const fr of frames) {
    if (fr.f0 > 0 && fr.conf > 0.45) cur.push(fr);
    else { if (cur.length) runs.push(cur); cur = []; }
  }
  if (cur.length) runs.push(cur);
  if (!runs.length) return null;
  runs.sort((a, b) => b.length - a.length);
  const run = runs[0];
  if (run.length < Math.max(10, fps * 0.35)) return null;
  const mid = median(run.map((f) => f.f0));
  const cents = run.map((f) => 1200 * Math.log2(f.f0 / mid));
  const n = cents.length;
  let S0 = n, S1 = 0, S2 = 0, S3 = 0, S4 = 0, T0 = 0, T1 = 0, T2 = 0;
  for (let i = 0; i < n; i++) {
    const t = i / fps, t2 = t * t;
    S1 += t; S2 += t2; S3 += t2 * t; S4 += t2 * t2;
    T0 += cents[i]; T1 += cents[i] * t; T2 += cents[i] * t2;
  }
  const det3 = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const A = [[S0, S1, S2], [S1, S2, S3], [S2, S3, S4]];
  const D = det3(A) || 1e-9;
  const abc = [T0, T1, T2].map((rhs, k) => {
    const M = A.map((row, r) => row.map((v, c) => (c === k ? rhs : v)));
    return det3(M) / D;
  });
  const det = new Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / fps;
    det[i] = cents[i] - (abc[0] + abc[1] * t + abc[2] * t * t);
  }
  const sorted = det.slice().sort((a, b) => a - b);
  const p2 = sorted[Math.floor(sorted.length * 0.02)];
  const p98 = sorted[Math.floor(sorted.length * 0.98)];
  const depth = (p98 - p2) / 2;
  let zc = 0;
  for (let i = 1; i < det.length; i++) if ((det[i - 1] < 0) !== (det[i] < 0)) zc++;
  const dur = run.length / fps;
  const rate = dur > 0 ? zc / (2 * dur) : 0;
  const rough = det.map((v, i) => {
    const a = det[Math.max(0, i - 1)], b = det[Math.min(det.length - 1, i + 1)];
    return v - (a + b) / 2;
  });
  const mad = median(rough.map((v) => Math.abs(v))) * 1.4826;
  return { rate, depth, dur, rough: mad, medianF0: mid };
}

/* vibrato for irregularly sampled live frames: detrend a one-second moving
   average, then scan 2.5-9.5 Hz with a least-squares sine fit. This does not
   alias the way a fixed-interval zero-crossing count does at ~20 fps. */
function vibratoScan(frames) {
  const n = frames.length;
  if (n < 16) return null;
  const mid = median(frames.map((f) => f.f0));
  if (!(mid > 0)) return null;
  const t0 = frames[0].t;
  const span = frames[n - 1].t - t0;
  if (!(span > 1)) return null;
  const y = frames.map((f) => 1200 * Math.log2(f.f0 / mid));
  const dt = span / (n - 1);
  const w = Math.max(2, Math.round(1 / Math.max(dt, 0.005)));
  const y2 = new Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0, c = 0;
    const lo = Math.max(0, i - Math.floor(w / 2));
    const hi = Math.min(n - 1, i + Math.floor(w / 2));
    for (let k = lo; k <= hi; k++) { sum += y[k]; c++; }
    y2[i] = y[i] - (c ? sum / c : 0);
  }
  let bestF = 0, bestD = 0, bestA = 0, bestB = 0;
  for (let f = 2.5; f <= 9.5001; f += 0.1) {
    let a = 0, b = 0;
    for (let i = 0; i < n; i++) {
      const ph = TAU * f * (frames[i].t - t0);
      a += y2[i] * Math.cos(ph);
      b += y2[i] * Math.sin(ph);
    }
    a = (2 * a) / n; b = (2 * b) / n;
    const d = Math.hypot(a, b);
    if (d > bestD) { bestD = d; bestF = f; bestA = a; bestB = b; }
  }
  const rough = median(y2.map((v) => Math.abs(v))) * 1.4826;
  return { rate: bestF, depth: bestD, dur: span, rough, medianF0: mid, a: bestA, b: bestB };
}

/* ============================================================
   v5.0 — 정밀 음향 지표 (전부 단일 마이크 음향 추정치)
   ────────────────────────────────────────────────────────────
   여기서 나오는 비음·접촉률(CQ)·경구개/연구개·성악/보컬·고음
   초점·CT/TA는 스펙트럼과 H1−H2, 포먼트 대역폭에서 계산한
   '추정'입니다. EGG(전기성문파형), 후두경, MRI 실측이 아닙니다.
   UI에서도 항상 '음향 추정'으로 표시합니다.
   ============================================================ */
const V5_VERSION = '6.2.0';

/* 대역 평균 파워(dB) — 스펙트럼은 dB라서 파워로 되돌려 평균한다 */
function specBandDb(spec, binHz, lo, hi, n) {
  const N = n || spec.length;
  const b0 = Math.max(1, Math.ceil(lo / binHz));
  const b1 = Math.min(N - 2, Math.floor(hi / binHz));
  if (b1 < b0) return -120;
  let p = 0;
  for (let b = b0; b <= b1; b++) p += Math.pow(10, spec[b] / 10);
  return 10 * Math.log10(p / (b1 - b0 + 1) + 1e-12);
}

/* 포물선 보간(parabolic interpolation)으로 배음 피크의 주파수·레벨을 정밀하게 */
function specPeakAt(spec, binHz, f, n) {
  const N = n || spec.length;
  const b = clamp(Math.round(f / binHz), 1, N - 3);
  let best = b, mx = -200;
  for (let k = Math.max(1, b - 2); k <= Math.min(N - 2, b + 2); k++) {
    if (spec[k] > mx) { mx = spec[k]; best = k; }
  }
  const y0 = spec[best - 1], y1 = spec[best], y2 = spec[best + 1];
  const den = y0 - 2 * y1 + y2;
  const d = Math.abs(den) > 1e-9 ? clamp((0.5 * (y0 - y2)) / den, -0.5, 0.5) : 0;
  return { f: (best + d) * binHz, db: y1 - 0.25 * (y0 - y2) * d };
}

/* LPC 포락선에서 F1 −6dB 대역폭 (Hz) — 넓으면 비강 결합·기식성 */
function envBwAt(env, f1) {
  if (!env || !(f1 > 0)) return null;
  let i0 = 0, best = -1e9;
  for (let i = 0; i < ENV_N; i++) {
    if (ENV_FREQS[i] < f1 - 160 || ENV_FREQS[i] > f1 + 260) continue;
    if (env[i] > best) { best = env[i]; i0 = i; }
  }
  if (best < -1e8) return null;
  const th = best - 6;
  let lo = i0, hi = i0;
  while (lo > 0 && env[lo] > th) lo--;
  while (hi < ENV_N - 1 && env[hi] > th) hi++;
  return ENV_FREQS[hi] - ENV_FREQS[lo];
}

/* 한 모음의 기대 포락선 통계 — 비음은 '그 모음에서 기대되는 값'보다 얼마나
   저역이 올라오고 900Hz 딥이 깊어졌는지로 본다. */
const V5_ENV_CACHE = {};
function v5VowelEnv(key, scale) {
  const kk = (key || 'a') + '@' + Math.round((scale || 1) * 100);
  if (V5_ENV_CACHE[kk]) return V5_ENV_CACHE[kk];
  const out = new Float32Array(ENV_N);
  const v = TGT[key] || VOWELS[key] || VOWELS.a;
  formantEnvelopeDB(v.f, scale || 1, out);
  const eMax = (lo, hi) => {
    let m = -1e9;
    for (let i = 0; i < ENV_N; i++) { const f = ENV_FREQS[i]; if (f >= lo && f <= hi && out[i] > m) m = out[i]; }
    return m;
  };
  const eMin = (lo, hi) => {
    let m = 1e9;
    for (let i = 0; i < ENV_N; i++) { const f = ENV_FREQS[i]; if (f >= lo && f <= hi && out[i] < m) m = out[i]; }
    return m;
  };
  const st = {
    low: eMax(240, 460) - eMax(520, 780),
    dip: Math.max(eMax(700, 840), eMax(1180, 1400)) - eMin(880, 1120),
  };
  V5_ENV_CACHE[kk] = st;
  return st;
}

/* 한 프레임의 v5 원자료. o = {spec, binHz, n, f0, f1, f2, f3, env, h1h2, bright, ring, add, stretch} */
function v5Measure(o) {
  const spec = o.spec, binHz = o.binHz, n = o.n || spec.length;
  const f0 = o.f0 || 0, f1 = o.f1 || 0, f2 = o.f2 || 0;
  const band = (lo, hi) => specBandDb(spec, binHz, lo, hi, n);

  /* H1−H2: 포물선 보간 피크로 다시 잰다 */
  let h = o.h1h2 == null ? null : o.h1h2;
  if (f0 > 0) {
    const p1 = specPeakAt(spec, binHz, f0, n);
    const p2 = f0 * 2 < n * binHz * 0.92 ? specPeakAt(spec, binHz, f0 * 2, n) : null;
    if (p2 && p1.db > -170 && p2.db > -170) h = clamp(p1.db - p2.db, -30, 40);
  }

  const b250 = band(250, 450);
  const b500 = band(500, 800);
  const b400 = band(400, 800);
  const b800 = band(800, 1200);
  const dCore = band(880, 1120);
  const dSide = (band(700, 830) + band(1200, 1350)) / 2;
  const notch = dSide - dCore;
  const b1000 = band(700, 1500);
  const b1500 = band(1500, 3500);
  const b2500 = band(2500, 3500);
  const b3000 = band(3000, 4000);
  const bHi = band(2000, 4000);
  const bMid = band(500, 2000);
  const f1b = f1 > 0 ? band(f1 * 0.86, f1 * 1.18) : b500;
  const mid2 = band(Math.max(520, f1 * 1.08), Math.max(900, f1 * 1.5));
  const extraLow = b250 - Math.max(mid2, f1b - 4);
  const bw = envBwAt(o.env, f1);
  const bwN = bw == null ? 0 : clamp((bw - 150) / 110, -0.4, 1.2);

  /* ① 비음 % — LPC 포락선의 250–450 저역 비강 공명 + 880–1120 반공명 딥 + F1 대역폭.
     배음 간격에 흔들리지 않도록 원 스펙트럼 대신 포락선을 쓴다. */
  const env = o.env;
  let envLow = 0, dipDepth = 0;
  if (env) {
    const eMax = (lo, hi) => {
      let m = -1e9;
      for (let i = 0; i < ENV_N; i++) { const f = ENV_FREQS[i]; if (f >= lo && f <= hi && env[i] > m) m = env[i]; }
      return m;
    };
    const eMin = (lo, hi) => {
      let m = 1e9;
      for (let i = 0; i < ENV_N; i++) { const f = ENV_FREQS[i]; if (f >= lo && f <= hi && env[i] < m) m = env[i]; }
      return m;
    };
    envLow = eMax(240, 460) - eMax(520, 780);
    dipDepth = Math.max(eMax(700, 840), eMax(1180, 1400)) - eMin(880, 1120);
  }
  const exp = o.vkey ? v5VowelEnv(o.vkey, o.scale || 1) : null;
  const lowEx = envLow - (exp ? exp.low : envLow);
  const dipEx = dipDepth - (exp ? exp.dip : dipDepth);
  const lowW = f1 > 0 && f1 < 560 ? 0.15 : 1;
  const lowTerm = Math.max(0, lowEx + 2) * lowW;
  const dipTerm = Math.max(0, dipEx - 1.5) * (f2 > 1500 ? 1 : 0.5);
  let nasal = 12 + 9 * lowTerm + 5 * dipTerm + 8 * Math.max(0, bwN - 0.35);
  /* F1이 f0에 붙는 고음·저음 구간과 저역이 거의 없는 프레임은 비음 판단이 불안정 */
  if (f0 > 0 && f1 > 0 && f1 / f0 < 1.5) nasal = Math.min(nasal, 45);
  if (b500 < -78) nasal = Math.min(nasal, 45);
  nasal = Math.round(clamp(nasal, 0, 100));

  /* ② 접촉률(CQ 추정) — H1−H2 + 밝기 + 고주파 배음 기울기 */
  const hb = h == null ? 2 : h;
  const bright = o.bright == null ? -20 : o.bright;
  const decayN = clamp((b3000 - b1500 + 6) / 10, -1, 1);
  let cq = 52 - 2.05 * hb + 0.5 * (bright + 20) + 3.0 * decayN;
  cq = Math.round(clamp(cq, 2, 98));

  /* ⑥ 경구개 : 연구개 — 1.5–3.5k 전방 밝기 vs 400–800 둥근 저역.
     모음 스펙트럼의 자연 기울기(-24dB 부근)를 50%로 두고 비음은 전방을 깎는다. */
  let palatal = 50 + 2.4 * (b1500 - b500 + 24) - 0.2 * nasal;
  /* F1 추적이 f0에 붙거나 저역이 거의 없는 프레임은 앞/뒤 판단을 중립으로 */
  if (b500 < -75 || (f0 > 0 && f1 > 0 && f1 / f0 < 1.4)) palatal = clamp(palatal, 30, 65);
  palatal = Math.round(clamp(palatal, 4, 96));

  /* ⑤ 고음 초점 — 2–4kHz 에너지 밀도 (안정성은 프레임 배열에서 더한다) */
  const hiRatio = bHi - bMid;
  const focusRaw = Math.round(clamp(50 + 2.5 * (hiRatio + 22), 0, 100));

  /* ⑨ 업피치(CT) / 다운피치(TA) — 음역 내 위치(신전) + 밝기 */
  const st = clamp(o.stretch == null ? 0.3 : o.stretch, 0, 1);
  const ct = Math.round(clamp(10 + 82 * st + 6 * clamp((bright + 18) / 12, -1, 1), 4, 96));
  const ta = 100 - ct;
  const contact = Math.round(clamp(0.58 * cq + 44 * clamp(o.add == null ? 0.5 : o.add, 0, 1), 0, 100));

  /* ⑧ 성악 vs 보컬(벨팅) 성분 */
  const sf = b2500 - b1000;       /* 가수 포먼트 대역 vs 0.7–1.5k */
  const dark = b400 - b1000;      /* 낮은 후두·어두운 모음 깊이 */
  const tw = b3000 - b1000;       /* 3–4k 트웽·명료도 */
  const f1r = f1 > 0 && f0 > 0 ? f1 / f0 : 3.2;
  const coverN = clamp((4.2 - f1r) / 1.4, 0, 1);

  return {
    nasal, cq, h, palatal, focusRaw, ct, ta, contact,
    sf, dark, tw, hiRatio, f1r, coverN, bw, lowc: b400 - bMid, nLow: envLow, nDip: dipDepth,
    b: { b250, b500, b800, b1500, b2500, b3000 },
  };
}

/* ⑧ 성악 : 보컬(실용) 판별 — 공명 성분과 비브라토 성격을 함께 본다 */
function v5StyleSplit(v, vib) {
  if (!v) return null;
  const sfN = clamp((v.sf + 22) / 14, 0, 1);
  const darkN = clamp((v.dark + 8) / 12, 0, 1);
  const twN = clamp((v.tw + 20) / 12, 0, 1);
  const coverN = clamp(isFinite(v.coverN) ? v.coverN : 0.5, 0, 1);
  const vv = vib && vib.depth >= 18 && vib.depth < 300 && vib.rate >= 4.2 && vib.rate <= 7.2;
  const vibN = vv ? clamp((vib.reg == null ? 70 : vib.reg) / 100, 0.2, 1) : 0.08;
  const cls = 0.34 * sfN + 0.20 * darkN + 0.24 * coverN + 0.22 * vibN;
  const blt = 0.40 * twN + 0.26 * (1 - coverN) + 0.14 * (1 - darkN) + 0.20 * (1 - vibN);
  const sum = cls + blt + 1e-6;
  return {
    classical: Math.round((100 * cls) / sum), vocal: Math.round((100 * blt) / sum),
    sfN, darkN, twN, coverN, vibN,
  };
}

/* ⑤ 고음 초점 % — 2–4k 밀도 + F1/F2 안정성 */
function v5Focus(recent, f0, v) {
  if (!v) return null;
  const lo = voiceType().sex === '여성' ? 294 : 196;
  const active = f0 >= lo;
  const fr = (recent || []).filter((f) => f.voiced && f.f1 > 0 && f.f2 > 0);
  let stab = 0.6;
  if (fr.length >= 4) {
    const m1 = median(fr.map((f) => f.f1)) || 1;
    const m2 = median(fr.map((f) => f.f2)) || 1;
    const s1 = std(fr.map((f) => f.f1)) / m1;
    const s2 = std(fr.map((f) => f.f2)) / m2;
    stab = clamp(1 - (s1 + s2) / 0.11, 0, 1);
  }
  const score = Math.round(clamp(0.72 * v.focusRaw + 28 * stab, 0, 100));
  const label = score < 42 ? '퍼짐 (에너지 분산)' : score < 58 ? '뒤로 넘어가 먹먹함' : '앞쪽 마스크·경구개 초점';
  return { score, label, active, stab, lowNote: Math.round(lo) };
}

/* ⑩ 호흡 깊이 % — 음량·음정 안정 + 저역 충실도 + 카메라 자세 고요함 */
function v5Depth(recent, camStill) {
  const v = (recent || []).filter((f) => f.voiced && f.level > 0.002 && f.f0 > 0);
  if (v.length < 6) return null;
  const levels = v.map((f) => f.level);
  const mean = levels.reduce((s, x) => s + x, 0) / levels.length;
  const cv = mean > 0 ? std(levels) / mean : 0;
  const f0s = v.map((f) => f.f0);
  const cents = f0s.map((f, i) => {
    const a = f0s[Math.max(0, i - 1)], b = f0s[Math.min(f0s.length - 1, i + 1)];
    return 1200 * Math.log2(f / ((a + b) / 2 || f));
  });
  const jit = median(cents.map((c) => Math.abs(c - median(cents))));
  const lows = v.filter((f) => f.lowc != null).map((f) => f.lowc);
  const lowc = lows.length ? median(lows) : -4;
  const chestN = clamp((lowc + 12) / 12, 0, 1);
  /* F1 하강 깊이: 그 모음의 기대 F1보다 낮게 자리 잡으면 후두가 내려간 신호 */
  const last = v[v.length - 1];
  const f1s = v.filter((f) => f.f1 > 0).map((f) => f.f1);
  const f1m = f1s.length ? median(f1s) : 0;
  const vv = last && last.vkey ? (TGT[last.vkey] || VOWELS[last.vkey] || VOWELS.a) : null;
  const f1t = vv ? vv.f[0] : 0;
  const dropN = f1t > 0 && f1m > 0 ? clamp((f1t - f1m) / f1t / 0.12, 0, 1) : 0.5;
  const steady = clamp(1 - (cv - 0.06) / 0.26, 0, 1);
  const pitch = clamp(1 - (jit - 4) / 26, 0, 1);
  const cam = camStill == null ? 0.7 : camStill;
  const score = Math.round(clamp(100 * (0.30 * steady + 0.22 * pitch + 0.16 * chestN + 0.14 * dropN + 0.18 * cam), 0, 100));
  const label = score < 40 ? '얕은 흉식·목 위주' : score < 60 ? '보통 깊이' : '깊은 하복부·아포지오 지지';
  return { score, label, cv, jit, lowc, cam, f1drop: dropN };
}

/* ④ 호흡 누출 원인 — 네 가지 신호 조합 중 가장 강한 것 */
function v5Leak(recent, cur, tenScore, ring, depthScore) {
  const v = (recent || []).filter((f) => f.voiced && f.f0 > 0 && f.cq != null);
  if (v.length < 8 || !cur) return null;
  const cqs = v.map((f) => f.cq);
  const cq = median(cqs);
  const cqSd = std(cqs);
  const nas = median(v.filter((f) => f.nasal != null).map((f) => f.nasal));
  const hnr = median(v.map((f) => hnrFromClarity(f.conf)));
  const levels = v.map((f) => f.level).filter((x) => x > 0);
  const mean = levels.reduce((s, x) => s + x, 0) / Math.max(1, levels.length);
  const lmed = median(levels);
  const cv = lmed > 0 ? (1.4826 * median(levels.map((x) => Math.abs(x - lmed)))) / lmed : 0;
  const sortedL = levels.slice().sort((a, b) => a - b);
  const p10 = sortedL[Math.floor(sortedL.length * 0.1)] || 0;
  const p90 = sortedL[Math.floor(sortedL.length * 0.9)] || 0;
  const drop = p90 > 0 ? (p90 - p10) / p90 : 0;
  const ten = tenScore == null ? 0 : tenScore;
  const rg = ring == null ? -20 : ring;
  const lowc = isFinite(cur.lowc) ? cur.lowc : -4;
  const cands = [];
  cands.push({
    key: 'breathy',
    score: cq < 44 || hnr < 14 ? (44 - cq) * 2.0 + (15 - hnr) * 2.0 + Math.max(0, 38 - cq) * 0.7 : -20,
    label: '성대 내전 부족 (기식성 누출)',
    msg: '성대가 덜 닫혀 바람이 먼저 새요 · 공기를 조금 줄이고, 숨을 참지 말고 성대 접촉을 살짝 더해 [아]를 짧게 다시',
  });
  cands.push({
    key: 'appoggio',
    score: (Math.max(0, cv - 0.18) * 260 + Math.max(0, drop - 0.32) * 120) * (depthScore != null && depthScore >= 55 ? 0.25 : 1),
    label: '아포지오·지지 풀림',
    msg: '횡격막 버팀이 풀려 호흡이 한꺼번에 빠져요 · 갈비를 옆으로 연 채 “스”로 5초 천천히 내보내고 그 압력으로 프레이즈를 시작',
  });
  cands.push({
    key: 'nasal',
    score: nas > 45 ? (nas - 44) * 2.4 + Math.max(0, -22 - rg) * 2.0 : -20,
    label: '과비음 (연구개 하강) 누출',
    msg: '연구개가 내려앉아 코로 숨이 새고 있어요 · “응—응”으로 연구개를 올린 감각을 잡고 [아]에서 코를 가볍게 막아 소리가 코로 안 가게 확인',
  });
  cands.push({
    key: 'pressed',
    score: cq > 66 ? (ten - 70) * 1.7 + Math.max(0, cqSd - 9) * 2.0 + Math.max(0, cq - 78) * 1.2 : -20,
    label: '성대 과긴장 후 반동 누출',
    msg: '목 힘으로 누르다 숨이 터져 나와요 · 턱·설골을 놓고 “흐—으”로 성문을 가볍게 연 뒤, 목에 힘을 빼고 하복부 탄성만으로 한 음',
  });
  cands.sort((a, b) => b.score - a.score);
  const top = cands[0];
  if (!top || top.score < 10) {
    return { key: 'none', label: '뚜렷한 누출 없음', msg: '호흡 누출 신호가 두드러지지 않아요 · 지금의 성문 접촉과 지지를 유지', score: 0, cq, hnr, nas };
  }
  return { ...top, hnr, nas, cq, cqSd, cv, drop };
}

/* ⑤ 비브라토 규칙성·파형 — vibratoScan 결과에 규칙성과 스파크라인 파형을 더한다 */
function v5Vibrato(framesIn) {
  const frames = (framesIn || []).filter((f) => f.f0 > 0 && f.conf > 0.4);
  if (frames.length < 16) return null;
  const v = vibratoScan(frames);
  if (!v || !(v.rate > 0) || !(v.depth >= 0)) return null;
  const n = frames.length;
  const t0 = frames[0].t;
  const mid = v.medianF0;
  if (!(mid > 0)) return null;
  const y = frames.map((f) => 1200 * Math.log2(f.f0 / mid));
  const span = frames[n - 1].t - t0;
  const dt = span / Math.max(1, n - 1);
  const w = Math.max(2, Math.round(1 / Math.max(dt, 0.005)));
  const y2 = new Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0, c = 0;
    const lo = Math.max(0, i - (w >> 1)), hi = Math.min(n - 1, i + (w >> 1));
    for (let k = lo; k <= hi; k++) { sum += y[k]; c++; }
    y2[i] = y[i] - (c ? sum / c : 0);
  }
  let res = 0, var2 = 0;
  for (let i = 0; i < n; i++) {
    const ph = TAU * v.rate * (frames[i].t - t0);
    const fit = v.a * Math.cos(ph) + v.b * Math.sin(ph);
    const d = y2[i] - fit;
    res += d * d;
    var2 += y2[i] * y2[i];
  }
  const reg = Math.round(clamp(100 * (1 - res / Math.max(1e-6, var2)), 0, 100));
  const wave = [];
  const step = Math.max(1, Math.floor(n / 48));
  for (let i = 0; i < n; i += step) wave.push({ t: frames[i].t, c: y2[i] });
  let status;
  if (v.depth < 10) status = '직선음 (비브라토 거의 없음)';
  else if (v.rate < 4.5) status = '느린 워블 (<4.5Hz)';
  else if (v.rate > 7.1) status = '트레몰로·염소 떨림 (>7Hz)';
  else if (v.depth > 110) status = '폭 과도 (넓은 워블)';
  else if (v.depth < 22) status = '폭 좁음 (얕은 비브라토)';
  else status = '적정 성악 비브라토 (4.5–7Hz · ±35–65¢)';
  return { rate: v.rate, depth: v.depth, reg, wave, status, rough: v.rough, medianF0: mid };
}

/* ③ 첫소리 어택 분류 — 무성→유성 전환 뒤 80–180ms */
function v5OnsetClass(frames) {
  if (!frames || frames.length < 2) return null;
  const cqs = frames.map((f) => f.cq).filter((x) => x != null);
  const lvs = frames.map((f) => f.level).filter((x) => x > 0);
  if (!lvs.length) return null;
  const peak = Math.max.apply(null, lvs);
  const first = lvs[0];
  const firstCq = cqs.length ? cqs[0] : null;
  const maxCq = cqs.length ? Math.max.apply(null, cqs) : null;
  const hnr = hnrFromClarity(frames[0].conf || 0.5);
  const t0 = frames[0].t;
  let rise = 140;
  for (const f of frames) {
    if (f.level >= peak * 0.8) { rise = (f.t - t0) * 1000; break; }
  }
  let key, label, msg, tone;
  if (maxCq != null && maxCq >= 76 && rise <= 70 && peak > first * 1.15) {
    key = 'hard'; label = '경성 어택 (성문 파열·과긴장)'; tone = 'warn';
    msg = '첫 음을 목으로 때리듯 시작했어요 · 들이쉰 뒤 성문을 살짝 닫아 두고 “숨을 얹듯” 부드럽게 시작해 보세요';
  } else if ((firstCq != null && firstCq < 38) || hnr < 12 || rise > 115) {
    key = 'breathy'; label = '기식성 어택 (바람 먼저 셈)'; tone = 'soft';
    msg = '소리보다 바람이 먼저 나왔어요 · 프레이즈 직전에 숨을 참지 말고, 성대 접촉을 살짝 만든 뒤 “아”를 얹어 보세요';
  } else {
    key = 'balanced'; label = '균형 어택 (동시 개시)'; tone = 'good';
    msg = '숨과 소리가 함께 시작됐어요 · 이 시작 감각을 기억해 두세요';
  }
  return { key, label, msg, tone, rise, firstCq, maxCq, hnr };
}

/* ④ 자음·무성 구간 뒤 공명·접촉 복귀 시간 (ms) */
function v5Recovery(frames, iGap, gapEnd) {
  const pre = frames.slice(Math.max(0, iGap - 5), iGap).filter((f) => f.cq != null);
  if (pre.length < 2) return null;
  const preCq = median(pre.map((f) => f.cq));
  const prePal = median(pre.filter((f) => f.palatal != null).map((f) => f.palatal));
  const post = frames.slice(gapEnd, gapEnd + 16).filter((f) => f.cq != null);
  if (post.length < 2) return null;
  const t0 = post[0].t;
  let rec = 600;
  for (let k = 0; k < post.length - 1; k++) {
    const a = post[k], b = post[k + 1];
    const okCq = Math.abs(a.cq - preCq) <= 10 && Math.abs(b.cq - preCq) <= 10;
    const okPal = prePal == null || (a.palatal != null && b.palatal != null && Math.abs(a.palatal - prePal) <= 12 && Math.abs(b.palatal - prePal) <= 12);
    if (okCq && okPal) { rec = Math.round((a.t - t0) * 1000); break; }
  }
  return { ms: rec, preCq, prePal };
}

/* ---------------- spectrogram / analysis ---------------- */
const ANALYSIS_SR = 16000;
const MAX_DUR = 30;

async function analyzeBuffer(samples, sr, onProgress) {
  const durFull = samples.length / sr;
  const dur = Math.min(MAX_DUR, durFull);
  const nKeep = Math.min(samples.length, Math.floor(dur * sr));
  const mono = samples.subarray(0, nKeep);
  const ds = resample(mono, sr, ANALYSIS_SR);
  const asr = ANALYSIS_SR;
  const W = 512, HOP = 160, BINS = W / 2 + 1;
  const nCols = Math.max(1, Math.floor((ds.length - W) / HOP) + 1);
  const win = hamming(W);
  const spec = new Float32Array(nCols * BINS);
  const re = new Float64Array(W), im = new Float64Array(W);
  const loDb = new Float32Array(nCols), hiDb = new Float32Array(nCols), ringDb = new Float32Array(nCols);
  const wavePeaks = [];
  let maxDb = -200;

  const binHz = asr / W;
  const b1000 = Math.round(1000 / binHz);
  const b500 = Math.round(500 / binHz);
  const b1500 = Math.round(1500 / binHz);
  const b2000 = Math.round(2000 / binHz);
  const b2500 = Math.round(2500 / binHz);
  const b3500 = Math.round(3500 / binHz);
  const b4000 = Math.round(4000 / binHz);

  for (let c = 0; c < nCols; c++) {
    const off = c * HOP;
    for (let i = 0; i < W; i++) { re[i] = (ds[off + i] || 0) * win[i]; im[i] = 0; }
    fft(re, im);
    let lo = 0, hi = 0, ringHi = 0, ringLo = 0;
    for (let b = 0; b < BINS; b++) {
      const mag = Math.hypot(re[b], im[b]);
      const db = 20 * Math.log10(mag / (W * 0.25) + 1e-9);
      spec[c * BINS + b] = db;
      if (b <= b1000) lo += mag * mag;
      if (b >= b2000 && b <= b4000) hi += mag * mag;
      if (b >= b2500 && b <= b3500) ringHi += mag * mag;
      if (b >= b500 && b <= b1500) ringLo += mag * mag;
    }
    loDb[c] = 10 * Math.log10(lo + 1e-12);
    hiDb[c] = 10 * Math.log10(hi + 1e-12);
    ringDb[c] = 10 * Math.log10((ringHi + 1e-12) / (ringLo + 1e-12));
    if (c > 0 && (c % 2) === 0) {
      let mn = 0, mx = 0;
      for (let i = 0; i < HOP; i++) {
        const s = ds[off - HOP + i] || 0;
        if (s < mn) mn = s; if (s > mx) mx = s;
      }
      wavePeaks.push(mn, mx);
    }
    if ((c & 127) === 0) {
      onProgress && onProgress(0.05 + 0.35 * c / nCols, '스펙트로그램 계산 중');
      await tick();
    }
  }
  for (let i = 0; i < spec.length; i++) if (spec[i] > maxDb) maxDb = spec[i];

  /* pitch + formant frames */
  const hopP = 320;
  const nFrames = Math.max(1, Math.floor((ds.length - 900) / hopP) + 1);
  const frames = new Array(nFrames);
  const pW = 900;
  const freqs = [];
  for (let f = 150; f <= 4600; f += 10) freqs.push(f);
  const env = new Float32Array(freqs.length);
  let prevF = null;
  const preEmph = new Float32Array(ds.length);
  preEmph[0] = ds[0];
  for (let i = 1; i < ds.length; i++) preEmph[i] = ds[i] - 0.97 * ds[i - 1];
  const fW = 256, fWin = hamming(fW);
  const asr8 = 8000;
  const ds8 = resample(ds, asr, asr8);
  const envRaw = new Float32Array(ENV_N);
  const pe8 = new Float32Array(ds8.length);
  pe8[0] = ds8[0];
  for (let i = 1; i < ds8.length; i++) pe8[i] = ds8[i] - 0.97 * ds8[i - 1];
  const cW = 512, cWin = hamming(cW);

  for (let i = 0; i < nFrames; i++) {
    const off = i * hopP;
    const t = (off + pW / 2) / asr;
    const seg = ds.subarray(off, Math.min(ds.length, off + pW));
    const level = rmsOf(seg);

    let f0 = 0, conf = 0;
    if (level > 0.004) {
      const y = trackPitch(ds, off, pW, asr, 60, 1250);
      if (y.clarity > 0.45) { f0 = y.f0; conf = y.clarity; }
    }


    const seg2 = new Float32Array(fW);
    const fOff8 = clamp(Math.round(off / 2) - 32, 0, Math.max(0, pe8.length - fW));
    for (let k = 0; k < fW; k++) seg2[k] = (pe8[fOff8 + k] || 0) * fWin[k];
    const cOff = clamp(off, 0, Math.max(0, preEmph.length - cW));
    const segC = new Float32Array(cW);
    for (let k = 0; k < cW; k++) segC[k] = (preEmph[cOff + k] || 0) * cWin[k];
    let f1 = 0, f2 = 0, f3 = 0, vkey = null, vconf = 0, vscale = 0;
    const a = lpcCoeffs(seg2, 14);
    if (a && level > 0.004 && f0 > 0) {
      lpcEnvelope(a, ENV_FREQS, asr8, envRaw);
      const fit = fitVowelEnvelope(envRaw, voiceType().tract, 1.6);
      if (fit) {
        f1 = fit.f1; f2 = fit.f2; f3 = fit.f3;
        vkey = fit.key; vconf = fit.conf; vscale = fit.scale;
        prevF = { f1, f2, f3 };
      }
    }

    const cIdx = clamp(Math.round((off + pW / 2 - W / 2) / HOP), 0, nCols - 1);
    const bright = hiDb[cIdx] - loDb[cIdx];
    const h1h2 = h1h2FromSpectrum(spec, cIdx, BINS, binHz, f0);
    const ring = ringDb[cIdx];

    frames[i] = { t, f0, conf, level, f1, f2, f3, bright, h1h2, ring, vkey, vconf, vscale };
    if ((i & 31) === 0) {
      onProgress && onProgress(0.4 + 0.55 * i / nFrames, '음높이·포먼트 추적 중');
      await tick();
    }
  }

  /* median smoothing of f0 and formants over time */
  for (let i = 0; i < frames.length; i++) {
    const win3 = [];
    for (let j = i - 1; j <= i + 1; j++) if (j >= 0 && j < frames.length && frames[j].f0 > 0) win3.push(frames[j].f0);
    if (frames[i].f0 > 0 && win3.length >= 2) {
      const m = median(win3);
      if (Math.abs(1200 * Math.log2(m / frames[i].f0)) > 60) frames[i].f0 = m;
    }
  }
  for (const key of ['f1', 'f2', 'f3']) {
    const raw = frames.map((f) => f[key]);
    for (let i = 0; i < frames.length; i++) {
      const win3 = [];
      for (let j = i - 2; j <= i + 2; j++) if (j >= 0 && j < frames.length && raw[j] > 0) win3.push(raw[j]);
      if (win3.length >= 2) frames[i][key] = median(win3);
    }
  }

  const fps = asr / hopP;
  const vib = vibratoStats(frames, fps);
  const voiced = frames.filter((f) => f.f0 > 0 && f.conf > 0.5);
  const f0min = voiced.length ? Math.min(...voiced.map((f) => f.f0)) : 0;
  const f0max = voiced.length ? Math.max(...voiced.map((f) => f.f0)) : 0;
  const f0avg = voiced.length ? voiced.reduce((s, f) => s + f.f0, 0) / voiced.length : 0;
  const formFrames = frames.filter((f) => f.f1 > 150 && f.f2 > f.f1 && f.f3 > f.f2);
  const f1 = formFrames.length ? median(formFrames.map((f) => f.f1)) : 0;
  const f2 = formFrames.length ? median(formFrames.map((f) => f.f2)) : 0;
  const f3 = formFrames.length ? median(formFrames.map((f) => f.f3)) : 0;
  const hVals = frames.filter((f) => f.f0 > 0 && f.h1h2 != null).map((f) => f.h1h2);
  const h1h2 = hVals.length >= 3 ? median(hVals) : null;
  const ringVals = frames.filter((f) => f.f0 > 0 && f.conf > 0.45 && isFinite(f.ring)).map((f) => f.ring);
  const ring = ringVals.length >= 3 ? median(ringVals) : null;
  const fitFrames = frames.filter((f) => f.vkey && f.vconf > 0.25);
  const vscale = fitFrames.length >= 3 ? median(fitFrames.map((f) => f.vscale)) : 0;
  const counts = {};
  for (const f of fitFrames) counts[f.vkey] = (counts[f.vkey] || 0) + 1;
  let vkey = null;
  for (const k in counts) if (!vkey || counts[k] > counts[vkey]) vkey = k;
  const cms = 35000;
  let vtl = 0;
  if (f1 > 0 && f2 > 0 && f3 > 0) {
    vtl = (cms / (4 * f1) + (3 * cms) / (4 * f2) + (5 * cms) / (4 * f3)) / 3;
  }
  let vowel = null;
  if (f1 > 0 && f2 > 0) vowel = nearestVowel(f1, f2);
  if (vowel && vkey) {
    const vv = TGT[vkey] || VOWELS[vkey];
    vowel = { key: vkey, ...vv, dist: 0 };
  }

  const dbAvg = 20 * Math.log10(Math.max(1e-6, rmsOf(mono)));

  onProgress && onProgress(1, '완료');
  return {
    frames, fps, nFrames,
    spec: { data: spec, cols: nCols, bins: BINS, hop: HOP, win: W, sr: asr, maxDb },
    wavePeaks: new Float32Array(wavePeaks),
    waveHop: HOP * 2,
    sr, dur, durFull, trimmed: durFull > MAX_DUR,
    summary: {
      f0min, f0max, f0avg, vib,
      f1, f2, f3,
      vtl,
      vowel,
      db: dbAvg,
      voicedDur: voiced.length / fps,
      nVoiced: voiced.length,
      h1h2,
      ring,
      vowelKey: vkey,
      vowelConf: fitFrames.length ? median(fitFrames.map((f) => f.vconf)) : 0,
      scale: vscale,
    },
  };
}

/* nearest cardinal vowel in (log F1, log F2) space */
function nearestVowel(f1, f2) {
  let best = null, bd = Infinity;
  const TG = TGT || VOWELS;
  for (const key in TG) {
    const v = TG[key];
    const d = Math.pow(Math.log2(f1 / v.f[0]) / 0.32, 2) + Math.pow(Math.log2(f2 / v.f[1]) / 0.36, 2);
    if (d < bd) { bd = d; best = { key, ...v, dist: Math.sqrt(d) }; }
  }
  return best;
}

/* ---------------- formant synthesizer (source–filter) ---------------- */
function formantGain(f, formants) {
  let g = 0;
  for (let i = 0; i < formants.length; i++) {
    const fc = formants[i][0], bw = formants[i][1], amp = formants[i][2];
    const r = f / fc;
    const den = Math.sqrt((1 - r * r) * (1 - r * r) + Math.pow((r * bw) / fc, 2));
    g += amp / Math.max(den, 1e-3);
  }
  return g;
}

function synthesize(sim) {
  const sr = 44100;
  const dur = sim.dur || 2.8;
  const n = Math.floor(dur * sr);
  const out = new Float32Array(n);
  const v = VOWELS[sim.vowel] || VOWELS.a;
  const reg = REGISTERS[sim.register] || REGISTERS.M2;
  const f0 = midiToFreq(sim.midi);

  const formants = [];
  const vs = tractScale();
  for (let i = 0; i < 5; i++) {
    const shift = i === 0 ? reg.shift : reg.shift * 0.55;
    formants.push([v.f[i] * vs * (1 + shift), BWS[i] * (1 + reg.bw), FAMP[i]]);
  }
  if (sim.nasal) {
    formants.push([280, 130, 0.30]);
    formants[0][2] *= 0.72;
  }

  const K = Math.max(1, Math.min(48, Math.floor(7200 / f0)));
  const amps = new Float64Array(K + 1);
  let maxA = 0;
  for (let k = 1; k <= K; k++) {
    const f = f0 * k;
    const src = Math.pow(k, -reg.tilt);
    const a = src * formantGain(f, formants);
    amps[k] = a;
    if (a > maxA) maxA = a;
  }
  if (maxA > 0) for (let k = 1; k <= K; k++) amps[k] /= maxA;

  const vibOn = !!sim.vib;
  const vibRate = sim.vibRate || 5.5;
  const vibDepth = sim.vibDepth == null ? 60 : sim.vibDepth;
  const attack = Math.floor(0.055 * sr);
  const release = Math.floor(0.16 * sr);
  const envAt = (i) => {
    let e = 1;
    if (i < attack) e = 0.5 - 0.5 * Math.cos((Math.PI * i) / attack);
    if (i > n - release) e *= 0.5 - 0.5 * Math.cos((Math.PI * (n - i)) / release);
    return e;
  };

  let phase = 0;
  let noiseLp = 0;
  let peak = 0;
  const ampScale = reg.amp;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let f = f0;
    if (vibOn && vibDepth > 0) {
      const ramp = clamp((t - 0.22) / 0.45, 0, 1);
      f *= Math.pow(2, (vibDepth / 1200) * Math.sin(TAU * vibRate * t) * ramp);
    }
    f *= 1 + 0.0016 * Math.sin(TAU * 3.3 * t) + 0.0011 * Math.sin(TAU * 7.1 * t + 1.2);
    phase += (TAU * f) / sr;
    let s = 0;
    for (let k = 1; k <= K; k++) {
      const a = amps[k];
      if (a < 0.0025) continue;
      s += a * fsin(k * phase);
    }
    const nz = Math.random() * 2 - 1;
    noiseLp += (nz - noiseLp) * 0.55;
    s = s * ampScale + (noiseLp * 0.7 + nz * 0.3) * reg.breath * 6;
    s *= envAt(i);
    out[i] = s;
    const ab = Math.abs(s);
    if (ab > peak) peak = ab;
  }
  const norm = peak > 0 ? 0.88 / peak : 0;
  for (let i = 0; i < n; i++) out[i] *= norm;
  return out;
}

/* 16-bit PCM WAV from a mono float buffer */
function encodeWav(samples, sr, title) {
  const n = samples.length;
  const bytes = 44 + n * 2;
  const buf = new ArrayBuffer(bytes);
  const view = new DataView(buf);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); view.setUint32(4, bytes - 8, true); str(8, 'WAVE');
  str(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  str(36, 'data'); view.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const s = clamp(samples[i], -1, 1);
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  void title;
  return new Blob([buf], { type: 'audio/wav' });
}

/* register tendency from pitch, spectral slope and H1-H2.
   H1-H2 (level of the first harmonic over the second) is the standard cue for
   how open the glottis is: large H1-H2 means a breathier, more open setting
   (head voice / falsetto), a small or negative value means pressed chest voice.
   It depends on vowel and pitch, so it is used as a correction on the slope rule
   and the result reads as a tendency, not a measurement. */
function registerGuess(f0, bright, h1h2) {
  if (!(f0 > 0)) return 'M2';
  const b = isFinite(bright) ? bright : -26;
  const h = h1h2 != null && isFinite(h1h2) ? h1h2 : null;
  let g;
  if (f0 < 330) g = b > -21 ? 'M1' : 'M2';
  else if (f0 < 560) g = b > -27 ? 'M2' : 'F';
  else g = 'F';
  if (h != null) {
    if (h > 18 && g !== 'F') g = 'F';
    else if (h < -4 && g === 'F') g = 'M2';
  }
  return g;
}

/* register used for the current sounding frame */
function frameRegister(fr, mode, sim) {
  if (!fr) return mode === 'sim' ? sim.register : 'M2';
  if (mode === 'sim') return sim.register;
  return fr.reg || registerGuess(fr.f0, fr.bright, fr.h1h2);
}

/* ============================================================
   View 1 — glottis, top-down stroboscopic view
   ============================================================ */
const GL = {
  tissue: '#12303f',
  tissueDark: '#081b26',
  foldDeep: '#8a2c46',
  foldMid: '#cf5c7d',
  foldEdge: '#ffc9d8',
  lumen: '#0a0409',
};

function drawGlottis(g, W, H, st) {
  const p = (st.phase || 0) % 1;
  const reg = REGISTERS[st.reg] || REGISTERS.M2;
  const stretch = clamp(st.stretch == null ? 0.3 : st.stretch, 0, 1);
  const add = clamp(st.add == null ? 0.5 : st.add, 0, 1);
  /* v5 CT/TA: TA 우세면 성대 몸통이 두껍게 부풀고, CT 우세면 얇게 당겨진다 */
  const taN = clamp((st.ta == null ? 50 : st.ta) / 100, 0, 1);
  const contactN = clamp((st.contact == null ? 50 : st.contact) / 100, 0, 1);
  /* v6 — 길이(CT 신전)와 두께(TA) 변화폭을 크게 벌려 고무줄처럼 보이게 한다.
     저음·흉성(ct≈10%) = 최대 길이의 58%로 짧고 도톰, 고음·두성(ct≈95%) = 95%로 길고 팽팽. */
  const rest = clamp(st.rest == null ? 0 : st.rest, 0, 1);
  const ctSrc = st.ct == null ? 10 + 82 * stretch : st.ct;
  const ctV = clamp((ctSrc - 6) / 70, 0, 1);
  const taV = 1 - ctV;
  const ySpan = 0.58 + 0.37 * ctV;
  /* adduction sets how long the glottis stays open and how completely it
     closes: a pressed setting (add -> 1) closes longer and tighter, a breathy
     one (add -> 0) keeps a gap and never fully closes */
  const oq = clamp(reg.oq * (1.14 - 0.32 * add), 0.3, 0.97);
  const minGap = 0.08 + 0.6 * Math.pow(clamp((0.5 - add) / 0.5, 0, 1), 1.5);
  let open01;
  if (p < oq) open01 = 0.5 * (1 - Math.cos((Math.PI * p) / oq));
  else open01 = 0.5 * (1 + Math.cos((Math.PI * (p - oq)) / (1 - oq)));
  open01 = clamp(open01, 0, 1);
  /* 호흡 대기: 진동을 멈추고 앞(전교련)은 붙고 뒤(피열연골)는 활짝 벌어지는 V자 자세로 정착 */
  const openQ = clamp(lerp(open01, 1, rest), 0, 1);
  const lvl = clamp(st.level == null ? 0.6 : st.level, 0.08, 1);

  g.clearRect(0, 0, W, H);
  const cx = W / 2;
  const cy = H * 0.5;
  const ry = Math.min(H * 0.42, W * 0.36);
  const rx = ry * 0.86;

  /* backdrop */
  const bg = g.createRadialGradient(cx, cy, ry * 0.2, cx, cy, Math.max(W, H) * 0.75);
  bg.addColorStop(0, '#0d2733');
  bg.addColorStop(0.55, '#071620');
  bg.addColorStop(1, '#030a0f');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  /* fine radial ticks, like an endoscope bezel */
  g.save();
  g.translate(cx, cy);
  g.strokeStyle = 'rgba(120,200,215,0.055)';
  g.lineWidth = 1;
  for (let i = 0; i < 60; i++) {
    const a = (i / 60) * TAU;
    const r1 = ry * 1.16, r2 = ry * (i % 5 === 0 ? 1.24 : 1.20);
    g.beginPath();
    g.moveTo(Math.cos(a) * r1, Math.sin(a) * r1 * 1.05);
    g.lineTo(Math.cos(a) * r2, Math.sin(a) * r2 * 1.05);
    g.stroke();
  }
  g.restore();

  /* laryngeal vestibule wall */
  g.save();
  g.translate(cx, cy);
  const wall = g.createRadialGradient(0, 0, ry * 0.5, 0, 0, ry * 1.12);
  wall.addColorStop(0, 'rgba(40,96,116,0.55)');
  wall.addColorStop(0.7, 'rgba(18,58,74,0.72)');
  wall.addColorStop(1, 'rgba(8,30,40,0.2)');
  g.fillStyle = wall;
  g.beginPath();
  g.ellipse(0, 0, rx * 1.16, ry * 1.2, 0, 0, TAU);
  g.fill();
  g.restore();

  g.save();
  g.translate(cx, cy);

  const taper = (y) => Math.pow(Math.max(0, Math.cos((y * Math.PI) / 2)), 0.5);
  const gapMax = rx * 0.34 * (0.42 + 0.58 * lvl) * (minGap + (1 - minGap) * openQ) * (1 + 0.2 * rest) * (0.9 + 0.18 * taV);
  const waveAmp = rx * (0.03 + 0.075 * taV) * (0.25 + 0.75 * openQ) * (0.5 + 0.5 * lvl) * (1 - rest);
  /* 신전하면 길고 가는 몸통, TA 우세면 폭이 넓고 둥근 몸통 */
  const bodyIn = (0.78 + 0.22 * taV) * (1 + 0.02 * taN);
  const thin = 0.76 + 0.5 * taV;
  const nSeg = 54;
  /* 호흡 대기 V자: 앞(전교련, y=-1)은 맞닿고 뒤(피열연골, y=+1)가 gapMax×1.45로 활짝 열린다 */
  const vShape = (y) => clamp(1.45 * Math.pow(clamp((y + 1) / 2, 0, 1), 1.15), 0, 1.45);
  const edgeX = (y, s) => {
    const gap = gapMax * lerp(taper(y), vShape(y), rest);
    const wave = waveAmp * Math.sin(TAU * 1.4 * p - y * 2.1) * taper(y);
    return s * Math.max(0.6, gap + wave);
  };

  /* lumen between the folds */
  g.beginPath();
  for (let i = 0; i <= nSeg; i++) {
    const y = -1 + (2 * i) / nSeg;
    const x = edgeX(y, 1);
    i === 0 ? g.moveTo(x, y * ry * ySpan) : g.lineTo(x, y * ry * ySpan);
  }
  for (let i = nSeg; i >= 0; i--) {
    const y = -1 + (2 * i) / nSeg;
    const x = edgeX(y, -1);
    g.lineTo(x, y * ry * ySpan);
  }
  g.closePath();
  const lum = g.createLinearGradient(0, -ry, 0, ry);
  lum.addColorStop(0, '#1a0710');
  lum.addColorStop(0.45, '#080309');
  lum.addColorStop(1, '#12060c');
  g.fillStyle = lum;
  g.fill();
  g.strokeStyle = 'rgba(255,180,200,0.10)';
  g.lineWidth = 1;
  g.stroke();

  /* subglottal glow + air */
  if (openQ > 0.05) {
    g.save();
    g.globalCompositeOperation = 'lighter';
    const gl = g.createRadialGradient(0, ry * 0.55, 2, 0, ry * 0.55, ry * 0.9);
    gl.addColorStop(0, `rgba(120,230,255,${0.10 * openQ})`);
    gl.addColorStop(1, 'rgba(120,230,255,0)');
    g.fillStyle = gl;
    g.fillRect(-rx, -ry, rx * 2, ry * 2);
    g.restore();
    g.strokeStyle = `rgba(150,235,255,${0.16 * openQ})`;
    g.lineWidth = 1.2;
    for (let k = 0; k < 3; k++) {
      const yy = ry * ySpan * (0.95 - ((st.t * 0.35 + k * 0.3) % 1) * 0.9);
      const w = gapMax * 0.55 * taper(clamp(yy / (ry * ySpan), -1, 1));
      g.beginPath();
      g.moveTo(-w, yy + 4);
      g.lineTo(0, yy - 3);
      g.lineTo(w, yy + 4);
      g.stroke();
    }
  }

  /* the two folds */
  for (const s of [-1, 1]) {
    g.beginPath();
    let started = false;
    for (let i = 0; i <= nSeg; i++) {
      const y = -1 + (2 * i) / nSeg;
      const ox = s * rx * bodyIn * Math.sqrt(Math.max(0, 1 - y * y * 0.97)) * (0.99 + 0.06 * ctV);
      const x = ox + s * 0.5;
      if (!started) { g.moveTo(x, y * ry * ySpan); started = true; } else g.lineTo(x, y * ry * ySpan);
    }
    for (let i = nSeg; i >= 0; i--) {
      const y = -1 + (2 * i) / nSeg;
      g.lineTo(edgeX(y, s), y * ry * ySpan);
    }
    g.closePath();
    const grad = g.createLinearGradient(s * rx, 0, 0, 0);
    grad.addColorStop(0, GL.foldDeep);
    grad.addColorStop(0.55, '#b64362');
    grad.addColorStop(0.86, GL.foldMid);
    grad.addColorStop(1, GL.foldEdge);
    g.fillStyle = grad;
    g.fill();

    /* medial mucosal edge */
    g.beginPath();
    for (let i = 0; i <= nSeg; i++) {
      const y = -1 + (2 * i) / nSeg;
      const x = edgeX(y, s);
      i === 0 ? g.moveTo(x, y * ry * ySpan) : g.lineTo(x, y * ry * ySpan);
    }
    g.strokeStyle = 'rgba(255,214,226,0.75)';
    g.lineWidth = 1.6;
    g.stroke();

    /* wet highlight on the cover */
    g.save();
    g.globalCompositeOperation = 'screen';
    g.beginPath();
    g.ellipse(s * rx * 0.46, -ry * ySpan * 0.22, rx * 0.18 * thin, ry * ySpan * 0.3, s * 0.18, 0, TAU);
    const hl = g.createRadialGradient(s * rx * 0.46, -ry * ySpan * 0.22, 1, s * rx * 0.46, -ry * ySpan * 0.22, rx * 0.3);
    hl.addColorStop(0, 'rgba(255,220,232,0.20)');
    hl.addColorStop(1, 'rgba(255,220,232,0)');
    g.fillStyle = hl;
    g.fill();
    g.restore();
  }

  /* 고무줄 장력선: 신전할 때 성대를 따라 팽팽하게 당겨진 선 */
  if (ctV > 0.42) {
    const a = clamp((ctV - 0.42) / 0.58, 0, 1);
    g.save();
    g.setLineDash([3, 4]);
    g.lineWidth = 1.1;
    for (const s of [-1, 1]) {
      for (const k of [0.42, 0.66, 0.88]) {
        g.strokeStyle = `rgba(94,234,212,${0.10 + 0.34 * a})`;
        g.beginPath();
        g.moveTo(s * rx * bodyIn * k, -ry * ySpan * 0.9);
        g.lineTo(s * rx * bodyIn * k, ry * ySpan * 0.86);
        g.stroke();
      }
    }
    /* 길이 방향 장력 화살표 */
    g.setLineDash([]);
    g.strokeStyle = `rgba(94,234,212,${0.15 + 0.45 * a})`;
    g.lineWidth = 1.2;
    for (const s of [-1, 1]) {
      const y0 = -ry * ySpan * 0.9, y1 = -ry * ySpan * 0.66;
      g.beginPath();
      g.moveTo(0, y0);
      g.lineTo(0, y1);
      g.moveTo(-3, y0 + 4); g.lineTo(0, y0); g.lineTo(3, y0 + 4);
      g.stroke();
    }
    g.restore();
  }

  /* arytenoids (posterior) */
  for (const s of [-1, 1]) {
    const ax = s * rx * 0.19, ay = ry * ySpan * 0.88;
    g.beginPath();
    g.ellipse(ax, ay, rx * 0.13, rx * 0.09, 0, 0, TAU);
    const ag = g.createRadialGradient(ax - s * 4, ay - 3, 1, ax, ay, rx * 0.16);
    ag.addColorStop(0, '#e79fb2');
    ag.addColorStop(1, '#8c3550');
    g.fillStyle = ag;
    g.fill();
  }

  /* 성문 틈(바람 누출)과 과압 접촉 — 발성 중에만 표시(호흡 대기에는 그리지 않는다) */
  const leak = !!st.leak && rest < 0.45;
  const press = !!st.press && rest < 0.45;
  if (leak) {
    const yTop = ry * ySpan * 0.46;
    const yBot = ry * ySpan * 0.90;
    const w = rx * 0.125;
    g.save();
    g.beginPath();
    g.moveTo(0, yTop);
    g.lineTo(w, yBot);
    g.lineTo(-w, yBot);
    g.closePath();
    const cg = g.createLinearGradient(0, yTop, 0, yBot);
    cg.addColorStop(0, 'rgba(4,12,18,0.94)');
    cg.addColorStop(1, 'rgba(12,44,60,0.88)');
    g.fillStyle = cg;
    g.fill();
    g.strokeStyle = 'rgba(120,240,255,0.5)';
    g.lineWidth = 1;
    g.stroke();
    /* 틈으로 새는 공기: 시안 입자 */
    g.globalCompositeOperation = 'lighter';
    for (let k = 0; k < 6; k++) {
      const u = ((st.t * 0.5 + k * 0.18) % 1);
      const yy = lerp(yTop + 2, yBot - 2, u);
      const ww = (w * (yy - yTop)) / Math.max(1, yBot - yTop);
      const px = Math.sin((k * 2.3) + st.t * 2.4) * ww * 0.62;
      g.fillStyle = `rgba(150,245,255,${0.8 * Math.sin(Math.PI * u)})`;
      g.beginPath();
      g.arc(px, yy, 1.6, 0, TAU);
      g.fill();
    }
    g.restore();
  }

  /* closed phase: contact line — 균형(청록) / 과압(주홍 압력 발광) */
  if (openQ < 0.08 && rest < 0.5) {
    g.save();
    g.globalCompositeOperation = 'lighter';
    const a = (0.08 - openQ) / 0.08;
    if (press) {
      g.strokeStyle = `rgba(255,132,86,${0.28 + 0.6 * a})`;
      g.lineWidth = 3.2 + 2.6 * contactN;
      g.shadowColor = 'rgba(255,96,48,0.95)';
      g.shadowBlur = 16;
    } else {
      g.strokeStyle = `rgba(150,240,225,${0.34 + 0.42 * a})`;
      g.lineWidth = 2.2 + 1.6 * contactN;
      g.shadowColor = 'rgba(120,235,215,0.8)';
      g.shadowBlur = 10;
    }
    g.beginPath();
    g.moveTo(0, -ry * ySpan * 0.72);
    g.lineTo(0, ry * ySpan * 0.7);
    g.stroke();
    /* 과압: 접촉면에서 새어 나오는 압력 발광선 */
    if (press) {
      g.lineWidth = 1.2;
      for (let k = 0; k < 4; k++) {
        const yy = lerp(-ry * ySpan * 0.62, ry * ySpan * 0.6, k / 3);
        const pulse = 0.4 + 0.6 * (0.5 + 0.5 * Math.sin(st.t * 6 + k));
        g.strokeStyle = `rgba(255,168,96,${0.5 * pulse})`;
        g.beginPath();
        g.moveTo(0, yy);
        g.lineTo((k % 2 ? 1 : -1) * rx * 0.22, yy - 3);
        g.stroke();
      }
    }
    g.restore();
  }

  g.restore();

  /* labels */
  /* 캔버스 위 상태 배지 — 지금 성대의 물리 상태 요약 */
  if (ctV > 0 || st.ct != null || rest > 0.5) {
    const phys = rest > 0.5 ? '호흡 대기 · 진동 정지'
      : ctV <= 0.35 ? '짧고 두꺼움 · TA 우세'
        : ctV >= 0.68 ? '길고 얇음 · CT 신전'
          : '균형 믹스';
    g.save();
    g.font = '700 9px Pretendard, system-ui, sans-serif';
    g.textAlign = 'right';
    const tw = g.measureText(phys).width;
    const bh = 15, by = 8;
    const bx = W - 7 - (tw + 12);
    g.fillStyle = 'rgba(4,20,28,0.74)';
    g.beginPath();
    if (g.roundRect) { g.roundRect(bx, by, tw + 12, bh, 7); } else { g.rect(bx, by, tw + 12, bh); }
    g.fill();
    g.strokeStyle = 'rgba(94,234,212,0.28)';
    g.lineWidth = 1;
    g.stroke();
    g.fillStyle = 'rgba(190,240,250,0.92)';
    g.fillText(phys, W - 13, by + 10.6);
    g.restore();
  }

  g.save();
  g.fillStyle = 'rgba(150,200,215,0.55)';
  g.font = '600 9px Pretendard, system-ui, sans-serif';
  g.textAlign = 'center';
  g.fillText('앞 (전)', cx, cy - ry - 12);
  g.fillText('뒤 (후)', cx, cy + ry + 18);
  if (W > 290) {
    g.textAlign = 'left';
    g.fillStyle = 'rgba(150,200,215,0.42)';
    g.fillText('성대 점막', cx + rx * 0.72, cy - ry * 0.55);
    g.strokeStyle = 'rgba(150,200,215,0.22)';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(cx + rx * 0.7, cy - ry * 0.47);
    g.lineTo(cx + rx * 0.42, cy - ry * 0.24);
    g.stroke();
    /* arytenoids carry the posterior closure (내전) */
    g.fillStyle = 'rgba(255,170,190,0.62)';
    g.textAlign = 'left';
    g.fillText('피열연골', cx + rx * 1.0, cy + ry * 0.82);
    g.strokeStyle = 'rgba(255,170,190,0.32)';
    g.beginPath();
    g.moveTo(cx + rx * 0.99, cy + ry * 0.79);
    g.lineTo(cx + rx * 0.24, cy + ry * 0.86);
    g.stroke();
  }

  g.restore();

  return openQ;
}

/* ============================================================
   View 2 — sagittal vocal tract
   ============================================================ */
const SG = { w: 1000, h: 620 };

function pathTable(pts) {
  const seg = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const dx = pts[i][0] - pts[i - 1][0], dy = pts[i][1] - pts[i - 1][1];
    const len = Math.hypot(dx, dy);
    seg.push({ a: pts[i - 1], b: pts[i], len, start: total, dx: dx / (len || 1), dy: dy / (len || 1) });
    total += len;
  }
  return { seg, total };
}
function samplePath(tab, u) {
  const d = clamp(u, 0, 1) * tab.total;
  for (const s of tab.seg) {
    if (d <= s.start + s.len) {
      const k = (d - s.start) / (s.len || 1);
      return { x: lerp(s.a[0], s.b[0], k), y: lerp(s.a[1], s.b[1], k), dx: s.dx, dy: s.dy };
    }
  }
  const last = tab.seg[tab.seg.length - 1];
  return { x: last.b[0], y: last.b[1], dx: last.dx, dy: last.dy };
}

const ORAL_PATH = pathTable([
  [548, 430], [534, 406], [520, 380], [510, 352], [514, 326], [534, 312],
  [572, 306], [620, 304], [672, 305], [722, 310], [758, 318], [786, 328],
]);
const NASAL_PATH = pathTable([
  [506, 300], [500, 280], [512, 260], [540, 244], [584, 234], [634, 230],
  [686, 232], [736, 238], [768, 250],
]);
const AIRWAY_PATH = pathTable([
  [552, 470], [540, 440], [528, 408], [518, 372], [512, 340], [518, 318], [540, 309], [580, 305], [640, 304], [700, 307], [748, 314], [782, 326],
]);
/* v6.3 — 두성(상인두 → 경구개 뒤 → 마스크·전두동) 길 */
const HEAD_PATH = pathTable([
  [556, 344], [566, 312], [592, 286], [626, 270], [664, 258], [700, 252], [730, 254],
]);

/* ============================================================
   v6.3 — 입 · 코 · 두성 3갈래 공기·공명 비율
   마이크가 잰 비음 %, 싱어스 포먼트(2.5–3.5kHz) 링, 커버링(F1/f0),
   빠사지오 위치를 합쳐 세 길의 몫을 100%로 나눈다.
   ============================================================ */
const PATHS = { oral: null, nasal: null, head: null, w: null, ema: null, at: 0, nasalRaw: null, headRaw: null };

function pathsCompute(fr, ev) {
  const voiced = !!(fr && fr.f0 > 0);
  if (!voiced) {
    PATHS.ema = null; PATHS.at = performance.now();
    PATHS.oral = PATHS.nasal = PATHS.head = null; PATHS.w = null;
    return PATHS;
  }
  const nasal = fr.nasal == null ? 12 : fr.nasal;
  /* 비음 %는 100까지 치솟기도 해서 몫은 0.62에서 자른다 — 코로만 소리가 나가지는 않는다 */
  const nasalN = clamp((nasal - 8) / 82, 0, 0.62);
  const ring = ev && ev.ring != null ? ev.ring : null;
  const ringN = ring == null ? 0.35 : clamp((ring + 30) / 18, 0, 1);
  const cov = S.live && S.live.v5s && isFinite(S.live.v5s.coverN) ? clamp(S.live.v5s.coverN, 0, 1) : 0.4;
  const zone = ev && ev.zone ? ev.zone.code : 0;
  const zoneN = zone >= 3 ? 1 : zone === 2 ? 0.7 : zone === 1 ? 0.4 : 0.15;
  const headN = clamp(0.52 * ringN + 0.30 * cov + 0.18 * zoneN, 0, 1);

  const w = { oral: 1 - 0.5 * nasalN, nasal: 0.14 + 1.3 * nasalN, head: 0.12 + 1.15 * headN };
  const sum = w.oral + w.nasal + w.head || 1;
  const raw = { oral: (w.oral / sum) * 100, nasal: (w.nasal / sum) * 100, head: (w.head / sum) * 100 };
  if (!PATHS.ema) PATHS.ema = { ...raw }; 
  else {
    const a = 0.26;
    PATHS.ema.oral = lerp(PATHS.ema.oral, raw.oral, a);
    PATHS.ema.nasal = lerp(PATHS.ema.nasal, raw.nasal, a);
    PATHS.ema.head = lerp(PATHS.ema.head, raw.head, a);
  }
  /* 반올림해도 합이 100이 되게 */
  const o = Math.round(PATHS.ema.oral), n = Math.round(PATHS.ema.nasal);
  PATHS.oral = o; PATHS.nasal = n; PATHS.head = Math.max(0, 100 - o - n);
  PATHS.w = w; PATHS.at = performance.now();
  PATHS.nasalRaw = Math.round(nasal);
  PATHS.headRaw = Math.round(headN * 100);
  return PATHS;
}

function pathsPaint() {
  const on = PATHS.oral != null;
  const put = (valId, fillId, wrapId, pct, extra) => {
    const val = document.getElementById(valId);
    const fill = document.getElementById(fillId);
    const wr = document.getElementById(wrapId);
    if (val) val.textContent = on ? pct + '%' : '—';
    if (fill) fill.style.width = on ? pct + '%' : '0%';
    if (wr && extra) extra(wr, on);
  };
  put('pbOral', 'pbOralFill', 'pbOralWrap', PATHS.oral == null ? 0 : PATHS.oral, null);
  put('pbNasal', 'pbNasalFill', 'pbNasalWrap', PATHS.nasal == null ? 0 : PATHS.nasal,
    (el, live) => el.classList.toggle('hi', live && PATHS.nasal >= 30));
  put('pbHead', 'pbHeadFill', 'pbHeadWrap', PATHS.head == null ? 0 : PATHS.head,
    (el, live) => el.classList.toggle('lo', live && PATHS.head <= 12));
}

/* 단면도 위 입자·유선 애니메이션 + 비율 범례 */
function drawAirflow(g, W, H, st, X, Y, sc) {
  const p = st.paths;
  const level = clamp(st.level == null ? 0.5 : st.level, 0, 1);
  const t = st.t || 0;
  if (!p || p.oral == null) return;
  const live = level > 0.1;
  const compact = W < 420;

  const stream = (path, u0, u1, count, col, width, alphaBase) => {
    for (let i = 0; i < count; i++) {
      const u = u0 + ((t * 0.5 + i / count) % 1) * (u1 - u0);
      const s = samplePath(path, u);
      const nx = -s.dy, ny = s.dx;
      const wob = Math.sin((t * 6 + i * 1.7)) * 2.2 * sc;
      const a = alphaBase * (0.45 + 0.55 * Math.sin(Math.PI * clamp((u - u0) / Math.max(0.001, u1 - u0), 0, 1)));
      g.beginPath();
      g.arc(X(s.x) + nx * wob, Y(s.y) + ny * wob, width * sc, 0, TAU);
      g.fillStyle = col.replace('$A', Math.max(0, a).toFixed(3));
      g.fill();
    }
  };

  g.save();
  g.globalCompositeOperation = 'lighter';

  /* 입(구강) — 성대 위에서 입술 밖으로 */
  if (live && p.oral >= 8) {
    const n = clamp(Math.round(2 + p.oral / 7), 2, 16);
    stream(AIRWAY_PATH, 0.22, 1.0, n, 'rgba(94,234,212,$A)', 1.5 + 1.5 * level, 0.34 * level + 0.14);
  }

  /* 코(비강) — 연구개 틈으로 새는 바람 (비음 %에 비례) */
  if (live && p.nasal >= 4) {
    const n = clamp(Math.round(1 + p.nasal / 9), 1, 7);
    stream(NASAL_PATH, 0.02, 0.96, n, 'rgba(251,146,60,$A)', 1.3 + 1.4 * level, 0.30 + 0.02 * p.nasal);
    /* 연구개 틈에 붉은 점 */
    g.beginPath();
    g.arc(X(520), Y(340), (2 + 3 * clamp(p.nasal / 60, 0, 1)) * sc, 0, TAU);
    g.fillStyle = 'rgba(251,146,60,' + (0.10 + 0.012 * p.nasal).toFixed(3) + ')';
    g.fill();
  }

  /* 두성 — 경구개 뒤·상인두에서 마스크·전두동으로 올라가는 아크 */
  if (live && p.head >= 8) {
    const hn = clamp(p.head / 100, 0, 1);
    for (let k = 0; k < 3; k++) {
      const r = (58 + k * 26) * sc;
      g.beginPath();
      g.arc(X(604), Y(352), r, -1.72 + 0.04 * k, -0.42, false);
      g.strokeStyle = 'rgba(96,165,250,' + (0.08 + 0.44 * hn * (1 - k * 0.22) * level).toFixed(3) + ')';
      g.lineWidth = (1.1 + 1.3 * hn) * sc;
      g.stroke();
    }
    const n = clamp(Math.round(1 + p.head / 8), 1, 10);
    stream(HEAD_PATH, 0.06, 1.0, n, 'rgba(147,197,253,$A)', 1.3 + 1.4 * level, 0.26 + 0.004 * p.head);
    /* 마스크·전두동 빛 */
    const glow = g.createRadialGradient(X(730), Y(252), 1, X(730), Y(252), 54 * sc);
    glow.addColorStop(0, 'rgba(147,197,253,' + (0.10 + 0.24 * hn * level).toFixed(3) + ')');
    glow.addColorStop(1, 'rgba(147,197,253,0)');
    g.fillStyle = glow;
    g.fillRect(X(680), Y(200), 110 * sc, 100 * sc);
  }
  g.restore();

  /* 비율 범례 — 얇고 선명하게 */
  g.save();
  g.font = '800 ' + (compact ? 8.5 : 10) + 'px Pretendard, system-ui, sans-serif';
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  const rows = [
    { c: 'rgba(45,212,191,.95)', t: '입 ' + (p.oral == null ? '—' : p.oral + '%') },
    { c: 'rgba(251,146,60,.95)', t: '코 ' + (p.nasal == null ? '—' : p.nasal + '%') },
    { c: 'rgba(96,165,250,.95)', t: '두성 ' + (p.head == null ? '—' : p.head + '%') },
  ];
  rows.forEach((r, i) => {
    const y = 12 + i * (compact ? 11 : 13);
    g.fillStyle = r.c;
    g.beginPath();
    g.arc(W - 8 - g.measureText(r.t).width - 6, y, 2.4, 0, TAU);
    g.fill();
    g.fillText(r.t, W - 8, y);
  });
  g.restore();
}

function drawSagittal(g, W, H, st) {
  const v = st.vowel || VOWELS.a;
  const VIEW = { x0: 320, y0: 70, x1: 980, y1: 590 };
  const vw = VIEW.x1 - VIEW.x0, vh = VIEW.y1 - VIEW.y0;
  const scale = Math.min(W / vw, H / vh);
  const ox = (W - vw * scale) / 2 - VIEW.x0 * scale;
  const oy = (H - vh * scale) / 2 - VIEW.y0 * scale;
  const X = (x) => ox + x * scale;
  const Y = (y) => oy + y * scale;
  const sc = scale;

  const h = v.height, fr = v.front, rd = v.round, jaw = v.jaw;
  const drop = jaw * 26;
  const level = clamp(st.level == null ? 0.6 : st.level, 0.05, 1);

  g.clearRect(0, 0, W, H);
  const bg = g.createRadialGradient(W * 0.6, H * 0.45, 10, W * 0.5, H * 0.5, Math.max(W, H) * 0.95);
  bg.addColorStop(0, '#0c2734');
  bg.addColorStop(0.62, '#071620');
  bg.addColorStop(1, '#03090e');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  g.save();
  g.strokeStyle = 'rgba(120,200,215,0.04)';
  g.lineWidth = 1;
  for (let x = 400; x <= VIEW.x1; x += 100) {
    g.beginPath(); g.moveTo(X(x), 0); g.lineTo(X(x), H); g.stroke();
  }
  for (let y = 100; y <= VIEW.y1; y += 100) {
    g.beginPath(); g.moveTo(0, Y(y)); g.lineTo(W, Y(y)); g.stroke();
  }
  g.restore();

  const curve = (moves) => {
    g.beginPath();
    g.moveTo(X(moves[0][0]), Y(moves[0][1]));
    for (let i = 1; i < moves.length; i++) {
      const m = moves[i];
      if (m.length === 4) g.quadraticCurveTo(X(m[0]), Y(m[1]), X(m[2]), Y(m[3]));
      else if (m.length === 6) g.bezierCurveTo(X(m[0]), Y(m[1]), X(m[2]), Y(m[3]), X(m[4]), Y(m[5]));
      else g.lineTo(X(m[0]), Y(m[1]));
    }
  };

  /* ---------- head silhouette ---------- */
  curve([
    [470, 84],
    [590, 60, 690, 74, 738, 124],
    [744, 142, 748, 160, 752, 176],
    [766, 200, 792, 268, 804, 302],
    [808, 314, 796, 320, 784, 320],
    [774, 324, 770, 330, 770, 336],
    [786, 344, 800, 352, 802, 362],
    [804, 370, 792, 372, 786, 372],
    [798, 380 + drop * 0.5, 800, 390 + drop * 0.8, 792, 400 + drop],
    [782, 410 + drop, 772, 414 + drop, 768, 424 + drop],
    [762, 444 + drop * 0.8, 752, 462 + drop * 0.4, 736, 478],
    [706, 498, 666, 510, 640, 518],
    [634, 548, 632, 586, 630, 622],
    [500, 624, 420, 622, 366, 620],
    [364, 558, 358, 500, 336, 460],
    [300, 396, 250, 312, 228, 240],
    [214, 176, 240, 116, 300, 92],
    [360, 76, 420, 82, 470, 84],
  ]);
  g.closePath();
  const skin = g.createLinearGradient(X(240), Y(100), X(760), Y(520));
  skin.addColorStop(0, 'rgba(200,148,136,0.24)');
  skin.addColorStop(0.55, 'rgba(154,108,106,0.15)');
  skin.addColorStop(1, 'rgba(108,72,80,0.10)');
  g.fillStyle = skin;
  g.fill();
  g.strokeStyle = 'rgba(234,188,174,0.42)';
  g.lineWidth = 1.6 * sc;
  g.stroke();

  /* brow, eye, cheek: orientation cues */
  g.save();
  g.strokeStyle = 'rgba(236,190,176,0.30)';
  g.lineWidth = 2.2 * sc;
  g.lineCap = 'round';
  g.beginPath();
  g.moveTo(X(690), Y(236));
  g.bezierCurveTo(X(722), Y(224), X(752), Y(232), X(766), Y(252));
  g.stroke();
  g.beginPath();
  g.ellipse(X(722), Y(266), 14 * sc, 9 * sc, 0.12, 0, TAU);
  g.fillStyle = 'rgba(238,206,196,0.42)';
  g.fill();
  g.strokeStyle = 'rgba(238,206,196,0.45)';
  g.lineWidth = 1.2 * sc;
  g.stroke();
  g.beginPath();
  g.arc(X(724), Y(266), 4.6 * sc, 0, TAU);
  g.fillStyle = 'rgba(28,18,18,0.72)';
  g.fill();
  g.restore();

  /* nostril */
  g.beginPath();
  g.ellipse(X(788), Y(318), 5 * sc, 3.4 * sc, 0.3, 0, TAU);
  g.fillStyle = 'rgba(20,10,12,0.6)';
  g.fill();

  /* jaw contour inside the face */
  g.beginPath();
  g.moveTo(X(752), Y(392 + drop * 0.7));
  g.bezierCurveTo(X(720), Y(430 + drop * 0.5), X(672), Y(458), X(620), Y(478));
  g.strokeStyle = 'rgba(236,190,176,0.16)';
  g.lineWidth = 1.3 * sc;
  g.stroke();

  /* ear */
  g.save();
  g.beginPath();
  g.ellipse(X(352), Y(282), 26 * sc, 40 * sc, -0.12, 0, TAU);
  g.strokeStyle = 'rgba(228,180,168,0.26)';
  g.lineWidth = 1.3 * sc;
  g.stroke();
  g.beginPath();
  g.ellipse(X(354), Y(284), 11 * sc, 21 * sc, -0.12, 0, TAU);
  g.strokeStyle = 'rgba(228,180,168,0.16)';
  g.lineWidth = 1.1 * sc;
  g.stroke();
  g.restore();

  /* ---------- nasal cavity ---------- */
  g.beginPath();
  g.moveTo(X(786), Y(322));
  g.bezierCurveTo(X(766), Y(308), X(736), Y(298), X(700), Y(293));
  g.bezierCurveTo(X(650), Y(287), X(596), Y(292), X(560), Y(302));
  g.bezierCurveTo(X(538), Y(308), X(524), Y(320), X(520), Y(334));
  g.bezierCurveTo(X(518), Y(344), X(528), Y(350), X(546), Y(352));
  g.bezierCurveTo(X(600), Y(348), X(660), Y(344), X(712), Y(346));
  g.bezierCurveTo(X(748), Y(348), X(772), Y(352), X(786), Y(356));
  g.bezierCurveTo(X(792), Y(344), X(794), Y(330), X(786), Y(322));
  g.closePath();
  const ng = g.createLinearGradient(X(540), Y(296), X(710), Y(352));
  ng.addColorStop(0, 'rgba(74,162,192,0.46)');
  ng.addColorStop(1, 'rgba(40,108,140,0.34)');
  g.fillStyle = ng;
  g.fill();
  g.strokeStyle = 'rgba(146,218,238,0.34)';
  g.lineWidth = 1.1 * sc;
  g.stroke();

  /* turbinates */
  g.save();
  g.lineCap = 'round';
  g.strokeStyle = 'rgba(180,230,244,0.22)';
  g.lineWidth = 2.8 * sc;
  g.beginPath();
  g.moveTo(X(574), Y(308));
  g.bezierCurveTo(X(610), Y(326), X(664), Y(330), X(704), Y(320));
  g.stroke();
  g.beginPath();
  g.moveTo(X(548), Y(324));
  g.bezierCurveTo(X(580), Y(338), X(626), Y(340), X(660), Y(332));
  g.stroke();
  g.restore();

  /* ---------- pharynx ---------- */
  curve([
    [532, 330],
    [560, 340], [572, 360], [574, 390],
    [574, 424], [568, 452], [554, 470],
    [536, 478], [516, 466], [510, 436],
    [504, 400], [508, 360], [516, 340],
  ]);
  g.closePath();
  const phg = g.createLinearGradient(X(516), Y(340), X(572), Y(470));
  phg.addColorStop(0, 'rgba(42,116,142,0.44)');
  phg.addColorStop(1, 'rgba(26,86,108,0.40)');
  g.fillStyle = phg;
  g.fill();
  g.strokeStyle = 'rgba(146,218,238,0.26)';
  g.lineWidth = 1.1 * sc;
  g.stroke();

  /* ---------- oral cavity ---------- */
  curve([
    [800, 372],
    [760, 358], [706, 350], [654, 347],
    [606, 346], [570, 350], [548, 358],
    [536, 370], [530, 388], [532, 408],
    [536, 432], [548, 452], [566, 464],
    [606, 472], [656, 466], [704, 450],
    [744, 428], [770, 404 + drop * 0.5], [786, 386 + drop * 0.8],
  ]);
  g.closePath();
  const og = g.createLinearGradient(X(540), Y(352), X(730), Y(460));
  og.addColorStop(0, 'rgba(48,128,152,0.48)');
  og.addColorStop(0.6, 'rgba(30,94,118,0.40)');
  og.addColorStop(1, 'rgba(22,72,92,0.34)');
  g.fillStyle = og;
  g.fill();
  g.strokeStyle = 'rgba(146,218,238,0.26)';
  g.lineWidth = 1.1 * sc;
  g.stroke();

  /* ---------- hard palate, teeth ---------- */
  g.beginPath();
  g.moveTo(X(788), Y(366));
  g.bezierCurveTo(X(734), Y(356), X(660), Y(348), X(588), Y(348));
  g.lineTo(X(556), Y(350));
  g.strokeStyle = 'rgba(242,230,210,0.78)';
  g.lineWidth = 4.2 * sc;
  g.lineCap = 'round';
  g.stroke();
  g.beginPath();
  g.moveTo(X(788), Y(371));
  g.bezierCurveTo(X(734), Y(361), X(660), Y(353), X(588), Y(353));
  g.strokeStyle = 'rgba(126,94,74,0.3)';
  g.lineWidth = 1 * sc;
  g.stroke();
  g.fillStyle = 'rgba(250,246,236,0.85)';
  for (let i = 0; i < 4; i++) g.fillRect(X(778 - i * 8), Y(364), 5.5 * sc, 7 * sc);
  for (let i = 0; i < 3; i++) g.fillRect(X(780 - i * 8), Y(384 + drop), 5.5 * sc, 6 * sc);

  /* ---------- soft palate ---------- */
  /* v6.3 — 연구개는 비음 %에 따라 연속으로 열린다 (예전엔 시뮬레이션 켜짐/꺼짐 둘뿐) */
  const vel = st.velum == null ? (st.nasal ? 1 : 0) : clamp(st.velum, 0, 1);
  const vtipX = 516 + 34 * vel;
  const vtipY = 328 + 70 * vel;
  g.beginPath();
  g.moveTo(X(574), Y(344));
  g.bezierCurveTo(X(552), Y(346), X(530), Y(vtipY + 8), X(vtipX + 8), Y(vtipY + 2));
  g.bezierCurveTo(X(vtipX + 1), Y(vtipY + 12), X(vtipX + 4), Y(vtipY + 20), X(vtipX + 16), Y(vtipY + 22));
  g.bezierCurveTo(X(538), Y(vtipY + 20), X(556), Y(362), X(574), Y(358));
  g.closePath();
  const vg = g.createLinearGradient(X(570), Y(346), X(516), Y(390));
  vg.addColorStop(0, 'rgba(232,164,172,0.92)');
  vg.addColorStop(1, 'rgba(190,112,128,0.86)');
  g.fillStyle = vg;
  g.fill();
  g.strokeStyle = 'rgba(255,208,216,0.42)';
  g.lineWidth = 1 * sc;
  g.stroke();
  /* uvula */
  g.beginPath();
  g.ellipse(X(vtipX + 13), Y(vtipY + 26), 4 * sc, 7 * sc, 0.3, 0, TAU);
  g.fillStyle = 'rgba(212,134,148,0.9)';
  g.fill();

  /* ---------- tongue: three points (tip · body · root) ---------- */
  const tpt = st.tongue || null;
  const tipL = tpt && tpt.tip != null ? clamp(tpt.tip, 0, 1) : 0;
  const rootD = tpt && tpt.root != null ? clamp(tpt.root, 0, 1) : 0;
  const p0 = [560 - rootD * 12, 458 + rootD * 5];
  const p1 = [612 - rootD * 8, 458 - h * 62 - fr * 6 + rootD * 3];
  const p2 = [686, 440 - h * 58 - fr * 24 - tipL * 5];
  const p3 = [742, 430 - h * 44 - fr * 30 - jaw * 6 - tipL * 16];
  g.beginPath();
  g.moveTo(X(p0[0]), Y(p0[1]));
  g.bezierCurveTo(X(p1[0]), Y(p1[1]), X(p2[0]), Y(p2[1]), X(p3[0]), Y(p3[1]));
  g.quadraticCurveTo(X(754), Y(p3[1] + 14), X(752), Y(452 + drop * 0.15));
  g.bezierCurveTo(X(716), Y(478), X(660), Y(494), X(614), Y(500));
  g.quadraticCurveTo(X(584), Y(500), X(560), Y(486));
  g.closePath();
  const tg = g.createLinearGradient(X(610), Y(360), X(690), Y(470));
  tg.addColorStop(0, 'rgba(240,162,160,0.94)');
  tg.addColorStop(0.5, 'rgba(204,114,128,0.92)');
  tg.addColorStop(1, 'rgba(146,68,88,0.92)');
  g.fillStyle = tg;
  g.fill();
  g.strokeStyle = 'rgba(255,208,212,0.34)';
  g.lineWidth = 1.1 * sc;
  g.stroke();
  g.beginPath();
  g.moveTo(X(p0[0] + 10), Y(p0[1] - 1));
  g.bezierCurveTo(X(p1[0]), Y(p1[1] - 3), X(p2[0]), Y(p2[1] - 3), X(p3[0] - 6), Y(p3[1] - 1));
  g.strokeStyle = 'rgba(255,228,224,0.4)';
  g.lineWidth = 1.8 * sc;
  g.stroke();

  /* tracked points: 혀끝 · 혀등 · 설대 */
  if (tpt) {
    const mark = (mx, my, col) => {
      g.beginPath();
      g.arc(X(mx), Y(my), 3.4 * sc + 0.6, 0, TAU);
      g.fillStyle = col;
      g.fill();
      g.strokeStyle = 'rgba(6,18,26,0.75)';
      g.lineWidth = 1 * sc;
      g.stroke();
    };
    mark(p3[0] - 4, p3[1] + 1, 'rgba(255,240,190,0.95)');
    mark(p2[0], p2[1] + 2, 'rgba(255,206,140,0.85)');
    mark(p0[0] + 8, p0[1] - 3, rootD > 0.55 ? 'rgba(251,191,36,0.95)' : 'rgba(94,234,212,0.9)');
  }

  /* ---------- lips ---------- */
  const lipX = 802 + rd * 8;
  g.beginPath();
  g.moveTo(X(770), Y(340));
  g.bezierCurveTo(X(786), Y(344), X(lipX), Y(350), X(lipX + 1), Y(362));
  g.bezierCurveTo(X(798), Y(370), X(784), Y(372), X(780), Y(366));
  g.bezierCurveTo(X(772), Y(358), X(766), Y(350), X(770), Y(340));
  g.closePath();
  g.fillStyle = 'rgba(212,126,140,0.95)';
  g.fill();
  g.beginPath();
  g.moveTo(X(778), Y(376 + drop));
  g.bezierCurveTo(X(792), Y(378 + drop), X(lipX), Y(380 + drop), X(lipX - 3), Y(394 + drop));
  g.bezierCurveTo(X(788), Y(406 + drop), X(774), Y(402 + drop), X(770), Y(390 + drop));
  g.bezierCurveTo(X(768), Y(384 + drop), X(772), Y(378 + drop), X(778), Y(376 + drop));
  g.closePath();
  g.fillStyle = 'rgba(204,116,132,0.95)';
  g.fill();
  g.beginPath();
  g.ellipse(X(788), Y(372 + drop * 0.5), (3 + rd * 2.5) * sc, (2.5 + drop * 0.42) * sc, 0, 0, TAU);
  g.fillStyle = 'rgba(12,5,9,0.75)';
  g.fill();

  /* ---------- larynx, trachea ---------- */
  g.beginPath();
  g.moveTo(X(520), Y(432));
  g.bezierCurveTo(X(514), Y(456), X(518), Y(478), X(528), Y(492));
  g.lineTo(X(576), Y(492));
  g.bezierCurveTo(X(588), Y(472), X(586), Y(448), X(574), Y(432));
  g.closePath();
  g.fillStyle = 'rgba(54,118,138,0.55)';
  g.fill();
  g.strokeStyle = 'rgba(170,228,242,0.4)';
  g.lineWidth = 1.2 * sc;
  g.stroke();

  g.beginPath();
  g.moveTo(X(526), Y(488));
  g.lineTo(X(530), Y(624));
  g.lineTo(X(570), Y(624));
  g.lineTo(X(574), Y(488));
  g.closePath();
  g.fillStyle = 'rgba(34,92,112,0.46)';
  g.fill();
  g.strokeStyle = 'rgba(154,216,232,0.32)';
  g.lineWidth = 1.1 * sc;
  g.stroke();
  g.strokeStyle = 'rgba(174,228,242,0.24)';
  g.lineWidth = 2.2 * sc;
  for (let yy = 508; yy < 618; yy += 18) {
    g.beginPath();
    g.moveTo(X(528), Y(yy));
    g.lineTo(X(572), Y(yy));
    g.stroke();
  }

  /* epiglottis */
  g.beginPath();
  g.moveTo(X(544), Y(420));
  g.bezierCurveTo(X(526), Y(432), X(524), Y(446), X(532), Y(458));
  g.bezierCurveTo(X(538), Y(444), X(548), Y(432), X(556), Y(424));
  g.closePath();
  g.fillStyle = 'rgba(222,154,164,0.8)';
  g.fill();

  /* ---------- vocal folds ---------- */
  const gl = clamp(st.open == null ? 0.5 : st.open, 0, 1);
  const fy = 470;
  const gap = 1.5 + gl * 4.5;
  g.beginPath();
  g.moveTo(X(530), Y(fy - 4));
  g.lineTo(X(544 - gap), Y(fy - 2));
  g.lineTo(X(544 - gap), Y(fy + 2));
  g.lineTo(X(530), Y(fy + 4));
  g.closePath();
  g.moveTo(X(570), Y(fy - 4));
  g.lineTo(X(556 + gap), Y(fy - 2));
  g.lineTo(X(556 + gap), Y(fy + 2));
  g.lineTo(X(570), Y(fy + 4));
  g.closePath();
  g.fillStyle = 'rgba(255,222,232,0.96)';
  g.fill();
  if (gl > 0.12) {
    g.beginPath();
    g.moveTo(X(550), Y(fy - 3));
    g.lineTo(X(550), Y(fy + 3));
    g.strokeStyle = `rgba(120,240,255,${0.32 * gl})`;
    g.lineWidth = 1.6 * sc;
    g.stroke();
  }

  /* ---------- resonance waves ---------- */
  const t = st.t || 0;
  g.save();
  g.globalCompositeOperation = 'lighter';
  const nW = 8;
  for (let k = 0; k < nW; k++) {
    const u = (t * 0.42 + k / nW) % 1;
    if (u < 0.02) continue;
    const s = samplePath(AIRWAY_PATH, u * 0.99);
    const nx = -s.dy, ny = s.dx;
    const wpx = (5 + 13 * u) * sc;
    const a = 0.30 * level * Math.sin(Math.PI * Math.min(1, u * 1.05)) * (1 - u * 0.2);
    g.strokeStyle = `rgba(105,235,220,${Math.max(0, a)})`;
    g.lineWidth = 1.7 * sc;
    g.beginPath();
    g.moveTo(X(s.x) - nx * wpx, Y(s.y) - ny * wpx);
    g.quadraticCurveTo(X(s.x) + s.dx * 7 * sc, Y(s.y) + s.dy * 7 * sc, X(s.x) + nx * wpx, Y(s.y) + ny * wpx);
    g.stroke();
  }
  if (st.nasal) {
    for (let k = 0; k < 5; k++) {
      const u = (t * 0.5 + k / 5) % 1;
      const s = samplePath(NASAL_PATH, u);
      const nx = -s.dy, ny = s.dx;
      const wpx = (4 + 8 * u) * sc;
      const a = 0.22 * level * (1 - u * 0.4);
      g.strokeStyle = `rgba(105,235,220,${Math.max(0, a)})`;
      g.lineWidth = 1.3 * sc;
      g.beginPath();
      g.moveTo(X(s.x) - nx * wpx, Y(s.y) - ny * wpx);
      g.quadraticCurveTo(X(s.x) + s.dx * 5 * sc, Y(s.y) + s.dy * 5 * sc, X(s.x) + nx * wpx, Y(s.y) + ny * wpx);
      g.stroke();
    }
  }
  g.restore();

  g.save();
  g.globalCompositeOperation = 'lighter';
  const glow = g.createRadialGradient(X(548), Y(422), 1, X(548), Y(422), 100 * sc);
  glow.addColorStop(0, `rgba(96,232,216,${0.15 * level})`);
  glow.addColorStop(1, 'rgba(96,232,216,0)');
  g.fillStyle = glow;
  g.fillRect(X(450), Y(320), 200 * sc, 160 * sc);
  g.restore();

  /* ---------- labels ---------- */
  const compact = W < 420;
  const labels = [
    { text: '비강', x: 600, y: 282, dx: 640, dy: 330 },
    { text: '경구개', x: 716, y: 330, dx: 700, dy: 350 },
    { text: '연구개', x: 430, y: 380, dx: 544, dy: 384 },
    { text: '혀', x: 688, y: 400, dx: 672, dy: 452 },
    { text: '인두', x: 438, y: 452, dx: 524, dy: 436 },
    { text: '성대', x: 630, y: 492, dx: 552, dy: 470 },
    { text: '기관', x: 632, y: 560, dx: 570, dy: 552 },
    { text: '입술', x: 852, y: 386, dx: 802, dy: 372 },
  ];
  g.save();
  g.font = `600 ${compact ? 9 : 10.5}px Pretendard, system-ui, sans-serif`;
  g.textBaseline = 'middle';
  for (const L of labels) {
    const ax = X(L.dx), ay = Y(L.dy);
    const tx = X(L.x), ty = Y(L.y);
    g.strokeStyle = 'rgba(160,210,225,0.24)';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(ax, ay);
    g.lineTo(ax + (tx - ax) * 0.55, ty);
    g.lineTo(tx + (L.x < L.dx ? 4 : -4), ty);
    g.stroke();
    g.beginPath();
    g.arc(ax, ay, 2.3 * sc + 0.4, 0, TAU);
    g.fillStyle = 'rgba(188,234,244,0.72)';
    g.fill();
    g.fillStyle = 'rgba(182,224,236,0.74)';
    g.textAlign = L.x < L.dx ? 'right' : 'left';
    g.fillText(L.text, tx, ty);
  }
  g.restore();

  drawTractOverlay(g, W, H, st, X, Y, sc);
  drawAirflow(g, W, H, st, X, Y, sc);
}

/* cheek/maxilla ring highlight, floating hyoid, tongue-root warning and the
   tongue-position inset with the passaggio target zone */
function drawTractOverlay(g, W, H, st, X, Y, sc) {
  const ev = st.eval;
  const ringGood = !!(ev && ev.resonanceTone === 'good');
  const backed = !!(ev && ev.tongue && ev.tongue.backed);
  const t = st.t || 0;

  g.save();
  /* 광대·상악(singer's formant) glow: forward and above the soft palate */
  const cheekAlpha = ringGood ? 0.2 + 0.06 * Math.sin(t * 3.1) : 0.05;
  const cheek = g.createRadialGradient(X(742), Y(330), 2, X(742), Y(330), 76 * sc);
  cheek.addColorStop(0, `rgba(255,214,140,${cheekAlpha})`);
  cheek.addColorStop(1, 'rgba(255,214,140,0)');
  g.fillStyle = cheek;
  g.beginPath();
  g.ellipse(X(752), Y(332), 46 * sc, 30 * sc, -0.12, 0, TAU);
  g.fill();
  g.strokeStyle = `rgba(255,214,140,${ringGood ? 0.4 : 0.12})`;
  g.lineWidth = 1.2 * sc;
  g.setLineDash([3 * sc, 3 * sc]);
  g.beginPath();
  g.ellipse(X(752), Y(332), 46 * sc, 30 * sc, -0.12, 0, TAU);
  g.stroke();
  g.setLineDash([]);
  g.font = `600 ${W < 460 ? 8.5 : 10}px Pretendard, system-ui, sans-serif`;
  g.fillStyle = `rgba(255,224,164,${ringGood ? 0.9 : 0.45})`;
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  g.fillText('광대·상악 공명', X(968), Y(292));
  g.strokeStyle = `rgba(255,214,140,${ringGood ? 0.45 : 0.16})`;
  g.lineWidth = 1 * sc;
  g.beginPath();
  g.moveTo(X(900), Y(298));
  g.lineTo(X(790), Y(326));
  g.stroke();

  /* tongue root / hyoid */
  const amber = 'rgba(251,191,36,0.9)';
  const teal = 'rgba(94,234,212,0.75)';
  g.beginPath();
  g.ellipse(X(596), Y(452), 30 * sc, 18 * sc, 0.3, 0, TAU);
  const trg = g.createRadialGradient(X(596), Y(452), 1, X(596), Y(452), 34 * sc);
  trg.addColorStop(0, backed ? 'rgba(251,191,36,0.4)' : 'rgba(94,234,212,0.22)');
  trg.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = trg;
  g.fill();

  /* hyoid bone: a small horseshoe under the tongue base */
  g.beginPath();
  g.arc(X(582), Y(470), 7 * sc, 0.15 * Math.PI, 0.85 * Math.PI);
  g.strokeStyle = backed ? amber : teal;
  g.lineWidth = 2.2 * sc;
  g.stroke();

  g.font = `600 ${W < 460 ? 8.5 : 10}px Pretendard, system-ui, sans-serif`;
  g.textAlign = 'left';
  g.textBaseline = 'middle';
  g.fillStyle = backed ? amber : teal;
  g.fillText(backed ? '혀·설대 눌림' : '설골 · 유연하게 뜸', X(372), Y(540));
  g.strokeStyle = backed ? amber : teal;
  g.lineWidth = 1.2 * sc;
  g.beginPath();
  g.moveTo(X(452), Y(536));
  g.lineTo(X(574), Y(474));
  g.stroke();
  g.restore();

  /* ---------- tongue position inset ---------- */
  const iw = Math.min(96, Math.max(70, W * 0.23));
  const ih = iw * 0.86;
  const ix = 10, iy = 26;
  g.save();
  g.fillStyle = 'rgba(6,22,32,0.72)';
  g.strokeStyle = 'rgba(120,200,215,0.22)';
  g.lineWidth = 1;
  roundRect(g, ix, iy, iw, ih, 7);
  g.fill();
  g.stroke();
  g.strokeStyle = 'rgba(120,200,215,0.12)';
  for (let k = 1; k < 3; k++) {
    g.beginPath();
    g.moveTo(ix + (iw * k) / 3, iy + 2);
    g.lineTo(ix + (iw * k) / 3, iy + ih - 2);
    g.stroke();
    g.beginPath();
    g.moveTo(ix + 2, iy + (ih * k) / 3);
    g.lineTo(ix + iw - 2, iy + (ih * k) / 3);
    g.stroke();
  }
  const px = (front) => ix + 5 + clamp(front, 0, 1) * (iw - 10);
  const py = (height) => iy + ih - 6 - clamp(height, 0, 1) * (ih - 12);
  const zoneCode = ev && ev.zone ? ev.zone.code : 0;
  if (zoneCode >= 1) {
    g.fillStyle = 'rgba(251,191,36,0.12)';
    g.strokeStyle = 'rgba(251,191,36,0.5)';
    g.setLineDash([3, 3]);
    g.beginPath();
    g.rect(px(0.5), py(0.78), px(0.92) - px(0.5), py(0.4) - py(0.78));
    g.fill();
    g.stroke();
    g.setLineDash([]);
  }
  const fh = ev && ev.tongue ? ev.tongue.front : null;
  const hh = ev && ev.tongue ? ev.tongue.height : null;
  if (fh != null && hh != null) {
    g.beginPath();
    g.arc(px(fh), py(hh), 4.4, 0, TAU);
    g.fillStyle = backed ? 'rgba(251,191,36,0.95)' : 'rgba(45,212,191,0.95)';
    g.fill();
    g.strokeStyle = 'rgba(255,255,255,0.85)';
    g.lineWidth = 1.1;
    g.stroke();
  }
  g.fillStyle = 'rgba(160,205,220,0.6)';
  g.font = '600 8px Pretendard, system-ui, sans-serif';
  g.textAlign = 'left';
  g.fillText('뒤', ix + 3, iy + ih - 1);
  g.textAlign = 'right';
  g.fillText('앞', ix + iw - 3, iy + ih - 1);
  g.textAlign = 'center';
  g.fillText('혀 위치', ix + iw / 2, iy - 5);
  g.restore();
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}

/* ============================================================
   View 3 — timeline (waveform + spectrogram + formant tracks)
   ============================================================ */
const CV = {};
function fitCanvas(cv) {
  const rect = cv.getBoundingClientRect();
  const dpr = Math.min(2.5, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  const pw = Math.max(1, Math.round(w * dpr));
  const ph = Math.max(1, Math.round(h * dpr));
  let st = CV[cv.id];
  const changed = !st || st.w !== w || st.h !== h || cv.width !== pw || cv.height !== ph;
  if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
  CV[cv.id] = { w, h, dpr };
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h, dpr, changed };
}

const SPEC_STOPS = [
  [0.00, [4, 6, 13]],
  [0.12, [18, 12, 46]],
  [0.28, [59, 15, 82]],
  [0.45, [110, 30, 91]],
  [0.62, [168, 48, 85]],
  [0.78, [217, 95, 67]],
  [0.90, [242, 160, 60]],
  [1.00, [255, 232, 170]],
];
const SPEC_LUT = new Uint8ClampedArray(256 * 3);
for (let i = 0; i < 256; i++) {
  const v = i / 255;
  let a = SPEC_STOPS[0], b = SPEC_STOPS[SPEC_STOPS.length - 1];
  for (let k = 1; k < SPEC_STOPS.length; k++) {
    if (v <= SPEC_STOPS[k][0]) { a = SPEC_STOPS[k - 1]; b = SPEC_STOPS[k]; break; }
  }
  const span = b[0] - a[0] || 1;
  const t = (v - a[0]) / span;
  SPEC_LUT[i * 3] = lerp(a[1][0], b[1][0], t);
  SPEC_LUT[i * 3 + 1] = lerp(a[1][1], b[1][1], t);
  SPEC_LUT[i * 3 + 2] = lerp(a[1][2], b[1][2], t);
}

const TL = { cache: null, key: '', hover: null, hideTimer: 0 };

function buildTimelineCache(w, h, dpr) {
  const an = S.analysis;
  const c = document.createElement('canvas');
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const pad = 8;
  if (!an) {
    g.fillStyle = 'rgba(6,17,26,0.9)';
    g.fillRect(0, 0, w, h);
    return c;
  }
  const dur = an.dur;
  const waveTop = 10, waveH = 50;
  const specTop = 70, specH = Math.max(60, h - 96);
  const innerW = w - pad * 2;
  const xOf = (t) => pad + (t / dur) * innerW;

  /* waveform */
  g.fillStyle = 'rgba(10,32,44,0.55)';
  g.fillRect(pad, waveTop, innerW, waveH);
  const peaks = an.wavePeaks;
  const nPairs = peaks.length / 2;
  const pairDur = (an.waveHop) / ANALYSIS_SR;
  g.beginPath();
  for (let px = 0; px <= innerW; px++) {
    const t = ((px) / innerW) * dur;
    const i0 = Math.floor(t / pairDur), i1 = Math.max(i0 + 1, Math.floor((px + 1) / innerW * dur / pairDur));
    let mn = 0, mx = 0;
    for (let i = i0; i < Math.min(nPairs, i1); i++) {
      const a = peaks[i * 2], b = peaks[i * 2 + 1];
      if (a < mn) mn = a;
      if (b > mx) mx = b;
    }
    const y0 = waveTop + waveH / 2 - mx * waveH * 0.48;
    const y1 = waveTop + waveH / 2 - mn * waveH * 0.48;
    g.moveTo(pad + px + 0.5, y0);
    g.lineTo(pad + px + 0.5, Math.max(y0 + 0.6, y1));
  }
  g.strokeStyle = 'rgba(120,230,214,0.72)';
  g.lineWidth = 1;
  g.stroke();
  g.strokeStyle = 'rgba(120,230,214,0.12)';
  g.beginPath();
  g.moveTo(pad, waveTop + waveH / 2);
  g.lineTo(pad + innerW, waveTop + waveH / 2);
  g.stroke();

  /* spectrogram */
  const sc = an.spec;
  const img = document.createElement('canvas');
  img.width = sc.cols;
  img.height = sc.bins;
  const ig = img.getContext('2d');
  const idt = ig.createImageData(sc.cols, sc.bins);
  const data = idt.data;
  const floor = sc.maxDb - 62;
  const range = sc.maxDb - floor || 1;
  for (let x = 0; x < sc.cols; x++) {
    for (let b = 0; b < sc.bins; b++) {
      const db = sc.data[x * sc.bins + b];
      let v = (db - floor) / range;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      v = Math.pow(v, 0.82);
      const idx = (Math.round(v * 255)) | 0;
      const o = ((sc.bins - 1 - b) * sc.cols + x) * 4;
      data[o] = SPEC_LUT[idx * 3];
      data[o + 1] = SPEC_LUT[idx * 3 + 1];
      data[o + 2] = SPEC_LUT[idx * 3 + 2];
      data[o + 3] = 255;
    }
  }
  ig.putImageData(idt, 0, 0);
  g.save();
  g.imageSmoothingEnabled = true;
  g.drawImage(img, pad, specTop, innerW, specH);
  g.restore();

  /* frequency grid */
  const fMin = 180, fMax = 5000;
  const yOf = (f) => specTop + specH - (Math.log(f / fMin) / Math.log(fMax / fMin)) * specH;
  g.font = '9px "JetBrains Mono", monospace';
  g.textBaseline = 'middle';
  for (const f of [250, 500, 1000, 2000, 4000]) {
    const y = yOf(f);
    if (y < specTop + 2 || y > specTop + specH - 2) continue;
    g.strokeStyle = 'rgba(255,255,255,0.08)';
    g.beginPath(); g.moveTo(pad, y); g.lineTo(pad + innerW, y); g.stroke();
    if (w > 420) {
      g.fillStyle = 'rgba(200,225,235,0.35)';
      g.textAlign = 'left';
      g.fillText(f >= 1000 ? f / 1000 + 'k' : f, pad + 3, y - 5);
    }
  }

  /* formant tracks */
  const tracks = [
    { key: 'f1', color: 'rgba(255,209,102,0.92)' },
    { key: 'f2', color: 'rgba(79,209,197,0.92)' },
    { key: 'f3', color: 'rgba(183,148,246,0.9)' },
  ];
  for (const tr of tracks) {
    g.beginPath();
    let pen = false;
    for (let i = 0; i < an.frames.length; i += 1) {
      const f = an.frames[i];
      const fv = f[tr.key];
      if (!(fv > fMin && fv < fMax)) { pen = false; continue; }
      const x = xOf(f.t), y = yOf(fv);
      if (!pen) { g.moveTo(x, y); pen = true; } else g.lineTo(x, y);
    }
    g.strokeStyle = tr.color;
    g.lineWidth = 1.4;
    g.stroke();
  }

  /* time axis */
  const steps = [0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10];
  let step = 1;
  for (const s of steps) { step = s; if (dur / s <= 6) break; }
  g.font = '9px "JetBrains Mono", monospace';
  g.textAlign = 'center';
  g.textBaseline = 'alphabetic';
  for (let t = 0; t <= dur + 1e-6; t += step) {
    const x = xOf(t);
    g.strokeStyle = 'rgba(160,210,225,0.10)';
    g.beginPath(); g.moveTo(x, specTop); g.lineTo(x, specTop + specH); g.stroke();
    g.fillStyle = 'rgba(190,220,230,0.42)';
    g.fillText(t.toFixed(step < 1 ? 1 : 0) + 's', clamp(x, pad + 10, pad + innerW - 10), h - 6);
  }
  return c;
}

function drawTimeline() {
  if (S.mode === 'live') { drawLiveTimeline(); return; }
  const cv = $('timelineCanvas');
  const { w, h, dpr, changed } = fitCanvas(cv);
  const an = S.analysis;
  const key = an ? an.id + '|' + w + 'x' + h : 'none';
  if (!TL.cache || TL.key !== key || changed) {
    TL.cache = buildTimelineCache(w, h, dpr);
    TL.key = key;
  }
  const g = cv.getContext('2d');
  g.clearRect(0, 0, w, h);
  g.drawImage(TL.cache, 0, 0, w, h);
  if (!an) return;
  const pad = 8, innerW = w - pad * 2;
  const xOf = (t) => pad + (t / an.dur) * innerW;

  if (TL.hover != null) {
    const x = xOf(TL.hover);
    g.strokeStyle = 'rgba(255,255,255,0.22)';
    g.lineWidth = 1;
    g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(x, 10); g.lineTo(x, h - 24); g.stroke();
    g.setLineDash([]);
  }

  const x = xOf(S.playhead);
  g.save();
  g.strokeStyle = 'rgba(255,255,255,0.92)';
  g.lineWidth = 1.6;
  g.shadowColor = 'rgba(160,240,255,0.9)';
  g.shadowBlur = 8;
  g.beginPath();
  g.moveTo(x, 8);
  g.lineTo(x, h - 22);
  g.stroke();
  g.restore();
  g.beginPath();
  g.moveTo(x - 5, 2);
  g.lineTo(x + 5, 2);
  g.lineTo(x, 9);
  g.closePath();
  g.fillStyle = 'rgba(255,255,255,0.95)';
  g.fill();
}

/* ============================================================
   View 4 — vowel space (F1 × F2) and range map
   ============================================================ */
/* v6.3.2 — 기본은 언제나 환한 라이트. 폰(OS)이 다크 모드여도 자동으로 검게 바뀌지 않고,
   위쪽 ☀️ 라이트 / 🌙 다크 버튼을 직접 누를 때만 html.theme-dark(vtl.theme.v1). */
const THEME_KEY = 'vtl.theme.v1';
function isDarkTheme() {
  const el = document.documentElement;
  return !!(el && el.classList.contains('theme-dark'));
}
function themePaint() {
  const dark = isDarkTheme();
  const btn = $('btnTheme');
  if (btn) {
    const ico = btn.querySelector('.t-ico');
    if (ico) ico.textContent = dark ? '🌙' : '☀️';
    const lab = $('btnThemeLabel');
    if (lab) lab.textContent = dark ? '다크' : '라이트';
    btn.setAttribute('aria-pressed', dark ? 'true' : 'false');
    btn.setAttribute('aria-label', '화면 밝기 바꾸기: 지금 ' + (dark ? '다크' : '라이트'));
  }
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', dark ? '#0b1218' : '#eef4f8');
}
function themeSet(dark, save) {
  const el = document.documentElement;
  el.classList.toggle('theme-dark', !!dark);
  el.setAttribute('data-theme', dark ? 'dark' : 'light');
  if (save !== false) { try { localStorage.setItem(THEME_KEY, dark ? 'dark' : 'light'); } catch (e) { /* ignore */ } }
  themePaint();
  for (const fn of ['drawRange', 'staffDraw', 'drawVowelChart', 'drawSpectrum']) {
    try { if (typeof window[fn] === 'function') window[fn](); } catch (e) { /* ignore */ }
  }
}

function themeInk() {
  const dark = isDarkTheme();
  return dark
    ? { grid: 'rgba(255,255,255,0.07)', axis: 'rgba(255,255,255,0.42)', text: 'rgba(210,235,245,0.62)', bg: 'rgba(4,14,20,0.0)' }
    : { grid: 'rgba(12,26,36,0.07)', axis: 'rgba(12,26,36,0.38)', text: 'rgba(40,70,86,0.62)', bg: 'rgba(0,0,0,0)' };
}

function drawVowelChart() {
  const cv = $('vowelCanvas');
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  /* the vowel chart always sits on the dark screen surface */
  const ink = { grid: 'rgba(140,200,220,0.10)', axis: 'rgba(150,210,225,0.34)', text: 'rgba(180,220,235,0.66)' };
  g.clearRect(0, 0, w, h);
  const L = 30, R = 10, T = 8, B = 20;
  const plotW = w - L - R, plotH = h - T - B;
  const ts = tractScale();
  const f2max = 2600 * ts, f2min = 600 * ts, f1min = 200 * ts, f1max = 1050 * ts;
  const X = (f2) => L + ((f2max - clamp(f2, f2min, f2max)) / (f2max - f2min)) * plotW;
  const Y = (f1) => T + ((clamp(f1, f1min, f1max) - f1min) / (f1max - f1min)) * plotH;

  /* grid */
  g.strokeStyle = ink.grid;
  g.lineWidth = 1;
  for (const f1 of [300, 500, 700, 900]) {
    g.beginPath(); g.moveTo(L, Y(f1)); g.lineTo(L + plotW, Y(f1)); g.stroke();
  }
  for (const f2 of [2400, 2000, 1600, 1200, 800]) {
    g.beginPath(); g.moveTo(X(f2), T); g.lineTo(X(f2), T + plotH); g.stroke();
  }
  g.strokeStyle = ink.axis;
  g.strokeRect(L + 0.5, T + 0.5, plotW - 1, plotH - 1);

  /* axis labels */
  g.fillStyle = ink.text;
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'left';
  g.fillText('높은 혀', L + 3, T + 9);
  g.fillText('낮은 혀', L + 3, T + plotH - 4);
  g.textAlign = 'left';
  g.fillText('앞', L + 2, h - 5);
  g.textAlign = 'right';
  g.fillText('뒤', L + plotW, h - 5);
  g.textAlign = 'center';
  g.fillText('F2', L + plotW / 2, h - 5);

  /* reference vowels + the vowel quadrilateral they form */
  const poly = ['i', 'e', 'a', 'o', 'u'].map((k) => {
    const v = TGT[k] || VOWELS[k];
    return { x: X(v.f[1]), y: Y(v.f[0]) };
  });
  g.beginPath();
  poly.forEach((pt, i) => (i === 0 ? g.moveTo(pt.x, pt.y) : g.lineTo(pt.x, pt.y)));
  g.closePath();
  g.fillStyle = 'rgba(45,212,191,0.07)';
  g.fill();
  g.strokeStyle = 'rgba(45,212,191,0.28)';
  g.lineWidth = 1;
  g.stroke();
  g.font = '600 10px Pretendard, system-ui, sans-serif';
  for (const key of ['i', 'e', 'a', 'o', 'u']) {
    const v = TGT[key] || VOWELS[key];
    const x = X(v.f[1]), y = Y(v.f[0]);
    g.beginPath();
    g.arc(x, y, 3, 0, TAU);
    g.fillStyle = 'rgba(180,220,235,0.9)';
    g.fill();
    g.fillStyle = 'rgba(200,235,245,0.8)';
    g.textAlign = 'left';
    g.fillText('[' + v.sym + ']', x + 6, y + 3.5);
  }

  /* trajectory */
  const an = S.analysis;
  if (!an) return;
  g.lineWidth = 1.6;
  let prev = null;
  for (let i = 0; i < an.frames.length; i += 2) {
    const f = an.frames[i];
    if (!(f.f1 > 150 && f.f2 > 150)) { prev = null; continue; }
    const x = X(f.f2), y = Y(f.f1);
    if (prev) {
      const a = 0.06 + 0.34 * (i / an.frames.length);
      g.strokeStyle = `rgba(45,212,191,${a})`;
      g.beginPath(); g.moveTo(prev.x, prev.y); g.lineTo(x, y); g.stroke();
    }
    prev = { x, y };
  }

  const cur = frameAt(S.playhead);
  if (cur && cur.f1 > 150 && cur.f2 > 150) {
    const x = X(cur.f2), y = Y(cur.f1);
    g.beginPath();
    g.arc(x, y, 9, 0, TAU);
    g.fillStyle = 'rgba(45,212,191,0.16)';
    g.fill();
    g.beginPath();
    g.arc(x, y, 4.2, 0, TAU);
    g.fillStyle = '#2dd4bf';
    g.fill();
    g.strokeStyle = 'rgba(255,255,255,0.9)';
    g.lineWidth = 1.2;
    g.stroke();
  }
}

function drawRange() {
  const cv = $('rangeCanvas');
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  const ink = themeInk();
  g.clearRect(0, 0, w, h);
  const L = 12, R = 12;
  const m0 = 36, m1 = 86; // C2 .. D6
  const span = m1 - m0;
  const X = (midi) => L + ((midi - m0) / span) * (w - L - R);
  const y = Math.round(h * 0.52);

  g.strokeStyle = ink.grid;
  g.lineWidth = 8;
  g.lineCap = 'round';
  g.beginPath(); g.moveTo(L, y); g.lineTo(w - R, y); g.stroke();

  const marks = [];
  for (let m = 36; m <= 86; m++) if (m % 12 === 0) marks.push(m);
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'center';
  for (const m of marks) {
    const x = X(m);
    g.strokeStyle = ink.axis;
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, y - 8); g.lineTo(x, y + 8); g.stroke();
    g.fillStyle = ink.text;
    g.fillText('C' + (m / 12 - 1), x, h - 4);
  }

  const an = S.analysis;
  if (!an) return;
  const su = an.summary;
  if (su.f0min > 0 && su.f0max > 0) {
    const a = freqToMidi(su.f0min), b = freqToMidi(su.f0max);
    const x0 = X(clamp(a, m0, m1)), x1 = X(clamp(b, m0, m1));
    const grad = g.createLinearGradient(x0, 0, x1, 0);
    grad.addColorStop(0, 'rgba(45,212,191,0.55)');
    grad.addColorStop(1, 'rgba(251,113,133,0.75)');
    g.strokeStyle = grad;
    g.lineWidth = 8;
    g.beginPath(); g.moveTo(x0, y); g.lineTo(Math.max(x0 + 2, x1), y); g.stroke();
    g.fillStyle = '#2dd4bf';
    g.beginPath(); g.arc(x0, y, 4, 0, TAU); g.fill();
    g.fillStyle = '#fb7185';
    g.beginPath(); g.arc(x1, y, 4, 0, TAU); g.fill();
    g.font = '600 9px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillStyle = ink.text;
    if (Math.abs(x1 - x0) < 18) {
      g.fillText(noteLabel(su.f0min) === noteLabel(su.f0max) ? noteLabel(su.f0min) : noteLabel(su.f0min) + '–' + noteLabel(su.f0max), (x0 + x1) / 2, y - 13);
    } else {
      g.fillText(noteLabel(su.f0min), clamp(x0, 18, w - 18), y - 13);
      g.fillText(noteLabel(su.f0max), clamp(x1, 18, w - 18), y - 13);
    }
  }
  const cur = frameAt(S.playhead);
  if (cur && cur.f0 > 0) {
    const x = X(clamp(freqToMidi(cur.f0), m0, m1));
    g.fillStyle = '#fff';
    g.beginPath(); g.arc(x, y, 2.4, 0, TAU); g.fill();
  }
}

/* ============================================================
   App state, audio playback, UI
   ============================================================ */
const S = {
  mode: 'sim',
  sim: { vowel: 'a', midi: 57, register: 'M1', vib: true, vibRate: 5.5, vibDepth: 60, nasal: false, dur: 2.8 },
  voice: 'baritone',
  style: 'classical',
  ab: { A: null, B: null },
  cal: { factor: 1, locked: false, measured: null, at: 0 },
  samples: null,
  sr: 44100,
  duration: 0,
  analysis: null,
  playhead: 0,
  rate: 1,
  playing: false,
  sourceName: '내장 데모',
  animT: 0,
  gPhase: 0,
  lastF0: 440,
  shape: { height: 0.10, front: 0.05, round: 0, jaw: 1 },
  genToken: 0,
  busy: false,
  live: {
    active: false,
    status: 'idle',
    stream: null,
    src: null,
    sink: null,
    analyser: null,
    buf: null,
    frames: [],
    hist: [],
    f0Hist: [],
    spec: null,
    specT: null,
    specHead: 0,
    specCount: 0,
    specMax: -90,
    img: null,
    imgDirty: true,
    prevF: null,
    t0: 0,
    now: 0,
    lastPump: 0,
    lastPumpAt: 0,
    lastSummary: 0,
    lastReport: 0,
    tick: 0,
    minF0: 0,
    maxF0: 0,
    reg: 'M2',
    regHold: 0,
    summary: null,
    noiseFloor: 0.002,
    voiceRun: 0,
    smooth: null,
    cal: null,
    envRaw: null,
    seg8: null,
  },
};

let analysisId = 0;
const AudioCtxCtor = window.AudioContext || window.webkitAudioContext;
let actx = null, anode = null, abuf = null, abufSrc = null;
let scrubbing = false;

function frameAt(t) {
  const a = S.analysis;
  if (!a || !a.frames.length) return null;
  if (a.live) {
    const fr = a.frames;
    let lo = 0, hi = fr.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (fr[mid].t < t) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && Math.abs(fr[lo - 1].t - t) < Math.abs(fr[lo].t - t)) lo -= 1;
    return fr[lo];
  }
  const i = clamp(Math.round(t * a.fps), 0, a.frames.length - 1);
  return a.frames[i];
}

/* ---------------- audio ---------------- */
function ensureCtx() {
  if (!AudioCtxCtor) return null;
  if (!actx) {
    try { actx = new AudioCtxCtor(); } catch (e) { return null; }
  }
  if (actx.state === 'suspended') actx.resume().catch(() => {});
  return actx;
}

/* 안드로이드 WebView·크롬은 사용자 터치 뒤에야 오디오 그래프가 흐른다.
   resume()은 비동기라서, 기다리지 않고 analyser를 읽으면 계속 0만 나온다
   ("소리를 냈는데 아무 반응이 없다"의 대표 원인). */
async function ensureCtxReady() {
  const ctx = ensureCtx();
  if (!ctx) return null;
  for (let i = 0; i < 14 && ctx.state !== 'running'; i++) {
    try { await ctx.resume(); } catch (e) { /* 제스처 밖이면 아래 unlock이 처리 */ }
    if (ctx.state === 'running') break;
    await new Promise((r) => setTimeout(r, 50));
  }
  return ctx;
}

/* 마이크가 켜진 뒤에도 suspended로 남는 기기를 위한 안전장치: 화면 한 번 터치로 깨운다 */
function armAudioUnlock() {
  if (window.__vtUnlockArmed) return;
  window.__vtUnlockArmed = true;
  const kick = () => {
    if (actx && actx.state !== 'running') actx.resume().catch(() => {});
    if (actx && actx.state === 'running') {
      document.removeEventListener('pointerdown', kick, true);
      document.removeEventListener('touchstart', kick, true);
    }
  };
  document.addEventListener('pointerdown', kick, true);
  document.addEventListener('touchstart', kick, true);
}
function stopNode() {
  if (anode) {
    try { anode.onended = null; anode.stop(); } catch (e) { /* already stopped */ }
    try { anode.disconnect(); } catch (e) { /* ignore */ }
    anode = null;
  }
}
function startAudio() {
  const ctx = ensureCtx();
  if (!ctx || !S.samples) return;
  let b = abuf;
  if (!b || abufSrc !== S.samples || Math.abs(b.sampleRate - S.sr) > 1) {
    try {
      b = ctx.createBuffer(1, S.samples.length, Math.round(S.sr));
      b.copyToChannel(S.samples, 0);
      abufSrc = S.samples;
      abuf = b;
    } catch (e) { return; }
  }
  stopNode();
  try {
    const node = ctx.createBufferSource();
    node.buffer = b;
    node.playbackRate.value = S.rate;
    node.connect(ctx.destination);
    node.start(0, Math.min(Math.max(0, S.playhead), Math.max(0, b.duration - 0.002)));
    anode = node;
  } catch (e) { /* playback unsupported */ }
}
function restartAudio() { if (S.playing) startAudio(); }

function play() {
  if (!S.analysis || S.mode === 'live') return;
  if (S.playhead >= S.duration - 0.01) S.playhead = 0;
  S.playing = true;
  startAudio();
  syncTransport();
}
function pause() {
  S.playing = false;
  stopNode();
  syncTransport();
}
function togglePlay() { S.playing ? pause() : play(); }
function seek(t) {
  S.playhead = clamp(t, 0, S.duration);
  if (S.playing) startAudio();
}

/* ---------------- UI helpers ---------------- */
function showLoading(text) {
  const el = $('tlLoading');
  $('tlLoadingText').textContent = text || '분석 중…';
  el.hidden = false;
}
function hideLoading() { $('tlLoading').hidden = true; }

function syncTransport() {
  const btn = $('btnPlay');
  btn.textContent = S.playing ? '❚❚' : '▶';
  btn.classList.toggle('is-playing', S.playing);
  btn.setAttribute('aria-label', S.playing ? '정지' : '재생');
  for (const b of document.querySelectorAll('.speed')) {
    b.classList.toggle('is-on', Math.abs(parseFloat(b.dataset.rate) - S.rate) < 1e-6);
  }
}

function setSourceChip(name) {
  S.sourceName = name;
  $('sourceLabel').textContent = name;
}

/* v6.0.1 — 마이크를 아직 켜지 않았는데 '내장 데모'로 보이던 문제.
   데모/파일을 실제로 재생 중일 때만 데모 라벨을 쓰고, 그 전에는 '마이크 대기'로 시작한다. */
function v601SourceChip() {
  if (S.mode !== 'sim') return;
  const want = S.playing ? '내장 데모 · ' + noteLabel(midiToFreq(S.sim.midi)) : '마이크 대기';
  const el = $('sourceLabel');
  if (el && el.textContent !== want) setSourceChip(want);
}

function updateSimControls() {
  for (const b of document.querySelectorAll('#vowelChips .chip')) {
    b.classList.toggle('is-on', b.dataset.vowel === S.sim.vowel);
    b.setAttribute('aria-pressed', b.dataset.vowel === S.sim.vowel ? 'true' : 'false');
  }
  for (const b of document.querySelectorAll('#regChips .chip')) {
    b.classList.toggle('is-on', b.dataset.reg === S.sim.register);
    b.setAttribute('aria-pressed', b.dataset.reg === S.sim.register ? 'true' : 'false');
  }
  for (const b of document.querySelectorAll('#nasalChips .chip')) {
    const on = (b.dataset.nasal === '1') === !!S.sim.nasal;
    b.classList.toggle('is-on', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  const f0 = midiToFreq(S.sim.midi);
  const ni = noteInfo(f0);
  $('pitchRead').textContent = ni.label + ' · ' + f0.toFixed(1) + ' Hz';
  $('pitchSlider').value = String(S.sim.midi);
  $('vibToggle').checked = !!S.sim.vib;
  $('vibDepth').value = String(S.sim.vibDepth);
  $('vibRead').textContent = S.sim.vibRate.toFixed(1) + ' Hz · ' + S.sim.vibDepth + '¢';
  $('regHint').textContent = {
    M1: '흉성은 성대 접촉면이 두껍고 성문이 짧게 열립니다. 단단하고 배음이 풍부한 소리.',
    M2: '두성은 접촉면이 얇아지고 성문이 더 오래 열립니다. 고음역을 부드럽게 잇는 소리.',
    F: '가성은 성대가 얇게 진동하고 성문이 거의 닫히지 않습니다. 숨결이 섞인 가벼운 소리.',
  }[S.sim.register];
}

function updateBadges() {
  const an = S.analysis;
  const fr = frameAt(S.playhead);
  const regKey = frameRegister(fr, S.mode, S.sim);
  const vowelObj = S.mode === 'sim' ? VOWELS[S.sim.vowel] : (an && an.summary.vowel ? an.summary.vowel : VOWELS.a);
  $('glBadgeReg').textContent = (S.mode === 'sim' ? '' : '추정 ') + REG_KR[regKey];
  $('sgBadgeVowel').textContent = (S.mode === 'sim' ? '' : '추정 ') + '[' + vowelObj.sym + '] ' + vowelObj.kr;
  $('sgBadgeNasal').textContent = S.mode === 'sim' ? (S.sim.nasal ? '비강 열림' : '비강 닫힘') : '비강 닫힘';
  $('vowelBadge').textContent = S.mode === 'sim' ? '설정 [' + VOWELS[S.sim.vowel].sym + '] · 측정 F1·F2' : (an && an.summary.vowel ? '[' + an.summary.vowel.sym + ']에 가까움' : '—');
  $('sourceLabel').textContent = S.sourceName;
}

function updateReport(an) {
  const su = an.summary;
  const hEl = $('rpH1H2');
  if (hEl) hEl.textContent = su.h1h2 != null ? (su.h1h2 >= 0 ? '+' : '') + su.h1h2.toFixed(1) + ' dB' : '—';
  $('rpRange').textContent = su.f0min > 0
    ? (noteLabel(su.f0min) === noteLabel(su.f0max) ? noteLabel(su.f0min) : noteLabel(su.f0min) + ' – ' + noteLabel(su.f0max))
    : '—';
  $('rpAvg').textContent = su.f0avg > 0 ? noteLabel(su.f0avg) + ' · ' + su.f0avg.toFixed(1) + ' Hz' : '—';
  $('rpVib').textContent = su.vib && su.vib.depth >= 8
    ? su.vib.rate.toFixed(1) + ' Hz · ±' + su.vib.depth.toFixed(0) + '¢'
    : '거의 없음';
  $('rpForm').textContent = su.f1 > 0
    ? Math.round(su.f1) + ' · ' + Math.round(su.f2) + ' · ' + Math.round(su.f3) + ' Hz'
    : '—';
  $('rpVowel').textContent = su.vowel ? '[' + su.vowel.sym + '] ' + su.vowel.kr + ' (' + Math.round(su.f1) + '/' + Math.round(su.f2) + ')' + (su.vowelConf ? ' · ' + Math.round(su.vowelConf * 100) + '%' : '') : '—';
  const rpRing = $('rpRing');
  if (rpRing) rpRing.textContent = su.ring != null ? (su.ring >= 0 ? '+' : '') + su.ring.toFixed(1) + ' dB' : '—';
  $('rpVtl').textContent = su.vtl > 0 ? su.vtl.toFixed(1) + ' cm' : '—';
  $('rpJitter').textContent = su.vib ? '±' + Math.max(1, su.vib.rough).toFixed(0) + '¢' : '—';
  $('rpDur').textContent = fmtTime(an.dur) + (su.voicedDur ? ' · 발성 ' + su.voicedDur.toFixed(1) + '초' : '');
  if (an.live) {
    const tag = S.live.active ? ' · LIVE' : ' · 정지';
    $('hudDur').textContent = tag;
    $('tlDur').textContent = tag;
  } else {
    $('hudDur').textContent = '/ ' + fmtTime(an.dur);
    $('tlDur').textContent = '/ ' + fmtTime(an.dur);
  }
  const note = $('reportNote');
  if (an.live) note.textContent = '실시간 마이크로 들은 최근 구간의 추정치입니다. 마이크를 끈 뒤에도 마지막 값이 남습니다.';
  else if (su.f0avg > 520) note.textContent = '높은 음역이라 포먼트 추정치는 참고용입니다. 값은 합성·분석 결과의 추정치입니다.';
  else if (an.trimmed) note.textContent = '앞 30초만 분석했습니다. 값은 합성·분석 결과의 추정치입니다.';
  else note.textContent = '값은 합성·분석 결과의 추정치입니다.';
}

/* ---------------- analysis pipeline entry ---------------- */
function setAnalysis(res, opts) {
  const o = opts || {};
  res.id = ++analysisId;
  if (!S.live.active && $('micStatus')) micStatus('idle');
  S.analysis = res;
  S.duration = res.dur;
  abuf = null;
  abufSrc = null;
  S.playhead = o.start != null ? clamp(o.start, 0, res.dur) : 0;
  S.lastF0 = res.summary.f0avg || 440;
  TL.cache = null;
  updateReport(res);
  updateBadges();
  drawTimeline();
  drawRange();
  if (o.play) play(); else { S.playing = false; stopNode(); syncTransport(); }
}

async function regenerate(opts) {
  const o = opts || {};
  if (S.live.active) stopMic({ silent: true });
  const my = ++S.genToken;
  S.busy = true;
  const btnLabel = $('btnSingLabel');
  const oldLabel = btnLabel.textContent;
  btnLabel.textContent = '분석 중…';
  showLoading('발성 합성 중');
  await tick();
  try {
    const samples = synthesize(S.sim);
    if (my !== S.genToken) return;
    showLoading('음높이·포먼트 분석 중');
    await tick();
    const res = await analyzeBuffer(samples, 44100, (p, label) => {
      if (my !== S.genToken) return;
      showLoading(label + ' ' + Math.round(p * 100) + '%');
    });
    if (my !== S.genToken) return;
    S.mode = 'sim';
    S.samples = samples;
    S.sr = 44100;
    const f0 = midiToFreq(S.sim.midi);
    setSourceChip('내장 데모 · ' + noteLabel(f0));
    setAnalysis(res, { play: !!o.play, start: o.start != null ? o.start : Math.min(0.9, res.dur * 0.45) });
    $('fileRow').hidden = true;
  } catch (err) {
    console.error(err);
  } finally {
    if (my === S.genToken) {
      S.busy = false;
      hideLoading();
      btnLabel.textContent = oldLabel;
    }
  }
}

let regenTimer = 0;
function scheduleRegen(play) {
  clearTimeout(regenTimer);
  regenTimer = setTimeout(() => {
    if (S.mode !== 'sim') { S.mode = 'sim'; }
    regenerate({ play });
  }, 120);
}

/* ---------------- file loading ---------------- */
function showFileMsg(text) {
  const el = $('fileName');
  el.textContent = text;
  $('fileRow').hidden = false;
}

async function loadFile(file) {
  if (!file) return;
  if (S.live.active) stopMic({ silent: true });
  const ctx = ensureCtx();
  if (!ctx) { showFileMsg('이 화면에서는 오디오 파일을 읽을 수 없습니다'); return; }
  const my = ++S.genToken;
  S.busy = true;
  showLoading('파일 읽는 중');
  $('fileName').textContent = file.name;
  $('fileRow').hidden = false;
  try {
    const buf = await file.arrayBuffer();
    const decoded = await new Promise((res, rej) => {
      ctx.decodeAudioData(buf.slice(0), res, rej);
    });
    if (my !== S.genToken) return;
    const ch = decoded.numberOfChannels;
    const n = decoded.length;
    const out = new Float32Array(n);
    for (let c = 0; c < ch; c++) {
      const d = decoded.getChannelData(c);
      for (let i = 0; i < n; i++) out[i] += d[i] / ch;
    }
    showLoading('음높이·포먼트 분석 중');
    const res = await analyzeBuffer(out, decoded.sampleRate, (p, label) => {
      if (my !== S.genToken) return;
      showLoading(label + ' ' + Math.round(p * 100) + '%');
    });
    if (my !== S.genToken) return;
    S.mode = 'file';
    S.samples = out;
    S.sr = decoded.sampleRate;
    setSourceChip('업로드 · ' + file.name.replace(/\.[^.]+$/, '').slice(0, 14));
    setAnalysis(res, { start: 0, play: false });
    showFileMsg(file.name);
    if (decoded.duration > MAX_DUR) {
      $('reportNote').textContent = '파일이 30초보다 길어 앞 30초만 분석했습니다.';
    }
  } catch (err) {
    console.error(err);
    showFileMsg('이 파일은 열 수 없습니다 · 다른 형식을 시도해 주세요');
  } finally {
    if (my === S.genToken) { S.busy = false; hideLoading(); }
  }
}

function saveWav() {
  if (!S.samples || S.mode === 'live') return;
  try {
    const blob = encodeWav(S.samples, S.sr, 'vocal');
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const f0 = S.mode === 'sim' ? midiToFreq(S.sim.midi) : (S.analysis && S.analysis.summary.f0avg) || 440;
    a.href = url;
    a.download = '성대발성랩_' + (S.mode === 'sim' ? VOWELS[S.sim.vowel].kr : '분석') + '_' + noteLabel(f0) + '.wav';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (e) { console.error(e); }
}

/* ============================================================
   Live microphone — asked only on tap, silent fallback
   ============================================================ */
const LIVE_SPAN = 10;
const LIVE_COLS = 320;
const LIVE_BINS = 129;
const LIVE_FMIN = 100;
const LIVE_FMAX = 4000;
const LIVE_SPEC_HZ = 16000 / 512;
const LIVE_ROWS = 180;
/* 이 정도 크기(-48 dBFS)만 들어와도 '소리 입력 중'으로 바로 반응한다 */
const INPUT_DB_THRESH = -48;
/* v6.0.1 — 방 소음만으로 '소리 입력 중'이라 말하지 않도록,
   학습한 소음 바닥보다 6dB 위일 때만 입력이 살아 있는 것으로 본다. */
function liveInputAlive(nowMs) {
  const L = S.live;
  if (!L.active || !L.inAt || (nowMs - L.inAt) >= INPUT_FRESH_MS) return false;
  const floorDb = 20 * Math.log10(Math.max(1e-7, L.noiseFloor || 0.004));
  return L.inDb > Math.max(INPUT_DB_THRESH, floorDb + 6);
}
/* 입력이 살아 있다고 볼 최근 시간 */
const INPUT_FRESH_MS = 320;
const MIC_HINT = '탭하면 마이크를 켭니다';
const MIC_BLOCKED = '미니앱 보안상 실시간 마이크는 차단되어 녹음 파일 업로드·시뮬레이터로 동작합니다. 실시간 마이크는 웹 링크에서 이용할 수 있습니다.';
const MIC_DENIED = '마이크 권한이 허용되지 않았습니다. 주소창의 마이크 권한을 허용으로 바꾼 뒤 다시 눌러 주세요.';
const MIC_FAIL = '실시간 마이크를 열 수 없습니다. 이 브라우저가 지원하지 않거나, 다른 앱이 마이크를 쓰고 있을 수 있습니다.';
const MIC_DEAD = '마이크는 켜졌는데 소리가 0으로 들어와요 · 화면을 한 번 탭하면 오디오가 다시 켜집니다';
const DSP_KEY = 'vtl.micdsp.v2';

/* 브라우저 잡음 억제·에코 캔슬 기본값.
   성악은 배음이 많고 저음이 길게 이어져, 억제 필터가 걸리면 통째로 무음 처리되는
   기기가 있다. 기본은 끄고, 필요하면 [🎙️ 잡음 억제] 버튼으로 켤 수 있게 한다. */
function micDspPref() {
  try {
    const p = JSON.parse(localStorage.getItem(DSP_KEY) || 'null');
    if (p && typeof p.ns === 'boolean') return { ns: p.ns, aec: !!p.aec };
  } catch (e) { /* storage unavailable */ }
  return { ns: false, aec: false };
}
function saveMicDspPref(p) {
  try { localStorage.setItem(DSP_KEY, JSON.stringify({ ns: !!p.ns, aec: !!p.aec })); } catch (e) { /* ignore */ }
}
function micDspButton() {
  const b = $('btnMsDsp');
  if (!b) return;
  const p = micDspPref();
  b.setAttribute('aria-pressed', p.ns ? 'true' : 'false');
  b.textContent = p.ns ? '🎙️ 잡음 억제 켬' : '🎙️ 잡음 억제 끔';
}
function toggleMicDsp() {
  const p = micDspPref();
  const next = { ns: !p.ns, aec: !p.ns };
  saveMicDspPref(next);
  micDspButton();
  calStatus(next.ns ? '잡음 억제를 켰어요 · 주변 소음은 줄지만 성악 저음·배음이 깎일 수 있어요' : '잡음 억제를 껐어요 · 내 목소리 배음과 저음이 그대로 들어옵니다');  if (S.live.active) startMic({ restart: true });
}
const LIVE_W8 = hamming(320);
const LIVE_W16 = hamming(512);

function inEmbeddedFrame() {
  try { return window.self !== window.top; } catch (e) { return true; }
}

/* 미니앱(iframe) 안에서는 getUserMedia가 보안 정책으로 막힌다.
   그때는 제한 안내 + 실제 <a href> 링크 버튼을 보여 준다(스크립트 이동은 차단됨). */
function bootEmbedded() {
  const blocked = inEmbeddedFrame() || !navigator.mediaDevices
    || typeof navigator.mediaDevices.getUserMedia !== 'function';
  if (!blocked) return;
  document.body.classList.add('is-embedded');
  for (const id of ['embedNote', 'camEmbed']) {
    const el = $(id);
    if (el) el.hidden = false;
  }
  if (!CAM.on) CAM.status = 'blocked';
  camNote('미니앱 안에서는 카메라·마이크가 제한돼요 · 아래 [🌐 웹에서 카메라·마이크 열기] 링크로 열면 바로 쓸 수 있어요', true);
  micStatus('blocked');
  camPaint();
}

function micStatus(kind) {
  const el = $('micStatus');
  if (!el) return;
  const warn = kind === 'blocked' || kind === 'denied' || kind === 'fail' || kind === 'dead';
  el.classList.toggle('show', warn);
  el.textContent = kind === 'blocked' ? MIC_BLOCKED
    : kind === 'denied' ? MIC_DENIED
      : kind === 'fail' ? MIC_FAIL
        : kind === 'dead' ? MIC_DEAD
          : kind === 'opening' ? '마이크 권한을 확인하는 중…'
            : kind === 'listening' ? '듣는 중 · 소리를 내면 바로 분석됩니다'
              : kind === 'paused' ? '마이크를 껐습니다 · 마지막 구간 값은 그대로 남습니다'
                : MIC_HINT;
}

function micButton(on) {
  const btn = $('btnMic');
  if (btn) {
    btn.classList.toggle('is-live', !!on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  const lab = $('btnMicLabel');
  if (lab) lab.textContent = on ? '분석 중지' : '실시간 분석 시작';
  const pb = $('btnPlay');
  if (pb) pb.disabled = false;
}

function emptyLive() {
  return {
    live: true, frames: [], fps: 20, nFrames: 0, dur: 0.1, durFull: 0.1, trimmed: false,
    wavePeaks: new Float32Array(0), waveHop: 640, spec: null,
    summary: { f0min: 0, f0max: 0, f0avg: 0, vib: null, f1: 0, f2: 0, f3: 0, vtl: 0, vowel: null, db: -60, voicedDur: 0, nVoiced: 0, h1h2: null, ring: null, bright: null, vowelKey: null, vowelConf: 0, scale: 0 },
  };
}

function liveReset() {
  const L = S.live;
  L.frames = [];
  L.hist = [];
  L.f0Hist = [];
  L.spec = new Float32Array(LIVE_COLS * LIVE_BINS);
  L.specT = new Float64Array(LIVE_COLS);
  L.specHead = 0;
  L.specCount = 0;
  L.specMax = -90;
  L.img = null;
  L.imgDirty = true;
  L.prevF = null;
  L.t0 = 0;
  L.now = 0;
  L.lastPumpAt = 0;
  L.tick = 0;
  L.minF0 = 0;
  L.maxF0 = 0;
  L.reg = 'M2';
  L.regHold = 0;
  L.summary = null;
  L.lastSummary = 0;
  L.lastReport = 0;
  L.noiseFloor = 0.002;
  L.nfLearnUntil = 0;
  L.nfLearnArr = null;
  L.nfLearnN = 0;
  L.voiceRun = 0;
  L.inDb = -120;
  L.inAt = 0;
  L.silentSince = 0;
  L.deadAudio = false;
  L.lastInputAt = 0;
  L.smooth = null;
  L.cal = null;
  L.runStart = 0;
  L.runEnd = 0;
  L.lastPhraseEnd = null;
  L.deadAnnounced = false;
  /* v5 — 정밀 음향 상태 */
  L.v5s = null;
  L.v5At = 0;
  L.noteMap = {};
  L.flows = { legato: null, recovery: null, prep: null, onset: null };
  L.flowAt = 0;
  L.onsetHist = [];
  L.recHist = [];
  L.prepHist = [];
  L.legatoHist = [];
  L.driftHist = [];
  L.specAvg = null;
  L.specAvgBinHz = 0;
  L.vibWave = null;
}

function stopMic(opts) {
  const o = opts || {};
  const L = S.live;
  if (typeof st55EndurFlush === 'function') { try { st55EndurFlush(); } catch (e55) { /* ignore */ } }
  micToken++;
  if (L.src) { try { L.src.disconnect(); } catch (e) { /* ignore */ } L.src = null; }
  if (L.hp) { try { L.hp.disconnect(); } catch (e) { /* ignore */ } L.hp = null; }
  if (L.lp) { try { L.lp.disconnect(); } catch (e) { /* ignore */ } L.lp = null; }
  if (L.analyser) { try { L.analyser.disconnect(); } catch (e) { /* ignore */ } L.analyser = null; }
  if (L.sink) { try { L.sink.disconnect(); } catch (e) { /* ignore */ } L.sink = null; }
  if (typeof st55MonitorDetach === 'function') st55MonitorDetach();
  if (L.stream) {
    try { L.stream.getTracks().forEach((t) => { t.onended = null; t.stop(); }); } catch (e) { /* ignore */ }
    L.stream = null;
  }
  const was = L.active;
  L.active = false;
  if (L.status === 'live') L.status = 'idle';
  micButton(false);
  if (!was) return;
  if (o.silent) { micStatus('idle'); return; }
  if (L.frames.length) {
    micStatus('paused');
    setSourceChip('마이크 정지 · ' + fmtTime(L.now));
    refreshLiveAnalysis(true);
    let coachShown = false;
    try { coachShown = coachReportShow(); } catch (e) { /* ignore */ }
    if (!coachShown) maybeSessionSummary();
    autoPhraseSummary();
  } else {
    micStatus(MIC_HINT);
    setSourceChip(S.mode === 'sim' ? '내장 데모' : S.sourceName);
  }
}

let micToken = 0;

async function startMic(opts) {
  const o = opts || {};
  const L = S.live;
  if (L.active && !o.restart) { stopMic(); return; }
  const md = navigator.mediaDevices;
  if (!md || typeof md.getUserMedia !== 'function') {
    L.status = 'failed';
    micStatus(inEmbeddedFrame() ? 'blocked' : 'fail');
    return;
  }
  const dsp = micDspPref();
  const useAec = o.aec === undefined ? !!dsp.aec : !!o.aec;
  const useNs = o.ns === undefined ? !!dsp.ns : !!o.ns;
  const my = ++micToken;
  armAudioUnlock();
  micStatus('opening');
  micButton(true);
  let stream = null;
  try {
    stream = await Promise.race([
      md.getUserMedia({
        audio: {
          /* 성악 분석에서는 브라우저 잡음 억제·에코 캔슬이 배음과 저음을 깎아
             소리를 통째로 무음 처리하는 기기가 있다. 기본은 끔, 필요하면 버튼으로 켠다. */
          echoCancellation: useAec,
          noiseSuppression: useNs,
          autoGainControl: false,
          channelCount: 1,
        },
      }),
      new Promise((_, rej) => setTimeout(() => rej(new Error('__timeout')), 9000)),
    ]);
  } catch (err) {
    if (my !== micToken) return;
    micButton(false);
    L.status = 'failed';
    const name = err && err.name ? err.name : '';
    const timeout = err && err.message === '__timeout';
    if (name === 'NotFoundError' || name === 'NotReadableError' || name === 'NotSupportedError' || timeout) {
      micStatus(inEmbeddedFrame() ? 'blocked' : 'fail');
    } else if (name === 'NotAllowedError' || name === 'SecurityError') {
      micStatus(inEmbeddedFrame() ? 'blocked' : 'denied');
    } else {
      micStatus(inEmbeddedFrame() ? 'blocked' : 'fail');
    }
    return;
  }
  if (my !== micToken) {
    try { stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ }
    return;
  }
  const ctx = await ensureCtxReady();
  if (!ctx) {
    try { stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ }
    L.status = 'failed';
    micButton(false);
    micStatus('fail');
    return;
  }
  let src = null, analyser = null, sink = null, hp = null, lp = null;
  try {
    src = ctx.createMediaStreamSource(stream);
    analyser = ctx.createAnalyser();
    /* v5: 8192-point FFT — 48kHz에서 5.9Hz 간격으로 저역 음정·배음이 갈라진다 */
    analyser.fftSize = 8192;
    analyser.smoothingTimeConstant = 0;
    /* 보컬 대역 정리: 70Hz 이하 럼블 제거 + 5kHz 위 치찰음/배경 잡음 완만하게 감쇠
       (2.5–3.5kHz 가수 포먼트는 영향을 거의 받지 않도록 12dB/oct·낮은 Q) */
    hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 70;
    hp.Q.value = 0.707;
    lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = 5000;
    lp.Q.value = 0.5;
    src.connect(hp);
    hp.connect(lp);
    lp.connect(analyser);
    sink = ctx.createGain();
    sink.gain.value = 0.0001;
    analyser.connect(sink);
    sink.connect(ctx.destination);
  } catch (e) {
    try { stream.getTracks().forEach((t) => t.stop()); } catch (err) { /* ignore */ }
    L.status = 'failed';
    micButton(false);
    micStatus('fail');
    return;
  }
  pause();
  liveReset();
  /* v6.0.1 — 첫 400ms 동안 방 소음 바닥을 학습한다(그동안은 무음으로 간주) */
  L.nfLearnUntil = performance.now() + 400;
  L.nfLearnArr = null;
  L.nfLearnN = 0;
  S.session = { events: [] };
  if (ctx.state !== 'running') { try { await ctx.resume(); } catch (e) { /* ignore */ } }
  L.stream = stream;
  L.aec = useAec;
  L.ns = useNs;
  L.audioState = ctx.state;
  L.silentSince = 0;
  L.deadAudio = false;
  L.inDb = -120;
  L.inAt = 0;
  L.src = src;
  L.hp = hp;
  L.lp = lp;
  L.specBuf = new Float32Array(analyser.frequencyBinCount);
  L.analyser = analyser;
  L.sink = sink;
  try { st55MonitorAttach(); } catch (e55) { /* ignore */ }
  L.buf = new Float32Array(analyser.fftSize);
  L.active = true;
  /* v6.2 — 세션 단위 집계 초기화(분석 중지 피드백) */
  POS.hist = []; POS.histAt = 0;
  SLS.count = { leak: 0, press: 0, flip: 0 };
  L.status = 'live';
  L.t0 = performance.now();
  L.now = 0;
  L.lastPumpAt = L.t0;
  L.lastPump = 0;
  S.mode = 'live';
  S.analysis = emptyLive();
  S.playhead = 0;
  S.duration = 0.1;
  S.dispF0 = 0;
  TL.cache = null;
  TL.hover = null;
  updateReport(S.analysis);
  updateBadges();
  drawTimeline();
  drawRange();
  syncTransport();
  micStatus('listening');
  micButton(true);
  const pb = $('btnPlay');
  if (pb) pb.disabled = true;
  setSourceChip('실시간 마이크');
  const row = $('fileRow');
  if (row) row.hidden = true;
  try {
    stream.getAudioTracks().forEach((t) => { t.onended = () => stopMic(); });
  } catch (e) { /* ignore */ }
}

/* least-squares-free single frame: pitch → count render table */
function tickLive(nowMs) {
  const L = S.live;
  if (!L.active || !L.analyser) return;
  if (nowMs - L.lastPump < 45) return;
  L.lastPump = nowMs;
  L.tick++;
  L.now += L.t0 ? Math.min(0.25, (nowMs - L.lastPumpAt) / 1000) : 0;
  L.lastPumpAt = nowMs;
  const sr = actx ? actx.sampleRate : 48000;
  L.analyser.getFloatTimeDomainData(L.buf);
  let sum = 0;
  for (let i = 0; i < L.buf.length; i++) sum += L.buf[i] * L.buf[i];
  /* v5.5 — 방·마이크 캘리브레이션에서 잰 입력 게인을 적용해 기기·거리 차를 맞춘다 */
  const rms = Math.sqrt(sum / L.buf.length) * (L.inputGain || 1);
  /* v6.1 — 립트릴용 240Hz RMS 포락선 누적 (같은 시간영역 버퍼에서) */
  try { trillFeed(L, L.buf, sr); } catch (e) { /* ignore */ }

  /* 입력 신호 계기 — 음정이 잡히기 전에도 "내 소리가 들어오고 있다"를 바로 보여 준다 */
  const inDb = 20 * Math.log10(Math.max(1e-7, rms));
  L.inDb = inDb;
  L.inAt = nowMs;
  if (inDb > INPUT_DB_THRESH) L.lastInputAt = nowMs;
  if (rms < 1e-5) {
    if (!L.silentSince) L.silentSince = nowMs;
    L.deadAudio = (nowMs - L.silentSince) > 1500;
    if (L.deadAudio && !L.deadAnnounced) {
      L.deadAnnounced = true;
      micStatus('dead');
    }
  } else {
    if (L.deadAnnounced) { L.deadAnnounced = false; micStatus('listening'); }
    L.silentSince = 0;
    L.deadAudio = false;
  }

  /* adaptive noise floor: tracked from quiet stretches, so room noise and
     consonants are not read as a vowel. Speech needs ~2.4x the floor.
     v6.0.1 — 마이크를 켠 첫 400ms에 방 소음 바닥을 빠르게 학습한다. 예전에는
     0.002에서 몇 분에 걸쳐 조금씩만 올라가서, Z 폴드의 방 소음(-42~-36dBFS)만으로도
     하루 종일 '발성 중'으로 오인됐다. */
  if (!L.noiseFloor) L.noiseFloor = 0.004;
  if (L.nfLearnUntil && nowMs < L.nfLearnUntil) {
    /* 학습 구간: 프레임별 rms를 모아 중간값을 방 소음 바닥으로 삼는다.
       (마이크 시작 직후 몇 프레임의 디지털 무음에 바닥이 끌려가지 않도록 최소값 대신 중간값) */
    if (rms > 1e-5) {
      if (!L.nfLearnArr) L.nfLearnArr = [];
      if (L.nfLearnArr.length < 24) L.nfLearnArr.push(rms);
      if (L.nfLearnArr.length >= 3) {
        const med = median(L.nfLearnArr.slice());
        L.noiseFloor = clamp(med * 1.12, 0.0008, 0.02);
      }
    }
    L.nfLearnN = (L.nfLearnN || 0) + 1;
  } else {
    if (L.nfLearnUntil) {
      /* 학습 종료 — 방 소음 바닥을 확정하고, 이후에는 비발성 구간에서만 아주 천천히 따라간다 */
      L.nfLearnUntil = 0;
      if (L.nfLearnArr && L.nfLearnArr.length >= 3) {
        L.noiseFloor = clamp(median(L.nfLearnArr.slice()) * 1.12, 0.0008, 0.02);
      }
      L.nfLearnArr = null;
    }
    if (rms < L.noiseFloor * 2.5) L.noiseFloor = L.noiseFloor * 0.92 + rms * 0.08;
    else if (rms < L.noiseFloor * 4) L.noiseFloor = Math.min(L.noiseFloor * 1.0004 + 1e-7, 0.02);
    L.noiseFloor = clamp(L.noiseFloor, 0.0008, 0.02);
  }
  const gate = Math.max(0.0045, L.noiseFloor * (L.gateMul || 2.4));
  /* 배경음 대비 신호비(SNR) — 반주·환경 소음이 섞여도 이 선을 넘어야 발성으로 본다.
     부드러운 가성·시작음을 놓치지 않도록 예전 9dB에서 5.5dB로 낮춰다. */
  const snr = 20 * Math.log10(Math.max(1e-7, rms) / Math.max(1e-7, L.noiseFloor));
  const strong = rms > gate && snr > 5.5;

  const ds = resample(L.buf, sr, 16000);
  const W = 512;
  const off = Math.max(0, ds.length - W);
  let f0 = 0, conf = 0, tonal = null;
  if (strong) {
    const y = trackPitch(ds, off, W, 16000, 60, 1250);
    if (y.clarity > 0.4) { f0 = y.f0; conf = y.clarity; }
  }
  /* v5: 스펙트럼은 한 번만 읽어 음조 판정·정밀 지표·그래프가 함께 쓴다 */
  let specBinHz = 0;
  if (strong && L.specBuf && L.analyser) {
    try {
      L.analyser.getFloatFrequencyData(L.specBuf);
      specBinHz = sr / L.analyser.fftSize;
    } catch (e) { specBinHz = 0; }
  }
  /* 배음 일관성: f0(또는 2f0) 근처에 뚜렷한 음조 피크가 있는지 확인해 잡음·잔향을 걸러 낸다 */
  if (f0 > 0 && specBinHz > 0) {
    try {
      const binHz = specBinHz;
      const n = L.specBuf.length;
      const peak = (f) => {
        let mx = -160;
        const lo = Math.max(1, Math.floor(f * 0.94 / binHz));
        const hi = Math.min(n - 1, Math.ceil(f * 1.06 / binHz));
        for (let b = lo; b <= hi; b++) mx = Math.max(mx, L.specBuf[b]);
        return mx;
      };
      const bandDb = (loF, hiF) => {
        let sum = 0, cnt = 0;
        const lo = Math.max(1, Math.floor(loF / binHz));
        const hi = Math.min(n - 1, Math.ceil(hiF / binHz));
        for (let b = lo; b <= hi; b++) { sum += L.specBuf[b]; cnt++; }
        return cnt ? sum / cnt : -120;
      };
      const base = bandDb(250, 2000);
      const p1 = peak(f0);
      const p2 = f0 * 2 < 3800 ? peak(f0 * 2) : null;
      tonal = Math.max(p1, p2 == null ? -160 : p2) - base;
      if (tonal < 6 || (p2 != null && p2 - base < 0.5)) { f0 = 0; conf = 0; }
    } catch (e) { /* 스펙트럼을 못 읽으면 기존 판정을 유지 */ }
  }
  L.snr = snr;
  L.tonal = tonal;

  /* v6.3 — 한 옥타브 낮게 잡는 서브하모닉 오류 보정 (근거가 뚜렷할 때만) */
  if (f0 > 0 && specBinHz > 0 && L.specBuf) {
    const og = octaveDownGuard(f0, L.specBuf, specBinHz);
    if (og.fixed) {
      L.octFix = { from: +f0.toFixed(1), to: +og.f0.toFixed(1), oddEven: +og.od.toFixed(1), at: Math.round(L.now * 1000) / 1000 };
      L.octFixedN = (L.octFixedN || 0) + 1;
      f0 = og.f0;
    }
  }

  if (f0 > 0) {
    L.f0Hist.push(f0);
    if (L.f0Hist.length > 3) L.f0Hist.shift();
    const m = median(L.f0Hist);
    if (Math.abs(1200 * Math.log2(m / f0)) > 60) { f0 = m; conf *= 0.9; }
  } else {
    L.f0Hist = [];
  }

  /* voiced gate: two clean voiced frames in a row before formants are read,
     so breath noise, silence and consonants never scramble the vowel */
  const voiced = f0 > 0 && conf >= 0.42 && rms > gate * 1.15 && snr > 5.5;
  L.voiceRun = voiced ? Math.min(40, L.voiceRun + 1) : 0;
  const reliable = voiced && L.voiceRun >= 2;

  let fit = null;
  if (reliable && (L.tick % 2 === 0 || !L.smooth)) fit = liveFormants(ds, f0);
  if (fit) {
    if (!L.smooth) {
      L.smooth = { f1: fit.f1, f2: fit.f2, f3: fit.f3, scale: fit.scale, conf: fit.conf, key: fit.key };
    } else {
      const k = 0.45;
      L.smooth.f1 = lerp(L.smooth.f1, fit.f1, k);
      L.smooth.f2 = lerp(L.smooth.f2, fit.f2, k);
      L.smooth.f3 = lerp(L.smooth.f3, fit.f3, k);
      L.smooth.scale = lerp(L.smooth.scale, fit.scale, 0.18);
      L.smooth.conf = lerp(L.smooth.conf, fit.conf, 0.3);
      if (fit.conf > 0.35 || fit.key === L.smooth.key) L.smooth.key = fit.key;
    }
    L.prevF = fit;
    if (L.cal && fit.conf > 0.2) L.cal.samples.push({ scale: fit.scale, f1: fit.f1, f2: fit.f2, t: L.now });
  }
  const held = !fit;
  let f1 = 0, f2 = 0, f3 = 0, vkey = null, vconf = 0, vscale = 0;
  if (L.smooth) {
    f1 = L.smooth.f1; f2 = L.smooth.f2; f3 = L.smooth.f3;
    vkey = L.smooth.key; vconf = L.smooth.conf; vscale = L.smooth.scale;
  } else if (L.prevF) {
    f1 = L.prevF.f1; f2 = L.prevF.f2; f3 = L.prevF.f3;
    vkey = L.prevF.key; vconf = L.prevF.conf; vscale = L.prevF.scale;
  }
  if (!voiced) { f1 = 0; f2 = 0; f3 = 0; }
  if (L.cal && ((L.now - L.cal.t0 >= 1.0 && L.cal.samples.length >= 4) || L.now - L.cal.t0 >= 2.0)) finishCalibration();

  const tilt = f0 > 0 && voiced ? harmonicTilt(ds, 16000, f0) : { bright: -32, h1h2: null, ring: null };

  /* v5 — 정밀 음향 추정치 (한 프레임). EMA(τ≈0.32s)로 부드럽게 하되 즉각 반응은 유지 */
  let v5 = null;
  const vT = voiceType();
  const f0Usable = f0 >= vT.f0Lo * 0.72 && f0 <= vT.f0Hi * 1.35;
  if (reliable && f0Usable && specBinHz > 0 && L.envRaw && L.envAt && L.now - L.envAt < 0.45) {
    const addR = clamp(0.5 - (tilt.h1h2 == null ? 4 : tilt.h1h2) / 42, 0, 1);
    const raw = v5Measure({
      spec: L.specBuf, binHz: specBinHz, n: L.specBuf.length,
      f0, f1, f2, f3, env: L.envRaw, h1h2: tilt.h1h2, bright: tilt.bright,
      add: addR, stretch: stretchOf(f0), vkey, scale: L.smooth ? L.smooth.scale : 0,
    });
    const SMOOTH_KEYS = ['nasal', 'cq', 'palatal', 'focusRaw', 'ct', 'ta', 'contact', 'sf', 'dark', 'tw', 'hiRatio', 'lowc', 'coverN'];
    if (!L.v5s) {
      L.v5s = {};
      for (const key of SMOOTH_KEYS) L.v5s[key] = raw[key];
      L.v5s.h = raw.h;
    } else {
      const dtv = L.v5At ? clamp((nowMs - L.v5At) / 1000, 0.02, 0.3) : 0.05;
      const a = 1 - Math.exp(-dtv / 0.32);
      for (const key of SMOOTH_KEYS) {
        if (typeof raw[key] === 'number' && isFinite(raw[key])) L.v5s[key] = lerp(L.v5s[key], raw[key], a);
      }
      L.v5s.h = raw.h;
    }
    L.v5At = nowMs;
    v5 = raw;
    L.v5raw = raw;
  }
  /* 스펙트럼 평균 — 실시간 스펙트럼 카드와 목표 공명대 비중 */
  if (specBinHz > 0 && L.specBuf) {
    if (!L.specAvg || L.specAvg.length !== L.specBuf.length) {
      L.specAvg = new Float32Array(L.specBuf.length);
      L.specAvg.set(L.specBuf);
    } else {
      for (let i = 0; i < L.specAvg.length; i++) L.specAvg[i] += (L.specBuf[i] - L.specAvg[i]) * 0.22;
    }
    L.specAvgBinHz = specBinHz;
  }
  /* ⑥ 빠사지오 지도 — 음정(반음)별 평균 CQ·비음·CT/TA */
  if (f0 > 0 && f0Usable && L.v5s) {
    const mi = Math.round(freqToMidi(f0));
    if (mi >= 30 && mi <= 96) {
      const m = L.noteMap[mi] || (L.noteMap[mi] = { n: 0, cq: 0, nasal: 0, ct: 0, ta: 0, f1: 0, f2: 0 });
      const a = m.n ? 0.16 : 1;
      m.cq += (L.v5s.cq - m.cq) * a;
      m.nasal += (L.v5s.nasal - m.nasal) * a;
      m.ct += (L.v5s.ct - m.ct) * a;
      m.ta += (L.v5s.ta - m.ta) * a;
      if (f1 > 0) m.f1 += (f1 - m.f1) * a;
      if (f2 > 0) m.f2 += (f2 - m.f2) * a;
      m.n++;
    }
  }
  /* ③ 음정 편차 띠 — 가장 가까운 반음 대비 cent */
  if (f0 > 0 && f0Usable) {
    const c = 1200 * Math.log2(f0 / midiToFreq(Math.round(freqToMidi(f0))));
    L.driftHist.push({ t: L.now, c });
    while (L.driftHist.length > 260) L.driftHist.shift();
  }

  /* v7.0 — 소리의 전방 배출(2.2–4kHz vs 800–2kHz)과 스펙트럼 무게중심 */
  let fwd7 = null, cent7 = null;
  if (specBinHz > 0 && L.specBuf && f0 > 0 && reliable) {
    try {
      const hiB = specBandDb(L.specBuf, specBinHz, 2200, 4000, L.specBuf.length);
      const midB = specBandDb(L.specBuf, specBinHz, 800, 2000, L.specBuf.length);
      if (hiB > -110 && midB > -110) fwd7 = hiB - midB;
      let wsum = 0, psum = 0;
      const nb = L.specBuf.length;
      const b0 = Math.max(2, Math.floor(120 / specBinHz));
      const b1 = Math.min(nb - 2, Math.floor(6000 / specBinHz));
      for (let b = b0; b <= b1; b++) {
        const pw = Math.pow(10, L.specBuf[b] / 10);
        wsum += pw * b * specBinHz;
        psum += pw;
      }
      if (psum > 0) cent7 = wsum / psum;
    } catch (eV7) { /* ignore */ }
  }

  const frame = {
    t: L.now, f0, conf, level: rms,
    fwd: fwd7, cent: cent7,
    f1, f2, f3,
    bright: tilt.bright, h1h2: tilt.h1h2, ring: tilt.ring,
    vkey, vconf, vscale, voiced: reliable, held,
    rel: reliable ? clamp(0.3 + 0.7 * vconf, 0, 1) : 0,
    /* v5 — 스캔(레가토·자음 복귀·어택·예비 호흡)이 쓰는 프레임 값 */
    cq: reliable && L.v5s ? L.v5s.cq : null,
    nasal: reliable && L.v5s ? L.v5s.nasal : null,
    ct: reliable && L.v5s ? L.v5s.ct : null,
    ta: reliable && L.v5s ? L.v5s.ta : null,
    palatal: reliable && L.v5s ? L.v5s.palatal : null,
    focus: reliable && L.v5s ? L.v5s.focusRaw : null,
    lowc: reliable && L.v5s ? L.v5s.lowc : null,
    snr,
    pitch: CAM.sm ? CAM.sm.pitch : null,
    yaw: CAM.sm ? CAM.sm.yaw : null,
    roll: CAM.sm ? CAM.sm.roll : null,
    camOk: !!(CAM.on && CAM.faceAt && nowMs - CAM.faceAt < camFreshMs()),
  };
  frame.reg = stableRegister(frame);
  L.frames.push(frame);
  try { st55FrameHook(frame); } catch (e55) { /* ignore */ }
  if (L.frames.length > 900) L.frames.shift();
  if (f0 > 0) {
    if (!L.minF0 || f0 < L.minF0) L.minF0 = f0;
    if (f0 > L.maxF0) L.maxF0 = f0;
  }
  liveColumn(ds);
  refreshLiveAnalysis(false);
  if (nowMs - L.lastReport > 240) {
    L.lastReport = nowMs;
    if (S.analysis && S.analysis.live) updateReport(S.analysis);
  }
}

function stableRegister(frame) {
  const L = S.live;
  const g = registerGuess(frame.f0, frame.bright, frame.h1h2);
  if (g === L.reg) { L.regHold = 0; return g; }
  L.regHold++;
  if (L.regHold >= 4) { L.reg = g; L.regHold = 0; }
  return L.reg;
}

function liveFormants(ds16, f0) {
  const L = S.live;
  const ds8 = resample(ds16, 16000, 8000);
  if (ds8.length < 320) return null;
  const pe8 = new Float32Array(ds8.length);
  pe8[0] = ds8[0] || 0;
  for (let i = 1; i < ds8.length; i++) pe8[i] = ds8[i] - 0.97 * ds8[i - 1];
  const fW = 320;
  const off8 = Math.max(0, pe8.length - fW);
  const seg8 = L.seg8 || (L.seg8 = new Float32Array(fW));
  for (let k = 0; k < fW; k++) seg8[k] = (pe8[off8 + k] || 0) * LIVE_W8[k];
  const a = lpcCoeffs(seg8, 14);
  if (!a) return null;
  const env = L.envRaw || (L.envRaw = new Float32Array(ENV_N));
  lpcEnvelope(a, ENV_FREQS, 8000, env);
  L.envAt = L.now;
  const prior = S.cal.locked ? tractScale() : voiceType().tract;
  const lambda = S.cal.locked ? 3.2 : 1.2;
  return fitVowelEnvelope(env, prior, lambda);
}

function harmonicTilt(ds, sr, f0) {
  const N = 1024;
  if (!f0 || ds.length < N) return { bright: -30, h1h2: null, ring: null };
  const re = new Float64Array(N), im = new Float64Array(N);
  const w = hamming(N);
  const off = ds.length - N;
  for (let i = 0; i < N; i++) re[i] = (ds[off + i] || 0) * w[i];
  fft(re, im);
  const binHz = sr / N;
  let lo = 0, hi = 0, ringHi = 0, ringLo = 0;
  for (let b = 1; b < N / 2; b++) {
    const f = b * binHz;
    const m = re[b] * re[b] + im[b] * im[b];
    if (f <= 1000) lo += m;
    if (f >= 2000 && f <= 4000) hi += m;
    if (f >= 2500 && f <= 3500) ringHi += m;
    if (f >= 500 && f <= 1500) ringLo += m;
  }
  const bright = 10 * Math.log10((hi + 1e-12) / (lo + 1e-12));
  const ring = 10 * Math.log10((ringHi + 1e-12) / (ringLo + 1e-12));
  const peak = (f) => {
    let best = 0;
    const b0 = Math.max(1, Math.round(f / binHz));
    for (let b = b0 - 1; b <= b0 + 1; b++) {
      if (b < 1 || b >= N / 2) continue;
      const m = Math.hypot(re[b], im[b]);
      if (m > best) best = m;
    }
    return best;
  };
  let h1h2 = null;
  if (f0 * 2 < (N / 2 - 2) * binHz) {
    const a1 = peak(f0), a2 = peak(f0 * 2);
    if (a1 > 0 && a2 > 0) h1h2 = clamp(20 * Math.log10(a1 / a2), -30, 40);
  }
  return { bright, h1h2, ring };
}

function liveColumn(ds16) {
  const L = S.live;
  if (ds16.length < 512) return;
  const re = new Float64Array(512), im = new Float64Array(512);
  const off = ds16.length - 512;
  for (let i = 0; i < 512; i++) re[i] = (ds16[off + i] || 0) * LIVE_W16[i];
  fft(re, im);
  const head = L.specHead;
  for (let b = 0; b < LIVE_BINS; b++) {
    const mag = Math.hypot(re[b], im[b]);
    const db = 20 * Math.log10(mag / 128 + 1e-9);
    L.spec[head * LIVE_BINS + b] = db;
    if (db > L.specMax) L.specMax = db;
  }
  L.specMax = Math.max(L.specMax - 0.15, -50);
  L.specT[head] = L.now;
  L.specHead = (head + 1) % LIVE_COLS;
  L.specCount = Math.min(LIVE_COLS, L.specCount + 1);
  L.imgDirty = true;
}

function refreshLiveAnalysis(force) {
  const L = S.live;
  if (!L.frames.length) return;
  const an = S.analysis && S.analysis.live ? S.analysis : emptyLive();
  if (force || L.now - L.lastSummary >= 0.18 || !L.summary) {
    L.lastSummary = L.now;
    L.summary = liveSummary();
  }
  an.frames = L.frames;
  an.nFrames = L.frames.length;
  an.dur = Math.max(0.1, L.now);
  an.durFull = an.dur;
  an.summary = L.summary || emptyLive().summary;
  S.analysis = an;
  if (L.active) {
    S.playhead = L.now;
    S.duration = an.dur;
  }
}

function liveSummary() {
  const L = S.live;
  const fr = L.frames;
  if (!fr.length) return emptyLive().summary;
  const now = L.now;
  const recent = fr.filter((f) => f.t > now - 8);
  const voiced = recent.filter((f) => f.f0 > 0 && f.conf > 0.38);
  const allVoiced = fr.filter((f) => f.f0 > 0 && f.conf > 0.38);
  const n = fr.length;
  const fps = n > 1 && fr[n - 1].t > fr[0].t ? (n - 1) / (fr[n - 1].t - fr[0].t) : 20;
  const formFrames = recent.filter((f) => f.f1 > 150 && f.f2 > f.f1 && f.f3 > f.f2);
  const mf = (key) => (formFrames.length ? median(formFrames.map((f) => f[key])) : 0);
  const f1 = mf('f1'), f2 = mf('f2'), f3 = mf('f3');
  const levels = recent.map((f) => f.level).filter((v) => v > 0.0005);
  const hs = recent.filter((f) => f.h1h2 != null).map((f) => f.h1h2);
  const rings = recent.filter((f) => f.ring != null && isFinite(f.ring)).map((f) => f.ring);
  const fitFrames = recent.filter((f) => f.voiced && f.vkey && f.vconf > 0.2);
  const brs = recent.filter((f) => f.bright != null && isFinite(f.bright)).map((f) => f.bright);
  const counts = {};
  for (const f of fitFrames) counts[f.vkey] = (counts[f.vkey] || 0) + 1;
  let vkey = null;
  for (const k in counts) if (!vkey || counts[k] > counts[vkey]) vkey = k;
  let vib = null;
  const gaps = [];
  for (let i = 1; i < recent.length; i++) gaps.push(recent[i].t - recent[i - 1].t);
  const gapMed = gaps.length ? median(gaps) : 0;
  const gapMad = gaps.length ? median(gaps.map((d) => Math.abs(d - gapMed))) : 0;
  const regular = gapMed > 0.02; // vibratoScan tolerates irregular spacing
  void gapMad;
  if (regular && recent.length >= 18) {
    const vv = recent.filter((f) => f.t > now - 2.0 && f.f0 > 0 && f.conf > 0.4);
    const v = vv.length >= 16 ? v5Vibrato(vv) : null;
    if (v && v.depth < 400 && v.rate < 15) vib = v;
  }
  let vtl = 0;
  if (f1 > 0 && f2 > 0 && f3 > 0) {
    vtl = (35000 / (4 * f1) + (3 * 35000) / (4 * f2) + (5 * 35000) / (4 * f3)) / 3;
  }
  return {
    f0min: allVoiced.length ? Math.min(...allVoiced.map((f) => f.f0)) : 0,
    f0max: allVoiced.length ? Math.max(...allVoiced.map((f) => f.f0)) : 0,
    f0avg: voiced.length ? voiced.reduce((s, f) => s + f.f0, 0) / voiced.length : 0,
    vib,
    f1, f2, f3, vtl,
    vowel: vkey ? { key: vkey, ...(TGT[vkey] || VOWELS[vkey]), dist: 0 } : (f1 > 0 && f2 > 0 ? nearestVowel(f1, f2) : null),
    vowelKey: vkey,
    vowelConf: fitFrames.length ? median(fitFrames.map((f) => f.vconf)) : 0,
    scale: fitFrames.length ? median(fitFrames.map((f) => f.vscale)) : 0,
    ring: rings.length >= 3 ? median(rings) : null,
    bright: brs.length >= 3 ? median(brs) : null,
    db: levels.length ? 20 * Math.log10(median(levels)) : -60,
    voicedDur: voiced.length / fps,
    nVoiced: voiced.length,
    h1h2: hs.length >= 3 ? median(hs) : null,
  };
}

/* v5 — 프레임 배열에서 흐름 이벤트를 스캔한다 (레가토·자음 복귀·어택·예비 호흡)
   실시간 상태 기계 대신 최근 8초를 다시 읽으므로, 프레임이 드문 기기에서도 놓치지 않는다. */
function v5ScanFlows() {
  const L = S.live;
  const fr = L.frames;
  if (fr.length < 8) return;
  const win = fr.slice(Math.max(0, fr.length - 220));
  const voicedAt = (f) => !!(f && f.f0 > 0 && f.conf > 0.4);
  const cqAt = (f) => !!(f && f.cq != null);
  const pushOnce = (arr, item, max) => {
    if (arr.some((x) => Math.abs(x.t - item.t) < 0.45)) return false;
    arr.push(item);
    while (arr.length > max) arr.shift();
    return true;
  };

  for (let i = 1; i < win.length; i++) {
    const f = win[i], p = win[i - 1];

    /* ③ 온셋: 무성 → 유성 */
    if (voicedAt(f) && !voicedAt(p)) {
      const onFrames = win.filter((x) => x.t >= f.t - 0.03 && x.t <= f.t + 0.2);
      if (onFrames.length >= 2) {
        const cls = v5OnsetClass(onFrames);
        if (cls) pushOnce(L.onsetHist, { t: f.t, ...cls }, 6);
      }
    }

    /* ① 레가토: 모음이 바뀌는 순간 전후 200ms의 접촉·포먼트 연속성.
       전환 프레임이 무성/저신뢰일 수 있어 6프레임(≈0.27s) 간격으로 모음이 달라진 지점을 찾는다. */
    const p6 = win[i - 6];
    if (p6 && f.f0 > 0 && p6.f0 > 0 && f.vkey && p6.vkey && f.vkey !== p6.vkey && f.vconf > 0.15 && p6.vconf > 0.15) {
      const tm = win[Math.max(0, i - 3)].t;
      const pre = win.filter((x) => x.t >= tm - 0.2 && x.t < tm && x.f0 > 0);
      const post = win.filter((x) => x.t >= tm && x.t <= tm + 0.2 && x.f0 > 0);
      if (pre.length >= 2 && post.length >= 2) {
        const pc = pre.filter((x) => x.cq != null).map((x) => x.cq);
        const qc = post.filter((x) => x.cq != null).map((x) => x.cq);
        const cqDelta = pc.length && qc.length ? Math.abs(median(pc) - median(qc)) : 0;
        const all = pre.concat(post).filter((x) => x.f2 > 0);
        let f2jump = 0;
        for (let k = 1; k < all.length; k++) f2jump = Math.max(f2jump, Math.abs(all[k].f2 - all[k - 1].f2));
        const near = win.filter((x) => Math.abs(x.t - tm) <= 0.09);
        const gapN = near.filter((x) => !voicedAt(x)).length;        const pl = median(pre.map((x) => x.level).filter((x) => x > 0));
        const minL = Math.min.apply(null, all.map((x) => x.level).filter((x) => x > 0));
        const dip = pl > 0 ? 1 - minL / pl : 0;
        const score = Math.round(clamp(100 - Math.min(30, cqDelta * 1.8) - Math.min(26, Math.max(0, f2jump - 110) / 6) - gapN * 11 - Math.min(20, Math.max(0, dip - 0.25) * 55), 0, 100));
        pushOnce(L.legatoHist, {
          t: tm, score, cqDelta, f2jump: Math.round(f2jump), gapN, dip,
          from: p6.vkey, to: f.vkey,
          label: score >= 75 ? '한 줄기로 이어짐' : score >= 50 ? '살짝 끊김' : '전환 순간 접촉/공명 단절',
        }, 5);
      }
    }
  }

  /* ② 예비 호흡: 0.4초 이상 무성 구간 → 유성 시작 */
  let s = -1;
  for (let i = 0; i <= win.length; i++) {
    const isV = i < win.length && !voicedAt(win[i]);
    if (isV && s < 0) s = i;
    if (!isV && s >= 0) {
      const e = i;
      const dur = win[Math.max(s, e - 1)].t - win[s].t;
      if (dur >= 0.38 && e < win.length && voicedAt(win[e])) {
        const before = win[Math.max(0, e - 1)];
        const after = win[e];
        const camMove = (before.pitch != null && after.pitch != null)
          ? Math.abs(after.pitch - before.pitch) + 0.4 * Math.abs((after.yaw || 0) - (before.yaw || 0)) + 0.4 * Math.abs((after.roll || 0) - (before.roll || 0))
          : null;
        const gap = win.slice(s, e).map((x) => x.level).filter((x) => x > 0);
        const last4 = gap.slice(-4);
        const gMed = gap.length ? median(gap) : 0;
        const spike = last4.length && gMed > 0 ? 20 * Math.log10(Math.max.apply(null, last4) / gMed) : 0;
        let type = 'normal', label = '무난한 예비 호흡', tone = 'good';
        let msg = '들숨이 짧지도 길지도 않게 들어갔어요 · 이 감각을 유지';
        if ((camMove != null && camMove >= 3.5) || dur < 0.45 || spike > 7) {
          type = 'shallow'; label = '턱/고개 들림·얕은 들이쉼'; tone = 'warn';
          msg = (camMove != null && camMove >= 3.5)
            ? '들숨 때 고개·턱이 들렸어요 · 시선은 정면, 턱은 살짝 당기고 갈비를 옆으로 열어 조용히 들이쉬세요'
            : '들숨이 짧거나 목으로 급하게 들어갔어요 · 0.6초 정도 코로 조용히 채운 뒤 시작하세요';
        } else if (camMove == null) {
          type = 'normal'; label = '무난한 예비 호흡 (카메라 꺼짐)'; tone = 'soft';
          msg = '카메라를 켜면 들숨 때 고개·턱 움직임까지 함께 봅니다';
        }
        pushOnce(L.prepHist, { t: after.t, type, label, tone, msg, dur, camMove, spike, note: noteLabel(after.f0) }, 5);
      }
      s = -1;
    }
  }

  /* ④ 자음·무성 구간 뒤 복귀 시간 — CQ가 끊긴 구간(0.06–0.35s)을 기준으로 */
  s = -1;
  for (let i = 0; i < win.length; i++) {
    const isU = !cqAt(win[i]);
    if (isU && s < 0 && i > 0 && cqAt(win[i - 1])) s = i;
    if (!isU && s >= 0) {
      const e = i;
      const dur = win[e - 1].t - win[s].t;
      if (dur >= 0.06 && dur <= 0.35 && e > 1) {
        const rec = v5Recovery(win, s, e);
        if (rec) pushOnce(L.recHist, { t: win[e].t, ...rec, gap: Math.round(dur * 1000) }, 5);
      }
      s = -1;
    }
  }

  const lastOf = (arr) => (arr && arr.length ? arr[arr.length - 1] : null);
  const avg = (arr, key) => (arr && arr.length ? Math.round(arr.slice(-4).reduce((a, x) => a + x[key], 0) / Math.min(4, arr.length)) : null);
  L.flows = {
    onset: lastOf(L.onsetHist),
    prep: lastOf(L.prepHist),
    recovery: lastOf(L.recHist),
    legato: lastOf(L.legatoHist),
    legatoAvg: avg(L.legatoHist, 'score'),
    recoveryAvg: avg(L.recHist, 'ms'),
    onsetBalanced: L.onsetHist.slice(-5).filter((x) => x.key === 'balanced').length,
  };
  L.flowAt = performance.now();
}

function buildLiveImage() {
  const L = S.live;
  const c = L.img || document.createElement('canvas');
  c.width = Math.max(1, L.specCount);
  c.height = LIVE_ROWS;
  const ig = c.getContext('2d');
  const idt = ig.createImageData(c.width, LIVE_ROWS);
  const d = idt.data;
  const floor = L.specMax - 58;
  const range = Math.max(1, L.specMax - floor);
  const start = (L.specHead - L.specCount + LIVE_COLS) % LIVE_COLS;
  for (let x = 0; x < c.width; x++) {
    const col = (start + x) % LIVE_COLS;
    for (let r = 0; r < LIVE_ROWS; r++) {
      const f = LIVE_FMIN * Math.pow(LIVE_FMAX / LIVE_FMIN, 1 - r / (LIVE_ROWS - 1));
      const b = clamp(Math.round(f / LIVE_SPEC_HZ), 0, LIVE_BINS - 1);
      let v = (L.spec[col * LIVE_BINS + b] - floor) / range;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      v = Math.pow(v, 0.82);
      const idx = (v * 255) | 0;
      const o = (r * c.width + x) * 4;
      d[o] = SPEC_LUT[idx * 3];
      d[o + 1] = SPEC_LUT[idx * 3 + 1];
      d[o + 2] = SPEC_LUT[idx * 3 + 2];
      d[o + 3] = 255;
    }
  }
  ig.putImageData(idt, 0, 0);
  L.img = c;
  L.imgDirty = false;
}

function drawLiveTimeline() {
  const cv = $('timelineCanvas');
  if (!cv) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  const L = S.live;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.92)';
  g.fillRect(0, 0, w, h);
  const pad = 8, top = 26, bottom = 20;
  const H = Math.max(40, h - top - bottom);
  const IW = w - pad * 2;
  const logMin = Math.log(LIVE_FMIN), logSpan = Math.log(LIVE_FMAX / LIVE_FMIN);
  const yOf = (f) => top + H - ((Math.log(clamp(f, LIVE_FMIN, LIVE_FMAX)) - logMin) / logSpan) * H;
  g.font = '9px "JetBrains Mono", monospace';
  g.textBaseline = 'middle';
  for (const f of [250, 500, 1000, 2000, 4000]) {
    const y = yOf(f);
    if (y < top + 2 || y > top + H - 2) continue;
    g.strokeStyle = 'rgba(255,255,255,0.07)';
    g.beginPath(); g.moveTo(pad, y); g.lineTo(pad + IW, y); g.stroke();
    if (w > 420) {
      g.fillStyle = 'rgba(200,225,235,0.32)';
      g.textAlign = 'left';
      g.fillText(f >= 1000 ? f / 1000 + 'k' : String(f), pad + 3, y - 5);
    }
  }
  const now = L.now;
  const xOf = (t) => pad + (1 - (now - t) / LIVE_SPAN) * IW;
  if (!L.specCount) {
    g.fillStyle = 'rgba(190,225,235,0.5)';
    g.font = '11px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(L.active ? '마이크를 켜고 소리를 내면 여기에 쌓입니다' : '실시간 마이크를 켜면 이 자리에 스펙트로그램이 흐릅니다', w / 2, top + H / 2);
  } else {
    if (L.imgDirty || !L.img) buildLiveImage();
    const start = (L.specHead - L.specCount + LIVE_COLS) % LIVE_COLS;
    const tStart = L.specT[start];
    const x0 = clamp(xOf(tStart), pad, pad + IW);
    const x1 = clamp(xOf(now), pad, pad + IW);
    if (x1 - x0 > 1) {
      g.save();
      g.imageSmoothingEnabled = true;
      g.drawImage(L.img, 0, 0, L.img.width, L.img.height, x0, top, x1 - x0, H);
      g.restore();
    }
  }

  /* pitch track over the same window */
  g.beginPath();
  let pen = false;
  for (const f of L.frames) {
    if (f.t < now - LIVE_SPAN) { pen = false; continue; }
    if (!(f.f0 > 0)) { pen = false; continue; }
    const x = clamp(xOf(f.t), pad, pad + IW);
    const y = yOf(f.f0);
    if (!pen) { g.moveTo(x, y); pen = true; } else g.lineTo(x, y);
  }
  g.strokeStyle = 'rgba(94,234,212,0.95)';
  g.lineWidth = 1.8;
  g.stroke();
  for (const f of L.frames) {
    if (f.t < now - LIVE_SPAN) continue;
    const x = clamp(xOf(f.t), pad, pad + IW);
    for (const pair of [['f1', 'rgba(255,209,102,0.55)'], ['f2', 'rgba(79,209,197,0.55)']]) {
      const fv = f[pair[0]];
      if (!(fv > LIVE_FMIN && fv < LIVE_FMAX)) continue;
      g.fillStyle = pair[1];
      g.fillRect(x - 0.6, yOf(fv) - 0.6, 1.4, 1.4);
    }
  }

  g.textBaseline = 'alphabetic';
  g.font = '600 9px "JetBrains Mono", monospace';
  g.textAlign = 'left';
  g.fillStyle = L.active ? 'rgba(255,120,150,0.95)' : 'rgba(160,190,200,0.72)';
  g.fillText(L.active ? '● LIVE' : '■ 정지', pad + 2, 16);
  g.fillStyle = 'rgba(190,225,235,0.5)';
  g.textAlign = 'right';
  g.fillText('최근 ' + LIVE_SPAN + '초 · 음높이 궤적', w - pad, 16);
}

/* ============================================================
   Performance evaluation — shared by live, simulator and file
   Everything here reads the same frame objects; nothing is measured
   that the microphone cannot see (muscle use is a guide, not a sensor).
   ============================================================ */
function recentFrames(sec) {
  const an = S.analysis;
  if (!an || !an.frames) return [];
  if (S.live.active) return S.live.frames.filter((f) => f.t > S.live.now - sec);
  const now = S.playhead;
  return an.frames.filter((f) => f.t <= now + 0.03 && f.t > now - sec);
}

function hnrFromClarity(c) {
  const p = clamp(c, 0.05, 0.995);
  return clamp(10 * Math.log10(p / (1 - p)), 0, 30);
}

function stretchOf(f0) {
  const v = voiceType();
  if (!(f0 > 0)) return null;
  const lo = v.primoC * 0.72;
  const hi = v.secC * 2.0;
  return clamp(Math.log2(f0 / lo) / Math.log2(hi / lo), 0, 1);
}

function stretchLabel(s) {
  if (s == null) return '—';
  if (s < 0.3) return '짧고 두꺼움';
  if (s < 0.62) return '중간 신전';
  return '신전(늘어남)';
}

function adductionOf(fr, recent) {
  const hs = (recent || []).filter((f) => f.h1h2 != null && f.f0 > 0).map((f) => f.h1h2);
  const h = fr && fr.h1h2 != null ? fr.h1h2 : (hs.length >= 3 ? median(hs) : null);
  const hnr = fr ? hnrFromClarity(fr.conf) : 0;
  let add = h == null ? 0.5 : clamp(0.5 - h / 42, 0, 1);
  if (hnr < 8) add -= (8 - hnr) / 40;
  add = clamp(add, 0, 1);
  let label, short;
  if (add < 0.34) { label = '많이 열림(기식/바람)'; short = '열림'; }
  else if (add > 0.67) { label = '좁혀짐(단단/눌림)'; short = '눌림'; }
  else { label = '균형 내전'; short = '균형'; }
  return { add, label, short, h1h2: h, hnr };
}

function zoneOf(f0) {
  const v = voiceType();
  if (!(f0 > 0)) return { code: 0, label: '—', zone: 'none' };
  if (f0 >= v.sec[0] * 0.985 && f0 <= v.sec[1] * 1.02) return { code: 2, label: '2차 빠사지오', zone: 'sec' };
  if (f0 >= v.primo[0] * 0.985 && f0 <= v.primo[1] * 1.02) return { code: 1, label: '1차 빠사지오', zone: 'primo' };
  if (f0 > v.sec[1]) return { code: 3, label: '2차 위 (고음)', zone: 'above' };
  if (f0 > v.primo[1]) return { code: 1.5, label: '1·2차 사이', zone: 'between' };
  return { code: 0, label: '1차 아래 (흉성)', zone: 'below' };
}

function ringOf(recent, fr) {
  const rs = (recent || []).filter((f) => f.ring != null && isFinite(f.ring) && f.f0 > 0).map((f) => f.ring);
  if (fr && fr.ring != null && isFinite(fr.ring)) rs.push(fr.ring);
  if (!rs.length) return null;
  return median(rs);
}

function ringLabel(r) {
  if (r == null) return '—';
  if (r > -14) return '울림 좋음';
  if (r > -20) return '보통';
  return '약함';
}

/* ============================================================
   Style mode · 목·몸 텐션 · 한 줄 코치
   ============================================================ */
const STYLE_KR = { classical: '성악·클래식', belting: '벨팅·뮤지컬', marktube: '🎤 마크툽 믹스' };
/* v7 — 세 번째 표준 'marktube'(믹스 보이스)는 음향 임계값에서는 벨팅(트웽·링) 계열로 본다. */
function styleMode() { return S.style === 'classical' ? 'classical' : 'belting'; }
function styleKr() { return STYLE_KR[S.style] || STYLE_KR[styleMode()]; }

function brightOf(recent, fr) {
  const xs = (recent || []).filter((f) => f.bright != null && isFinite(f.bright) && f.f0 > 0).map((f) => f.bright);
  if (fr && fr.bright != null && isFinite(fr.bright) && fr.f0 > 0) xs.push(fr.bright);
  return xs.length ? median(xs) : null;
}

function bandLabel(b, style) {
  if (b == null) return '—';
  if (style === 'belting') return b > -12 ? '트웽 링 좋음' : b > -18 ? '보통' : '약함';
  return b > -14 ? '울림 좋음' : b > -20 ? '보통' : '약함';
}

/* Acoustic vocal-fold / laryngeal effort. Only things a microphone can see:
   H1−H2 closure, spectral brightness, pitch jitter, level shimmer and the
   tongue-root retraction that usually rides with a squeezed pharynx.
   0 = released, ~50 = balanced support, 100 = pressed throat. */
function tensionOf(recent, ev) {
  const v = (recent || []).filter((f) => f.f0 > 0 && f.conf > 0.4 && f.level > 0.003);
  if (v.length < 5) return null;
  const hs = v.filter((f) => f.h1h2 != null).map((f) => f.h1h2);
  const h = hs.length >= 3 ? median(hs) : null;
  const brs = v.filter((f) => f.bright != null && isFinite(f.bright)).map((f) => f.bright);
  const br = brs.length >= 3 ? median(brs) : null;
  const rs = v.filter((f) => f.ring != null && isFinite(f.ring)).map((f) => f.ring);
  const ring = rs.length >= 3 ? median(rs) : null;
  const levels = v.map((f) => f.level);
  const mean = levels.reduce((s, x) => s + x, 0) / levels.length;
  const cv = mean > 0 ? std(levels) / mean : 0;
  const f0s = v.map((f) => f.f0);
  const cents = f0s.map((f, i) => {
    const a = f0s[Math.max(0, i - 1)], b = f0s[Math.min(f0s.length - 1, i + 1)];
    return 1200 * Math.log2(f / ((a + b) / 2 || f));
  });
  const rough = median(cents.map((c) => Math.abs(c - median(cents))));
  const backed = !!(ev && ev.tongue && ev.tongue.backed);
  const style = styleMode();
  const press = h == null ? 0 : clamp((-h) / (style === 'belting' ? 10 : 12), 0, 1);
  const breathy = h == null ? 0 : clamp((h - 6) / 14, 0, 1);
  const roughN = clamp((rough - 6) / 28, 0, 1);
  const shimN = clamp((cv - 0.10) / 0.30, 0, 1);
  const dullN = br == null ? 0 : clamp((-16 - br) / 16, 0, 1);
  const squeal = style === 'belting' && h != null && h < -7 && (br == null || br < -16);
  let score = 46 + 40 * press + 16 * roughN + 12 * shimN + (backed ? 14 : 0) + 8 * dullN - 26 * breathy + (squeal ? 8 : 0);
  score = Math.round(clamp(score, 2, 98));
  const label = score < 34 ? '이완·여유' : score < 60 ? '균형 지지' : score < 78 ? '살짝 조임' : '목 압박·과긴장';
  return { score, label, h1h2: h, bright: br, ring, jitter: rough, shim: cv, backed, press, breathy, style };
}

/* one actionable line for the current frame */
function coachLine(ev) {
  const style = styleMode();
  if (!ev || !(ev.f0 > 0)) {
    return {
      tone: 'idle',
      text: S.live.active
        ? '소리를 내면 바로 분석합니다 · [아]로 편하게 시작해 보세요'
        : '실시간 분석을 켜고 소리를 내면 한 줄 코칭이 나옵니다',
    };
  }
  const t = ev.tongue, add = ev.add, zone = ev.zone;
  const weak = ev.weakBand;
  const pressed = add.h1h2 != null && add.h1h2 < (style === 'belting' ? -7 : -5);
  if (pressed && weak) {
    return {
      tone: 'warn',
      text: style === 'belting'
        ? '목으로 밀어 올리는 벨팅 주의 → 광대/입 공간 열고 하복부 탄성으로 받치기'
        : '목에 소리가 붙들림 · 광대 위로 열고 설골을 놓아 주세요',
    };
  }
  if (t && t.backed) {
    return { tone: 'warn', text: '혀뿌리·설대가 뒤로 당겨짐 · 혀끝은 아래 치아 뒤, 설대는 넓게 깔기' };
  }
  if (add.add < 0.22) {
    return { tone: 'soft', text: '성문이 덜 닫힘 · 바람을 줄이고 성대 접촉을 살짝 더 (숨은 지지로)' };
  }
  if (zone.code === 1 || zone.code === 2) {
    const lim = style === 'classical' ? 3.4 : 4.6;
    if (style === 'classical') {
      if (ev.f1f0 > lim) {
        return {
          tone: 'soft',
          text: zone.code === 2
            ? '2차 빠사지오 · 모음을 [ɔ]로 둥글게 좁혀 F1을 내리기, 턱은 그대로'
            : '1차 빠사지오 · 모음을 살짝 어둡게, 턱을 내리지 말고 공명을 위로',
        };
      }
      return { tone: 'good', text: zone.code === 2 ? '2차 빠사지오 커버링 안정 · 광대 울림 유지' : '1차 빠사지오 커버링 안정 · 숨을 고르게' };
    }
    if (ev.f1f0 > lim) return { tone: 'soft', text: '벨팅 · 모음이 너무 열려 소리가 퍼짐 · 광대 쪽으로 모아 주세요' };
    if (weak) return { tone: 'soft', text: '벨팅 · 트웽(2.5–4k) 링을 더 · 광대를 올리고 연구개는 높게' };
    return { tone: 'good', text: '벨팅 · 흉성 성분 유지하며 광대 울림으로 받치고 있어요' };
  }
  if (zone.code >= 3) return { tone: 'soft', text: '2차 위 고음 · 지지와 커버링 유지, 턱 힘 빼기' };
  if (style === 'belting' && weak) return { tone: 'soft', text: '저음 벨팅 · 말하듯 편하게, 광대 링 살짝 올리기' };
  if (ev.tension && ev.tension.score > 78) return { tone: 'warn', text: '목 텐션 높음 · 어깨·턱을 놓고 숨을 먼저 내보낸 뒤 소리를 얹기' };
  return { tone: 'good', text: '지지 안정 · 모음 형태 유지하며 호흡을 고르게' };
}

/* ============================================================
   실시간 조언 알림 — 헤더 아래 고정 배너
   소리가 실제로 들어오는 동안에만 지금 상태와 한 줄 조언을 보여 준다.
   · 노래하는 동안 "한 박자 늦다"는 느낌을 없애기 위해 전환을 짧게 잡았다.
     문구는 450ms(과긴장으로 올라갈 때 220ms) 유지되면 바뀌고, 최소 350ms 머문다.
   · 소리가 끊기면 1.6초간 마지막 조언을 남긴 뒤 대기로 돌아간다.
   ============================================================ */
const ALERT_KEY = 'vtl.alert.v1';
/* v6.2 — 소리 내면서 읽을 수 있게: 문구는 최소 2.9초 머문다.
   같은 갈래(패밀리)의 조언이 이어지면 아예 바꾸지 않아 문구가 흔들리지 않는다.
   급한 승격(과긴장 등)만 2.4초 뒤에 바뀐다. */
const AL_SWITCH_MS = 2900;
const AL_SWITCH_FAST_MS = 2400;
const AL_MIN_DWELL_MS = 2900;
const AL_HOLD_MS = 2600;
const AL = {
  on: true,
  cur: null, curAt: 0,
  pend: null, pendAt: 0, pendCand: null,
  lastVoicedAt: -1e9,
  painted: '', hz: 0, tension: null,
};

function loadAlertPref() {
  try {
    const p = JSON.parse(localStorage.getItem(ALERT_KEY) || 'null');
    if (p && typeof p.on === 'boolean') AL.on = p.on;
  } catch (e) { /* storage unavailable */ }
}
function saveAlertPref() {
  try { localStorage.setItem(ALERT_KEY, JSON.stringify({ on: AL.on })); } catch (e) { /* ignore */ }
}
function alertSeverity(level) {
  return level === 'hot' ? 3 : level === 'caution' ? 2 : level === 'good' ? 1 : 0;
}

/* 지금 실제로 소리가 들어오고 있는가 (실시간 마이크 · 시뮬레이터 · 파일 재생) */
function alertVoiceNow() {
  if (S.mode === 'live') {
    const L = S.live;
    const last = L.frames.length ? L.frames[L.frames.length - 1] : null;
    return !!(L.active && last && (L.now - last.t) < 0.45 && last.f0 > 0 && last.conf > 0.4);
  }
  if (!S.playing) return false;
  const fr = frameAt(S.playhead);
  return !!(fr && fr.f0 > 0);
}

function alertVowelSym() {
  if (S.mode === 'sim') return VOWELS[S.sim.vowel] ? VOWELS[S.sim.vowel].sym : null;
  const an = S.analysis;
  const v = an && an.summary && an.summary.vowel;
  return v && v.sym ? v.sym : null;
}

/* ① 지금 내 소리 — 음정 · 성구 · 모음 (웃줄) / 공명 · 목·혀 텐션 · 지지 (아랫줄) */
function alertStateText(ev, fr) {
  const parts = [];
  const hz = AL.hz > 0 ? AL.hz : ev.f0;
  if (hz > 0) parts.push(noteLabel(hz) + ' ' + Math.round(hz) + 'Hz');
  const reg = REG_KR[frameRegister(fr, S.mode, S.sim)];
  if (reg) parts.push(reg.replace(' M1', '').replace(' M2', ''));
  const sym = alertVowelSym();
  if (sym) parts.push('[' + sym + ']');
  return parts.join(' · ');
}

/* ============================================================
   호흡 지지 처방 — 음성학 교정 + 신체 밸런스 교정을 한 쌍으로
   "지지가 부족해요"로 끝내지 않고, 원인(공기 샘 / 음량·음정 흔들림 /
   고음에서 목이 대신 버팀)에 따라 성대·공명을 어떻게 바꿀지와
   몸(발끝·무릎·골반·갈비·아랫배)을 어떻게 세울지를 함께 적는다.
   ============================================================ */
function supportRx(ev) {
  const style = styleMode();
  const sup = ev && ev.support ? ev.support : null;
  const ten = ev && ev.tension ? ev.tension.score : null;
  const score = sup ? sup.score : null;
  const add = ev && ev.add ? ev.add.add : null;
  const zoneCode = ev && ev.zone ? ev.zone.code : 0;
  const high = zoneCode >= 1;
  const wobble = !!(sup && (sup.cv > 0.34 || sup.rough > 34));
  const breathy = add != null && add < 0.42;
  const squeezed = ten != null && ten >= 78;
  const camHead = !!(CAM.on && CAM.delta && CAM.flag.pitch && performance.now() - CAM.faceAt < camFreshMs());
  if (high && ((squeezed && (score == null || score < 65)) || camHead || (score != null && score < 42))) {
    return {
      key: 'high', tone: 'warn', tag: '고음 지지 끊김',
      phon: '지지가 꺾이며 목이 대신 버티고 있어요 → 고개·턱 들림을 내리고, 횡격막의 이완 버팀을 유지한 채 광대(윗볼)를 열어 피열근 효율로 소리를 넘기세요',
      body: '무릎을 살짝 굽혀 골반에 무게를 내리고, 갈비 아래가 접히지 않게 옆으로 버틴 채 발끝→무릎→골반 지지선을 세우세요',
      short: '지지가 꺾여 목이 대신 버팀 → 고개·턱 내리고 광대를 열어 피열근으로 넘기기, 갈비는 옆으로 버티기',
    };
  }
  if (breathy && (score == null || score < 55)) {
    return {
      key: 'breath', tone: 'caution', tag: '공기 샘 · 지지 풀림',
      phon: '바람이 새며 지지가 풀렸어요 → [오]/[우] 모양으로 입술을 살짝 모아 성대를 먼저 가볍게 모으고, 혀뿌리를 띄운 채 소리를 광대 안쪽(윗볼)에 얹으세요',
      body: '엄지발가락·무릎·골반 정렬을 세우고, 갈비뼈를 옆으로 넓게 연 아포지오를 유지한 채 아랫배·둔근으로 천천히 버티세요(배를 밀어내지 말 것)',
      short: '[오]/[우]로 성대를 살짝 모아 광대에 얹고, 갈비 연 아포지오 유지하며 아랫배로 버티기',
    };
  }
  if (score != null && score < 45) {
    return {
      key: 'weak', tone: 'caution', tag: wobble ? '음량·음정 흔들림' : '호흡 지지 약함',
      phon: wobble
        ? '음량과 음정이 함께 흔들려 지지가 끊겼어요 → 크게 부르려 하지 말고 [아]를 [오] 쪽으로 살짝 좁혀 공기 흐름을 일정하게 만들고, 성대 접촉은 누르지 않은 채 조금만 더하세요'
        : '지지가 바닥에 닿지 않아 소리가 떠 있어요 → [오] 모음으로 공기를 일정하게 내보내며 성대를 가볍게 모으고, 혀뿌리를 띄워 광대 울림에 얹으세요',
      body: '발바닥 세 점(엄지·새끼·뒤꿈치)으로 바닥을 누르고 무릎은 잠그지 않은 채 골반을 세우세요. 갈비가 옆으로 열린 상태를 프레이즈 끝까지 유지하면 음량이 저절로 고르게 됩니다',
      short: '[오]로 공기를 일정하게, 성대는 살짝 모아 광대에 / 발바닥 세 점·골반을 세우고 갈비를 옆으로 열어 끝까지 버티기',
    };
  }
  if (score != null && score < 70) {
    return {
      key: 'mid', tone: 'soft', tag: '지지 유지',
      phon: '지지는 살아 있어요 → 모음 형태를 유지하며 성대를 누르지 말고 공기만 같은 양으로 흘려보내세요',
      body: '아포지오(갈비 확장)를 놓지 말고, 문장 끝에서 하복부 긴장을 조금만 남겨 마지막 음이 떨어지지 않게 하세요',
      short: '모음 유지 + 같은 공기량 / 갈비 확장 놓지 않고 문장 끝까지 아랫배 긴장 남기기',
    };
  }
  if (score == null) return null;
  return {
    key: 'good', tone: 'good', tag: '지지 안정',
    phon: '지지·공명 균형이 좋아요 → 지금 모음과 광대 울림을 유지한 채 프레이즈 끝까지 같은 공기량으로 부르세요',
    body: '갈비 확장·골반 정렬 그대로 두고, 발끝 접지와 무릎 힘만 점검하며 유지하세요' +
      (style === 'belting' ? ' · 벨팅은 하복부 탄성이 끊기지 않게' : ''),
    short: '지금 모음·광대 울림 유지 / 갈비 확장·골반 정렬 그대로',
  };
}

function alertMetricsText(ev) {
  const ten = AL.tension == null ? (ev.tension ? ev.tension.score : null) : Math.round(AL.tension);
  const parts = [];
  parts.push('공명 ' + (ev.band == null ? '—' : ev.bandLabel));
  parts.push('목·혀 텐션 ' + (ten == null ? '—' : ten));
  parts.push('지지 ' + (ev.support ? ev.support.score : '—'));
  /* 카메라가 켜져 있으면 얼굴 이탈 신호만 짧게 덧붙인다 */
  const cf = camFlagList();
  if (cf.length) parts.push('얼굴 ' + cf.join(' '));
  return parts.join(' · ');
}

/* v7 — 🎤 마크툽 믹스 표준의 한 줄 처방.
   고음에서 '더 열기'가 아니라 '살짝 물고 앞으로'로 안내한다. */
function v7MixAdvice(ev, sc) {
  const zone = ev && ev.zone ? ev.zone.code : 0;
  const high = zone >= 1;
  const f = V7F.face;
  const snd = V7F.sound;
  const camOn = !!(CAM.on && CAM.faceAt && performance.now() - CAM.faceAt < camFreshMs());
  if (camOn && f) {
    if (f.mouth.k === 'high') {
      return {
        key: 'mix-mouth-wide', level: high ? 'hot' : 'caution', badge: '믹스 입모양',
        short: '입 더 열지 말고 살짝 물기',
        advice: '고음에서 입을 더 벌리면 소리가 뒤로 넘어가요 → 지금 크기 그대로 두고 앞쪽으로 살짝 물며 광대(윗볼) 위로 띄우세요',
      };
    }
    if (f.corner.k === 'spread') {
      return {
        key: 'mix-corner', level: 'caution', badge: '입꼬리',
        short: '입꼬리 옆찢지 말고 광대만',
        advice: '입꼬리가 옆으로 찢어져 소리가 얇아져요 → 입꼬리는 옆으로 당기지 말고 광대 위쪽만 살짝 걸어 보세요',
      };
    }
    if (f.cheek.tone === 'warn') {
      return {
        key: 'mix-cheek', level: 'caution', badge: '광대',
        short: '윗볼 들어 앞으로 쏘기',
        advice: '광대 지지가 내려왔어요 → 웃듯이 윗볼을 살짝 들어 소리를 앞으로 쏘는 모양을 만드세요',
      };
    }
  }
  if (snd && snd.ok) {
    if (snd.wScore < 48) {
      return {
        key: 'mix-weight', level: 'caution', badge: '무게감',
        short: '저역 누르지 말고 링만',
        advice: '소리가 무겁게 눌려 있어요 → 배로 밀지 말고 공기를 조금 줄여 2.5–4kHz 링만 앞으로 얹으세요',
      };
    }
    if (snd.fwdScore < 42) {
      return {
        key: 'mix-forward', level: 'caution', badge: '전방',
        short: '먹힌 소리 · 앞으로 던지기',
        advice: '소리가 뒤로 먹혔어요 → 모음을 살짝 모으고 [이]/[에] 느낌으로 혀등을 띄워 코 앞쪽으로 던지세요',
      };
    }
    if (high && snd.fwdScore >= 62 && snd.wScore >= 62) {
      return {
        key: 'mix-good', level: 'good', badge: '믹스',
        short: '🔵 믹스 링 좋아요!',
        advice: '고음에서 입을 더 열지 않고 링만 앞에 세운 상태예요 → 이 느낌 그대로 유지!',
      };
    }
  }
  return null;
}

/* ② 우선순위 진단 + 한 줄 처방
   목 텐션 과다 > 혀 눌림 > 살짝 조임 > 기식 > 빠사지오 > 고음 > 공명 > 호흡 지지 > 안정 */
function alertCandidate(ev, tenSm) {
  const style = styleMode();
  const ten = ev.tension;
  const curKey = AL.cur && AL.cur.key ? AL.cur.key : '';
  /* 부드럽게 다듬은 텐션으로 판단하고, 경계에서는 히스테리시스를 둔다 */
  const sc = tenSm != null ? tenSm : (ten ? ten.score : null);
  const pressOn = curKey.indexOf('press') === 0;
  const tightOn = curKey.indexOf('tighten') === 0;
  const t = ev.tongue || {};
  const zone = ev.zone || { code: 0 };
  const f1f0 = ev.f1f0 || 0;
  const coverLim = style === 'classical' ? 3.4 : 4.6;

  /* 카메라 지표는 '자세' 신호라, 과긴장 다음·빠사지오 앞에 둔다 */
  const cam = camAdvice();
  const rx = supportRx(ev);

  /* 고음·빠사지오에서 지지가 끊기며 목이 대신 버티는 경우 — 신체 균형까지 함께 안내 */
  if (rx && rx.key === 'high') {
    return { key: 'pass-support', level: 'hot', badge: '지지 끊김', short: '호흡 지지 먼저 버티기', advice: rx.short };
  }
  if (sc != null && sc >= (pressOn ? 74 : 78)) {
    return {
      key: 'press', level: 'hot', badge: '과긴장', short: style === 'belting' ? '광대 올리고 배 탄성으로' : '턱 힘 빼고 광대 열기',
      advice: style === 'belting'
        ? '목으로 밀어 올리고 있어요 → 광대를 올리고 하복부 탄성으로 받쳐 보세요'
        : '목에 소리가 붙들려요 → 턱 힘 빼고 광대 쪽으로 소리를 띄워 보세요',
    };
  }
  /* v7 — 전신 모드에서 어깨·목·축이 무너지면 그 자세를 먼저 짚는다 */
  if (V7.mode === 'body') {
    const ba = bodyAdvice();
    if (ba) return ba;
  }
  /* v7 — 마크툽 믹스 표준: 고음에서 입을 더 열지 않게, 앞으로 살짝 물게 */
  if (S.style === 'marktube') {
    const mix = v7MixAdvice(ev, sc);
    if (mix) return mix;
  }
  if (t.backed) {
    return {
      key: 'root', level: 'caution', badge: '주의', short: '혀뿌리 가볍게 띄우기',
      advice: "혀뿌리가 뒤로 눌려요 → '이' 느낌으로 설대를 가볍게 띄워 보세요",
    };
  }
  if (cam && cam.key === 'cam-pitch') return cam;
  if (cam && cam.key === 'cam-mouth') return cam;
  if (sc != null && sc >= (tightOn ? 56 : 62)) {
    return {
      key: 'tighten', level: 'caution', badge: '주의', short: '어깨 내리고 숨 먼저',
      advice: '살짝 조이고 있어요 → 어깨를 내리고 숨을 먼저 내보낸 뒤 소리를 얹어 보세요',
    };
  }
  if (cam && cam.key === 'cam-cheek') return cam;
  if (ev.add && ev.add.add < 0.22) {
    return {
      key: 'breathy', level: 'caution', badge: '주의', short: '공기 줄이고 접촉 조금 더',
      advice: '성문이 덜 닫혀 바람이 섞여요 → 숨을 조금 줄이고 성대 접촉을 살짝 더해 보세요',
    };
  }
  if (zone.code === 1 || zone.code === 2) {
    const tag = zone.code === 2 ? '2차 빠사지오' : '1차 빠사지오';
    if (style === 'classical') {
      return f1f0 > coverLim
        ? { key: 'pass-open' + zone.code, level: 'caution', badge: '주의', short: '[ㅓ]로 좁혀 덮기',
          advice: tag + '에서 모음이 열렸어요 → [ɔ]처럼 둥글게 좁히고 턱은 그대로 두세요' }
        : { key: 'pass-ok' + zone.code, level: 'good', badge: '안정', short: '🔵 좋은 포지션 유지!',
          advice: tag + ' 커버링 안정 → 이 느낌 그대로 유지!' };
    }
    if (ev.weakBand) {
      return { key: 'pass-ring' + zone.code, level: 'caution', badge: '주의', short: '광대 올리고 연구개 높게',
        advice: '벨팅 · 트웽 링이 약해요 → 광대를 올리고 연구개를 높게 유지해 보세요' };
    }
    if (f1f0 > coverLim) {
      return { key: 'pass-open' + zone.code, level: 'caution', badge: '주의', short: '광대 쪽으로 모으기',
        advice: '벨팅 · 모음이 너무 열려 소리가 퍼져요 → 광대 쪽으로 모아 보세요' };
    }
    return { key: 'pass-ok' + zone.code, level: 'good', badge: '안정', short: '🔵 좋은 포지션 유지!',
      advice: tag + '에서 흉성과 링이 균형 → 그대로 유지!' };
  }
  if (zone.code >= 3) {
    return { key: 'high', level: 'caution', badge: '주의', short: '지지 유지·턱 힘 빼기',
      advice: '2차 위 고음이에요 → 지지를 유지하고 턱 힘을 빼며 모음을 살짝 덮어 보세요' };
  }
  if (ev.weakBand) {
    return {
      key: 'ring', level: 'caution', badge: '주의', short: '광대에 소리 얹기',
      advice: style === 'belting'
        ? '광대 링이 약해요 → 웃는 입꼬리로 광대를 올리고 연구개를 높게 유지해 보세요'
        : '광대 울림이 약해요 → 입꼬리를 살짝 올려 소리를 광대에 얹어 보세요',
    };
  }
  if (ev.support && ev.support.score < 45) {
    return { key: 'support', level: 'caution', badge: '주의', short: '호흡 지지 버티기', advice: rx && rx.key !== 'good' ? rx.short : '갈비를 옆으로 열어 둔 채 숨을 고르게 내보내 보세요' };
  }
  if (sc == null && (ev.ring == null || !f1f0)) {
    return { key: 'warming', level: 'idle', badge: '듣는 중', short: '이어서 불러 보기',
      advice: '소리를 잡았어요 → 조금 더 이어서 부르면 바로 조언이 나옵니다' };
  }
  return { key: 'steady', level: 'good', badge: '안정', short: '🔵 좋은 포지션 유지!',
    advice: '지지가 안정적이에요 → 이 아포지오 감각 그대로 유지!' };
}

/* ============================================================
   v6.3 — 즉각 반응 미터 (0.15초)
   조언 문구는 2.9초 그대로 두고, 그 조언이 겨냥하는 지표가 지금
   목표에 가까워지는지/멀어지는지를 바로 옆에서 즉시 보여 준다.
   (입·호흡·공명을 바꾸는 순간 손맛이 오도록)
   ============================================================ */
const REACT = { at: 0, n: 0, hist: [], pct: null, text: '', cls: 'hold', delta: 0, fam: null };

function reactTarget(key) {
  const k = String(key || '');
  if (/ring|light|resonance/.test(k)) return { fam: 'ring', hint: '광대를 더 열기' };
  if (/nasal/.test(k)) return { fam: 'nasal', hint: '코를 닫고 연구개 올리기' };
  if (/support/.test(k)) return { fam: 'support', hint: '갈비를 더 열어 두기' };
  if (/press|tension|grab|strangle|high/.test(k)) return { fam: 'tension', hint: '턱·목 힘 더 빼기' };
  if (/root|tongue/.test(k)) return { fam: 'tongue', hint: '혀등을 더 띄우기' };
  if (/pitch|flat|sharp|drift|end/.test(k)) return { fam: 'pitch', hint: '음정 조준' };
  if (/breath|leak|glott/.test(k)) return { fam: 'leak', hint: '성대를 더 닫기' };
  return { fam: 'any', hint: '포지션 유지' };
}

/* 0 = 목표에서 가장 멀다, 100 = 목표 */
function reactPct(fam, ev, fr) {
  const ring = ev && ev.ring != null ? ev.ring : (fr && fr.ring != null ? fr.ring : null);
  const nasal = fr && fr.nasal != null ? fr.nasal : (ev && ev.nasal != null ? ev.nasal : null);
  if (fam === 'ring') return ring == null ? null : clamp(((ring + 30) / 16) * 100, 0, 100);
  if (fam === 'nasal') return nasal == null ? null : clamp(100 - nasal, 0, 100);
  if (fam === 'support') return ev && ev.support ? clamp(ev.support.score, 0, 100) : null;
  if (fam === 'tension') return ev && ev.tension ? clamp(100 - ev.tension.score, 0, 100) : null;
  if (fam === 'tongue') {
    if (!ev || !ev.tongue) return null;
    return clamp(100 - (ev.tongue.rootVal || 0) * 120, 0, 100);
  }
  if (fam === 'pitch') {
    if (!(fr && fr.f0 > 0)) return null;
    const c = 1200 * Math.log2(fr.f0 / midiToFreq(Math.round(freqToMidi(fr.f0))));
    const tm = STAFF.guide && STAFF.target != null ? 1200 * Math.log2(fr.f0 / midiToFreq(STAFF.target)) : c;
    return clamp(100 - Math.abs(tm) * 2.2, 0, 100);
  }
  if (fam === 'leak') {
    const add = ev && ev.add && ev.add.add != null ? ev.add.add : null;
    return add == null ? null : clamp(add * 130, 0, 100);
  }
  if (POS.band !== 'idle' && POS.score > 0) return POS.score;
  return ev && ev.support ? clamp(ev.support.score, 0, 100) : null;
}

function reactTick(now) {
  const box = $('laReact');
  if (!box) return;
  const voiced = !!(S.live.active && S.ev && S.ev.f0 > 0 && AL.on && AL.cur);
  if (!voiced) {
    if (!box.hidden) box.hidden = true;
    if (REACT.hist.length) REACT.hist.length = 0;
    REACT.pct = null;
    return;
  }
  if (now - (REACT.at || 0) < 150) return;
  REACT.at = now;
  REACT.n = (REACT.n || 0) + 1;
  const tg = reactTarget(AL.cur.key);
  REACT.fam = tg;
  const pct = reactPct(tg.fam, S.ev, frameAt(S.playhead));
  if (pct == null) { if (!box.hidden) box.hidden = true; return; }
  REACT.pct = pct;
  REACT.hist.push({ t: now, p: pct });
  while (REACT.hist.length && now - REACT.hist[0].t > 2400) REACT.hist.shift();
  if (REACT.hist.length > 24) REACT.hist.shift();
  let back = REACT.hist[0];
  for (const hh of REACT.hist) { if (now - hh.t <= 1300) { back = hh; break; } }
  const d = pct - (back ? back.p : pct);
  REACT.delta = d;
  let cls = 'hold', text = '유지 중';
  if (d >= 4) { cls = 'up'; text = '좋아지고 있어요 ↑'; }
  else if (d <= -4) { cls = 'down'; text = '멀어지고 있어요 ↓'; }
  else if (pct < 55) { cls = 'hold'; text = tg.hint; }
  REACT.cls = cls; REACT.text = text;
  if (box.hidden) box.hidden = false;
  const t = $('laReactTxt');
  if (t && t.textContent !== text) t.textContent = text;
  const fill = $('laReactFill');
  if (fill) fill.style.width = clamp(pct, 0, 100).toFixed(0) + '%';
  const dl = $('laReactDelta');
  if (dl) {
    const dd = Math.round(d);
    const txt2 = (dd > 0 ? '+' : '') + dd;
    if (dl.textContent !== txt2) dl.textContent = txt2;
  }
  box.classList.toggle('up', cls === 'up');
  box.classList.toggle('down', cls === 'down');
  box.classList.toggle('hold', cls === 'hold');
  box.title = '지금 조언이 겨냥하는 지표가 목표에 얼마나 가까운지 (막대) · 1.3초 전보다 ' + (d >= 0 ? '+' : '') + Math.round(d);
}

function paintAlert(v) {
  const box = $('liveAlert');
  if (!box) return;
  const sig = [v.level, v.badge, v.state, v.metrics, v.advice, v.action, v.live ? 1 : 0, v.held ? 1 : 0, v.off ? 1 : 0, AL.on ? 1 : 0].join('|');
  if (sig === AL.painted) return;
  AL.painted = sig;
  box.dataset.level = v.level;
  box.classList.toggle('is-live', !!v.live && !v.off);
  box.classList.toggle('is-held', !!v.held && !v.off);
  box.classList.toggle('is-off', !!v.off);
  txt('laBadge', v.badge);
  txt('laState', v.state);
  const met = $('laMetrics');
  if (met) {
    const m = v.off ? '' : (v.metrics || '');
    txt('laMetrics', m);
    met.hidden = !m;
  }
  /* v6.2 — 크고 짧은 핵심 행동 한 줄(0.5초에 읽히는 것) */
  const act = $('laAction');
  if (act) {
    const next = v.off ? '' : (v.action || '');
    if (act.textContent !== next) {
      act.textContent = next;
      act.classList.remove('la-in');
      void act.offsetWidth;
      act.classList.add('la-in');
    }
    act.hidden = !next;
  }
  const adv = $('laAdvice');
  if (adv) {
    const next = v.off ? '' : (v.advice || '');
    if (adv.textContent !== next) {
      adv.textContent = next;
      adv.classList.remove('la-in');
      void adv.offsetWidth;
      adv.classList.add('la-in');
    }
    adv.hidden = !next;
  }
  const btn = $('laToggle');
  if (btn) {
    const label = AL.on ? '알림 켜짐' : '알림 꺼짐';
    if (btn.textContent !== label) btn.textContent = label;
    btn.setAttribute('aria-pressed', AL.on ? 'true' : 'false');
  }
}

function setAlertOn(on) {
  AL.on = !!on;
  saveAlertPref();
  AL.painted = '';
  updateLiveAlert(performance.now());
}

/* 조언 갈래(패밀리) — 같은 갈래면 문구를 바꾸지 않는다 */
function alertFamily(key) {
  return String(key || '').split('@')[0].replace(/[0-9]+$/, '');
}

function updateLiveAlert(nowMs) {
  if (!$('liveAlert')) return;
  const now = nowMs == null ? performance.now() : nowMs;
  if (!AL.on) {
    AL.cur = null; AL.pend = null; AL.tension = null;
    paintAlert({ level: 'idle', badge: '꺼짐', state: '실시간 조언 알림이 꺼져 있어요 · 켜면 소리에 맞춰 바로 알려드립니다', advice: '', off: true });
    return;
  }

  const ev = S.ev;
  const fr = frameAt(S.playhead);
  const voiced = alertVoiceNow() && ev && ev.f0 > 0;
  const L = S.live;
  /* 음정이 확정되기 전이라도 소리가 들어오고 있으면 바로 반응한다 */
  const inputAlive = !!(S.mode === 'live' && liveInputAlive(now));

  if (!voiced && L.deadAudio) {
    paintAlert({
      level: 'caution', badge: '입력 없음',
      state: '마이크는 켜졌는데 소리가 0으로 들어와요',
      advice: '화면을 한 번 탭하면 오디오를 다시 켭니다 · 그래도 안 되면 마이크를 ꒄ다 다시 켜 주세요',
    });
    return;
  }

  if (!voiced && inputAlive) {
    const heldAdvice = AL.cur && now - AL.lastVoicedAt < AL_HOLD_MS ? AL.cur.advice : '';
    paintAlert({
      level: 'listen', badge: '입력',
      state: '소리 입력 중 · 음정 잡는 중… · 음량 ' + Math.round(L.inDb) + ' dB',
      metrics: '', advice: heldAdvice, live: true,
    });
    return;
  }

  if (voiced) {
    AL.lastVoicedAt = now;
    /* 3반음 넘게 띄엄띄엄 바뀌면 바로 새 음으로, 잔떨림은 부드럽게 */
    const jump = AL.hz > 0 ? Math.abs(1200 * Math.log2(ev.f0 / AL.hz)) : 999;
    AL.hz = AL.hz > 0 && jump < 300 ? lerp(AL.hz, ev.f0, 0.22) : ev.f0;
    if (ev.tension) AL.tension = AL.tension == null ? ev.tension.score : lerp(AL.tension, ev.tension.score, 0.2);

    const cand = alertCandidate(ev, AL.tension);
    const key = cand.key + '@' + cand.level;
    if (!AL.cur) {
      AL.cur = { ...cand, key };
      AL.curAt = now;
      AL.pend = null;
    } else if (AL.cur.key !== key) {
      /* 같은 갈래의 조언(예: 1차 빠사지오 안정 → 2차 빠사지오 안정)은
         문구를 흔들지 않고 그대로 유지한다. */
      const sameFamily = alertFamily(key) === alertFamily(AL.cur.key);
      const esc = alertSeverity(cand.level) > alertSeverity(AL.cur.level);
      if (sameFamily && !esc) {
        AL.pend = null;
      } else {
        if (AL.pend !== key) { AL.pend = key; AL.pendAt = now; AL.pendCand = cand; }
        const wait = esc ? AL_SWITCH_FAST_MS : AL_SWITCH_MS;
        const dwell = now - AL.curAt;
        if (now - AL.pendAt >= wait && (esc || dwell >= AL_MIN_DWELL_MS)) {
          AL.cur = { ...AL.pendCand, key };
          AL.curAt = now;
          AL.pend = null;
          const et = alertEventType(cand.key);
          if (et) logSessionEvent(et, cand);
        }
      }
    } else {
      AL.pend = null;
    }

    const show = AL.cur;
    const state = alertStateText(ev, fr);
    const metrics = alertMetricsText(ev);
    show.state = state;
    show.metrics = metrics;
    paintAlert({ level: show.level, badge: show.badge, state, metrics, advice: show.advice, action: show.short, live: true });
    return;
  }

  /* 소리가 끊긴 뒤 — 2초 유지 후 대기 */
  if (AL.cur && now - AL.lastVoicedAt < AL_HOLD_MS) {
    paintAlert({
      level: AL.cur.level, badge: AL.cur.badge,
      state: (AL.cur.state ? AL.cur.state + ' · ' : '') + '방금 소리 기준',
      metrics: AL.cur.metrics, advice: AL.cur.advice, action: AL.cur.short, held: true,
    });
    return;
  }

  AL.cur = null; AL.pend = null; AL.hz = 0; AL.tension = null;
  /* 방금 끝난 프레이즈의 끝음 진단을 몇 초간 보여 준다 */
  const pe = S.live.lastPhraseEnd;
  if (S.mode === 'live' && pe && now - pe.at < 6000) {
    paintAlert({ level: 'caution', badge: '끝음', state: pe.text, metrics: '', advice: pe.advice });
    return;
  }
  const idleText = S.live.active
    ? '소리 내시면 바로 분석해요 · 지금 음량 ' + Math.round(S.live.inDb) + ' dB (마이크는 켜져 있어요)'
    : S.playing
      ? '재생 중 · 소리가 들리는 동안 상태와 조언을 보여 줍니다'
      : '소리를 내면 지금 상태와 조언이 바로 여기에 뜹니다';
  paintAlert({ level: 'idle', badge: '대기', state: idleText, advice: '' });
}

/* tongue body & hyoid: formants give height/front, while a pharyngeal
   squeeze or a pressed setting is the warning sign for a pressed tongue root.
   The three points the drawing uses: tip (F3), body arch (F1/F2) and the
   root/hyoid that should float rather than be pulled down and back. */
function tongueOf(fr, recent) {
  const k = tractScale();
  const f1hi = 780 * k, f1lo = 250 * k, f2lo = 800 * k, f2hi = 2400 * k;
  const uses = (recent && recent.length ? recent : (fr ? [fr] : [])).filter((f) => f.f1 > 120 && f.f2 > 120);
  let height = null, front = null, f3 = null;
  if (uses.length) {
    height = median(uses.map((f) => clamp((f1hi - f.f1) / (f1hi - f1lo), 0, 1)));
    front = median(uses.map((f) => clamp((f.f2 - f2lo) / (f2hi - f2lo), 0, 1)));
    const f3s = uses.filter((f) => f.f3 > 0).map((f) => f.f3);
    if (f3s.length) f3 = median(f3s);
  }
  const seq = (recent || []).filter((f) => f.f2 > 120);
  let dF2 = 0, dF1 = 0;
  if (seq.length >= 4) {
    const a = seq.slice(0, Math.max(1, seq.length >> 1));
    const b = seq.slice(seq.length >> 1);
    const m2a = median(a.map((f) => f.f2)), m2b = median(b.map((f) => f.f2));
    const m1a = median(a.map((f) => f.f1)), m1b = median(b.map((f) => f.f1));
    if (m2a > 0) dF2 = m2b / m2a - 1;
    if (m1a > 0) dF1 = m1b / m1a - 1;
  }
  const add = fr ? adductionOf(fr, recent) : { add: 0.5 };
  const backed = (dF2 < -0.07 && dF1 < -0.03) || (fr && fr.f2 > 0 && fr.f2 < 950 * k && fr.f1 > 620 * k) || add.add > 0.76;

  /* F3 sits high for a raised tip (i, e) and falls as the tip leaves the
     alveolar ridge; F1/F2 set the body arch. The root floats unless the
     pharynx is squeezed (backed) or the body is both low and back. */
  const tip = f3 == null ? null : clamp((f3 - 2300 * k) / (950 * k), 0, 1);
  const root = backed ? 0.85 : (height == null ? 0 : clamp(0.14 + 0.42 * (1 - front) * (1 - height), 0, 0.55));
  const tipLabel = tip == null ? '—' : tip > 0.66 ? '높음 · 치조' : tip > 0.33 ? '중간' : '낮음';
  const bodyLabel = height == null ? '—' : height > 0.66 ? '활 높음' : height > 0.33 ? '중간' : '낮음';
  return {
    height, front, f3, tip, root, backed,
    tipLabel, bodyLabel,
    rootLabel: backed ? '눌림 · 당김' : '떠 있음',
    tipVal: tip, rootVal: root,
    msg: backed
      ? '혀·설대 아래/뒤로 눌림 주의 · 유연하게 띄우기'
      : '혀·설대 유연하게 떠 있음 · 광대 위 호흡 지탱',
  };
}

function supportOf(recent) {
  const v = (recent || []).filter((f) => f.f0 > 0 && f.conf > 0.45 && f.level > 0.003);
  if (v.length < 6) return null;
  const levels = v.map((f) => f.level);
  const mean = levels.reduce((s, x) => s + x, 0) / levels.length;
  const cv = mean > 0 ? std(levels) / mean : 0;
  const f0s = v.map((f) => f.f0);
  const cents = f0s.map((f, i) => {
    const a = f0s[Math.max(0, i - 1)], b = f0s[Math.min(f0s.length - 1, i + 1)];
    return 1200 * Math.log2(f / ((a + b) / 2 || f));
  });
  const rough = median(cents.map((c) => Math.abs(c - median(cents))));
  const hs = v.filter((f) => f.h1h2 != null).map((f) => f.h1h2);
  const hMed = hs.length >= 3 ? median(hs) : null;
  const steady = clamp(1 - (cv - 0.08) / 0.30, 0, 1);
  const pitchSteady = clamp(1 - (rough - 6) / 30, 0, 1);
  const breath = hMed == null ? 0.7 : clamp(1 - Math.abs(hMed - 4) / 22, 0, 1);
  const score = Math.round(100 * (0.45 * steady + 0.35 * pitchSteady + 0.2 * breath));
  return {
    score,
    label: score >= 70 ? '지지 안정' : score >= 45 ? '지지 보통' : '호흡 흔들림',
    cv, rough, h1h2: hMed,
  };
}

function evaluateVoice() {
  const fr = frameAt(S.playhead);
  const recent = recentFrames(1.6);
  const v = voiceType();
  const style = styleMode();
  const f0 = fr && fr.f0 > 0 ? fr.f0 : 0;
  const stretch = stretchOf(f0);
  const add = adductionOf(fr, recent);
  const zone = zoneOf(f0);
  const support = supportOf(recent);
  const tongue = tongueOf(fr, recent);
  const ring = ringOf(recent, fr);
  const bright = brightOf(recent, fr);
  const band = style === 'belting' ? bright : ring;
  const bandHi = style === 'belting' ? -18 : -20;
  const weakBand = band == null || band < bandHi;
  const f1 = fr && fr.f1 > 0 ? fr.f1 : 0;
  const f1f0 = f1 > 0 && f0 > 0 ? f1 / f0 : 0;
  const pressed = add.add > 0.67 && add.h1h2 != null && add.h1h2 < (style === 'belting' ? -7 : -4);
  const tension = tensionOf(recent, { tongue, add, ring, bright });

  /* zygomatic ring vs a grabbed throat */
  let resonance, resonanceTone;
  if (pressed && (weakBand || add.add > 0.84)) {
    resonance = '목에 붙들림 · 광대/입 열림 필요';
    resonanceTone = 'warn';
  } else if (!weakBand && !pressed) {
    resonance = style === 'belting' ? '광대·트웽 링 열림 (목 잡힘 없음)' : '광대 위 공명 열림 (목 잡힘 없음)';
    resonanceTone = 'good';
  } else if (weakBand) {
    resonance = '광대·입 열림 필요 (울림 약함)';
    resonanceTone = 'soft';
  } else {
    resonance = '공명 보통 · 목 힘 살짝 풀기';
    resonanceTone = 'soft';
  }

  /* passaggio coaching badge — classical covering vs belting ring */
  const coverLim = style === 'classical' ? 3.4 : 4.6;
  let badge, badgeTone = 'good';
  if (!(f0 > 0) || !fr || !(fr.f1 > 0)) {
    badge = '발성 대기 · 소리를 내면 분석합니다';
    badgeTone = 'idle';
  } else if (tongue.backed && (zone.code === 1 || zone.code === 2 || zone.code >= 3)) {
    badge = '혀 뒤로 당김 주의 · 설대 띄우기';
    badgeTone = 'warn';
  } else if (add.add > 0.82 && add.h1h2 != null && add.h1h2 < (style === 'belting' ? -8 : -6)) {
    badge = style === 'belting' ? '벨팅 과압 주의 · 광대/입 열고 하복부 탄성' : '성대 과압·눌림 주의';
    badgeTone = 'warn';
  } else if (add.add < 0.2) {
    badge = '성문 열림(브레이크 주의)';
    badgeTone = 'warn';
  } else if (zone.code === 2) {
    if (style === 'classical') {
      badge = f1f0 > coverLim ? '2차 빠사지오 · 커버링 더 필요' : '2차 빠사지오 · 커버링 안정';
      badgeTone = f1f0 > coverLim ? 'soft' : 'good';
    } else {
      badge = weakBand ? '2차 빠사지오 · 트웽 링 더 필요' : f1f0 > coverLim ? '벨팅 · 모음이 너무 열림' : '벨팅 · 링 유지 안정';
      badgeTone = weakBand || f1f0 > coverLim ? 'soft' : 'good';
    }
  } else if (zone.code === 1) {
    if (style === 'classical') {
      badge = f1f0 > coverLim ? '1차 빠사지오 · 모음 좁히기(커버링)' : '1차 빠사지오 · 커버링 안정';
      badgeTone = f1f0 > coverLim ? 'soft' : 'good';
    } else {
      badge = weakBand ? '1차 빠사지오 · 광대 링 올리기' : f1f0 > coverLim ? '벨팅 · 모음 살짝 모으기' : '벨팅 · 흉성-믹스 유지 안정';
      badgeTone = weakBand || f1f0 > coverLim ? 'soft' : 'good';
    }
  } else if (zone.code === 3) {
    badge = '2차 위 고음 · 지지와 커버링 유지';
    badgeTone = 'soft';
  } else {
    badge = style === 'belting' ? '저음 벨팅 · 말하듯 편하게' : '흉성 구간 · 모음·지지 유지';
    badgeTone = 'soft';
  }

  return {
    f0, note: f0 > 0 ? noteLabel(f0) : '—', stretch,
    stretchLabel: stretchLabel(stretch),
    add, zone, support, tongue, ring, bright, band, weakBand, tension,
    ringLabel: ringLabel(ring),
    bandLabel: bandLabel(band, style),
    resonance, resonanceTone,
    f1, f1f0, badge, badgeTone, style,
    voice: v,
    active: S.live.active || S.mode === 'sim' || S.mode === 'file',
  };
}

/* ---------------- personal calibration (1 s on [아]) ---------------- */
function calStatus(text) {
  const el = $('calStatus');
  if (el) el.textContent = text;
  const toast = $('calToast');
  if (toast) {
    toast.textContent = text;
    toast.classList.toggle('warn', /먼저|적지|다시|충분/.test(text));
    clearTimeout(calStatus.timer);
    calStatus.timer = setTimeout(() => { if (toast.textContent === text) toast.textContent = ''; }, 6000);
  }
}

function startCalibration() {
  if (!S.live.active) {
    calStatus('먼저 실시간 마이크를 켜고 [아]로 불러 주세요');
    return;
  }
  S.live.cal = { t0: S.live.now, samples: [] };
  calStatus('지금 [아]로 1초간 불러 주세요…');
}

function finishCalibration() {
  const L = S.live;
  const cal = L.cal;
  L.cal = null;
  if (!cal) return;
  const good = cal.samples.filter((s) => isFinite(s.scale) && s.scale > 0.5);
  if (good.length < 2) {
    calStatus('충분히 들리지 않았습니다 · [아]로 조금 더 크게 다시 시도해 주세요');
    return;
  }
  const measured = median(good.map((s) => s.scale));
  S.cal.factor = clamp(measured / voiceType().tract, 0.82, 1.22);
  S.cal.locked = true;
  S.cal.measured = { f1: median(good.map((s) => s.f1)), f2: median(good.map((s) => s.f2)), scale: measured, at: Date.now() };
  refreshVoice();
  updateCalUI();
  savePrefs();
  calStatus('보정 완료 · 성도 기준 ×' + S.cal.factor.toFixed(2) + ' (F1 ' + Math.round(S.cal.measured.f1) + ' / F2 ' + Math.round(S.cal.measured.f2) + ' Hz)');
}

function updateCalUI() {
  const sl = $('calSlider');
  if (sl) sl.value = String(Math.round(S.cal.factor * 100));
  const rd = $('calRead');
  if (rd) rd.textContent = '×' + S.cal.factor.toFixed(2) + (S.cal.locked ? ' · 내 기준' : ' · 기본');
  const hint = $('voiceHint');
  if (hint) {
    const v = voiceType();
    hint.textContent = v.kr + ' · 1차 ' + v.primoLabel + ' (' + v.primoC + ' Hz) / 2차 ' + v.secLabel + ' (' + v.secC + ' Hz). ' + v.hint;
  }
  for (const b of document.querySelectorAll('#voiceChips .chip')) {
    const on = b.dataset.voice === S.voice;
    b.classList.toggle('is-on', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  const sel = $('voiceSelect');
  if (sel) sel.value = S.voice;
}

/* ---------------- panel updates (성대·빠사지오·몸통) ---------------- */
function txt(id, s) {
  const el = $(id);
  if (el && el.textContent !== s) el.textContent = s;
}
function setBar(id, frac) {
  const el = $(id);
  if (el) el.style.width = (clamp(frac, 0, 1) * 100).toFixed(1) + '%';
}
function setTone(el, tone) {
  if (!el) return;
  el.classList.remove('tone-good', 'tone-warn', 'tone-soft', 'tone-idle');
  if (tone) el.classList.add('tone-' + tone);
}
function hzToPct(f, lo, hi) {
  return (Math.log(clamp(f, lo, hi) / lo) / Math.log(hi / lo)) * 100;
}

function updateVoicePanels(ev) {
  if (!ev) return;
  const v = ev.voice;
  /* 성대 신전·내전 */
  const st = ev.stretch;
  txt('vfStretch', st == null ? '—' : Math.round(st * 100) + '% · ' + ev.stretchLabel);
  setBar('vfStretchBar', st == null ? 0 : st);
  txt('vfThick', st == null ? '—' : (st < 0.3 ? '두껍고 짧음' : st < 0.62 ? '중간' : '얇고 김'));
  txt('vfAdd', ev.add.label);
  setBar('vfAddBar', ev.add.add);
  txt('vfH1H2', ev.add.h1h2 == null ? '—' : (ev.add.h1h2 >= 0 ? '+' : '') + ev.add.h1h2.toFixed(1) + ' dB');
  txt('vfStatus', ev.add.label === '균형 내전' ? '피열연골이 후방에서 균형 있게 받침' : ev.add.label === '많이 열림(기식/바람)' ? '성문이 덜 닫혀 바람이 섞임' : '성문을 눌러 닫고 있음');

  /* 빠사지오 */
  const badge = $('pgBadge');
  txt('pgBadge', ev.badge);
  setTone(badge, ev.badgeTone);
  txt('pgZoneText', ev.zone.label + (ev.note !== '—' ? ' · ' + ev.note : ''));
  txt('pgTongue', ev.tongue.height == null ? '—' : (ev.tongue.front > 0.62 ? '앞' : ev.tongue.front > 0.36 ? '중간' : '뒤') + ' · ' + (ev.tongue.height > 0.62 ? '높음' : ev.tongue.height > 0.36 ? '중간' : '낮음'));
  txt('pgCover', ev.f1 > 0 && ev.f1f0 > 0 && ev.zone.code >= 1 ? Math.round(ev.f1) + ' Hz · ' + ev.f1f0.toFixed(1) + '×f0' : '—');
  txt('pgAdd', ev.add.short);
  txt('pgHint', ev.tongue.msg + ' · ' + ev.resonance);
  setTone($('pgTongue'), ev.tongue.backed ? 'warn' : 'good');

  /* ladder geometry (log Hz) */
  const lo = v.f0Lo * 0.8, hi = v.f0Hi * 1.05;
  const p1 = hzToPct(v.primo[0], lo, hi), p1b = hzToPct(v.primo[1], lo, hi);
  const p2 = hzToPct(v.sec[0], lo, hi), p2b = hzToPct(v.sec[1], lo, hi);
  const z1 = $('pgZone1'), z2 = $('pgZone2');
  if (z1) { z1.style.left = p1.toFixed(1) + '%'; z1.style.width = Math.max(6, p1b - p1).toFixed(1) + '%'; }
  if (z2) { z2.style.left = p2.toFixed(1) + '%'; z2.style.width = Math.max(6, p2b - p2).toFixed(1) + '%'; }
  txt('pgZone1Note', v.primoLabel);
  txt('pgZone2Note', v.secLabel);
  const mark = $('pgMark');
  if (mark) {
    if (ev.f0 > 0) {
      mark.style.display = 'block';
      mark.style.left = hzToPct(ev.f0, lo, hi).toFixed(1) + '%';
      mark.classList.toggle('in-zone', ev.zone.code >= 1);
    } else {
      mark.style.display = 'none';
    }
  }
  for (const id of ['pgl0', 'pgl1', 'pgl2', 'pgl3']) {
    const el = $(id);
    if (el) el.textContent = id === 'pgl0' ? Math.round(lo) + 'Hz' : id === 'pgl3' ? Math.round(hi) + 'Hz' : '';
  }

  /* 광대 공명 · 피열근 효율 */
  txt('resBadge', ev.resonance);
  setTone($('resBadge'), ev.resonanceTone);
  txt('resRing', ev.band == null ? '—' : (ev.band >= 0 ? '+' : '') + ev.band.toFixed(1) + ' dB');
  txt('resRingLabel', ev.bandLabel);
  txt('resH1H2', ev.add.h1h2 == null ? '—' : (ev.add.h1h2 >= 0 ? '+' : '') + ev.add.h1h2.toFixed(1) + ' dB');
  txt('resState', ev.resonanceTone === 'good' ? (styleMode() === 'belting' ? '광대·트웽 링으로 받침' : '광대 울림 · 목 힘 없음') : ev.resonanceTone === 'warn' ? '목에 붙들림' : '울림 부족');

  /* 혀끝 · 혀등 · 설대 (3점 혀 모양) */
  txt('tongueTip', ev.tongue.tipLabel);
  txt('tongueBody', ev.tongue.bodyLabel);
  txt('tongueRoot', ev.tongue.rootLabel);
  const tTip = $('tongueTipBadge'), tBody = $('tongueBodyBadge'), tRoot = $('tongueRootBadge');
  if (tTip) { tTip.classList.toggle('good', ev.tongue.tip != null && ev.tongue.tip > 0.6); tTip.classList.toggle('warn', false); }
  if (tBody) tBody.classList.toggle('good', ev.tongue.height != null && ev.tongue.height > 0.5);
  if (tRoot) {
    tRoot.classList.toggle('warn', !!ev.tongue.backed);
    tRoot.classList.toggle('good', !ev.tongue.backed && ev.tongue.height != null);
  }

  /* 목·몸 텐션 */
  const ten = ev.tension;
  txt('tensionScore', ten ? String(ten.score) : '—');
  txt('tensionLabel', ten ? ten.label : '소리를 내면 계산됩니다');
  const needle = $('tensionNeedle');
  if (needle) needle.style.left = (ten ? ten.score : 46) + '%';
  txt('tensionH1H2', ten && ten.h1h2 != null ? (ten.h1h2 >= 0 ? '+' : '') + ten.h1h2.toFixed(1) + ' dB' : '—');
  txt('tensionTilt', ten && ten.bright != null ? ten.bright.toFixed(1) + ' dB' : '—');
  txt('tensionJitter', ten ? '±' + Math.round(ten.jitter) + '¢ · ' + Math.round(ten.shim * 100) + '%' : '—');
  txt('tensionRootMetric', ev.tongue.height == null ? '—' : ev.tongue.backed ? '눌림·당김' : '떠 있음');
  txt('tensionBadge', ten ? ten.label : '발성 대기');
  setTone($('tensionBadge'), ten ? (ten.score < 34 ? 'soft' : ten.score < 60 ? 'good' : ten.score < 78 ? 'warn' : 'warn') : 'idle');
  if (ten) {
    const nd = $('tensionNote');
    if (nd) nd.textContent = ten.score > 84
      ? '목으로 밀어 올리는 신호 · 광대/입 공간을 열고 하복부 탄성으로 받치세요. 전신 정렬은 아래 가이드 참고.'
      : ten.score >= 60
        ? '조금 조이는 구간입니다 · 턱·혀 힘을 빼고 호흡 압력으로 받치세요. 전신 정렬은 아래 가이드 참고.'
        : ten.score < 34
          ? '이완은 좋지만 성문 접촉이 적습니다 · 공기를 조금 줄이고 성대 접촉을 살짝 더해 보세요.'
          : '균형 지지 구간입니다 · 마이크는 성대·후두만 잽니다. 전신 정렬은 아래 가이드 참고.';
  }

  /* 발성 코치 한 줄 */
  const c = coachLine(ev);
  txt('coachLive', c.text);
  const box = $('coachLiveBox');
  if (box) {
    box.classList.remove('warn', 'soft', 'idle', 'good');
    box.classList.add(c.tone);
  }
  const ic = $('coachTone');
  if (ic) ic.textContent = c.tone === 'warn' ? '▲' : c.tone === 'good' ? '◆' : '◇';

  /* 호흡 지지 처방 — 음성학 교정 · 몸 밸런스 교정 두 줄 */
  const rxc = supportRx(ev);
  const fix = $('coachFix');
  if (rxc) {
    txt('cfPhon', rxc.phon);
    txt('cfBody', rxc.body);
    if (fix) {
      fix.classList.remove('warn', 'soft', 'good', 'caution');
      fix.classList.add(rxc.tone === 'caution' ? 'warn' : rxc.tone === 'warn' ? 'warn' : rxc.tone === 'good' ? 'good' : 'soft');
    }
  } else {
    txt('cfPhon', '소리를 내면 성대·공명 교정이 여기에 나옵니다');
    txt('cfBody', '아포지오·정렬 교정이 여기에 나옵니다');
    if (fix) { fix.classList.remove('warn', 'soft', 'good', 'caution'); fix.classList.add('soft'); }
  }

  /* 호흡 지지 · 정렬 */
  const sup = ev.support;
  txt('supScore', sup ? String(sup.score) : '—');
  txt('supLabel', sup ? sup.label : '발성 대기');
  setBar('supBar', sup ? sup.score / 100 : 0);
  setTone($('supBadge'), sup ? (sup.score >= 70 ? 'good' : sup.score >= 45 ? 'soft' : 'warn') : 'idle');
  txt('supBadge', sup ? sup.label : '발성 대기');
  txt('supDetail', sup ? '음량 흔들림 ' + Math.round(sup.cv * 100) + '% · 음정 흔들림 ±' + Math.round(sup.rough) + '¢' : '마이크로 소리를 내면 계산됩니다');
  txt('alignNote', ev.zone.code >= 2 ? '2차 구간 · 발끝까지 지지선 유지' : ev.zone.code >= 1 ? '1차 구간 · 골반·둔근으로 바닥 지지' : '낮은 구간 · 갈비·횡격막 확장 유지');

  /* body alignment chain */
  const body = {
    bodyToe: ev.zone.code >= 2 || (sup && sup.score < 45),
    bodyAnkle: ev.zone.code >= 2,
    bodyKnee: ev.zone.code >= 2,
    bodyPelvis: ev.zone.code >= 1 || (sup && sup.score < 45),
    bodyAbdo: ev.zone.code >= 1 || (sup && sup.score < 45),
    bodyDia: true,
    bodyRib: true,
    bodyCheek: ev.resonanceTone === 'good',
  };
  for (const id in body) {
    const el = $(id);
    if (!el) continue;
    el.classList.toggle('is-on', !!body[id]);
    el.classList.toggle('is-alert', (id === 'bodyPelvis' || id === 'bodyDia') && sup && sup.score < 45);
  }
  const rootEl = $('bodyTongueRoot');
  if (rootEl) {
    rootEl.classList.toggle('is-alert', ev.tongue.backed);
    rootEl.classList.toggle('is-on', !ev.tongue.backed);
  }

  /* HUD vowel with confidence */
  const an = S.analysis;
  const vv = an && an.summary && an.summary.vowel;
  txt('hudVowel', vv ? (S.mode === 'sim' ? '[설정 ' : '[추정 ') + vv.sym + ']' + (S.mode !== 'sim' && an.summary.vowelConf ? ' ' + Math.round(an.summary.vowelConf * 100) + '%' : '') : '—');
  txt('sgTongueState', ev.tongue.backed ? '혀·설대 눌림 주의' : '혀·설대 유연하게 뜸');
  setTone($('sgTongueState'), ev.tongue.backed ? 'warn' : 'good');
}

/* ============================================================
   v5 — 정밀 분석 UI · 맞춤 연습 처방 · 드릴 게이트
   모든 수치는 '음향 추정'임을 화면에 함께 적는다.
   ============================================================ */
const DRILL = { on: false, done: false, key: null, item: null, holdStart: 0, count: 0, target: 5, holdMs: 3000, msg: '', lastItems: [] };

function v5Fresh() {
  const L = S.live;
  return !!(L.v5s && L.v5At && performance.now() - L.v5At < 1500);
}
function v5RecentFrames(sec) {
  const L = S.live;
  return L.frames.filter((f) => f.t > L.now - sec);
}
function v5Tone(el, tone) {
  if (!el) return;
  el.classList.remove('tone-good', 'tone-warn', 'tone-soft', 'tone-idle');
  el.classList.add('tone-' + tone);
}
function v5SetSplit(fillId, lId, rId, left, right, lText, rText) {
  const f = $(fillId);
  if (f) f.style.width = clamp(left, 0, 100).toFixed(1) + '%';
  txt(lId, lText);
  txt(rId, rText);
}
function v5SpecShare(lo, hi) {
  const L = S.live;
  const sp = L.specAvg, bz = L.specAvgBinHz;
  if (!sp || !bz) return null;
  const band = specBandDb(sp, bz, lo, hi, sp.length);
  const ref = specBandDb(sp, bz, 500, 1500, sp.length);
  if (!isFinite(band) || !isFinite(ref) || band < -110) return null;
  return clamp(50 + 2.4 * (band - ref + 18), 0, 100);
}
function v5DriftNow() {
  const h = S.live.driftHist;
  if (!h || !h.length) return null;
  const last = h[h.length - 1];
  const seg = h.filter((x) => x.t >= last.t - 0.8);
  const slope = seg.length > 2 ? seg[seg.length - 1].c - seg[0].c : 0;
  return { c: last.c, slope };
}

/* ---- 맞춤 연습 처방 후보 ---- */
function v5RxBuild(ui) {
  const s = S.live.v5s;
  if (!s || !ui) return [];
  const items = [];
  const push = (o) => items.push(o);
  /* v5.5 — 접촉률 목표는 장르 프리셋(오페라 45–65 · 벨팅 40–62 · 팝 35–55 …)을 따른다 */
  const gt = genre55Cq();
  if (s.nasal >= 40) push({
    key: 'nasal', sev: (s.nasal - 28) * 1.3,
    title: '비음(코소리) 줄이기',
    why: '비음 추정 ' + Math.round(s.nasal) + '% · 구강 공명보다 코 울림이 앞서요',
    drill: '코를 가볍게 막고 [아] 5초 → 코를 뗀 뒤 같은 느낌으로 [아] 5초 (3회)',
    cue: '“응—응”으로 연구개를 올린 감각을 기억하고, [아]에서 코가 울리지 않게',
    goal: { type: 'range', lo: 0, hi: 30, label: '비음 30% 이하' },
  });
  if (s.cq < gt[0] - 3) push({
    key: 'cqLow', sev: (gt[0] + 2 - s.cq) * 1.6,
    title: '성대 접촉 살짝 더 (기식성 줄이기)',
    why: '접촉률(CQ 추정) ' + Math.round(s.cq) + '% · ' + GENRES55[ST55.genre].kr + ' 목표 ' + gt[0] + '–' + gt[1] + '%보다 낮아 바람이 섞여요',
    drill: '“아—아”를 3초씩 3번, 두 번째마다 숨을 덜 내보내고 성대를 닫는 느낌으로',
    cue: '숨을 참지 말고, 공기를 줄이며 성대를 살짝 만나는 느낌',
    goal: { type: 'range', lo: gt[0], hi: gt[1] + 5, label: '접촉률 ' + gt[0] + '–' + (gt[1] + 5) + '%' },
  });
  if (s.cq > gt[1] + 3) push({
    key: 'cqHigh', sev: (s.cq - gt[1] + 4) * 1.6,
    title: '성대 과접촉 풀기',
    why: '접촉률(CQ 추정) ' + Math.round(s.cq) + '% · ' + GENRES55[ST55.genre].kr + ' 목표 ' + gt[0] + '–' + gt[1] + '%보다 높아 성대를 눌러 닫고 있어요',
    drill: '[흐—으] 5초로 성문을 가볍게 연 뒤, 같은 높이에서 [아] 3초',
    cue: '턱·설골을 놓고 하복부 탄성만으로 호흡을 얹기',
    goal: { type: 'range', lo: Math.max(20, gt[0] - 5), hi: gt[1], label: '접촉률 ' + Math.max(20, gt[0] - 5) + '–' + gt[1] + '%' },
  });
  if (ui.depth && ui.depth.score < 55) push({
    key: 'depth', sev: (58 - ui.depth.score) * 1.1,
    title: '호흡 깊이·아포지오 잡기',
    why: '호흡 깊이 추정 ' + ui.depth.score + '% · 음량·음정 흔들림과 얕은 지지가 함께 보여요',
    drill: '“스”로 5초 천천히 내보내기 ×3 → 같은 압력으로 [아] 5초 유지',
    cue: '갈비가 옆으로 열린 채 천천히 버티는 느낌, 배를 밀어내지 않기',
    goal: { type: 'range', lo: 60, hi: 100, label: '호흡 깊이 60% 이상' },
  });
  if (s.palatal < 40) push({
    key: 'velar', sev: (42 - s.palatal) * 1.2,
    title: '앞쪽(경구개) 초점 높이기',
    why: '경구개 ' + Math.round(s.palatal) + '% · 연구개 쪽(뒤)으로 소리가 기울어요',
    drill: '[이]→[에]를 5초씩, 윗니 뒤 경구개에 소리가 닿는 느낌으로',
    cue: '웃는 얼굴로 광대를 올리고, 혀끝을 아래 치아 뒤에 두기',
    goal: { type: 'range', lo: 40, hi: 62, label: '경구개 40–62%' },
  });
  if (s.palatal > 62) push({
    key: 'palatal', sev: (s.palatal - 58) * 1.1,
    title: '뒤쪽(연구개) 공명도 살리기',
    why: '경구개 ' + Math.round(s.palatal) + '% · 소리가 앞쪽으로만 몰려 있어요',
    drill: '[오]→[우]를 둥글게 5초씩, 목 안쪽이 열린 느낌으로',
    cue: '하품 전 입안처럼 연구개를 올리고, F1을 낮게 유지',
    goal: { type: 'range', lo: 38, hi: 60, label: '경구개 38–60%' },
  });
  if (ui.focus && ui.focus.active && ui.focus.score < 55) push({
    key: 'focus', sev: (58 - ui.focus.score) * 1.1,
    title: '고음 초점 전방으로 모으기',
    why: '고음 초점 추정 ' + ui.focus.score + '% · ' + ui.focus.label,
    drill: '[아]를 고음에서 2초 3번, 광대를 올리고 2–4kHz 링을 느끼며',
    cue: '소리가 윗니·광대 앞쪽에 모인다고 생각하고, 턱을 들지 않기',
    goal: { type: 'range', lo: 55, hi: 100, label: '고음 초점 55% 이상' },
  });
  /* v6.2 — SLS(세스 릭스) 처방 연결: 기식·과압·브리지 플립에 대표 드릴 */
  if (SLS.leak) push({
    key: 'slsGug', sev: 30,
    title: 'Gug — 성대 내전·후두 안정',
    why: '성대가 덜 닫혀 바람이 새요(기식성) · SLS는 g로 내전을 잡습니다',
    drill: '[구-구-구] 4초 ×3 → 같은 높이 [아] 4초로 확인',
    cue: '“g”에서 성대가 가볍게 만나는 감각, 후두는 중립에',
    goal: { type: 'range', lo: gt[0], hi: gt[1] + 5, label: '접촉률 ' + gt[0] + '–' + (gt[1] + 5) + '%' },
  });
  if (SLS.press) push({
    key: 'slsMum', sev: 28,
    title: 'Mum — 중립 후두·비강 공명',
    why: '과압·후두 상승 신호가 보여요 · SLS는 Mum으로 후두를 중립에 두고 비강 공명을 찾습니다',
    drill: '[험-험-험] 4초 ×3 → 같은 높이에서 [아→어] 모음 좁히기',
    cue: '코와 광대가 간질간질 · 후두를 내리지도 올리지도 않기',
    goal: { type: 'range', lo: 6, hi: 42, label: '비음 6–42% (Mum 공명)' },
  });
  if (SLS.flip) push({
    key: 'slsNay', sev: 26,
    title: 'Nay — 가벼운 브리지 연결',
    why: '브리지에서 소리가 끊기거나 뒤집혔어요(플립) · SLS는 Nay로 가볍게 붙여 넘깁니다',
    drill: '[네이-네이-네이] 3초 ×3 · 좁은 모음으로 같은 높이 재시도',
    cue: '소리를 밀지 말고 말하듯 가볍게 · 후두 위치는 그대로',
    goal: { type: 'range', lo: 50, hi: 100, label: '고음 초점 50% 이상' },
  });
  items.sort((a, b) => b.sev - a.sev);
  if (!items.length) {
    items.push({
      key: 'keep', sev: 0,
      title: '지금 좋은 균형 유지하기',
      why: '비음·접촉·호흡 깊이가 모두 권장 범위에 들어와요',
      drill: '[아]·[이]·[오]를 5초씩 이어 부르며 모음이 바뀔 때 접촉이 무너지지 않는지 확인',
      cue: '같은 지지 위에서 모음만 바뀌는 느낌',
      goal: null,
    });
  }
  return items.slice(0, 3);
}

function v5RenderRx(ui) {
  const list = $('rxList');
  if (!list) return;
  const items = v5RxBuild(ui);
  DRILL.lastItems = items;
  DRILL.items = {};
  for (const it of items) DRILL.items[it.key] = it;
  txt('rxLead', items[0] && items[0].sev > 0
    ? '지금 가장 먼저 고칠 한 가지부터 · 목표를 3초 유지하면 1회 성공'
    : '지금 측정으로는 크게 어긋난 곳이 없어요 · 유지 드릴을 권합니다');
  txt('v5RxLine', items[0].title + ' · ' + items[0].cue);
  list.innerHTML = items.map((it, idx) => {
    const btn = it.goal
      ? '<button class="mini-btn rx-start' + (DRILL.on && DRILL.key === it.key ? ' is-on' : '') + '" type="button" data-rx="' + it.key + '">' + (DRILL.on && DRILL.key === it.key ? '드릴 중…' : '이 드릴 시작') + '</button>'
      : '';
    return '<li class="rx-item' + (idx === 0 ? ' top' : '') + '">' +
      '<div class="rx-top"><b>' + it.title + '</b><span class="rx-sev">' + (idx === 0 ? '우선' : '다음') + '</span></div>' +
      '<p class="rx-why">' + it.why + '</p>' +
      '<p class="rx-drill"><i>연습</i>' + it.drill + '</p>' +
      '<p class="rx-cue"><i>감각</i>' + it.cue + '</p>' +
      '<div class="rx-foot"><span class="rx-goal">' + (it.goal ? '🎯 ' + it.goal.label + ' · 3초 유지 × 5회' : '🎯 유지 드릴') + '</span>' + btn + '</div>' +
      '</li>';
  }).join('');
}

/* ---- 드릴 게이트 ---- */
function v5DrillValue(key, ui) {
  const s = S.live.v5s;
  if (!s) return null;
  if (key === 'nasal') return s.nasal;
  if (key === 'cqLow' || key === 'cqHigh') return s.cq;
  if (key === 'depth') return ui.depth ? ui.depth.score : null;
  if (key === 'velar' || key === 'palatal') return s.palatal;
  if (key === 'focus') return ui.focus && ui.focus.active ? ui.focus.score : null;
  /* v6.2 — SLS 드릴 */
  if (key === 'slsGug') return s.cq;
  if (key === 'slsMum') return s.nasal;
  if (key === 'slsNay') return ui.focus && ui.focus.active ? ui.focus.score : null;
  if (key === 'slsTrill') return ui.depth ? ui.depth.score : null;
  return null;
}
function v5DrillStart(key) {
  const item = (DRILL.lastItems || []).find((x) => x.key === key) || (DRILL.items && DRILL.items[key]);
  if (!item || !item.goal) return;
  DRILL.on = true;
  DRILL.guide = false;
  DRILL.done = false;
  DRILL.key = key;
  DRILL.item = item;
  DRILL.holdStart = 0;
  DRILL.count = 0;
  DRILL.msg = '3초 유지하면 1회 성공 · 소리를 내면 바로 판정합니다';
  clearTimeout(DRILL.hideT);
  const box = $('drillBox');
  if (box) box.hidden = false;
  txt('drillName', item.title);
  txt('drillGoal', '🎯 ' + item.goal.label + ' · 3초 유지 × ' + DRILL.target + '회');
  v5DrillPaint();
}
function v5DrillStop() {
  DRILL.on = false;
  DRILL.guide = false;
  DRILL.holdStart = 0;
  const box = $('drillBox');
  if (box) box.hidden = true;
  const fbox = $('focusDrillBox');
  if (fbox) fbox.hidden = true;
  const fbtn = $('focusDrillBtn');
  if (fbtn) fbtn.textContent = '3초 드릴';
}
function v5DrillPaint() {
  txt('drillCount', DRILL.count + ' / ' + DRILL.target);
  txt('drillMsg', DRILL.msg || '');
  const track = $('drillTrack');
  if (track) track.classList.toggle('is-done', DRILL.done);
  v6FocusDrillPaint();
}

/* v6 집중 모드의 3초 드릴 표시 — 같은 DRILL 상태를 그대로 비춘다 */
function v6FocusDrillPaint() {
  const box = $('focusDrillBox');
  if (!box) return;
  box.hidden = !DRILL.on;
  const btn = $('focusDrillBtn');
  if (btn) btn.textContent = DRILL.on ? '드릴 중…' : '3초 드릴';
  if (!DRILL.on) return;
  txt('focusDrillName', (DRILL.item && DRILL.item.title) || '—');
  txt('focusDrillCount', DRILL.count + ' / ' + DRILL.target);
  txt('focusDrillMsg', DRILL.msg || '');
  const track = $('focusDrillTrack');
  if (track) track.classList.toggle('is-done', !!DRILL.done);
  const src = $('drillHold'), dst = $('focusDrillHold');
  if (src && dst) dst.style.width = src.style.width || '0%';
}
function v5DrillTick(now, ui) {
  if (!DRILL.on) return;
  /* v6.2 — 가이드 드릴(모음 좁히기 등 판정 지표가 없는 드릴): 시간만 세며 큐를 유지 */
  if (DRILL.guide) {
    const left = Math.max(0, Math.ceil(((DRILL.endAt || 0) - now) / 1000));
    DRILL.msg = (DRILL.item && DRILL.item.cue ? DRILL.item.cue + ' · ' : '') + left + '초 남음';
    const hold = $('drillHold');
    if (hold) hold.style.width = (100 * clamp(1 - left / (DRILL.guideSec || 60), 0, 1)).toFixed(1) + '%';
    v5DrillPaint();
    if (left <= 0) {
      DRILL.on = false;
      DRILL.guide = false;
      DRILL.msg = '드릴 완료 · 같은 자리에서 [아]로 확인해 보세요';
      v5DrillPaint();
    }
    return;
  }
  const v = v5DrillValue(DRILL.key, ui);
  const g = DRILL.item && DRILL.item.goal;
  if (v == null || !g) {
    DRILL.holdStart = 0;
    DRILL.msg = '소리를 내면 목표를 판정합니다';
    if ($('drillHold')) $('drillHold').style.width = '0%';
    v5DrillPaint();
    return;
  }
  const ok = v >= g.lo && v <= g.hi;
  if (ok) {
    if (!DRILL.holdStart) DRILL.holdStart = now;
    const p = clamp((now - DRILL.holdStart) / DRILL.holdMs, 0, 1);
    if ($('drillHold')) $('drillHold').style.width = (100 * p).toFixed(1) + '%';
    if (p >= 1) {
      DRILL.count++;
      DRILL.holdStart = now;
      DRILL.msg = DRILL.count >= DRILL.target ? '목표 5회 달성! 이 드릴을 마쳤어요' : '성공 +1 · 그대로 유지해 보세요';
      if (S.session && S.session.events) S.session.events.push({ type: 'drill', key: DRILL.key, at: S.live.now });
      if (DRILL.count >= DRILL.target) {
        DRILL.done = true;
        DRILL.on = false;
        if ($('drillHold')) $('drillHold').style.width = '100%';
      }
      v5DrillPaint();
      return;
    }
    DRILL.msg = '지금 ' + Math.round(v) + ' · 유지 중';
  } else {
    DRILL.holdStart = 0;
    if ($('drillHold')) $('drillHold').style.width = '0%';
    DRILL.msg = '지금 ' + Math.round(v) + ' · 목표 ' + (g.lo > 0 ? g.lo + '–' : '') + g.hi + '로 돌아오세요';
  }
  v5DrillPaint();
}

function v5FoldBoot() {
  /* 접기/펼치기 상태를 기기에 기억한다 — 연습 중 화면이 길어지지 않게 */
  for (const d of document.querySelectorAll('details.v5-fold')) {
    if (!d.id) continue;
    const key = 'vtl.v5fold.' + d.id;
    try {
      const v = localStorage.getItem(key);
      if (v === '1') d.open = true;
      else if (v === '0') d.open = false;
    } catch (e) { /* storage unavailable */ }
    d.addEventListener('toggle', () => {
      try { localStorage.setItem(key, d.open ? '1' : '0'); } catch (e) { /* ignore */ }
      if (d.open && d.id === 'foldViz') { drawSpectrum(); drawPassaggioMap(); }
    });
  }
}

function v5OnsetHistRender() {
  const el = $('onsetHist');
  if (!el) return;
  const now = performance.now();
  if (now - (S.live.onsetPaintAt || 0) < 500) return;
  S.live.onsetPaintAt = now;
  const arr = (S.live.onsetHist || []).slice(-5);   /* v5.5 — 마이크를 켜기 전에도 안전하게 */
  if (!arr.length) {
    if (el.innerHTML !== '<span class="oh-empty">어택 이력 없음</span>') el.innerHTML = '<span class="oh-empty">어택 이력 없음</span>';
    return;
  }
  el.innerHTML = arr.map((x) => {
    const short = x.key === 'balanced' ? '균형' : x.key === 'hard' ? '경성' : '기식';
    const tone = x.tone === 'good' ? 'good' : x.tone === 'warn' ? 'warn' : 'soft';
    return '<span class="oh-chip ' + tone + '" title="' + x.label + ' · 상승 ' + Math.round(x.rise) + 'ms">' + short + '</span>';
  }).join('');
}

/* ---- 메인 갱신 ---- */
function updateV5(ev) {
  const L = S.live;
  const now = performance.now();
  const s = L.v5s;
  const live = S.mode === 'live';
  if (live && L.frames.length && now - (L.flowAt || 0) > 320) v5ScanFlows();

  /* 성대 단면 CT/TA */
  if (s) {
    txt('foldCt', Math.round(s.ct) + '%');
    txt('foldTa', Math.round(s.ta) + '%');
    txt('foldContact', Math.round(s.contact) + '%');
  }

  const rec = v5RecentFrames(2.6);
  const hz = ev && ev.f0 > 0 ? ev.f0 : (L.frames.length ? L.frames[L.frames.length - 1].f0 : 0);
  const ready = !!(s && v5Fresh() && live);
  const ui = { depth: ready ? v5Depth(rec, camStillScore()) : null };
  ui.vib = L.summary && L.summary.vib ? L.summary.vib : null;
  ui.focus = ready ? v5Focus(rec, hz, s) : null;
  ui.split = ready ? v5StyleSplit(s, ui.vib) : null;
  ui.leak = ready ? v5Leak(rec, s, ev && ev.tension ? ev.tension.score : null, ev ? ev.ring : null, ui.depth ? ui.depth.score : null) : null;
  ui.camStill = camStillScore();

  if (!ready) {
    for (const id of ['v5Cq', 'v5Nasal', 'v5Focus', 'v5Depth', 'coreCq', 'coreNasal', 'coreDepth', 'coreFocus']) txt(id, '—');
    for (const id of ['v5CqBar', 'v5NasalBar', 'v5FocusBar', 'v5DepthBar', 'coreCqBar', 'coreNasalBar', 'coreDepthBar', 'coreFocusBar']) setBar(id, 0);
    txt('coreCqSub', '목표 ' + genre55Band().cq[0] + '–' + genre55Band().cq[1] + '%'); txt('coreNasalSub', '구강 위주 <30');
    txt('coreDepthSub', '깊은 지지 ≥60'); txt('coreFocusSub', '앞쪽 초점 ≥58');
    txt('v5CqSub', live ? '소리를 내면 측정' : '실시간 마이크에서 측정');
    txt('v5NasalSub', '구강 위주 ↔ 과비음');
    txt('v5FocusSub', '고음에서 2–4kHz 집중도');
    txt('v5DepthSub', '얕은 흉식 ↔ 깊은 아포지오');
    v5SetSplit('v5PalatalFill', 'v5PalatalL', 'v5PalatalR', 50, 50, '경구개 50%', '연구개 50%');
    v5SetSplit('v5StyleFill', 'v5ClassicL', 'v5StyleR', 50, 50, '성악 50%', '보컬 50%');
    txt('v5PalatalK', '50 : 50');
    txt('v5StyleK', '50 : 50');
    v5Tone($('v5LeakBadge'), 'idle');
    txt('v5LeakBadge', '측정 대기');
    txt('v5LeakMsg', '실시간 마이크를 켜고 소리를 내면 누출 원인을 판정합니다');
    txt('v5VibRate', '—'); txt('v5VibDepth', '—'); txt('v5VibReg', '—'); txt('v5VibStatus', '실시간 마이크에서 측정');
    txt('v5OnsetBadge', '대기'); v5Tone($('v5OnsetBadge'), 'idle');
    txt('v5OnsetMsg', '첫소리를 내면 기식성·균형·경성 어택을 판별합니다');
    v5OnsetHistRender();
    txt('v5PrepBadge', '대기'); v5Tone($('v5PrepBadge'), 'idle');
    txt('v5PrepMsg', '프레이즈 전 들숨을 함께 봅니다');
    txt('v5Legato', '—'); txt('v5LegatoSub', '모음이 바뀌는 순간의 접촉·공명 연결');
    txt('v5Recovery', '—'); txt('v5RecoverySub', '자음 뒤 공명·접촉 회복');
    txt('driftNow', '—'); txt('driftTrend', '중심');
    drawSpectrum();
    drawDrift();
    drawVibSpark(null);
    v5DrillTick(now, ui);
    return;
  }

  /* ② 접촉률 */
  const cq = Math.round(s.cq);
  txt('v5Cq', cq + '%');
  txt('coreCq', cq + '%');
  setBar('v5CqBar', s.cq / 100);
  setBar('coreCqBar', s.cq / 100);
  /* v5.5 — 접촉률 라벨·색도 장르 목표 범위를 기준으로 */
  const gtc = genre55Cq();
  const cqLab = cq < gtc[0] - 8 ? '기식성 (덜 닫힘)' : cq < gtc[0] ? '약간 기식' : cq <= gtc[1] ? '목표 범위 접촉' : cq <= gtc[1] + 10 ? '단단한 접촉' : '압착·과접촉';
  const cqOk55 = cq >= gtc[0] && cq <= gtc[1] + 5;
  txt('v5CqSub', cqLab);
  txt('coreCqSub', cqLab);
  v5Tone($('v5CqSub'), cqOk55 ? 'good' : 'warn');
  v5Tone($('coreCqSub'), cqOk55 ? 'good' : 'warn');

  /* ① 비음 */
  const nas = Math.round(s.nasal);
  txt('v5Nasal', nas + '%');
  txt('coreNasal', nas + '%');
  setBar('v5NasalBar', s.nasal / 100);
  setBar('coreNasalBar', s.nasal / 100);
  const nasLab = nas < 30 ? '구강 공명 위주' : nas <= 55 ? '적정 비강 울림' : nas <= 65 ? '다소 콧소리' : '과비음 (연구개 하강 의심)';
  txt('v5NasalSub', nasLab);
  txt('coreNasalSub', nasLab);
  v5Tone($('v5NasalSub'), nas <= 55 ? 'good' : 'warn');
  v5Tone($('coreNasalSub'), nas <= 55 ? 'good' : 'warn');

  /* ⑤ 고음 초점 */
  if (ui.focus) {
    txt('v5Focus', ui.focus.score + '%');
    txt('coreFocus', ui.focus.score + '%');
    setBar('v5FocusBar', ui.focus.score / 100);
    setBar('coreFocusBar', ui.focus.score / 100);
    txt('v5FocusSub', ui.focus.label + (ui.focus.active ? '' : ' · 기준 음역 참고'));
    txt('coreFocusSub', ui.focus.label + (ui.focus.active ? '' : ' · 참고'));
    v5Tone($('v5FocusSub'), ui.focus.score >= 58 ? 'good' : 'warn');
    v5Tone($('coreFocusSub'), ui.focus.score >= 58 ? 'good' : 'warn');
  }

  /* ⑦ 경구개 : 연구개 */
  const pal = Math.round(s.palatal);
  v5SetSplit('v5PalatalFill', 'v5PalatalL', 'v5PalatalR', pal, 100 - pal, '경구개 ' + pal + '%', '연구개 ' + (100 - pal) + '%');
  txt('v5PalatalK', pal + ' : ' + (100 - pal));

  /* ⑧ 성악 : 보컬 */
  const sp = ui.split;
  v5SetSplit('v5StyleFill', 'v5ClassicL', 'v5StyleR', sp.classical, sp.vocal, '성악 ' + sp.classical + '%', '보컬 ' + sp.vocal + '%');
  txt('v5StyleK', sp.classical + ' : ' + sp.vocal);

  /* ④ 호흡 누출 */
  const lk = ui.leak;
  if (lk) {
    txt('v5LeakBadge', lk.label);
    v5Tone($('v5LeakBadge'), lk.key === 'none' ? 'good' : 'warn');
    txt('v5LeakMsg', lk.msg);
  }

  /* ⑩ 호흡 깊이 */
  const dp = ui.depth;
  if (dp) {
    txt('v5Depth', dp.score + '%');
    txt('coreDepth', dp.score + '%');
    setBar('v5DepthBar', dp.score / 100);
    setBar('coreDepthBar', dp.score / 100);
    txt('v5DepthSub', dp.label);
    txt('coreDepthSub', dp.label);
    v5Tone($('v5DepthSub'), dp.score >= 60 ? 'good' : dp.score >= 40 ? 'soft' : 'warn');
    v5Tone($('coreDepthSub'), dp.score >= 60 ? 'good' : dp.score >= 40 ? 'soft' : 'warn');
  }

  /* ⑤ 비브라토 */
  const vb = ui.vib;
  if (vb && vb.depth >= 4) {
    txt('v5VibRate', vb.rate.toFixed(1) + ' Hz');
    txt('v5VibDepth', '±' + vb.depth.toFixed(0) + '¢');
    txt('v5VibReg', (vb.reg == null ? '—' : vb.reg + '%'));
    txt('v5VibStatus', vb.status);
    v5Tone($('v5VibStatus'), vb.rate >= 4.5 && vb.rate <= 7.1 && vb.depth >= 22 && vb.depth <= 110 ? 'good' : 'warn');
  } else {
    txt('v5VibRate', '—'); txt('v5VibDepth', '—'); txt('v5VibReg', '—');
    txt('v5VibStatus', '충분히 길게 소리를 내면 계산됩니다');
  }

  /* ③ 첫소리 어택 · ② 예비 호흡 · ① 레가토 · ④ 자음 복귀 */
  const on = L.flows && L.flows.onset;
  if (on) {
    txt('v5OnsetBadge', on.label);
    v5Tone($('v5OnsetBadge'), on.tone);
    txt('v5OnsetMsg', on.msg);
  }
  v5OnsetHistRender();
  const pr = L.flows && L.flows.prep;
  if (pr) {
    txt('v5PrepBadge', pr.label);
    v5Tone($('v5PrepBadge'), pr.tone);
    txt('v5PrepMsg', pr.msg + (pr.note !== '—' ? ' · ' + pr.note + ' 진입' : ''));
  }
  const lg = L.flows && L.flows.legato;
  txt('v5Legato', L.flows && L.flows.legatoAvg != null ? L.flows.legatoAvg + '%' : '—');
  if (lg) {
    txt('v5LegatoSub', (lg.from ? '[' + lg.from + ']→[' + lg.to + '] · ' : '') + lg.label);
    v5Tone($('v5LegatoSub'), lg.score >= 75 ? 'good' : 'warn');
  }
  const rc = L.flows && L.flows.recovery;
  txt('v5Recovery', rc ? (rc.ms <= 20 ? '즉시' : rc.ms + ' ms') : '—');
  if (rc) {
    txt('v5RecoverySub', '직전 접촉 ' + Math.round(rc.preCq) + '%로 복귀 · ' + (rc.ms <= 180 ? '빠른 회복' : rc.ms <= 300 ? '보통' : '느린 회복'));
    v5Tone($('v5RecoverySub'), rc.ms <= 200 ? 'good' : 'warn');
  }

  /* ③ 음정 편차 */
  const dr = v5DriftNow();
  if (dr) {
    txt('driftNow', (dr.c >= 0 ? '+' : '') + Math.round(dr.c) + '¢');
    txt('driftTrend', dr.slope > 2.5 ? '샤프 쪽으로' : dr.slope < -2.5 ? '플랫 쪽으로' : '중심 유지');
    v5Tone($('driftTrend'), Math.abs(dr.c) <= 10 ? 'good' : Math.abs(dr.c) <= 25 ? 'soft' : 'warn');
  }

  /* 성도 뷰 연구개 추정 */
  if ($('sgVelum')) {
    txt('sgVelum', nas <= 35 ? '닫힘 (비음 ' + nas + '%)' : '내려앉음 의심 ' + nas + '%');
  }
  if ($('sgBadgeNasal')) txt('sgBadgeNasal', nas <= 35 ? '비강 닫힘 ' + (100 - nas) + '%' : '비강 열림 추정 ' + nas + '%');

  /* 스펙트럼 · 지도 */
  const gBand = genre55Band();
  const share = v5SpecShare(gBand.lo, gBand.hi);
  txt('specShare', share == null ? '—' : '적중 ' + Math.round(share) + '%');
  txt('specBand', gBand.kr + ' · ' + gBand.cue);
  drawSpectrum();
  if (now - (L.pmapAt || 0) > 400) { L.pmapAt = now; drawPassaggioMap(); }
  drawDrift();
  drawVibSpark(ui.vib);

  v5DrillTick(now, ui);
  if (now - (L.rxAt || 0) > 900) { L.rxAt = now; v5RenderRx(ui); }
}

function camStillScore() {
  if (!(CAM.on && CAM.sm && CAM.delta)) return null;
  const d = CAM.delta;
  const v = Math.abs(d.pitchDelta) + Math.abs(CAM.sm.yaw) * 0.35 + Math.abs(CAM.sm.roll) * 0.35;
  return clamp(1 - v / 9, 0, 1);
}

/* ---- 그래프: 비브라토 스파크라인 ---- */
function drawVibSpark(vb) {
  const cv = $('vibSpark');
  if (!cv) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.9)';
  g.fillRect(0, 0, w, h);
  g.strokeStyle = 'rgba(255,255,255,0.08)';
  g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
  const wave = S.live.vibWave || (vb && vb.wave) || [];
  const arr = (vb && vb.wave && vb.wave.length) ? vb.wave : wave;
  if (!arr || arr.length < 2) {
    g.fillStyle = 'rgba(180,220,230,0.45)';
    g.font = '9px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('비브라토 파형', w / 2, h / 2 + 3);
    return;
  }
  let mxc = 1;
  for (const p of arr) mxc = Math.max(mxc, Math.abs(p.c));
  g.beginPath();
  for (let i = 0; i < arr.length; i++) {
    const x = (i / (arr.length - 1)) * w;
    const y = h / 2 - (arr[i].c / mxc) * (h / 2 - 3);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  }
  g.strokeStyle = 'rgba(94,234,212,0.95)';
  g.lineWidth = 1.6;
  g.stroke();
  g.fillStyle = 'rgba(190,225,235,0.5)';
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'left';
  g.fillText('±' + Math.round(mxc) + '¢', 3, 10);
}

/* ---- 그래프: ±50센트 편차 띠 ---- */
function drawDrift() {
  const cv = $('driftCanvas');
  if (!cv) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  const L = S.live;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.92)';
  g.fillRect(0, 0, w, h);
  const mid = h / 2, amp = h / 2 - 2;
  const yOf = (c) => mid - (clamp(c, -50, 50) / 50) * amp;
  g.fillStyle = 'rgba(16,185,129,0.14)';
  g.fillRect(0, yOf(10), w, yOf(-10) - yOf(10));
  g.fillStyle = 'rgba(251,191,36,0.07)';
  g.fillRect(0, yOf(25), w, yOf(10) - yOf(25));
  g.fillRect(0, yOf(-10), w, yOf(-25) - yOf(-10));
  g.strokeStyle = 'rgba(16,185,129,0.55)';
  g.beginPath(); g.moveTo(0, yOf(0)); g.lineTo(w, yOf(0)); g.stroke();
  g.strokeStyle = 'rgba(255,255,255,0.10)';
  for (const c of [25, -25]) { g.beginPath(); g.moveTo(0, yOf(c)); g.lineTo(w, yOf(c)); g.stroke(); }
  const hist = L.driftHist || [];
  if (hist.length < 2) {
    g.fillStyle = 'rgba(180,220,230,0.45)';
    g.font = '8.5px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('소리를 내면 ±50¢ 편차가 흐릅니다', w / 2, mid + 3);
    return;
  }
  const now = hist[hist.length - 1].t;
  const span = 6;
  const xOf = (t) => w - ((now - t) / span) * w;
  g.beginPath();
  let pen = false;
  for (const p of hist) {
    if (p.t < now - span) { pen = false; continue; }
    const x = xOf(p.t), y = yOf(p.c);
    if (!pen) { g.moveTo(x, y); pen = true; } else g.lineTo(x, y);
  }
  g.strokeStyle = 'rgba(94,234,212,0.95)';
  g.lineWidth = 1.6;
  g.stroke();
  const last = hist[hist.length - 1];
  g.fillStyle = Math.abs(last.c) <= 10 ? '#34d399' : Math.abs(last.c) <= 25 ? '#fbbf24' : '#fb7185';
  g.beginPath(); g.arc(w - 3, yOf(last.c), 3, 0, TAU); g.fill();
  g.fillStyle = 'rgba(190,225,235,0.5)';
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'left';
  g.fillText('♯ +50', 3, 10);
  g.textAlign = 'left';
  g.fillText('♭ −50', 3, h - 3);
}

/* ---- 그래프: 실시간 스펙트럼 + 목표 공명대 ---- */
function drawSpectrum() {
  const cv = $('specCanvas');
  if (!cv) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  const L = S.live;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.94)';
  g.fillRect(0, 0, w, h);
  const padL = 24, padR = 6, padT = 16, padB = 14;
  const IW = w - padL - padR, IH = h - padT - padB;
  const fMin = 80, fMax = 5000;
  const xOf = (f) => padL + (Math.log(f / fMin) / Math.log(fMax / fMin)) * IW;
  const sp = L.specAvg, bz = L.specAvgBinHz;
  let maxDb = -30;
  if (sp && bz) for (let b = 1; b < sp.length; b++) { const f = b * bz; if (f >= fMin && f <= fMax) maxDb = Math.max(maxDb, sp[b]); }
  const topDb = Math.ceil(maxDb + 6), botDb = topDb - 55;
  const yOf = (db) => padT + (1 - clamp((db - botDb) / (topDb - botDb), 0, 1)) * IH;
  /* 목표 공명대 */
  const cls = styleMode() === 'classical';
  /* v5.5 — 장르 프리셋이 목표 공명대를 정한다(없으면 스타일 기본값) */
  const g55 = (typeof GENRES55 !== 'undefined' && ST55 && GENRES55[ST55.genre]) ? GENRES55[ST55.genre] : null;
  const lo = g55 ? g55.band[0] : (cls ? 2500 : 3000);
  const hi = g55 ? g55.band[1] : (cls ? 3500 : 4000);
  const bx0 = xOf(lo), bx1 = xOf(hi);
  const grad = g.createLinearGradient(bx0, 0, bx1, 0);
  grad.addColorStop(0, cls ? 'rgba(94,234,212,0.10)' : 'rgba(251,113,133,0.13)');
  grad.addColorStop(1, cls ? 'rgba(94,234,212,0.22)' : 'rgba(251,113,133,0.25)');
  g.fillStyle = grad;
  g.fillRect(bx0, padT, bx1 - bx0, IH);
  g.strokeStyle = cls ? 'rgba(94,234,212,0.45)' : 'rgba(251,113,133,0.5)';
  g.setLineDash([3, 3]);
  g.beginPath(); g.moveTo(bx0, padT); g.lineTo(bx0, padT + IH); g.moveTo(bx1, padT); g.lineTo(bx1, padT + IH); g.stroke();
  g.setLineDash([]);
  /* 격자 */
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'center';
  for (const f of [100, 250, 500, 1000, 2000, 3000, 4000]) {
    const x = xOf(f);
    g.strokeStyle = 'rgba(255,255,255,0.06)';
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + IH); g.stroke();
    g.fillStyle = 'rgba(190,225,235,0.4)';
    g.fillText(f >= 1000 ? f / 1000 + 'k' : String(f), x, h - 4);
  }
  g.textAlign = 'left';
  g.fillStyle = 'rgba(190,225,235,0.42)';
  g.fillText(topDb + 'dB', 1, padT + 4);
  g.fillText(botDb + 'dB', 1, padT + IH);
  /* 내 스펙트럼 (픽셀마다 구간 최대값) */
  if (sp && bz) {
    g.beginPath();
    let first = true;
    for (let x = 0; x <= IW; x++) {
      const f = fMin * Math.pow(fMax / fMin, x / IW);
      const b0 = Math.max(1, Math.floor(f / bz)), b1 = Math.min(sp.length - 1, Math.ceil(f * Math.pow(fMax / fMin, 1 / IW) / bz) + 1);
      let mx = -140;
      for (let b = b0; b <= b1; b++) mx = Math.max(mx, sp[b]);
      const y = yOf(mx);
      if (first) { g.moveTo(padL + x, y); first = false; } else g.lineTo(padL + x, y);
    }
    g.lineTo(padL + IW, padT + IH);
    g.lineTo(padL, padT + IH);
    g.closePath();
    const fill = g.createLinearGradient(0, padT, 0, padT + IH);
    fill.addColorStop(0, 'rgba(79,209,197,0.38)');
    fill.addColorStop(1, 'rgba(79,209,197,0.03)');
    g.fillStyle = fill;
    g.fill();
    g.beginPath();
    first = true;
    for (let x = 0; x <= IW; x++) {
      const f = fMin * Math.pow(fMax / fMin, x / IW);
      const b0 = Math.max(1, Math.floor(f / bz)), b1 = Math.min(sp.length - 1, Math.ceil(f * 1.02 / bz) + 1);
      let mx = -140;
      for (let b = b0; b <= b1; b++) mx = Math.max(mx, sp[b]);
      const y = yOf(mx);
      if (first) { g.moveTo(padL + x, y); first = false; } else g.lineTo(padL + x, y);
    }
    g.strokeStyle = 'rgba(153,246,228,0.95)';
    g.lineWidth = 1.3;
    g.stroke();
  } else {
    g.fillStyle = 'rgba(180,220,230,0.45)';
    g.font = '10px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('실시간 마이크를 켜면 스펙트럼이 그려집니다', padL + IW / 2, padT + IH / 2);
  }
  /* v5.5 — 베스트 테이크 포락선을 점선으로 겹친다 */
  try { st55DrawBest(g, { xOf, yOf, padL, IW, fMin, fMax }); } catch (e55) { /* ignore */ }
  /* F1 기준선 */
  const sm = L.smooth;
  if (sm && sm.f1 > fMin && sm.f1 < fMax) {
    const x = xOf(sm.f1);
    g.strokeStyle = 'rgba(255,209,102,0.75)';
    g.setLineDash([2, 3]);
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + IH); g.stroke();
    g.setLineDash([]);
    g.fillStyle = 'rgba(255,209,102,0.9)';
    g.textAlign = 'center';
    g.fillText('F1', x, padT - 4);
  }
  g.textAlign = 'left';
  g.fillStyle = cls ? 'rgba(94,234,212,0.85)' : 'rgba(251,113,133,0.9)';
  g.font = '600 8.5px Pretendard, system-ui, sans-serif';
  g.fillText('목표: ' + (g55 ? g55.cue : (cls ? '가수 포먼트 2.5–3.5k' : '트웽 3–4k')), Math.min(bx0, w - 130) + 4, padT + 10);
}

/* ---- 그래프: 음정별 빠사지오 지도 ---- */
function drawPassaggioMap() {
  const cv = $('pmapCanvas');
  if (!cv) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  const L = S.live;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.94)';
  g.fillRect(0, 0, w, h);
  const padL = 18, padR = 8, padT = 18, padB = 22;
  const IW = w - padL - padR, IH = h - padT - padB;
  const loM = 43, hiM = 84;   /* G2 – C6 */
  const xOf = (m) => padL + ((m - loM) / (hiM - loM)) * IW;
  const v = voiceType();
  const z1 = [freqToMidi(v.primo[0]), freqToMidi(v.primo[1])];
  const z2 = [freqToMidi(v.sec[0]), freqToMidi(v.sec[1])];
  for (const z of [z1, z2]) {
    g.fillStyle = 'rgba(94,234,212,0.10)';
    g.fillRect(xOf(z[0]), padT, Math.max(2, xOf(z[1]) - xOf(z[0])), IH);
  }
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'center';
  for (let m = 48; m <= 84; m += 12) {
    const x = xOf(m);
    g.strokeStyle = 'rgba(255,255,255,0.07)';
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + IH); g.stroke();
    g.fillStyle = 'rgba(190,225,235,0.45)';
    g.fillText(noteLabel(midiToFreq(m)), x, h - 6);
  }
  g.textAlign = 'left';
  g.fillStyle = 'rgba(190,225,235,0.5)';
  g.fillText('CQ', 2, padT + 4);
  const cqH = IH - 8;
  const map = L.noteMap || {};
  const pts = [];
  for (const key in map) {
    const m = +key, d = map[key];
    if (!d || d.n < 2) continue;
    const x = xOf(m);
    const hgt = (d.cq / 100) * cqH;
    const col = d.cq < 42 ? 'rgba(96,165,250,0.75)' : d.cq > 70 ? 'rgba(251,113,133,0.8)' : 'rgba(94,234,212,0.8)';
    g.fillStyle = col;
    g.fillRect(x - 1.5, padT + cqH - hgt, 3, hgt);
    g.fillStyle = 'rgba(251,191,36,0.85)';
    g.beginPath(); g.arc(x, padT + cqH - (d.nasal / 100) * cqH, 1.8, 0, TAU); g.fill();
    /* CT(teal) / TA(rose) 비율 */
    const ctw = 4 * clamp(d.ct / 100, 0, 1);
    g.fillStyle = 'rgba(94,234,212,0.85)';
    g.fillRect(x - 2, padT + IH - 5, ctw, 3);
    g.fillStyle = 'rgba(251,113,133,0.85)';
    g.fillRect(x - 2 + ctw, padT + IH - 5, 4 - ctw, 3);
    pts.push({ m, cq: d.cq, x });
  }
  pts.sort((a, b) => a.m - b.m);
  if (pts.length > 1) {
    g.beginPath();
    pts.forEach((p, i) => { const y = padT + cqH - (p.cq / 100) * cqH; i ? g.lineTo(p.x, y) : g.moveTo(p.x, y); });
    g.strokeStyle = 'rgba(255,255,255,0.55)';
    g.lineWidth = 1.2;
    g.stroke();
  }
  /* 전환 후보: 이웃 반음 CQ 차 10%p 이상 */
  let noteTxt = '충분히 부르면 음정별 지도가 채워집니다';
  const trans = [];
  for (let i = 1; i < pts.length; i++) {
    if (pts[i].m - pts[i - 1].m <= 2 && Math.abs(pts[i].cq - pts[i - 1].cq) >= 10) {
      const xm = (pts[i].x + pts[i - 1].x) / 2;
      g.strokeStyle = 'rgba(251,191,36,0.8)';
      g.setLineDash([2, 2]);
      g.beginPath(); g.moveTo(xm, padT); g.lineTo(xm, padT + IH); g.stroke();
      g.setLineDash([]);
      trans.push(noteLabel(midiToFreq(Math.round((pts[i].m + pts[i - 1].m) / 2))));
    }
  }
  if (trans.length) noteTxt = '전환 후보: ' + trans.slice(0, 3).join(' · ');
  else if (pts.length) noteTxt = '기록 ' + pts.length + '음 · 아직 뚜렷한 전환점 없음';
  txt('pmapNote', noteTxt);
}

/* ---- 성대 단면: 업피치(CT) / 다운피치(TA) ---- */
function drawFoldSide(g, W, H, st) {
  const ctRaw = st.ct == null ? 40 : st.ct;
  const ctV = clamp((ctRaw - 6) / 70, 0, 1);
  const taV = 1 - ctV;
  const contact = clamp((st.contact == null ? 50 : st.contact) / 100, 0, 1);
  const ph = st.phase || 0;
  const rest = clamp(st.rest == null ? 0 : st.rest, 0, 1);
  const open = clamp(st.open == null ? 0.4 : st.open, 0, 1);
  const leak = !!st.leak;
  const press = !!st.press;
  g.clearRect(0, 0, W, H);
  const bg = g.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#0b2431');
  bg.addColorStop(1, '#05111a');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  const cy = H * 0.57;
  /* 고무줄 길이: 최대 길이의 58%(짧고 뭉툭) ~ 95%(길고 팽팽) */
  const maxLen = W * 0.82;
  const len = maxLen * (0.58 + 0.37 * ctV);
  const x0 = W / 2 - len / 2;
  const x1 = W / 2 + len / 2;
  /* 두께: 얇은 가장자리(CT) ~ 도톰한 몸통(TA) — 약 4배 차이 */
  const thick = H * (0.075 + 0.255 * taV);
  const wave = (H * 0.012 + H * 0.05 * taV) * Math.sin(TAU * ph * 1.4) * (1 - rest);

  /* 앞(갑상연골) · 뒤(피열연골) 벽 — 길이에 맞춰 함께 벌어진다 */
  g.fillStyle = 'rgba(146,200,218,0.16)';
  g.beginPath(); g.ellipse(x0 - 5, cy, 6, H * 0.34, 0, 0, TAU); g.fill();
  g.fillStyle = 'rgba(231,159,178,0.28)';
  g.beginPath(); g.ellipse(x1 + 4, cy, 5, H * 0.16, 0, 0, TAU); g.fill();
  g.strokeStyle = 'rgba(150,200,215,0.22)';
  g.lineWidth = 1;
  g.beginPath(); g.moveTo(x0, cy + thick * 0.9 + 8); g.lineTo(x1, cy + thick * 0.9 + 8); g.stroke();

  /* 성대 몸통 — 두꺼울수록 위로 크게 부풀고 점막파도 크다 */
  g.beginPath();
  g.moveTo(x0, cy);
  g.bezierCurveTo(x0 + len * 0.25, cy - thick - wave, x0 + len * 0.75, cy - thick - wave, x1, cy);
  g.bezierCurveTo(x1, cy + thick * 0.55, x0 + len * 0.7, cy + thick * 0.55, x0, cy);
  g.closePath();
  const fg = g.createLinearGradient(0, cy - thick, 0, cy + thick);
  fg.addColorStop(0, '#ffd3df');
  fg.addColorStop(0.45, '#cf5c7d');
  fg.addColorStop(1, '#7d2440');
  g.fillStyle = fg;
  g.fill();
  g.strokeStyle = 'rgba(255,214,226,0.55)';
  g.stroke();

  /* 장력선 — 신전할수록 팽팽하게 당겨진 고무줄 */
  if (ctV > 0.42) {
    const a = clamp((ctV - 0.42) / 0.58, 0, 1);
    g.save();
    g.setLineDash([3, 4]);
    g.lineWidth = 1;
    for (let k = 1; k <= 3; k++) {
      const yy = cy - (thick + 2) * (k / 4);
      g.strokeStyle = 'rgba(94,234,212,' + (0.06 + 0.3 * a) + ')';
      g.beginPath();
      g.moveTo(x0 + len * 0.06, yy + 3);
      g.lineTo(x1 - len * 0.06, yy + 3);
      g.stroke();
    }
    g.restore();
  }

  /* 접촉면 (닫힘 면적) — 발성 중에만 그린다. 호흡 대기(rest>0.45)에는 성대가 떨어져 있으므로
     접촉면·압력선·누출 표시를 일절 그리지 않는다 */
  const cw = len * (0.16 + 0.42 * contact);
  const cx0 = W / 2 - cw / 2, cx1 = W / 2 + cw / 2;
  if (rest > 0.45) {
    /* 호흡 대기 — 접촉 없음 */
    g.save();
    g.setLineDash([2, 4]);
    g.strokeStyle = 'rgba(150,240,225,0.18)';
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(cx0, cy); g.lineTo(cx1, cy); g.stroke();
    g.restore();
  } else if (press) {
    g.save();
    g.globalCompositeOperation = 'lighter';
    const pg = g.createLinearGradient(0, cy - thick * 0.5, 0, cy + thick * 0.5);
    pg.addColorStop(0, 'rgba(255,120,60,0)');
    pg.addColorStop(0.5, 'rgba(255,138,72,0.55)');
    pg.addColorStop(1, 'rgba(255,120,60,0)');
    g.fillStyle = pg;
    g.fillRect(cx0, cy - thick * 0.5, cw, thick);
    g.strokeStyle = 'rgba(255,168,96,0.95)';
    g.lineWidth = 2;
    g.beginPath(); g.moveTo(cx0, cy); g.lineTo(cx1, cy); g.stroke();
    g.restore();
  } else if (leak) {
    g.fillStyle = 'rgba(6,12,18,0.92)';
    g.fillRect(cx0, cy - 1 - thick * 0.04, cw, 3 + thick * 0.07);
    g.strokeStyle = 'rgba(80,225,255,0.8)';
    g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(cx0, cy); g.lineTo(cx1, cy); g.stroke();
    /* 틈으로 새는 공기 */
    g.globalCompositeOperation = 'lighter';
    for (let k = 0; k < 4; k++) {
      const u = ((st.t * 0.5 + k * 0.25) % 1);
      const yy = cy - thick * 0.6 - u * H * 0.16;
      g.fillStyle = 'rgba(120,240,255,' + (0.55 * (1 - u)) + ')';
      g.beginPath();
      g.arc(lerp(cx0, cx1, (k + 0.5) / 4), yy, 1.6, 0, TAU);
      g.fill();
    }
    g.globalCompositeOperation = 'source-over';
  } else {
    g.fillStyle = 'rgba(190,255,246,' + (0.10 + 0.2 * contact) + ')';
    g.fillRect(cx0, cy - 2 - thick * 0.1, cw, 4 + thick * 0.2);
    g.strokeStyle = 'rgba(150,240,225,' + (0.35 + 0.4 * contact) + ')';
    g.beginPath(); g.moveTo(cx0, cy); g.lineTo(cx1, cy); g.stroke();
  }

  /* CT 신전 화살표 */
  const ay = H * 0.16;
  g.strokeStyle = 'rgba(94,234,212,' + (0.3 + 0.6 * ctV) + ')';
  g.lineWidth = 1.4;
  g.beginPath(); g.moveTo(x0, ay); g.lineTo(x1, ay); g.stroke();
  for (const [x, s] of [[x0, 1], [x1, -1]]) {
    g.beginPath(); g.moveTo(x, ay); g.lineTo(x + s * 4, ay - 3); g.lineTo(x + s * 4, ay + 3); g.closePath();
    g.fillStyle = g.strokeStyle;
    g.fill();
  }
  g.fillStyle = 'rgba(94,234,212,0.95)';
  g.font = '700 8.5px Pretendard, system-ui, sans-serif';
  g.textAlign = 'center';
  g.fillText('길이 ' + Math.round(58 + 37 * ctV) + '% · 신전 ' + Math.round(ctRaw) + '%', W / 2, ay - 5);

  /* TA 두께 화살표 */
  const tx = Math.min(W - 3, x1 + 12);
  g.strokeStyle = 'rgba(251,113,133,' + (0.3 + 0.6 * taV) + ')';
  g.beginPath(); g.moveTo(tx, cy - thick - 2); g.lineTo(tx, cy + thick * 0.5 + 2); g.stroke();
  for (const [y, s] of [[cy - thick - 2, 1], [cy + thick * 0.5 + 2, -1]]) {
    g.beginPath(); g.moveTo(tx, y); g.lineTo(tx - 3, y + s * 4); g.lineTo(tx + 3, y + s * 4); g.closePath();
    g.fillStyle = g.strokeStyle;
    g.fill();
  }
  g.fillStyle = 'rgba(251,113,133,0.95)';
  g.font = '700 8.5px Pretendard, system-ui, sans-serif';
  g.textAlign = 'right';
  g.fillText('두께 ' + Math.round(taV * 100) + '%', W - 3, cy + thick * 0.5 + 14);
  g.textAlign = 'left';
  g.fillStyle = 'rgba(190,225,235,0.6)';
  g.fillText(rest > 0.45 ? '호흡 대기 · 접촉 없음' : '접촉 면적 ' + Math.round(contact * 100) + '%', 4, H - 4);
  g.fillStyle = 'rgba(190,225,235,0.4)';
  g.textAlign = 'left';
  g.fillText('전(앞) → 후(뒤)', 4, 10);
  return { len: 0.58 + 0.37 * ctV, thick: taV };
}


/* ============================================================
   v6.0 — 음성 활동 추적(무음이면 진동 정지) · 음정-두께 곡선
   ============================================================ */
const V6 = {
  gateDb: -36,        /* 유효 음성 순간 레벨 하한 (−36 dBFS) — 방 소음(−42~−36)보다 위 */
  gateRms: 0.016,     /* −36 dBFS */
  nfMul: 3.6,         /* 방 소음 바닥의 3.6배 이상이어야 발성 에너지로 본다 */
  releaseMs: 72,      /* 릴리스 60~80ms */
  on: false,
  lastAt: 0,
  instDb: -120,
  instRms: 0,
  rest: 1,            /* 1 = V자 호흡 대기, 0 = 발성 중 */
  cq: null,
  h1h2: null,
  ct: null,
  ta: null,
  contact: null,
  leak: false,
  press: false,
  fresh: false,
  trail: [],          /* { t, midi, ta, f0 } */
  trailAt: 0,
  notes: [],          /* 음정별 평균 두께 */
  notesAt: 0,
  breaks: [],
  metricAt: 0,
  phys: '',
};

/* 마이크 원신호의 순간 레벨 — 45ms 분석 주기를 기다리지 않고 매 프레임 반응 */
function v6InputRms() {
  const L = S.live;
  if (!L || !L.active || !L.buf || !L.buf.length) return 0;
  /* 45ms 분석 주기를 기다리지 않도록 매 프레임 원신호를 직접 읽는다 */
  if (L.analyser) {
    try { L.analyser.getFloatTimeDomainData(L.buf); } catch (e) { /* ignore */ }
  }
  const b = L.buf;
  let sum = 0;
  for (let i = 0; i < b.length; i++) sum += b[i] * b[i];
  return Math.sqrt(sum / b.length) * (L.inputGain || 1);
}

/* 발성 중인가 — 무음이면 성대 진동을 멈춘다 */
function v6VoiceActive(now, fr) {
  if (S.mode !== 'live' || !S.live.active) {
    /* v6.0.1 — 마이크 대기·데모 정지 상태에서는 성대를 진동시키지 않는다.
       데모/파일을 실제로 재생 중일 때만 발성 상태로 그린다. */
    const demoRun = !!S.playing;
    V6.on = demoRun;
    V6.rest = demoRun ? 0 : 1;
    V6.instRms = 0;
    return demoRun;
  }
  const L = S.live;
  const rms = v6InputRms();
  V6.instRms = rms;
  V6.instDb = 20 * Math.log10(Math.max(1e-7, rms));
  /* v6.0.1 — 방 소음만으로는 성대가 절대 닫히지 않는다.
     (1) 명확한 발성 에너지: 방 소음 바닥의 3.6배 이상(최소 0.016 = −36dBFS)이고 −36dBFS 위
     (2) 또는 음정·성대 진동이 또렷하게 잡힌 프레임(voiced)
     예전 임계(gateRms 0.005 · −46dBFS)는 Z 폴드의 방 소음을 그대로 발성으로 읽었다. */
  const needRms = Math.max(V6.gateRms, (L.noiseFloor || 0.004) * V6.nfMul);
  const loud = rms > needRms && V6.instDb > V6.gateDb;
  const voiced = !!(fr && fr.f0 > 0 && fr.voiced && fr.conf >= 0.44);
  const speaking = loud || voiced;
  if (speaking) V6.lastAt = now;
  V6.on = speaking || (V6.lastAt > 0 && now - V6.lastAt < V6.releaseMs);
  return V6.on;
}

/* 정착 시간: 소리가 시작되면 30ms 안에 닫히고, 끊기면 70ms 안에 V자로 */
function v6Settle(active, dt) {
  if (active) V6.rest = Math.max(0, V6.rest - dt / 0.03);
  else V6.rest = Math.min(1, V6.rest + dt / 0.07);
}

/* 실시간 CT/TA·접촉·누출 상태를 성대뷰가 쓰는 형태로 모은다 */
function v6FoldState() {
  const L = S.live;
  const s = L.v5s;
  const fresh = !!(s && v5Fresh() && S.mode === 'live');
  V6.fresh = fresh;
  if (fresh) {
    V6.ct = s.ct;
    V6.ta = s.ta;
    V6.cq = s.cq;
    V6.contact = s.contact;
    V6.h1h2 = s.h == null ? null : s.h;
    V6.leak = s.cq < 38 || (V6.h1h2 != null && V6.h1h2 > 11);
    V6.press = !V6.leak && s.cq > 68;
  } else {
    V6.leak = false;
    V6.press = false;
  }
  return {
    ct: V6.ct, ta: V6.ta, cq: V6.cq, contact: V6.contact,
    leak: V6.leak, press: V6.press, fresh,
  };
}

/* 음정-두께 궤적 (마지막 90초) */
function v6TrailPush(now, f0, ta) {
  if (!(f0 > 0) || ta == null || !isFinite(ta)) return;
  if (now - V6.trailAt < 120) return;
  V6.trailAt = now;
  V6.trail.push({ t: now, midi: freqToMidi(f0), ta: clamp(ta, 0, 100), f0 });
  if (V6.trail.length > 900) V6.trail.shift();
  while (V6.trail.length && now - V6.trail[0].t > 90000) V6.trail.shift();
}

/* 음정별 평균 두께 + 1~2반음 사이 18%p 급락 = 전환/브레이크 */
function v6NoteStats(now) {
  if (now - V6.notesAt < 400) return;
  V6.notesAt = now;
  const acc = new Map();
  for (const p of V6.trail) {
    const m = Math.round(p.midi);
    const e = acc.get(m) || { sum: 0, n: 0 };
    e.sum += p.ta; e.n++;
    acc.set(m, e);
  }
  const notes = [];
  for (const [m, e] of acc) if (e.n >= 2) notes.push({ midi: m, ta: e.sum / e.n, n: e.n });
  notes.sort((a, b) => a.midi - b.midi);
  V6.notes = notes;
  const breaks = [];
  for (let i = 1; i < notes.length; i++) {
    const a = notes[i - 1], b = notes[i];
    if (b.midi - a.midi <= 2 && a.ta - b.ta >= 18) {
      breaks.push({ midi: b.midi, drop: a.ta - b.ta });
    }
  }
  V6.breaks = breaks;
}

function v6NoteName(midi) {
  const n = noteInfo(midiToFreq(midi));
  return n ? n.label : '';
}

function drawPitchThick(g, W, H) {
  g.clearRect(0, 0, W, H);
  const bg = g.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#07141d');
  bg.addColorStop(1, '#040c12');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);
  const x0 = 24, x1 = W - 7, y0 = 9, y1 = H - 12;
  g.font = '600 7.5px Pretendard, system-ui, sans-serif';
  g.textAlign = 'right';
  for (const v of [0, 50, 100]) {
    const y = lerp(y1, y0, v / 100);
    g.strokeStyle = v === 50 ? 'rgba(150,200,215,0.16)' : 'rgba(150,200,215,0.08)';
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke();
    g.fillStyle = 'rgba(150,200,215,0.55)';
    g.fillText(v + '%', x0 - 3, y + 2.6);
  }
  g.fillStyle = 'rgba(150,200,215,0.40)';
  g.textAlign = 'right';
  g.fillText('TA 두께 %', x1, y0 - 2);
  const notes = V6.notes;
  if (!notes.length) {
    g.fillStyle = 'rgba(160,205,220,0.5)';
    g.textAlign = 'center';
    g.font = '600 9px Pretendard, system-ui, sans-serif';
    g.fillText('음을 올리고 내리며 부르면 두께 궤적이 그려집니다', (x0 + x1) / 2, (y0 + y1) / 2 + 3);
    return;
  }
  let m0 = notes[0].midi, m1 = notes[notes.length - 1].midi;
  for (const p of V6.trail) { m0 = Math.min(m0, p.midi); m1 = Math.max(m1, p.midi); }
  m0 = Math.floor(m0) - 1; m1 = Math.ceil(m1) + 1;
  if (m1 - m0 < 7) { const c = (m0 + m1) / 2; m0 = Math.floor(c - 3.5); m1 = Math.ceil(c + 3.5); }
  const X = (m) => lerp(x0, x1, clamp((m - m0) / (m1 - m0), 0, 1));
  const Y = (ta) => lerp(y1, y0, clamp(ta, 0, 100) / 100);

  /* 옥타브 눈금 */
  g.textAlign = 'center';
  g.font = '600 7px Pretendard, system-ui, sans-serif';
  for (let m = Math.ceil(m0 / 12) * 12; m <= m1; m += 12) {
    const x = X(m);
    g.strokeStyle = 'rgba(150,200,215,0.07)';
    g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y1); g.stroke();
    g.fillStyle = 'rgba(150,200,215,0.45)';
    g.fillText(v6NoteName(m), x, H - 2.5);
  }

  /* 실시간 궤적 */
  g.strokeStyle = 'rgba(94,234,212,0.30)';
  g.lineWidth = 1;
  g.beginPath();
  let started = false;
  for (const p of V6.trail) {
    const x = X(p.midi), y = Y(p.ta);
    if (!started) { g.moveTo(x, y); started = true; } else g.lineTo(x, y);
  }
  g.stroke();

  /* 음정별 평균 곡선 */
  g.strokeStyle = 'rgba(255,214,226,0.85)';
  g.lineWidth = 1.8;
  g.beginPath();
  notes.forEach((p, i) => {
    const x = X(p.midi), y = Y(p.ta);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
  for (const p of notes) {
    const x = X(p.midi), y = Y(p.ta);
    g.fillStyle = '#5eead4';
    g.beginPath(); g.arc(x, y, 2.2, 0, TAU); g.fill();
  }

  /* 전환/브레이크 마커 */
  for (const b of V6.breaks) {
    const x = X(b.midi);
    const avg = notes.find((n) => n.midi === b.midi);
    const y = avg ? Y(avg.ta) : y1;
    g.save();
    g.setLineDash([2, 3]);
    g.strokeStyle = 'rgba(251,191,36,0.75)';
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y1); g.stroke();
    g.restore();
    g.fillStyle = '#fbbf24';
    g.font = '700 8px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('⚡' + v6NoteName(b.midi), x, Math.max(y0 + 7, y - 6));
  }

  /* 지금 부르는 음정 */
  const last = V6.trail[V6.trail.length - 1];
  if (last && V6.on) {
    const x = X(last.midi), y = Y(last.ta);
    g.strokeStyle = 'rgba(255,255,255,0.9)';
    g.lineWidth = 1.4;
    g.beginPath(); g.arc(x, y, 4.4, 0, TAU); g.stroke();
    g.fillStyle = '#ffffff';
    g.beginPath(); g.arc(x, y, 2.2, 0, TAU); g.fill();
    g.font = '800 8px Pretendard, system-ui, sans-serif';
    g.textAlign = x > (x0 + x1) / 2 ? 'right' : 'left';
    g.fillStyle = 'rgba(255,255,255,0.92)';
    g.fillText(v6NoteName(last.midi) + ' · ' + Math.round(last.ta) + '%', x + (x > (x0 + x1) / 2 ? -7 : 7), y - 5);
  }
}


/* 8~9Hz로 갱신되는 v6 배지 — 상태 요약·누출/과압·전환 지점 */
function v6Paint(now) {
  const wait = $('v6Wait');
  if (wait) wait.hidden = !(V6.rest > 0.45);

  const phys = $('v6Phys');
  if (phys) {
    let t = '성대 상태 —';
    if (!V6.on) t = '호흡 대기 · 진동 없음';
    else if (V6.ct != null) {
      t = V6.ct <= 35 ? '짧고 두꺼움 (TA 우세)'
        : V6.ct >= 68 ? '길고 얇음 (CT 신전)'
          : '균형 믹스';
    } else if (S.mode === 'sim') {
      t = '데모 발성';
    }
    if (phys.textContent !== t) phys.textContent = t;
  }

  const flow = $('v6Flow');
  const sub = $('v6FlowSub');
  if (flow) {
    /* v6.0.1 — 호흡 대기에는 지난 발성의 누출/과압 배지를 붙들지 않는다 */
    const fresh = !!(V6.fresh && V6.on);
    let cls = 'idle', label = '측정 대기', msg = '소리를 내면 성문 틈·과압을 봅니다';
    if (fresh && V6.leak) {
      cls = 'leak'; label = '바람 누출';
      msg = '성문 뒤 틈으로 공기가 샙니다 · 접촉을 조금 더 모아 보세요';
    } else if (fresh && V6.press) {
      cls = 'press'; label = '과압 접촉';
      msg = '성대가 세게 맞물려 눌립니다 · 호흡 압력을 조금 풀어 보세요';
    } else if (fresh) {
      cls = 'balanced'; label = '균형 접촉';
      msg = '맑은 점막파 · 청록 접촉선 · 성문 틈 없음';
    } else if (V6.on && S.mode === 'live') {
      cls = 'waiting'; label = '발성 감지'; msg = '접촉률을 계산하는 중입니다';
    }
    if (flow.className !== 'v6-flow ' + cls) flow.className = 'v6-flow ' + cls;
    if (flow.textContent !== label) flow.textContent = label;
    if (sub && sub.textContent !== msg) sub.textContent = msg;
  }

  const brk = $('v6Break');
  if (brk) {
    const names = V6.breaks.map((b) => v6NoteName(b.midi));
    const t = names.length ? '⚡ ' + names.slice(0, 3).join(' · ') + ' 전환' : '전환 지점 없음';
    if (brk.textContent !== t) brk.textContent = t;
    brk.classList.toggle('break', names.length > 0);
  }
  v6FocusDrillPaint();
}

/* ---------------- HUD ---------------- */
let hudTimer = 0;
function updateHud() {
  const fr = frameAt(S.playhead);
  const anyF0 = fr && fr.f0 > 0 ? fr.f0 : (S.mode === 'sim' ? midiToFreq(S.sim.midi) : 0);
  if (anyF0 > 0) {
    S.dispF0 = S.dispF0 ? lerp(S.dispF0, anyF0, 0.45) : anyF0;
    const ni = noteInfo(S.dispF0);
    $('hudNote').textContent = ni.label;
    $('hudCents').textContent = (ni.cents >= 0 ? '+' : '') + ni.cents + '¢';
    $('hudHz').textContent = S.dispF0.toFixed(1) + ' Hz';
    S.lastF0 = anyF0;
    /* v6 집중 모드 핵심 타일 */
    txt('coreNote', ni.label + ' ' + (ni.cents >= 0 ? '+' : '') + ni.cents + '¢');
    txt('coreNoteSub', S.dispF0.toFixed(1) + ' Hz · ' + REG_KR[frameRegister(fr, S.mode, S.sim)]);
    const cb = $('coreNoteBar');
    if (cb) cb.style.width = clamp((ni.cents + 50), 0, 100).toFixed(0) + '%';
  } else {
    $('hudNote').textContent = '—';
    $('hudCents').textContent = '';
    $('hudHz').textContent = '무성 구간';
    txt('coreNote', '—');
    txt('coreNoteSub', S.mode === 'live' ? '소리를 내면 표시' : '마이크를 켜면 표시');
    const cb = $('coreNoteBar');
    if (cb) cb.style.width = '0%';
  }
  const an = S.analysis;
  $('hudReg').textContent = REG_KR[frameRegister(fr, S.mode, S.sim)];
  if (an && an.summary.vib && an.summary.vib.depth >= 8) {
    $('hudVib').textContent = an.summary.vib.rate.toFixed(1) + ' Hz · ±' + an.summary.vib.depth.toFixed(0) + '¢';
  } else {
    $('hudVib').textContent = '거의 없음';
  }
  const lv = fr ? fr.level : 0;
  $('hudDb').textContent = lv > 0.001 ? Math.round(20 * Math.log10(lv)) + ' dB' : '—';
  const vowelObj = S.mode === 'sim' ? VOWELS[S.sim.vowel] : (an && an.summary.vowel ? an.summary.vowel : null);
  $('hudVowel').textContent = vowelObj ? (S.mode === 'sim' ? '[설정 ' : '[추정 ') + vowelObj.sym + ']' : '—';
  $('hudTime').textContent = fmtTime(S.playhead);
  const tlNode = $('tlTime').firstChild;
  if (tlNode) tlNode.nodeValue = fmtTime(S.playhead) + ' ';
  $('sgTongue').textContent = tongueWord(S.shape);
  $('sgLips').textContent = S.shape.round > 0.55 ? '둥글게' : S.shape.jaw > 0.6 ? '크게 벌림' : '넓게';
  $('sgVelum').textContent = S.sim.nasal && S.mode === 'sim' ? '열림' : '닫힘';
  $('sgLength').textContent = an && an.summary.vtl > 0 ? an.summary.vtl.toFixed(1) + ' cm' : '—';
}

function tongueWord(sh) {
  const hi = sh.height > 0.66 ? '높음' : sh.height > 0.33 ? '중간' : '낮음';
  const fb = sh.front > 0.66 ? '앞' : sh.front > 0.33 ? '가운데' : '뒤';
  return fb + ' · ' + hi;
}

/* ---------------- main loop ---------------- */
let lastT = 0;
let meterAt = 0;
function loop(now) {
  S.loopCount = (S.loopCount || 0) + 1;
  if (!S.freeze) {
    try {
      loopFrame(now);
    } catch (err) {
      if (!S.loopErr) S.loopErr = String((err && err.stack) || err);
    }
  }
  requestAnimationFrame(loop);
}

function loopFrame(now) {
  if (!lastT) lastT = now;
  const dt = clamp((now - lastT) / 1000, 0, 0.06);
  lastT = now;
  S.animT += dt;

  if (S.live.active) tickLive(now);
  if (S.live.active && now - meterAt > 45) { meterAt = now; updateLiveLock(); }
  if (S.live.active) { phraseEndScan(now); v5Tick(now); reactTick(now); }
  /* v7 — 카메라 없이 마이크만 켜도 '전방 배출·무게감'이 갱신되게 */
  if (V7.on && (S.live.active || CAM.on)) { try { v7Paint(false); } catch (ev7p) { /* ignore */ } }
  if (TR.playing) trTick();
  const an = S.analysis;
  if (an && S.playing) {
    S.playhead += dt * S.rate;
    if (S.playhead >= an.dur) {
      S.playhead = 0;
      restartAudio();
    }
  }

  const fr = frameAt(S.playhead);
  const isSim = S.mode === 'sim';
  const regKey = frameRegister(fr, S.mode, S.sim);
  const reg = REGISTERS[regKey];
  const ev = evaluateVoice();
  S.ev = ev;

  /* target vocal-tract shape */
  let target;
  if (isSim) {
    const v = VOWELS[S.sim.vowel];
    target = { height: v.height, front: v.front, round: v.round, jaw: v.jaw };
  } else if (fr && fr.f1 > 150 && fr.f2 > 150) {
    const v = nearestVowel(fr.f1, fr.f2);
    const kk = tractScale();
    target = {
      height: clamp((780 * kk - fr.f1) / (530 * kk), 0.03, 1),
      front: clamp((fr.f2 - 800 * kk) / (1600 * kk), 0.03, 1),
      round: v.round, jaw: v.jaw,
    };
  } else {
    target = S.shape;
  }
  const k = 1 - Math.pow(0.001, dt);
  for (const key of ['height', 'front', 'round', 'jaw']) {
    S.shape[key] = lerp(S.shape[key], target[key], k);
  }

  const f0vis = fr && fr.f0 > 0 ? fr.f0 : (isSim ? midiToFreq(S.sim.midi) : S.lastF0);
  S.lastF0 = f0vis;
  const norm = clamp(Math.log2(f0vis / 80) / 4.6, 0, 1);
  const appHz = 2.2 + 2.6 * norm;
  S.animT = S.animT % 1000;
  /* v6 — 음성이 들어올 때만 진동하고, 무음이면 V자 호흡 대기로 정착한다 */
  const v6act = v6VoiceActive(now, fr);
  v6Settle(v6act, dt);
  if (v6act) S.gPhase = (S.gPhase || 0) + dt * appHz;

  const level = fr ? clamp((20 * Math.log10(Math.max(1e-5, fr.level)) + 44) / 36, 0.2, 1) : 0.35;

  /* v6 성대뷰 — 성문(위) + 단면(옆)을 같은 카드에서 함께 그린다 */
  const v6st = v6FoldState();
  const gcv = $('glottisCanvas');
  if (gcv && gcv.offsetWidth > 0) {
    const gsz = fitCanvas(gcv);
    drawGlottis(gcv.getContext('2d'), gsz.w, gsz.h, {
      phase: S.gPhase, t: S.animT, reg: regKey, level, f0: f0vis,
      stretch: ev.stretch == null ? 0.3 : ev.stretch, add: ev.add.add,
      ct: v6st.ct, ta: v6st.ta, contact: v6st.contact, rest: V6.rest,
      leak: v6st.leak, press: v6st.press,
    });
  }
  const oq = clamp(reg.oq * (1.14 - 0.32 * ev.add.add), 0.3, 0.97);
  const p = S.gPhase % 1;
  const open01 = p < oq ? 0.5 * (1 - Math.cos((Math.PI * p) / oq)) : 0.5 * (1 + Math.cos((Math.PI * (p - oq)) / (1 - oq)));
  const openShow = lerp(open01, 1, V6.rest);

  /* v6 성대 단면(CT/TA) */
  const fscv = $('foldSideCanvas');
  if (fscv && fscv.offsetWidth > 0) {
    const fsz = fitCanvas(fscv);
    drawFoldSide(fscv.getContext('2d'), fsz.w, fsz.h, {
      ct: v6st.ct == null ? 10 + 60 * clamp(ev.stretch == null ? 0.3 : ev.stretch, 0, 1) : v6st.ct,
      ta: v6st.ta, contact: v6st.contact == null ? 45 : v6st.contact,
      phase: S.gPhase, open: openShow, rest: V6.rest, t: S.animT,
      leak: v6st.leak, press: v6st.press,
    });
  }

  /* v6 음정-두께 곡선 */
  const ptcv = $('pitchThickCanvas');
  if (ptcv && ptcv.offsetWidth > 0) {
    const psz = fitCanvas(ptcv);
    drawPitchThick(ptcv.getContext('2d'), psz.w, psz.h);
  }

  /* sagittal */
  const scv = $('sagittalCanvas');
  const ssz = fitCanvas(scv);
  const shapeV = { ...VOWELS.a, ...S.shape };
  /* v6.3 — 입·코·두성 3갈래 몫과 연구개 열림 */
  const pathNow = pathsCompute(fr, ev);
  const velum = isSim ? (S.sim.nasal ? 1 : 0) : clamp(((pathNow.nasal == null ? 12 : pathNow.nasal) - 10) / 45, 0, 1);
  drawSagittal(scv.getContext('2d'), ssz.w, ssz.h, {
    t: S.animT, phase: S.gPhase, level,
    vowel: shapeV, nasal: isSim && S.sim.nasal, open: openShow, eval: ev, tongue: ev.tongue,
    paths: pathNow, velum,
  });

  drawTimeline();
  drawVowelChart();
  drawRange();

  /* text readouts at ~8 Hz */
  if (now - hudTimer > 110) {
    hudTimer = now;
    updateHud();
    updateBadges();
    v601SourceChip();
    updateVoicePanels(ev);
    updateLiveAlert(now);
    pathsPaint();
    updateStudio(ev);
    updateV5(ev);    st55Tick(now, ev);
    pnTick(now);
    updateLiveLock();
    if (isLabOpen()) drawTrainer();
    $('glOpen').textContent = Math.round(oq * 100) + '%';
    $('glHz').textContent = fmtHz(f0vis);
    $('glWave').textContent = V6.rest > 0.5 ? '대기' : (open01 > 0.05 ? (level > 0.55 ? '강함' : '보통') : '접촉');
    $('glBadgeSlow').textContent = V6.rest > 0.5 ? '대기 · 무음' : '슬로모션 ×' + Math.round(f0vis / appHz);
    $('glTag').textContent = V6.rest > 0.5 ? '호흡 대기 · 무음' : 'STROBE · ' + appHz.toFixed(1) + ' Hz';
    /* v6 — 음정-두께 궤적·전환 지점·성대 상태 배지 */
    if (S.mode === 'live' && V6.on && fr && fr.f0 > 0) v6TrailPush(now, fr.f0, V6.ta);
    v6NoteStats(now);
    v6Paint(now);
    if (fr && fr.f0 > 0) PANEL.lastF0 = fr.f0;
    panelPaint(ev);
    const fr2 = frameAt(S.playhead);
    $('vowelBadge').textContent = isSim
      ? '설정 [' + VOWELS[S.sim.vowel].sym + '] · 측정 F1·F2'
      : (fr2 && fr2.f1 > 150 ? '[' + nearestVowel(fr2.f1, fr2.f2).sym + ']에 가까움' : '—');
  }
}

/* ---------------- events ---------------- */
function buildControls() {
  const vw = $('vowelChips');
  for (const key of ['a', 'e', 'i', 'o', 'u']) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip' + (key === S.sim.vowel ? ' is-on' : '');
    b.dataset.vowel = key;
    b.innerHTML = '<span class="ph">[' + VOWELS[key].sym + ']</span><small>' + VOWELS[key].kr + '</small>';
    b.addEventListener('click', () => {
      S.sim.vowel = key;
      updateSimControls();
      scheduleRegen(false);
    });
    vw.appendChild(b);
  }
  const rw = $('regChips');
  for (const key of ['M1', 'M2', 'F']) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip' + (key === S.sim.register ? ' is-on' : '');
    b.dataset.reg = key;
    b.innerHTML = regChipText(key);
    b.addEventListener('click', () => {
      S.sim.register = key;
      updateSimControls();
      scheduleRegen(false);
    });
    rw.appendChild(b);
  }
  const vc = $('voiceChips');
  if (vc) {
    for (const key of VOICE_ORDER) {
      const vt = VOICE_TYPES[key];
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip' + (key === S.voice ? ' is-on' : '');
      b.dataset.voice = key;
      b.innerHTML = '<span class="ph">' + vt.kr + '</span><small>' + vt.sex + '</small>';
      b.addEventListener('click', () => {
        S.voice = key;
        refreshVoice();
        updateCalUI();
        savePrefs();
        if (S.mode === 'sim') scheduleRegen(false);
        updateTrUI();
      });
      vc.appendChild(b);
    }
  }

  const vs = $('voiceSelect');
  if (vs) {
    vs.innerHTML = VOICE_ORDER.map((k) => '<option value="' + k + '">' + VOICE_TYPES[k].kr + '</option>').join('');
    vs.value = S.voice;
    vs.addEventListener('change', () => {
      S.voice = vs.value;
      refreshVoice();
      updateCalUI();
      savePrefs();
      if (S.mode === 'sim') scheduleRegen(false);
      updateTrUI();
    });
  }

  const seg = $('styleSeg');
  if (seg) {
    for (const b of seg.querySelectorAll('button')) {
      b.addEventListener('click', () => {
        const st = b.dataset.style;
        S.style = st === 'belting' || st === 'marktube' ? st : 'classical';
        savePrefs();
        updateStyleUI();
        updateTrUI();
      });
    }
  }
}

function regChipText(key) {
  const r = REGISTERS[key];
  return '<span class="ph">' + r.code + '</span><small>' + r.name + '</small>';
}

function attachEvents() {
  const rxList = $('rxList');
  if (rxList) {
    rxList.addEventListener('click', (e) => {
      const b = e.target && e.target.closest ? e.target.closest('[data-rx]') : null;
      if (b) v5DrillStart(b.dataset.rx);
    });
  }
  const dsBtn = $('drillStop');
  if (dsBtn) dsBtn.addEventListener('click', v5DrillStop);
  const rxOpen = $('rxOpen');
  if (rxOpen) rxOpen.addEventListener('click', () => {
    const d = $('foldRx');
    if (d) { d.open = true; try { d.scrollIntoView({ behavior: 'smooth', block: 'start' }); } catch (e) { d.scrollIntoView(); } }
  });
  $('pitchSlider').addEventListener('input', (e) => {
    S.sim.midi = parseInt(e.target.value, 10);
    const f0 = midiToFreq(S.sim.midi);
    $('pitchRead').textContent = noteInfo(f0).label + ' · ' + f0.toFixed(1) + ' Hz';
  });
  $('pitchSlider').addEventListener('change', () => scheduleRegen(S.playing));

  $('vibToggle').addEventListener('change', (e) => {
    S.sim.vib = e.target.checked;
    scheduleRegen(S.playing);
  });
  $('vibDepth').addEventListener('input', (e) => {
    S.sim.vibDepth = parseInt(e.target.value, 10);
    $('vibRead').textContent = S.sim.vibRate.toFixed(1) + ' Hz · ' + S.sim.vibDepth + '¢';
  });
  $('vibDepth').addEventListener('change', () => scheduleRegen(S.playing));

  for (const b of document.querySelectorAll('#nasalChips .chip')) {
    b.addEventListener('click', () => {
      S.sim.nasal = b.dataset.nasal === '1';
      if (S.mode === 'file') S.mode = 'sim';
      updateSimControls();
      scheduleRegen(S.playing);
    });
  }

  $('btnSing').addEventListener('click', () => regenerate({ play: true }));
  $('btnSaveWav').addEventListener('click', saveWav);
  $('btnPlay').addEventListener('click', togglePlay);
  const micBtn = $('btnMic');
  if (micBtn) micBtn.addEventListener('click', () => { startMic(); });
  const laBtn = $('laToggle');
  if (laBtn) laBtn.addEventListener('click', () => setAlertOn(!AL.on));
  const msBtn = $('btnMsDsp');
  if (msBtn) msBtn.addEventListener('click', toggleMicDsp);
  const calBtn = $('btnCal');
  if (calBtn) calBtn.addEventListener('click', startCalibration);
  const calReset = $('btnCalReset');
  if (calReset) {
    calReset.addEventListener('click', () => {
      S.cal.factor = 1;
      S.cal.locked = false;
      S.cal.measured = null;
      refreshVoice();
      updateCalUI();
      savePrefs();
      calStatus('보정을 초기화했습니다 · 성종 기본값으로 돌아갑니다');
      if (S.mode === 'sim') scheduleRegen(false);
    });
  }
  const calSl = $('calSlider');
  if (calSl) {
    calSl.addEventListener('input', (e) => {
      S.cal.factor = clamp(parseInt(e.target.value, 10) / 100, 0.82, 1.22);
      S.cal.locked = true;
      refreshVoice();
      updateCalUI();
      savePrefs();
    });
    calSl.addEventListener('change', () => { if (S.mode === 'sim') scheduleRegen(false); });
  }

  for (const b of document.querySelectorAll('.speed')) {
    b.addEventListener('click', () => {
      S.rate = parseFloat(b.dataset.rate);
      syncTransport();
      if (S.playing) startAudio();
    });
  }

  const tcv = $('timelineCanvas');
  const timeAt = (e) => {
    const r = tcv.getBoundingClientRect();
    const pad = 8;
    const x = clamp(e.clientX - r.left, pad, r.width - pad);
    return ((x - pad) / (r.width - pad * 2)) * S.duration;
  };
  tcv.addEventListener('pointerdown', (e) => {
    if (!S.analysis || S.mode === 'live') return;
    scrubbing = true;
    try { tcv.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    seek(timeAt(e));
    e.preventDefault();
  });
  tcv.addEventListener('pointermove', (e) => {
    if (!S.analysis) return;
    if (scrubbing) seek(timeAt(e));
    else TL.hover = timeAt(e);
  });
  const endScrub = () => { scrubbing = false; };
  tcv.addEventListener('pointerup', endScrub);
  tcv.addEventListener('pointercancel', endScrub);
  tcv.addEventListener('pointerleave', () => { TL.hover = null; });

  $('fileInput').addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) loadFile(f);
    e.target.value = '';
  });
  $('btnClearFile').addEventListener('click', () => {
    $('fileRow').hidden = true;
    regenerate({ play: false });
  });

  const ro = new ResizeObserver(() => { TL.cache = null; });
  ro.observe(document.body);
  window.addEventListener('resize', () => { TL.cache = null; });
}

/* ============================================================
   v3 — 내 목소리 반영 배지 · 프레이즈 코치 · A/B · 워밍업 로그
   ============================================================ */
function updateLiveLock() {
  const L = S.live;
  const el = $('liveLock');
  if (!el) return;
  const last = L.frames.length ? L.frames[L.frames.length - 1] : null;
  const fresh = !!(L.active && last && (L.now - last.t) < 0.45);
  const voiced = !!(fresh && last.f0 > 0 && last.conf > 0.4);
  const nowMs = performance.now();
  /* 음정 확정 전이라도 소리 크기만으로 입력이 살아 있음을 보여 준다 */
  const inputAlive = liveInputAlive(nowMs);
  el.classList.toggle('live', voiced);
  el.classList.toggle('armed', !!(L.active && !voiced));
  el.classList.toggle('idle', !L.active);
  if (voiced) {
    const vk = last.vkey && VOWELS[last.vkey];
    txt('liveLockText', window.innerWidth < 430 ? '반영 중' : '내 소리 반영 중');
    txt('liveLockSub', noteLabel(last.f0) + ' · ' + Math.round(last.f0) + 'Hz'
      + (vk ? ' · [' + vk.sym + '] ' + Math.round((last.vconf || 0) * 100) + '%' : ''));
  } else if (inputAlive) {
    txt('liveLockText', '소리 입력 중 · 음정 잡는 중');
    txt('liveLockSub', '음량 ' + Math.round(L.inDb) + ' dB · 계속 부르면 바로 분석합니다');
  } else if (L.deadAudio) {
    txt('liveLockText', '마이크 신호 없음');
    txt('liveLockSub', '화면을 한 번 탭하면 오디오를 다시 켭니다');
  } else if (L.active) {
    txt('liveLockText', '듣는 중 · 대기');
    txt('liveLockSub', '소리를 내면 즉시 반영');
  } else {
    txt('liveLockText', '대기 중');
    txt('liveLockSub', '실시간 분석을 켜면 목소리를 따라갑니다');
  }
  const lf = fresh ? last : (L.frames.length ? L.frames[L.frames.length - 1] : null);
  txt('lockFF', lf && lf.f1 > 150 ? 'F1 ' + Math.round(lf.f1) + ' · F2 ' + Math.round(lf.f2) : 'F1 — · F2 —');
  const bar = $('lvlBar');
  if (bar) {
    /* -62dB(바닥) ~ -12dB(가득) — 작은 소리도 눈에 보이게 */
    const db = (L.active && L.inAt && (nowMs - L.inAt) < INPUT_FRESH_MS)
      ? L.inDb
      : (lf ? 20 * Math.log10(Math.max(1e-5, lf.level)) : -70);
    const lv = clamp((db + 62) / 50, 0, 1);
    bar.style.width = (lv * 100).toFixed(0) + '%';
    bar.classList.toggle('hot', db > -12);
  }
}

function updateStyleUI() {
  const style = styleMode();
  const cur = STYLE_KR[S.style] ? S.style : 'classical';
  const seg = $('styleSeg');
  if (seg) {
    for (const b of seg.querySelectorAll('button')) {
      const on = b.dataset.style === cur;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }
  txt('coachStyleBadge', styleKr());
  txt('resTitle', cur === 'marktube' ? '광대 공명 · 믹스 링' : style === 'belting' ? '광대 공명 · 트웽 링' : '광대 공명 · 가수 포먼트');
  txt('resRingLabel2', cur === 'marktube' ? '2.5–4kHz 믹스 링' : style === 'belting' ? '2.5–4kHz 트웽' : '2.5–3.5kHz');
  try { v7Paint(true); } catch (e) { /* v7 로드 전 */ }
}

/* ---------- 프레이즈 진단 (최근 5초) ---------- */
function phraseReport(sec) {
  const span = sec || 5;
  const style = styleMode();
  const v = voiceType();
  let frames;
  if (S.mode === 'live') {
    const end = S.live.now;
    frames = S.live.frames.filter((f) => f.t > end - span);
  } else {
    frames = recentFrames(span);
  }
  const voiced = frames.filter((f) => f.f0 > 0 && f.conf > 0.4);
  if (voiced.length < 4) return null;
  const f0s = voiced.map((f) => f.f0);
  const f0min = Math.min(...f0s), f0max = Math.max(...f0s);
  const f0avg = f0s.reduce((s, x) => s + x, 0) / f0s.length;
  const hs = voiced.filter((f) => f.h1h2 != null).map((f) => f.h1h2);
  const rs = voiced.filter((f) => f.ring != null && isFinite(f.ring)).map((f) => f.ring);
  const brs = voiced.filter((f) => f.bright != null && isFinite(f.bright)).map((f) => f.bright);
  const vfit = frames.filter((f) => f.voiced && f.vkey && f.vconf > 0.2);
  const counts = {};
  for (const f of vfit) counts[f.vkey] = (counts[f.vkey] || 0) + 1;
  let vkey = null;
  for (const k in counts) if (!vkey || counts[k] > counts[vkey]) vkey = k;
  const share = vfit.length && vkey ? counts[vkey] / vfit.length : 0;
  const conf = vfit.length ? median(vfit.map((f) => f.vconf)) : 0;
  const lim = style === 'classical' ? 3.4 : 4.6;
  let zTot = 0, zOk = 0, zHigh = 0;
  for (const f of voiced) {
    const z = zoneOf(f.f0);
    if (z.code >= 1) { zTot++; if (f.f1 > 0 && f.f1 / f.f0 <= lim) zOk++; }
    if (z.code >= 2) zHigh++;
  }
  const passRate = zTot >= 2 ? zOk / zTot : null;
  const k = tractScale();
  const backedN = voiced.filter((f) => f.f1 > 620 * k && f.f2 > 0 && f.f2 < 950 * k).length;
  const backedShare = voiced.length ? backedN / voiced.length : 0;
  const pressedShare = hs.length ? hs.filter((h) => h < -6).length / hs.length : 0;
  const fps = frames.length > 1 ? (frames.length - 1) / Math.max(0.1, frames[frames.length - 1].t - frames[0].t) : 20;
  const voicedDur = voiced.length / fps;
  const tension = tensionOf(voiced, { tongue: tongueOf(null, voiced) });
  const support = supportOf(voiced);
  const h1h2 = hs.length ? median(hs) : null;
  const ring = rs.length ? median(rs) : null;
  const bright = brs.length ? median(brs) : null;

  const tags = [
    { text: '음역 ' + noteLabel(f0min) + '–' + noteLabel(f0max) },
    { text: '모음 ' + (vkey ? '[' + VOWELS[vkey].sym + ']' : '—') + ' ' + Math.round(share * 100) + '%', hot: share > 0 && share < 0.65 },
  ];
  if (passRate != null) tags.push({ text: '빠사지오 ' + Math.round(passRate * 100) + '%', hot: passRate < 0.7 });
  if (tension) tags.push({ text: '텐션 ' + tension.score, hot: tension.score > 72 });
  if (support) tags.push({ text: '지지 ' + support.score, hot: support.score < 55 });

  const pres = [];
  if (passRate != null && passRate < 0.7 && zTot >= 3) {
    pres.push(style === 'classical'
      ? '<b>빠사지오 커버링</b> · 경계에서 F1이 f0를 따라 올라갑니다. 모음을 [ɔ]/[u] 쪽으로 조금 좁히고 턱을 내리지 마세요.'
      : '<b>빠사지오 벨팅</b> · 경계에서 광대 링이 약해집니다. 광대를 올리고 모음은 [ɛ] 쪽으로 살짝 모아 하복부 탄성으로 받치세요.');
  }
  if (pressedShare > 0.3) {
    pres.push('<b>목 텐션</b> · H1−H2가 낮은 구간이 ' + Math.round(pressedShare * 100) + '%. 누르지 말고 성문 접촉을 살짝 풀어 공기를 조금 더 흘려 보세요.');
  }
  if (backedShare > 0.3) {
    pres.push('<b>혀뿌리</b> · 설대가 뒤로 당겨진 구간이 ' + Math.round(backedShare * 100) + '%. 혀끝을 아래 치아 뒤에 두고 설대를 넓게 펴세요.');
  }
  if (share > 0 && share < 0.65 && vfit.length >= 6) {
    pres.push('<b>모음 유지</b> · 형태가 흔들립니다(가장 많은 모음 ' + Math.round(share * 100) + '%). 한 모음으로 3초 롱톤을 유지한 뒤 프레이즈를 다시 불러 보세요.');
  }
  if (support && support.score < 55) {
    pres.push('<b>호흡 지지</b> · 음량이 ' + Math.round(support.cv * 100) + '% 흔들립니다. 프레이즈 전 갈비를 옆으로 열고 일정한 공기 압력으로.');
  }
  if (f0max > v.sec[1] * 1.05) {
    pres.push('<b>고음</b> · 최고 ' + noteLabel(f0max) + '까지 올라갔습니다. 턱·목 힘을 빼고 반음씩 내려 같은 지지로 연습하세요.');
  }
  if (!pres.length) {
    pres.push('<b>안정</b> · 이번 프레이즈는 지지와 공명이 고릅니다. 같은 모음으로 반음 위·아래를 이어 붙여 보세요.');
  }
  if (pres.length < 2) {
    pres.push(style === 'belting'
      ? '<b>다음 테이크</b> · 2.5–4kHz 트웽을 유지한 채 같은 프레이즈를 한 번 더.'
      : '<b>다음 테이크</b> · 음량을 조금 줄이고 커버링을 유지한 채 같은 프레이즈를 한 번 더.');
  }

  return {
    frames: frames.length, nVoiced: voiced.length, voicedDur, f0min, f0max, f0avg,
    vowelSym: vkey ? VOWELS[vkey].sym : '—', vowelKey: vkey, vowelShare: share, vowelConf: conf,
    ring, bright, h1h2, tension, support, passRate, hiCount: zHigh,
    backedShare, pressedShare, tags, pres,
  };
}

function renderPhrase(rep, auto) {
  const out = $('phraseOut'), tags = $('phraseTags'), list = $('phraseList');
  if (!out || !tags || !list) return;
  out.hidden = false;
  if (!rep) {
    tags.innerHTML = '';
    list.innerHTML = '<li class="ph-empty">최근 5초에 유성 구간이 부족합니다 · 소리를 내고 다시 눌러 주세요.</li>';
    return;
  }
  tags.innerHTML = rep.tags.map((t) => '<span class="' + (t.hot ? 'hot' : '') + '">' + t.text + '</span>').join('');
  const lead = auto ? '<li class="ph-empty">마이크를 끄며 최근 프레이즈를 자동 요약했습니다.</li>' : '';
  list.innerHTML = lead + rep.pres.slice(0, 3).map((p) => '<li>' + p + '</li>').join('');
}

function autoPhraseSummary() {
  const rep = phraseReport(5);
  if (!rep || !rep.voicedDur || rep.voicedDur < 1.2) return;
  renderPhrase(rep, true);
}

/* ---------- A/B 테이크 ---------- */
function fmtDb(v) { return v == null ? '—' : (v >= 0 ? '+' : '') + v.toFixed(1) + ' dB'; }

function takeOf(sec) {
  const rep = phraseReport(sec || 5);
  if (!rep) return null;
  const d = new Date();
  return {
    at: Date.now(),
    time: d.getHours() + ':' + (d.getMinutes() < 10 ? '0' : '') + d.getMinutes(),
    f0avg: rep.f0avg, f0min: rep.f0min, f0max: rep.f0max,
    vowelSym: rep.vowelSym, vowelConf: rep.vowelConf, vowelShare: rep.vowelShare,
    ring: rep.ring, bright: rep.bright, h1h2: rep.h1h2,
    tension: rep.tension ? rep.tension.score : null,
    support: rep.support ? rep.support.score : null,
    dur: rep.voicedDur,
  };
}

function abRows(t) {
  if (!t) return '<p class="ph-empty">아직 저장된 테이크가 없습니다.</p>';
  const row = (l, v) => '<div class="ab-m"><span>' + l + '</span><b>' + v + '</b></div>';
  return row('음역', noteLabel(t.f0min) + '–' + noteLabel(t.f0max))
    + row('평균 음높이', noteLabel(t.f0avg) + ' · ' + Math.round(t.f0avg) + ' Hz')
    + row('모음 명료도', t.vowelSym + ' · ' + Math.round((t.vowelConf || 0) * 100) + '%')
    + row('광대 울림', fmtDb(t.ring))
    + row('H1−H2', fmtDb(t.h1h2))
    + row('텐션', t.tension == null ? '—' : t.tension + ' / 100')
    + row('호흡 지지', t.support == null ? '—' : t.support + ' / 100');
}

function renderAB() {
  const A = S.ab.A, B = S.ab.B;
  const ea = $('abA'), eb = $('abB'), ed = $('abDelta');
  if (ea) ea.innerHTML = abRows(A);
  if (eb) eb.innerHTML = abRows(B);
  if (!ed) return;
  if (!A || !B) {
    ed.innerHTML = '<span class="ph-empty">A와 B를 모두 저장하면 차이가 표시됩니다.</span>';
    return;
  }
  const chips = [];
  const push = (label, val, good) => chips.push('<span class="dchip ' + (good === true ? 'up' : good === false ? 'down' : '') + '"><i>' + label + '</i>' + val + '</span>');
  if (A.ring != null && B.ring != null) { const d = B.ring - A.ring; push('울림', (d >= 0 ? '+' : '') + d.toFixed(1) + ' dB', d >= 0); }
  if (A.tension != null && B.tension != null) { const d = B.tension - A.tension; push('텐션', (d >= 0 ? '+' : '') + d + '%', d <= 0); }
  if (A.h1h2 != null && B.h1h2 != null) { const d = B.h1h2 - A.h1h2; push('H1−H2', (d >= 0 ? '+' : '') + d.toFixed(1) + ' dB', null); }
  if (A.support != null && B.support != null) { const d = B.support - A.support; push('지지', (d >= 0 ? '+' : '') + d + '점', d >= 0); }
  if (A.vowelConf != null && B.vowelConf != null) { const d = Math.round((B.vowelConf - A.vowelConf) * 100); push('모음 명료도', (d >= 0 ? '+' : '') + d + '%p', d >= 0); }
  if (A.f0avg && B.f0avg) { const st = 12 * Math.log2(B.f0avg / A.f0avg); push('평균 음정', (st >= 0 ? '+' : '') + st.toFixed(1) + '반음', null); }
  ed.innerHTML = '<span class="dlead">B − A</span>' + chips.join('');
}

function saveTake(slot) {
  const msg = $('abMsg');
  const t = takeOf(5);
  if (!t) {
    if (msg) { msg.textContent = '최근 5초에 소리가 부족합니다 · 실시간 분석을 켜고 다시 시도해 주세요'; msg.classList.add('warn'); }
    return;
  }
  S.ab[slot] = t;
  renderAB();
  if (msg) { msg.textContent = '테이크 ' + slot + ' 저장 · ' + t.time + ' · ' + noteLabel(t.f0avg); msg.classList.remove('warn'); }
}

/* ---------- 데일리 워밍업 로그 ---------- */
const WARM_KEY = 'vtl.warmupLogs.v1';
function loadWarmLogs() {
  try {
    const raw = localStorage.getItem(WARM_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr : [];
  } catch (e) { return []; }
}
function saveWarmLogs(list) {
  try { localStorage.setItem(WARM_KEY, JSON.stringify(list.slice(-90))); } catch (e) { /* storage unavailable */ }
}
function warmMsg(text, bad) {
  const el = $('warmMsg');
  if (!el) return;
  el.textContent = text;
  el.classList.toggle('warn', !!bad);
}
function saveWarmup() {
  const rep = phraseReport(5);
  if (!rep) { warmMsg('먼저 5초 정도 소리를 내 주세요', true); return; }
  const d = new Date();
  const p2 = (n) => (n < 10 ? '0' : '') + n;
  const key = d.getFullYear() + '-' + p2(d.getMonth() + 1) + '-' + p2(d.getDate());
  const item = {
    date: key, at: Date.now(), voice: S.voice, style: S.style,
    stability: rep.support ? rep.support.score : null,
    h1h2: rep.h1h2, ring: rep.ring, bright: rep.bright,
    tension: rep.tension ? rep.tension.score : null,
    f0avg: Math.round(rep.f0avg), vowel: rep.vowelSym,
  };
  const list = loadWarmLogs().filter((x) => x.date !== key);
  list.push(item);
  list.sort((a, b) => (a.date < b.date ? -1 : 1));
  saveWarmLogs(list);
  renderWarmLog(list);
  warmMsg(key + ' 워밍업을 기록했습니다 · 지지 ' + (item.stability == null ? '—' : item.stability) + ' · 텐션 ' + (item.tension == null ? '—' : item.tension));
}
function warmCondition(x) {
  if (x.stability == null) return '—';
  if (x.stability >= 70 && (x.tension == null || x.tension < 70)) return '목 풀림';
  if (x.stability >= 50) return '보통';
  return '피로 신호';
}
function renderWarmLog(listArg) {
  const list = listArg || loadWarmLogs();
  const el = $('warmList');
  if (el) {
    el.innerHTML = list.length
      ? list.slice(-7).reverse().map((x) => {
        const cond = warmCondition(x);
        return '<li><b>' + x.date.slice(5) + '</b><span>안정 ' + (x.stability == null ? '—' : x.stability)
          + ' · 텐션 ' + (x.tension == null ? '—' : x.tension)
          + ' · 링 ' + fmtDb(x.ring) + '</span><em class="' + (cond === '목 풀림' ? 'ok' : cond === '피로 신호' ? 'bad' : '') + '">' + cond + '</em></li>';
      }).join('')
      : '<li class="ph-empty">아직 기록이 없습니다 · 소리를 낸 뒤 오늘 워밍업을 저장해 보세요.</li>';
  }
  drawWarmChart(list.slice(-10));
}
function drawWarmChart(items) {
  const cv = $('warmCanvas');
  if (!cv) return;
  const sz = fitCanvas(cv);
  if (sz.w < 30 || sz.h < 24) return;
  const g = cv.getContext('2d');
  const { w, h } = sz;
  g.clearRect(0, 0, w, h);
  const padL = 20, padR = 6, padT = 6, padB = 12;
  const W = w - padL - padR, H = h - padT - padB;
  g.font = '8px "JetBrains Mono", monospace';
  g.textBaseline = 'middle';
  for (const v of [0, 50, 100]) {
    const y = padT + (1 - v / 100) * H;
    g.strokeStyle = 'rgba(127,147,164,0.22)';
    g.beginPath(); g.moveTo(padL, y); g.lineTo(w - padR, y); g.stroke();
    g.fillStyle = 'rgba(127,147,164,0.8)';
    g.textAlign = 'right';
    g.fillText(String(v), padL - 3, y);
  }
  if (!items.length) {
    g.fillStyle = 'rgba(127,147,164,0.9)';
    g.textAlign = 'center';
    g.font = '10px Pretendard, system-ui, sans-serif';
    g.fillText('기록이 쌓이면 추이를 그립니다', padL + W / 2, padT + H / 2);
    return;
  }
  const xOf = (i) => padL + (items.length === 1 ? W / 2 : (i / (items.length - 1)) * W);
  const yOf = (v) => padT + (1 - clamp(v, 0, 100) / 100) * H;
  const series = (key, color) => {
    const pts = items.map((x, i) => (x[key] == null ? null : [xOf(i), yOf(x[key])]));
    g.strokeStyle = color;
    g.lineWidth = 1.6;
    g.beginPath();
    let pen = false;
    for (const p of pts) {
      if (!p) { pen = false; continue; }
      if (!pen) { g.moveTo(p[0], p[1]); pen = true; } else g.lineTo(p[0], p[1]);
    }
    g.stroke();
    g.fillStyle = color;
    for (const p of pts) if (p) { g.beginPath(); g.arc(p[0], p[1], 2.1, 0, TAU); g.fill(); }
  };
  series('stability', '#0e9384');
  series('tension', '#cf4a76');
  g.fillStyle = 'rgba(127,147,164,0.85)';
  if (items.length === 1) {
    g.textAlign = 'center';
    g.fillText(items[0].date.slice(5), padL + W / 2, h - 5);
  } else {
    g.textAlign = 'left';
    g.fillText(items[0].date.slice(5), padL, h - 5);
    g.textAlign = 'right';
    g.fillText(items[items.length - 1].date.slice(5), w - padR, h - 5);
  }
}

/* ============================================================
   아르페지오 · 빠사지오 타겟 트레이너
   ============================================================ */
const TR = {
  playing: false, pattern: 'arp1358', tempo: 84, shift: 0,
  seq: [], notes: [], dur: 0.714, total: 0, t0audio: 0, elapsed: 0, idx: -1,
  nodes: [], master: null, baseLive: 0, noteIdx: -1, noteCents: [], scores: [],
};
const TR_PATTERNS = {
  arp1358: { label: '1-3-5-8 아르페지오', steps: [0, 4, 7, 12, 7, 4], repeat: 2 },
  arp135: { label: '1-3-5 아르페지오', steps: [0, 4, 7, 4, 0], repeat: 2 },
  scale5: { label: '5음 스케일 (도레미솔라)', steps: [0, 2, 4, 7, 9, 7, 4, 2], repeat: 1 },
};
function trBaseMidi() {
  return Math.round(freqToMidi(voiceType().primo[0])) - 4 + TR.shift;
}
function trSeq() {
  const pat = TR_PATTERNS[TR.pattern] || TR_PATTERNS.arp1358;
  const base = trBaseMidi();
  const out = [];
  for (let r = 0; r < pat.repeat; r++) for (const st of pat.steps) out.push(base + st);
  return out;
}
function trPlay() {
  const ctx = ensureCtx();
  if (!ctx) return;
  trStop(true);
  const notes = trSeq();
  const dur = 60 / TR.tempo;
  const t0 = ctx.currentTime + 0.35;
  const master = ctx.createGain();
  master.gain.value = 0.9;
  master.connect(ctx.destination);
  for (let i = 0; i < notes.length; i++) {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = midiToFreq(notes[i]);
    const a = t0 + i * dur;
    const b = a + dur * 0.9;
    g.gain.setValueAtTime(0.0001, a);
    g.gain.exponentialRampToValueAtTime(0.16, a + 0.025);
    g.gain.exponentialRampToValueAtTime(0.0001, b);
    osc.connect(g);
    g.connect(master);
    osc.start(a);
    osc.stop(b + 0.03);
    TR.nodes.push(osc, g);
  }
  TR.master = master;
  TR.notes = notes;
  TR.seq = notes.map((m, i) => ({ midi: m, t: i * dur, dur }));
  TR.dur = dur;
  TR.total = notes.length * dur;
  TR.t0audio = t0;
  TR.baseLive = S.live.active ? S.live.now : 0;
  TR.playing = true;
  TR.elapsed = 0;
  TR.noteIdx = -1;
  TR.noteCents = [];
  TR.scores = [];
  TR.idx = -1;
  const b = $('trPlay');
  if (b) { b.classList.add('is-on'); b.textContent = '■ 정지'; }
  txt('trHint', '기준음을 들으며 같은 음을 따라 불러 보세요 · 마이크를 켜면 내 음정이 겹쳐 그려집니다');
  drawTrainer();
}
function trStop(silent) {
  if (TR.master) { try { TR.master.disconnect(); } catch (e) { /* ignore */ } TR.master = null; }
  for (const n of TR.nodes) {
    try { if (n.stop) n.stop(); } catch (e) { /* ignore */ }
    try { n.disconnect(); } catch (e) { /* ignore */ }
  }
  TR.nodes = [];
  TR.playing = false;
  const b = $('trPlay');
  if (b) { b.classList.remove('is-on'); b.textContent = '▶ 연주'; }
  if (!silent) drawTrainer();
}
function finalizeTrNote() {
  if (TR.noteCents.length < 2) return;
  TR.scores.push(median(TR.noteCents.map((c) => Math.abs(c))));
}
function trTick() {
  if (!TR.playing || !actx) return;
  TR.elapsed = actx.currentTime - TR.t0audio;
  if (TR.elapsed > TR.total + 0.3) { trFinish(); return; }
  const idx = clamp(Math.floor(TR.elapsed / TR.dur), 0, TR.seq.length - 1);
  if (idx !== TR.noteIdx) {
    if (TR.noteIdx >= 0) finalizeTrNote();
    TR.noteIdx = idx;
    TR.noteCents = [];
  }
  TR.idx = idx;
  const nm = TR.seq[idx].midi;
  txt('trTargetNote', noteLabel(midiToFreq(nm)));
  const z = zoneOf(midiToFreq(nm));
  txt('trZone', z.code >= 2 ? '2차 빠사지오' : z.code >= 1 ? '1차 빠사지오' : z.code >= 3 ? '고음' : '아래 구간');
  const L = S.live;
  const lf = L.frames.length ? L.frames[L.frames.length - 1] : null;
  if (lf && lf.f0 > 0 && (L.now - lf.t) < 0.3) {
    const cents = 1200 * Math.log2(lf.f0 / midiToFreq(nm));
    if (Math.abs(cents) < 200) TR.noteCents.push(cents);
    txt('trLiveNote', noteLabel(lf.f0) + ' · ' + Math.round(cents) + '¢');
  } else {
    txt('trLiveNote', '—');
  }
  if (TR.noteCents.length >= 2) {
    const m = median(TR.noteCents);
    txt('trScore', Math.round(clamp(100 - Math.abs(m) * 1.1, 0, 100)) + '%');
  }
  drawTrainer();
}
function trFinish() {
  finalizeTrNote();
  const avg = TR.scores.length ? TR.scores.reduce((s, x) => s + x, 0) / TR.scores.length : null;
  trStop(true);
  txt('trScore', avg == null ? '—' : Math.round(clamp(100 - avg * 1.1, 0, 100)) + '%');
  txt('trHint', avg == null
    ? '연주를 마쳤습니다 · 마이크를 켜면 내 음정이 목표선에 겹쳐 그려집니다'
    : '이번 아르페지오 평균 오차 ' + Math.round(avg) + '¢ · ' + (avg < 20 ? '아주 정확합니다' : avg < 40 ? '좋습니다, 반음 천천히' : '한 단계 느린 템포로 다시'));
  drawTrainer();
}
function updateTrUI() {
  const notes = trSeq();
  const lo = noteLabel(midiToFreq(Math.min(...notes)));
  const hi = noteLabel(midiToFreq(Math.max(...notes)));
  txt('trKey', noteLabel(midiToFreq(trBaseMidi())));
  txt('trRange', lo + ' – ' + hi);
  drawTrainer();
}
function drawTrainer() {
  const cv = $('trainerCanvas');
  if (!cv) return;
  const sz = fitCanvas(cv);
  if (sz.w < 60 || sz.h < 30) return;
  const g = cv.getContext('2d');
  const { w, h } = sz;
  const seq = TR.seq.length ? TR.seq : trSeq().map((m, i) => ({ midi: m, t: i * (60 / TR.tempo), dur: 60 / TR.tempo }));
  const dur = 60 / TR.tempo;
  const total = seq.length * dur;
  const midis = seq.map((n) => n.midi);
  const lo = Math.min(...midis) - 2, hi = Math.max(...midis) + 3;
  const padL = 24, padR = 8, padT = 8, padB = 13;
  const W = w - padL - padR, H = h - padT - padB;
  const xOf = (t) => padL + (t / Math.max(0.1, total)) * W;
  const yOf = (m) => padT + (1 - (m - lo) / Math.max(1, hi - lo)) * H;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.92)';
  g.fillRect(0, 0, w, h);
  g.font = '8px "JetBrains Mono", monospace';
  g.textBaseline = 'middle';
  for (let m = Math.ceil(lo); m <= hi; m++) {
    if (((m % 12) + 12) % 12 !== 0) continue;
    const y = yOf(m);
    g.strokeStyle = 'rgba(255,255,255,0.08)';
    g.beginPath(); g.moveTo(padL, y); g.lineTo(w - padR, y); g.stroke();
    g.fillStyle = 'rgba(200,225,235,0.45)';
    g.textAlign = 'right';
    g.fillText('C' + (Math.floor(m / 12) - 1), padL - 4, y);
  }
  const v = voiceType();
  const band = (hz1, hz2, col) => {
    const m1 = freqToMidi(hz1), m2 = freqToMidi(hz2);
    if (m2 < lo || m1 > hi) return;
    const y1 = yOf(clamp(m2, lo, hi)), y2 = yOf(clamp(m1, lo, hi));
    g.fillStyle = col;
    g.fillRect(padL, y1, W, Math.max(2, y2 - y1));
  };
  band(v.primo[0], v.primo[1], 'rgba(45,212,191,0.12)');
  band(v.sec[0], v.sec[1], 'rgba(251,113,133,0.12)');
  for (const n of seq) {
    const x1 = xOf(n.t), x2 = xOf(n.t + dur * 0.94);
    const z = zoneOf(midiToFreq(n.midi));
    g.fillStyle = z.code >= 2 ? 'rgba(251,113,133,0.95)' : z.code >= 1 ? 'rgba(251,191,36,0.95)' : 'rgba(94,234,212,0.9)';
    g.fillRect(x1 + 1, yOf(n.midi) - 2, Math.max(2, x2 - x1 - 2), 4);
  }
  if (TR.playing && S.live.frames.length) {
    const base = TR.baseLive;
    g.beginPath();
    let pen = false;
    for (const f of S.live.frames) {
      const t = f.t - base;
      if (t < 0 || t > total) { pen = false; continue; }
      if (!(f.f0 > 0)) { pen = false; continue; }
      const x = padL + (t / total) * W;
      const y = yOf(clamp(freqToMidi(f.f0), lo, hi));
      if (!pen) { g.moveTo(x, y); pen = true; } else g.lineTo(x, y);
    }
    g.strokeStyle = 'rgba(255,255,255,0.92)';
    g.lineWidth = 1.6;
    g.stroke();
    const x = clamp(xOf(TR.elapsed), padL, w - padR);
    g.strokeStyle = 'rgba(255,120,150,0.9)';
    g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, h - padB); g.stroke();
  }
  g.fillStyle = 'rgba(190,225,235,0.6)';
  g.font = '9px Pretendard, system-ui, sans-serif';
  g.textAlign = 'left';
  g.fillText(noteLabel(midiToFreq(Math.min(...midis))), padL + 2, h - 6);
  g.textAlign = 'right';
  g.fillText(noteLabel(midiToFreq(Math.max(...midis))), w - padR, h - 6);
}
function isLabOpen() {
  const el = $('lab');
  return !!(el && el.open);
}

function buildLab() {
  const pat = $('trPattern');
  if (pat) {
    pat.innerHTML = Object.keys(TR_PATTERNS).map((k) => '<option value="' + k + '">' + TR_PATTERNS[k].label + '</option>').join('');
    pat.value = TR.pattern;
    pat.addEventListener('change', () => { TR.pattern = pat.value; trStop(true); TR.seq = []; updateTrUI(); });
  }
  const tem = $('trTempo');
  if (tem) {
    tem.innerHTML = [60, 72, 84, 96, 120].map((b) => '<option value="' + b + '"' + (b === TR.tempo ? ' selected' : '') + '>♩=' + b + '</option>').join('');
    tem.addEventListener('change', () => { TR.tempo = parseInt(tem.value, 10); trStop(true); TR.seq = []; updateTrUI(); });
  }
  const down = $('trDown'), up = $('trUp');
  if (down) down.addEventListener('click', () => { TR.shift = clamp(TR.shift - 1, -12, 12); trStop(true); TR.seq = []; updateTrUI(); });
  if (up) up.addEventListener('click', () => { TR.shift = clamp(TR.shift + 1, -12, 12); trStop(true); TR.seq = []; updateTrUI(); });
  const play = $('trPlay');
  if (play) play.addEventListener('click', () => { if (TR.playing) trStop(); else trPlay(); });

  const tabs = [
    ['labTabTrainer', 'labTrainer'],
    ['labTabAB', 'labAB'],
    ['labTabLog', 'labLog'],
    ['labTabVow5', 'labVow5'],
    ['labTabSovt', 'labSovt'],
  ];
  for (const [btnId, panelId] of tabs) {
    const b = $(btnId);
    if (!b) continue;
    b.addEventListener('click', () => {
      for (const [bi, pi] of tabs) {
        const bb = $(bi), pp = $(pi);
        if (bb) { const on = bi === btnId; bb.classList.toggle('is-on', on); bb.setAttribute('aria-selected', on ? 'true' : 'false'); }
        if (pp) pp.hidden = pi !== panelId;
      }
      if (panelId === 'labTrainer') drawTrainer();
      if (panelId === 'labLog') drawWarmChart(loadWarmLogs().slice(-10));
      if (panelId === 'labVow5') { if (!$('v5List').children.length) v5Mount(); v5Render(); }
    });
  }

  const bp = $('btnPhrase');
  if (bp) bp.addEventListener('click', () => renderPhrase(phraseReport(5), false));

  v5Mount();
  const v5s = $('v5Start'), v5e = $('v5Stop'), v5c = $('v5Clear');
  if (v5s) v5s.addEventListener('click', v5Start);
  if (v5e) v5e.addEventListener('click', v5Stop);
  if (v5c) v5c.addEventListener('click', () => { v5Reset(); v5Render(true); txt('v5Score', '—'); txt('v5Msg', '지웠습니다 · 한 호흡에 다섯 모음을 이어 불러 주세요.'); });
  const sv = $('sovtStart'), sr = $('sovtReset');
  if (sv) sv.addEventListener('click', sovtStart);
  if (sr) sr.addEventListener('click', sovtReset);
  const sumClose = $('sumClose'), sumAgain = $('sumAgain');
  if (sumClose) sumClose.addEventListener('click', hideSessionSummary);
  if (sumAgain) sumAgain.addEventListener('click', () => { hideSessionSummary(); if (!S.live.active) startMic(); });
  const sm = $('sumModal');
  if (sm) sm.addEventListener('click', (e) => { if (e.target === sm) hideSessionSummary(); });

  const toolTabs = [
    ['tabBtnSim', 'tabSim'],
    ['tabBtnFile', 'tabFile'],
    ['tabBtnVoice', 'tabVoice'],
  ];
  for (const [btnId, panelId] of toolTabs) {
    const b = $(btnId);
    if (!b) continue;
    b.addEventListener('click', () => {
      for (const [bi, pi] of toolTabs) {
        const bb = $(bi), pp = $(pi);
        if (bb) { const on = bi === btnId; bb.classList.toggle('is-on', on); bb.setAttribute('aria-selected', on ? 'true' : 'false'); }
        if (pp) pp.hidden = pi !== panelId;
      }
      TL.cache = null;
    });
  }
  const sa = $('abSaveA'), sb = $('abSaveB');
  if (sa) sa.addEventListener('click', () => saveTake('A'));
  if (sb) sb.addEventListener('click', () => saveTake('B'));
  const ws = $('warmSave');
  if (ws) ws.addEventListener('click', saveWarmup);
  const wc = $('warmClear');
  if (wc) wc.addEventListener('click', () => {
    saveWarmLogs([]);
    renderWarmLog([]);
    warmMsg('워밍업 기록을 지웠습니다');
  });
  const lab = $('lab');
  if (lab) lab.addEventListener('toggle', () => { if (lab.open) { drawTrainer(); drawWarmChart(loadWarmLogs().slice(-10)); } });
  const tools = $('tools');
  const bt = $('btnTools');
  if (bt && tools) {
    bt.addEventListener('click', () => {
      tools.open = !tools.open;
      bt.setAttribute('aria-expanded', tools.open ? 'true' : 'false');
      if (tools.open) tools.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }
}


/* ============================================================
   v5 라이브 스튜디오 — 구현
   ============================================================ */

/* ============================================================
   v5 — 얼굴 라이브 코칭 · 내 기준점 · 동시 녹화 복기 · 피아노 반주
   - 모든 얼굴 값은 3D 눈 사이 거리(IOD)로 정규화하고, 롤(기울임)을 편 뒤
     요/피치를 보정한다. 거리·각도·해상도가 바뀌어도 같은 값이 나온다.
   - MediaPipe FaceLandmarker 표준 478점 토폴로지 인덱스를 canonical_face_model.obj
     좌표로 검증해 사용한다(주석의 좌표는 그 검증값).
   ============================================================ */

/* ---------- 0. 얼굴 지표: 순수 계산 ---------- */
const FM = (() => {
  const RAD = Math.PI / 180;

  /* 표준 토폴로지 (canonical_face_model.obj, 단위 임의 · IOD=8.892)
     눈 바깥 33/263 (y 2.664, x ∓4.446) · 눈 안쪽 133/362
     눈 아래 111/340 (y 1.412) · 볼 50/280 (y -0.702) · 광대뼈 116/345 (y 0.937)
     입꼬리 61/291 (y -4.343) · 윗입술 안쪽 13 (y -3.994) · 아랫입술 안쪽 14 (y -4.542)
     코끝 1 (y -1.127) · 이마 10 (y 8.262) · 턱끝 152 (y -9.403) */
  const LM = {
    eyeOuterL: 33, eyeOuterR: 263,
    eyeInnerL: 133, eyeInnerR: 362,
    underEyeL: 111, underEyeR: 340,
    cheekL: 50, cheekR: 280,
    cheekboneL: 116, cheekboneR: 345,
    cornerL: 61, cornerR: 291,
    lipUp: 13, lipLow: 14,
    noseTip: 1, forehead: 10, chin: 152,
  };
  /* 입술 윤곽(위/아래/안쪽) — 표준 토폴로지 순서 */
  const LIP_UPPER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291];
  const LIP_LOWER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291];
  const LIP_INNER = [78, 191, 80, 81, 13, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];
  const EDGES = [];
  for (let i = 0; i < LIP_UPPER.length - 1; i++) EDGES.push([LIP_UPPER[i], LIP_UPPER[i + 1]]);
  for (let i = 0; i < LIP_LOWER.length - 1; i++) EDGES.push([LIP_LOWER[i], LIP_LOWER[i + 1]]);
  for (let i = 0; i < LIP_INNER.length; i++) EDGES.push([LIP_INNER[i], LIP_INNER[(i + 1) % LIP_INNER.length]]);

  /* MediaPipe는 x를 영상 너비, y를 높이, z를 x와 같은 스케일로 정규화한다.
     세 축을 모두 '너비 단위'로 맞춰야 3D 거리·각도가 성립한다. */
  function prep(lm, w, h) {
    const ar = (w > 0 && h > 0) ? h / w : 1;
    const out = new Array(lm.length);
    for (let i = 0; i < lm.length; i++) {
      const p = lm[i] || {};
      out[i] = { x: +p.x || 0, y: (+p.y || 0) * ar, z: +p.z || 0 };
    }
    return out;
  }

  function bad(issue) {
    return { valid: false, issues: [issue], score: 0, iod: 0, roll: 0, yaw: 0, pitch: 0,
      mouthRatio: 0, mouthV: 0, mouthW: 0, mouthWn: 0, cheekDrop: 0, cornerDrop: 0, lift: 0 };
  }

  function compute(lm, w, h) {
    if (!lm || lm.length < 468) return bad('short');
    const P = prep(lm, w, h);
    const A = P[LM.eyeOuterL], B = P[LM.eyeOuterR];
    const dx = B.x - A.x, dy = B.y - A.y, dz = B.z - A.z;
    const iod = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (!(iod > 0)) return bad('iod');

    /* 각도: 롤 = 눈선의 화면 기울기, 요 = 눈선의 깊이 기울기,
       피치 = 이마–턱 축이 카메라 쪽으로 기운 각(양수 = 턱 들림) */
    const roll = Math.atan2(dy, dx) / RAD;
    const yaw = Math.atan2(dz, dx) / RAD;
    const pitch = Math.atan2(P[LM.forehead].z - P[LM.chin].z, P[LM.chin].y - P[LM.forehead].y) / RAD;

    /* 롤 제거용 기준 (눈 중점) — 각도 계산에만 쓴다 */
    const cx = (A.x + B.x) / 2, cy = (A.y + B.y) / 2;
    const c = Math.cos(-roll * RAD), s = Math.sin(-roll * RAD);
    const RX = (i) => { const p = P[i]; const x = p.x - cx, y = p.y - cy; return cx + x * c - y * s; };
    const RY = (i) => { const p = P[i]; const x = p.x - cx, y = p.y - cy; return cy + x * s + y * c; };

    /* 롤·요·피치를 역회전해 '머리 좌표계'로 되돌린 뒤 잰다.
       → 얼굴이 기울거나 돌아가도 길이·비율이 그대로 유지된다. */
    const ox = (A.x + B.x) / 2, oy = (A.y + B.y) / 2, oz = (A.z + B.z) / 2;
    /* 이미지 좌표(y가 아래)에서는 축마다 회전 부호가 다르다.
       |yaw|·|pitch| ≤ 20°, |roll| ≤ 20° 합성 자세에서 오차 0.1% 이내로 검증된 부호. */
    const cr = Math.cos(-roll * RAD), sr = Math.sin(-roll * RAD);
    const cyw = Math.cos(yaw * RAD), syw = Math.sin(yaw * RAD);
    const cp = Math.cos(pitch * RAD), sp = Math.sin(pitch * RAD);
    const Q = (i) => {
      const p = P[i];
      const x = p.x - ox, y = p.y - oy, z = p.z - oz;
      const x1 = x * cr - y * sr, y1 = x * sr + y * cr;
      const x2 = x1 * cyw + z * syw, z2 = -x1 * syw + z * cyw;
      const y3 = y1 * cp - z2 * sp, z3 = y1 * sp + z2 * cp;
      return { x: x2, y: y3, z: z3 };
    };

    const mouthW0 = Math.hypot(Q(LM.cornerR).x - Q(LM.cornerL).x, Q(LM.cornerR).y - Q(LM.cornerL).y);
    const mouthV0 = Math.hypot(Q(LM.lipUp).x - Q(LM.lipLow).x, Q(LM.lipUp).y - Q(LM.lipLow).y);
    const mouthRatio = mouthV0 / Math.max(mouthW0, 1e-6);
    const mouthWn = mouthW0 / iod;

    /* 광대: 눈 아래선 → 볼(50/280) 60% + 광대뼈(116/345) 40% 의 세로 거리.
       값이 크면 광대가 눈에서 멀다 = 처짐. 입꼬리는 코끝보다 아래(값 +). */
    const underEyeY = (Q(LM.underEyeL).y + Q(LM.underEyeR).y) / 2;
    const cheekY = 0.6 * ((Q(LM.cheekL).y + Q(LM.cheekR).y) / 2) + 0.4 * ((Q(LM.cheekboneL).y + Q(LM.cheekboneR).y) / 2);
    const cheekDrop = (cheekY - underEyeY) / iod;
    const cornerDrop = (((Q(LM.cornerL).y + Q(LM.cornerR).y) / 2) - Q(LM.noseTip).y) / iod;

    /* 리프팅 지수: 클수록 광대·입꼬리가 올라간 상태 */
    const lift = -(0.65 * cheekDrop + 0.35 * cornerDrop);
    const faceLen = Math.hypot(Q(LM.forehead).x - Q(LM.chin).x, Q(LM.forehead).y - Q(LM.chin).y, Q(LM.forehead).z - Q(LM.chin).z);

    const issues = [];
    if (!isFinite(iod) || !isFinite(mouthRatio) || !isFinite(lift) || !isFinite(pitch)) issues.push('nan');
    if (iod < 0.030 || iod > 0.40) issues.push('size');        /* 너무 멀거나(3%) 너무 가까움(40%) */
    if (Math.abs(yaw) > 28) issues.push('yaw');                /* 좌우 회전 큼 */
    if (Math.abs(roll) > 20) issues.push('roll');              /* 갸우뚱 큼 */
    if (Math.abs(pitch) > 28) issues.push('pitch');            /* 고개 상하 큼 */
    if (mouthWn < 0.30 || mouthWn > 0.95) issues.push('mouthw');
    if (mouthRatio < 0 || mouthRatio > 1.9) issues.push('mouth');
    if (faceLen / iod < 1.40 || faceLen / iod > 2.80) issues.push('face');
    if (cheekDrop < 0.02 || cheekDrop > 0.55) issues.push('cheek');

    const score = Math.max(0, 100 - issues.length * 34);
    return {
      valid: issues.length === 0, issues, score,
      iod, roll, yaw, pitch,
      mouthW: mouthW0, mouthV: mouthV0, mouthRatio, mouthWn,
      cheekDrop, cornerDrop, lift, faceLen, faceRatio: faceLen / iod,
    };
  }

  /* 시간 기반 EMA — 프레임레이트가 달라도 같은 속도로 다듬는다 */
  function alpha(dtSec, tau) {
    const t = Math.max(0.01, tau || 0.20);
    return 1 - Math.exp(-Math.max(0, dtSec) / t);
  }
  const KEYS = ['mouthW', 'mouthV', 'mouthRatio', 'mouthWn', 'cheekDrop', 'cornerDrop', 'lift', 'pitch', 'yaw', 'roll', 'iod', 'score'];
  function ema(prev, cur, a) {
    if (!prev) { const o = { ...cur }; return o; }
    const o = { ...cur };
    for (const k of KEYS) {
      if (typeof cur[k] === 'number' && isFinite(cur[k]) && typeof prev[k] === 'number' && isFinite(prev[k])) {
        o[k] = prev[k] + (cur[k] - prev[k]) * a;
      }
    }
    return o;
  }

  function median(arr) {
    if (!arr || !arr.length) return null;
    const s = arr.slice().sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }
  function stdev(arr) {
    if (!arr || arr.length < 2) return 0;
    const m = arr.reduce((s, x) => s + x, 0) / arr.length;
    return Math.sqrt(arr.reduce((s, x) => s + (x - m) * (x - m), 0) / (arr.length - 1));
  }

  /* 기준 대비 변화량 + 이탈 판정(deadband) */
  const DEF_TOL = { lift: 8, ratio: 18, mouth: 5, pitch: 5 };
  function compare(cur, ref, tol) {
    if (!cur || !ref) return null;
    const t = tol || ref.tol || DEF_TOL;
    const div = (x) => Math.max(0.02, Math.abs(x));
    const liftPct = (cur.lift - ref.lift) / div(ref.lift) * 100;
    const mouthPct = (cur.mouthWn - ref.mouthWn) / Math.max(0.05, ref.mouthWn) * 100;
    const vertPct = (cur.mouthV - ref.mouthV) / Math.max(0.005, ref.mouthV) * 100;
    const ratioPct = (cur.mouthRatio - ref.mouthRatio) / Math.max(0.02, ref.mouthRatio) * 100;
    const pitchDelta = cur.pitch - ref.pitch;
    return {
      liftPct, mouthPct, vertPct, ratioPct, pitchDelta,
      cheekDropped: liftPct <= -t.lift,
      mouthSpread: ratioPct <= -t.ratio && mouthPct >= t.mouth,
      chinUp: pitchDelta >= t.pitch,
      tol: t,
    };
  }

  function baselineOf(samples, tensionSamples, meta) {
    if (!samples || samples.length < 15) return null;
    const pick = (k) => median(samples.map((s) => s[k]));
    const sd = (k) => stdev(samples.map((s) => s[k]));
    const m = {
      mouthW: pick('mouthW'), mouthV: pick('mouthV'), mouthRatio: pick('mouthRatio'),
      mouthWn: pick('mouthWn'), cheekDrop: pick('cheekDrop'), cornerDrop: pick('cornerDrop'),
      lift: pick('lift'), pitch: pick('pitch'),
    };
    const d = {
      mouthW: sd('mouthW'), mouthV: sd('mouthV'), mouthRatio: sd('mouthRatio'),
      mouthWn: sd('mouthWn'), cheekDrop: sd('cheekDrop'), cornerDrop: sd('cornerDrop'),
      lift: sd('lift'), pitch: sd('pitch'),
    };
    const ten = tensionSamples && tensionSamples.length >= 8 ? median(tensionSamples) : null;
    /* 개인 편차의 2.4σ와 최소 deadband 중 큰 쪽 → 과민 경고 방지 */
    const tol = {
      lift: clamp(2.4 * d.lift / Math.max(0.02, Math.abs(m.lift)) * 100, 6, 20),
      ratio: clamp(2.4 * d.mouthRatio / Math.max(0.02, m.mouthRatio) * 100, 14, 40),
      mouth: clamp(2.4 * d.mouthWn / Math.max(0.05, m.mouthWn) * 100, 3, 14),
      pitch: clamp(2.4 * d.pitch, 3.5, 12),
    };
    return {
      at: Date.now(), n: samples.length, m, sd: d, tol, tension: ten,
      voice: meta && meta.voice, style: meta && meta.style,
    };
  }

  return { LM, LIP_UPPER, LIP_LOWER, LIP_INNER, EDGES, DEF_TOL, prep, compute, ema, alpha, median, stdev, compare, baselineOf };
})();
window.FaceMetrics = FM;

/* ---------- 1. 카메라 라이브 ---------- */
const MP_VER = '0.10.14';
const MP_MODULE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@' + MP_VER + '/vision_bundle.mjs';
const MP_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@' + MP_VER + '/wasm';
const MP_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const CAM_WORKER_URL = 'cam-worker.js';
const BASE_KEY = 'vtl.base.v1';

/* 안드로이드 WebView(APK)인지 — 여기서는 GPU delegate가 WebGL 합성기와 교착되므로 CPU로 바로 간다 */
function camIsWebView() {
  try {
    if (/[?&](apk|android)=?/i.test(location.search || '')) return true;
    if (/\bwv\b/i.test(navigator.userAgent || '')) return true;
    if (window.AndroidShell && typeof window.AndroidShell === 'object') return true;
  } catch (e) { /* ignore */ }
  return false;
}

const CAM = {
  on: false,
  status: 'off',        /* off | starting | live | denied | blocked | notfound | fail | unsupported */
  stream: null, lm: null, model: 'none', modelErr: '',
  raf: 0, lastDetect: 0, lastDraw: 0,
  loopT: 0, took: 0, gap: 0, iters: 0, slow: false, slowRun: 0, fastRun: 0,
  drawAt: 0, cvSize: null, cvDirty: true, ro: null,
  sm: null, raw: null, lastLm: null, lmSm: null, lmAt: 0, smAt: 0,
  faceAt: 0, lostAt: 0, frames: 0, bad: 0,
  /* v5 — 이상치 프레임 제거·자세 적응 스무딩 */
  hist5: [], outliers: 0, workerPose: null,
  fps: 0, fpsN: 0, fpsT: 0,
  neutral: [], ref: null, refKind: 'none',
  baseline: null, base: null,
  flag: { cheek: false, mouth: false, pitch: false },
  flagAt: { cheek: 0, mouth: 0, pitch: 0 },
  delta: null,
  note: '', noteWarn: false,
  mirror: true,
  rect: null,
  /* --- 전용 Web Worker(얼굴 인식) --- */
  worker: null, workerOk: false, wOff: false, wDown: false,
  wbusy: false, wAt: 0, wResultAt: 0, wSent: 0, wSkipped: 0, wFail: 0, wMiss: 0,
  wDelegate: '', wInitMs: 0, wErr: '', wGpuErr: '',
  wCanvas: null, paused: false,
};

function camLoadBaseline() {
  try {
    const b = JSON.parse(localStorage.getItem(BASE_KEY) || 'null');
    if (b && b.m && isFinite(b.m.mouthRatio) && isFinite(b.m.lift)) return b;
  } catch (e) { /* storage unavailable */ }
  return null;
}
function camSaveBaseline(b) {
  try {
    if (b) localStorage.setItem(BASE_KEY, JSON.stringify(b));
    else localStorage.removeItem(BASE_KEY);
  } catch (e) { /* ignore */ }
}

function camNote(msg, warn) {
  CAM.note = msg || '';
  CAM.noteWarn = !!warn;
  const el = $('camNote');
  if (el) {
    el.textContent = CAM.note || '카메라·마이크는 이 기기 안에서만 처리되고 어디로도 전송되지 않습니다.';
    el.classList.toggle('warn', !!warn);
  }
}

function camPaint() {
  const on = CAM.on;
  const card = $('camCard');
  if (card) card.classList.toggle('is-on', on);
  const label = {
    off: '카메라 꺼짐', starting: '카메라 여는 중', live: '라이브',
    denied: '권한 필요', blocked: '미니앱 제한', notfound: '카메라 없음', fail: '카메라 오류', unsupported: '지원 안 됨',
  }[CAM.status] || '카메라 꺼짐';
  txt('camStatusBadge', label);
  /* v7 — 모드별로 보는 모델과 상태 문구가 다르다 */
  const bodyMode = V7.mode === 'body';
  const mdl = bodyMode ? BODY.model : CAM.model;
  const ready = mdl === 'ready';
  const live = $('camLive');
  if (live) {
    live.classList.toggle('on', on && ready);
    live.classList.toggle('warn', on && !ready);
    live.classList.toggle('err', !on && CAM.status !== 'off');
  }
  if (!on) txt('camLiveTxt', '꺼짐');
  else if (bodyMode) {
    txt('camLiveTxt', ready
      ? (BODY.at && performance.now() - BODY.at < 1600 ? '● 전신 추적 중' : '사람 찾는 중')
      : mdl === 'error' ? '영상만' : '준비 중');
  } else {
    txt('camLiveTxt', ready
      ? (CAM.faceAt && performance.now() - CAM.faceAt < Math.max(700, camFreshMs()) ? '● 얼굴 추적 중' : '얼굴 찾는 중')
      : mdl === 'error' ? '영상만' : '준비 중');
  }
  txt('camFps', on && (bodyMode ? BODY.fps : CAM.fps) ? (bodyMode ? BODY.fps : CAM.fps) + ' fps' : '');
  const btns = [$('btnCam'), $('btnCamTop')];
  for (const b of btns) {
    if (!b) continue;
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    b.classList.toggle('is-active', on);
  }
  const chips = $('camChips');
  if (chips) chips.hidden = !on;
  try { v7PaintMode(); } catch (e) { /* v7 로드 전 */ }
  const base = $('btnBaseline');
  if (base) base.classList.toggle('is-active', !!CAM.base);
  if (!on) posReset();
  camBasePaint();
}

function camBasePaint() {
  const bar = $('camBase');
  if (!bar) return;
  if (!CAM.base) { bar.hidden = true; return; }
  bar.hidden = false;
  const el = Math.min(2000, performance.now() - CAM.base.t0);
  const f = clamp(el / 2000, 0, 1);
  const fill = $('camBaseBar');
  if (fill) fill.style.width = (f * 100).toFixed(1) + '%';
  txt('camBaseTxt', '내 좋은 상태 2초 측정 중… ' + (f * 100).toFixed(0) + '%');
}

function camFpsTick(now) {
  if (!CAM.fpsT) CAM.fpsT = now;
  CAM.fpsN++;
  if (now - CAM.fpsT >= 1000) {
    CAM.fps = Math.round(CAM.fpsN * 1000 / (now - CAM.fpsT));
    CAM.fpsN = 0; CAM.fpsT = now;
    if (CAM.on) camPaint();
  }
}

function withTimeout(promise, ms, tag) {
  let timer = 0;
  return Promise.race([
    Promise.resolve(promise).then((v) => { clearTimeout(timer); return v; }),
    new Promise((_, rej) => {
      timer = setTimeout(() => {
        const e = new Error('__timeout_' + (tag || ''));
        e.name = 'TimeoutError';
        rej(e);
      }, ms);
    }),
  ]);
}

/* 이 기기에서 WebGL(2)을 쓸 수 있는지 — GPU delegate 시도 여부를 먼저 판단 */
function camGpuOk() {
  try {
    const c = document.createElement('canvas');
    return !!(c.getContext('webgl2') || c.getContext('webgl') || c.getContext('experimental-webgl'));
  } catch (e) { return false; }
}

/* 얼굴 모델을 못 불러온 이유를 짧고 명확하게 */
function camModelCause(e) {
  const msg = String((e && e.message) || e || '');
  const name = (e && e.name) || '';
  if (name === 'TimeoutError' || msg.indexOf('__timeout') === 0) return '응답이 없어 멈췄어요(시간 초과) · 네트워크를 확인해 주세요';
  if (/WebGL|GL_|gl context|context lost/i.test(msg) || !camGpuOk()) return '이 기기에서 WebGL을 쓰지 못해요';
  if (/fetch|network|Failed to load|Load failed|import/i.test(msg)) return '모델 파일을 내려받지 못했어요(네트워크 차단)';
  if (/wasm/i.test(msg)) return 'WASM 실행 파일을 불러오지 못했어요';
  return '모듈 로드 실패(' + (name || 'Error') + ')';
}

/* ---------- 1b. 얼굴 인식을 전용 Worker로 ----------
   MediaPipe FaceLandmarker를 cam-worker.js 안에서 초기화·추론한다.
   메인 스레드는 영상 한 장(ImageBitmap)만 넘기고 좌표만 돌려받는다.
   → 모델을 만드는 동안에도, 추론 중에도 UI 클릭·스크롤·오디오 분석이 멈추지 않는다. */
function camWorkerKill() {
  const w = CAM.worker;
  CAM.worker = null;
  CAM.workerOk = false;
  CAM.wbusy = false;
  if (w) { try { w.terminate(); } catch (e) { /* ignore */ } }
}

function camWorkerStart() {
  return new Promise((resolve) => {
    if (CAM.workerOk) { resolve(true); return; }
    if (CAM.worker || CAM.wOff || CAM.wDown) { resolve(false); return; }
    if (/[?&]camworker=0/.test(location.search || '')) { CAM.wErr = 'worker=0'; resolve(false); return; }
    if (typeof Worker !== 'function') { CAM.wOff = true; CAM.wErr = 'Worker 없음'; resolve(false); return; }
    let w = null;
    try {
      /* 클래식 워커 + 동적 import() — MediaPipe 번들이 내부에서 importScripts 로
         WASM 로더를 불러오기 때문에 module 워커에서는 그 부분이 막힌다. */
      w = new Worker(CAM_WORKER_URL);
    } catch (e) {
      CAM.wOff = true;
      CAM.wErr = 'worker 생성 실패: ' + ((e && e.message) || e);
      resolve(false);
      return;
    }
    CAM.worker = w;
    CAM.wErr = '';
    let done = false;
    const finish = (ok) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      resolve(ok);
    };
    const timer = setTimeout(() => {
      if (done) return;
      CAM.wErr = 'worker 초기화 응답 없음(45초)';
      camWorkerKill();
      finish(false);
    }, 45000);
    w.onerror = (e) => {
      CAM.wErr = 'worker 오류: ' + ((e && e.message) || (e && e.type) || 'load');
      if (!CAM.workerOk) { camWorkerKill(); finish(false); }
      else camWorkerDown('error');
    };
    w.onmessageerror = () => { CAM.wErr = 'worker 메시지 오류'; };
    w.onmessage = (ev) => {
      const d = (ev && ev.data) || {};
      if (d.type === 'ready') {
        CAM.workerOk = true;
        CAM.wDelegate = d.delegate || 'CPU';
        CAM.wInitMs = d.ms || 0;
        CAM.wGpuErr = d.gpuError || '';
        CAM.model = 'ready';
        CAM.modelErr = null;
        camNote('얼굴 인식 준비 완료 · 백그라운드에서 분석해요('
          + (CAM.wDelegate === 'CPU' ? 'CPU' : 'GPU') + ')'
          + (CAM.wGpuErr ? ' · GPU를 건너뛰었어요' : '')
          + ' · 정면을 바라보고 편하게 불러 주세요');
        camPaint();
        finish(true);
        return;
      }
      if (d.type === 'result') { camWorkerResult(d); return; }
      if (d.type === 'fail') {
        CAM.wErr = (d.name || 'Error') + ': ' + (d.message || '');
        if (!CAM.workerOk) { camWorkerKill(); CAM.model = 'none'; finish(false); }
        else camWorkerDown('fail');
      }
    };
    try {
      w.postMessage({
        type: 'init', module: MP_MODULE, wasm: MP_WASM, model: MP_MODEL,
        skipGpu: camIsWebView(), gpuMs: 3500,
        slowMs: (function () { try { const q = /[?&]wslow=(\d+)/.exec(location.search || ''); return q ? +q[1] : 0; } catch (e) { return 0; } })(),
      });
    } catch (e) {
      CAM.wErr = 'worker init 전송 실패: ' + ((e && e.message) || e);
      camWorkerKill();
      finish(false);
    }
  });
}

/* Worker가 준비된 뒤 멈추면(WebView가 Worker를 죽이는 등) 메인 스레드 경로로 내려온다 */
function camWorkerDown(why) {
  CAM.wErr = String(why || 'down');
  if (/[?&]camworker=0/.test(location.search || '')) return;
  camWorkerKill();
  CAM.wDown = true;
  CAM.model = 'none';
  camNote('백그라운드 얼굴 분석이 멈춰 이 기기에서 바로 분석하도록 바꿨어요 · 버튼은 그대로 쓸 수 있습니다');
  camPaint();
  camLoadModelMain().catch(() => {});
}

/* 메인 스레드 → Worker: 영상 한 장을 작은 ImageBitmap으로 떠서 넘긴다 */
function camBitmapFrom(v) {
  const vw = v.videoWidth || 640, vh = v.videoHeight || 480;
  const s = Math.min(1, 480 / Math.max(vw, vh));
  const w = Math.max(2, Math.round(vw * s)), h = Math.max(2, Math.round(vh * s));
  if (typeof OffscreenCanvas !== 'function') return null;
  let oc = CAM.wCanvas;
  if (!oc) oc = CAM.wCanvas = new OffscreenCanvas(w, h);
  if (oc.width !== w || oc.height !== h) { oc.width = w; oc.height = h; }
  const g = oc.getContext('2d', { alpha: false });
  if (!g) return null;
  g.drawImage(v, 0, 0, w, h);
  return oc.transferToImageBitmap();
}

function camWorkerFrame(v, now) {
  if (!CAM.worker) { camWorkerDown('gone'); return; }
  if (CAM.wbusy) {
    /* 한 장 추론이 끝나기 전에는 새 프레임을 쌓지 않고 건너뛴다 */
    CAM.wSkipped++;
    if (CAM.wAt && now - CAM.wAt > 5000) { camWorkerDown('stall'); return; }
    camLoopNext(90);
    return;
  }
  let bmp = null;
  try { bmp = camBitmapFrom(v); } catch (e) { bmp = null; }
  if (!bmp) {
    /* OffscreenCanvas가 없는 WebView: createImageBitmap(비동기)로 한 장 */
    if (typeof createImageBitmap === 'function') {
      CAM.wbusy = true;
      CAM.wAt = now;
      createImageBitmap(v).then((b) => {
        if (!CAM.worker || !CAM.workerOk) { try { b.close(); } catch (e) { /* ignore */ } CAM.wbusy = false; return; }
        CAM.wSent++;
        try { CAM.worker.postMessage({ type: 'frame', bitmap: b, ts: Math.round(performance.now()), w: v.videoWidth || 0, h: v.videoHeight || 0 }, [b]); }
        catch (e) { CAM.wbusy = false; try { b.close(); } catch (err) { /* ignore */ } CAM.wFail++; }
      }).catch(() => { CAM.wbusy = false; CAM.wFail++; });
      camLoopNext(90);
      return;
    }
    camWorkerDown('bitmap');
    return;
  }
  CAM.wbusy = true;
  CAM.wAt = now;
  CAM.wSent++;
  try {
    CAM.worker.postMessage({ type: 'frame', bitmap: bmp, ts: Math.round(now), w: v.videoWidth || 0, h: v.videoHeight || 0 }, [bmp]);
  } catch (e) {
    CAM.wbusy = false;
    CAM.wFail++;
    try { bmp.close(); } catch (err) { /* ignore */ }
    if (CAM.wFail > 3) { camWorkerDown('post'); return; }
    camLoopNext(160);
    return;
  }
  camLoopNext(90);
}

function camWorkerResult(d) {
  CAM.wbusy = false;
  CAM.wResultAt = performance.now();
  if (!CAM.on) return;
  const now = performance.now();
  camFpsTick(now);
  if (!d.n || !d.lm) {
    CAM.wMiss++;
    camDetectMiss(now);
    camLoopNext(camGapAfter(d.took || 0));
    return;
  }
  CAM.wMiss = 0;
  if (d.pose) CAM.workerPose = d.pose;
  const lm = new Array(d.n);
  for (let i = 0; i < d.n; i++) lm[i] = { x: d.lm[i * 3], y: d.lm[i * 3 + 1], z: d.lm[i * 3 + 2] };
  camDetectApply(lm, now);
  camLoopNext(camGapAfter(d.took || 0));
}

async function camLoadModel() {
  if (CAM.model === 'loading' || CAM.model === 'ready') return CAM.model;
  CAM.model = 'loading';
  camPaint();
  /* 1순위: 전용 Web Worker — 모델 로딩·추론이 메인 스레드를 전혀 잡지 않는다 */
  if (await camWorkerStart()) return CAM.model;
  /* 2순위: Worker를 못 쓰는 브라우저/실패 → 기존 메인 스레드 경로 */
  if (CAM.model === 'loading') CAM.model = 'none';
  return camLoadModelMain();
}

async function camLoadModelMain() {
  if (CAM.model === 'loading' || CAM.model === 'ready') return CAM.model;
  CAM.model = 'loading';
  camPaint();
  const gpu = camGpuOk() && !camIsWebView();
  CAM.modelGpu = gpu;
  try {
    if (!window.__vtVision) {
      window.__vtVision = await withTimeout(import(/* webpackIgnore: true */ MP_MODULE), 15000, 'module');
    }
    const vision = window.__vtVision;
    const files = await withTimeout(vision.FilesetResolver.forVisionTasks(MP_WASM), 15000, 'wasm');
    const mk = (delegate) => ({
      baseOptions: { modelAssetPath: MP_MODEL, delegate },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    });
    let gpuErr = null;
    /* Android WebView에서 GPU delegate가 끝없이 기다리거나 프로세스를 죽이는 경우가 있어
       4초 안에 안 오면 버리고 CPU로 간다. 늦게 만들어진 모델은 바로 닫아 메모리를 돌려 준다. */
    if (gpu) {
      const gpuP = Promise.resolve().then(() => vision.FaceLandmarker.createFromOptions(files, mk('GPU')));
      gpuP.then((m) => { if (CAM.lm !== m) { try { m.close(); } catch (err) { /* ignore */ } } })
        .catch(() => { /* 실패는 아래 await에서 처리 */ });
      try {
        CAM.lm = await withTimeout(gpuP, 4000, 'gpu');
      } catch (e) {
        gpuErr = e;
        CAM.lm = null;
      }
    }
    if (!CAM.lm) CAM.lm = await withTimeout(vision.FaceLandmarker.createFromOptions(files, mk('CPU')), 25000, 'cpu');
    CAM.model = 'ready';
    CAM.modelErr = null;
    camNote('얼굴 인식 준비 완료'
      + (gpu ? '' : ' · 이 기기는 WebGL이 없어 CPU로 처리해요(조금 느릴 수 있어요)')
      + (gpuErr && CAM.lm ? ' · GPU 초기화가 4초를 넘겨 CPU로 바꿨어요(처리가 조금 느릴 수 있어요)' : '')
      + ' · 정면을 바라보고 편하게 불러 주세요');
  } catch (e) {
    CAM.model = 'error';
    CAM.modelErr = String((e && e.message) || e) + ' / ' + ((e && e.name) || 'Error');
    camNote('얼굴 인식 모듈을 불러오지 못했어요 · ' + camModelCause(e) + ' · 카메라 영상만 보여 드립니다', true);
  }
  camPaint();
  return CAM.model;
}

/* 카메라를 여는 제약 — 기기가 거절하면 아래 순서로 점점 단순하게 재시도한다.
   OverconstrainedError나 기기별 제약 오류만으로 바로 포기하지 않는다. */
const CAM_TRIES = [
  /* 480×360부터: 모바일에서 추론 면적이 절반이라 CPU 폴백이어도 한 프레임이 훨씬 빠르다 */
  { tag: '전면 480×360', video: { facingMode: 'user', width: { ideal: 480 }, height: { ideal: 360 }, frameRate: { ideal: 24, max: 30 } } },
  { tag: '전면 기본', video: { facingMode: 'user' } },
  { tag: '기본 카메라', video: true },
];

/* v7 — 전신 모드는 머리부터 발까지 담아야 하므로 세로 영상을 먼저 요청한다 */
const CAM_TRIES_BODY = [
  { tag: '전면 세로 360×480', video: { facingMode: 'user', width: { ideal: 360 }, height: { ideal: 480 }, aspectRatio: { ideal: 0.75 }, frameRate: { ideal: 24, max: 30 } } },
  { tag: '전면 세로 480×640', video: { facingMode: 'user', width: { ideal: 480 }, height: { ideal: 640 }, aspectRatio: { ideal: 0.75 } } },
  { tag: '전면 480×360', video: { facingMode: 'user', width: { ideal: 480 }, height: { ideal: 360 }, frameRate: { ideal: 24, max: 30 } } },
  { tag: '전면 기본', video: { facingMode: 'user' } },
  { tag: '기본 카메라', video: true },
];
function camTries() { return V7.mode === 'body' ? CAM_TRIES_BODY : CAM_TRIES; }

/* 권한 거부는 제약을 바꿔도 풀리지 않으므로 그 경우만 즉시 중단한다 */
function camPermBlocked(name) {
  return name === 'NotAllowedError' || name === 'SecurityError' || name === 'PermissionDeniedError';
}

async function camOpenStream() {
  const errs = [];
  const tries = camTries();
  for (let i = 0; i < tries.length; i++) {
    const t = tries[i];
    try {
      const stream = await Promise.race([
        navigator.mediaDevices.getUserMedia({ video: t.video, audio: false }),
        new Promise((_, rej) => setTimeout(() => {
          const e = new Error('__timeout');
          e.name = 'TimeoutError';
          rej(e);
        }, i === 0 ? 9000 : 7000)),
      ]);
      CAM.attempts = (CAM.attempts || []);
      CAM.attempts.push({ step: i, tag: t.tag, ok: true });
      return { stream, step: i, tag: t.tag };
    } catch (err) {
      const name = (err && err.name) || 'Error';
      CAM.attempts = (CAM.attempts || []);
      CAM.attempts.push({ step: i, tag: t.tag, ok: false, err: name });
      errs.push(name);
      if (camPermBlocked(name)) throw err;
      /* 마지막 시도까지 실패하면 마지막 원인을 올린다 */
      if (i === tries.length - 1) {
        const e = new Error(name + ': ' + errs.join(', '));
        e.name = name;
        throw e;
      }
    }
  }
  const e = new Error('카메라를 열지 못했어요');
  e.name = 'AllFailed';
  throw e;
}

function camFailText(name) {
  if (camPermBlocked(name)) {
    if (window.AndroidShell && window.AndroidShell.openAppSettings) {
      return '카메라 권한이 꺼져 있어요 · 아래 [앱 설정에서 권한 켜기]를 누르거나 설정 > 앱 > 성대·발성 랩 > 권한 > 카메라를 허용해 주세요 (' + name + ')';
    }
    return '카메라 권한이 꺼져 있어요 · 주소창의 카메라 아이콘(또는 설정 > 사이트 설정 > 카메라)에서 허용한 뒤 다시 눌러 주세요 (' + name + ')';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return '카메라를 찾지 못했어요 · 이 기기에 카메라가 있는지 확인해 주세요 (' + name + ')';
  if (name === 'NotReadableError' || name === 'TrackStartError') return '카메라가 다른 앱에서 쓰이고 있어요 · 그 앱을 닫고 다시 눌러 주세요 (' + name + ')';
  if (name === 'OverconstrainedError') return '카메라 설정이 이 기기와 맞지 않아요 · 가장 단순한 설정으로도 열리지 않았습니다 (' + name + ')';
  if (name === 'TimeoutError') return '카메라가 9초 안에 응답하지 않았어요 · 잠시 뒤 다시 눌러 주세요 (' + name + ')';
  return '카메라를 열지 못했어요 · 잠시 뒤 다시 시도해 주세요 (' + name + ')';
}

/* 카메라 자리에서 바로 누를 수 있는 복구 버튼 */
function camFixButton(kind) {
  const b = $('btnCamFix');
  if (!b) return;
  if (!kind) { b.hidden = true; b.onclick = null; return; }
  b.hidden = false;
  if (kind === 'settings') {
    b.textContent = '📱 앱 설정에서 권한 켜기';
    b.onclick = (e) => {
      e.preventDefault();
      const s = window.AndroidShell;
      if (s && typeof s.openAppSettings === 'function') s.openAppSettings();
      else if (s && typeof s.requestPermissions === 'function') s.requestPermissions();
    };
  } else if (kind === 'permission') {
    b.textContent = window.AndroidShell ? '🔓 카메라 권한 요청' : '🔓 카메라 권한 다시 요청';
    b.onclick = (e) => {
      e.preventDefault();
      const s = window.AndroidShell;
      if (s && typeof s.requestPermissions === 'function') s.requestPermissions();
      setTimeout(() => { if (!CAM.on) camStart(); }, 1600);
    };
  } else {
    b.textContent = '🔄 카메라 다시 시도';
    b.onclick = (e) => { e.preventDefault(); camStart(); };
  }
}

async function camStart() {
  if (CAM.on || CAM.status === 'starting') return;
  const md = navigator.mediaDevices;
  if (!md || typeof md.getUserMedia !== 'function') {
    CAM.status = inEmbeddedFrame() ? 'blocked' : 'unsupported';
    camNote(inEmbeddedFrame()
      ? '미니앱 안에서는 카메라가 제한돼요 · 아래 [웹에서 카메라·마이크 열기]로 열면 바로 쓸 수 있습니다'
      : '이 브라우저에서는 카메라를 열 수 없습니다', true);
    camFixButton(null);
    camPaint();
    return;
  }
  CAM.status = 'starting';
  camNote('카메라를 여는 중…');
  camFixButton(null);
  CAM.attempts = [];
  camPaint();
  let opened = null;
  try {
    opened = await camOpenStream();
  } catch (err) {
    const name = (err && err.name) || 'Error';
    if (inEmbeddedFrame() || camPermBlocked(name)) CAM.status = inEmbeddedFrame() ? 'blocked' : 'denied';
    else if (name === 'NotFoundError' || name === 'DevicesNotFoundError' || name === 'NotReadableError') CAM.status = 'notfound';
    else CAM.status = 'fail';
    camNote(camFailText(name), true);
    if (camPermBlocked(name)) {
      const permanent = !!(window.AndroidShell && window.AndroidShell.cameraPermanentlyDenied
        && window.AndroidShell.cameraPermanentlyDenied());
      camFixButton(permanent ? 'settings' : 'permission');
    } else {
      camFixButton('retry');
    }
    camPaint();
    return;
  }
  const stream = opened.stream;
  CAM.stream = stream;
  CAM.constraintTag = opened.tag;
  CAM.trackErr = null;
  try {
    stream.getVideoTracks().forEach((t) => { t.onended = () => { if (CAM.stream === stream) camStop(); }; });
  } catch (e) { /* ignore */ }
  const v = $('camVideo');
  if (!v) return;
  try { v.srcObject = stream; await v.play(); } catch (e) { /* 자동재생은 mute라 막히지 않는다 */ }
  CAM.on = true;
  CAM.status = 'live';
  CAM.sm = null; CAM.raw = null; CAM.lastLm = null; CAM.lmSm = null;
  CAM.neutral = []; CAM.frames = 0; CAM.bad = 0; CAM.faceAt = 0;
  CAM.fpsN = 0; CAM.fpsT = 0;
  CAM.ref = CAM.baseline || null;
  CAM.refKind = CAM.baseline ? 'saved' : 'none';
  for (const k of ['cheek', 'mouth', 'pitch']) { CAM.flag[k] = false; CAM.flagAt[k] = 0; }
  CAM.delta = null;
  camFixButton(null);
  camPaint();
  const base = CAM.baseline ? '내 기준점과 비교 중 · 카메라 거리와 상관없이 같은 비율로 잽니다' : '2초 기준점을 저장하면 내 몸에 맞춰 비교합니다';
  camNote(opened.step === 0 ? base : base + ' · 이 기기는 ' + opened.tag + ' 설정으로 열었어요');
  /* 추론 루프 — rAF 연속 호출 대신 '한 번 추론 → 양보 → 다시 추론'으로 끊어
     그 사이에 터치·클릭·오디오 분석·화면 그리기가 반드시 돈다 */
  CAM.took = 0; CAM.gap = 0; CAM.iters = 0;
  CAM.slow = false; CAM.slowRun = 0; CAM.fastRun = 0;
  clearTimeout(CAM.loopT);
  camLoopNext(0);
  /* 오버레이 그리기는 추론과 분리 — 초당 12장이면 점·점선·게이지가 충분히 살아 움직인다 */
  clearInterval(CAM.drawTimer);
  CAM.drawTimer = setInterval(() => {
    if (!CAM.on || document.hidden) return;
    const t = performance.now();
    if (t - (CAM.drawAt || 0) < 70) return;
    CAM.drawAt = t;
    try { camDraw(); } catch (e) { /* ignore */ }
  }, 80);
  if (V7.mode === 'body') poseLoad();
  else camLoadModel();
}

function camStop() {
  if (CAM.raf) { cancelAnimationFrame(CAM.raf); CAM.raf = 0; }
  clearTimeout(CAM.loopT); CAM.loopT = 0;
  clearInterval(CAM.drawTimer); CAM.drawTimer = 0;
  if (CAM.stream) {
    try { CAM.stream.getTracks().forEach((t) => { t.onended = null; t.stop(); }); } catch (e) { /* ignore */ }
    CAM.stream = null;
  }
  const v = $('camVideo');
  if (v) { try { v.srcObject = null; } catch (e) { /* ignore */ } }
  CAM.on = false;
  CAM.status = 'off';
  CAM.wbusy = false;
  CAM.wMiss = 0; CAM.wSkipped = 0; CAM.wFail = 0;
  CAM.sm = null; CAM.raw = null; CAM.lastLm = null; CAM.lmSm = null; CAM.delta = null;
  CAM.base = null;
  BODY.base = null; BODY.res = null; BODY.lm = null; BODY.lmSm = null; BODY.sm = null;
  BODY.at = 0; BODY.hist = [];
  posReset();
  if (HAND.on) handStop();
  for (const k of ['cheek', 'mouth', 'pitch']) { CAM.flag[k] = false; CAM.flagAt[k] = 0; }
  if (CAM.ref && CAM.refKind === 'session') { CAM.ref = null; CAM.refKind = 'none'; }
  camNote('');
  camPaint();
}

function camToggle() {
  if (CAM.on) camStop(); else camStart();
}

/* 다음 추론 예약 — setTimeout으로 끊어 그 사이 메인 스레드가 숨 쉬게 한다.
   rAF 연속 호출은 추론이 100~300ms 걸리는 기기에서 다음 프레임이 곧바로 이어져
   메인 스레드를 100% 점유했고, 터치·클릭·오디오 분석이 같이 멈췄다. */
function camLoopNext(ms) {
  clearTimeout(CAM.loopT);
  CAM.loopT = setTimeout(() => { CAM.loopT = 0; camLoop(performance.now()); }, Math.max(0, Math.round(ms || 0)));
}

function camLoop(now) {
  if (!CAM.on) return;
  const v = $('camVideo');
  if (!v || v.readyState < 2) { camLoopNext(120); return; }
  if (CAM.paused) { camLoopNext(200); return; }
  /* v7 — 전신 모드: 포즈 Worker(또는 메인 스레드 포즈 모델)로 프레임을 넘긴다 */
  if (V7.mode === 'body') {
    if (BODY.workerOk) { poseWorkerFrame(v, now); return; }
    if (BODY.mainModel) { poseMainTick(v, now); return; }
    camLoopNext(220);
    return;
  }
  /* Worker가 준비되면 메인 스레드는 프레임을 넘기는 일만 한다 */
  if (CAM.workerOk) { camWorkerFrame(v, now); return; }
  if (!CAM.lm) { camLoopNext(180); return; }
  const t0 = performance.now();
  camFpsTick(t0);
  camDetect(t0);
  camLoopNext(camGapAfter(performance.now() - t0));
}

/* 추론 한 번에 걸린 시간으로 다음 간격을 정한다(90~260ms) — 두 경로(Worker/메인)가 같이 쓴다 */
function camGapAfter(took) {
  CAM.took = took;
  CAM.iters = (CAM.iters || 0) + 1;
  /* 저사양·CPU 폴백: 한 추론이 450ms를 넘는 기기가 2회 연속이면 간격을 350ms로 늘린다 */
  if (took >= 450) { CAM.slowRun = (CAM.slowRun || 0) + 1; CAM.fastRun = 0; }
  else if (took < 200) { CAM.fastRun = (CAM.fastRun || 0) + 1; CAM.slowRun = 0; }
  else { CAM.slowRun = 0; CAM.fastRun = 0; }
  if (!CAM.slow && CAM.slowRun >= 2) {
    CAM.slow = true;
    camNote('이 기기는 얼굴 분석이 느려 추론 간격을 350ms로 늘렸어요 · 버튼·소리 분석은 그대로 움직입니다');
    camPaint();
  } else if (CAM.slow && CAM.fastRun >= 6) {
    CAM.slow = false;
    camNote('얼굴 분석이 예전처럼 빨라져 추론 간격을 되돌렸어요');
    camPaint();
  }
  const gap = CAM.slow ? 350 : Math.max(90, Math.min(260, took * 1.5));
  CAM.gap = Math.round(gap);
  return gap;
}

function camDetect(now) {
  if (!CAM.lm) return;
  const v = $('camVideo');
  if (!v) return;
  let res = null;
  try {
    res = CAM.lm.detectForVideo(v, now);
  } catch (e) {
    if (!CAM.detectErr) CAM.detectErr = String((e && e.message) || e);
    return;
  }
  const lms = res && res.faceLandmarks && res.faceLandmarks[0];
  if (!lms || lms.length < 468) { camDetectMiss(now); return; }
  camDetectApply(lms, now, v.videoWidth || 640, v.videoHeight || 480);
}

/* 1.4초 넘게 유효한 얼굴 프레임이 없을 때만 '얼굴 없음'으로 본다 */
function camDetectMiss(now) {
  if (CAM.faceAt && now - CAM.faceAt > 1400) { CAM.faceAt = 0; camPaint(); }
}

/* 랜드마크 배열(정규화 좌표) → 지표 계산·스무딩·기준 비교 (Worker/메인 공통) */
function camDetectApply(lms, now, vw0, vh0) {
  const v = $('camVideo');
  const vw = vw0 || (v && v.videoWidth) || 640, vh = vh0 || (v && v.videoHeight) || 480;
  const m = FM.compute(lms, vw, vh);
  CAM.frames++;
  if (!m.valid) {
    CAM.bad++;
    CAM.lastLm = lms;   /* 오버레이는 그리되 값은 갱신하지 않는다 */
    return;
  }
  /* v5 이상치 프레임: 직전 5프레임 중앙값에서 크게 벗어난 한 장은 버린다.
     (고개를 살짝 움직이거나 랜드마크가 잠깐 튀어도 입 벌림·광대 값이 흔들리지 않게) */
  if (CAM.hist5.length >= 5) {
    const medR = FM.median(CAM.hist5.map((s) => s.mouthRatio));
    const medL = FM.median(CAM.hist5.map((s) => s.lift));
    const medM = FM.median(CAM.hist5.map((s) => s.mouthWn));
    if (Math.abs(m.mouthRatio - medR) > Math.max(0.10, medR * 0.30) ||
        Math.abs(m.lift - medL) > 0.13 ||
        Math.abs(m.mouthWn - medM) > 0.14) {
      CAM.outliers++;
      CAM.lastLm = lms;
      return;
    }
  }
  /* 스무딩: 자세가 움직이는 동안은 τ를 늘려 더 부드럽게, 멈춰 있으면 즉각 반응 */
  const dt = CAM.smAt ? Math.min(0.4, (now - CAM.smAt) / 1000) : 0.066;
  const motion = CAM.sm
    ? Math.abs(m.pitch - CAM.sm.pitch) + Math.abs(m.yaw - CAM.sm.yaw) + Math.abs(m.roll - CAM.sm.roll)
    : 0;
  const a = FM.alpha(dt, motion > 3.5 ? 0.34 : 0.19);
  if (CAM.lastOkAt) {
    const gap = now - CAM.lastOkAt;
    if (gap > 0 && gap < 6000) CAM.dt = CAM.dt ? CAM.dt * 0.75 + gap * 0.25 : gap;
  }
  CAM.lastOkAt = now;
  CAM.raw = m;
  CAM.sm = FM.ema(CAM.sm, m, CAM.sm ? a : 1);
  CAM.smAt = now;
  const hadFace = !!CAM.faceAt;
  CAM.faceAt = now;
  CAM.lastLm = lms;
  CAM.lmSm = camSmoothLm(lms, now);   /* v6.2 — 랜드마크 지터 제거 */
  if (!hadFace) camPaint();           /* 배지는 얼굴이 잡히는 즉시 ● 얼굴 추적 중 */
  CAM.hist5.push({ ...CAM.sm });
  if (CAM.hist5.length > 7) CAM.hist5.shift();
  camAfterMetrics(now);
}

/* 스무딩된 값 → 기준 비교·기준점 수집 (detect/inject 공통) */
function camAfterMetrics(now) {
  /* 기준: 저장된 기준점 > 시작 1.2초 자동 기준 */
  if (!CAM.ref) {
    /* 기준이 없으면 비교 자체가 없으므로 이탈 표시도 지운다 */
    for (const k of ['cheek', 'mouth', 'pitch']) { CAM.flag[k] = false; CAM.flagAt[k] = 0; }
    CAM.neutral.push({ ...CAM.sm });
    /* 약 1.2초 분량(최소 6장) — 감지가 느린 기기에서도 시작 기준을 잡는다 */
    const need = clamp(Math.round(1200 / Math.max(50, CAM.dt || 70)), 6, 30);
    if (CAM.neutral.length >= need) {
      const pick = (k) => FM.median(CAM.neutral.map((s) => s[k]));
      CAM.ref = {
        m: { mouthW: pick('mouthW'), mouthV: pick('mouthV'), mouthRatio: pick('mouthRatio'), mouthWn: pick('mouthWn'),
          cheekDrop: pick('cheekDrop'), cornerDrop: pick('cornerDrop'), lift: pick('lift'), pitch: pick('pitch') },
        tol: { ...FM.DEF_TOL }, tension: null, kind: 'session', n: CAM.neutral.length, at: Date.now(),
      };
      CAM.refKind = 'session';
      camPaint();
    }
  }
  const ref = CAM.ref;
  if (ref && ref.m) {
    const cmp = FM.compare(CAM.sm, ref.m, ref.tol);
    const ten = S.ev && S.ev.tension ? S.ev.tension.score : null;
    if (cmp) {
      cmp.tension = ten;
      cmp.tensionDelta = (ten != null && ref.tension != null) ? ten - ref.tension : null;
      CAM.delta = cmp;
      camFlags(cmp, now);
    }
  }

  /* 2초 기준점 수집 */
  if (CAM.base) {
    CAM.base.s.push({ ...CAM.sm });
    if (alertVoiceNow() || (S.ev && S.ev.f0 > 0)) {
      const t = S.ev && S.ev.tension ? S.ev.tension.score : null;
      if (t != null) CAM.base.ten.push(t);
      CAM.base.voiced++;
    }
    if (now - CAM.base.t0 >= 2000) camFinishBaseline();
    else camBasePaint();
  }

  /* v5.5 — 얼굴 분석 + (대칭·목·프레이밍·입안/혀) 추정치 갱신 */
  try { camPlusAfter(now); } catch (e55) { /* ignore */ }

  /* v6.2 — 포지션 일치도·색깔 유인, 자체 학습 자동 후보 */
  try { posCompute(now); posPaint(false); } catch (ep) { /* ignore */ }
  /* v7.0 — 얼굴 3시각 + 소리 2음향 밴드 */
  try { v7FaceAfter(now); v7Paint(false); } catch (ev7) { /* ignore */ }
  try { slAutoTry(now); } catch (es) { /* ignore */ }

  /* fps/상태 표시는 1초마다 */
  if (now - (CAM.paintAt || 0) > 1000) { CAM.paintAt = now; camPaint(); }
}

function camFlags(cmp, now) {
  const t = cmp.tol || FM.DEF_TOL;
  const set = (k, on, off) => {
    if (!CAM.flag[k] && on) { CAM.flag[k] = true; CAM.flagAt[k] = now; }
    else if (CAM.flag[k] && off) { CAM.flag[k] = false; CAM.flagAt[k] = 0; }
  };
  set('cheek', cmp.liftPct <= -t.lift, cmp.liftPct > -t.lift * 0.55);
  /* v7 — 믹스(벨팅·마크툽)는 '옆으로 퍼짐'이 문제다. 세로 비율이 줄어든 것은
     고음에서 오히려 바람직할 수 있으므로 가로 퍼짐만 플래그로 잡는다. */
  const mix = S.style === 'belting' || S.style === 'marktube';
  if (mix) set('mouth', cmp.mouthPct >= t.mouth, cmp.mouthPct < t.mouth * 0.5);
  else set('mouth', cmp.ratioPct <= -t.ratio && cmp.mouthPct >= t.mouth, cmp.ratioPct > -t.ratio * 0.55);
  set('pitch', cmp.pitchDelta >= t.pitch, cmp.pitchDelta < t.pitch * 0.5);
}

/* 기기 성능에 맞춘 '최근 프레임' 기준 — 감지가 느린 기기에서도 값이 사라지지 않게 */
function camFreshMs() {
  return clamp(2.6 * (CAM.dt || 80), 700, 4200);
}

/* 카메라 조언 — 알림창 후보로 쓰인다. 0.42초 이상 유지된 것만 */
function camAdvice() {
  if (!CAM.on || !CAM.delta || !CAM.sm) return null;
  const now = performance.now();
  if (!CAM.faceAt || now - CAM.faceAt > camFreshMs()) return null;
  const held = (k) => CAM.flag[k] && now - CAM.flagAt[k] >= 420;
  const d = CAM.delta;
  if (held('pitch')) {
    return {
      key: 'cam-pitch', level: d.pitchDelta >= 13 ? 'hot' : 'caution', badge: '고개·턱',
      advice: '고개가 +' + Math.round(d.pitchDelta) + '° 들렸어요 → 턱을 살짝 당겨 정수리로 세우고, 갈비를 연 채 횡격막으로 받치며 광대(윗볼)를 열어 넘기세요',
    };
  }
  if (held('mouth')) {
    const t = camMouthTarget();
    const ratioTxt = '세로/가로 ' + (CAM.sm ? CAM.sm.mouthRatio.toFixed(2) : '—') + ' / 권장 ' + t.toFixed(2);
    if (S.style === 'marktube') {
      return {
        key: 'cam-mouth', level: 'caution', badge: '입 모양',
        advice: '입이 가로로 퍼졌어요 (가로 +' + Math.round(d.mouthPct) + '%, ' + ratioTxt + ') → 고음에서 더 열지 말고 앞쪽으로 살짝 물며 광대 위로 띄우세요',
      };
    }
    if (S.style === 'belting') {
      return {
        key: 'cam-mouth', level: 'caution', badge: '입 모양',
        advice: '입이 가로로 퍼졌어요 (가로 +' + Math.round(d.mouthPct) + '%, ' + ratioTxt + ') → 입꼬리를 옆으로 찢지 말고 모음을 살짝 모아 링을 앞에 세우세요',
      };
    }
    return {
      key: 'cam-mouth', level: 'caution', badge: '입 모양',
      advice: '입이 가로로 퍼졌어요 (가로 +' + Math.round(d.mouthPct) + '%, ' + ratioTxt + ') → 점선 목표선까지 세로 공간을 조금 더 열어 보세요',
    };
  }
  if (held('cheek')) {
    return {
      key: 'cam-cheek', level: 'caution', badge: '광대',
      advice: '광대 쪽이 ' + Math.abs(Math.round(d.liftPct)) + '% 내려와 있어요 → 웃듯이 윗볼을 살짝 들어 보세요',
    };
  }
  return null;
}

function camFlagList() {
  const out = [];
  if (!CAM.delta) return out;
  if (CAM.flag.pitch) out.push('고개↑');
  if (CAM.flag.mouth) out.push('입넓음');
  if (CAM.flag.cheek) out.push('광대↓');
  return out;
}

/* ---------- 2. 기준점 저장 ---------- */
function baseToggle() {
  if (V7.mode === 'body') { bodyStartBase(); return; }
  if (CAM.base) {
    CAM.base = null;
    camBasePaint();
    camNote('기준점 측정을 취소했습니다');
    return;
  }
  if (!CAM.on) { camNote('카메라를 먼저 켜 주세요', true); return; }
  if (CAM.model !== 'ready') { camNote('얼굴 인식 모듈을 준비 중이에요 · 조금 뒤 다시 눌러 주세요', true); return; }
  if (!S.live.active) { camNote('🎤 실시간 분석을 켜고 편한 [아]로 2초 불러 주세요', true); return; }
  CAM.base = { t0: performance.now(), s: [], ten: [], voiced: 0 };
  camBasePaint();
  camNote('편한 중음 [아]를 2초간 이어서 불러 주세요');
}

function camFinishBaseline() {
  const b = CAM.base;
  CAM.base = null;
  camBasePaint();
  if (!b) return;
  if (b.s.length < 15) {
    camNote('유효 프레임이 부족해요 (' + b.s.length + '장) · 얼굴을 정면에 두고 다시 시도해 주세요', true);
    return;
  }
  if (b.voiced < 8) {
    camNote('소리가 거의 안 잡혔어요 (' + b.voiced + '프레임) · 마이크를 켜고 [아]로 다시 불러 주세요', true);
    return;
  }
  const bl = FM.baselineOf(b.s, b.ten, { voice: S.voice, style: S.style });
  if (!bl) { camNote('기준점을 계산하지 못했어요 · 다시 시도해 주세요', true); return; }
  CAM.baseline = bl;
  CAM.ref = bl;
  CAM.refKind = 'saved';
  camSaveBaseline(bl);
  const d = new Date(bl.at);
  const p2 = (n) => (n < 10 ? '0' : '') + n;
  camNote('내 기준점 저장 · ' + p2(d.getHours()) + ':' + p2(d.getMinutes()) + ' · ' + bl.n + '프레임 · 이후 이 기준과 비교합니다');
  txt('mxBaseBadge', '기준점 ' + p2(d.getHours()) + ':' + p2(d.getMinutes()));
  camPaint();
}

/* 영상이 실제로 그려지는 사각형 — object-fit: contain/cover 를 계산해
   세로 영상의 좌우(또는 위아래) 레터박스까지 정확히 맞춘다. */
function camObjectFit(v) {
  try {
    const f = getComputedStyle(v).objectFit;
    if (f === 'cover' || f === 'fill' || f === 'none' || f === 'scale-down') return f;
  } catch (e) { /* ignore */ }
  return 'contain';
}

function camVideoRect(v, cv, sz) {
  const vw = v.videoWidth || 640, vh = v.videoHeight || 480;
  let bw = sz.w, bh = sz.h, bx = 0, by = 0;
  try {
    const vr = v.getBoundingClientRect();
    const cr = cv.getBoundingClientRect();
    if (vr.width > 1 && vr.height > 1) {
      bw = vr.width; bh = vr.height;
      bx = vr.left - cr.left; by = vr.top - cr.top;
    }
  } catch (e) { /* ignore */ }
  const fit = camObjectFit(v);
  let dw, dh;
  if (fit === 'fill') { dw = bw; dh = bh; }
  else {
    const sc = fit === 'cover' ? Math.max(bw / vw, bh / vh) : Math.min(bw / vw, bh / vh);
    dw = vw * sc; dh = vh * sc;
  }
  /* object-position 기본값(가운데) — 영상은 이 사각형 안에 그려진다 */
  return { ox: bx + (bw - dw) / 2, oy: by + (bh - dh) / 2, dw, dh, vw, vh, fit };
}

/* ---------- 3. 오버레이 그리기 ---------- */
function camDraw() {
  const cv = $('camOverlay');
  if (!cv) return;
  if (!CAM.ro && typeof ResizeObserver === 'function') {
    CAM.ro = new ResizeObserver(() => { CAM.cvSize = null; CAM.cvDirty = true; });
    try { CAM.ro.observe(cv); } catch (e) { /* ignore */ }
  }
  if (!CAM.cvSize || CAM.cvDirty) { CAM.cvSize = fitCanvas(cv); CAM.cvDirty = false; }
  const sz = CAM.cvSize;
  const g = cv.getContext('2d');
  if (!g) return;
  g.clearRect(0, 0, sz.w, sz.h);
  const v = $('camVideo');
  if (!CAM.on || !v || v.readyState < 2) { CAM.rect = null; return; }
  const r = camVideoRect(v, cv, sz);
  CAM.rect = r;
  /* 세로 영상이면 무대도 세로로 — 좌표 계산은 그대로 contain 사각형을 따른다 */
  const stage = cv.parentElement;
  if (stage && stage.classList) {
    const portrait = r.vh > r.vw * 1.02;
    if (stage.classList.contains('is-portrait') !== portrait) stage.classList.toggle('is-portrait', portrait);
    /* v7 — 전신 모드는 영상 비율에 맞춰 무대를 세우거나 눕힌다(검은 여백 최소) */
    if (V7.mode === 'body' && r.vw > 0 && r.vh > 0) {
      const arTxt = r.vw + ' / ' + r.vh;
      if (stage.style.aspectRatio !== arTxt) stage.style.aspectRatio = arTxt;
    } else if (stage.style.aspectRatio) {
      stage.style.aspectRatio = '';
    }
  }
  if (V7.mode === 'body') {
    try { bodyDraw(g, r, sz); } catch (eB) { /* ignore */ }
    return;
  }
  if (!CAM.lastLm) return;
  paintFace(g, (p) => ({ x: r.ox + (CAM.mirror ? 1 - p.x : p.x) * r.dw, y: r.oy + p.y * r.dh }), CAM.lmSm || CAM.lastLm, {
    flags: CAM.flag, delta: CAM.delta, w: sz.w, h: sz.h, clip: r,
    ratio: CAM.sm && CAM.sm.mouthRatio > 0 ? CAM.sm.mouthRatio : null,
    target: camMouthTarget(),
  });
  /* v5.5 — 대칭·목 ROI·프레이밍·입안/혀·고스트 오버레이 */
  try { camPlusDraw(g, r, sz); } catch (e55) { /* ignore */ }
  /* v6.2 — 손 21관절 스켈레톤 */
  try { handDraw(g, (p) => ({ x: r.ox + (CAM.mirror ? 1 - p.x : p.x) * r.dw, y: r.oy + p.y * r.dh })); } catch (eh) { /* ignore */ }
}

/* 권장 입 벌림(세로/가로 비율) — 지금 모음의 개구도(jaw)와 발성 스타일에서 뽑는다 */
function camMouthTarget() {
  let key = S.mode === 'sim' ? S.sim.vowel : 'a';
  try {
    const sym = alertVowelSym();
    if (sym) {
      for (const k in VOWELS) { if (VOWELS[k].sym === sym) { key = k; break; } }
    }
  } catch (e) { /* ignore */ }
  const jaw = (VOWELS[key] || VOWELS.a).jaw;
  /* v7 — 표준별 목표: 성악은 세로를 넓게, 벨팅은 비슷하게, 마크툽 믹스는
     고음에서도 입을 더 벌리지 않도록 중간~좁게 잡는다. */
  if (S.style === 'marktube') return clamp(0.09 + 0.33 * jaw, 0.14, 0.50);
  if (S.style === 'belting') return clamp(0.10 + 0.42 * jaw + 0.04, 0.16, 0.72);
  return clamp(0.10 + 0.42 * jaw + 0.02, 0.16, 0.72);
}

/* 랜드마크 오버레이 — 영상과 녹화 합성에서 같이 쓴다.
   점(dot)·점선(dashed) 위주로 그려 무엇을 추적·분석 중인지 한눈에 보이게 한다. */
function paintFace(g, map, lm, o) {
  if (!lm || lm.length < 468) return;
  const flags = (o && o.flags) || {};
  const W = (o && o.w) || 0, H = (o && o.h) || 0;
  /* 화면상 눈 사이 거리를 기준 척도로 — 어떤 화면 크기에서도 같은 굵기로 보인다.
     v6.2 — 고해상도·큰 캔버스에서 u가 커져 점·링이 입과 광대를 덮지 않도록 상한을 낮춘다
     (선 1~1.5px · 점 반지름 1.5~2.5px의 정밀 마이크로 점·선). */
  const eyeL = map(lm[FM.LM.eyeOuterL]), eyeR = map(lm[FM.LM.eyeOuterR]);
  const u = clamp(Math.hypot(eyeR.x - eyeL.x, eyeR.y - eyeL.y) / 46, 0.7, 1.8);
  const px = (n) => n * u;
  const mouthHot = !!flags.mouth;
  const cheekHot = !!flags.cheek;
  const posC = posColor('soft');
  const ideal = POS.band === 'ideal';
  const lipCol = mouthHot && !ideal ? 'rgba(251,191,36,.95)' : posC;
  const innerCol = ideal ? 'rgba(147,197,253,.85)' : 'rgba(251,113,133,.8)';
  const cheekCol = cheekHot && !ideal ? 'rgba(251,191,36,.95)' : posC;
  const axisCol = ideal ? 'rgba(96,165,250,.9)' : flags.pitch ? 'rgba(251,191,36,.95)' : 'rgba(190,225,240,.62)';

  g.lineJoin = 'round';
  g.lineCap = 'round';

  /* ── 광대·윗볼: 눈 밑 기준 점선 + 포커스 링 + 리프팅 화살표 ── */
  const uL = map(lm[FM.LM.underEyeL]), uR = map(lm[FM.LM.underEyeR]);
  const cheekPts = [
    { c: map(lm[FM.LM.cheekL]), r: 2.3 }, { c: map(lm[FM.LM.cheekR]), r: 2.3 },
    { c: map(lm[FM.LM.cheekboneL]), r: 1.8 }, { c: map(lm[FM.LM.cheekboneR]), r: 1.8 },
  ];
  const minX = Math.min(cheekPts[0].c.x, cheekPts[1].c.x, cheekPts[2].c.x, cheekPts[3].c.x);
  const maxX = Math.max(cheekPts[0].c.x, cheekPts[1].c.x, cheekPts[2].c.x, cheekPts[3].c.x);
  const refY = (uL.y + uR.y) / 2;

  g.setLineDash([px(2.4), px(2.6)]);
  g.strokeStyle = 'rgba(160,200,220,.5)';
  g.lineWidth = px(0.8);
  g.beginPath(); g.moveTo(minX - px(5), refY); g.lineTo(maxX + px(5), refY); g.stroke();
  g.setLineDash([]);

  for (const p of cheekPts) {
    const c = p.c;
    g.setLineDash([px(1.8), px(1.8)]);
    g.strokeStyle = cheekCol;
    g.lineWidth = px(0.8);
    g.beginPath(); g.moveTo(c.x, c.y - px(1.2)); g.lineTo(c.x, refY + px(1.6)); g.stroke();
    g.setLineDash([]);
    const ah = px(2.4);
    g.beginPath();
    g.moveTo(c.x, refY);
    g.lineTo(c.x - ah, refY + ah * 1.3);
    g.lineTo(c.x + ah, refY + ah * 1.3);
    g.closePath();
    g.fillStyle = cheekCol; g.fill();
    g.beginPath(); g.arc(c.x, c.y, p.r * u, 0, TAU);
    g.strokeStyle = cheekCol; g.lineWidth = px(0.8); g.stroke();
    g.beginPath(); g.arc(c.x, c.y, px(0.75), 0, TAU);
    g.fillStyle = '#f8feff'; g.fill();
  }

  /* ── 입: 점선 윤곽 + 정밀 점(상·하순 중심·입꼬리) ── */
  g.setLineDash([px(2.2), px(2.0)]);
  for (const [a, b] of FM.EDGES) {
    const p = lm[a], q = lm[b];
    if (!p || !q) continue;
    const A = map(p), B = map(q);
    const isInner = FM.LIP_INNER.indexOf(a) >= 0 && FM.LIP_INNER.indexOf(b) >= 0;
    g.strokeStyle = isInner ? innerCol : lipCol;
    g.lineWidth = px(isInner ? 0.65 : 1.0);
    g.beginPath(); g.moveTo(A.x, A.y); g.lineTo(B.x, B.y); g.stroke();
  }
  g.setLineDash([]);

  const lipUp = map(lm[FM.LM.lipUp]), lipLow = map(lm[FM.LM.lipLow]);
  const cL = map(lm[FM.LM.cornerL]), cR = map(lm[FM.LM.cornerR]);
  const dot = (p, r, col) => {
    g.beginPath(); g.arc(p.x, p.y, px(r), 0, TAU);
    g.fillStyle = 'rgba(5,18,26,.9)'; g.fill();
    g.beginPath(); g.arc(p.x, p.y, px(r) * 0.6, 0, TAU);
    g.fillStyle = col; g.fill();
  };
  dot(cL, 1.7, lipCol); dot(cR, 1.7, lipCol);
  dot(lipUp, 1.9, lipCol); dot(lipLow, 1.9, lipCol);

  /* ── 목표 입 벌림: 점선 목표 타원 + 세로 열림 게이지 ── */
  const mw = Math.hypot(cR.x - cL.x, cR.y - cL.y);
  const cur = (o && isFinite(o.ratio) && o.ratio > 0)
    ? o.ratio
    : (Math.hypot(lipUp.x - lipLow.x, lipUp.y - lipLow.y) / Math.max(1, mw));
  const target = (o && isFinite(o.target) && o.target > 0) ? o.target : 0.5;
  const ok = cur >= target * 0.95;
  const guideCol = POS.band === 'ideal' ? 'rgba(56,189,248,.98)' : POS.band === 'near' ? 'rgba(52,211,153,.95)' : ok ? 'rgba(52,211,153,.95)' : 'rgba(251,146,60,.95)';
  const cx = (lipUp.x + lipLow.x) / 2, cy = (lipUp.y + lipLow.y) / 2;
  const rx = Math.max(px(4), mw / 2);
  const ry = Math.max(px(1.8), (target * mw) / 2);

  /* 이상적 구조에 들어가면 입 주변에 푸른 빛 고리 — 화면 상단 푸른점과 같은 신호 */
  if (POS.band === 'ideal') {
    g.save();
    g.beginPath();
    const pr = px(9) + Math.sin(performance.now() / 380) * px(1.4);
    g.arc(cx, cy, Math.max(rx, pr), 0, TAU);
    g.strokeStyle = 'rgba(56,189,248,.32)';
    g.lineWidth = px(1.4);
    g.stroke();
    g.restore();
  }

  g.setLineDash([px(2.6), px(2.4)]);
  g.lineWidth = px(1.0);
  g.strokeStyle = guideCol;
  /* 아주 오래된 WebView에는 ellipse 가 없을 수 있어 원을 늘려 그린다 */
  if (typeof g.ellipse === 'function') {
    g.beginPath(); g.ellipse(cx, cy, rx, ry, 0, 0, TAU); g.stroke();
  } else {
    g.save(); g.translate(cx, cy); g.scale(1, Math.max(0.05, ry / Math.max(1e-6, rx)));
    g.beginPath(); g.arc(0, 0, rx, 0, TAU); g.stroke(); g.restore();
  }
  g.setLineDash([]);
  /* 지금 벌어진 세로 길이 — 점선 타원(권장)에 닿는지 바로 보인다 */
  g.lineWidth = px(0.9);
  g.beginPath(); g.moveTo(cx, lipUp.y); g.lineTo(cx, lipLow.y); g.stroke();
  g.setLineDash([px(2.6), px(2.4)]);
  /* 목표 높이 눈금 — 입꼬리 바깥쪽에 짧게 */
  g.lineWidth = px(0.8);
  for (const s of [-1, 1]) {
    g.beginPath();
    g.moveTo(cx + s * (rx + px(1)), cy + s * 0 - ry);
    g.lineTo(cx + s * (rx + px(5)), cy - ry);
    g.moveTo(cx + s * (rx + px(1)), cy + ry);
    g.lineTo(cx + s * (rx + px(5)), cy + ry);
    g.stroke();
  }
  g.setLineDash([]);

  /* 세로 게이지 — 입 크기에 맞춰 작게, 광대 링을 비켜 세우고 화면 밖으로 넘치지 않게 */
  const fnt = clamp(Math.round(mw * 0.19), 7, 10);
  const gw = clamp(Math.round(fnt * 0.55), 4, 7);
  const gh = clamp(mw * 1.15, 26, 64);
  const labW = fnt * 4.2;
  const cheekEdge = Math.max(cheekPts[0].c.x, cheekPts[1].c.x) + px(2.3) + px(4);
  /* 세로 영상에서도 게이지·글자가 레터박스(검은 여백)로 넘치지 않게 — 실제 영상 사각형 안에 둔다 */
  const cb = (o && o.clip) || null;
  const edgeL = cb ? cb.ox : 0;
  const edgeR = cb ? cb.ox + cb.dw : (W || 0);
  const edgeT = cb ? cb.oy : 0;
  const edgeB = cb ? cb.oy + cb.dh : (H || 200);
  let gx = Math.max(Math.max(cL.x, cR.x) + px(12), cheekEdge);
  const need = gw + labW + px(3);
  if (edgeR && gx + need > edgeR - 4) gx = Math.max(edgeL + 3, minX - px(12) - need);
  /* 세로 영상처럼 영상 폭이 좁으면 글자가 레터박스(검은 여백)에 걸친다 —
     점선·게이지는 얼굴을 가리지 않게 영상 바로 밖 빈자리로 내보낸다 */
  const canvasR = (W || edgeR) - 3;
  if (edgeR && (gx + need > edgeR - 4 || gx < edgeL + 1)) {
    if (edgeR + 5 + need <= canvasR) gx = edgeR + 5;
    else if (edgeL - need - 5 >= 3) gx = edgeL - need - 5;
    else gx = clamp(gx, 3, Math.max(3, canvasR - need));
  }
  const gy = clamp(cy - gh / 2, edgeT + fnt + 12, Math.max(edgeT + fnt + 12, edgeB - gh - 6));
  const fr = (v) => clamp(v / 0.8, 0, 1);

  g.fillStyle = 'rgba(3,10,16,.72)';
  g.fillRect(gx, gy, gw, gh);
  g.strokeStyle = 'rgba(176,208,226,.55)';
  g.lineWidth = 1;
  g.strokeRect(gx + 0.5, gy + 0.5, gw - 1, gh - 1);
  const fh = gh * fr(cur);
  g.fillStyle = POS.band === 'ideal' ? 'rgba(56,189,248,.95)' : ok ? 'rgba(52,211,153,.92)' : 'rgba(251,146,60,.92)';
  g.fillRect(gx, gy + gh - fh, gw, fh);

  const ty = gy + gh * (1 - fr(target));
  g.strokeStyle = 'rgba(240,255,252,.95)';
  g.lineWidth = 1.6;
  g.beginPath(); g.moveTo(gx - 3, ty); g.lineTo(gx + gw + 3, ty); g.stroke();

  g.font = '700 ' + fnt + 'px Pretendard, system-ui, sans-serif';
  g.textAlign = 'left';
  g.textBaseline = 'middle';
  g.save();
  g.shadowColor = 'rgba(0,0,0,.9)';
  g.shadowBlur = 3;
  /* 지금 값과 권장 값을 막대 오른쪽에 — 서로 가까우면 겹치지 않게 아래로 밀어 둔다 */
  const fillTop = gy + gh - fh;
  let yCur = fillTop;
  if (Math.abs(yCur - ty) < fnt * 1.35) yCur = ty + fnt * 1.35;
  yCur = clamp(yCur, gy + fnt * 0.3, gy + gh);
  g.fillStyle = POS.band === 'ideal' ? 'rgba(186,230,253,.98)' : ok ? 'rgba(167,243,208,.98)' : 'rgba(254,215,170,.98)';
  g.fillText('입 ' + cur.toFixed(2), gx + gw + 3, yCur);
  g.fillStyle = 'rgba(226,255,250,.95)';
  g.fillText(target.toFixed(2) + '↑', gx + gw + 3, ty);
  g.restore();

  /* ── 고개 축: 이마 → 코끝 → 턱끝 ── */
  const f = map(lm[FM.LM.forehead]), n = map(lm[FM.LM.noseTip]), ch = map(lm[FM.LM.chin]);
  g.strokeStyle = axisCol;
  g.lineWidth = px(0.9);
  g.beginPath(); g.moveTo(f.x, f.y); g.lineTo(n.x, n.y); g.lineTo(ch.x, ch.y); g.stroke();
  g.setLineDash([px(2.2), px(2.6)]);
  g.strokeStyle = 'rgba(190,225,240,.32)';
  g.beginPath(); g.moveTo(n.x, f.y - px(8)); g.lineTo(n.x, ch.y); g.stroke();
  g.setLineDash([]);
  g.fillStyle = axisCol;
  for (const p of [f, n, ch]) { g.beginPath(); g.arc(p.x, p.y, px(1.1), 0, TAU); g.fill(); }

  /* 각도 라벨 — 넉넉한 화면에서만 */
  if (o && o.delta && (!H || H > 170)) {
    const pd = o.delta.pitchDelta;
    g.font = '700 ' + Math.max(8, Math.round(px(7))) + 'px Pretendard, system-ui, sans-serif';
    g.textAlign = 'left';
    g.textBaseline = 'alphabetic';
    g.save();
    g.shadowColor = 'rgba(0,0,0,.9)'; g.shadowBlur = px(3);
    g.fillStyle = flags.pitch ? 'rgba(251,191,36,.95)' : 'rgba(220,238,248,.85)';
    g.fillText((pd >= 0 ? '+' : '') + pd.toFixed(1) + '°', Math.max(px(4), f.x - px(26)), Math.max(px(12), f.y + px(4)));
    g.restore();
  }
}

/* ---------- 4. 스튜디오 수치 UI ---------- */
function signPct(v) {
  const r = Math.round(v);
  return (r > 0 ? '+' : r < 0 ? '−' : '±') + Math.abs(r) + '%';
}

function updateStudio(ev) {
  /* 지금 이 순간 — hud와 같은 값을 수치 카드에도 */
  const fr = frameAt(S.playhead);
  const hz = AL.hz > 0 ? AL.hz : (ev && ev.f0 > 0 ? ev.f0 : 0);
  const noteEl = $('mxNote');
  if (noteEl) {
    if (hz > 0) {
      noteEl.textContent = noteLabel(hz);
      txt('mxCents', (AL.hz > 0 ? '' : '') + Math.round(1200 * Math.log2(hz / midiToFreq(Math.round(freqToMidi(hz))))) + '¢');
    } else {
      noteEl.textContent = '—';
      txt('mxCents', '');
    }
    txt('mxReg', REG_KR[frameRegister(fr, S.mode, S.sim)] || '—');
    const sym = alertVowelSym();
    txt('mxVowel', sym ? '[' + sym + ']' : '—');
    /* 음정이 잡히기 전에도 마이크 입력 크기는 바로 보여 준다 */
    const liveIn = S.live.active && S.live.inAt && performance.now() - S.live.inAt < INPUT_FRESH_MS;
    const lv = liveIn ? S.live.inDb : (ev && ev.f0 > 0 && fr ? 20 * Math.log10(Math.max(1e-6, fr.level)) : null);
    txt('mxDb', lv == null || !isFinite(lv) ? '—' : Math.round(lv) + ' dB');
  }

  const m = CAM.sm, d = CAM.delta;
  const faceOk = CAM.on && CAM.faceAt && performance.now() - CAM.faceAt < camFreshMs();
  const mx = $('mxMsg');

  /* 입 세로/가로 */
  const mouthB = $('mxMouthBar');
  const mouthMark = $('mxMouthMark');
  if (m && faceOk) {
    txt('mxMouth', m.mouthRatio.toFixed(2));
    if (mouthB) mouthB.style.width = (clamp(m.mouthRatio / 1.0, 0, 1) * 100).toFixed(1) + '%';
    if (mouthMark) {
      const r = CAM.ref && CAM.ref.m ? CAM.ref.m.mouthRatio : 0;
      mouthMark.style.display = r > 0 ? 'block' : 'none';
      mouthMark.style.left = (clamp(r / 1.0, 0, 1) * 100).toFixed(1) + '%';
    }
    const sub = $('mxMouthSub');
    if (sub) {
      if (d) {
        sub.textContent = '가로 ' + signPct(d.mouthPct) + ' · 세로 ' + signPct(d.vertPct);
        sub.classList.toggle('warn', CAM.flag.mouth);
      } else { sub.textContent = '기준 잡는 중…'; sub.classList.remove('warn'); }
    }
    if (mouthB) mouthB.classList.toggle('hot', CAM.flag.mouth);
  } else {
    txt('mxMouth', '—');
    if (mouthB) mouthB.style.width = '0%';
    const sub = $('mxMouthSub');
    if (sub) { sub.textContent = CAM.on ? '얼굴을 찾는 중' : '카메라를 켜면 표시'; sub.classList.remove('warn'); }
  }

  /* 광대 */
  const cheekB = $('mxCheekBar');
  if (m && faceOk && d) {
    txt('mxCheek', signPct(-d.liftPct));
    const p = clamp(d.liftPct / 40, -1, 1);   /* ±40% 를 가운데 기준 막대로 */
    if (cheekB) {
      const w = Math.abs(p) * 50;
      cheekB.style.width = w.toFixed(1) + '%';
      cheekB.style.left = (p < 0 ? 50 - w : 50).toFixed(1) + '%';
      cheekB.classList.toggle('hot', d.liftPct <= -(d.tol ? d.tol.lift : 8));
      cheekB.classList.toggle('soft', d.liftPct > 0);
    }
    const sub = $('mxCheekSub');
    if (sub) {
      sub.textContent = d.liftPct <= -6 ? '기준보다 내려감' : d.liftPct >= 6 ? '기준보다 올라감' : '기준과 비슷';
      sub.classList.toggle('warn', CAM.flag.cheek);
      sub.classList.toggle('good', !CAM.flag.cheek && d.liftPct > -6);
    }
  } else {
    txt('mxCheek', '—');
    if (cheekB) { cheekB.style.width = '0%'; cheekB.classList.remove('hot', 'soft'); }
    const sub = $('mxCheekSub');
    if (sub) { sub.textContent = CAM.on ? '얼굴을 찾는 중' : '기준점 대비'; sub.classList.remove('warn', 'good'); }
  }

  /* 고개 */
  const pitchB = $('mxPitchBar');
  if (m && faceOk && d) {
    txt('mxPitch', (d.pitchDelta >= 0 ? '+' : '') + d.pitchDelta.toFixed(1) + '°');
    const p = clamp(d.pitchDelta / 20, -1, 1);
    if (pitchB) {
      const w = Math.abs(p) * 50;
      pitchB.style.width = w.toFixed(1) + '%';
      pitchB.style.left = (p < 0 ? 50 - w : 50).toFixed(1) + '%';
      pitchB.classList.toggle('hot', d.pitchDelta >= (d.tol ? d.tol.pitch : 5));
    }
    const sub = $('mxPitchSub');
    if (sub) {
      sub.textContent = d.pitchDelta >= 4 ? '턱·고개 들림' : d.pitchDelta <= -4 ? '턱 내려감' : '정면 유지';
      sub.classList.toggle('warn', CAM.flag.pitch);
      sub.classList.toggle('good', !CAM.flag.pitch && Math.abs(d.pitchDelta) < 4);
    }
  } else {
    txt('mxPitch', '—');
    if (pitchB) { pitchB.style.width = '0%'; pitchB.classList.remove('hot'); }
    const sub = $('mxPitchSub');
    if (sub) { sub.textContent = CAM.on ? '얼굴을 찾는 중' : '기준점 대비'; sub.classList.remove('warn', 'good'); }
  }

  /* 텐션·지지 */
  const ten = ev && ev.tension ? ev.tension.score : null;
  txt('mxTension', ten == null ? '—' : String(ten));
  if ($('mxTensionBar')) $('mxTensionBar').style.width = (ten == null ? 0 : clamp(ten / 100, 0, 1) * 100).toFixed(1) + '%';
  const sup = ev && ev.support ? ev.support.score : null;
  txt('mxSupport', sup == null ? '—' : String(sup));
  if ($('mxSupportBar')) $('mxSupportBar').style.width = (sup == null ? 0 : clamp(sup / 100, 0, 1) * 100).toFixed(1) + '%';

  /* v6.2 — 오선지 · SLS 믹스 */
  try { staffTick(ev); } catch (e62) { /* ignore */ }
  try { slsPaint(ev); } catch (e62b) { /* ignore */ }

  /* 칩 → v6.3 카메라 카드의 큰 포지션 밴드가 대신한다 (posPaint) */

  /* 기준 배지 */
  const bb = $('mxBaseBadge');
  if (bb) {
    if (CAM.baseline) {
      const dt = new Date(CAM.baseline.at);
      const p2 = (n) => (n < 10 ? '0' : '') + n;
      bb.textContent = '내 기준 ' + p2(dt.getMonth() + 1) + '/' + p2(dt.getDate()) + ' ' + p2(dt.getHours()) + ':' + p2(dt.getMinutes());
      bb.classList.remove('ghost');
    } else if (CAM.ref && CAM.refKind === 'session') {
      bb.textContent = '시작 기준';
      bb.classList.add('ghost');
    } else {
      bb.textContent = '기준점 없음';
      bb.classList.add('ghost');
    }
  }

  if (mx) {
    if (!CAM.on) mx.textContent = '카메라를 켜면 입 모양·광대·고개를 내 기준점과 비교해 드립니다.';
    else if (!faceOk) mx.textContent = '얼굴을 화면 가운데 두고 정면을 바라봐 주세요.';
    else if (!CAM.ref) mx.textContent = '기준을 잡는 중이에요 · 편하게 [아]를 이어서 불러 주세요.';
    else mx.textContent = CAM.baseline
      ? '내 기준점 대비 변화입니다 · 기준에서 조금 벗어나도 개인 편차 안이면 안정으로 봅니다.'
      : '시작 자세를 기준으로 비교 중입니다 · 🎯 2초 기준점을 저장하면 더 정확해집니다.';
  }
}

/* ---------- 5. 버전 · 업데이트 ---------- */
const VER = { web: '7.0.0', apk: '', latest: null, busy: false };

function verParts(v) {
  return String(v || '0').replace(/^v/i, '').split(/[.\-+]/).map((x) => parseInt(x, 10) || 0);
}
function verCmp(a, b) {
  const A = verParts(a), B = verParts(b);
  const n = Math.max(A.length, B.length);
  for (let i = 0; i < n; i++) {
    const x = A[i] || 0, y = B[i] || 0;
    if (x > y) return 1;
    if (x < y) return -1;
  }
  return 0;
}
function updToast(msg, warn) {
  const el = $('updToast');
  if (!el) return;
  el.textContent = msg || '';
  el.classList.toggle('show', !!msg && !warn);
  el.classList.toggle('warn', !!warn);
  clearTimeout(VER.toast);
  if (msg) VER.toast = setTimeout(() => { el.textContent = ''; el.classList.remove('show', 'warn'); }, 5200);
}
function verInit() {
  const q = new URLSearchParams(location.search);
  let apk = q.get('apk') || '';
  if (!apk) {
    const m = /VocalTractLabAPK\/([\d.]+)/.exec(navigator.userAgent || '');
    if (m) apk = m[1];
  }
  if (!apk) {
    try { apk = localStorage.getItem('vtl.apkVersion') || ''; } catch (e) { /* ignore */ }
  }
  if (apk) {
    VER.apk = apk;
    try { localStorage.setItem('vtl.apkVersion', apk); } catch (e) { /* ignore */ }
  }
  txt('verWeb', '웹 v' + VER.web);
  const el = $('verApk');
  if (el) {
    el.hidden = !VER.apk;
    if (VER.apk) el.textContent = '앱 v' + VER.apk;
  }
}

async function verCheck(manual) {
  if (VER.busy) return null;
  VER.busy = true;
  const btn = $('btnUpdate');
  if (btn) btn.classList.add('busy');
  if (manual) updToast('버전을 확인하는 중…');
  let j = null;
  try {
    const res = await fetch('./version.json?t=' + Date.now(), { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    j = await res.json();
  } catch (e) {
    if (manual) updToast('버전 정보를 불러오지 못했어요 · 연결을 확인해 주세요', true);
    VER.busy = false;
    if (btn) btn.classList.remove('busy');
    return null;
  }
  VER.latest = j;
  const webNew = verCmp(j.webVersion, VER.web) > 0;
  const apkNew = !!VER.apk && verCmp(j.apkVersion, VER.apk) > 0;
  if (btn) {
    btn.classList.toggle('is-new', webNew || apkNew);
    btn.classList.remove('busy');
  }
  VER.busy = false;
  if (apkNew && manual) {
    updToast('새 앱 v' + j.apkVersion + '이 있어요 · 내려받기를 엽니다');
    setTimeout(() => {
      /* 미니앱에서는 스크립트 이동이 막히므로 <a href>를 눌러 연다 */
      const a = document.createElement('a');
      a.href = j.apkUrl;
      a.rel = 'noopener';
      a.target = '_blank';
      document.body.appendChild(a);
      a.click();
      a.remove();
    }, 700);
  } else if (webNew && manual) {
    updToast('새 웹 v' + j.webVersion + ' · 새로고침합니다');
    setTimeout(() => verReload(), 650);
  } else if (apkNew) {
    updToast('새 앱 v' + j.apkVersion + ' 내려받기 가능');
  } else if (webNew) {
    updToast('새 웹 버전 v' + j.webVersion + ' 있어요');
  } else if (manual) {
    updToast('이미 최신 버전이에요 (웹 v' + VER.web + (VER.apk ? ' · 앱 v' + VER.apk : '') + ')');
  }
  return j;
}
function verReload() {
  /* 앱 버전 표시는 localStorage(vtl.apkVersion)에 남아 있으므로 그냥 새로고침한다
     (스크립트로 주소를 바꾸는 방식은 미니앱에서 막힌다). */
  if (VER.apk) {
    try { localStorage.setItem('vtl.apkVersion', VER.apk); } catch (e) { /* ignore */ }
  }
  location.reload();
}


/* ---------- 6. 동시 녹화 · 타임라인 복기 ---------- */
const REC = {
  active: false, busy: false, t0: 0, raf: 0, canvas: null, g: null,
  stream: null, audioStream: null, mr: null, chunks: [], mime: '', url: null,
  dur: 0, marks: [], lastMark: 0, lastKind: {}, startedAt: 0,
  msg: '', msgWarn: false, drawT: 0, lastTick: 0, size: 0, hasCam: false, hasAudio: false,
};

const REC_MIME = [
  'video/webm;codecs=vp9,opus',
  'video/webm;codecs=vp8,opus',
  'video/webm;codecs=h264,opus',
  'video/webm',
  'video/mp4;codecs=h264,aac',
  'video/mp4',
];

function recPickMime() {
  if (typeof window.MediaRecorder !== 'function') return null;
  for (const m of REC_MIME) {
    try { if (MediaRecorder.isTypeSupported(m)) return m; } catch (e) { /* ignore */ }
  }
  return '';
}

function recMsg(msg, warn) {
  REC.msg = msg || '';
  REC.msgWarn = !!warn;
  const el = $('recMsg');
  if (el) { el.textContent = REC.msg; el.classList.toggle('warn', !!warn); }
}

function recPaint() {
  const badge = $('recBadge');
  if (badge) {
    if (REC.active) {
      badge.textContent = '녹화 중 ' + fmtTime((performance.now() - REC.t0) / 1000);
      badge.classList.remove('ghost');
    } else if (REC.url) {
      badge.textContent = '복기 ' + fmtTime(REC.dur);
      badge.classList.remove('ghost');
    } else {
      badge.textContent = '대기';
      badge.classList.add('ghost');
    }
  }
  const start = $('recStart'), stop = $('recStop');
  if (start) { start.disabled = REC.active || REC.busy; start.classList.toggle('is-active', REC.active); }
  if (stop) stop.disabled = !REC.active;
  const btn = $('btnRecord');
  if (btn) { btn.classList.toggle('is-rec', REC.active); btn.classList.toggle('is-active', REC.active); }
  txt('recNow', fmtTime(REC.active ? (performance.now() - REC.t0) / 1000 : 0));
  txt('recDur', fmtTime(REC.dur || 0));
}

async function recStart() {
  if (REC.active || REC.busy) return;
  const mime = recPickMime();
  if (mime === null) { recMsg('이 브라우저는 녹화(MediaRecorder)를 지원하지 않아요', true); return; }
  REC.busy = true;
  recPaint();
  recMsg('녹화 준비 중…');
  /* 오디오: 실시간 마이크 스트림을 그대로 쓰고, 없으면 새로 요청 */
  let audioTracks = [];
  if (S.live.active && S.live.stream) {
    /* 실시간 분석이 쓰는 트랙을 그대로 넣으면 MediaRecorder가 샘플을 못 받는다 → 복제해서 넘긴다 */
    try {
      audioTracks = S.live.stream.getAudioTracks()
        .filter((t) => t.readyState === 'live')
        .map((t) => { try { return t.clone(); } catch (e) { return null; } })
        .filter(Boolean);
    } catch (e) { audioTracks = []; }
  }
  if (!audioTracks.length) {
    const md = navigator.mediaDevices;
    if (md && md.getUserMedia) {
      try {
        REC.audioStream = await md.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
        });
        audioTracks = REC.audioStream.getAudioTracks();
      } catch (e) { audioTracks = []; }
    }
  }
  /* 마이크가 없어도 오디오 트랙을 하나 넣는다 — 비디오 단독 WebM은 일부 WebView에서 인코딩이 비는 경우가 있다 */
  let silent = null;
  if (!audioTracks.length) {
    try {
      const c = ensureCtx();
      if (c) {
        const dest = c.createMediaStreamDestination();
        const osc = c.createOscillator();
        const gg = c.createGain();
        gg.gain.value = 0;
        osc.connect(gg);
        gg.connect(dest);
        osc.start();
        silent = { osc, dest };
        audioTracks = dest.stream.getAudioTracks();
      }
    } catch (e) { silent = null; }
  }
  REC.silent = silent;
  if (!REC.canvas) {
    REC.canvas = document.createElement('canvas');
    REC.canvas.width = 640;
    REC.canvas.height = 400;
    REC.g = REC.canvas.getContext('2d');
  }
  let vstream = null;
  try {
    /* 프레임을 직접 밀어 넣는 방식(0fps + requestFrame)이 WebView/헤드리스에서 가장 안정적이다 */
    vstream = REC.canvas.captureStream(0);
  } catch (e) {
    recMsg('화면 녹화를 시작할 수 없어요', true);
    recFail();
    return;
  }
  REC.vtrack = vstream.getVideoTracks()[0] || null;
  if (REC.vtrack && typeof REC.vtrack.requestFrame !== 'function') {
    try { vstream = REC.canvas.captureStream(15); REC.vtrack = vstream.getVideoTracks()[0] || null; } catch (e) { /* ignore */ }
  }
  const tracks = [...vstream.getVideoTracks(), ...audioTracks];
  REC.stream = new MediaStream(tracks);
  REC.hasAudio = audioTracks.length > 0;
  REC.hasCam = CAM.on;
  try {
    REC.mr = mime
      ? new MediaRecorder(REC.stream, { mimeType: mime, videoBitsPerSecond: 2200000, audioBitsPerSecond: 96000 })
      : new MediaRecorder(REC.stream);
  } catch (e) {
    recMsg('녹화를 시작하지 못했어요 · 다른 브라우저로 시도해 주세요', true);
    recFail();
    return;
  }
  REC.mime = REC.mr.mimeType || mime || 'video/webm';
  REC.opts = mime
    ? { mimeType: mime, videoBitsPerSecond: 2200000, audioBitsPerSecond: 96000 }
    : undefined;
  REC.chunks = [];
  REC.marks = [];
  try { rec55Reset(); } catch (e55) { /* ignore */ }
  REC.lastKind = {};
  REC.lastMark = 0;
  REC.retried = false;
  recAttachMr();
  try { REC.mr.start(250); } catch (e) { recMsg('녹화를 시작하지 못했어요', true); recFail(); return; }
  REC.active = true;
  REC.busy = false;
  REC.t0 = performance.now();
  REC.startedAt = REC.t0;
  if (REC.url) { URL.revokeObjectURL(REC.url); REC.url = null; }
  const v = $('recVideo');
  if (v) { try { v.removeAttribute('src'); v.load(); } catch (e) { /* ignore */ } v.hidden = true; }
  const empty = $('recEmpty');
  if (empty) empty.hidden = false;
  const wrap = $('recTrackWrap');
  if (wrap) wrap.hidden = false;
  const panel = $('recPanel');
  if (panel) panel.hidden = false;
  if (!CAM.on) recMsg('카메라가 꺼져 있어 성대·성도 화면 + 소리로 녹화합니다');
  else if (!REC.hasAudio) recMsg('마이크가 없어 영상만 녹화합니다 · 실시간 분석을 켜면 소리도 담깁니다', true);
  else recMsg('소리 + 얼굴을 함께 담는 중 · 문제 순간은 자동으로 표시됩니다');
  recRenderTrack();
  recPaint();
  recLoopStart();
}

/* rAF는 다른 캔버스 작업에 밀리면 크게 끊긴다 → 녹화는 고정 간격 타이머로 그린다 */
function recLoopStart() {
  clearInterval(REC.timer);
  REC.timer = setInterval(() => {
    if (!REC.active) return;
    const now = performance.now();
    try {
      recDraw(now);
    } catch (e) {
      if (!REC.drawErr) { REC.drawErr = String((e && e.message) || e); recMsg('녹화 화면을 그리지 못했어요 · 다시 시도해 주세요', true); }
    }
    try { recMarkScan(now); } catch (e) { /* ignore */ }
    /* v5.5 — 파형·접촉률·비음·F0 동기 스냅샷은 녹화 루프에서 직접 담는다 */
    try {
      const fs55 = S.live.frames;
      if (fs55 && fs55.length) st55FrameHook(fs55[fs55.length - 1]);
      rec55WaveSample(now);
    } catch (e55) { /* ignore */ }
    recRetry(now);
    /* 일부 WebView/크롬은 타임슬라이스만으로는 조각을 내보내지 않는다 → 주기적으로 강제 flush */
    if (REC.mr && REC.mr.state === 'recording' && now - (REC.lastFlush || 0) > 600) {
      REC.lastFlush = now;
      try { REC.mr.requestData(); REC.flushes = (REC.flushes || 0) + 1; } catch (e) { REC.recErr = 'requestData:' + ((e && e.message) || e); }
    }
    const el = (now - REC.t0) / 1000;
    if (el >= 60) { recStop('60초가 되어 녹화를 마쳤습니다'); return; }
    if (now - (REC.lastPaint || 0) > 900) { REC.lastPaint = now; recPaint(); }
  }, 66);
}

/* MediaRecorder는 일부 WebView/GPU에서 첫 시도에 조각을 하나도 내보내지 않는다.
   데이터가 2초 넘게 비면 한 번 자동으로 다시 시작한다. */
function recAttachMr() {
  const mr = REC.mr;
  mr.ondataavailable = (e) => { if (e.data && e.data.size) REC.chunks.push(e.data); };
  mr.onerror = (e) => { REC.recErr = (e && e.error && e.error.name) || 'error'; };
  mr.onstop = () => { if (mr._skip) return; recFinalize(); };
}

function recRetry(now) {
  if (REC.retried || REC.chunks.length || !REC.stream) return;
  if (now - REC.t0 < 2000) return;
  REC.retried = true;
  try {
    const old = REC.mr;
    old._skip = true;
    if (old && old.state !== 'inactive') old.stop();
  } catch (e) { /* ignore */ }
  try {
    REC.mr = REC.opts ? new MediaRecorder(REC.stream, REC.opts) : new MediaRecorder(REC.stream);
    recAttachMr();
    REC.mr.start(250);
    recMsg('녹화 장치를 다시 연결하는 중…');
  } catch (e) {
    REC.recErr = 'retry:' + ((e && e.message) || e);
    recMsg('녹화를 계속할 수 없어요 · 다시 시도해 주세요', true);
  }
}

function recFail() {
  clearInterval(REC.timer);
  REC.timer = 0;
  if (REC.silent) {
    try { REC.silent.osc.stop(); REC.silent.osc.disconnect(); } catch (e) { /* ignore */ }
    REC.silent = null;
  }
  if (REC.stream) { try { REC.stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ } }
  REC.stream = null;
  REC.vtrack = null;
  if (REC.audioStream) { try { REC.audioStream.getTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ } REC.audioStream = null; }
  REC.mr = null;
  REC.active = false;
  REC.busy = false;
  recPaint();
}

/* 합성 캔버스: 카메라(랜드마크 포함) 또는 성대·성도 모형 + 소리 지표 */
function recDraw(now) {
  const g = REC.g;
  if (!g) return;
  REC.draws = (REC.draws || 0) + 1;
  const W = REC.canvas.width, H = REC.canvas.height;
  const barH = 46;
  const areaH = H - barH;
  g.save();
  g.clearRect(0, 0, W, H);
  g.fillStyle = '#06111a';
  g.fillRect(0, 0, W, H);

  const v = $('camVideo');
  if (REC.hasCam && CAM.on && v && v.readyState >= 2) {
    const vw = v.videoWidth || 640, vh = v.videoHeight || 480;
    const sc = Math.min(W / vw, areaH / vh);
    const dw = vw * sc, dh = vh * sc;
    const ox = (W - dw) / 2, oy = (areaH - dh) / 2;
    g.save();
    g.translate(ox + dw, oy);
    g.scale(-1, 1);
    try { g.drawImage(v, 0, 0, dw, dh); } catch (e) { /* ignore */ }
    g.restore();
    if (CAM.lastLm) {
      paintFace(g, (p) => ({ x: ox + (1 - p.x) * dw, y: oy + p.y * dh }), CAM.lastLm, {
        flags: CAM.flag, delta: CAM.delta, s: dw / vw, w: W, h: H,
        clip: { ox, oy, dw, dh },
        ratio: CAM.sm && CAM.sm.mouthRatio > 0 ? CAM.sm.mouthRatio : null,
        target: camMouthTarget(),
      });
    }
  } else {
    /* 모형 두 개를 나란히 */
    const half = W / 2;
    const drawOne = (id, x0, label) => {
      const cv = $(id);
      const bx = x0 + 8, by = 26, bw = half - 16, bh = areaH - 38;
      g.fillStyle = 'rgba(255,255,255,.04)';
      g.fillRect(bx, by, bw, bh);
      if (cv) {
        const iw = cv.width || bw, ih = cv.height || bh;
        const sc = Math.min(bw / iw, bh / ih);
        const dw = iw * sc, dh = ih * sc;
        try { g.drawImage(cv, bx + (bw - dw) / 2, by + (bh - dh) / 2, dw, dh); } catch (e) { /* ignore */ }
      }
      g.fillStyle = 'rgba(200,225,240,.85)';
      g.font = '600 12px Pretendard, system-ui, sans-serif';
      g.textAlign = 'left';
      g.fillText(label, bx, by - 7);
    };
    drawOne('glottisCanvas', 0, '성대 뷰');
    drawOne('sagittalCanvas', half, '성도·혀 단면');
  }

  /* 상단 REC */
  const el = (now - REC.t0) / 1000;
  g.fillStyle = 'rgba(4,13,20,.62)';
  g.fillRect(10, 8, 128, 22);
  g.fillStyle = '#fb7185';
  g.beginPath(); g.arc(22, 19, 4.5, 0, TAU); g.fill();
  g.fillStyle = '#eef6fb';
  g.font = '700 12px "JetBrains Mono", monospace';
  g.textAlign = 'left';
  g.fillText('REC ' + fmtTime(el), 32, 23);

  /* 하단 지표 */
  g.fillStyle = 'rgba(8,20,30,.94)';
  g.fillRect(0, areaH, W, barH);
  g.fillStyle = 'rgba(255,255,255,.06)';
  g.fillRect(0, areaH, W, 1);
  const ev = S.ev;
  const hz = AL.hz > 0 ? AL.hz : (ev && ev.f0 > 0 ? ev.f0 : 0);
  const bits = [];
  if (hz > 0) bits.push(noteLabel(hz));
  if (ev && ev.tension) bits.push('텐션 ' + Math.round(ev.tension.score));
  if (ev && ev.support) bits.push('지지 ' + ev.support.score);
  if (CAM.delta) {
    bits.push('입 ' + (CAM.sm ? CAM.sm.mouthRatio.toFixed(2) : '—'));
    bits.push('광대 ' + signPct(-CAM.delta.liftPct));
    bits.push('고개 ' + (CAM.delta.pitchDelta >= 0 ? '+' : '') + CAM.delta.pitchDelta.toFixed(0) + '°');
  }
  g.fillStyle = '#cfe2ee';
  g.font = '600 13px Pretendard, system-ui, sans-serif';
  g.textAlign = 'left';
  g.fillText(bits.join('  ·  ') || '소리를 내면 지표가 담깁니다', 12, areaH + 28);
  g.restore();
  /* captureStream(0) 모드에서는 그린 뒤 프레임을 직접 요청한다 */
  if (REC.vtrack && typeof REC.vtrack.requestFrame === 'function') {
    try { REC.vtrack.requestFrame(); REC.frames = (REC.frames || 0) + 1; } catch (e) { /* ignore */ }
  }
}

function recMarkScan(now) {
  if (!REC.active) return;
  const el = (now - REC.t0) / 1000;
  const ev = S.ev;
  const hz = AL.hz > 0 ? AL.hz : (ev && ev.f0 > 0 ? ev.f0 : 0);
  const note = hz > 0 ? noteLabel(hz) : '';
  if (ev && ev.tension && ev.tension.score >= 78 && alertVoiceNow()) {
    recMark('tension', 'hot', '목 텐션 ' + Math.round(ev.tension.score), note, now);
  }
  const d = CAM.delta;
  if (d && CAM.on && performance.now() - CAM.faceAt < camFreshMs()) {
    if (CAM.flag.pitch) recMark('pitch', 'hot', '고개 ' + (d.pitchDelta >= 0 ? '+' : '') + d.pitchDelta.toFixed(0) + '° 들림', note, now);
    if (CAM.flag.mouth) recMark('mouth', 'soft', '입 가로 퍼짐 ' + signPct(d.mouthPct), note, now);
    if (CAM.flag.cheek) recMark('cheek', 'soft', '광대 ' + Math.abs(Math.round(d.liftPct)) + '% 처짐', note, now);
  }
}

function recMark(kind, tone, label, note, now) {
  const last = REC.lastKind[kind] || 0;
  if (now - last < 3200) return;
  REC.lastKind[kind] = now;
  const t = Math.max(0, (now - REC.t0) / 1000);
  REC.marks.push({ t, kind, tone, label, note });
  if (REC.marks.length > 80) REC.marks.shift();
  recRenderTrack();
}

function recRenderTrack() {
  const wrap = $('recTrackWrap');
  if (!wrap) return;
  if (!REC.active && !REC.url) { wrap.hidden = true; return; }
  wrap.hidden = false;
  const dur = Math.max(0.1, REC.active ? (performance.now() - REC.t0) / 1000 : REC.dur);
  const box = $('recMarks');
  if (box) {
    box.innerHTML = REC.marks.map((m, i) => {
      const p = clamp(m.t / dur, 0, 1) * 100;
      const cls = m.tone === 'hot' ? 'hot' : m.tone === 'soft' ? 'soft' : '';
      return '<button type="button" class="rec-mark ' + cls + '" data-t="' + m.t.toFixed(2) + '" data-i="' + i + '" ' +
        'style="left:' + p.toFixed(2) + '%" aria-label="' + fmtTime(m.t) + ' ' + (m.label || '') + '"></button>';
    }).join('');
    for (const b of box.querySelectorAll('.rec-mark')) {
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        recSeek(parseFloat(b.dataset.t));
      });
    }
  }
  const list = $('recList');
  if (list) {
    list.innerHTML = REC.marks.length
      ? REC.marks.map((m, i) => '<li><button type="button" data-t="' + m.t.toFixed(2) + '">' +
        '<b>' + fmtTime(m.t) + '</b><em>' + (m.note ? m.note + ' · ' : '') + (m.label || '') + '</em></button></li>').join('')
      : '<li class="empty">녹화하는 동안 과긴장·광대 처짐·고개 들림·입 퍼짐이 생기면 여기에 표시됩니다.</li>';
    for (const b of list.querySelectorAll('button[data-t]')) {
      b.addEventListener('click', () => recSeek(parseFloat(b.dataset.t)));
    }
  }
  const fill = $('recFill');
  if (fill) {
    const v = $('recVideo');
    const ct = REC.active ? (performance.now() - REC.t0) / 1000 : (v && isFinite(v.currentTime) ? v.currentTime : 0);
    fill.style.width = (clamp(ct / dur, 0, 1) * 100).toFixed(1) + '%';
  }
  txt('recDur', fmtTime(dur));
}

function recSeek(t) {
  const v = $('recVideo');
  if (!v || !REC.url) return;
  const d = isFinite(v.duration) && v.duration > 0.1 ? v.duration : REC.dur;
  v.currentTime = clamp(t - 0.35, 0, Math.max(0, d - 0.05));
  const pr = v.play();
  if (pr && pr.catch) pr.catch(() => {});
}

function recStop(msg) {
  if (!REC.active) return;
  if (REC.mr) REC.mr._skip = false;
  REC.dur = (performance.now() - REC.t0) / 1000;
  REC.active = false;
  clearInterval(REC.timer);
  REC.timer = 0;
  if (REC.raf) { cancelAnimationFrame(REC.raf); REC.raf = 0; }
  try {
    if (REC.mr && REC.mr.state !== 'inactive') REC.mr.stop();
  } catch (e) { /* ignore */ }
  if (REC.stream) {
    try { REC.stream.getVideoTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ }
  }
  recMsg(msg || '녹화를 마쳤어요 · 아래 타임라인의 점을 누르면 그 순간으로 갑니다');
  recPaint();
}

function recFinalize() {
  const type = REC.mime || 'video/webm';
  REC.bytes = REC.chunks.reduce((a, c) => a + (c.size || 0), 0);
  const blob = new Blob(REC.chunks, { type });
  REC.chunks = [];
  if (REC.audioStream) {
    try { REC.audioStream.getTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ }
    REC.audioStream = null;
  }
  if (REC.silent) {
    try { REC.silent.osc.stop(); REC.silent.osc.disconnect(); } catch (e) { /* ignore */ }
    REC.silent = null;
  }
  if (REC.stream) {
    try { REC.stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* ignore */ }
    REC.stream = null;
  }
  if (!blob.size) { recMsg('녹화 데이터가 비어 있어요 · 다시 시도해 주세요', true); return; }
  REC.size = blob.size;
  if (REC.url) { try { URL.revokeObjectURL(REC.url); } catch (e) { /* ignore */ } }
  REC.url = URL.createObjectURL(blob);
  const v = $('recVideo');
  if (v) {
    v.hidden = false;
    v.src = REC.url;
    try { v.load(); } catch (e) { /* ignore */ }
    v.onloadedmetadata = () => {
      if (isFinite(v.duration) && v.duration > 0.1) REC.dur = v.duration;
      recRenderTrack();
      recPaint();
    };
    v.ontimeupdate = () => {
      const d = isFinite(v.duration) && v.duration > 0.1 ? v.duration : REC.dur;
      const f = $('recFill');
      if (f) f.style.width = (clamp(v.currentTime / Math.max(0.1, d), 0, 1) * 100).toFixed(1) + '%';
      txt('recNow', fmtTime(v.currentTime));
    };
    /* v5.5 — A-B 반복은 재생 중 50ms마다 확인해 경계를 넘지 않게 한다 */
    clearInterval(REC.abTimer);
    REC.abTimer = setInterval(() => {
      if (!REC.ab || !REC.ab.loop || REC.ab.A == null || REC.ab.B == null) return;
      if (!v || v.paused || !isFinite(v.currentTime)) return;
      if (v.currentTime >= REC.ab.B || v.currentTime < REC.ab.A - 0.4) {
        try { v.currentTime = REC.ab.A; } catch (e) { /* ignore */ }
      }
    }, 50);
  }
  const empty = $('recEmpty');
  if (empty) empty.hidden = true;
  recMsg('녹화 완료 · ' + (REC.marks.length ? REC.marks.length + '개 문제 지점 표시됨' : '문제 지점은 없었어요') + ' · 점을 누르면 그 순간부터 재생합니다');
  recRenderTrack();
  recPaint();
  try { rec55Draw(); } catch (e55) { /* ignore */ }
}

function recClear() {
  if (REC.active) recStop('녹화를 먼저 마칩니다');
  clearInterval(REC.abTimer);
  REC.abTimer = 0;
  if (REC.url) { try { URL.revokeObjectURL(REC.url); } catch (e) { /* ignore */ } REC.url = null; }
  REC.marks = [];
  REC.dur = 0;
  const v = $('recVideo');
  if (v) { v.hidden = true; try { v.removeAttribute('src'); v.load(); } catch (e) { /* ignore */ } }
  const empty = $('recEmpty');
  if (empty) empty.hidden = false;
  const wrap = $('recTrackWrap');
  if (wrap) wrap.hidden = true;
  recMsg('녹화를 지웠습니다');
  recRenderTrack();
  recPaint();
}

/* ---------- 7. 피아노 스케일 반주 ---------- */
const PN = {
  on: false, pattern: 'scale5', bpm: 76, key: 52,
  autoUp: true, handsFree: false, vol: 0.30, aec: false,
  seq: [], steps: [], stepDur: 0.789, total: 0, t0: 0, next: 0, timer: 0,
  nodes: [], master: null, comp: null, hist: [], dir: 1,
  waiting: false, silentAt: 0, run: 0, lastTick: 0, done: false,
};
const PN_STEPS = {
  scale5: [0, 2, 4, 5, 7, 5, 4, 2, 0],
  arp1358: [0, 4, 7, 12, 7, 4, 0],
};

function pnRange() {
  const v = voiceType();
  const lo = Math.round(freqToMidi(v.primo[0])) - 9;
  const hi = Math.round(freqToMidi(v.sec[1])) + 3;
  return { lo, hi };
}
function pnTopOffset() { return Math.max(...(PN_STEPS[PN.pattern] || PN_STEPS.scale5)); }
function pnClampKey(k) {
  const r = pnRange();
  return clamp(k, r.lo, r.hi - pnTopOffset());
}
function pnKeyLabel() { return noteLabel(midiToFreq(PN.key)); }

function pnEnsureAudio() {
  const ctx = ensureCtx();
  if (!ctx) return null;
  if (!PN.master) {
    PN.master = ctx.createGain();
    PN.master.gain.value = PN.vol;
    PN.comp = ctx.createDynamicsCompressor();
    PN.comp.threshold.value = -18;
    PN.comp.knee.value = 18;
    PN.comp.ratio.value = 3;
    PN.comp.attack.value = 0.004;
    PN.comp.release.value = 0.25;
    PN.master.connect(PN.comp);
    PN.comp.connect(ctx.destination);
  }
  PN.master.gain.setTargetAtTime(clamp(PN.vol, 0, 1), ctx.currentTime, 0.02);
  return ctx;
}

function pnScheduleNote(midi, at, dur) {
  const ctx = actx;
  if (!ctx) return;
  const f = midiToFreq(midi);
  const t = Math.max(at, ctx.currentTime + 0.004);
  const out = ctx.createGain();
  const lp = ctx.createBiquadFilter();
  lp.type = 'lowpass';
  lp.frequency.setValueAtTime(Math.min(7200, f * 9 + 900), t);
  lp.Q.setValueAtTime(0.5, t);
  /* ADSR — 클릭(팝) 없이: 8ms 어택, 지수 감쇠, 여운 릴리스 */
  const peak = 0.85;
  out.gain.setValueAtTime(0.0001, t);
  out.gain.exponentialRampToValueAtTime(peak, t + 0.010);
  out.gain.exponentialRampToValueAtTime(peak * 0.42, t + 0.14);
  out.gain.setValueAtTime(peak * 0.34, t + Math.max(0.16, dur * 0.82));
  out.gain.exponentialRampToValueAtTime(0.0001, t + dur + 0.22);
  lp.connect(out);
  out.connect(PN.master);
  const parts = [[1, 1, 'triangle'], [2, 0.33, 'sine'], [3, 0.15, 'sine'], [4, 0.075, 'sine'], [5, 0.035, 'sine']];
  for (const [h, amp, type] of parts) {
    const o = ctx.createOscillator();
    o.type = type;
    o.frequency.setValueAtTime(f * h, t);
    o.detune.setValueAtTime((h - 1) * 1.6, t);
    const pg = ctx.createGain();
    pg.gain.setValueAtTime(amp, t);
    if (h > 1) pg.gain.exponentialRampToValueAtTime(amp * 0.22, t + Math.min(1.1, dur + 0.1));
    o.connect(pg);
    pg.connect(lp);
    o.start(t);
    o.stop(t + dur + 0.30);
    PN.nodes.push(o);
  }
  if (PN.nodes.length > 160) PN.nodes.splice(0, PN.nodes.length - 160);
}

function pnBuild() {
  PN.steps = (PN_STEPS[PN.pattern] || PN_STEPS.scale5).slice();
  PN.seq = PN.steps.map((s) => PN.key + s);
  PN.stepDur = 60 / clamp(PN.bpm, 30, 200);
  PN.total = PN.seq.length * PN.stepDur;
}

function pnStartRun(cont) {
  const ctx = pnEnsureAudio();
  if (!ctx) { pnHint('오디오를 시작할 수 없어요', true); return; }
  pnBuild();
  PN.t0 = ctx.currentTime + 0.12;
  PN.next = 0;
  PN.hist = [];
  PN.waiting = false;
  PN.silentAt = 0;
  PN.done = false;
  PN.on = true;
  PN.run++;
  clearInterval(PN.timer);
  PN.timer = setInterval(() => {
    if (!PN.on || !actx) return;
    const ahead = actx.currentTime + 0.18;
    while (PN.next < PN.seq.length && PN.t0 + PN.next * PN.stepDur < ahead) {
      pnScheduleNote(PN.seq[PN.next], PN.t0 + PN.next * PN.stepDur, PN.stepDur * 0.9);
      PN.next++;
    }
  }, 40);
  const badge = $('pnBadge');
  if (badge) { badge.textContent = '반주 중 · ' + pnKeyLabel(); badge.classList.remove('ghost'); }
  const play = $('pnPlay');
  if (play) { play.textContent = '■ 반주 정지'; play.classList.add('is-active'); }
  pnHint(cont ? '다음 키 ' + pnKeyLabel() + ' · 반주에 맞춰 [아]로 따라 불러 보세요' : '반주에 맞춰 [아]로 따라 불러 보세요 · 🎧 이어폰이면 더 정확합니다');
  pnDraw();
}

function pnStop(msg) {
  PN.on = false;
  PN.waiting = false;
  clearInterval(PN.timer);
  PN.timer = 0;
  if (actx && PN.master) {
    try { PN.master.gain.setTargetAtTime(0.0001, actx.currentTime, 0.05); } catch (e) { /* ignore */ }
  }
  for (const o of PN.nodes) { try { o.stop(); } catch (e) { /* 이미 끝남 */ } }
  PN.nodes = [];
  const badge = $('pnBadge');
  if (badge) { badge.textContent = msg || '대기'; badge.classList.add('ghost'); }
  const play = $('pnPlay');
  if (play) { play.textContent = '▶ 반주 시작'; play.classList.remove('is-active'); }
  pnReadout(null);
  pnDraw();
}

function pnAdvance() {
  if (!PN.autoUp) return true;
  const r = pnRange();
  const top = pnTopOffset();
  let next = PN.key + PN.dir;
  if (PN.dir > 0 && next + top > r.hi) { PN.dir = -1; next = PN.key - 1; }
  if (PN.dir < 0 && next < r.lo) { PN.lastAdvance = { from: PN.key, to: null, dir: PN.dir, stop: true }; return false; }
  PN.lastAdvance = { from: PN.key, to: next, dir: PN.dir, range: [r.lo, r.hi], top };
  PN.key = pnClampKey(next);
  txt('pnKey', pnKeyLabel());
  return true;
}

function pnRunEnd(now) {
  PN.done = true;
  if (PN.handsFree) {
    if (!pnAdvance()) { pnStop('상한에 닿아 마쳤습니다'); return; }
    PN.waiting = true;
    PN.silentAt = 0;
    const badge = $('pnBadge');
    if (badge) badge.textContent = '무음 기다림 · ' + pnKeyLabel();
    pnHint('소리가 멈추면 1.5초 뒤 ' + pnKeyLabel() + '로 자동 시작합니다');
    return;
  }
  if (PN.run > 0 && PN.autoUp) {
    if (!pnAdvance()) { pnStop('상한에 닿아 마쳤습니다'); return; }
    pnStop('완료 · 다음은 ' + pnKeyLabel());
    return;
  }
  pnStop('완료');
}

function pnTick(now) {
  if (!PN.on) {
    if (PN.drawnOn) { PN.drawnOn = false; pnDraw(); }
    return;
  }
  PN.drawnOn = true;
  const ctx = actx;
  if (!ctx) return;
  const el = ctx.currentTime - PN.t0;
  let idx = -1;
  if (el >= 0) idx = Math.floor(el / PN.stepDur);
  if (idx >= PN.seq.length) {
    if (!PN.waiting && !PN.done) pnRunEnd(now);
    if (PN.waiting) {
      const silent = !alertVoiceNow();
      if (silent) {
        if (!PN.silentAt) PN.silentAt = now;
        const w = now - PN.silentAt;
        if (w >= 1500) pnStartRun(true);
        else {
          const badge = $('pnBadge');
          if (badge) badge.textContent = '무음 ' + (w / 1000).toFixed(1) + ' / 1.5초';
        }
      } else PN.silentAt = 0;
    }
  } else if (idx >= 0) {
    const hz = AL.hz > 0 ? AL.hz : (S.ev && S.ev.f0 > 0 ? S.ev.f0 : 0);
    const target = midiToFreq(PN.seq[idx]);
    const cents = hz > 0 ? 1200 * Math.log2(hz / target) : null;
    pnReadout({ idx, target, hz, cents });
    if (hz > 0 && cents != null && Math.abs(cents) < 400) {
      PN.hist.push({ t: el, c: clamp(cents, -100, 100) });
      if (PN.hist.length > 240) PN.hist.shift();
    }
  }
  if (now - (PN.lastDraw || 0) > 90) { PN.lastDraw = now; pnDraw(); }
}

function pnReadout(r) {
  if (!r) {
    txt('pnTarget', '—'); txt('pnMine', '—'); txt('pnCents', '—'); txt('pnStep', '0 / 0');
    return;
  }
  txt('pnTarget', noteLabel(r.target));
  txt('pnMine', r.hz > 0 ? noteLabel(r.hz) : '—');
  const c = $('pnCents');
  if (c) {
    if (r.cents == null) { c.textContent = '—'; c.className = ''; }
    else {
      c.textContent = (r.cents >= 0 ? '+' : '') + Math.round(r.cents) + '¢';
      c.className = Math.abs(r.cents) <= 20 ? 'good' : Math.abs(r.cents) <= 45 ? '' : 'warn';
    }
  }
  txt('pnStep', (r.idx + 1) + ' / ' + PN.seq.length);
}

function pnDraw() {
  const cv = $('pnCanvas');
  if (!cv) return;
  const sz = fitCanvas(cv);
  const g = cv.getContext('2d');
  const W = sz.w, H = sz.h;
  if (W < 40 || H < 30) return;
  g.clearRect(0, 0, W, H);
  const seq = PN.seq.length ? PN.seq : (PN.steps.length ? PN.steps.map((s) => PN.key + s) : PN_STEPS[PN.pattern].map((s) => PN.key + s));
  const n = seq.length;
  const lo = Math.min(...seq), hi = Math.max(...seq);
  const span = Math.max(2, hi - lo);
  const topH = H * 0.66;
  const padL = 6, padR = 6, padT = 8;
  const bw = (W - padL - padR) / n;
  const yOf = (m) => padT + (1 - (m - lo) / span) * (topH - padT - 4);
  const ctxNow = actx ? actx.currentTime - PN.t0 : -1;
  const cur = PN.on && ctxNow >= 0 ? Math.floor(ctxNow / PN.stepDur) : -1;

  for (let i = 0; i < n; i++) {
    const x = padL + i * bw + bw * 0.16;
    const w = bw * 0.68;
    const y = yOf(seq[i]);
    const h = Math.max(5, topH - 8 - y);
    g.fillStyle = i === cur ? 'rgba(94,234,212,.85)' : 'rgba(120,160,185,.30)';
    const rr = Math.min(4, w / 2);
    g.beginPath();
    if (g.roundRect) g.roundRect(x, y, w, h, rr); else g.rect(x, y, w, h);
    g.fill();
    if (i === cur) {
      g.fillStyle = 'rgba(94,234,212,.9)';
      g.beginPath(); g.arc(x + w / 2, y - 4, 2.2, 0, TAU); g.fill();
    }
  }

  /* 편차 띠 */
  const my = topH + 6, mh = H - topH - 10;
  g.strokeStyle = 'rgba(140,175,200,.28)';
  g.lineWidth = 1;
  g.beginPath(); g.moveTo(padL, my + mh / 2); g.lineTo(W - padR, my + mh / 2); g.stroke();
  g.fillStyle = 'rgba(140,175,200,.55)';
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'left';
  g.fillText('-50¢', padL, my + mh - 1);
  g.textAlign = 'right';
  g.fillText('+50¢', W - padR, my + mh - 1);
  if (PN.hist.length >= 2) {
    g.strokeStyle = 'rgba(94,234,212,.9)';
    g.lineWidth = 1.6;
    g.beginPath();
    PN.hist.forEach((p, i) => {
      const x = padL + (i / Math.max(1, PN.hist.length - 1)) * (W - padL - padR);
      const y = my + mh / 2 - (p.c / 50) * (mh / 2 - 2);
      if (i) g.lineTo(x, y); else g.moveTo(x, y);
    });
    g.stroke();
    const last = PN.hist[PN.hist.length - 1];
    const y = my + mh / 2 - (last.c / 50) * (mh / 2 - 2);
    g.fillStyle = '#5eead4';
    g.beginPath(); g.arc(W - padR, clamp(y, my, my + mh), 2.6, 0, TAU); g.fill();
  }
  g.fillStyle = 'rgba(160,195,215,.75)';
  g.font = '600 8.5px Pretendard, system-ui, sans-serif';
  g.textAlign = 'left';
  g.fillText('목표 ' + (cur >= 0 && cur < n ? noteLabel(midiToFreq(seq[cur])) : '—'), padL, my + 9);
}

function pnHint(msg, warn) {
  const el = $('pnHint');
  if (!el) return;
  el.textContent = msg || '스피커로 반주하면 마이크가 피아노 소리를 함께 듣습니다 · 이어폰을 쓰거나 [🎧 에코 억제]를 켜면 내 목소리만 따라갑니다.';
  el.classList.toggle('warn', !!warn);
}

function pnPlayToggle() {
  if (PN.on) { pnStop('정지'); return; }
  PN.dir = 1;
  pnStartRun(false);
}

async function pnSetAec(on) {
  PN.aec = !!on;
  const b = $('pnAec');
  if (b) b.setAttribute('aria-pressed', PN.aec ? 'true' : 'false');
  if (!S.live.active) { pnHint(PN.aec ? '에코 억제를 켰습니다 · 마이크를 켜면 스피커 반주를 걸러 냅니다' : '', false); return; }
  pnHint('마이크를 에코 억제 모드로 다시 여는 중…');
  const wasPlaying = PN.on;
  try {
    stopMic({ silent: true });
    await new Promise((r) => setTimeout(r, 180));
    await startMic({ aec: PN.aec });
    pnHint(PN.aec ? '마이크 에코 억제 켜짐 · 스피커 반주를 걸러 내고 내 목소리를 따라갑니다' : '마이크 에코 억제 꺼짐 · 이어폰을 권합니다');
    if (wasPlaying) pnStartRun(true);
  } catch (e) {
    pnHint('마이크를 다시 열지 못했어요 · 이어폰을 사용해 주세요', true);
  }
}

/* ---------- 8. 이벤트 연결 ---------- */
function attachStudio() {
  const on = (id, fn) => { const el = $(id); if (el) el.addEventListener('click', fn); };

  on('btnCam', camToggle);
  /* v7 — 상단 '🧍 전신·얼굴'은 그 칸으로 이동한 뒤 카메라를 켠다 */
  on('btnCamTop', () => {
    try { panelSelect('tools'); } catch (e) { /* ignore */ }
    camToggle();
  });
  on('btnCamOn', camStart);
  on('btnBaseline', baseToggle);
  on('btnRecord', () => {
    const p = $('recPanel');
    if (p) p.hidden = false;
    if (REC.active) recStop(); else recStart();
  });
  on('btnPiano', () => {
    const p = $('pianoPanel');
    if (!p) return;
    const show = p.hidden;
    p.hidden = !show;
    const b = $('btnPiano');
    if (b) { b.classList.toggle('is-active', show); b.setAttribute('aria-expanded', show ? 'true' : 'false'); }
    if (show) { p.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); pnDraw(); }
  });
  on('recStart', recStart);
  on('recStop', () => recStop());
  on('recClear', recClear);
  on('pnPlay', pnPlayToggle);
  on('pnKeyDown', () => { PN.key = pnClampKey(PN.key - 1); txt('pnKey', pnKeyLabel()); if (PN.on) { pnStop('키 변경'); } });
  on('pnKeyUp', () => { PN.key = pnClampKey(PN.key + 1); txt('pnKey', pnKeyLabel()); if (PN.on) { pnStop('키 변경'); } });
  on('pnAutoUp', () => {
    PN.autoUp = !PN.autoUp;
    const b = $('pnAutoUp');
    if (b) b.setAttribute('aria-pressed', PN.autoUp ? 'true' : 'false');
  });
  on('pnHandsFree', () => {
    PN.handsFree = !PN.handsFree;
    const b = $('pnHandsFree');
    if (b) b.setAttribute('aria-pressed', PN.handsFree ? 'true' : 'false');
    pnHint(PN.handsFree ? '손 안 대고: 한 번 끝나고 1.5초 무음이면 자동으로 반음 올려 시작합니다' : '');
  });
  on('pnAec', () => pnSetAec(!PN.aec));
  on('btnUpdate', () => verCheck(true));

  const pat = $('pnPattern');
  if (pat) pat.addEventListener('change', () => {
    PN.pattern = pat.value;
    PN.key = pnClampKey(PN.key);
    txt('pnKey', pnKeyLabel());
    if (PN.on) { pnStop('패턴 변경'); }
    pnDraw();
  });
  const tempo = $('pnTempo');
  if (tempo) tempo.addEventListener('change', () => {
    PN.bpm = parseInt(tempo.value, 10) || 76;
    if (PN.on) { pnStop('템포 변경'); }
  });
  const vol = $('pnVolume');
  if (vol) vol.addEventListener('input', () => {
    PN.vol = clamp(parseInt(vol.value, 10) / 100, 0, 1);
    txt('pnVolRead', Math.round(PN.vol * 100) + '%');
    if (PN.master && actx) PN.master.gain.setTargetAtTime(PN.vol, actx.currentTime, 0.03);
  });

  const tg = $('anTabGlottis'), ts = $('anTabSagittal');
  const setTab = (which) => {
    const isG = which === 'g';
    const pg = $('anGlottis'), ps = $('anSagittal');
    if (pg) pg.classList.toggle('is-on', isG);
    if (ps) ps.classList.toggle('is-on', !isG);
    if (tg) { tg.classList.toggle('is-on', isG); tg.setAttribute('aria-selected', isG ? 'true' : 'false'); }
    if (ts) { ts.classList.toggle('is-on', !isG); ts.setAttribute('aria-selected', isG ? 'false' : 'true'); }
  };
  on('anTabGlottis', () => setTab('g'));
  on('anTabSagittal', () => setTab('s'));

  /* 타임라인 클릭 → 해당 위치로 */
  const track = $('recTrack');
  if (track) {
    track.addEventListener('click', (e) => {
      if (!REC.url) return;
      const r = track.getBoundingClientRect();
      const f = clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 1);
      const d = REC.dur || 1;
      recSeek(f * d);
    });
  }

  /* 앱(APK)에서 뒤로 가기 등으로 다시 열릴 때 갱신 */
  window.addEventListener('pagehide', () => {
    if (REC.url) { try { URL.revokeObjectURL(REC.url); } catch (e) { /* ignore */ } }
    if (PN.on) pnStop();
  });
}


/* ---------- 9. 부트 연결 ---------- */
function studioBoot() {
  CAM.baseline = camLoadBaseline();
  if (CAM.baseline) CAM.refKind = 'saved';
  txt('pnKey', pnKeyLabel());
  txt('pnVolRead', Math.round(PN.vol * 100) + '%');
  const pp = $('pnPattern');
  if (pp) pp.value = PN.pattern;
  const pt = $('pnTempo');
  if (pt) pt.value = String(PN.bpm);
  const pb = $('pnAutoUp');
  if (pb) pb.setAttribute('aria-pressed', PN.autoUp ? 'true' : 'false');
  const ph = $('pnHandsFree');
  if (ph) ph.setAttribute('aria-pressed', PN.handsFree ? 'true' : 'false');
  verInit();
  attachStudio();
  camPaint();
  camNote('');
  pnDraw();
  if (CAM.baseline) {
    const d = new Date(CAM.baseline.at);
    const p2 = (n) => (n < 10 ? '0' : '') + n;
    txt('mxBaseBadge', '기준점 ' + p2(d.getHours()) + ':' + p2(d.getMinutes()));
  }
  /* 같은 사이트의 version.json만 조용히 확인 (새 버전이면 버튼에 표시) */
  setTimeout(() => { verCheck(false).catch(() => {}); }, 2600);
}

function studioHooks() {
  return {
    cam: {
      start: camStart,
      stop: camStop,
      toggle: camToggle,
      inject: (lm, w, h) => {
        if (!CAM.on) {
          CAM.on = true; CAM.status = 'live'; CAM.virtual = true;
          CAM.neutral = []; CAM.sm = null; CAM.ref = null; CAM.refKind = 'none'; CAM.delta = null;
          camPaint();
        }
        const now = performance.now();
        const m = FM.compute(lm, w || 640, h || 480);
        if (!m.valid) return { ok: false, issues: m.issues };
        const dt = CAM.smAt ? Math.min(0.4, (now - CAM.smAt) / 1000) : 0.05;
        CAM.sm = FM.ema(CAM.sm, m, CAM.sm ? FM.alpha(dt, 0.19) : 1);
        CAM.smAt = now;
        CAM.faceAt = now;
        CAM.lastLm = lm;
        CAM.lmSm = null;   /* 주입 좌표를 그대로 쓰게 */
        CAM.frames++;
        camAfterMetrics(now);
        return {
          ok: true,
          m,
          sm: { ...CAM.sm },
          delta: CAM.delta ? { ...CAM.delta } : null,
          flags: { ...CAM.flag },
          refKind: CAM.refKind,
          ref: CAM.ref ? { ...CAM.ref.m, tol: { ...CAM.ref.tol } } : null,
        };
      },
      lose: () => { CAM.faceAt = 0; CAM.lastLm = null; camDraw(); },
      /* 테스트/저부하 모드: 얼굴 감지만 멈추고 오버레이·합성은 유지 */
      pause: (v) => { CAM.paused = !!v; },
      resetRef: () => {
        CAM.ref = null; CAM.refKind = 'none'; CAM.neutral = []; CAM.delta = null; CAM.sm = null;
        for (const k of ['cheek', 'mouth', 'pitch']) { CAM.flag[k] = false; CAM.flagAt[k] = 0; }
      },
      state: () => ({
        on: CAM.on, status: CAM.status, model: CAM.model, modelErr: CAM.modelErr,
        frames: CAM.frames, bad: CAM.bad, fps: CAM.fps, dt: Math.round(CAM.dt || 0), freshMs: Math.round(camFreshMs()),
        took: +(CAM.took || 0).toFixed(1), gap: CAM.gap || 0, slow: !!CAM.slow, iters: CAM.iters || 0,
        worker: CAM.workerOk ? (CAM.wDelegate || 'CPU') : 'off', wErr: CAM.wErr || '', wSent: CAM.wSent || 0, wSkipped: CAM.wSkipped || 0,
        target: +camMouthTarget().toFixed(3),
        lm: CAM.lastLm ? [13, 14, 61, 291, 1, 50, 280, 116, 345, 33, 263].map((i) => [+CAM.lastLm[i].x.toFixed(3), +CAM.lastLm[i].y.toFixed(3)]) : null,
        faceAge: CAM.faceAt ? Math.round(performance.now() - CAM.faceAt) : -1,
        refKind: CAM.refKind, flags: { ...CAM.flag }, note: CAM.note,
        sm: CAM.sm ? { mouthRatio: +CAM.sm.mouthRatio.toFixed(4), mouthWn: +CAM.sm.mouthWn.toFixed(4), lift: +CAM.sm.lift.toFixed(4), pitch: +CAM.sm.pitch.toFixed(2), yaw: +CAM.sm.yaw.toFixed(1), roll: +CAM.sm.roll.toFixed(1) } : null,
        delta: CAM.delta ? { liftPct: +CAM.delta.liftPct.toFixed(1), mouthPct: +CAM.delta.mouthPct.toFixed(1), vertPct: +CAM.delta.vertPct.toFixed(1), ratioPct: +CAM.delta.ratioPct.toFixed(1), pitchDelta: +CAM.delta.pitchDelta.toFixed(1) } : null,
        baseline: !!CAM.baseline,
        paused: !!CAM.paused,
        capture: CAM.base ? CAM.base.s.length : 0,
        rect: CAM.rect ? { ox: Math.round(CAM.rect.ox), oy: Math.round(CAM.rect.oy), dw: Math.round(CAM.rect.dw), dh: Math.round(CAM.rect.dh) } : null,
      }),
      baseline: () => CAM.baseline,
      worker: () => ({
        ok: CAM.workerOk, delegate: CAM.wDelegate, initMs: CAM.wInitMs,
        gpuErr: CAM.wGpuErr, err: CAM.wErr, sent: CAM.wSent || 0, skipped: CAM.wSkipped || 0,
        busy: !!CAM.wbusy, miss: CAM.wMiss || 0, down: !!CAM.wDown, off: !!CAM.wOff,
        mainModel: CAM.model,
      }),
      setBaseline: (b) => { CAM.baseline = b; CAM.ref = b; CAM.refKind = b ? 'saved' : 'none'; camSaveBaseline(b); },
      startBase: baseToggle,
      advice: () => camAdvice(),
      draw: () => camDraw(),
      flags: () => ({ ...CAM.flag, list: camFlagList() }),
      /* 테스트 전용: 추론이 느린 기기를 흉내 낸다 — detectForVideo 가 ms 만큼 메인 스레드를 잡는다 */
      slowModel: (ms) => {
        const delay = Math.max(0, ms || 0);
        /* 느린 기기 흥내 — Worker가 있으면 멈추고 메인 스레드 모델로 바꾼다 */
        if (CAM.worker) camWorkerKill(); CAM.workerOk = false;
        CAM.lm = {
          detectForVideo: () => {
            const t0 = performance.now();
            while (performance.now() - t0 < delay) { /* 실제 추론처럼 동기로 잡아 둔다 */ }
            return { faceLandmarks: [] };
          },
          close: () => {},
        };
        CAM.model = 'ready'; CAM.modelErr = null; CAM.testModel = true;
        if (!CAM.on) { CAM.on = true; CAM.status = 'live'; CAM.virtual = true; camPaint(); }
        camLoopNext(0);
        return { delay };
      },
      /* 테스트 전용: 추론 시간만 보도록 실제 얼굴 결과를 비운다 */
      clearModel: () => { CAM.lm = null; if (CAM.worker) camWorkerKill(); CAM.model = 'none'; camPaint(); return true; },
      pos: () => ({ score: POS.score, band: POS.band, parts: POS.parts, top: $('posTopBar') ? !$('posTopBar').hidden : false, dot: $('posDot') ? !$('posDot').hidden : false }),
      smooth: () => (CAM.lmSm ? { n: CAM.lmSm.length, at: CAM.lmAt, sample: [1, 13, 14, 33, 152].map((i) => [+CAM.lmSm[i].x.toFixed(4), +CAM.lmSm[i].y.toFixed(4)]) } : null),
      /* 테스트 전용 — 같은 흔들림을 머리 점과 입술 점에 넣어 스무딩 강도를 비교 */
      smoothProbe: () => {
        const base = new Array(478).fill(0).map(() => ({ x: 0.5, y: 0.5, z: 0 }));
        const keep = CAM.lmSm;
        CAM.lmSm = null;
        camSmoothLm(base, performance.now());
        const out = [];
        for (let k = 0; k < 6; k++) {
          const lm = base.map((p, i) => ({ x: 0.5 + (i % 2 ? 0.001 : -0.001), y: 0.5 + (k % 2 ? 0.004 : -0.004), z: 0 }));
          const sm = camSmoothLm(lm, performance.now());
          out.push({ headRaw: +lm[10].y.toFixed(4), headSm: +sm[10].y.toFixed(4), lipRaw: +lm[13].y.toFixed(4), lipSm: +sm[13].y.toFixed(4) });
        }
        CAM.lmSm = keep;
        return out;
      },
      opacity: (v) => camOpacityApply(v, true),
      dotStyle: () => {
        const d = $('posDot') && $('posDot').querySelector('i');
        if (!d) return null;
        const cs = getComputedStyle(d);
        return { w: cs.width, h: cs.height, shadow: cs.boxShadow, hidden: $('posDot').hidden };
      },
    },
    hand: {
      toggle: (on) => { if (on === undefined) handToggleUI(); else if (on) handStart(); else handStop(); return HAND.on; },
      state: () => ({ on: HAND.on, ok: HAND.workerOk, err: HAND.err, gesture: HAND.gesture, lm: HAND.lm ? HAND.lm.length : 0, hits: HAND.hits, sent: HAND.sent, took: HAND.lastTook, cool: HAND.cool }),
      /* 테스트 전용 — 손 21점을 직접 넣어 제스처 판정·그리기·연결 동작을 검증한다 */
      inject: (pts) => {
        if (!HAND.workerOk) { HAND.workerOk = true; HAND.on = true; }
        const lm = pts.map((p) => ({ x: p[0], y: p[1], z: p[2] || 0 }));
        HAND.lm = lm;
        HAND.at = performance.now();
        const g = handGestureOf(lm);
        handGestureTick(g, HAND.at);
        handPaint();
        try { camDraw(); } catch (e) { /* ignore */ }
        return { gesture: g, state: HAND.gesture };
      },
      gestures: () => ({ palm: handGestureOf(HAND_SAMPLE.palm.map((p) => ({ x: p[0], y: p[1], z: 0 }))), thumb: handGestureOf(HAND_SAMPLE.thumb.map((p) => ({ x: p[0], y: p[1], z: 0 }))), v: handGestureOf(HAND_SAMPLE.v.map((p) => ({ x: p[0], y: p[1], z: 0 }))) }),
    },
    staff: {
      state: () => ({
        clef: STAFF.clef, clefUsed: STAFF.clefUsed, guide: STAFF.guide, target: STAFF.target,
        midi: STAFF.midi, cents: STAFF.cents, hz: +STAFF.hz.toFixed(1), breathT0: STAFF.breathT0,
        breath: $('staffBreath') ? $('staffBreath').textContent : '',
        note: $('staffNoteTxt') ? $('staffNoteTxt').textContent : '',
        memoKeys: Object.keys(STAFF.memo), end: $('staffEndBadge') ? !$('staffEndBadge').hidden : false,
        lamp: $('staffLamp') ? !$('staffLamp').hidden : false,
        memo: $('staffMemoTxt') ? $('staffMemoTxt').textContent : '',
        memoAll: JSON.parse(JSON.stringify(STAFF.memo)),
        clefBtn: $('staffClefBtn') ? $('staffClefBtn').textContent : '',
        /* v6.3 — 옥타브 검증용: 오선에 적힌 자리(diatonic)와 기준선 */
        writtenDiat: STAFF.midi == null ? null : staffSpell(staffWritten(STAFF.midi, STAFF.clefUsed), STAFF.dir < 0).diat,
        baseDiat: staffBaseDiat(STAFF.clefUsed),
        writtenLabel: STAFF.midi == null ? null : staffSpell(staffWritten(STAFF.midi, STAFF.clefUsed), false).label,
      }),
      clef: (m) => { STAFF.clef = ['auto', 'G', 'F', '8vb'].indexOf(m) >= 0 ? m : 'auto'; staffSaveOpt(); staffPaintHead(); staffDraw(); return STAFF.clef; },
      guide: (on) => { STAFF.guide = !!on; if (on && STAFF.target == null) staffSetTarget(staffDefaultTarget(), false); staffSaveOpt(); staffPaintHead(); staffDraw(); return STAFF.guide; },
      target: (m) => { staffSetTarget(m); return STAFF.target; },
      saveMemo: (memo) => { const i = $('staffMemoInput'); if (i) i.value = memo || ''; staffSaveNow(); return Object.keys(STAFF.memo); },
      redraw: () => { staffDraw(); return true; },
      /* 테스트 전용 — 프레이즈 종료를 강제해 끝음 처짐 배지를 확인 */
      free: (drop) => {
        const now = performance.now();
        STAFF.phrase = [];
        for (let k = 0; k < 10; k++) STAFF.phrase.push({ t: now - 900 + k * 60, cents: 6000 });
        for (let k = 0; k < 4; k++) STAFF.phrase.push({ t: now - 300 + k * 60, cents: 6000 - Math.abs(drop || 30) });
        staffEndPhrase(now + 1);
        staffPaintHead();
        return { end: $('staffEndBadge') ? !$('staffEndBadge').hidden : false, at: STAFF.endAt, drop: STAFF.endDrop };
      },
    },
    /* v6.3 — 입/코/두성·즉각 반응·옥타브 보정·코치 대화 진단 */
    paths: () => ({
      oral: PATHS.oral, nasal: PATHS.nasal, head: PATHS.head,
      nasalRaw: PATHS.nasalRaw, headRaw: PATHS.headRaw,
      dom: {
        oral: $('pbOral') ? $('pbOral').textContent : '',
        nasal: $('pbNasal') ? $('pbNasal').textContent : '',
        head: $('pbHead') ? $('pbHead').textContent : '',
      },
    }),
    react: () => {
      const box = $('laReact');
      return {
        hidden: box ? box.hidden : null,
        text: $('laReactTxt') ? $('laReactTxt').textContent : '',
        delta: $('laReactDelta') ? $('laReactDelta').textContent : '',
        width: $('laReactFill') ? $('laReactFill').style.width : '',
        cls: box ? (box.classList.contains('up') ? 'up' : box.classList.contains('down') ? 'down' : 'hold') : '',
        pct: REACT.pct == null ? null : Math.round(REACT.pct),
        fam: REACT.fam ? REACT.fam.fam : null,
        samples: REACT.hist.length,
        ticks: REACT.n || 0,
      };
    },
    oct: () => ({ fix: S.live.octFix || null, n: S.live.octFixedN || 0 }),
    octVerdict: (h) => octaveDownVerdict(h),
    chat: {
      ask: (q) => coach63Ask(q),
      say: (q) => { chat63Ask(q); return true; },
      open: () => { const b = $('btnChat63'); if (b && $('chat63') && $('chat63').hidden) b.click(); return $('chat63') ? !$('chat63').hidden : false; },
      copyText: () => coach63Data().copy,
      data: () => { const d = coach63Data(); return { has: d.has, note: d.note, nasal: d.nasal, nums: d.nums }; },
      ui: () => ({
        hidden: $('chat63') ? $('chat63').hidden : null,
        expanded: $('btnChat63') ? $('btnChat63').getAttribute('aria-expanded') : null,
        messages: Array.from(document.querySelectorAll('#chatLog .msg')).map((m) => ({ who: m.classList.contains('me') ? 'me' : 'co', text: m.textContent.slice(0, 240) })),
        chips: Array.from(document.querySelectorAll('#chatChips button')).map((b) => b.textContent.trim()),
      }),
    },
    selfLearn: {
      state: () => ({ n: SL.n, auto: SL.auto, good: SL.good, bad: SL.bad, tgt: { ...SL.tgt }, vow: JSON.parse(JSON.stringify(SL.vow)), badge: $('slBadge') ? $('slBadge').textContent : '' }),      good: () => SL.add('good'),
      bad: () => SL.reject(),
      reset: () => SL.reset(),
      targetMouth: () => SL.targetMouth(),
    },
    sls: {
      state: () => ({
        ratio: SLS.ratio == null ? null : +SLS.ratio.toFixed(3), cross: SLS.cross, style: SLS.style,
        leak: SLS.leak, press: SLS.press, flip: SLS.flip, hint: SLS.hint, drill: SLS.drill, narrow: SLS.narrow,
        texts: ['slsH2', 'slsF1', 'slsRatio', 'slsAdvice', 'slsMode'].map((id) => [id, $(id) ? $(id).textContent : '']),
      }),
      drill: (k) => { slsDrill(k); return { on: DRILL.on, key: DRILL.key, title: $('drillName') ? $('drillName').textContent : '' }; },
    },
    rec: {
      start: recStart,
      stop: recStop,
      clear: recClear,
      seek: recSeek,
    },
    piano: {
      start: () => pnStartRun(false),
      stop: () => pnStop('정지'),
      toggle: pnPlayToggle,
      set: (p) => {
        if (!p) return;
        if (p.pattern) PN.pattern = p.pattern;
        if (p.bpm) PN.bpm = p.bpm;
        if (typeof p.key === 'number') PN.key = pnClampKey(p.key);
        if (typeof p.autoUp === 'boolean') PN.autoUp = p.autoUp;
        if (typeof p.handsFree === 'boolean') PN.handsFree = p.handsFree;
        if (typeof p.vol === 'number') PN.vol = clamp(p.vol, 0, 1);
        txt('pnKey', pnKeyLabel());
        txt('pnVolRead', Math.round(PN.vol * 100) + '%');
        const b1 = $('pnAutoUp'); if (b1) b1.setAttribute('aria-pressed', PN.autoUp ? 'true' : 'false');
        const b2 = $('pnHandsFree'); if (b2) b2.setAttribute('aria-pressed', PN.handsFree ? 'true' : 'false');
        pnDraw();
      },
      state: () => ({
        on: PN.on, waiting: PN.waiting, key: PN.key, keyLabel: pnKeyLabel(), bpm: PN.bpm, pattern: PN.pattern,
        seq: PN.seq.slice(), stepDur: +PN.stepDur.toFixed(3), total: +PN.total.toFixed(2),
        elapsed: actx ? +(actx.currentTime - PN.t0).toFixed(2) : 0,
        run: PN.run, dir: PN.dir, nodes: PN.nodes.length, advance: PN.lastAdvance || null,
        target: $('pnTarget') ? $('pnTarget').textContent : '',
        mine: $('pnMine') ? $('pnMine').textContent : '',
        cents: $('pnCents') ? $('pnCents').textContent : '',
        step: $('pnStep') ? $('pnStep').textContent : '',
      }),
    },
    ver: {
      check: (manual) => verCheck(manual !== false),
      info: () => ({ web: VER.web, apk: VER.apk, latest: VER.latest, busy: VER.busy }),
    },
    fm: FM,
    render: (msg) => { if (msg) updToast(msg, false); },
    panel: (id, show) => { const el = $(id); if (el) el.hidden = !show; },
  };
}


/* ============================================================
   v4.3 실전 트레이너
   ① 프레이즈 끝음 진단  ② 5모음 균일화  ③ SOVT 비교  ④ 연습 1장 요약
   ============================================================ */
const VOW_ORDER = ['i', 'e', 'a', 'o', 'u'];
const VOW5 = { on: false, last: 0, buckets: null, result: null };
const SOVT = { phase: 0, t0: 0, a1: null, a2: null, timer: 0 };
const SESSION_TYPES = {
  head: '고개 들림', end: '프레이즈 끝 지지 하락', tension: '목 텐션 상승',
  ring: '광대 울림 약함', cheek: '광대 처짐', mouth: '입 가로 퍼짐', breath: '공기 샘',
};

/* ---------- ① 프레이즈 끝음(숨 풀림·피치 쳐짐) 진단 ---------- */
function windowMetrics(arr) {
  if (!arr || arr.length < 3) return null;
  const levels = arr.map((f) => f.level);
  const mean = levels.reduce((s, x) => s + x, 0) / levels.length;
  const cv = mean > 0 ? std(levels) / mean : 0;
  const f0s = arr.map((f) => f.f0);
  const mid = median(f0s);
  const rough = median(f0s.map((f) => Math.abs(1200 * Math.log2(f / (mid || f)))));
  return { score: Math.round(100 * clamp(1 - (cv - 0.08) / 0.30, 0, 1)), cv, rough };
}

function phraseEndScan(nowMs) {
  const L = S.live;
  if (!L.active || !L.frames.length) return;
  const last = L.frames[L.frames.length - 1];
  const vis = last.f0 > 0 && last.conf > 0.42;
  if (vis) {
    if (!L.runStart) L.runStart = last.t;
    L.runEnd = last.t;
    return;
  }
  if (!L.runStart) return;
  const dur = L.runEnd - L.runStart;
  if (dur < 1.5 || L.now - L.runEnd < 0.25) return;
  const end = L.runEnd;
  const start = Math.max(L.runStart, end - 1.25);
  const win = L.frames.filter((f) => f.t >= start && f.t <= end && f.f0 > 0);
  L.runStart = 0;
  if (win.length < 6) return;
  const q = Math.max(2, Math.floor(win.length / 3));
  const head = win.slice(0, q);
  const tail = win.slice(win.length - q);
  const f0a = median(head.map((f) => f.f0));
  const f0b = median(tail.map((f) => f.f0));
  if (!(f0a > 0) || !(f0b > 0)) return;
  const drift = 1200 * Math.log2(f0b / f0a);
  const ma = windowMetrics(head), mb = windowMetrics(tail);
  const ta = tensionOf(head, {}), tb = tensionOf(tail, {});
  const faceOk = CAM.on && performance.now() - CAM.faceAt < camFreshMs();
  const headUp = !!(faceOk && CAM.flag.pitch);
  const bits = [];
  if (drift <= -15) bits.push('음정 ' + Math.round(drift) + '¢ 쳐짐');
  if (ma && mb && mb.score <= ma.score - 12) bits.push('지지 ' + ma.score + '→' + mb.score + '점');
  if (headUp) bits.push('고개 들림');
  if (ta && tb && tb.score >= ta.score + 8) bits.push('텐션 ' + Math.round(ta.score) + '→' + Math.round(tb.score));
  /* 한 신호만으로는 끝음 판정을 하지 않는다: 음정 쳐짐(-15¢)이거나 두 가지가 함께 무너져야 */
  if (!bits.length || (drift > -15 && bits.length < 2)) return;
  L.lastPhraseEnd = {
    at: performance.now(), t: end, dur, drift, bits,
    note: f0b > 0 ? noteLabel(f0b) : '',
    text: '끝음에서 아포지오 버팀이 풀렸어요 · ' + bits.join(' · '),
    advice: '마지막 음 전에 숨을 다 내보내지 말고, 갈비를 옆으로 연 채 아랫배로 천천히 버티며 음을 줄이세요',
  };
  logSessionEvent('end', { advice: L.lastPhraseEnd.text }, L.lastPhraseEnd.note);
}

/* ---------- 세션 이벤트 기록 (요약용) ---------- */
function logSessionEvent(type, cand, noteOverride) {
  if (!S.session) S.session = { events: [] };
  const note = noteOverride || (AL.hz > 0 ? noteLabel(AL.hz) : '');
  const ev = S.session.events;
  const prev = ev[ev.length - 1];
  if (prev && prev.type === type && prev.note === note && performance.now() - prev.at < 900) return;
  ev.push({ type, note, hz: AL.hz, at: performance.now(), text: (cand && cand.advice) || '' });
  if (ev.length > 240) ev.shift();
}
function alertEventType(key) {
  if (key === 'cam-pitch') return 'head';
  if (key === 'cam-cheek') return 'cheek';
  if (key === 'cam-mouth') return 'mouth';
  if (key === 'pass-support' || key === 'support') return 'end';
  if (key === 'press' || key === 'tighten') return 'tension';
  if (key === 'breathy') return 'breath';
  if (key === 'ring' || key === 'pass-ring1' || key === 'pass-ring2') return 'ring';
  return null;
}

/* ---------- ② 5모음 균일화 ---------- */
function v5Reset() {
  VOW5.buckets = { i: [], e: [], a: [], o: [], u: [] };
  VOW5.result = null;
  VOW5.last = 0;
}
function v5Mount() {
  const list = $('v5List');
  if (!list) return;
  list.innerHTML = VOW_ORDER.map((k) => {
    const v = VOWELS[k];
    return '<li data-v="' + k + '"><b>' + v.sym + ' ' + v.kr + '</b><i><em></em></i><span>—</span></li>';
  }).join('');
  v5Reset();
}
function v5Start() {
  if (!S.live.active) startMic();
  v5Reset();
  VOW5.on = true;
  const st = $('v5Start'), sp = $('v5Stop');
  if (st) st.disabled = true;
  if (sp) sp.disabled = false;
  txt('v5Score', '측정 중…');
  txt('v5Msg', '한 호흡으로 [이 → 에 → 아 → 오 → 우]를 이어 불러 주세요. 모음이 바뀔 때마다 자동으로 잡습니다.');
  v5Render();
}
function v5Stop() {
  VOW5.on = false;
  const st = $('v5Start'), sp = $('v5Stop');
  if (st) st.disabled = false;
  if (sp) sp.disabled = true;
  v5Render(true);
}
function v5Tick(now) {
  if (!VOW5.on) return;
  if (now - VOW5.last < 150) return;
  VOW5.last = now;
  const L = S.live;
  if (!L.active || !L.frames.length) return;
  const f = L.frames[L.frames.length - 1];
  if (!f || !(f.f0 > 0) || !f.vkey || !VOW5.buckets[f.vkey]) return;
  if (L.now - f.t > 0.5) return;
  const faceOk = CAM.on && CAM.sm && performance.now() - CAM.faceAt < camFreshMs();
  VOW5.buckets[f.vkey].push({
    ring: f.ring != null && isFinite(f.ring) ? f.ring : null,
    mouth: faceOk ? CAM.sm.mouthRatio : null,
  });
  v5Render();
}
function v5Render(final) {
  const list = $('v5List');
  if (!list || !VOW5.buckets) return;
  const ringM = {}, mouthM = {};
  for (const k of VOW_ORDER) {
    const b = VOW5.buckets[k];
    const rs = b.map((r) => r.ring).filter((v) => v != null);
    const ms = b.map((r) => r.mouth).filter((v) => v != null);
    ringM[k] = rs.length >= 3 ? median(rs) : null;
    mouthM[k] = ms.length >= 3 ? median(ms) : null;
  }
  const ringVals = VOW_ORDER.map((k) => ringM[k]).filter((v) => v != null);
  const mouthVals = VOW_ORDER.map((k) => mouthM[k]).filter((v) => v != null);
  let score = null;
  if (ringVals.length >= 3) {
    const spread = Math.max.apply(null, ringVals) - Math.min.apply(null, ringVals);
    score = clamp(100 - spread * 8, 0, 100);
    if (mouthVals.length >= 3) {
      const mSpread = Math.max.apply(null, mouthVals) - Math.min.apply(null, mouthVals);
      score = clamp(score - mSpread * 55, 0, 100);
    }
    score = Math.round(score);
  }
  let weak = null;
  for (const k of VOW_ORDER) {
    if (ringM[k] == null) continue;
    if (!weak || ringM[k] < ringM[weak]) weak = k;
  }
  for (const li of list.querySelectorAll('li')) {
    const k = li.dataset.v;
    const v = ringM[k];
    const bar = li.querySelector('em');
    const lab = li.querySelector('span');
    if (bar) bar.style.width = v == null ? '0%' : (clamp((v + 18) / 18, 0, 1) * 100).toFixed(0) + '%';
    if (lab) lab.textContent = v == null ? (VOW5.on ? '…' : '—') : (v >= 0 ? '+' : '') + v.toFixed(1) + 'dB';
    li.classList.toggle('weak', !!weak && k === weak && ringVals.length >= 3);
  }
  txt('v5Score', score == null ? (VOW5.on ? '측정 중…' : '—') : score + '점' + (score >= 75 ? ' · 균일' : score >= 55 ? ' · 보통' : ' · 흔들림'));
  if (final || score != null) {
    if (score == null) {
      txt('v5Msg', '유효 발성이 적어요 · 마이크를 켜고 한 호흡에 다섯 모음을 이어 불러 주세요.');
    } else {
      const wv = weak ? VOWELS[weak] : null;
      const mv = Math.max.apply(null, ringVals) - Math.min.apply(null, ringVals);
      txt('v5Msg', (wv && mv > 2.5 ? '가장 흔들린 모음은 [' + wv.sym + ' ' + wv.kr + '] · ' : '')
        + '광대 링 편차 ' + mv.toFixed(1) + 'dB · '
        + (mv > 4.5 ? '입 모양을 조금 더 고정하고 허밍으로 공명 위치를 먼저 잡아 보세요'
          : mv > 2.5 ? '거의 고르게 유지됐어요 · 흔들린 모음만 허밍으로 한 번 더 확인해 보세요'
            : '다섯 모음 공명이 고르게 유지됐습니다'));
    }
  }
}

/* ---------- ③ SOVT 비교 ---------- */
function sovtMetrics(t0, t1) {
  const L = S.live;
  const win = L.frames.filter((f) => f.t >= t0 && f.t <= t1 && f.f0 > 0);
  if (win.length < 6) return null;
  const ten = tensionOf(win, {});
  const sup = supportOf(win);
  const hs = win.map((f) => f.h1h2).filter((v) => v != null);
  const rs = win.map((f) => f.ring).filter((v) => v != null && isFinite(v));
  return {
    tension: ten ? ten.score : null,
    support: sup ? sup.score : null,
    h1h2: hs.length >= 3 ? median(hs) : null,
    ring: rs.length >= 3 ? median(rs) : null,
    n: win.length,
  };
}
function sovtStepText(s) { txt('sovtStep', s); }
function sovtMark(step) {
  for (const i of [1, 2, 3]) {
    const li = $('sovtS' + i);
    if (!li) continue;
    li.classList.toggle('on', i === step);
    li.classList.toggle('done', step === 0 ? true : i < step);
  }
}
function sovtStart() {
  if (SOVT.phase) { sovtReset(); return; }
  if (!S.live.active) startMic();
  SOVT.phase = 1;
  SOVT.t0 = S.live.now;
  SOVT.a1 = null; SOVT.a2 = null;
  if (SOVT.timer) clearInterval(SOVT.timer);
  SOVT.timer = setInterval(sovtTick, 250);
  sovtStepText('① [아] 3초 측정 중…');
  for (const id of ['sovtV1', 'sovtV2', 'sovtV3']) txt(id, '—');
  txt('sovtDelta', '측정 중…');
  sovtMark(1);
}
function sovtReset() {
  if (SOVT.timer) clearInterval(SOVT.timer);
  SOVT.timer = 0; SOVT.phase = 0; SOVT.a1 = null; SOVT.a2 = null;
  sovtStepText('대기');
  sovtMark(0);
  for (const id of ['sovtV1', 'sovtV2', 'sovtV3']) txt(id, '—');
  txt('sovtDelta', '① → ③ 변화가 여기에 나옵니다.');
}
function sovtFmt(m) {
  if (!m) return '—';
  return '텐션 ' + (m.tension == null ? '—' : m.tension) + ' · 지지 ' + (m.support == null ? '—' : m.support);
}
function sovtTick() {
  const L = S.live;
  if (!L.active) {
    if (SOVT.timer) clearInterval(SOVT.timer);
    SOVT.timer = 0; SOVT.phase = 0;
    sovtStepText('마이크가 꺼졌어요');
    return;
  }
  const el = Math.max(0, L.now - SOVT.t0);
  if (SOVT.phase === 1) {
    sovtStepText('① [아] ' + Math.max(0, 3 - el).toFixed(1) + '초');
    txt('sovtV1', sovtFmt(sovtMetrics(SOVT.t0, L.now)));
    if (el >= 3) {
      SOVT.a1 = sovtMetrics(SOVT.t0, L.now);
      SOVT.phase = 2; SOVT.t0 = L.now;
      sovtMark(2);
    }
  } else if (SOVT.phase === 2) {
    const left = Math.max(0, 10 - el);
    sovtStepText('② 립트릴·허밍 ' + left.toFixed(0) + '초');
    txt('sovtV2', left > 0 ? left.toFixed(0) + '초 남음' : '완료');
    if (el >= 10) {
      SOVT.phase = 3; SOVT.t0 = L.now;
      sovtMark(3);
    }
  } else if (SOVT.phase === 3) {
    sovtStepText('③ 다시 [아] ' + Math.max(0, 3 - el).toFixed(1) + '초');
    txt('sovtV3', sovtFmt(sovtMetrics(SOVT.t0, L.now)));
    if (el >= 3) {
      SOVT.a2 = sovtMetrics(SOVT.t0, L.now);
      sovtFinish();
    }
  }
}
function sovtFinish() {
  if (SOVT.timer) clearInterval(SOVT.timer);
  SOVT.timer = 0; SOVT.phase = 0;
  sovtStepText('비교 완료');
  sovtMark(0);
  const a = SOVT.a1, b = SOVT.a2;
  const box = $('sovtDelta');
  if (!a || !b || !box) { txt('sovtDelta', '두 번의 [아] 측정이 모두 필요합니다 · 다시 시도해 주세요.'); return; }
  const bits = [];
  if (a.tension != null && b.tension != null) bits.push('목 텐션 ' + (b.tension - a.tension > 0 ? '+' : '') + Math.round(b.tension - a.tension) + '점');
  if (a.support != null && b.support != null) bits.push('지지 ' + (b.support - a.support > 0 ? '+' : '') + Math.round(b.support - a.support) + '점');
  if (a.ring != null && b.ring != null) bits.push('광대 링 ' + (b.ring - a.ring > 0 ? '+' : '') + (b.ring - a.ring).toFixed(1) + 'dB');
  if (a.h1h2 != null && b.h1h2 != null) bits.push('H1−H2 ' + (b.h1h2 - a.h1h2 > 0 ? '+' : '') + (b.h1h2 - a.h1h2).toFixed(1) + 'dB');
  const tDelta = a.tension != null && b.tension != null ? b.tension - a.tension : null;
  const better = tDelta == null ? null : tDelta <= -2 ? true : tDelta >= 2 ? false : null;
  box.innerHTML = '<b>① → ③</b> ' + (bits.join(' · ') || '—')
    + '<br><span class="' + (better === true ? 'up' : better === false ? 'down' : '') + '">'
    + (better === true ? '좋아졌어요 · 이 상태를 기억하고 바로 [아]로 다시 확인하세요'
      : better === false ? '아직 목이 조여 있어요 · 립트릴을 10초 한 번 더 하고 다시 측정해 보세요'
        : '텐션 변화는 거의 없었어요 · 허밍으로 광대 위치를 먼저 잡은 뒤 한 번 더 재 보세요') + '</span>';
}

/* ---------- ④ 연습 1장 요약 ---------- */
function maybeSessionSummary() {
  const L = S.live;
  const vis = L.frames.filter((f) => f.f0 > 0 && f.conf > 0.42);
  if (!vis.length) return;
  const dur = vis[vis.length - 1].t - vis[0].t;
  if (dur < 5) return;
  showSessionSummary(dur);
}
function sessionPrescription(type) {
  const map = {
    head: '고음에서 고개가 들리는 순간부터 잡기 — 거울을 정면에 두고 턱을 살짝 당긴 채, 갈비를 연 아포지오로 받치며 [아] 4박을 3번 불러 보세요.',
    end: '프레이즈 끝 1초를 버티기 — [오]로 4박 길게 부르고, 마지막 음에서 갈비가 접히지 않는지 손으로 확인하며 끝까지 버텨 보세요.',
    tension: '목 텐션 낮추기 — 립트릴 [브르르] 10초 → [아] 3초를 3번 반복하고, 텐션 수치가 60 아래로 내려오는지 보세요.',
    ring: '광대 공명 올리기 — [이]→[에]→[아]로 옮기며 2.5–3.5kHz 링이 0dB 근처로 유지되는지 확인하세요.',
    cheek: '윗볼 유지 — 웃는 입꼬리로 광대를 올린 채 [미] 3초를 반복하고 카메라 수치가 -10% 안쪽인지 보세요.',
    mouth: '입 세로 공간 만들기 — 거울로 입이 가로로 퍼지지 않는지 보며 [오]와 [아]를 번갈아 4박씩 불러 보세요.',
    breath: '공기 양 줄이기 — [우]로 성대를 가볍게 모아 4박, 숨소리가 새지 않는 지점을 찾아 보세요.',
  };
  return map[type] || '오늘 가장 안정적이었던 구간을 3번 반복해 몸에 기억시키고, 그 위에 한 음씩 올려 보세요.';
}
function showSessionSummary(dur) {
  const body = $('sumBody');
  const modal = $('sumModal');
  if (!body || !modal) return;
  const events = (S.session && S.session.events) || [];
  const byNote = {};
  for (const e of events) {
    const note = e.note || '중간 구간';
    const g = byNote[note] || (byNote[note] = { note, types: {}, count: 0 });
    g.types[e.type] = (g.types[e.type] || 0) + 1;
    g.count++;
  }
  const groups = Object.keys(byNote).map((k) => byNote[k]).sort((a, b) => b.count - a.count).slice(0, 2);
  const html = [];
  html.push('<div class="sum-item"><b>이번 연습 · 유효 발성 ' + dur.toFixed(1) + '초</b>'
    + '<span class="why">' + (events.length ? '기록된 신호 ' + events.length + '개' : '흔들린 신호 없이 안정적으로 지나갔어요') + '</span></div>');
  let topType = null;
  for (const g of groups) {
    const parts = [];
    let maxType = null, maxN = 0;
    for (const t in g.types) {
      parts.push(SESSION_TYPES[t] + ' ' + g.types[t] + '회');
      if (g.types[t] > maxN) { maxN = g.types[t]; maxType = t; }
    }
    if (!topType) topType = maxType;
    const why = maxType === 'head' ? '고개가 들리면 후두가 눌려 지지가 목으로 옮겨 갑니다'
      : maxType === 'end' ? '프레이즈 끝에서 갈비 확장이 먼저 풀리면 음정이 아래로 쳐집니다'
        : maxType === 'tension' ? '목으로 버티면 성대 접촉이 과해져 링이 깨집니다'
          : maxType === 'ring' ? '2.5–3.5kHz 광대 울림이 약해 소리가 퍼집니다'
            : '자세가 무너지면 공명 위치도 같이 흔들립니다';
    html.push('<div class="sum-item"><b>' + g.note + ' 구간 · ' + parts.join(' · ') + '</b>'
      + '<span class="why">' + why + '</span></div>');
  }
  if (!groups.length) {
    html.push('<div class="sum-item"><b>눈에 띄는 문제 패턴이 없어요</b><span class="why">같은 조건으로 한 단계 높은 음역에서 한 번 더 확인해 보세요.</span></div>');
  }
  html.push('<div class="sum-rx">내일 먼저: ' + sessionPrescription(topType) + '</div>');
  body.innerHTML = html.join('');
  modal.hidden = false;
}
function hideSessionSummary() {
  const modal = $('sumModal');
  if (modal) modal.hidden = true;
}


/* ============================================================
   v5.5 — 보이스 스튜디오 · 장르·지구력·반주·피로도 · 스테이지 HUD
   ────────────────────────────────────────────────────────────
   여기서 새로 나오는 수치(균일도·지구력·피로도·대칭·목 긴장·
   입안/혀·캘리브레이션)는 마이크 신호와 영상 랜드마크/픽셀에서
   계산한 '추정'입니다. 화면에도 항상 추정으로 표시합니다.
   첫 화면(카메라 + 네 수치 + 성대 단면 + 한 줄 처방)은 그대로 두고,
   새 도구는 모두 접기/펼치기 안에 넣어 정돈을 유지합니다.
   ============================================================ */
const V55_KEY = 'vtl.v55.v1';
const LYR55_KEY = 'vtl.lyrics.v1';

const GENRES55 = {
  opera: {
    kr: '오페라·성악', style: 'classical', band: [2500, 3500], cue: '가수 포먼트 2.5–3.5k',
    cq: [45, 65], vibRate: [4.5, 6.5], vibDep: [30, 90], palatal: 55,
    hint: '모음을 둥글게 좁혀(커버링) F1을 f0의 약 3배 안쪽에 두고, 2.5–3.5kHz 광대 울림을 유지합니다.',
  },
  musical: {
    kr: '뮤지컬 벨팅', style: 'belting', band: [2800, 4000], cue: '트웽·광대 링 2.8–4k',
    cq: [40, 62], vibRate: [4.0, 6.0], vibDep: [15, 60], palatal: 62,
    hint: 'F1을 조금 더 열어도 되지만 2.8–4kHz 트웽과 광대 링이 살아 있어야 합니다. H1−H2가 무너지면 목으로 미는 신호입니다.',
  },
  pop: {
    kr: '팝·발라드', style: 'belting', band: [2000, 3200], cue: '말하듯 자연스러운 2–3.2k',
    cq: [35, 55], vibRate: [4.5, 6.5], vibDep: [10, 45], palatal: 48,
    hint: '말하듯 편한 접촉과 자연스러운 비브라토를 씁니다. 과한 커버링보다 모음 명료도와 일정한 공기량이 우선입니다.',
  },
  crossover: {
    kr: '크로스오버', style: 'classical', band: [2400, 3400], cue: '성악 지지 + 밝은 2.4–3.4k',
    cq: [42, 60], vibRate: [4.5, 6.0], vibDep: [20, 70], palatal: 55,
    hint: '성악의 지지·커버링을 유지하면서 2.4–3.4kHz를 조금 더 밝게 씁니다. 마이크를 쓰므로 과한 압력은 피합니다.',
  },
};

const WARM55_STEPS = [
  { name: '턱 풀기', sec: 30, guide: '어금니를 살짝 벌린 채 턱을 천천히 좌우로 — 입안 공간은 그대로 유지합니다.' },
  { name: '립 트릴', sec: 45, guide: '입술을 가볍게 떨어 [브르르] — 편한 높이에서 5번, 숨은 일정하게.' },
  { name: '허밍', sec: 45, guide: '입을 다물고 [음~] — 코와 광대가 간질간질한 울림을 느끼며 내려갑니다.' },
  { name: '5음 스케일', sec: 60, guide: '[아]로 1-2-3-4-5-4-3-2-1 — 편한 키에서, 모음 형태를 유지합니다.' },
];

const ST55 = {
  tab: 'train',
  genre: 'opera',
  monitor: false,
  pnBase: 52,
  pnTrans: 0,
  lastTick: 0,
  lastPaint: 0,
  warm: { on: false, i: 0, t0: 0, done: [] },
  messa: { on: false, t0: 0, samples: [], dur: 12, result: null, last: 0, msg: '' },
  chord: { root: 58, mode: 'root', et: null, ji: null, note: '', ref: '' },
  endur: { runStart: 0, lastVoiced: 0, results: [], best: 0 },
  ribbon: { on: false, t0: 0, elapsed: 0, seq: [], step: 0.55, hist: [], good: 0, total: 0, base: 51 },
  best: null,
  cal: { floor: 0, gain: 1, at: 0, active: false, t0: 0, inDbs: [], levels: [], msg: '' },
  fatigue: { score: 0, label: '—', drop: null, jit: null, at: 0, rest: false },
  ghost: null,
  camFlags: { sym: true, neck: true, frame: true, mouth: true, ghost: false },
  lyrics: [],
};

/* ---------------- 작은 도우미 ---------------- */
function st55Canvas(id) {
  const cv = $(id);
  if (!cv) return null;
  if (cv.offsetParent === null) return null;   /* 접혀 있으면 그리지 않는다 */
  const sz = fitCanvas(cv);
  if (sz.w < 40 || sz.h < 26) return null;
  return { cv, g: cv.getContext('2d'), w: sz.w, h: sz.h };
}
function st55Tone(el, tone) {
  if (!el) return;
  el.classList.remove('good', 'warn', 'soft');
  if (tone) el.classList.add(tone);
}
function st55Beep(freq, dur, vol) {
  const ctx = ensureCtx();
  if (!ctx) return;
  try {
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = 'sine';
    o.frequency.value = freq || 880;
    g.gain.setValueAtTime(0.0001, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(vol || 0.05, ctx.currentTime + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + (dur || 0.12));
    o.connect(g); g.connect(ctx.destination);
    o.start(); o.stop(ctx.currentTime + (dur || 0.12) + 0.03);
  } catch (e) { /* ignore */ }
}
function st55Live() { return !!(S.live && S.live.active); }
function st55NowHz() {
  const ev = S.ev;
  if (AL && AL.hz > 0) return AL.hz;
  if (ev && ev.f0 > 0) return ev.f0;
  const L = S.live;
  const f = L.frames && L.frames.length ? L.frames[L.frames.length - 1] : null;
  return f && f.f0 > 0 ? f.f0 : 0;
}
function st55NowDb() {
  const L = S.live;
  let f = L.frames && L.frames.length ? L.frames[L.frames.length - 1] : null;
  if (!f || !(f.level > 0)) f = S.analysis ? frameAt(S.playhead) : null;
  if (!f || !(f.level > 0)) return null;
  return 20 * Math.log10(Math.max(1e-7, f.level));
}

/* ---------------- 저장/불러오기 ---------------- */
function st55Save() {
  try {
    localStorage.setItem(V55_KEY, JSON.stringify({
      genre: ST55.genre, monitor: ST55.monitor, pnTrans: ST55.pnTrans,
      camFlags: ST55.camFlags, cal: { floor: ST55.cal.floor, gain: ST55.cal.gain, at: ST55.cal.at },
      best: ST55.best ? { env: Array.from(ST55.best.env), binHz: ST55.best.binHz, cq: ST55.best.cq, nasal: ST55.best.nasal, vib: ST55.best.vib, at: ST55.best.at, note: ST55.best.note } : null,
    }));
  } catch (e) { /* storage unavailable */ }
}
function st55Load() {
  try {
    const raw = localStorage.getItem(V55_KEY);
    if (raw) {
      const p = JSON.parse(raw);
      if (p && GENRES55[p.genre]) ST55.genre = p.genre;
      if (p && typeof p.monitor === 'boolean') ST55.monitor = p.monitor;
      if (p && isFinite(p.pnTrans)) ST55.pnTrans = clamp(p.pnTrans, -12, 12);
      if (p && p.camFlags) Object.assign(ST55.camFlags, p.camFlags);
      if (p && p.cal && isFinite(p.cal.floor)) {
        ST55.cal.floor = p.cal.floor; ST55.cal.gain = clamp(p.cal.gain || 1, 0.4, 4); ST55.cal.at = p.cal.at || 0;
      }
      if (p && p.best && p.best.env && p.best.binHz) {
        ST55.best = {
          env: Float32Array.from(p.best.env), binHz: p.best.binHz,
          cq: p.best.cq, nasal: p.best.nasal, vib: p.best.vib || null,
          at: p.best.at, note: p.best.note || '',
        };
      }
    }
  } catch (e) { /* ignore */ }
  try {
    const ly = JSON.parse(localStorage.getItem(LYR55_KEY) || '[]');
    if (Array.isArray(ly)) ST55.lyrics = ly.filter((r) => r && typeof r.line === 'string').slice(0, 40)
      .map((r) => ({ line: r.line, memo: typeof r.memo === 'string' ? r.memo : '' }));
  } catch (e) { /* ignore */ }
  if (!ST55.lyrics.length) ST55.lyrics = [{ line: '', memo: '' }];
}

/* ---------------- 탭 ---------------- */
function st55SetTab(name) {
  ST55.tab = name;
  const map = { train: 'st55Train', chord: 'st55Chord', genre: 'st55Genre', memo: 'st55Memo' };
  const btn = { train: 'st55TabTrain', chord: 'st55TabChord', genre: 'st55TabGenre', memo: 'st55TabMemo' };
  for (const k in map) {
    const p = $(map[k]), b = $(btn[k]);
    if (p) p.hidden = k !== name;
    if (b) {
      b.classList.toggle('is-on', k === name);
      b.setAttribute('aria-selected', k === name ? 'true' : 'false');
    }
  }
  if (name === 'train') { messa55Draw(); }
  if (name === 'chord') { chord55Draw(); ribbon55Draw(); }
  if (name === 'memo') { rec55Draw(); }
}

/* ---------------- 장르 프리셋 ---------------- */
function st55Genre(key) {
  if (!GENRES55[key]) return;
  ST55.genre = key;
  const g = GENRES55[key];
  S.style = g.style;
  try { savePrefs(); } catch (e) { /* ignore */ }
  try { updateStyleUI(); updateTrUI(); } catch (e) { /* ignore */ }
  for (const b of document.querySelectorAll('#genre55Chips .tool-chip')) {
    const on = b.dataset.genre === key;
    b.classList.toggle('is-on', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  st55PaintGenre();
  st55Save();
  try { drawSpectrum(); } catch (e) { /* ignore */ }
}
function st55PaintGenre() {
  const g = GENRES55[ST55.genre] || GENRES55.opera;
  txt('genre55Badge', g.kr);
  txt('genre55Cq', g.cq[0] + '–' + g.cq[1] + '%');
  txt('genre55Vib', g.vibRate[0].toFixed(1) + '–' + g.vibRate[1].toFixed(1) + 'Hz · ' + g.vibDep[0] + '–' + g.vibDep[1] + '¢');
  txt('genre55Pal', g.palatal + '%');
  txt('genre55Band', (g.band[0] / 1000).toFixed(1).replace('.0', '') + '–' + (g.band[1] / 1000).toFixed(1).replace('.0', '') + 'k');
  txt('genre55Hint', g.hint);
}
function genre55Band() {
  const g = GENRES55[ST55.genre] || GENRES55.opera;
  return { lo: g.band[0], hi: g.band[1], cue: g.cue, kr: g.kr, cq: g.cq };
}
function genre55Cq() {
  const g = GENRES55[ST55.genre] || GENRES55.opera;
  return g.cq;
}

/* ---------------- 3분 워밍업 ---------------- */
function warm55ListPaint() {
  const el = $('warm55List');
  if (!el) return;
  el.innerHTML = WARM55_STEPS.map((s, i) => {
    const cls = ST55.warm.on && ST55.warm.i === i ? 'is-on' : (ST55.warm.done[i] ? 'is-done' : '');
    return '<li class="' + cls + '"><span>' + (i + 1) + '. ' + s.name + '</span><b>' + s.sec + 's</b></li>';
  }).join('');
}
function warm55Start() {
  ST55.warm = { on: true, i: 0, t0: performance.now(), done: [] };
  txt('warm55Badge', '진행 중');
  st55Beep(660, 0.1, 0.04);
  warm55Paint(true);
  warm55ListPaint();
}
function warm55Stop(msg) {
  ST55.warm.on = false;
  txt('warm55Badge', msg || '대기');
  if ($('warm55Bar')) $('warm55Bar').style.width = '0%';
  warm55ListPaint();
  if (!msg) txt('warm55Guide', '턱을 살짝 벌리고 천천히 좌우로 — 시작을 누르면 30초 → 45초 → 45초 → 60초로 자동 진행합니다.');
}
function warm55Paint(first) {
  const w = ST55.warm;
  const s = WARM55_STEPS[w.i] || WARM55_STEPS[0];
  const el = w.on ? (performance.now() - w.t0) / 1000 : 0;
  const left = Math.max(0, Math.ceil(s.sec - el));
  txt('warm55Step', s.name);
  txt('warm55Time', w.on ? left + 's' : s.sec + 's');
  if (first || w.on) txt('warm55Guide', s.guide);
  if ($('warm55Bar')) $('warm55Bar').style.width = (clamp(el / s.sec, 0, 1) * 100).toFixed(1) + '%';
}
function warm55Tick() {
  const w = ST55.warm;
  if (!w.on) return;
  const s = WARM55_STEPS[w.i];
  const el = (performance.now() - w.t0) / 1000;
  if (el >= s.sec) {
    w.done[w.i] = true;
    w.i++;
    if (w.i >= WARM55_STEPS.length) {
      ST55.warm.on = false;
      txt('warm55Badge', '완료');
      if ($('warm55Bar')) $('warm55Bar').style.width = '100%';
      txt('warm55Guide', '3분 워밍업을 마쳤습니다 · 이제 편한 [아]로 한 프레이즈 불러 보세요.');
      warm55ListPaint();
      st55Beep(990, 0.18, 0.05);
      return;
    }
    w.t0 = performance.now();
    st55Beep(880, 0.12, 0.05);
    warm55ListPaint();
  }
  warm55Paint(false);
}

/* ---------------- 메사 디 보체 ---------------- */
function messa55Start() {
  if (!st55Live()) {
    txt('messa55Badge', '마이크 필요');
    txt('messa55Range', '실시간 분석을 먼저 켜 주세요');
    return;
  }
  ST55.messa = { on: true, t0: performance.now(), samples: [], dur: 12, result: null, last: 0, msg: '' };
  txt('messa55Badge', 'pp→ff→pp 진행');
  txt('messa55Score', '—'); txt('messa55Range', '—'); txt('messa55Cents', '—'); txt('messa55Res', '—');
  messa55Draw();
}
function messa55Stop(msg) {
  ST55.messa.on = false;
  txt('messa55Badge', msg || '대기');
}
function messa55Sample(now, ev) {
  const m = ST55.messa;
  if (!m.on) return;
  if (now - m.last < 100) return;
  m.last = now;
  const hz = ev && ev.f0 > 0 ? ev.f0 : 0;
  const s = S.live.v5s;
  m.samples.push({
    t: (now - m.t0) / 1000,
    db: st55NowDb(),
    hz,
    cq: s ? s.cq : null,
    ring: ev && ev.band != null ? ev.band : null,
  });
  if (m.samples.length > 160) m.samples.shift();
}
function messa55Finish() {
  const m = ST55.messa;
  m.on = false;
  const xs = m.samples.filter((s) => s.db != null && isFinite(s.db));
  if (xs.length < 12) {
    txt('messa55Badge', '측정 부족');
    txt('messa55Range', '소리를 12초 내내 이어 주세요');
    messa55Draw();
    return;
  }
  const dbs = xs.map((s) => s.db);
  const mn = Math.min(...dbs), mx = Math.max(...dbs);
  const range = mx - mn;
  const norm = dbs.map((d) => (range > 1 ? (d - mn) / range : 0));
  let err = 0;
  for (let i = 0; i < norm.length; i++) {
    const ideal = Math.sin(Math.PI * (i / Math.max(1, norm.length - 1)));
    err += (norm[i] - ideal) * (norm[i] - ideal);
  }
  const rmse = Math.sqrt(err / norm.length);
  const uni = clamp(100 * (1 - rmse * 1.45), 0, 100);
  /* 음정 이탈: 전체 중앙값 대비 cent 흔들림 */
  const hs = xs.filter((s) => s.hz > 0).map((s) => s.hz);
  const med = hs.length ? median(hs) : 0;
  const cents = hs.length ? hs.map((h) => 1200 * Math.log2(h / med)) : [];
  const cAbs = cents.length ? median(cents.map((c) => Math.abs(c - median(cents)))) : null;
  const cRange = cents.length ? Math.max(...cents) - Math.min(...cents) : null;
  /* 접촉률 흔들림 = 공명 안정성 */
  const cqs = xs.filter((s) => s.cq != null).map((s) => s.cq);
  const cqSd = cqs.length > 3 ? std(cqs) : null;
  const res = cqSd == null ? null : clamp(100 - cqSd * 3.2, 0, 100);
  const pitchStab = cAbs == null ? 0 : clamp(100 - cAbs * 2.4, 0, 100);
  const score = Math.round(clamp(0.62 * uni + 0.22 * pitchStab + 0.16 * (res == null ? 60 : res), 0, 100));
  m.result = { score, uni, range, cAbs, cRange, res };
  txt('messa55Badge', '완료');
  txt('messa55Score', score + '%');
  txt('messa55Score', score + '%');
  st55Tone($('messa55Score'), score >= 75 ? 'good' : score >= 55 ? 'soft' : 'warn');
  txt('messa55Range', range.toFixed(1) + ' dB');
  txt('messa55Cents', cAbs == null ? '—' : '±' + cAbs.toFixed(1) + '¢');
  st55Tone($('messa55Cents'), cAbs == null ? null : cAbs <= 12 ? 'good' : cAbs <= 25 ? 'soft' : 'warn');
  txt('messa55Res', res == null ? '—' : Math.round(res) + '%');
  st55Tone($('messa55Res'), res == null ? null : res >= 70 ? 'good' : res >= 50 ? 'soft' : 'warn');
  messa55Draw();
}
function messa55Draw() {
  const c = st55Canvas('messa55Canvas');
  if (!c) return;
  const { g, w, h } = c;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.95)';
  g.fillRect(0, 0, w, h);
  const padL = 8, padR = 8, padT = 8, padB = 12;
  const IW = w - padL - padR, IH = h - padT - padB;
  g.strokeStyle = 'rgba(255,255,255,0.07)';
  g.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const x = padL + (i / 4) * IW;
    g.beginPath(); g.moveTo(x, padT); g.lineTo(x, padT + IH); g.stroke();
  }
  const m = ST55.messa;
  const dur = m.dur || 12;
  const xOf = (t) => padL + clamp(t / dur, 0, 1) * IW;
  const yDb = (db) => padT + (1 - clamp((db + 60) / 48, 0, 1)) * IH;
  /* 이상 곡선 (pp→ff→pp) */
  g.beginPath();
  for (let i = 0; i <= 60; i++) {
    const t = (i / 60) * dur;
    const v = Math.sin(Math.PI * (i / 60));
    const y = padT + (1 - v) * IH * 0.86 - padT * 0.2;
    i ? g.lineTo(xOf(t), y) : g.moveTo(xOf(t), y);
  }
  g.strokeStyle = 'rgba(255,255,255,0.28)';
  g.setLineDash([3, 3]);
  g.stroke();
  g.setLineDash([]);
  const xs = m.samples.filter((s) => s.db != null);
  if (xs.length > 1) {
    const dbs = xs.map((s) => s.db);
    const mn = Math.min(...dbs), mx = Math.max(...dbs);
    const range = Math.max(1, mx - mn);
    g.beginPath();
    xs.forEach((s, i) => {
      const y = padT + (1 - (s.db - mn) / range) * IH * 0.78 + IH * 0.05;
      i ? g.lineTo(xOf(s.t), y) : g.moveTo(xOf(s.t), y);
    });
    g.strokeStyle = 'rgba(94,234,212,0.95)';
    g.lineWidth = 2;
    g.stroke();
    /* 음정 이탈 ±cent를 아래쪽에 얇게 */
    const hs = xs.filter((s) => s.hz > 0);
    if (hs.length > 1) {
      const med = median(hs.map((s) => s.hz));
      g.beginPath();
      hs.forEach((s, i) => {
        const c2 = clamp(1200 * Math.log2(s.hz / med), -50, 50);
        const y = padT + IH - 2 - clamp((c2 + 50) / 100, 0, 1) * (IH * 0.22);
        i ? g.lineTo(xOf(s.t), y) : g.moveTo(xOf(s.t), y);
      });
      g.strokeStyle = 'rgba(147,197,253,0.85)';
      g.lineWidth = 1;
      g.stroke();
    }
    /* 접촉률 */
    const cqs = xs.filter((s) => s.cq != null);
    if (cqs.length > 1) {
      g.beginPath();
      cqs.forEach((s, i) => {
        const y = padT + IH - 2 - clamp(s.cq / 100, 0, 1) * (IH * 0.22);
        i ? g.lineTo(xOf(s.t), y) : g.moveTo(xOf(s.t), y);
      });
      g.strokeStyle = 'rgba(251,191,36,0.8)';
      g.lineWidth = 1;
      g.stroke();
    }
  }
  g.fillStyle = 'rgba(190,225,235,0.65)';
  g.font = '8px "JetBrains Mono", monospace';
  g.textAlign = 'left';
  g.fillText('pp', padL + 1, padT + 9);
  g.textAlign = 'center';
  g.fillText('ff', padL + IW / 2, padT + 9);
  g.textAlign = 'right';
  g.fillText('pp', padL + IW - 1, padT + 9);
  g.fillStyle = 'rgba(94,234,212,0.9)';
  g.textAlign = 'left';
  g.fillText('음량', padL + 1, padT + IH - 2);
}

/* ---------------- 한 호흡 지구력 ---------------- */
function endur55ListPaint() {
  const el = $('endur55List');
  if (!el) return;
  if (!ST55.endur.results.length) {
    el.innerHTML = '<li><span>아직 기록 없음 · 2초 이상 한 호흡으로 불러 보세요</span></li>';
    return;
  }
  el.innerHTML = ST55.endur.results.slice(-5).reverse().map((r) => (
    '<li><span>' + r.dur.toFixed(1) + '초 · ' + r.note + '</span><b>음정 ' + r.pitchKeep + '% · 접촉 ' + r.cqKeep + '%</b></li>'
  )).join('');
}
function endur55Finish(start, end) {
  const fs = S.live.frames;
  const arr = fs.filter((f) => f.t >= start && f.t <= end && f.f0 > 0 && f.voiced);
  const dur = end - start;
  if (dur < 2 || arr.length < 6) return;
  const last3 = arr.filter((f) => f.t >= end - 3);
  const use = last3.length >= 3 ? last3 : arr.slice(-Math.min(6, arr.length));
  const med = median(arr.map((f) => f.f0));
  const devs = use.map((f) => Math.abs(1200 * Math.log2((f.f0 || med) / med)));
  const jit = devs.length ? devs.reduce((a, b) => a + b, 0) / devs.length : 0;
  const lastMed = median(use.map((f) => f.f0));
  const drift = Math.abs(1200 * Math.log2((lastMed || med) / med));
  const pitchKeep = Math.round(clamp(100 - jit * 1.5 - Math.max(0, drift - 18) * 1.1, 0, 100));
  const cqAll = arr.filter((f) => f.cq != null).map((f) => f.cq);
  const cqLast = use.filter((f) => f.cq != null).map((f) => f.cq);
  const cqKeep = cqAll.length > 2 && cqLast.length > 1
    ? Math.round(clamp((median(cqLast) / Math.max(1, median(cqAll))) * 100, 0, 100))
    : 0;
  const note = noteLabel(med);
  const score = Math.round(0.6 * pitchKeep + 0.4 * (cqKeep || 60));
  ST55.endur.results.push({ dur, note, pitchKeep, cqKeep, score, at: Date.now() });
  if (ST55.endur.results.length > 20) ST55.endur.results.shift();
  if (dur > ST55.endur.best) ST55.endur.best = dur;
  txt('endur55Dur', dur.toFixed(1) + '초');
  txt('endur55Pitch', pitchKeep + '%');
  txt('endur55Cq', cqKeep ? cqKeep + '%' : '—');
  txt('endur55Best', ST55.endur.best.toFixed(1) + '초');
  st55Tone($('endur55Pitch'), pitchKeep >= 80 ? 'good' : pitchKeep >= 60 ? 'soft' : 'warn');
  st55Tone($('endur55Cq'), cqKeep >= 85 ? 'good' : cqKeep >= 65 ? 'soft' : 'warn');
  txt('endur55Badge', '방금 기록');
  endur55ListPaint();
}
function st55EndurFlush() {
  const E = ST55.endur;
  if (E.runStart && E.lastVoiced - E.runStart >= 1.8) {
    try { endur55Finish(E.runStart, E.lastVoiced); } catch (e) { /* ignore */ }
  }
  E.runStart = 0;
}
function endur55Tick() {
  if (!st55Live()) return;
  const fs = S.live.frames;
  if (!fs.length) return;
  const last = fs[fs.length - 1];
  const E = ST55.endur;
  if (last.voiced && last.f0 > 0) {
    if (!E.runStart) E.runStart = last.t;
    E.lastVoiced = last.t;
    const liveDur = last.t - E.runStart;
    if (liveDur > 0.4) {
      txt('endur55Dur', liveDur.toFixed(1) + '초 · 진행 중');
      txt('endur55Badge', '측정 중');
    }
    /* 30초를 넘기면 한 프레이즈로 끊고 새 구간으로 이어서 잰다 */
    if (liveDur >= 30) {
      try { endur55Finish(E.runStart, E.lastVoiced); } catch (e) { /* ignore */ }
      E.runStart = E.lastVoiced;
    }
  } else if (E.runStart && last.t - E.lastVoiced > 0.45) {
    const start = E.runStart;
    E.runStart = 0;
    try { endur55Finish(start, E.lastVoiced); } catch (e) { /* ignore */ }
  }
}

/* ---------------- 화음 인토네이션 튜너 ---------------- */
const CHORD55_JI = { 0: 0, 3: -15.64, 4: -13.69, 7: 1.96, 12: 0 };
const CHORD55_NAME = { 0: '근음', 3: '단3도', 4: '장3도', 7: '완전5도', 12: '옥타브' };
function chord55Tones() {
  const r = ST55.chord.root;
  if (ST55.chord.mode === 'maj') return [r, r + 4, r + 7, r + 12];
  if (ST55.chord.mode === 'min') return [r, r + 3, r + 7, r + 12];
  return [r, r + 12];
}
function chord55Tick() {
  const hz = st55NowHz();
  const badge = $('chord55Badge');
  if (!(hz > 0)) {
    ST55.chord.et = null; ST55.chord.ji = null;
    txt('chord55Note', '—'); txt('chord55Et', '—'); txt('chord55Ji', '—'); txt('chord55Ref', '—');
    if (badge) { badge.textContent = '대기'; badge.classList.add('ghost'); }
    chord55Draw();
    return;
  }
  const tones = chord55Tones();
  const m = freqToMidi(hz);
  let best = tones[0], bd = 1e9;
  for (const t of tones) { const d = Math.abs(m - t); if (d < bd) { bd = d; best = t; } }
  const target = midiToFreq(best);
  const et = 1200 * Math.log2(hz / target);
  const iv = ((best - ST55.chord.root) % 12 + 12) % 12;
  const jiOff = CHORD55_JI[iv] == null ? 0 : CHORD55_JI[iv];
  const ji = et - jiOff;
  ST55.chord.et = et; ST55.chord.ji = ji;
  const far = Math.abs(et) > 100;
  const jiCents = iv * 100 + jiOff;
  ST55.chord.note = noteLabel(hz) + (far ? ' · 근음을 내 음에' : ' → ' + noteLabel(target));
  ST55.chord.ref = (CHORD55_NAME[iv] || '근음') + ' · JI ' + jiCents.toFixed(1) + '¢' + (jiOff ? ' (ET ' + (jiOff > 0 ? '+' : '') + jiOff.toFixed(1) + '¢)' : '');
  txt('chord55Note', ST55.chord.note);
  txt('chord55Et', far ? '화음 밖 (' + (et >= 0 ? '+' : '') + Math.round(et) + '¢)' : (Math.abs(et) < 1 ? '±0' : (et >= 0 ? '+' : '') + et.toFixed(1)) + '¢');
  txt('chord55Ji', far ? '—' : (Math.abs(ji) < 1 ? '±0' : (ji >= 0 ? '+' : '') + ji.toFixed(1)) + '¢');
  txt('chord55Ref', ST55.chord.ref);
  st55Tone($('chord55Et'), far ? 'soft' : Math.abs(et) <= 10 ? 'good' : Math.abs(et) <= 25 ? 'soft' : 'warn');
  st55Tone($('chord55Ji'), far ? 'soft' : Math.abs(ji) <= 10 ? 'good' : Math.abs(ji) <= 25 ? 'soft' : 'warn');
  if (badge) {
    badge.textContent = far ? '화음 밖' : Math.abs(et) <= 10 ? '맞음' : et > 0 ? '샤프' : '플랫';
    badge.classList.remove('ghost');
  }
  chord55Draw();
}
function chord55Draw() {
  const c = st55Canvas('chord55Canvas');
  if (!c) return;
  const { g, w, h } = c;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.95)';
  g.fillRect(0, 0, w, h);
  const padL = 12, padR = 12;
  const IW = w - padL - padR;
  const cy = h * 0.52;
  const xOf = (cents) => padL + clamp((cents + 50) / 100, 0, 1) * IW;
  g.strokeStyle = 'rgba(255,255,255,0.10)';
  g.lineWidth = 1;
  for (let cts = -50; cts <= 50; cts += 10) {
    const x = xOf(cts);
    g.beginPath(); g.moveTo(x, cy - 10); g.lineTo(x, cy + 10); g.stroke();
    g.fillStyle = 'rgba(190,225,235,0.45)';
    g.font = '7.5px "JetBrains Mono", monospace';
    g.textAlign = 'center';
    g.fillText((cts > 0 ? '+' : '') + cts, x, cy + 22);
  }
  g.fillStyle = 'rgba(94,234,212,0.07)';
  g.fillRect(xOf(-10), cy - 18, xOf(10) - xOf(-10), 36);
  g.strokeStyle = 'rgba(94,234,212,0.35)';
  g.setLineDash([2, 3]);
  g.beginPath(); g.moveTo(xOf(-10), cy - 24); g.lineTo(xOf(-10), cy + 16); g.moveTo(xOf(10), cy - 24); g.lineTo(xOf(10), cy + 16); g.stroke();
  g.setLineDash([]);
  const et = ST55.chord.et, ji = ST55.chord.ji;
  if (et != null) {
    const xe = xOf(clamp(et, -50, 50));
    g.fillStyle = '#5eead4';
    g.beginPath(); g.moveTo(xe, cy - 12); g.lineTo(xe - 4, cy - 20); g.lineTo(xe + 4, cy - 20); g.closePath(); g.fill();
    g.strokeStyle = '#5eead4';
    g.lineWidth = 2;
    g.beginPath(); g.moveTo(xe, cy - 26); g.lineTo(xe, cy + 26); g.stroke();
  }
  if (ji != null) {
    const xj = xOf(clamp(ji, -50, 50));
    g.strokeStyle = 'rgba(251,191,36,0.9)';
    g.lineWidth = 2;
    g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(xj, cy - 22); g.lineTo(xj, cy + 22); g.stroke();
    g.setLineDash([]);
    g.fillStyle = 'rgba(251,191,36,0.95)';
    g.beginPath(); g.arc(xj, cy + 14, 2.6, 0, TAU); g.fill();
  }
  g.fillStyle = 'rgba(94,234,212,0.9)';
  g.font = '600 8px Pretendard, system-ui, sans-serif';
  g.textAlign = 'left';
  g.fillText('ET', padL, 10);
  g.fillStyle = 'rgba(251,191,36,0.9)';
  g.fillText('JI', padL + 19, 10);
  g.fillStyle = 'rgba(190,225,235,0.5)';
  g.textAlign = 'right';
  g.fillText('−50¢', w - padR, 10);
  g.textAlign = 'left';
  g.fillText('+50¢', padL, h - 3);
}

/* ---------------- 피치 리본 ---------------- */
const RIB55_STEPS = [0, 2, 4, 5, 7, 5, 4, 2, 0];
function ribbon55Start() {
  const base = Math.round(freqToMidi(voiceType().primoC || 233)) - 7;
  const sel = $('ribbon55Tempo');
  const step = sel ? parseFloat(sel.value) || 0.55 : 0.55;
  ST55.ribbon = {
    on: true, t0: performance.now(), elapsed: 0, base,
    seq: RIB55_STEPS.map((s) => base + s), step, hist: [], good: 0, total: 0,
  };
  txt('ribbon55Badge', '진행 중');
  ribbon55Draw();
}
function ribbon55Stop(msg) {
  const r = ST55.ribbon;
  if (r.on) r.elapsed = (performance.now() - r.t0) / 1000;
  r.on = false;
  txt('ribbon55Badge', msg || '대기');
  if (r.total) txt('ribbon55Score', Math.round((r.good / r.total) * 100) + '%');
  ribbon55Draw();
}
function ribbon55Tick() {
  const r = ST55.ribbon;
  if (!r.on) return;
  r.elapsed = (performance.now() - r.t0) / 1000;
  const idx = Math.floor(r.elapsed / r.step);
  if (idx >= r.seq.length) {
    ribbon55Stop('완료');
    const pct = r.total ? Math.round((r.good / r.total) * 100) : 0;
    txt('ribbon55Score', pct + '%');
    st55Tone($('ribbon55Score'), pct >= 80 ? 'good' : pct >= 60 ? 'soft' : 'warn');
    st55Beep(990, 0.16, 0.05);
    return;
  }
  const target = midiToFreq(r.seq[idx]);
  const hz = st55NowHz();
  txt('ribbon55Target', noteLabel(target));
  txt('ribbon55Mine', hz > 0 ? noteLabel(hz) : '—');
  txt('ribbon55Step', (idx + 1) + ' / ' + r.seq.length);
  if (hz > 0) {
    const cts = 1200 * Math.log2(hz / target);
    r.hist.push({ t: r.elapsed, hz });
    if (r.hist.length > 400) r.hist.shift();
    if (Math.abs(cts) < 900) {
      r.total++;
      if (Math.abs(cts) <= 50) r.good++;
      txt('ribbon55Score', Math.round((r.good / Math.max(1, r.total)) * 100) + '%');
    }
  }
  ribbon55Draw();
}
function ribbon55Draw() {
  const c = st55Canvas('ribbon55Canvas');
  if (!c) return;
  const { g, w, h } = c;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.95)';
  g.fillRect(0, 0, w, h);
  const r = ST55.ribbon;
  const seq = r.seq.length ? r.seq : RIB55_STEPS.map((s) => (r.base || 51) + s);
  const step = r.step || 0.55;
  const total = seq.length * step;
  const el = r.on ? (performance.now() - r.t0) / 1000 : (r.elapsed || 0);
  const win = 5.5;
  const t0v = Math.max(0, el - 1.4);
  const padL = 6, padR = 6, padT = 8, padB = 8;
  const IW = w - padL - padR, IH = h - padT - padB;
  const xOf = (t) => padL + ((t - t0v) / win) * IW;
  const lo = Math.min(...seq) - 2, hi = Math.max(...seq) + 2;
  const yOf = (m) => padT + (1 - clamp((m - lo) / Math.max(1, hi - lo), 0, 1)) * IH;
  /* 목표 리본 */
  g.lineWidth = Math.max(8, IH * 0.22);
  g.strokeStyle = 'rgba(94,234,212,0.13)';
  g.lineCap = 'round';
  for (let i = 0; i < seq.length; i++) {
    const xa = xOf(i * step), xb = xOf((i + 1) * step);
    if (xb < padL || xa > w - padR) continue;
    const y = yOf(seq[i]);
    g.beginPath(); g.moveTo(Math.max(padL, xa), y); g.lineTo(Math.min(w - padR, xb), y); g.stroke();
  }
  g.strokeStyle = 'rgba(94,234,212,0.55)';
  g.lineWidth = 1.4;
  for (let i = 0; i < seq.length; i++) {
    const xa = xOf(i * step), xb = xOf((i + 1) * step);
    const y = yOf(seq[i]);
    g.beginPath(); g.moveTo(xa, y); g.lineTo(xb, y); g.stroke();
  }
  /* 내 F0 궤적 */
  if (r.hist.length > 1) {
    g.beginPath();
    let first = true;
    for (const p of r.hist) {
      if (p.t < t0v - 0.02) continue;
      const x = xOf(p.t);
      if (x < padL || x > w - padR) continue;
      const y = yOf(freqToMidi(p.hz));
      if (first) { g.moveTo(x, y); first = false; } else g.lineTo(x, y);
    }
    g.strokeStyle = 'rgba(147,197,253,0.95)';
    g.lineWidth = 2;
    g.stroke();
  }
  /* 플레이헤드 */
  const px = xOf(el);
  if (px >= padL && px <= w - padR) {
    g.strokeStyle = 'rgba(251,191,36,0.85)';
    g.lineWidth = 1.2;
    g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(px, padT); g.lineTo(px, padT + IH); g.stroke();
    g.setLineDash([]);
  }
  /* 오차 띠 표시 */
  const idx = Math.floor(el / step);
  if (idx < seq.length) {
    const target = midiToFreq(seq[idx]);
    const hz = st55NowHz();
    if (hz > 0) {
      const cts = 1200 * Math.log2(hz / target);
      g.fillStyle = Math.abs(cts) <= 50 ? 'rgba(52,211,153,0.95)' : 'rgba(251,146,60,0.95)';
      g.font = '700 9px "JetBrains Mono", monospace';
      g.textAlign = 'left';
      g.fillText((cts >= 0 ? '+' : '') + Math.round(cts) + '¢', padL + 2, h - 2);
    }
  }
}

/* ---------------- 베스트 테이크 비교 ---------------- */
function st55SaveBest() {
  const L = S.live;
  if (!L.specAvg || !L.specAvgBinHz) {
    txt('best55Badge', '먼저 소리를 내 주세요');
    return;
  }
  const s = L.v5s;
  const vb = L.summary && L.summary.vib ? L.summary.vib : null;
  ST55.best = {
    env: Float32Array.from(L.specAvg),
    binHz: L.specAvgBinHz,
    cq: s ? s.cq : null,
    nasal: s ? s.nasal : null,
    vib: vb ? { rate: vb.rate, depth: vb.depth } : null,
    at: Date.now(),
    note: st55NowHz() > 0 ? noteLabel(st55NowHz()) : '',
  };
  st55Save();
  st55PaintBest();
  try { drawSpectrum(); } catch (e) { /* ignore */ }
}
function st55PaintBest() {
  const b = ST55.best;
  const box = $('bestCmp55');
  if (!box) return;
  if (!b) {
    box.hidden = true;
    txt('best55Badge', '없음');
    txt('best55Cq', '—'); txt('best55Nas', '—'); txt('best55Vib', '—'); txt('best55At', '—');
    return;
  }
  box.hidden = false;
  txt('best55Badge', '저장됨');
  txt('best55Cq', b.cq == null ? '—' : Math.round(b.cq) + '%');
  txt('best55Nas', b.nasal == null ? '—' : Math.round(b.nasal) + '%');
  txt('best55Vib', b.vib ? b.vib.rate.toFixed(1) + 'Hz · ±' + Math.round(b.vib.depth) + '¢' : '—');
  const d = new Date(b.at);
  const p2 = (n) => (n < 10 ? '0' : '') + n;
  txt('best55At', p2(d.getMonth() + 1) + '/' + p2(d.getDate()) + ' ' + p2(d.getHours()) + ':' + p2(d.getMinutes()) + (b.note ? ' · ' + b.note : ''));
  const s = S.live.v5s;
  if (s) {
    const dc = Math.round(s.cq - (b.cq == null ? s.cq : b.cq));
    const dn = Math.round(s.nasal - (b.nasal == null ? s.nasal : b.nasal));
    const el = $('bcCq55'), eN = $('bcNas55'), eV = $('bcVib55');
    if (el) {
      el.textContent = 'CQ ' + (dc >= 0 ? '+' : '') + dc + '%p';
      el.className = 'bc ' + (Math.abs(dc) <= 5 ? 'good' : 'warn');
    }
    if (eN) {
      eN.textContent = '비음 ' + (dn >= 0 ? '+' : '') + dn + '%p';
      eN.className = 'bc ' + (dn <= 0 ? 'good' : 'warn');
    }
    if (eV) {
      const vb = S.live.summary && S.live.summary.vib ? S.live.summary.vib : null;
      eV.textContent = '비브라토 ' + (vb ? '±' + Math.round(vb.depth) + '¢' : '—');
      eV.className = 'bc';
    }
  }
}
function st55DrawBest(g, m) {
  const b = ST55.best;
  if (!b || !b.env || !b.binHz) return;
  const env = b.env;
  g.beginPath();
  let first = true;
  for (let x = 0; x <= m.IW; x++) {
    const f = m.fMin * Math.pow(m.fMax / m.fMin, x / m.IW);
    const bi = clamp(Math.round(f / b.binHz), 1, env.length - 2);
    const y = m.yOf(env[bi]);
    if (first) { g.moveTo(m.padL + x, y); first = false; } else g.lineTo(m.padL + x, y);
  }
  g.strokeStyle = 'rgba(251,191,36,0.85)';
  g.lineWidth = 1.6;
  g.setLineDash([5, 4]);
  g.stroke();
  g.setLineDash([]);
  g.fillStyle = 'rgba(251,191,36,0.9)';
  g.font = '600 8px Pretendard, system-ui, sans-serif';
  g.textAlign = 'right';
  g.fillText('베스트 테이크', m.padL + m.IW - 2, m.padT + 10);
}

/* ---------------- 방·마이크 캘리브레이션 ---------------- */
function cal55Start() {
  if (!st55Live()) {
    txt('cal55Msg', '실시간 분석을 먼저 켜 주세요 · 켠 뒤 2초간 평상시 볼륨으로 [아]—');
    return;
  }
  ST55.cal.active = true;
  ST55.cal.t0 = performance.now();
  ST55.cal.inDbs = [];
  ST55.cal.levels = [];
  txt('cal55State', '측정 중…');
  txt('cal55Msg', '2초간 평상시 볼륨으로 [아]— 하고 이어 불러 주세요…');
}
function cal55Tick(nowIn) {
  const c = ST55.cal;
  if (!c.active) return;
  const now = performance.now();
  const L = S.live;
  if (L.inDb != null && isFinite(L.inDb)) c.inDbs.push(L.inDb);
  const f = L.frames && L.frames.length ? L.frames[L.frames.length - 1] : null;
  if (f && f.voiced && f.level > 0) c.levels.push(f.level);
  if (now - c.t0 < 2400) return;
  c.active = false;
  if (c.inDbs.length < 3) {
    txt('cal55State', '다시 시도');
    txt('cal55Msg', '소리가 거의 들어오지 않았어요 · 마이크를 확인하고 다시 눌러 주세요');
    return;
  }
  const sorted = c.inDbs.slice().sort((a, b) => a - b);
  const floorDb = sorted[Math.floor(sorted.length * 0.2)];
  const floor = Math.pow(10, floorDb / 20);
  const medLevels = c.levels.length ? median(c.levels) : 0;
  const rawMed = medLevels / Math.max(0.2, (L.inputGain || 1));
  const gain = rawMed > 1e-4 ? clamp(0.06 / rawMed, 0.4, 4) : 1;
  /* floor는 보정 전 게인으로 잰 값이라, 새 게인 기준으로 환산해 둔다 */
  const oldGain = L.inputGain || 1;
  c.floor = clamp(floor * (gain / oldGain) * 0.9, 1e-5, 0.02);
  c.gain = gain;
  c.at = Date.now();
  st55ApplyCal();
  st55Save();
  txt('cal55State', '보정됨');
  txt('cal55Floor', Math.round(20 * Math.log10(Math.max(1e-7, c.floor))) + ' dB');
  txt('cal55Gain', '×' + c.gain.toFixed(2));
  txt('cal55Msg', '보정 완료 · 배경 소음 바닥과 입력 게인을 이 기기에 기억합니다 (' + (c.gain >= 1 ? '입력이 작아' : '입력이 커서') + ' ×' + c.gain.toFixed(2) + ')');
}
function st55ApplyCal() {
  const L = S.live;
  if (ST55.cal.floor > 0) L.noiseFloor = clamp(ST55.cal.floor, 1e-5, 0.02);
  L.gateMul = 2.2;
  L.inputGain = clamp(ST55.cal.gain || 1, 0.4, 4);
}

/* ---------------- 이어폰 모니터링 ---------------- */
let MON55 = null;
function st55MonitorAttach() {
  st55ApplyCal();
  const L = S.live;
  if (!st55Live() || !actx || !L.lp) return;
  try {
    if (!MON55) {
      const out = actx.createGain();
      out.gain.value = 0;
      const eq = actx.createBiquadFilter();
      eq.type = 'peaking';
      eq.frequency.value = 3000;
      eq.Q.value = 1.15;
      eq.gain.value = 4.5;
      L.lp.connect(eq);
      eq.connect(out);
      out.connect(actx.destination);
      MON55 = { out, eq };
    }
    MON55.out.gain.value = ST55.monitor ? 0.85 : 0;
  } catch (e) { MON55 = null; }
}
function st55MonitorDetach() { MON55 = null; }
function st55MonitorToggle(on) {
  ST55.monitor = !!on;
  const b = $('mon55Toggle');
  if (b) { b.setAttribute('aria-pressed', ST55.monitor ? 'true' : 'false'); b.classList.toggle('is-on', ST55.monitor); }
  txt('mon55Badge', ST55.monitor ? '켜짐' : '꺼짐');
  const st = $('mon55State');
  if (st) {
    st.textContent = ST55.monitor ? '켜짐 · 3kHz +4.5dB' : '꺼짐 · 기본';
    st.className = ST55.monitor ? 'good' : '';
  }
  if (!st55Live()) {
    txt('cal55Msg', ST55.monitor ? '실시간 분석을 켜면 이어폰으로 내 울림이 들립니다 · 스피커에서는 하울링에 주의하세요' : '모니터링은 이어폰에서 내 울림만 또렷하게 들려 줍니다.');
    st55Save();
    return;
  }
  st55MonitorAttach();
  txt('cal55Msg', ST55.monitor
    ? '🎧 모니터링 켜짐 · 이어폰에서 2.5–3.5kHz 가수 포먼트가 +4.5dB로 들립니다'
    : '모니터링 꺼짐 · 이어폰에서만 켜세요(스피커는 하울링 위험)');
  st55Save();
}

/* ---------------- 성대 피로도 ---------------- */
function fatigue55Tick(now) {
  if (now - (ST55.fatigue.at || 0) < 1800) return;
  ST55.fatigue.at = now;
  const L = S.live;
  const box = $('fatigue55Badge');
  const core = $('fatigueBadge55');
  if (!st55Live() || !L.frames.length) {
    if (box) { box.textContent = '—'; box.classList.add('ghost'); box.classList.remove('tone-warn'); }
    if (core) { core.textContent = '피로도 —'; core.classList.add('ghost'); st55Tone(core, null); }
    txt('fatigue55Bar', '');
    const bar = $('fatigue55Bar');
    if (bar) { bar.style.width = '0%'; bar.className = ''; }
    txt('fatigue55Min', '—'); txt('fatigue55Hnr', '—'); txt('fatigue55Jit', '—'); txt('fatigue55Msg', '실시간 분석을 켜면 세션 누적 피로를 봅니다');
    return;
  }
  const mins = (performance.now() - (L.t0 || performance.now())) / 60000;
  const voiced = L.frames.filter((f) => f.voiced && f.h1h2 != null);
  const recent = voiced.filter((f) => f.t > L.now - 12);
  const base = voiced.filter((f) => f.t > L.now - 95 && f.t < L.now - 45);
  const hnrNow = recent.length >= 4 ? median(recent.map((f) => f.h1h2)) : null;
  const hnrBase = base.length >= 4 ? median(base.map((f) => f.h1h2)) : null;
  const drop = hnrNow != null && hnrBase != null ? hnrBase - hnrNow : null;
  const ten = S.ev && S.ev.tension ? S.ev.tension : null;
  const jit = ten ? ten.jitter : null;
  const shim = ten ? ten.shim : null;
  let score = 0;
  score += clamp((mins - 6) / 44, 0, 1) * 46;
  if (drop != null) score += clamp(drop / 8, 0, 1) * 22;
  if (jit != null) score += clamp((jit - 24) / 26, 0, 1) * 18;
  if (shim != null) score += clamp((shim - 0.22) / 0.35, 0, 1) * 14;
  score = Math.round(clamp(score, 0, 100));
  let label = '정상';
  let cls = '';
  if (score >= 72) { label = '휴식 권장'; cls = 'warn'; }
  else if (score >= 50) { label = '주의 · 쉬어가기'; cls = 'soft'; }
  else if (score >= 30) { label = '조금 피로'; cls = 'soft'; }
  ST55.fatigue.score = score;
  ST55.fatigue.label = label;
  ST55.fatigue.drop = drop;
  ST55.fatigue.jit = jit;
  if (box) {
    box.textContent = label;
    box.classList.remove('ghost');
    st55Tone(box, cls === 'warn' ? 'warn' : cls === 'soft' ? 'soft' : 'good');
  }
  if (core) {
    core.textContent = '피로 ' + label;
    core.classList.remove('ghost');
    st55Tone(core, cls === 'warn' ? 'warn' : cls === 'soft' ? 'soft' : 'good');
  }
  const bar = $('fatigue55Bar');
  if (bar) {
    bar.style.width = score + '%';
    bar.className = cls;
  }
  txt('fatigue55Min', mins < 1 ? '1분 미만' : mins.toFixed(1) + '분');
  txt('fatigue55Hnr', drop == null ? '—' : (drop >= 0 ? '−' : '+') + Math.abs(drop).toFixed(1) + ' dB');
  txt('fatigue55Jit', jit == null ? '—' : '±' + Math.round(jit) + '¢ · ' + Math.round((shim || 0) * 100) + '%');
  txt('fatigue55Msg', score >= 72 ? '5분 쉬고 물을 마시세요' : score >= 50 ? '한 곡 쉬고 다시' : score >= 30 ? '프레이즈 사이 숨 고르기' : '괜찮아요');
  const badge2 = $('fatigue55Badge');
  if (badge2) st55Tone(badge2, cls === 'warn' ? 'warn' : cls === 'soft' ? 'soft' : 'good');
}

/* ---------------- 스테이지 HUD ---------------- */
function hud55Toggle(on) {
  const box = $('stageHud55');
  if (!box) return;
  const show = on === undefined ? box.hidden : !!on;
  box.hidden = !show;
  document.body.classList.toggle('hud55-on', show);
  const b = $('btnHud55');
  if (b) {
    b.setAttribute('aria-pressed', show ? 'true' : 'false');
    b.classList.toggle('is-active', show);
  }
  hud55Paint();
}
function hud55Paint() {
  const box = $('stageHud55');
  if (!box || box.hidden) return;
  const hz = st55NowHz();
  const ev = S.ev;
  txt('shNote', hz > 0 ? noteLabel(hz) : '—');
  let cents = null;
  if (hz > 0) cents = Math.round(1200 * Math.log2(hz / midiToFreq(Math.round(freqToMidi(hz)))));
  txt('shCents', cents == null ? '—' : (cents >= 0 ? '+' : '') + cents + '¢');
  const s = S.live.v5s;
  const fresh = s && S.live.v5At && performance.now() - S.live.v5At < 1500;
  txt('shCq', fresh ? Math.round(s.cq) + '%' : '—');
  txt('shNas', fresh ? Math.round(s.nasal) + '%' : '—');
  const db = st55NowDb();
  txt('shDb', db == null ? '—' : Math.round(db) + ' dB');
  const fr55 = S.analysis ? frameAt(S.playhead) : null;
  if (db == null && fr55 && fr55.level > 0) txt('shDb', Math.round(20 * Math.log10(Math.max(1e-7, fr55.level))) + ' dB');
  let rx = '';
  if (DRILL.lastItems && DRILL.lastItems.length) rx = DRILL.lastItems[0].title + ' · ' + DRILL.lastItems[0].cue;
  else if (ev && ev.f0 > 0) rx = coachLine(ev).text;
  if (!rx) rx = '실시간 분석을 켜고 소리를 내면 한 줄 처방이 큼직하게 나옵니다';
  txt('shRx', rx.length > 120 ? rx.slice(0, 118) + '…' : rx);
}

/* ---------------- 가사·아리아 메모장 ---------------- */
function lyric55Render() {
  const box = $('lyric55Rows');
  if (!box) return;
  box.innerHTML = '';
  ST55.lyrics.forEach((row, i) => {
    const d = document.createElement('div');
    d.className = 'lyric55-row';
    const a = document.createElement('input');
    a.type = 'text'; a.value = row.line || ''; a.placeholder = '구절 · 예: Nel…';
    a.setAttribute('aria-label', '가사 구절 ' + (i + 1));
    a.addEventListener('input', () => { ST55.lyrics[i].line = a.value; });
    const b = document.createElement('input');
    b.type = 'text'; b.value = row.memo || ''; b.placeholder = '메모 · 예: 연구개 들기';
    b.setAttribute('aria-label', '메모 ' + (i + 1));
    b.addEventListener('input', () => { ST55.lyrics[i].memo = b.value; });
    const x = document.createElement('button');
    x.type = 'button'; x.className = 'del'; x.textContent = '✕'; x.setAttribute('aria-label', '구절 ' + (i + 1) + ' 지우기');
    x.addEventListener('click', () => {
      ST55.lyrics.splice(i, 1);
      if (!ST55.lyrics.length) ST55.lyrics.push({ line: '', memo: '' });
      lyric55Render();
    });
    d.appendChild(a); d.appendChild(b); d.appendChild(x);
    box.appendChild(d);
  });
  txt('lyric55Badge', ST55.lyrics.filter((r) => r.line || r.memo).length + '구절');
}
function lyric55Save() {
  const clean = ST55.lyrics.filter((r) => (r.line || '').trim() || (r.memo || '').trim());
  ST55.lyrics = clean.length ? clean : [{ line: '', memo: '' }];
  try { localStorage.setItem(LYR55_KEY, JSON.stringify(ST55.lyrics)); } catch (e) { /* ignore */ }
  txt('lyric55Msg', '저장됨 · 이 기기에만');
  setTimeout(() => { if ($('lyric55Msg')) $('lyric55Msg').textContent = ''; }, 1800);
  lyric55Render();
}
function lyric55Add() {
  ST55.lyrics.push({ line: '', memo: '' });
  lyric55Render();
  const box = $('lyric55Rows');
  if (box && box.lastElementChild) {
    const inp = box.lastElementChild.querySelector('input');
    if (inp) inp.focus();
  }
}

/* ---------------- 반주 리모컨 ---------------- */
function pnRemPaint() {
  txt('pnRem55BpmVal', String(PN.bpm));
  txt('pnRem55Badge', PN.bpm + ' BPM');
  txt('pnRem55Trans', (ST55.pnTrans >= 0 ? '+' : '') + ST55.pnTrans);
  txt('pnRem55Key', pnKeyLabel());
  txt('pnRem55Pat', PN.pattern === 'arp1358' ? '아르페지오 1-3-5-8' : '5음 스케일');
  const s = $('pnRem55Bpm');
  if (s && parseInt(s.value, 10) !== PN.bpm) s.value = String(PN.bpm);
}
function pnRemBpm(v) {
  PN.bpm = clamp(Math.round(v), 60, 140);
  if (PN.on) { pnStop('템포 변경'); pnStartRun(true); }
  pnRemPaint();
}
function pnRemTrans(d) {
  if (!ST55.pnBase) ST55.pnBase = PN.key;
  ST55.pnTrans = clamp((ST55.pnTrans || 0) + d, -12, 12);
  PN.key = pnClampKey(ST55.pnBase + ST55.pnTrans);
  txt('pnKey', pnKeyLabel());
  if (PN.on) { pnStop('조옮김'); pnStartRun(true); }
  pnRemPaint();
  st55Save();
}

/* ---------------- 카메라 분석 + ---------------- */
const CP55 = { cv: null, g: null };
function cp55Pixels(roi) {
  const v = $('camVideo');
  if (!v || v.readyState < 2) return null;
  if (!CP55.cv) {
    CP55.cv = document.createElement('canvas');
    CP55.cv.width = 96; CP55.cv.height = 72;
    CP55.g = CP55.cv.getContext('2d', { willReadFrequently: true });
  }
  const g = CP55.g;
  if (!g) return null;
  try { g.drawImage(v, 0, 0, 96, 72); } catch (e) { return null; }
  const W = 96, H = 72;
  const x0 = clamp(Math.floor(roi.x0 * W), 0, W - 4);
  const x1 = clamp(Math.ceil(roi.x1 * W), x0 + 3, W - 1);
  const y0 = clamp(Math.floor(roi.y0 * H), 0, H - 4);
  const y1 = clamp(Math.ceil(roi.y1 * H), y0 + 3, H - 1);
  let data = null;
  try { data = g.getImageData(x0, y0, x1 - x0, y1 - y0).data; } catch (e) { return null; }
  const ww = x1 - x0, hh = y1 - y0;
  const lum = new Float32Array(ww * hh);
  let sum = 0;
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    const l = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
    lum[p] = l;
    sum += l;
  }
  const mean = sum / (ww * hh);
  let edge = 0, n = 0;
  for (let y = 1; y < hh; y++) {
    for (let x = 0; x < ww; x++) {
      edge += Math.abs(lum[y * ww + x] - lum[(y - 1) * ww + x]);
      n++;
    }
  }
  edge = n ? edge / n : 0;
  let dark = 0;
  for (let i = 0; i < lum.length; i++) if (lum[i] < 62) dark++;
  let up = 0, upN = 0, low = 0, lowN = 0;
  for (let y = 0; y < hh; y++) {
    for (let x = 0; x < ww; x++) {
      const l = lum[y * ww + x];
      if (y < hh / 2) { up += l; upN++; } else { low += l; lowN++; }
    }
  }
  return {
    mean, edge,
    dark: lum.length ? dark / lum.length : 0,
    up: upN ? up / upN : 0,
    low: lowN ? low / lowN : 0,
    w: ww, h: hh,
  };
}
function camPlusAfter(now) {
  if (!CAM.on || !CAM.lastLm) return;
  if (now - (CAM.plusAt || 0) < 110) return;
  CAM.plusAt = now;
  const lm = CAM.lmSm || CAM.lastLm;
  const v = $('camVideo');
  const vw = (v && v.videoWidth) || 640, vh = (v && v.videoHeight) || 480;
  const ar = vw > 0 ? vh / vw : 1;
  const P = (i) => {
    const p = lm[i] || { x: 0.5, y: 0.5 };
    return { x: p.x, y: p.y * ar };
  };
  const eL = P(33), eR = P(263);
  const roll = Math.atan2(eR.y - eL.y, eR.x - eL.x);
  const cr = Math.cos(-roll), sr = Math.sin(-roll);
  const cx = (eL.x + eR.x) / 2, cy = (eL.y + eR.y) / 2;
  const R = (i) => {
    const p = P(i);
    const x = p.x - cx, y = p.y - cy;
    return { x: cx + x * cr - y * sr, y: cy + x * sr + y * cr };
  };
  const cL = R(61), cR2 = R(291), cbL = R(116), cbR = R(345);
  const faceW = Math.max(0.05, Math.hypot(R(345).x - R(116).x, R(345).y - R(116).y));
  const cornerPct = Math.abs(cL.y - cR2.y) / faceW * 100;
  const cheekPct = Math.abs(cbL.y - cbR.y) / faceW * 100;
  const midX = cx;
  const widthPct = Math.abs(Math.abs(midX - cL.x) - Math.abs(cR2.x - midX)) / faceW * 100;
  const asym = Math.round(clamp(cornerPct * 5 + cheekPct * 3 + widthPct * 2, 0, 100));
  /* 목·어깨 ROI: 턱 아래 고정 비율 */
  const chin = P(152);
  const mouthW = Math.max(0.04, Math.hypot(P(291).x - P(61).x, P(291).y - P(61).y));
  const roi = {
    x0: clamp(chin.x - mouthW * 1.15, 0.01, 0.98),
    x1: clamp(chin.x + mouthW * 1.15, 0.02, 0.99),
    y0: clamp(P(152).y / ar + 0.015, 0.01, 0.97),
    y1: clamp(P(152).y / ar + 0.16, 0.03, 0.995),
  };
  const px = cp55Pixels(roi);
  let neck = null;
  if (px) {
    if (CAM.neckBase == null) CAM.neckBase = px.edge;
    else CAM.neckBase = CAM.neckBase * 0.97 + px.edge * 0.03;
    const rel = px.edge / Math.max(1e-3, CAM.neckBase) - 1;
    const lift = CAM.sm ? clamp((CAM.sm.pitch - (CAM.ref ? CAM.ref.m.pitch : CAM.sm.pitch)) / 12, -0.5, 1) : 0;
    neck = Math.round(clamp(rel * 150 + Math.max(0, lift) * 26, 0, 100));
  }
  /* 입안 개방·혀 앞쪽 추정: 입 안쪽 픽셀 밝기 */
  const mL = P(61), mR = P(291), lU = P(13), lL = P(14);
  const mroi = {
    x0: clamp(Math.min(mL.x, mR.x) + Math.abs(mR.x - mL.x) * 0.18, 0.01, 0.97),
    x1: clamp(Math.max(mL.x, mR.x) - Math.abs(mR.x - mL.x) * 0.18, 0.02, 0.99),
    y0: clamp(Math.min(lU.y, lL.y) / ar + 0.004, 0.01, 0.97),
    y1: clamp(Math.max(lU.y, lL.y) / ar - 0.004, 0.02, 0.99),
  };
  const mp = (mroi.x1 > mroi.x0 && mroi.y1 > mroi.y0) ? cp55Pixels(mroi) : null;
  /* 입 벌림 면적(랜드마크 세로/가로)을 권장 개구도와 비교 — 개방 % */
  const smNow = CAM.sm || CAM.raw;
  const mouthOpen = smNow && smNow.mouthRatio > 0
    ? Math.round(clamp((smNow.mouthRatio / Math.max(0.06, camMouthTarget())) * 100, 0, 100))
    : null;
  /* 입 안 아래쪽이 위쪽보다 밝으면 혀 앞쪽이 올라와 보이는 것으로 본다(픽셀 추정) */
  const tongue = mp ? Math.round(clamp((mp.low - mp.up + 18) / 36 * 100, 0, 100)) : null;
  const raw = CAM.raw || CAM.sm;
  const iod = raw ? raw.iod : 0;
  let frameTxt = '', frameOk = true;
  if (raw && Math.abs(raw.roll) > 20) { frameTxt = '고개를 세워 주세요'; frameOk = false; }
  else if (iod && iod < 0.055) { frameTxt = '조금 더 가까이'; frameOk = false; }
  else if (iod && iod > 0.24) { frameTxt = '조금 더 멀리'; frameOk = false; }
  else if (raw && Math.abs(raw.yaw) > 22) { frameTxt = '정면을 봐 주세요'; frameOk = false; }
  else frameTxt = '좋은 위치';
  CAM.plus = { asym, neck, roi, mroi, mouthOpen, tongue, frameTxt, frameOk, at: now };
  if (now - (CAM.plusPaintAt || 0) > 320) {
    CAM.plusPaintAt = now;
    camPlusPaint();
  }
}
function camPlusPaint() {
  const p = CAM.plus;
  const eS = $('cpSymVal'), eN = $('cpNeckVal'), eF = $('cpFrameVal'), eM = $('cpMouthVal');
  if (!p) {
    if (eS) eS.textContent = '—';
    if (eN) eN.textContent = '—';
    if (eF) eF.textContent = '—';
    if (eM) eM.textContent = '—';
    return;
  }
  if (eS) {
    eS.textContent = p.asym + '%' + (p.asym < 12 ? ' · 균형' : p.asym < 26 ? ' · 살짝' : ' · 한쪽 쏠림');
    eS.className = p.asym < 12 ? 'good' : p.asym < 26 ? 'soft' : 'warn';
  }
  if (eN) {
    if (p.neck == null) { eN.textContent = '—'; eN.className = ''; }
    else {
      eN.textContent = p.neck + '%' + (p.neck < 20 ? ' · 이완' : p.neck < 45 ? ' · 보통' : p.neck < 70 ? ' · 긴장 기미' : ' · 주의');
      eN.className = p.neck < 20 ? 'good' : p.neck < 45 ? '' : p.neck < 70 ? 'soft' : 'warn';
    }
  }
  if (eF) {
    eF.textContent = p.frameTxt;
    eF.className = p.frameOk ? 'good' : 'soft';
  }
  if (eM) {
    if (p.mouthOpen == null) { eM.textContent = '—'; eM.className = ''; }
    else {
      eM.textContent = '개방 ' + p.mouthOpen + '% · 혀 앞 ' + p.tongue + '%';
      eM.className = p.mouthOpen > 55 ? 'good' : 'soft';
    }
  }
}
function camPlusDraw(g, r, sz) {
  if (!CAM.on || !CAM.lastLm || !r) return;
  const F = ST55.camFlags;
  const map = (p) => ({ x: r.ox + (CAM.mirror ? 1 - p.x : p.x) * r.dw, y: r.oy + p.y * r.dh });
  const plus = CAM.plus;
  const u = clamp(r.dw / 120, 0.7, 1.7);
  const lm = CAM.lmSm || CAM.lastLm;
  /* 프레이밍 테두리 */
  if (F.frame) {
    const ok = !plus || plus.frameOk;
    g.strokeStyle = ok ? 'rgba(52,211,153,0.55)' : 'rgba(251,146,60,0.8)';
    g.lineWidth = 2;
    g.strokeRect(r.ox + 2, r.oy + 2, Math.max(1, r.dw - 4), Math.max(1, r.dh - 4));
    if (plus && !plus.frameOk) {
      g.fillStyle = 'rgba(3,10,16,.72)';
      const tw = Math.min(r.dw - 8, 130);
      g.fillRect(r.ox + 6, r.oy + 6, tw, 18);
      g.fillStyle = 'rgba(254,215,170,.98)';
      g.font = '700 ' + Math.max(9, Math.min(12, Math.round(r.dw / 26))) + 'px Pretendard, system-ui, sans-serif';
      g.textAlign = 'left';
      g.fillText(plus.frameTxt, r.ox + 12, r.oy + 19);
    }
  }
  /* 좌우 대칭 */
  if (F.sym) {
    const put = (i, col) => {
      const p = lm[i]; if (!p) return;
      const q = map(p);
      g.beginPath(); g.arc(q.x, q.y, Math.max(2, u * 1.1), 0, TAU);
      g.fillStyle = col; g.fill();
    };
    const col = plus && plus.asym >= 26 ? 'rgba(251,113,133,.95)' : 'rgba(94,234,212,.9)';
    const cL = map(lm[61]), cR = map(lm[291]);
    g.strokeStyle = col;
    g.setLineDash([u * 1.6, u * 1.4]);
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(cL.x, cL.y); g.lineTo(cR.x, cR.y); g.stroke();
    const bL = map(lm[116]), bR = map(lm[345]);
    g.beginPath(); g.moveTo(bL.x, bL.y); g.lineTo(bR.x, bR.y); g.stroke();
    g.setLineDash([]);
    put(61, col); put(291, col); put(116, col); put(345, col);
  }
  /* 목·어깨 ROI */
  if (F.neck && plus && plus.roi) {
    const a = { x: r.ox + (CAM.mirror ? 1 - plus.roi.x0 : plus.roi.x0) * r.dw, y: r.oy + plus.roi.y0 * r.dh };
    const b = { x: r.ox + (CAM.mirror ? 1 - plus.roi.x1 : plus.roi.x1) * r.dw, y: r.oy + plus.roi.y1 * r.dh };
    g.strokeStyle = plus.neck != null && plus.neck >= 70 ? 'rgba(251,113,133,.75)' : 'rgba(147,197,253,.5)';
    g.setLineDash([u * 1.6, u * 1.4]);
    g.lineWidth = 1;
    g.strokeRect(Math.min(a.x, b.x), a.y, Math.abs(b.x - a.x), Math.abs(b.y - a.y));
    g.setLineDash([]);
  }
  /* 입안 개방·혀 앞쪽 */
  if (F.mouth && plus && plus.mroi && plus.mouthOpen != null) {
    const a = map({ x: plus.mroi.x0, y: plus.mroi.y0 });
    const b = map({ x: plus.mroi.x1, y: plus.mroi.y1 });
    g.fillStyle = 'rgba(251,191,36,0.08)';
    g.fillRect(Math.min(a.x, b.x), Math.min(a.y, b.y), Math.abs(b.x - a.x), Math.abs(b.y - a.y));
    /* v6.2 — '개방 % · 혀 %' 글자가 입술을 가리지 않게 턱 아래·영상 안쪽 여백으로 내린다 */
    const chinP = map(lm[152] || { x: 0.5, y: 0.8 });
    const txt1 = '개방 ' + plus.mouthOpen + '% · 혀 ' + plus.tongue + '%';
    g.font = '600 ' + Math.max(8, Math.min(10, Math.round(u * 6.4))) + 'px Pretendard, system-ui, sans-serif';
    g.textAlign = 'left';
    g.textBaseline = 'middle';
    const tw = g.measureText(txt1).width + 8;
    /* v6.2 — 입술·게이지·칩을 피한다. 세로 영상처럼 양옆에 여백이 있으면
       영상 바깥(레터박스)에 두 줄로, 아니면 턱 아래 왼쪽에 한 줄로. */
    const ty = clamp(chinP.y + u * 10, r.oy + 26, r.oy + r.dh - 46);
    if (r.ox >= 52) {
      const l1 = '개방 ' + plus.mouthOpen + '%';
      const l2 = '혀 ' + plus.tongue + '%';
      const bw = Math.max(g.measureText(l1).width, g.measureText(l2).width) + 9;
      const bx = Math.max(3, r.ox - bw - 7);
      const by = clamp(ty - 11, r.oy + 8, Math.max(r.oy + 8, r.oy + r.dh - 40));
      g.fillStyle = 'rgba(3,10,16,.62)';
      g.fillRect(bx, by, bw, 23);
      g.fillStyle = 'rgba(254,243,199,.92)';
      g.fillText(l1, bx + 4, by + 7);
      g.fillText(l2, bx + 4, by + 17);
    } else {
      const tx = clamp(r.ox + 5, r.ox + 4, Math.max(r.ox + 4, r.ox + r.dw - tw - 4));
      g.fillStyle = 'rgba(3,10,16,.66)';
      g.fillRect(tx - 2, ty - 7, tw, 14);
      g.fillStyle = 'rgba(254,243,199,.92)';
      g.fillText(txt1, tx + 2, ty);
    }
  }
  /* 고스트 미러 */
  if (F.ghost && ST55.ghost && ST55.ghost.pts && ST55.ghost.pts.length > 2) {
    g.strokeStyle = 'rgba(255,255,255,0.5)';
    g.setLineDash([u * 2, u * 1.6]);
    g.lineWidth = 1.4;
    g.beginPath();
    ST55.ghost.pts.forEach((p, i) => {
      const q = map(p);
      i ? g.lineTo(q.x, q.y) : g.moveTo(q.x, q.y);
    });
    g.stroke();
    g.setLineDash([]);
  }
}
function cpGhostSet() {
  if (!CAM.lastLm) {
    txt('cpGhost55', '카메라를 먼저 켜 주세요');
    return;
  }
  const ids = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 116, 345];
  const lm = CAM.lastLm;
  ST55.ghost = { pts: ids.map((i) => ({ x: lm[i] ? lm[i].x : 0.5, y: lm[i] ? lm[i].y : 0.5 })), at: Date.now() };
  ST55.camFlags.ghost = true;
  const b = $('cpGhost55');
  if (b) { b.setAttribute('aria-pressed', 'true'); b.classList.add('is-on'); }
  txt('cpGhost55', '고스트 켜짐');
  st55Save();
}
function cpToggle(which) {
  const F = ST55.camFlags;
  if (which === 'ghost') F.ghost = !F.ghost;
  else F[which] = !F[which];
  const btn = { sym: 'cpSym55', neck: 'cpNeck55', frame: 'cpFrame55', mouth: 'cpMouth55', ghost: 'cpGhost55' }[which];
  const b = btn ? $(btn) : null;
  if (b) { b.setAttribute('aria-pressed', F[which] ? 'true' : 'false'); b.classList.toggle('is-on', F[which]); }
  st55Save();
  try { camDraw(); } catch (e) { /* ignore */ }
}

/* ============================================================
   v6.2 — 정밀 점·선 · 포지션 색깔 유인 · 푸른점 · 손 제스처 ·
           자체 학습 · 실시간 오선지 · SLS 믹스 판별
   (모두 이 기기 안에서만 계산 · 외부 전송 없음)
   ============================================================ */

/* ---------- 6.2a 랜드마크 지터 제거 ----------
   랜드마크마다 지수이동평균(EMA) + 미세 데드존을 둔다.
   머리·이마·고개 축은 강하게(alpha .25 · 데드존 .9px) — 위쪽 기준선이 떨리지 않게.
   입술·턱은 반응성 유지(alpha .52 · 데드존 .35px) — 발음 변화를 놓치지 않게. */
const LM_SOFT = new Set((function () {
  const s = new Set();
  const add = (a) => { for (const i of a) s.add(i); };
  add(FM.LIP_UPPER); add(FM.LIP_LOWER); add(FM.LIP_INNER);
  add([152, 172, 136, 150, 149, 176, 148, 377, 400, 378, 379, 365, 288, 397, 435]);
  return s;
})());

function camSmoothLm(lm, now) {
  const n = lm.length;
  const prev = CAM.lmSm;
  if (!prev || prev.length !== n) {
    const init = new Array(n);
    for (let i = 0; i < n; i++) {
      const p = lm[i] || { x: 0.5, y: 0.5, z: 0 };
      init[i] = { x: +p.x || 0, y: +p.y || 0, z: +p.z || 0 };
    }
    CAM.lmSm = init; CAM.lmAt = now;
    return init;
  }
  const v = $('camVideo');
  const cw = (v && v.clientWidth) || 360;
  const ch = (v && v.clientHeight) || 270;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = lm[i] || prev[i];
    const q = prev[i];
    const soft = LM_SOFT.has(i);
    const a = soft ? 0.52 : 0.25;
    const dz = soft ? 0.35 : 0.9;          /* 화면 px */
    let dx = (+p.x || 0) - q.x, dy = (+p.y || 0) - q.y;
    if (Math.abs(dx * cw) + Math.abs(dy * ch) < dz) { dx = 0; dy = 0; }
    out[i] = { x: q.x + dx * a, y: q.y + dy * a, z: q.z + ((+p.z || 0) - q.z) * a };
  }
  CAM.lmSm = out; CAM.lmAt = now;
  return out;
}

/* ---------- 6.2b 포지션 일치도 (0~100) & 색깔 유인 ----------
   입 벌림(목표 대비) + 광대 리프트 + 고개 정렬 (+ 발성 중이면 공명·텐션·지지)을
   합산한다. 78% 이상이면 '이상적 구조'로 보고 점·선·게이지를 푸른색으로 바꾼다. */
const POS = { score: 0, band: 'idle', parts: null, at: 0, idealAt: 0, holdSince: 0, paintAt: 0 };

function posCompute(now) {
  const fresh = CAM.on && CAM.sm && CAM.faceAt && now - CAM.faceAt < camFreshMs();
  if (!fresh) {
    POS.score = 0; POS.band = 'idle'; POS.parts = null; POS.holdSince = 0;
    return POS;
  }
  const m = CAM.sm;
  const d = CAM.delta;
  const tgMouth = SL.targetMouth() != null ? SL.targetMouth() : camMouthTarget();
  const r = m.mouthRatio;

  /* 입 벌림: 목표보다 작으면 비례해 감점, 크게 넘겨도 살짝 감점(과개방) */
  let mouthS;
  if (r >= tgMouth) mouthS = clamp(100 - ((r - tgMouth) / Math.max(0.08, tgMouth)) * 55, 45, 100);
  else mouthS = clamp((r / Math.max(0.05, tgMouth)) * 100, 0, 100);

  /* 광대: 기준 대비 -8%까지 허용, 그 아래로 처지면 감점 */
  const liftPct = d ? d.liftPct : 0;
  let liftS = clamp(100 + liftPct * 4, 0, 100);
  if (liftPct > 24) liftS = clamp(liftS - (liftPct - 24) * 2.4, 40, 100);

  /* 고개: 기준 대비 0°가 이상, 8° 넘으면 감점. 롤·요가 크면 추가 감점 */
  const pd = d ? d.pitchDelta : 0;
  let headS = clamp(100 - Math.abs(pd) * 6.5, 0, 100);
  const poseOff = Math.max(Math.abs(m.yaw || 0), Math.abs(m.roll || 0));
  if (poseOff > 16) headS = clamp(headS - (poseOff - 16) * 2.2, 0, 100);

  /* 발성 중이면 공명·텐션·지지까지 */
  let vocS = null, tenS = null, supS = null, resS = null;
  const ev = S.ev;
  const singing = alertVoiceNow() || (ev && ev.f0 > 0);
  if (singing && ev) {
    tenS = ev.tension && ev.tension.score != null ? clamp(100 - Math.max(0, ev.tension.score - 30) * 1.7, 0, 100) : null;
    supS = ev.support && ev.support.score != null ? clamp(ev.support.score, 0, 100) : null;
    resS = ev.resonanceTone === 'good' ? 100 : ev.resonanceTone === 'soft' ? 62 : 24;
    vocS = (tenS == null ? 62 : tenS) * 0.38 + (supS == null ? 62 : supS) * 0.30 + resS * 0.32;
  }

  let score;
  if (vocS == null) score = mouthS * 0.42 + liftS * 0.26 + headS * 0.32;
  else score = mouthS * 0.32 + liftS * 0.20 + headS * 0.20 + vocS * 0.28;
  score = Math.round(clamp(score, 0, 100));

  /* 이상적 구간의 문턱 — 점수가 높아도 입이 목표의 90% 미만이거나 고개가 8° 넘거나
     텐션이 72를 넘으면 '이상적'으로 올리지 않는다. 78% 진입 · 72% 이탈로 깜박임을 막는다. */
  const gate = mouthS >= 88 && headS >= 55 && (tenS == null || tenS >= 48);
  const wasIdeal = POS.band === 'ideal';
  const enter = wasIdeal ? 72 : 78;
  let band = 'warm';
  if (score >= enter && gate) band = 'ideal';
  else if (score >= 58) band = 'near';
  POS.score = score;
  POS.band = band;
  /* 세션 요약(분석 중지 피드백)용 표본 — 0.5초에 한 번 */
  POS.hist = POS.hist || [];
  if (now - (POS.histAt || 0) > 500) { POS.histAt = now; POS.hist.push(score); if (POS.hist.length > 240) POS.hist.shift(); }
  POS.parts = { mouth: Math.round(mouthS), lift: Math.round(liftS), head: Math.round(headS), voc: vocS == null ? null : Math.round(vocS), tension: tenS == null ? null : Math.round(tenS) };
  POS.at = now;
  if (band === 'ideal') { if (!POS.holdSince) POS.holdSince = now; POS.idealAt = now; }
  else POS.holdSince = 0;
  return POS;
}

function posReset() {
  POS.score = 0; POS.band = 'idle'; POS.parts = null; POS.holdSince = 0;
  posPaint(true);
}

function posWord(s) {
  if (s == null) return '—';
  return s >= 85 ? '충분' : s >= 65 ? '거의' : s >= 45 ? '조금 더' : '더 열기';
}
function posPaint(force) {
  const now = performance.now();
  if (!force && now - POS.paintAt < 180) return;
  POS.paintAt = now;
  const ideal = POS.band === 'ideal' && CAM.on;
  /* v7 — 포지션 % 밴드는 v7의 전신/얼굴 밴드로 대체됐다(잡다한 % 숨김). */
  const live = false;
  const score = POS.band === 'idle' ? null : POS.score;
  const parts = POS.parts;
  const word = ideal ? '이상적 구조' : POS.band === 'near' ? '접근 중' : POS.band === 'warm' ? '조정 필요' : '측정 중';

  /* 1) 카메라 뷰 안 큰 게이지 */
  const gauge = $('posGauge');
  if (gauge) {
    if (gauge.hidden === live) gauge.hidden = !live;
    if (live) {
      txt('pgNum', score + '%');
      txt('pgBand', word);
      gauge.style.setProperty('--pv', String(score));
      gauge.classList.toggle('ideal', ideal);
      gauge.classList.toggle('near', POS.band === 'near');
      gauge.classList.toggle('warm', POS.band === 'warm');
    }
  }

  /* 2) 카메라 아래 큰 포지션 밴드 (입·광대·고개·자세) */
  const bandEl = $('posBand');
  if (bandEl) {
    if (bandEl.hidden === live) bandEl.hidden = !live;
    bandEl.classList.toggle('ideal', ideal);
    bandEl.classList.toggle('near', POS.band === 'near');
    bandEl.classList.toggle('warm', POS.band === 'warm');
    if (live) {
      txt('pbScore', score + '%');
      txt('pbWord', word);
      const put = (id, s, valTxt, goodAt) => {
        const el = $(id);
        if (!el) return;
        const v = el.querySelector('.pbp-v');
        const em = el.querySelector('.pbp-track em');
        const st = el.querySelector('.pbp-s');
        if (v) v.textContent = valTxt;
        if (em) em.style.width = clamp(s == null ? 0 : s, 0, 100).toFixed(0) + '%';
        if (st) st.textContent = posWord(s);
        el.classList.toggle('good', s != null && s >= (goodAt || 85));
        el.classList.toggle('warn', s != null && s < 60);
      };
      put('posMouth', parts ? parts.mouth : null, parts ? parts.mouth + '%' : '—');
      put('posCheek', parts ? parts.lift : null, parts ? parts.lift + '%' : '—');
      put('posHead', parts ? parts.head : null, parts ? parts.head + '%' : '—');
      const m = CAM.sm;
      const pose = m ? Math.max(Math.abs(m.yaw || 0), Math.abs(m.roll || 0), Math.abs(m.pitch || 0)) : null;
      const poseS = pose == null ? null : clamp(100 - Math.max(0, pose - 8) * 5, 0, 100);
      put('posPose', poseS, pose == null ? '—' : Math.round(pose) + '°');
    }
  }

  /* 3) 화면 최상단 고정 바 — 카메라가 켜져 있으면 항상 */
  const bar = $('posTopBar');
  if (bar) {
    if (bar.hidden === live) bar.hidden = !live;
    document.body.classList.toggle('has-pos-top', live);
    if (live) {
      txt('posTopScore', score + '%');
      txt('posTopTxt', '입 ' + (parts ? parts.mouth : 0) + ' · 광대 ' + (parts ? parts.lift : 0) + ' · 고개 ' + (parts ? parts.head : 0) + (parts && parts.voc != null ? ' · 발성 ' + parts.voc : ''));
      bar.classList.toggle('idle', POS.band === 'warm');
      bar.classList.toggle('near', POS.band === 'near');
      bar.classList.toggle('warm', false);
    }
  }
  const dot = $('posDot');
  if (dot) {
    const on = !!ideal;
    if (dot.hidden === on) dot.hidden = !on;
    dot.classList.toggle('is-on', on);
  }
  const pv = $('posVal');
  if (pv) {
    pv.textContent = POS.band === 'idle' ? '—' : POS.score + '% · ' + word;
    pv.className = ideal ? 'best' : POS.band === 'near' ? 'good' : POS.band === 'warm' ? 'soft' : '';
  }
}

/* 포지션 색 — 미흡/과긴장 호박, 접근 민트, 이상적 푸른색 */
function posColor(kind) {
  const band = POS.band;
  if (band === 'ideal') return kind === 'deep' ? 'rgba(37,99,235,.98)' : 'rgba(56,189,248,.98)';
  if (band === 'near') return 'rgba(52,211,153,.95)';
  if (band === 'warm') return 'rgba(251,191,36,.95)';
  return kind === 'deep' ? 'rgba(13,148,136,.9)' : 'rgba(94,234,212,.92)';
}

/* ---------- 6.2c 오버레이 투명도 ---------- */
const CAM_OP_KEY = 'vtl.camOp.v1';
function camOpacityApply(v, save) {
  const val = clamp(Math.round(v == null ? 100 : v), 20, 100);
  const cv = $('camOverlay');
  if (cv) cv.style.opacity = (val / 100).toFixed(2);
  const sl = $('camOpacity');
  if (sl && +sl.value !== val) sl.value = String(val);
  txt('camOpacityTxt', val + '%');
  if (save) { try { localStorage.setItem(CAM_OP_KEY, String(val)); } catch (e) { /* ignore */ } }
  return val;
}
function camOpacityLoad() {
  let v = 100;
  try { const raw = localStorage.getItem(CAM_OP_KEY); if (raw != null) v = +raw; } catch (e) { /* ignore */ }
  camOpacityApply(isFinite(v) ? v : 100, false);
}

/* ============================================================
   6.2d 자체 학습 (vtl.selfLearn.v1)
   발성 중 '지지 안정 + 낮은 텐션 + 좋은 공명 + 안정 피치' 프레임을 자동 후보로 모으고,
   👍/👎 피드백으로 내 목표치(입 벌림 비율·광대 리프트·모음 F1/F2·CQ 밴드)를 이동평균 보정.
   ============================================================ */
const SL_KEY = 'vtl.selfLearn.v1';
const SL = {
  v: 1, n: 0, auto: 0, good: 0, bad: 0, at: 0,
  tgt: { mouth: null, lift: null, cqLo: null, cqHi: null },
  vow: {},          /* 모음 key -> { f1, f2, n } */
  lastAuto: 0, msg: '',
  load() {
    try {
      const raw = localStorage.getItem(SL_KEY);
      if (!raw) return;
      const d = JSON.parse(raw);
      if (!d || typeof d !== 'object') return;
      this.n = Math.max(0, d.n | 0);
      this.auto = Math.max(0, d.auto | 0);
      this.good = Math.max(0, d.good | 0);
      this.bad = Math.max(0, d.bad | 0);
      this.at = d.at || 0;
      if (d.tgt) for (const k of ['mouth', 'lift', 'cqLo', 'cqHi']) {
        const v = d.tgt[k];
        this.tgt[k] = (v != null && isFinite(v)) ? +v : null;
      }
      if (d.vow) for (const k in d.vow) {
        const s = d.vow[k];
        if (s && isFinite(s.f1) && isFinite(s.f2)) this.vow[k] = { f1: +s.f1, f2: +s.f2, n: s.n | 0 };
      }
    } catch (e) { /* storage unavailable */ }
  },
  save() {
    try {
      localStorage.setItem(SL_KEY, JSON.stringify({
        v: 1, n: this.n, auto: this.auto, good: this.good, bad: this.bad, at: Date.now(),
        tgt: this.tgt, vow: this.vow,
      }));
    } catch (e) { /* ignore */ }
  },
  targetMouth() { return this.n >= 3 && this.tgt.mouth != null ? this.tgt.mouth : null; },
  targetLift() { return this.n >= 3 && this.tgt.lift != null ? this.tgt.lift : null; },
  cqBand() {
    if (this.n < 3 || this.tgt.cqLo == null || this.tgt.cqHi == null) return null;
    return [this.tgt.cqLo, this.tgt.cqHi];
  },
  /* 표본 하나 추가 — kind: 'good' | 'auto' */
  add(kind, why) {
    const now = performance.now();
    const pair = slSample();
    if (!pair) { SL.msg = '지금은 얼굴·소리 표본이 부족해요 · 카메라와 마이크를 켜고 소리를 내 주세요'; slPaint(); return false; }
    const w = kind === 'auto' ? 0.35 : 1;
    const a = w / (Math.min(this.n, 20) + 2);
    const t = this.tgt;
    t.mouth = t.mouth == null ? pair.mouth : t.mouth + (pair.mouth - t.mouth) * a;
    t.lift = t.lift == null ? pair.lift : t.lift + (pair.lift - t.lift) * a;
    if (pair.cq != null) {
      const lo = pair.cq - 9, hi = pair.cq + 9;
      t.cqLo = t.cqLo == null ? lo : t.cqLo + (lo - t.cqLo) * a;
      t.cqHi = t.cqHi == null ? hi : t.cqHi + (hi - t.cqHi) * a;
    }
    if (pair.vowel && pair.f1 > 0 && pair.f2 > 0) {
      const v = this.vow[pair.vowel] || (this.vow[pair.vowel] = { f1: pair.f1, f2: pair.f2, n: 0 });
      const av = 1 / (Math.min(v.n, 12) + 1);
      v.f1 += (pair.f1 - v.f1) * av;
      v.f2 += (pair.f2 - v.f2) * av;
      v.n++;
    }
    this.n++;
    if (kind === 'auto') { this.auto++; this.lastAuto = now; } else this.good++;
    this.at = Date.now();
    this.save();
    SL.msg = kind === 'auto'
      ? '자동 후보 저장 · ' + (why || '좋은 지지·공명 프레임') + ' → 내 목표치 보정 중'
      : '👍 좋은 표본으로 저장 → 내 목표치(입 ' + pair.mouth.toFixed(2) + ' · 광대 ' + pair.lift.toFixed(0) + '%) 보정 중';
    slPaint();
    slToast(kind === 'auto' ? '🧠 자동 학습 +1' : '👍 좋은 표본 저장');
    return true;
  },
  /* 👎 — 지금 표본은 '다름' → 목표를 관측값 반대쪽으로 살짝 민다 */
  reject() {
    const pair = slSample();
    this.bad++;
    if (pair && this.n >= 3) {
      const t = this.tgt;
      if (t.mouth != null) t.mouth += (t.mouth - pair.mouth) * 0.12;
      if (t.lift != null) t.lift += (t.lift - pair.lift) * 0.12;
      this.save();
    }
    SL.msg = '👎 지금 포지션은 목표에서 조금 멀리 뒀어요 · 좋은 순간에 👍를 눌러 주세요';
    slPaint();
    slToast('👎 다름으로 기록');
    return true;
  },
  reset() {
    this.n = 0; this.auto = 0; this.good = 0; this.bad = 0; this.at = 0;
    this.tgt = { mouth: null, lift: null, cqLo: null, cqHi: null };
    this.vow = {};
    this.msg = '자체 학습을 초기화했어요 · 다시 모으면 내 목소리에 맞춰 보정합니다';
    try { localStorage.removeItem(SL_KEY); } catch (e) { /* ignore */ }
    slPaint();
    slToast('🧠 초기화');
    return true;
  },
};

function slSample() {
  const m = CAM.sm;
  const fresh = CAM.on && CAM.faceAt && performance.now() - CAM.faceAt < camFreshMs();
  if (!m || !fresh) return null;
  const d = CAM.delta;
  const v5 = S.live.v5s;
  const fresh5 = v5 && S.live.v5At && performance.now() - S.live.v5At < 2000;
  const fr = S.live.frames.length ? S.live.frames[S.live.frames.length - 1] : null;
  const sym = alertVowelSym();
  let vowel = null;
  try {
    if (sym) for (const k in VOWELS) if (VOWELS[k].sym === sym) { vowel = k; break; }
  } catch (e) { /* ignore */ }
  return {
    mouth: m.mouthRatio,
    lift: d ? d.liftPct : 0,
    cq: fresh5 && v5.cq != null ? v5.cq : (fr && fr.cq != null ? fr.cq : null),
    f1: fr && fr.f1 > 0 ? fr.f1 : 0,
    f2: fr && fr.f2 > 0 ? fr.f2 : 0,
    vowel,
    pitchDelta: d ? d.pitchDelta : 0,
  };
}

/* 자동 후보 — 발성 중 조건이 맞으면 6초에 한 번만 조용히 모은다 */
function slAutoTry(now) {
  if (!CAM.on || !CAM.sm) return;
  if (now - (SL.lastAuto || 0) < 6000) return;
  const ev = S.ev;
  if (!ev || !(ev.f0 > 0)) return;
  if (!alertVoiceNow()) return;
  const ten = ev.tension ? ev.tension.score : null;
  const sup = ev.support ? ev.support.score : null;
  if (sup == null || sup < 62) return;
  if (ten != null && ten > 46) return;
  if (ev.resonanceTone !== 'good') return;
  if (CAM.delta && Math.abs(CAM.delta.pitchDelta) > 6) return;
  if (CAM.sm && Math.abs(CAM.sm.roll || 0) > 14) return;
  /* 피치가 안정(최근 6프레임 30¢ 이내)일 때만 */
  const rec = S.live.frames.filter((f) => f.t > S.live.now - 0.7 && f.f0 > 0);
  if (rec.length < 4) return;
  const med = median(rec.map((f) => f.f0));
  const stable = rec.every((f) => Math.abs(1200 * Math.log2(f.f0 / med)) < 30);
  if (!stable) return;
  SL.add('auto', '지지 ' + Math.round(sup) + '% · 텐션 ' + (ten == null ? '—' : Math.round(ten)) + ' · 공명 좋음');
}

function slPaint() {
  const b = $('slBadge');
  if (b) {
    b.textContent = SL.n === 0 ? '🧠 자체 학습 0회' : '🧠 자체 학습 ' + SL.n + '회 · 정확도 보정 중';
    b.classList.toggle('is-on', SL.n > 0);
  }
  txt('slMsg', SL.msg || '발성 중 지지·공명·텐션이 좋은 프레임을 스스로 모아 내 목표치(입 벌림·광대·모음 포먼트·CQ)를 보정합니다 · 이 기기에만 저장');
  const cb = $('cpBadge55');
  if (cb) {
    cb.textContent = SL.n === 0 ? '자체 학습 0' : '자체 학습 ' + SL.n;
    cb.classList.toggle('is-on', SL.n > 0);
  }
}

let slToastT = 0;
function slToast(msg) {
  const el = $('updToast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  el.classList.remove('warn');
  clearTimeout(slToastT);
  slToastT = setTimeout(() => { el.textContent = ''; el.classList.remove('show'); }, 2600);
}

/* ============================================================
   6.2e 손 제스처 (MediaPipe HandLandmarker · 별도 Worker · 기본 OFF)
   ✋ 편 손 0.8초 → 녹화 시작/정지 · 👍 엄지 위로 → 좋은 표본 저장
   ✌️ 브이 0.7초 → 2초 기준점 재측정
   ============================================================ */
const HAND = {
  on: false, worker: null, workerOk: false, busy: false, down: false, err: '',
  lm: null, at: 0, handed: '', gesture: '', since: 0, fired: 0, cool: 0,
  canvas: null, t: 0, frameMs: 320, sent: 0, hits: 0, lastTook: 0, ready: 0,
};
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const HAND_CONN = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];

/* 테스트·문서용 표준 손 모양 21점 (영상 좌표 · x 오른쪽, y 아래) */
const HAND_SAMPLE = {
  palm: [[0.50, 0.80], [0.42, 0.76], [0.34, 0.70], [0.28, 0.63], [0.23, 0.56],
    [0.44, 0.60], [0.43, 0.48], [0.42, 0.40], [0.42, 0.33],
    [0.50, 0.58], [0.50, 0.45], [0.50, 0.37], [0.50, 0.30],
    [0.56, 0.60], [0.57, 0.48], [0.58, 0.40], [0.58, 0.33],
    [0.62, 0.64], [0.64, 0.54], [0.65, 0.47], [0.66, 0.41]],
  thumb: [[0.50, 0.80], [0.44, 0.76], [0.38, 0.68], [0.36, 0.58], [0.35, 0.48],
    [0.46, 0.62], [0.45, 0.58], [0.44, 0.57], [0.44, 0.56],
    [0.50, 0.60], [0.50, 0.57], [0.50, 0.56], [0.50, 0.555],
    [0.55, 0.62], [0.55, 0.59], [0.55, 0.58], [0.55, 0.575],
    [0.60, 0.64], [0.61, 0.62], [0.61, 0.61], [0.61, 0.605]],
  v: [[0.50, 0.80], [0.46, 0.77], [0.44, 0.75], [0.43, 0.74], [0.43, 0.73],
    [0.45, 0.60], [0.44, 0.47], [0.43, 0.38], [0.42, 0.30],
    [0.51, 0.60], [0.52, 0.47], [0.53, 0.38], [0.54, 0.30],
    [0.56, 0.62], [0.56, 0.59], [0.56, 0.58], [0.56, 0.575],
    [0.61, 0.64], [0.62, 0.62], [0.62, 0.61], [0.62, 0.605]],
};

function handKill() {
  const w = HAND.worker;
  HAND.worker = null; HAND.workerOk = false; HAND.busy = false;
  if (w) { try { w.terminate(); } catch (e) { /* ignore */ } }
}

function handWorkerStart() {
  return new Promise((resolve) => {
    if (HAND.workerOk) { resolve(true); return; }
    if (HAND.down) { resolve(false); return; }
    if (typeof Worker !== 'function') { HAND.err = 'Worker 없음'; resolve(false); return; }
    let w = null;
    try { w = new Worker('hand-worker.js'); } catch (e) { HAND.err = 'worker 생성 실패'; resolve(false); return; }
    HAND.worker = w;
    HAND.err = '';
    let done = false;
    const finish = (ok) => { if (done) return; done = true; clearTimeout(timer); resolve(ok); };
    const timer = setTimeout(() => { if (done) return; HAND.err = '손 인식 준비 시간 초과(40초)'; handKill(); finish(false); }, 40000);
    w.onerror = (e) => { HAND.err = 'worker 오류: ' + ((e && e.message) || (e && e.type) || 'load'); if (!HAND.workerOk) { handKill(); finish(false); } };
    w.onmessage = (ev) => {
      const d = (ev && ev.data) || {};
      if (d.type === 'ready') {
        HAND.workerOk = true;
        HAND.ready = performance.now();
        finish(true);
        handNote('손 제스처 준비 완료 · ✋ 녹화 · 👍 좋은 표본 · ✌️ 기준점');
        return;
      }
      if (d.type === 'result') { handResult(d); return; }
      if (d.type === 'fail') {
        HAND.err = (d.name || 'Error') + ': ' + (d.message || '');
        if (!HAND.workerOk) { handKill(); finish(false); }
      }
    };
    try {
      w.postMessage({ type: 'init', module: MP_MODULE, wasm: MP_WASM, model: HAND_MODEL, skipGpu: camIsWebView(), gpuMs: 3000 });
    } catch (e) {
      HAND.err = 'init 전송 실패';
      handKill();
      finish(false);
    }
  });
}

function handBitmapFrom(v) {
  const vw = v.videoWidth || 640, vh = v.videoHeight || 480;
  const s = Math.min(1, 360 / Math.max(vw, vh));
  const w = Math.max(2, Math.round(vw * s)), h = Math.max(2, Math.round(vh * s));
  if (typeof OffscreenCanvas !== 'function') return null;
  let oc = HAND.canvas;
  if (!oc) oc = HAND.canvas = new OffscreenCanvas(w, h);
  if (oc.width !== w || oc.height !== h) { oc.width = w; oc.height = h; }
  const g = oc.getContext('2d', { alpha: false });
  if (!g) return null;
  g.drawImage(v, 0, 0, w, h);
  return oc.transferToImageBitmap();
}

function handLoop(ms) {
  clearTimeout(HAND.t);
  HAND.t = setTimeout(() => handStep(performance.now()), Math.max(60, ms || HAND.frameMs));
}

function handStep(now) {
  if (!HAND.on) return;
  const v = $('camVideo');
  if (!v || v.readyState < 2 || !HAND.workerOk || HAND.busy) { handLoop(HAND.frameMs); return; }
  let bmp = null;
  try { bmp = handBitmapFrom(v); } catch (e) { bmp = null; }
  if (!bmp) { handLoop(500); return; }
  HAND.busy = true;
  HAND.sent++;
  const t0 = performance.now();
  try {
    HAND.worker.postMessage({ type: 'frame', bitmap: bmp, ts: Math.round(t0), w: v.videoWidth || 0, h: v.videoHeight || 0 }, [bmp]);
  } catch (e) {
    HAND.busy = false;
    try { bmp.close(); } catch (err) { /* ignore */ }
    handLoop(500);
    return;
  }
  handLoop(HAND.frameMs);
}

function handResult(d) {
  HAND.busy = false;
  HAND.lastTook = d.took || 0;
  if (!HAND.on) return;
  if (!d.n || !d.lm) {
    HAND.lm = null; HAND.gesture = ''; HAND.since = 0; HAND.fired = 0;
    handPaint();
    return;
  }
  HAND.hits++;
  const lm = new Array(d.n);
  for (let i = 0; i < d.n; i++) lm[i] = { x: d.lm[i * 3], y: d.lm[i * 3 + 1], z: d.lm[i * 3 + 2] };
  HAND.lm = lm;
  HAND.handed = d.handed || '';
  HAND.at = performance.now();
  const g = handGestureOf(lm);
  handGestureTick(g, HAND.at);
  handPaint();
}

/* 21관절 → 손 모양 판정 (손목-손끝 거리 비율 · 손가락 뻗음) */
function handGestureOf(lm) {
  const D = (a, b) => {
    const p = lm[a], q = lm[b];
    if (!p || !q) return 0;
    return Math.hypot(p.x - q.x, p.y - q.y, (p.z - q.z) * 0.6);
  };
  const fingers = [[8, 6], [12, 10], [16, 14], [20, 18]];
  const ext = fingers.map(([tip, pip]) => D(tip, 0) > D(pip, 0) * 1.12 + 0.012);
  const thumb = D(4, 17) > D(3, 17) * 1.06 && D(4, 0) > D(2, 0) * 1.2;
  const nExt = ext.filter(Boolean).length;
  if (thumb && nExt === 4) return 'palm';
  if (thumb && nExt === 0) {
    /* 엄지 위로: 손끝이 손목보다 위(영상 y 작음)이고 IP보다 위 */
    const up = lm[4].y < lm[3].y - 0.015 && lm[4].y < lm[0].y - 0.05;
    return up ? 'thumb' : 'fist';
  }
  if (!thumb && ext[0] && ext[1] && !ext[2] && !ext[3]) return 'v';
  if (thumb && ext[0] && ext[1] && !ext[2] && !ext[3]) return 'v';
  if (nExt >= 3) return 'open3';
  return '';
}

function handGestureTick(g, now) {
  if (g !== HAND.gesture) { HAND.gesture = g; HAND.since = now; HAND.fired = 0; handPaint(); return; }
  if (!g || HAND.fired || now < HAND.cool) return;
  const need = g === 'palm' ? 800 : g === 'thumb' ? 550 : g === 'v' ? 700 : 100000;
  if (now - HAND.since < need) return;
  HAND.cool = now + 2200;
  HAND.fired = 1;
  handFire(g);
}

function handFire(g) {
  if (g === 'palm') {
    if (REC.active) { recStop(); handNote('✋ 편 손 → 녹화 중지'); }
    else { recStart(); handNote('✋ 편 손 → 녹화 시작'); }
  } else if (g === 'thumb') {
    SL.add('good');
    handNote('👍 엄지 위로 → 지금 포지션을 좋은 표본으로 저장');
  } else if (g === 'v') {
    if (!CAM.base) { baseToggle(); handNote('✌️ 브이 → 2초 기준점 다시 측정'); }
  }
  handPaint();
}

function handNote(msg) {
  const el = $('handVal');
  if (el) el.textContent = msg;
  HAND.err = '';
}

function handPaint() {
  const el = $('handVal');
  const b = $('cpHand55');
  if (b) {
    b.setAttribute('aria-pressed', HAND.on ? 'true' : 'false');
    b.classList.toggle('is-on', HAND.on);
  }
  if (!el) return;
  if (!HAND.on) { el.textContent = '꺼짐'; el.className = ''; return; }
  if (!HAND.workerOk) { el.textContent = HAND.err ? '준비 실패 · 얼굴 인식은 정상' : '준비 중…'; el.className = 'soft'; return; }
  const name = { palm: '✋ 편 손', thumb: '👍 엄지 위로', v: '✌️ 브이', fist: '✊ 주먹', open3: '🖐️ 손' }[HAND.gesture] || (HAND.lm ? '손 감지' : '손을 화면에');
  const hold = HAND.gesture && HAND.since ? ((performance.now() - HAND.since) / 1000).toFixed(1) + 's' : '';
  el.textContent = name + (hold && HAND.gesture !== 'fist' && HAND.gesture !== 'open3' ? ' ' + hold : '');
  el.className = HAND.gesture === 'palm' || HAND.gesture === 'thumb' || HAND.gesture === 'v' ? 'best' : 'soft';
}

function handStart() {
  if (HAND.on) return;
  if (!CAM.on) { camNote('손 제스처는 카메라를 먼저 켠 뒤 쓸 수 있어요', true); handPaint(); return; }
  HAND.on = true;
  HAND.down = false;
  handPaint();
  handWorkerStart().then((ok) => {
    if (!ok) {
      HAND.on = false;
      handPaint();
      camNote('손 인식 모델을 불러오지 못했어요 · 얼굴·음성 기능은 그대로 씁니다 (' + (HAND.err || 'offline') + ')', true);
      return;
    }
    handLoop(120);
  });
}

function handStop() {
  HAND.on = false;
  clearTimeout(HAND.t);
  HAND.lm = null; HAND.gesture = ''; HAND.since = 0; HAND.fired = 0;
  handKill();
  handPaint();
  try { camDraw(); } catch (e) { /* ignore */ }
}

function handToggleUI() {
  if (HAND.on) handStop(); else handStart();
}

function handDraw(g, map) {
  if (!HAND.on || !HAND.lm || !HAND.lm.length) return;
  const lm = HAND.lm;
  const col = 'rgba(191,219,254,.9)';
  g.save();
  g.lineWidth = 1.2;
  g.strokeStyle = 'rgba(96,165,250,.75)';
  g.lineCap = 'round';
  g.beginPath();
  for (const [a, b] of HAND_CONN) {
    const p = map(lm[a]), q = map(lm[b]);
    if (!p || !q) continue;
    g.moveTo(p.x, p.y); g.lineTo(q.x, q.y);
  }
  g.stroke();
  for (let i = 0; i < lm.length; i++) {
    const p = map(lm[i]);
    if (!p) continue;
    const tip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
    g.beginPath();
    g.arc(p.x, p.y, tip ? 2.1 : 1.3, 0, TAU);
    g.fillStyle = tip ? 'rgba(147,197,253,.98)' : col;
    g.fill();
  }
  /* 손 제스처 이름 — 손목 위 */
  const wr = map(lm[0]);
  const name = { palm: '✋ 녹화', thumb: '👍 좋음', v: '✌️ 기준', fist: '✊', open3: '🖐️' }[HAND.gesture];
  if (name && wr) {
    g.font = '700 10px Pretendard, system-ui, sans-serif';
    g.textAlign = 'left';
    g.fillStyle = 'rgba(3,10,16,.72)';
    const w = g.measureText(name).width + 10;
    g.fillRect(clamp(wr.x + 6, 0, 9999), wr.y - 8, w, 16);
    g.fillStyle = 'rgba(191,219,254,.98)';
    g.fillText(name, clamp(wr.x + 11, 0, 9999), wr.y + 4);
  }
  g.restore();
}

/* ============================================================
   6.2f 실시간 오선지 (5선 · 음자리표 · 임시표 · 덧줄)
   + 목표 음 따라 부르기 + 성공 포지션 메모 + 한 호흡 타이머/끝음 처짐
   + 성종별 빠사지오 구간 음영
   ============================================================ */
const STAFF_OPT_KEY = 'vtl.staff.opt.v1';
const STAFF_MEMO_KEY = 'vtl.staff.memo.v1';
const STAFF = {
  clef: 'auto',          /* auto | G | F | 8vb */
  guide: false, autoNext: false, target: null,
  memoKey: [], memo: {},
  hz: 0, midi: null, cents: 0, name: '', oct: 0, dir: 0, lastHz: 0, lastAt: 0,
  breathT0: 0, breathMax: 0, lastVoicedAt: 0, phrase: [], endAt: 0, endDrop: 0,
  matchSince: 0, match: false, clefUsed: 'G', paintAt: 0, canvasAt: 0,
};

function staffLoad() {
  try {
    const o = JSON.parse(localStorage.getItem(STAFF_OPT_KEY) || 'null');
    if (o && typeof o === 'object') {
      if (['auto', 'G', 'F', '8vb'].indexOf(o.clef) >= 0) STAFF.clef = o.clef;
      STAFF.guide = !!o.guide;
      STAFF.autoNext = !!o.autoNext;
      if (isFinite(o.target)) STAFF.target = o.target;
    }
  } catch (e) { /* ignore */ }
  try {
    const m = JSON.parse(localStorage.getItem(STAFF_MEMO_KEY) || 'null');
    if (m && typeof m === 'object') STAFF.memo = m;
  } catch (e) { /* ignore */ }
  staffPaintHead();
}
function staffSaveOpt() {
  try {
    localStorage.setItem(STAFF_OPT_KEY, JSON.stringify({ clef: STAFF.clef, guide: STAFF.guide, autoNext: STAFF.autoNext, target: STAFF.target }));
  } catch (e) { /* ignore */ }
}
function staffSaveMemo() {
  try { localStorage.setItem(STAFF_MEMO_KEY, JSON.stringify(STAFF.memo)); } catch (e) { /* ignore */ }
}

const ST_LETTER = ['C', 'C', 'D', 'D', 'E', 'F', 'F', 'G', 'G', 'A', 'A', 'B'];
const ST_ACC = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];       /* 1 = sharp */
const ST_FLAT_LETTER = ['C', 'D', 'D', 'E', 'E', 'F', 'G', 'G', 'A', 'A', 'B', 'B'];
const ST_FLAT_ACC = [0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0];
const ST_DIAT = { C: 0, D: 1, E: 2, F: 3, G: 4, A: 5, B: 6 };

function staffSpell(midi, flat) {
  const pc = ((Math.round(midi) % 12) + 12) % 12;
  const oct = Math.floor(Math.round(midi) / 12) - 1;
  const letter = flat ? ST_FLAT_LETTER[pc] : ST_LETTER[pc];
  const acc = flat ? ST_FLAT_ACC[pc] : ST_ACC[pc];
  return { letter, acc, oct, diat: oct * 7 + ST_DIAT[letter], label: letter + (acc === 1 ? '♯' : acc === -1 ? '♭' : '') + oct };
}

function staffClefFor(midi) {
  if (STAFF.clef === 'G') return 'G';
  if (STAFF.clef === 'F') return 'F';
  if (STAFF.clef === '8vb') return '8vb';
  /* v6.3 — 자동은 테너 표기(높은음자리표 8vb)를 쓴다.
     남성 음역(A3 220Hz 등)을 일반 높은음자리표에 그리면 오선 아래 덧줄로 내려가
     "한 옥타브 낮게 찍힌 것"처럼 보였다. 8vb는 같은 자리에 쓰고 소리만 한 옥타브 아래다. */
  return midi != null && midi < 60 ? '8vb' : 'G';   /* C4 아래는 8vb 테너 표기 */
}

/* 8vb(테너)일 때 오선에 적는 음 — 실제 소리보다 한 옥타브 위에 적는다 */
function staffWritten(midi, clef) {
  return midi == null ? null : (clef === '8vb' ? midi + 12 : midi);
}

function staffClefLabel(c) {
  return c === 'F' ? '낮은음자리표 F' : c === '8vb' ? '높은음자리표 8vb' : '높은음자리표 G';
}

/* 음자리(또는 덧줄) 기준선의 diatonic index — 아래 첫 줄 */
function staffBaseDiat(clef) { return clef === 'F' ? 18 : 30; }   /* F: G2 · G: E4 */

function staffTick(ev) {
  const now = performance.now();
  const fr = frameAt(S.playhead);
  let hz = 0;
  const active = S.mode === 'live' ? !!S.live.active : !!S.playing;
  if (active && fr && fr.f0 > 0) hz = fr.f0;
  if (hz > 0 && S.mode === 'live') {
    const L = S.live;
    const last = L.frames.length ? L.frames[L.frames.length - 1] : null;
    if (!last || L.now - last.t > 0.45) hz = 0;   /* 묵은 프레임으로 음표를 계속 그리지 않게 */
  }
  const singing = hz > 0;
  const useHz = singing ? hz : 0;
  if (useHz > 0) {
    const mi = freqToMidi(useHz);
    STAFF.hz = useHz;
    STAFF.midi = Math.round(mi);
    STAFF.cents = Math.round((mi - STAFF.midi) * 100);
    if (STAFF.lastHz > 0 && useHz > 0) {
      const d = 1200 * Math.log2(useHz / STAFF.lastHz);
      if (Math.abs(d) > 3) STAFF.dir = d > 0 ? 1 : -1;
    }
    STAFF.lastHz = useHz;
    STAFF.lastAt = now;

    /* 한 호흡 프레이즈 타이머 */
    if (!STAFF.breathT0) { STAFF.breathT0 = now; STAFF.phrase = []; }
    STAFF.lastVoicedAt = now;
    STAFF.phrase.push({ t: now, cents: mi * 100 });
    if (STAFF.phrase.length > 240) STAFF.phrase.shift();
  } else {
    /* 무음 — 0.35초 넘게 조용하면 프레이즈 종료로 보고 끝음 처짐을 판정 */
    if (STAFF.breathT0 && now - STAFF.lastVoicedAt > 350) {
      staffEndPhrase(now);
      STAFF.breathT0 = 0;
    }
    STAFF.hz = 0;
    STAFF.midi = null;
    STAFF.lastHz = 0;
  }

  /* 목표 일치(±15¢) 판정 · 자동 진행 */
  const tm = STAFF.target;
  if (STAFF.guide && tm != null && STAFF.midi != null && Math.round(STAFF.midi) === Math.round(tm)) {
    if (Math.abs(STAFF.cents) <= 15) {
      if (!STAFF.matchSince) STAFF.matchSince = now;
      if (STAFF.autoNext && now - STAFF.matchSince > 600) { staffTargetStep(1); STAFF.matchSince = now; }
    } else STAFF.matchSince = 0;
  } else STAFF.matchSince = 0;
  STAFF.match = !!(STAFF.matchSince && now - STAFF.matchSince > 90);

  staffPaintHead();
  staffDraw();
}

function staffEndPhrase(now) {
  const ph = STAFF.phrase.filter((p) => p.t > now - 6000);
  if (ph.length < 6) { STAFF.phrase = []; return; }
  const voiced = ph;
  const med = median(voiced.map((p) => p.cents));
  const tail = voiced.slice(-4);
  const tailAvg = tail.reduce((s, p) => s + p.cents, 0) / tail.length;
  const drop = tailAvg - med;
  if (drop <= -20) {
    STAFF.endAt = now + 5000;
    STAFF.endDrop = Math.round(drop);
  }
  STAFF.phrase = [];
}

function staffPaintHead() {
  const now = performance.now();
  if (now - (STAFF.paintAt || 0) < 150) return;
  STAFF.paintAt = now;
  const clef = staffClefFor(STAFF.midi);
  STAFF.clefUsed = clef;
  const b = $('staffClefBtn');
  if (b) {
    const short = clef === '8vb' ? '8vb 테너' : clef;
    b.textContent = STAFF.clef === 'auto' ? '자동 · ' + short : staffClefLabel(STAFF.clef).replace('높은음자리표 ', '').replace('낮은음자리표 ', '');
    b.title = clef === '8vb'
      ? '테너 표기(높은음자리표 8vb) — 악보에 적힌 자리 그대로, 실제 소리는 한 옥타브 아래입니다'
      : '음자리표를 바꿉니다 (자동 · 높은 8vb · 높은 G · 낮은 F)';
  }
  const gb = $('staffGuideBtn');
  if (gb) {
    gb.setAttribute('aria-pressed', STAFF.guide ? 'true' : 'false');
    gb.classList.toggle('is-on', STAFF.guide);
  }
  const ab = $('staffAutoBtn');
  if (ab) {
    ab.hidden = !STAFF.guide;
    ab.setAttribute('aria-pressed', STAFF.autoNext ? 'true' : 'false');
    ab.classList.toggle('is-on', STAFF.autoNext);
  }
  const tw = $('staffTgtWrap');
  if (tw) tw.hidden = !STAFF.guide;
  if (STAFF.guide && STAFF.target == null) staffSetTarget(staffDefaultTarget(), false);
  if (STAFF.guide && STAFF.target != null) {
    txt('staffTargetNote', staffSpell(STAFF.target, false).label);
    txt('staffTargetTxt', staffSpell(STAFF.target, false).label + ' ' + fmtHz(midiToFreq(STAFF.target)));
  } else txt('staffTargetTxt', '—');

  const lamp = $('staffLamp');
  if (lamp) {
    const on = !!STAFF.match;
    if (lamp.hidden === on) lamp.hidden = !on;
    lamp.classList.toggle('is-on', on);
  }
  const nt = $('staffNoteTxt');
  if (nt) {
    if (STAFF.midi == null) nt.textContent = '대기 · 마이크를 켜면 오선지에 음표가 그려집니다';
    else {
      const sp = staffSpell(STAFF.midi, STAFF.dir < 0);
      const c = STAFF.cents;
      nt.textContent = sp.label + ' · ' + fmtHz(STAFF.hz) + ' · ' + (c > 0 ? '+' : '') + c + '¢';
      nt.className = 'mono ' + staffCentsTone(c);
    }
  }
  const br = $('staffBreath');
  if (br) {
    if (!STAFF.breathT0) br.textContent = STAFF.breathMax > 0 ? STAFF.breathMax.toFixed(1) + '초' : '—';
    else {
      const sec = (now - STAFF.breathT0) / 1000;
      STAFF.breathMax = Math.max(STAFF.breathMax || 0, sec);
      br.textContent = sec.toFixed(1) + '초';
      br.className = sec >= 8 ? 'warn' : sec >= 4 ? 'best' : '';
    }
    if (!STAFF.breathT0 && now > (STAFF.endAt || 0) + 100) STAFF.breathMax = 0;
  }
  /* v6.3 — 8vb(테너) 표기 안내 — 적힌 자리와 실제 소리가 한 옥타브 다르다는 것을 밝혀 둔다 */
  const oh = $('staffOctHint');
  if (oh) {
    const is8 = clef === '8vb';
    if (oh.hidden === is8) oh.hidden = !is8;
    if (is8) {
      if (STAFF.midi == null) oh.textContent = '테너 8vb 표기 — 적힌 자리 그대로, 실제 소리는 한 옥타브 아래입니다';
      else {
        const w = staffSpell(STAFF.midi + 12, false).label;
        const r = staffSpell(STAFF.midi, false).label;
        oh.innerHTML = '8vb(테너) 표기 · 오선에는 <b>' + w + '</b> 자리에 적고 실제 소리는 <b>' + r + ' ' + fmtHz(STAFF.hz) + '</b>';
      }
    }
  }

  const eb = $('staffEndBadge');
  if (eb) {
    const on = now < (STAFF.endAt || 0);
    if (eb.hidden === on) eb.hidden = !on;
    if (on) eb.textContent = '끝음 쳐짐 주의 ' + (STAFF.endDrop < 0 ? STAFF.endDrop : '') + '¢ · 숨을 풀지 말고 지지 유지';
  }

  /* 이 음의 성공 메모 */
  const item = $('staffMemoItem');
  const mt = $('staffMemoTxt');
  if (item && mt) {
    const key = STAFF.midi == null ? null : String(STAFF.midi);
    const rec = key != null ? STAFF.memo[key] : null;
    if (rec && Math.abs(STAFF.cents) <= 45) {
      item.hidden = false;
      mt.textContent = staffMemoText(rec);
    } else item.hidden = true;
  }
  const sv = $('staffSaved');
  if (sv && now > (STAFF.savedAt || 0) + 2400) { sv.hidden = true; }
}

function staffCentsTone(c) {
  const a = Math.abs(c);
  return a <= 15 ? 'good' : a <= 35 ? 'soft' : 'warn';
}

function staffDefaultTarget() {
  const v = voiceType();
  const lo = v.primo && v.primo[0] ? v.primo[0] : 220;
  return Math.round(freqToMidi(lo));
}

function staffSetTarget(midi, save) {
  STAFF.target = clamp(Math.round(midi), 36, 88);
  STAFF.matchSince = 0;
  if (save !== false) staffSaveOpt();
  staffPaintHead();
  staffDraw();
}

function staffTargetStep(dir) {
  const v = voiceType();
  const lo = Math.round(freqToMidi(v.primo && v.primo[0] ? v.primo[0] : 220)) - 2;
  const hi = Math.round(freqToMidi(v.sec && v.sec[1] ? v.sec[1] : 440)) + 3;
  let m = STAFF.target == null ? staffDefaultTarget() : STAFF.target + dir;
  /* 스케일(장음계) 안에서 움직인다 — C 장음계 기준 */
  const SCALE = [0, 2, 4, 5, 7, 9, 11];
  if (dir > 0) {
    let n = m;
    for (let i = 0; i < 14; i++) { if (SCALE.indexOf(((n % 12) + 12) % 12) >= 0) break; n++; }
    m = n;
    if (m > hi) m = lo;
  } else if (dir < 0) {
    let n = m;
    for (let i = 0; i < 14; i++) { if (SCALE.indexOf(((n % 12) + 12) % 12) >= 0) break; n--; }
    m = n;
    if (m < lo) m = hi;
  }
  staffSetTarget(m);
}

function staffMemoText(rec) {
  const parts = [];
  if (rec.vowel) parts.push('[' + rec.vowel + ']');
  if (rec.mouth != null && isFinite(rec.mouth)) parts.push('입 ' + (+rec.mouth).toFixed(2));
  if (rec.lift != null && isFinite(rec.lift)) parts.push('광대 ' + (rec.lift >= 0 ? '+' : '') + Math.round(rec.lift) + '%');
  if (rec.memo) parts.push('“' + rec.memo + '”');
  return parts.join(' · ') || '메모 없음';
}

function staffSaveNow() {
  if (STAFF.midi == null) { slToast('소리를 내고 저장해 주세요'); return; }
  const key = String(STAFF.midi);
  const pair = slSample();
  const inp = $('staffMemoInput');
  const memo = inp ? String(inp.value || '').slice(0, 48) : '';
  STAFF.memo[key] = {
    vowel: pair && pair.vowel ? (VOWELS[pair.vowel] || {}).sym || pair.vowel : '',
    mouth: pair ? pair.mouth : (CAM.sm ? CAM.sm.mouthRatio : null),
    lift: pair ? pair.lift : (CAM.delta ? CAM.delta.liftPct : null),
    memo, at: Date.now(), n: (STAFF.memo[key] ? STAFF.memo[key].n : 0) + 1,
  };
  staffSaveMemo();
  const sv = $('staffSaved');
  if (sv) { sv.hidden = false; sv.textContent = staffSpell(STAFF.midi, false).label + ' 저장됨'; }
  STAFF.savedAt = performance.now();
  staffPaintHead();
  staffDraw();
  slToast('🎯 ' + staffSpell(STAFF.midi, false).label + ' 성공 포지션 저장');
}

function staffDraw() {
  const cv = $('staffCanvas');
  if (!cv || !cv.offsetWidth) return;
  const sz = fitCanvas(cv);
  const g = cv.getContext('2d');
  const W = sz.w, H = sz.h;
  g.clearRect(0, 0, W, H);
  const dark = isDarkTheme();
  const lineCol = dark ? 'rgba(160,190,210,.55)' : 'rgba(60,86,104,.55)';
  const inkCol = dark ? 'rgba(233,241,248,.96)' : 'rgba(12,26,36,.94)';
  const dimCol = dark ? 'rgba(150,175,195,.7)' : 'rgba(95,120,138,.85)';

  const clef = staffClefFor(STAFF.midi);
  const base = staffBaseDiat(clef);
  /* 음이 5선 밖으로 멀어지면(덧줄이 필요하면) 간격을 줄여 카드 안에 담는다 */
  const noteD0 = STAFF.midi != null ? staffSpell(clef === '8vb' ? STAFF.midi + 12 : STAFF.midi, STAFF.dir < 0).diat : base + 4;
  const tgtD0 = STAFF.guide && STAFF.target != null ? staffSpell(clef === '8vb' ? STAFF.target + 12 : STAFF.target, false).diat : base + 4;
  const loD = Math.min(base, noteD0, tgtD0), hiD = Math.max(base + 8, noteD0, tgtD0);
  const spanSteps = (base - loD) + (hiD - (base + 8));
  const s = clamp((H - 16) / (4 + spanSteps * 0.5 + 1.6), 5.2, 13);
  const staffH = s * 4;
  const top = Math.round((H - staffH) / 2);
  const left = Math.min(44, Math.max(30, W * 0.1));
  const right = W - 8;
  const yOf = (diat) => top + staffH - (diat - base) * (s / 2);

  /* 빠사지오 구간 음영 (성종 기준) */
  try {
    const v = voiceType();
    const bands = [
      { lo: v.primo[0], hi: v.primo[1], col: dark ? 'rgba(56,189,248,.10)' : 'rgba(37,99,235,.08)', lab: '1차' },
      { lo: v.sec[0], hi: v.sec[1], col: dark ? 'rgba(167,139,250,.10)' : 'rgba(111,91,196,.08)', lab: '2차' },
    ];
    for (const b of bands) {
      const dLo = staffSpell(staffWritten(Math.round(freqToMidi(b.lo)), clef), false).diat;
      const dHi = staffSpell(staffWritten(Math.round(freqToMidi(b.hi)), clef), false).diat;
      const y1 = clamp(yOf(Math.max(dLo, dHi)), top - s, top + staffH + s);
      const y2 = clamp(yOf(Math.min(dLo, dHi)), top - s, top + staffH + s);
      if (y2 - y1 > 1) {
        g.fillStyle = b.col;
        g.fillRect(left - 6, y1, right - left + 6, y2 - y1);
        g.fillStyle = dimCol;
        g.font = '600 ' + Math.max(7, Math.round(s * 0.72)) + 'px Pretendard, system-ui, sans-serif';
        g.textAlign = 'right';
        g.fillText(b.lab, right - 2, (y1 + y2) / 2 + 3);
      }
    }
  } catch (e) { /* ignore */ }

  /* 5선 */
  g.strokeStyle = lineCol;
  g.lineWidth = 1;
  for (let i = 0; i < 5; i++) {
    const y = Math.round(top + i * s) + 0.5;
    g.beginPath(); g.moveTo(left, y); g.lineTo(right, y); g.stroke();
  }

  /* 음자리표 */
  g.fillStyle = inkCol;
  const clefSize = Math.round(staffH * 1.55);
  g.font = '400 ' + clefSize + 'px "FreeSerif", "Noto Music", "Segoe UI Symbol", serif';
  g.textAlign = 'left';
  g.textBaseline = 'middle';
  const glyph = clef === 'F' ? '\uD834\uDD22' : '\uD834\uDD1E';
  if (clefAvailable) g.fillText(glyph, left - 26, top + staffH * 0.58);
  else {
    g.font = '700 ' + Math.round(s * 1.5) + 'px serif';
    g.fillText(clef === 'F' ? 'F' : 'G', left - 20, top + staffH * 0.58);
  }
  if (clef === '8vb') {
    g.font = '600 ' + Math.max(7, Math.round(s * 0.8)) + 'px Pretendard, system-ui, sans-serif';
    g.textAlign = 'left';
    g.fillText('8vb', left - 24, top + staffH + s * 0.9);
  }

  /* 목표(가이드) 음표 — 옅은 빈 음표 */
  if (STAFF.guide && STAFF.target != null) {
    const sp = staffSpell(clef === '8vb' ? STAFF.target + 12 : STAFF.target, false);
    const y = yOf(sp.diat);
    const nx = left + (right - left) * 0.45;
    staffLedger(g, sp.diat, base, nx, s, top, staffH, lineCol);
    g.save();
    g.globalAlpha = 0.5;
    g.beginPath();
    g.ellipse(nx, y, s * 0.62, s * 0.46, -0.18, 0, TAU);
    g.strokeStyle = 'rgba(56,189,248,.95)';
    g.lineWidth = 1.4;
    g.stroke();
    g.restore();
    if (sp.acc !== 0) {
      g.fillStyle = 'rgba(56,189,248,.8)';
      g.font = '600 ' + Math.round(s * 0.95) + 'px serif';
      g.textAlign = 'right';
      g.textBaseline = 'middle';
      g.fillText(sp.acc === 1 ? '♯' : '♭', nx - s * 0.95, y);
    }
    g.font = '700 ' + Math.max(7, Math.round(s * 0.72)) + 'px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    const lw = g.measureText('목표').width + 8;
    const ly = y - s * 2.6 > 8 ? y - s * 2.6 : y + s * 2.6;
    g.fillStyle = 'rgba(56,189,248,.16)';
    g.fillRect(nx - lw / 2, ly - 6, lw, 12);
    g.fillStyle = 'rgba(14,116,144,.95)';
    g.fillText('목표', nx, ly);
  }

  /* 지금 내는 음 */
  if (STAFF.midi != null) {
    const written = clef === '8vb' ? STAFF.midi + 12 : STAFF.midi;
    const sp = staffSpell(written, STAFF.dir < 0);
    let y = yOf(sp.diat);
    y = clamp(y, 6, H - 6);
    const nx = left + (right - left) * 0.62;
    staffLedger(g, sp.diat, base, nx, s, top, staffH, lineCol);
    const tone = staffCentsTone(STAFF.cents);
    const col = tone === 'good' ? '#38bdf8' : tone === 'soft' ? '#34d399' : '#fbbf24';
    /* 음표 머리 */
    g.beginPath();
    g.ellipse(nx, y, s * 0.74, s * 0.56, -0.18, 0, TAU);
    g.fillStyle = col;
    g.fill();
    /* 기둥 */
    g.strokeStyle = col;
    g.lineWidth = 1.6;
    g.beginPath();
    g.moveTo(nx + s * 0.6, y);
    g.lineTo(nx + s * 0.6, y - s * 2.4);
    g.stroke();
    /* 임시표 */
    if (sp.acc !== 0) {
      g.fillStyle = col;
      g.font = '700 ' + Math.round(s * 1.05) + 'px serif';
      g.textAlign = 'right';
      g.textBaseline = 'middle';
      g.fillText(sp.acc === 1 ? '♯' : '♭', nx - s * 0.95, y);
    }
    /* 맞음 표시 — ±15¢ 안이면 푸른 고리 */
    if (Math.abs(STAFF.cents) <= 15) {
      g.save();
      g.setLineDash([3, 2.4]);
      g.beginPath();
      g.arc(nx, y, s * 1.55, 0, TAU);
      g.strokeStyle = 'rgba(56,189,248,.7)';
      g.lineWidth = 1.1;
      g.stroke();
      g.restore();
    }
    /* 음이름 */
  } else {
    /* 무음 — 쉼표처럼 얌전하게 */
    const cy = top + staffH / 2;
    g.fillStyle = dimCol;
    g.fillRect(left + (right - left) * 0.55 - s * 0.5, cy - s * 0.18, s * 1.1, s * 0.36);
    g.font = '600 ' + Math.max(8, Math.round(s * 0.82)) + 'px Pretendard, system-ui, sans-serif';
    g.textAlign = 'left';
    g.textBaseline = 'middle';
    g.fillText('대기', left + (right - left) * 0.55 + s * 1.2, cy);
  }
}

function staffLedger(g, diat, base, x, s, top, staffH, col) {
  const lo = base, hi = base + 8;
  g.strokeStyle = col; g.lineWidth = 1;
  if (diat < lo) {
    for (let d = lo - 2; d >= diat; d -= 2) {
      const y = Math.round(top + staffH - (d - base) * (s / 2)) + 0.5;
      g.beginPath(); g.moveTo(x - s * 0.95, y); g.lineTo(x + s * 0.95, y); g.stroke();
    }
  } else if (diat > hi) {
    for (let d = hi + 2; d <= diat; d += 2) {
      const y = Math.round(top + staffH - (d - base) * (s / 2)) + 0.5;
      g.beginPath(); g.moveTo(x - s * 0.95, y); g.lineTo(x + s * 0.95, y); g.stroke();
    }
  }
}

/* 음자리표 글꼴 확인 — 없으면 G/F 글자로 대신 그린다 */
const clefAvailable = (function () {
  try {
    const c = document.createElement('canvas');
    c.width = 48; c.height = 48;
    const g = c.getContext('2d');
    if (!g) return false;
    const draw = (ch) => {
      g.clearRect(0, 0, 48, 48);
      g.font = '36px "FreeSerif", "Noto Music", "Segoe UI Symbol", serif';
      g.fillStyle = '#fff';
      g.fillText(ch, 2, 38);
      return g.getImageData(0, 0, 48, 48).data.join(',');
    };
    const a = draw('\uD834\uDD1E');
    const b = draw('\uE000');
    return a !== b;
  } catch (e) { return false; }
})();

/* ============================================================
   6.2g SLS(세스 릭스) 믹스 판별 — H2(2f0) vs F1 교차 + 드릴 처방
   ============================================================ */
const SLS = { at: 0, ratio: null, cross: 'none', style: 'classical', hint: '', drill: '', leak: false, press: false, flip: false, narrow: '', count: { leak: 0, press: 0, flip: 0 } };

function slsCompute(ev) {
  const f0 = ev && ev.f0 > 0 ? ev.f0 : 0;
  const f1 = ev && ev.f1 > 0 ? ev.f1 : 0;
  const h2 = f0 * 2;
  const style = styleMode();
  const leak = v5Leak(S.live.frames.filter((f) => f.t > S.live.now - 2.2), frameAt(S.playhead), ev && ev.tension ? ev.tension.score : null, ev ? ev.ring : null, null);
  const leakKey = leak && leak.key ? leak.key : '';
  const ten = ev && ev.tension ? ev.tension.score : null;
  const add = ev && ev.add ? ev.add.add : null;
  const h1h2 = ev && ev.add ? ev.add.h1h2 : null;
  SLS.leak = leakKey === 'breathy';
  SLS.press = (ten != null && ten > 74) || (add != null && add > 0.84 && h1h2 != null && h1h2 < -6) || leakKey === 'pressed';
  /* 브리지 플립: 0.7초 안에 3.5반음 이상 급점프 + 접촉·비음 급변 */
  SLS.flip = false;
  const rec = S.live.frames.filter((f) => f.t > S.live.now - 0.7 && f.f0 > 0);
  for (let i = 1; i < rec.length; i++) {
    const a = rec[i - 1], b = rec[i];
    if (b.t - a.t > 0.35) continue;
    const jump = 1200 * Math.log2(b.f0 / a.f0);
    if (Math.abs(jump) < 350) continue;
    const dcq = (b.cq != null && a.cq != null) ? b.cq - a.cq : 0;
    const dnas = (b.nasal != null && a.nasal != null) ? b.nasal - a.nasal : 0;
    if (Math.abs(dcq) >= 8 || Math.abs(dnas) >= 12) { SLS.flip = true; break; }
  }
  SLS.style = style;
  SLS.at = performance.now();
  SLS.h2 = h2;
  SLS.f1 = f1;
  SLS.ratio = (f1 > 0 && h2 > 0) ? h2 / f1 : null;
  const r = SLS.ratio;
  SLS.cross = r == null ? 'none' : r >= 0.90 && r <= 1.10 ? 'at' : r > 1.10 ? 'over' : 'under';

  /* 모드별 조언 */
  let hint = '';
  let drill = '';
  if (r == null) {
    hint = '소리를 내면 H2(2f0)와 F1의 교차를 보고 모드에 맞는 전환 처방을 띄웁니다.';
  } else if (style === 'classical') {
    if (SLS.cross === 'over') {
      hint = '2f0가 F1을 넘었어요 · 아포지오로 갈비를 연 채 F1을 조금 내리고(커버링) 모음을 좁혀 싱어스 포먼트(2.5–3.5kHz)를 세우세요.';
      drill = '모음 좁히기 [아→오] 4초 ×3 · 같은 높이에서 커버링 유지';
      SLS.narrow = '[아→오]';
    } else if (SLS.cross === 'at') {
      hint = '빠사지오 직전이에요 · 턱을 들지 말고 정수리로 세운 채, 모음을 살짝 닫아 2f0가 F1을 부드럽게 넘게 하세요(coprire).';
      drill = '립트릴 4초 → 같은 자리 [아] 4초 (2회)';
      SLS.narrow = '[아→어]';
    } else {
      hint = 'H2가 F1 아래에 있어 아직 편한 구간이에요 · 지금 모음 형태와 광대 울림을 유지하며 올라가세요.';
    }
  } else {
    if (SLS.cross === 'over' || SLS.cross === 'at') {
      hint = 'SLS 믹스: 후두를 억지로 내리지 말고 중립 후두 그대로 두고 모음을 좁혀 H2를 F1에 붙이세요.';
      drill = '모음 좁히기 [아→어→우] · [에→이] 각 3초';
      SLS.narrow = '[아→어→우]';
    } else {
      hint = 'H2가 F1보다 충분히 아래예요 · 팝/믹스에서는 이 균형이 편해요. 브리지에서 모음을 급히 넓히지 마세요.';
    }
  }
  /* 감지별 드릴 우선순위 */
  if (SLS.leak) { drill = 'Gug(성대 내전·후두 안정) 4초 ×3 또는 립트릴'; SLS.narrow = ''; hint = '성대가 덜 닫혀 바람이 새요 · SLS Gug으로 내전을 잡고, 립트릴로 적은 압력에 붙는 감각을 만드세요.'; }
  else if (SLS.press) { drill = 'Mum(중립 후두·비강 공명) 4초 ×3 또는 [아→어] 모음 좁히기'; SLS.narrow = '[아→어]'; hint = '과압·후두 상승 신호예요 · Mum으로 후두를 중립에 두고 비강 공명을 찾은 뒤, 모음을 좁혀 부드럽게 연결하세요.'; }
  else if (SLS.flip) { drill = 'Nay(가벼운 연결) 3초 ×3 또는 좁은 모음으로 브리지 통과'; SLS.narrow = '[아→어]'; hint = '브리지에서 소리가 끊기거나 뒤집혔어요(플립) · Nay로 가볍게 붙여 넘기고, 좁은 모음으로 같은 높이를 다시 시도하세요.'; }
  SLS.hint = hint;
  SLS.drill = drill;
  if (SLS.leak) SLS.count.leak++;
  if (SLS.press) SLS.count.press++;
  if (SLS.flip) SLS.count.flip++;
  return SLS;
}

function slsPaint(ev) {
  const now = performance.now();
  if (now - (SLS.at || 0) > 400) slsCompute(ev);
  const mode = $('slsMode');
  if (mode) {
    mode.textContent = SLS.style === 'classical' ? '오페라 · 커버링' : 'SLS · 믹스';
    mode.className = 'badge ' + (SLS.style === 'classical' ? '' : 'soft');
  }
  txt('slsH2', SLS.h2 > 0 ? Math.round(SLS.h2) + ' Hz' : '—');
  txt('slsF1', SLS.f1 > 0 ? Math.round(SLS.f1) + ' Hz' : '—');
  txt('slsRatio', SLS.ratio == null ? '—' : SLS.ratio.toFixed(2) + (SLS.cross === 'over' ? ' 넘음' : SLS.cross === 'at' ? ' 교차' : ''));
  const fill = $('slsFill');
  if (fill) {
    const pct = SLS.ratio == null ? 0 : clamp((SLS.ratio / 1.6) * 100, 0, 100);
    fill.style.width = pct.toFixed(1) + '%';
    fill.className = SLS.cross === 'over' ? 'warn' : SLS.cross === 'at' ? 'best' : '';
  }
  const adv = $('slsAdvice');
  if (adv) adv.textContent = SLS.hint + (SLS.drill ? '  ▸ ' + SLS.drill : '');
  const lb = $('slsLeak'), pb = $('slsPress'), fb = $('slsFlip');
  if (lb) lb.classList.toggle('is-on', SLS.leak);
  if (pb) pb.classList.toggle('is-on', SLS.press);
  if (fb) fb.classList.toggle('is-on', SLS.flip);
}

/* SLS 드릴 칩 — 3초 유지 판정(DRILL)과 연결 */
function slsDrill(kind) {
  const gt = genre55Cq();
  const map = {
    gug: {
      key: 'slsGug', title: 'Gug — 성대 내전·후두 안정',
      goal: { type: 'range', lo: gt[0], hi: gt[1] + 5, label: '접촉률 ' + gt[0] + '–' + (gt[1] + 5) + '%' },
      cue: '[구-구-구] 4초 · “g”에서 성대가 가볍게 만나는 감각, 후두는 중립에',
    },
    mum: {
      key: 'slsMum', title: 'Mum — 중립 후두·비강 공명',
      goal: { type: 'range', lo: 6, hi: 42, label: '비음 6–42% (Mum 공명)' },
      cue: '[험-험-험] 4초 · 코와 광대가 간질간질, 후두를 내리지 않기',
    },
    nay: {
      key: 'slsNay', title: 'Nay — 가벼운 연결',
      goal: { type: 'range', lo: 50, hi: 100, label: '고음 초점 50% 이상' },
      cue: '[네이-네이] 3초 · 가볍게 붙여 브리지 넘기',
    },
    trill: {
      key: 'slsTrill', title: '립트릴 — SOVT',
      goal: { type: 'range', lo: 50, hi: 100, label: '호흡 깊이 50% 이상' },
      cue: '[브르르] 4초 · 입술을 가볍게 떨어 적은 압력으로',
    },
  }[kind];
  if (!map) return;
  const item = { key: map.key, sev: 9, title: map.title, why: 'SLS 처방', drill: map.cue, cue: map.cue, goal: map.goal };
  DRILL.items = DRILL.items || {};
  DRILL.items[map.key] = item;
  DRILL.lastItems = [item].concat(DRILL.lastItems || []);
  v5DrillStart(map.key);
  slToast('🎯 ' + map.title);
  if (SLS.narrow) txt('slsAdvice', SLS.hint + '  ▸ 모음 좁히기 ' + SLS.narrow);
}

/* ============================================================
   6.2h 분석 중지 → 자동 보컬 코치 피드백
   방금 세션의 프레임(피치·CQ·지지·텐션·모음·브리지·포지션)을 모아
   강점 1 · 개선 1~2 · 바로 할 드릴(3초/1분)을 한 장으로 보여 준다.
   ============================================================ */
const COACH_DRILLS = {
  gug: { name: 'Gug — 성대 내전·후두 안정', cue: '[구-구-구] 4초 ×3 → 같은 높이 [아] 4초' },
  mum: { name: 'Mum — 중립 후두·비강 공명', cue: '[험-험-험] 4초 ×3 → 같은 높이 [아→어]' },
  nay: { name: 'Nay — 가벼운 브리지 연결', cue: '[네이-네이] 3초 ×3 · 가볍게 붙여 넘기기' },
  trill: { name: '립트릴 — SOVT', cue: '[브르르] 4초 ×3 · 입술 가볍게, 적은 압력으로' },
  narrow: { name: '모음 좁히기 — 브리지 연결', cue: '[아→어→우] · [에→이] 각 3초, 후두는 중립에' },
};
const COACH = { data: null, drill: 'trill', t: 0 };

function coachReportBuild() {
  const L = S.live;
  const vis = (L.frames || []).filter((f) => f.f0 > 0 && f.level > 0.002 && (f.conf == null || f.conf > 0.4));
  if (vis.length < 12) return null;
  const span = vis[vis.length - 1].t - vis[0].t;
  if (span < 2) return null;
  const fr = vis[vis.length - 1];
  let tongue = null, add = null, ring = null, bright = null, ten = null, sup = null;
  try {
    tongue = tongueOf(fr, vis);
    add = adductionOf(fr, vis);
    ring = ringOf(vis, fr);
    bright = brightOf(vis, fr);
    ten = tensionOf(vis, { tongue, add, ring, bright });
    sup = supportOf(vis);
  } catch (e) { /* ignore */ }
  const med = (arr) => median(arr);
  const cqs = vis.map((f) => f.cq).filter((v) => v != null && isFinite(v));
  const cq = cqs.length ? med(cqs) : null;
  const nasals = vis.map((f) => f.nasal).filter((v) => v != null && isFinite(v));
  const nasal = nasals.length ? med(nasals) : null;
  const f0s = vis.map((f) => f.f0);
  const mid = med(f0s);
  const cents = f0s.map((f) => 1200 * Math.log2(f / mid));
  const cMed = med(cents);
  const jit = med(cents.map((c) => Math.abs(c - cMed)));
  const style = styleMode();
  const bandHi = style === 'belting' ? -18 : -20;
  const band = style === 'belting' ? bright : ring;
  const gt = genre55Cq();
  const posAvg = POS.hist && POS.hist.length ? Math.round(POS.hist.reduce((a, b) => a + b, 0) / POS.hist.length) : null;
  const posIdeal = POS.hist && POS.hist.length ? Math.round(100 * POS.hist.filter((v) => v >= 78).length / POS.hist.length) : null;
  const sum = L.summary || {};

  const good = [];
  if (sup && sup.score >= 68) good.push({ t: '호흡 지지 ' + Math.round(sup.score) + '%', d: '갈비 확장이 무너지지 않고 소리를 받쳤어요' });
  if (ten && ten.score <= 42) good.push({ t: '목·턱 텐션 ' + Math.round(ten.score), d: '목으로 버티지 않고 이완을 유지했어요' });
  if (cq != null && cq >= gt[0] && cq <= gt[1]) good.push({ t: '접촉률 ' + Math.round(cq) + '%', d: '장르 적정 밴드(' + gt[0] + '–' + gt[1] + '%) 안에 있었어요' });
  if (band != null && band >= bandHi) good.push({ t: '광대 링 ' + band.toFixed(1) + ' dB', d: '2.5–3.5kHz 울림이 살아 있었어요' });
  if (jit <= 18) good.push({ t: '음정 흔들림 ±' + Math.round(jit) + '¢', d: '피치가 안정적으로 유지됐어요' });
  if (posAvg != null && posAvg >= 72) good.push({ t: '포지션 일치 ' + posAvg + '%', d: '입 벌림·광대·고개가 이상적 구조에 가까웠어요' });
  if (!good.length) good.push({ t: '소리를 끝까지 이어 갔어요', d: '유효 발성 ' + span.toFixed(1) + '초 · 다음엔 한 가지 수치만 목표로 잡아 보세요' });

  const issues = [];
  const push = (sev, t, why, drill) => issues.push({ sev, t, why, drill });
  if (ten && ten.score >= 62) push(ten.score - 58, '목·턱 텐션 ' + Math.round(ten.score), '고음에서 목으로 버티는 신호 · 광대를 열고 하복부 탄성으로 받치기', 'mum');
  if (sup && sup.score < 55) push(56 - sup.score, '호흡 지지 ' + Math.round(sup.score) + '%', '음량·음정이 흔들렸어요 · 갈비를 연 채 "스" 5초로 지지부터', 'trill');
  if (cq != null && cq < gt[0] - 3) push(gt[0] - cq, '접촉률 ' + Math.round(cq) + '% (기식)', '성대가 덜 닫혀 바람이 섞였어요 · 공기를 줄이고 접촉을 조금 더', 'gug');
  if (cq != null && cq > gt[1] + 3) push(cq - gt[1], '접촉률 ' + Math.round(cq) + '% (과압)', '성대를 눌러 닫고 있었어요 · 턱·설골을 놓고 하복부 탄성만으로', 'mum');
  if (band != null && band < bandHi) push(bandHi - band, '광대 링 ' + band.toFixed(1) + ' dB', '울림이 약해 소리가 퍼졌어요 · 웃는 입꼬리로 광대를 올리기', 'nay');
  if (nasal != null && nasal > 40) push((nasal - 40) * 1.2, '비음 ' + Math.round(nasal) + '%', '코로 소리가 새고 있어요 · "응"으로 연구개를 올린 감각', 'trill');
  if (jit > 30) push((jit - 30) * 0.6, '음정 흔들림 ±' + Math.round(jit) + '¢', '호흡이 한꺼번에 빠지면 음정이 흔들려요 · 립트릴로 압력 고르기', 'trill');
  if (posAvg != null && posAvg < 62) push((62 - posAvg) * 0.7, '포지션 일치 ' + posAvg + '%', '입 벌림·광대·고개가 목표에서 벗어났어요 · 기준점을 다시 잡기', 'narrow');
  if (SLS.count && SLS.count.leak >= 3) push(8 + SLS.count.leak, '기식 구간 ' + SLS.count.leak + '회', '숨이 먼저 새는 순간이 있었어요 · Gug으로 내전 잡기', 'gug');
  if (SLS.count && SLS.count.press >= 3) push(8 + SLS.count.press, '과압 구간 ' + SLS.count.press + '회', '목으로 미는 순간이 있었어요 · Mum으로 중립 후두', 'mum');
  if (SLS.count && SLS.count.flip >= 2) push(10 + SLS.count.flip, '브리지 플립 ' + SLS.count.flip + '회', '전환에서 소리가 끊겼어요 · Nay로 가볍게 연결', 'nay');
  issues.sort((a, b) => b.sev - a.sev);
  const top = issues.slice(0, 2);
  const drillKey = top.length ? top[0].drill : (posAvg != null && posAvg < 72 ? 'narrow' : 'trill');

  return {
    span, voiced: vis.length, count: vis.length,
    good: good[0], goodAll: good.slice(0, 3),
    issues: top, allIssues: issues, drill: drillKey,
    cq: cq == null ? null : Math.round(cq), nasal: nasal == null ? null : Math.round(nasal),
    ten: ten ? Math.round(ten.score) : null, sup: sup ? Math.round(sup.score) : null,
    band: band == null ? null : +band.toFixed(1), jit: Math.round(jit), posAvg, posIdeal,
    f0: Math.round(mid), vowel: sum.vowelKey || null,
    at: Date.now(),
  };
}

function coachReportShow() {
  const d = coachReportBuild();
  const modal = $('coachModal');
  if (!d || !modal) return false;
  COACH.data = d;
  COACH.drill = d.drill;
  const meta = $('coachRepMeta');
  if (meta) {
    const parts = ['유효 발성 ' + d.span.toFixed(1) + '초'];
    if (d.f0) parts.push('중심 ' + noteLabel(d.f0));
    if (d.vowel) parts.push('[' + d.vowel + ']');
    if (d.posAvg != null) parts.push('포지션 ' + d.posAvg + '%' + (d.posIdeal != null ? ' (이상적 ' + d.posIdeal + '%)' : ''));
    meta.textContent = parts.join(' · ');
  }
  const gd = $('coachRepGood');
  if (gd) gd.textContent = '✓ ' + d.good.t + ' — ' + d.good.d;
  const fh = $('coachRepH');
  if (fh) fh.hidden = !d.issues.length;
  const fx = $('coachRepFix');
  if (fx) {
    fx.textContent = '';
    if (!d.issues.length) {
      const li = document.createElement('li');
      li.textContent = '눈에 띄는 개선점이 없어요 · 같은 조건으로 반음 위에서 한 번 더 확인해 보세요';
      fx.appendChild(li);
    }
    for (const it of d.issues) {
      const li = document.createElement('li');
      const b = document.createElement('b');
      b.textContent = it.t;
      const sp = document.createElement('span');
      sp.textContent = it.why;
      li.appendChild(b);
      li.appendChild(sp);
      fx.appendChild(li);
    }
  }
  const dl = COACH_DRILLS[d.drill] || COACH_DRILLS.trill;
  txt('coachRepDrill', dl.name);
  txt('coachRepCue', dl.cue);
  modal.hidden = false;
  return true;
}

function coachReportHide() {
  const modal = $('coachModal');
  if (modal) modal.hidden = true;
}

/* 드릴 시작 — 3초 판정 드릴 또는 1분 가이드 드릴 */
function coachStartDrill(sec) {
  const d = COACH.data;
  const key = COACH.drill;
  const info = COACH_DRILLS[key] || COACH_DRILLS.trill;
  coachReportHide();
  /* 모음 좁히기는 판정 지표가 없어 가이드 카운트다운으로 진행한다(3초 버튼은 20초 코스) */
  const secs = key === 'narrow' ? (sec >= 60 ? 60 : 20) : sec;
  if (secs >= 60 || key === 'narrow') {
    /* 가이드 드릴 — 시간만 세며 큐를 계속 보여 준다(모음 좁히기는 판정 지표가 없다) */
    DRILL.on = true;
    DRILL.guide = true;
    DRILL.done = false;
    DRILL.key = 'guide-' + key;
    DRILL.count = 0;
    DRILL.target = 1;
    DRILL.guideSec = secs;
    DRILL.endAt = performance.now() + secs * 1000;
    DRILL.item = { title: info.name, cue: info.cue, goal: null };
    DRILL.msg = info.cue;
    const box = $('drillBox');
    if (box) box.hidden = false;
    txt('drillName', info.name);
    txt('drillGoal', '⏱ ' + (secs >= 60 ? '1분' : secs + '초') + ' · ' + info.cue);
    txt('drillCount', '—');
    v5DrillPaint();
    slToast('🎯 1분 드릴 시작 · ' + info.name);
    return;
  }
  DRILL.guide = false;
  slsDrill(key === 'narrow' ? 'nay' : key);
  slToast('🎯 3초 드릴 시작 · ' + info.name);
}


/* ---------------- 녹음 다시듣기 (잔향·A-B·0.75배속·동기 타임라인) ---------------- */
let RECAUD = null;
function st55Impulse(ctx, seconds, decay) {
  const len = Math.max(1, Math.floor(ctx.sampleRate * (seconds || 2)));
  const buf = ctx.createBuffer(2, len, ctx.sampleRate);
  for (let ch = 0; ch < 2; ch++) {
    const d = buf.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      const t = i / len;
      const atk = Math.min(1, i / (ctx.sampleRate * 0.012));
      d[i] = (Math.random() * 2 - 1) * Math.pow(1 - t, decay || 2.6) * atk;
    }
  }
  return buf;
}
function rec55Audio() {
  const v = $('recVideo');
  if (!v) return null;
  const ctx = ensureCtx();
  if (!ctx) return null;
  if (RECAUD && RECAUD.el === v && RECAUD.ctx === ctx) return RECAUD;
  try {
    const src = ctx.createMediaElementSource(v);
    const dry = ctx.createGain();
    dry.gain.value = 1;
    const wet = ctx.createGain();
    wet.gain.value = 0;
    const conv = ctx.createConvolver();
    conv.buffer = st55Impulse(ctx, 2.2, 2.8);
    src.connect(dry); dry.connect(ctx.destination);
    src.connect(conv); conv.connect(wet); wet.connect(ctx.destination);
    RECAUD = { ctx, el: v, src, dry, wet, conv, rev: false };
  } catch (e) {
    RECAUD = { ctx, el: v, err: String((e && e.message) || e) };
    return RECAUD;
  }
  return RECAUD;
}
function rec55Reverb(on) {
  const v = $('recVideo');
  if (!v || !REC.url) { txt('recMsg', '먼저 녹음해 주세요'); return; }
  const A = rec55Audio();
  if (!A || A.err || !A.wet) {
    txt('recMsg', '잔향을 준비하지 못했어요 · 이 브라우저에서 다시 시도해 주세요');
    return;
  }
  A.rev = !!on;
  try {
    A.wet.gain.setTargetAtTime(A.rev ? 0.62 : 0, A.ctx.currentTime, 0.06);
    A.dry.gain.setTargetAtTime(A.rev ? 0.85 : 1, A.ctx.currentTime, 0.06);
  } catch (e) { /* ignore */ }
  const b = $('recReverb55');
  if (b) { b.setAttribute('aria-pressed', A.rev ? 'true' : 'false'); b.classList.toggle('is-on', A.rev); }
  txt('recAbTxt55', (REC.ab.A != null || REC.ab.B != null ? 'A ' + fmtTime(REC.ab.A || 0) + ' · B ' + fmtTime(REC.ab.B == null ? 0 : REC.ab.B) : 'A — · B —') + (A.rev ? ' · 잔향' : ''));
}
function rec55Rate(on) {
  const v = $('recVideo');
  if (!v || !REC.url) { txt('recMsg', '먼저 녹음해 주세요'); return; }
  v.playbackRate = on ? 0.75 : 1;
  try { v.preservesPitch = true; v.webkitPreservesPitch = true; } catch (e) { /* ignore */ }
  const b = $('recRate55');
  if (b) { b.setAttribute('aria-pressed', on ? 'true' : 'false'); b.classList.toggle('is-on', on); }
  txt('recAbTxt55', '배속 ' + (on ? '0.75×' : '1×'));
}
function rec55SetAB(which) {
  const v = $('recVideo');
  if (!v || !REC.url) { txt('recMsg', '먼저 녹음해 주세요'); return; }
  const d = REC.dur || (isFinite(v.duration) ? v.duration : 0);
  if (which === 'A') REC.ab.A = clamp(v.currentTime || 0, 0, Math.max(0, d - 0.1));
  else REC.ab.B = clamp(v.currentTime || d, 0.1, d);
  if (REC.ab.A != null && REC.ab.B != null && REC.ab.B <= REC.ab.A + 0.2) {
    REC.ab.B = Math.min(d, REC.ab.A + 0.5);
  }
  txt('recAbTxt55', 'A ' + fmtTime(REC.ab.A || 0) + ' · B ' + (REC.ab.B == null ? '—' : fmtTime(REC.ab.B)));
  rec55Draw();
}
function rec55Loop(on) {
  const v = $('recVideo');
  if (!v || !REC.url) { txt('recMsg', '먼저 녹음해 주세요'); return; }
  REC.ab.loop = !!on;
  if (REC.ab.loop) {
    if (REC.ab.A == null) REC.ab.A = 0;
    if (REC.ab.B == null) REC.ab.B = REC.dur || (isFinite(v.duration) ? v.duration : 1);
  }
  const b = $('recLoop55');
  if (b) { b.setAttribute('aria-pressed', REC.ab.loop ? 'true' : 'false'); b.classList.toggle('is-on', REC.ab.loop); }
  txt('recAbTxt55', 'A ' + fmtTime(REC.ab.A || 0) + ' · B ' + (REC.ab.B == null ? '—' : fmtTime(REC.ab.B)) + (REC.ab.loop ? ' · 반복' : ''));
  rec55Draw();
}
function rec55WaveSample(now) {
  if (!REC.active) return;
  const L = S.live;
  if (!L.analyser || !L.buf) return;
  const t = (now - REC.t0) / 1000;
  if (t - (REC.lastWave || 0) < 0.045) return;
  REC.lastWave = t;
  try { L.analyser.getFloatTimeDomainData(L.buf); } catch (e) { return; }
  let mn = 0, mx = 0;
  for (let i = 0; i < L.buf.length; i += 4) {
    const v = L.buf[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  if (!REC.wave) REC.wave = [];
  REC.wave.push({ t, mn, mx });
  if (REC.wave.length > 2400) REC.wave.shift();
}
function st55FrameHook(frame) {
  if (!REC.active || !frame) return;
  const t = (performance.now() - REC.t0) / 1000;
  if (t - (REC.lastSync || 0) < 0.2) return;
  REC.lastSync = t;
  if (!REC.sync) REC.sync = [];
  const s = S.live.v5s;
  REC.sync.push({ t, cq: s ? s.cq : null, nasal: s ? s.nasal : null, f0: frame.f0 || 0, level: frame.level || 0 });
  if (REC.sync.length > 500) REC.sync.shift();
}
function rec55Tick(now) {
  const panel = $('recPanel');
  if (!panel || panel.hidden) return;
  rec55WaveSample(now);
  const v = $('recVideo');
  if (v && !v.paused && REC.ab.loop && REC.ab.A != null && REC.ab.B != null) {
    if (v.currentTime >= REC.ab.B || v.currentTime < REC.ab.A - 0.35) {
      try { v.currentTime = REC.ab.A; } catch (e) { /* ignore */ }
    }
  }
  if (now - (REC.lastDraw55 || 0) > 110) {
    REC.lastDraw55 = now;
    rec55Draw();
  }
}
function rec55Draw() {
  const c = st55Canvas('recSyncCanvas55');
  if (!c) return;
  const { g, w, h } = c;
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(6,17,26,0.96)';
  g.fillRect(0, 0, w, h);
  const v = $('recVideo');
  const dur = Math.max(0.2, REC.dur || (isFinite(v && v.duration) && v.duration > 0.1 ? v.duration : 0.2));
  const padL = 4, padR = 4;
  const IW = w - padL - padR;
  const waveH = h * 0.42, midY = h * 0.21;
  const laneY = h * 0.5, laneH = h * 0.26;
  const fY = h * 0.82, fH = h * 0.16;
  const xOf = (t) => padL + clamp(t / dur, 0, 1) * IW;
  g.strokeStyle = 'rgba(255,255,255,0.07)';
  g.beginPath(); g.moveTo(0, midY); g.lineTo(w, midY); g.stroke();
  g.fillStyle = 'rgba(120,150,170,0.07)';
  g.fillRect(padL, laneY, IW, laneH);
  const wave = REC.wave || [];
  if (wave.length > 1) {
    g.strokeStyle = 'rgba(148,190,214,0.75)';
    g.lineWidth = 1;
    for (const s of wave) {
      const x = xOf(s.t);
      const a = clamp(s.mx, -1, 1), b = clamp(s.mn, -1, 1);
      g.beginPath();
      g.moveTo(x, midY - a * waveH / 2);
      g.lineTo(x, midY - b * waveH / 2);
      g.stroke();
    }
  } else if (REC.active) {
    g.fillStyle = 'rgba(190,225,235,0.4)';
    g.font = '9px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('파형을 담는 중…', w / 2, midY + 3);
  }
  const sync = REC.sync || [];
  if (sync.length > 1) {
    const cqPts = sync.filter((s) => s.cq != null);
    if (cqPts.length > 1) {
      g.beginPath();
      cqPts.forEach((s, i) => {
        const y = laneY + laneH - clamp(s.cq / 100, 0, 1) * laneH;
        i ? g.lineTo(xOf(s.t), y) : g.moveTo(xOf(s.t), y);
      });
      g.strokeStyle = 'rgba(94,234,212,0.95)';
      g.lineWidth = 1.4;
      g.stroke();
    }
    const nasPts = sync.filter((s) => s.nasal != null);
    if (nasPts.length > 1) {
      g.beginPath();
      nasPts.forEach((s, i) => {
        const y = laneY + laneH - clamp(s.nasal / 100, 0, 1) * laneH;
        i ? g.lineTo(xOf(s.t), y) : g.moveTo(xOf(s.t), y);
      });
      g.strokeStyle = 'rgba(251,191,36,0.9)';
      g.lineWidth = 1.2;
      g.stroke();
    }
    const fPts = sync.filter((s) => s.f0 > 0);
    if (fPts.length > 1) {
      const lo = Math.min(...fPts.map((s) => s.f0)) * 0.94;
      const hi = Math.max(...fPts.map((s) => s.f0)) * 1.06;
      g.beginPath();
      fPts.forEach((s, i) => {
        const y = fY + fH - clamp((s.f0 - lo) / Math.max(1, hi - lo), 0, 1) * fH;
        i ? g.lineTo(xOf(s.t), y) : g.moveTo(xOf(s.t), y);
      });
      g.strokeStyle = 'rgba(147,197,253,0.95)';
      g.lineWidth = 1.2;
      g.stroke();
    }
  }
  /* A/B 표시 */
  if (REC.ab && REC.ab.A != null) {
    const xa = xOf(REC.ab.A);
    g.strokeStyle = 'rgba(94,234,212,0.8)';
    g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(xa, 0); g.lineTo(xa, h); g.stroke();
    g.setLineDash([]);
    g.fillStyle = 'rgba(94,234,212,0.9)';
    g.font = '700 8px "JetBrains Mono", monospace';
    g.textAlign = 'left';
    g.fillText('A', xa + 2, 9);
  }
  if (REC.ab && REC.ab.B != null) {
    const xb = xOf(REC.ab.B);
    g.strokeStyle = 'rgba(251,113,133,0.8)';
    g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(xb, 0); g.lineTo(xb, h); g.stroke();
    g.setLineDash([]);
    g.fillStyle = 'rgba(251,113,133,0.9)';
    g.font = '700 8px "JetBrains Mono", monospace';
    g.textAlign = 'left';
    g.fillText('B', xb + 2, 9);
  }
  /* 플레이헤드 */
  const pt = REC.active ? (performance.now() - REC.t0) / 1000 : (v && isFinite(v.currentTime) ? v.currentTime : 0);
  const xp = xOf(pt);
  g.strokeStyle = 'rgba(255,255,255,0.9)';
  g.lineWidth = 1.4;
  g.beginPath(); g.moveTo(xp, 0); g.lineTo(xp, h); g.stroke();
  g.fillStyle = 'rgba(190,225,235,0.55)';
  g.font = '7.5px "JetBrains Mono", monospace';
  g.textAlign = 'right';
  g.fillText(fmtTime(pt) + ' / ' + fmtTime(dur), w - padR, h - 1);
}
function rec55Reset() {
  REC.sync = [];
  REC.wave = [];
  REC.lastSync = 0;
  REC.lastWave = 0;
  REC.ab = { A: null, B: null, loop: false };
  const rb = $('recReverb55');
  if (rb) { rb.setAttribute('aria-pressed', 'false'); rb.classList.remove('is-on'); }
  const lb = $('recLoop55');
  if (lb) { lb.setAttribute('aria-pressed', 'false'); lb.classList.remove('is-on'); }
  const tb = $('recRate55');
  if (tb) { tb.setAttribute('aria-pressed', 'false'); tb.classList.remove('is-on'); }
  txt('recAbTxt55', 'A — · B —');
}
function rec55SeekFromCanvas(ev) {
  const cv = $('recSyncCanvas55');
  const v = $('recVideo');
  if (!cv || !v || !REC.url) return;
  const r = cv.getBoundingClientRect();
  const f = clamp((ev.clientX - r.left) / Math.max(1, r.width), 0, 1);
  const d = REC.dur || (isFinite(v.duration) ? v.duration : 0);
  v.currentTime = clamp(f * d, 0, Math.max(0, d - 0.05));
  rec55Draw();
}

/* ---------------- 10Hz 통합 틱 ---------------- */
function st55Tick(nowIn, ev) {
  const now = performance.now();
  if (now - (ST55.lastTick || 0) < 90) return;
  ST55.lastTick = now;
  try { warm55Tick(); } catch (e) { /* ignore */ }
  try { messa55Sample(now, ev); if (ST55.messa.on && (now - ST55.messa.t0) / 1000 >= ST55.messa.dur) messa55Finish(); } catch (e) { /* ignore */ }
  try { chord55Tick(); } catch (e) { /* ignore */ }
  try { ribbon55Tick(); } catch (e) { /* ignore */ }
  try { endur55Tick(); } catch (e) { /* ignore */ }
  try { cal55Tick(now); } catch (e) { /* ignore */ }
  try { rec55Tick(now); } catch (e) { /* ignore */ }
  try { hud55Paint(); } catch (e) { /* ignore */ }
  if (now - (ST55.lastPaint || 0) > 480) {
    ST55.lastPaint = now;
    try { fatigue55Tick(now); } catch (e) { /* ignore */ }
    try { st55PaintBest(); } catch (e) { /* ignore */ }
    try { pnRemPaint(); } catch (e) { /* ignore */ }
  }
}

/* ---------------- 부트 ---------------- */
function st55Boot() {
  st55Load();
  /* 접기/펼치기 기억 */
  for (const id of ['studio55', 'camPlus55']) {
    const d = $(id);
    if (!d) continue;
    const key = 'vtl.v5fold.' + id;
    try {
      const v = localStorage.getItem(key);
      if (v === '1') d.open = true;
      else if (v === '0') d.open = false;
    } catch (e) { /* ignore */ }
    d.addEventListener('toggle', () => {
      try { localStorage.setItem(key, d.open ? '1' : '0'); } catch (e) { /* ignore */ }
      if (d.open) {
        if (id === 'studio55') { st55SetTab(ST55.tab); }
        else { camPlusPaint(); }
      }
    });
  }
  const on = (id, fn, evName) => {
    const el = $(id);
    if (el) el.addEventListener(evName || 'click', fn);
  };
  on('st55TabTrain', () => st55SetTab('train'));
  on('st55TabChord', () => st55SetTab('chord'));
  on('st55TabGenre', () => st55SetTab('genre'));
  on('st55TabMemo', () => st55SetTab('memo'));

  on('warm55Start', warm55Start);
  on('warm55Stop', () => warm55Stop('대기'));
  on('messa55Start', messa55Start);
  on('messa55Stop', () => messa55Stop('멈춤'));
  on('chord55Mode', () => { ST55.chord.mode = $('chord55Mode').value; chord55Tick(); }, 'change');
  on('ribbon55Start', ribbon55Start);
  on('ribbon55Stop', () => ribbon55Stop('멈춤'));
  on('ribbon55Tempo', () => { const r = $('ribbon55Tempo'); if (r) ST55.ribbon.step = parseFloat(r.value) || 0.55; }, 'change');

  const root = $('chord55Root');
  try { ST55.chord.root = Math.round(freqToMidi(voiceType().primoC || 233)); } catch (e55) { /* ignore */ }
  if (root) {
    root.innerHTML = '';
    for (let m = 45; m <= 74; m++) {
      const o = document.createElement('option');
      o.value = String(m);
      o.textContent = noteLabel(midiToFreq(m));
      root.appendChild(o);
    }
    root.value = String(ST55.chord.root);
    root.addEventListener('change', () => { ST55.chord.root = parseInt(root.value, 10) || 48; chord55Tick(); });
  }

  for (const b of document.querySelectorAll('#genre55Chips .tool-chip')) {
    b.addEventListener('click', () => st55Genre(b.dataset.genre));
    b.setAttribute('aria-pressed', b.dataset.genre === ST55.genre ? 'true' : 'false');
    b.classList.toggle('is-on', b.dataset.genre === ST55.genre);
  }
  st55PaintGenre();

  on('pnRem55Bpm', () => { const s = $('pnRem55Bpm'); if (s) pnRemBpm(parseInt(s.value, 10) || 76); }, 'input');
  on('pnRem55Down', () => pnRemTrans(-1));
  on('pnRem55Up', () => pnRemTrans(1));
  on('pnRem55Play', () => { pnPlayToggle(); pnRemPaint(); });

  on('mon55Toggle', () => st55MonitorToggle(!ST55.monitor));
  on('cal55Start', cal55Start);

  on('best55Save', st55SaveBest);
  on('best55Clear', () => { ST55.best = null; st55Save(); st55PaintBest(); try { drawSpectrum(); } catch (e) { /* ignore */ } });
  on('lyric55Add', lyric55Add);
  on('lyric55Save', lyric55Save);

  on('btnHud55', () => hud55Toggle());
  on('btnTheme', () => themeSet(!isDarkTheme(), true));
  themePaint();
  on('stageHud55Close', () => hud55Toggle(false));
  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (e.key === 'h' || e.key === 'H') hud55Toggle();
    else if (e.key === 'Escape') {
      const box = $('stageHud55');
      if (box && !box.hidden) hud55Toggle(false);
    }
  });

  on('cpSym55', () => cpToggle('sym'));
  on('cpNeck55', () => cpToggle('neck'));
  on('cpFrame55', () => cpToggle('frame'));
  on('cpMouth55', () => cpToggle('mouth'));
  on('cpGhost55', () => cpToggle('ghost'));
  on('cpGhostSet55', cpGhostSet);

  /* v6.2 — 손 제스처 · 자체 학습 · 오버레이 투명도 */
  on('cpHand55', handToggleUI);
  on('slGood', () => SL.add('good'));
  on('slBad', () => SL.reject());
  on('slReset', () => SL.reset());
  const opEl = $('camOpacity');
  if (opEl) opEl.addEventListener('input', () => camOpacityApply(+opEl.value, true));

  /* v6.2 — 오선지 · SLS 컨트롤 */
  on('staffClefBtn', () => {
    const order = ['auto', 'G', 'F', '8vb'];
    STAFF.clef = order[(order.indexOf(STAFF.clef) + 1) % order.length];
    staffSaveOpt(); staffPaintHead(); staffDraw();
  });
  on('staffGuideBtn', () => {
    STAFF.guide = !STAFF.guide;
    if (STAFF.guide && STAFF.target == null) staffSetTarget(staffDefaultTarget(), false);
    if (!STAFF.guide) STAFF.autoNext = false;
    STAFF.matchSince = 0;
    staffSaveOpt(); staffPaintHead(); staffDraw();
  });
  on('staffAutoBtn', () => { STAFF.autoNext = !STAFF.autoNext; staffSaveOpt(); staffPaintHead(); });
  on('staffTargetUp', () => staffTargetStep(1));
  on('staffTargetDown', () => staffTargetStep(-1));
  on('staffSaveBtn', staffSaveNow);
  on('slsGug', () => slsDrill('gug'));
  on('slsMum', () => slsDrill('mum'));
  on('slsNay', () => slsDrill('nay'));
  on('slsTrill', () => slsDrill('trill'));
  on('coachClose', coachReportHide);
  on('coachKeep', coachReportHide);
  on('coachDrill3', () => coachStartDrill(3));
  on('coachDrill60', () => coachStartDrill(60));

  /* v6.2 초기 상태 */
  try { SL.load(); slPaint(); } catch (e) { /* ignore */ }
  try { staffLoad(); staffDraw(); } catch (e) { /* ignore */ }
  try { camOpacityLoad(); handPaint(); } catch (e) { /* ignore */ }

  on('recReverb55', () => rec55Reverb(!(RECAUD && RECAUD.rev)));
  on('recRate55', () => { const v = $('recVideo'); rec55Rate(!(v && v.playbackRate === 0.75)); });
  on('recLoop55', () => rec55Loop(!(REC.ab && REC.ab.loop)));
  on('recSetA55', () => rec55SetAB('A'));
  on('recSetB55', () => rec55SetAB('B'));
  const cv = $('recSyncCanvas55');
  if (cv) cv.addEventListener('click', rec55SeekFromCanvas);

  /* 초기 상태 반영 */
  for (const k of ['sym', 'neck', 'frame', 'mouth', 'ghost']) {
    const id = { sym: 'cpSym55', neck: 'cpNeck55', frame: 'cpFrame55', mouth: 'cpMouth55', ghost: 'cpGhost55' }[k];
    const b = $(id);
    if (b) { b.setAttribute('aria-pressed', ST55.camFlags[k] ? 'true' : 'false'); b.classList.toggle('is-on', !!ST55.camFlags[k]); }
  }
  st55MonitorToggle(ST55.monitor);
  txt('cal55State', ST55.cal.at ? '보정됨' : '없음');
  if (ST55.cal.at) {
    txt('cal55Floor', Math.round(20 * Math.log10(Math.max(1e-7, ST55.cal.floor))) + ' dB');
    txt('cal55Gain', '×' + ST55.cal.gain.toFixed(2));
  }
  if (!ST55.pnBase) ST55.pnBase = PN.key;
  pnRemPaint();
  warm55ListPaint();
  warm55Paint(true);
  endur55ListPaint();
  st55PaintBest();
  lyric55Render();
  st55SetTab(ST55.tab);
  messa55Draw();
  chord55Draw();
  ribbon55Draw();
  rec55Draw();
  if (ST55.pnTrans) PN.key = pnClampKey(ST55.pnBase + ST55.pnTrans);
  txt('pnKey', pnKeyLabel());
  hud55Paint();
}

/* ---------------- boot ---------------- */

/* ============================================================
   v6.0 — 초단순 연습 집중 모드 (기본 화면)
   ============================================================ */
/* ============================================================
   v6.1 — 칸 작업실 (숨김 없는 모듈식 UI)
   v6.3.1 — 화면 전환(탭): 한 번에 한 칸만 열어 세로 스크롤을 없앤다.
   칸 바는 토글이 아니라 탭이 되었다 — 누르면 그 화면만 보이고
   그 화면 맨 위로 이동한다. ‘모두 펼치기’에서만 일곱 칸이 세로로 펼쳐진다.
   기존 카드는 칸 안으로 옮겨 붙이기만 한다(리스너·캔버스 그대로 유지).
   ============================================================ */
const PANELS_KEY = 'vtl.panels.v1';        /* v6.1 이전 저장값(마이그레이션용) */
const TABS_KEY = 'vtl.tabs.v1';
const PANEL_IDS = ['tools', 'glottis', 'core', 'mouth', 'passaggio', 'trill', 'coach'];
const PANEL_CORE = ['glottis', 'core', 'mouth', 'passaggio', 'trill'];   /* v6.1 디버그 호환 */
const PANEL = { on: {}, tab: 'tools', all: false, lastF0: 0, drawAt: 0 };

/* [칸, 옮길 요소 id, 이 요소 앞에 넣기(없으면 칸 끝)] */
const PANEL_MOVE = [
  ['glottis', 'anGlottis', 'cqDeepCard'],
  ['core', 'coreCard', 'coreDeepCard'],
  ['core', 'tensionCard', null],
  ['core', 'metricsCard', null],
  ['mouth', 'anSagittal', 'vowelMapCard'],
  ['mouth', 'vowelCard', null],
  ['mouth', 'spectrumCard', null],
  ['passaggio', 'passaggioCard', 'pgTechCard'],
  ['passaggio', 'pmapCard', 'pressureCard'],
  ['tools', 'camCard', null],
  ['tools', 'recPanel', null],
  ['tools', 'pianoPanel', null],
  ['coach', 'coachCard', null],
  ['tools', 'timelineCard', null],
];

function panelSlot(id) {
  return document.querySelector('.panel[data-panel="' + id + '"] .panel-body');
}

function panelMoveAll() {
  /* 지금 이 순간(요약)은 칸 위에 항상 둔다 */
  const pulse = $('pulseSlot');
  if (pulse) {
    for (const id of ['hud', 'coreV5']) {
      const el = $(id);
      if (el && el.parentElement !== pulse) pulse.appendChild(el);
    }
  }
  for (const row of PANEL_MOVE) {
    const pid = row[0], id = row[1], before = row[2];
    const el = $(id), slot = panelSlot(pid);
    if (!el || !slot) continue;
    const b = before ? $(before) : null;
    if (b && b.parentElement === slot) slot.insertBefore(el, b);
    else slot.appendChild(el);
  }
  /* v6.3.1 — 안으로 다 옮겨 빈 접이 상자는 감춘다(빈 ‘스펙트럼·빠사지오 지도’ 등) */
  for (const d of document.querySelectorAll('.v5stack > details')) {
    d.hidden = !d.querySelector('.card');
  }
}

function panelLoad() {
  try {
    const raw = localStorage.getItem(TABS_KEY);
    if (raw) {
      const o = JSON.parse(raw);
      if (o && typeof o === 'object') {
        if (PANEL_IDS.indexOf(o.tab) >= 0) PANEL.tab = o.tab;
        PANEL.all = !!o.all;
        return;
      }
    }
    /* v6.1의 ‘켜 둔 칸’ 저장값은 탭 하나(+전체)로 옮긴다 */
    const old = localStorage.getItem(PANELS_KEY);
    if (old) {
      const a = JSON.parse(old);
      if (Array.isArray(a)) {
        const first = PANEL_IDS.filter((id) => a.indexOf(id) >= 0)[0];
        if (first) PANEL.tab = first;
        PANEL.all = a.length >= PANEL_IDS.length;
      }
    }
  } catch (e) { /* storage unavailable */ }
  if (PANEL_IDS.indexOf(PANEL.tab) < 0) PANEL.tab = PANEL_IDS[0];
}

function panelSave() {
  try { localStorage.setItem(TABS_KEY, JSON.stringify({ tab: PANEL.tab, all: !!PANEL.all, v: '7.0.0' })); } catch (e) { /* ignore */ }
}

function panelCount() { return PANEL.all ? PANEL_IDS.length : 1; }

function panelEl(id) { return document.querySelector('.panel[data-panel="' + id + '"]'); }
function panelChip(id) { return document.querySelector('.pchip[data-panel="' + id + '"]'); }

function panelApply(persist) {
  const all = !!PANEL.all;
  for (const id of PANEL_IDS) {
    const on = all || id === PANEL.tab;
    PANEL.on[id] = on;
    const p = panelEl(id);
    if (p) {
      p.hidden = !on;
      p.classList.toggle('is-tab-active', !all && id === PANEL.tab);
    }
    const chip = panelChip(id);
    if (chip) {
      chip.classList.toggle('is-on', on);
      chip.setAttribute('aria-pressed', on ? 'true' : 'false');
      if (!all && id === PANEL.tab) chip.setAttribute('aria-current', 'true');
      else chip.removeAttribute('aria-current');
    }
  }
  document.body.classList.toggle('tab-mode', !all);
  document.body.classList.toggle('all-panels', all);
  const hint = $('pbHint');
  if (hint) {
    hint.textContent = all
      ? '7칸 모두 펼침 · 탭을 누르면 그 화면으로 이동 · 선택은 이 기기에 기억됩니다'
      : '탭을 누르면 그 화면만 열립니다 · ‘모두 펼치기’는 7칸을 한 번에';
  }
  const bo = $('pbOne'), ba = $('pbAll');
  if (bo) bo.classList.toggle('is-on', !all);
  if (ba) ba.classList.toggle('is-on', all);
  panelRedraw();
  if (persist !== false) panelSave();
}

/* 탭을 누르면 그 화면 맨 위로 — 상단 고정 바에 가리지 않게 띄운다.
   화면 전환이라 미끄러지는 애니메이션 없이 바로 옮긴다(긴 칸에서도 즉시). */
function panelScrollTop() {
  const deck = $('panelDeck'), bar = $('topbar');
  if (!deck) return;
  if (window.scrollY < 160) document.body.classList.add('is-scrolled');
  const h = bar ? bar.getBoundingClientRect().height : 0;
  const y = Math.max(0, Math.round(window.scrollY + deck.getBoundingClientRect().top - h - 6));
  if (Math.abs(y - window.scrollY) > 3) window.scrollTo({ top: y });
  if (window.scrollY <= 120) document.body.classList.remove('is-scrolled');
}

function panelSelect(id, opts) {
  if (PANEL_IDS.indexOf(id) < 0) return;
  PANEL.tab = id;
  PANEL.all = false;
  panelApply();
  if (!opts || opts.scroll !== false) panelScrollTop();
}

function panelAll(on) {
  PANEL.all = !!on;
  panelApply();
  if (PANEL.all) panelScrollTop();
}

function panelSet(id, on) {
  if (PANEL_IDS.indexOf(id) < 0) return;
  if (on) { PANEL.tab = id; PANEL.all = false; }
  else {
    PANEL.all = false;
    if (PANEL.tab === id) PANEL.tab = PANEL_IDS.filter((k) => k !== id)[0];
  }
  panelApply();
}

function panelRedraw() {
  requestAnimationFrame(() => {
    try { drawVowelChart(); drawRange(); drawTimeline(); } catch (e) { /* ignore */ }
    try { panelPaint(null); } catch (e) { /* ignore */ }
  });
}

function panelBoot() {
  panelMoveAll();
  document.body.classList.add('panel-mode');
  PANEL.on = {};
  panelLoad();
  for (const c of document.querySelectorAll('.pchip[data-panel]')) {
    c.addEventListener('click', () => panelSelect(c.dataset.panel));
  }
  const bo = $('pbOne');
  if (bo) bo.addEventListener('click', () => panelSelect(PANEL.tab));
  const ba = $('pbAll');
  if (ba) ba.addEventListener('click', () => panelAll(!PANEL.all));
  panelApply(false);
  /* 3초 드릴 버튼(이제 항상 보임) */
  const fd = $('focusDrillBtn');
  if (fd) fd.addEventListener('click', () => {
    if (DRILL.on) { v5DrillStop(); return; }
    const first = (DRILL.lastItems || []).find((x) => x.goal);
    if (first) v5DrillStart(first.key);
    else {
      const d = $('foldRx');
      if (d) { d.open = true; try { d.scrollIntoView({ behavior: 'smooth', block: 'start' }); } catch (e) { d.scrollIntoView(); } }
    }
  });
  const fs = $('focusDrillStop');
  if (fs) fs.addEventListener('click', v5DrillStop);
  /* v6.1 — 스크롤하면 상단 바를 접어 칸 선택·지금 조언만 남긴다 */
  let scrRaf = 0;
  window.addEventListener('scroll', () => {
    if (scrRaf) return;
    scrRaf = requestAnimationFrame(() => {
      scrRaf = 0;
      document.body.classList.toggle('is-scrolled', window.scrollY > 120);
    });
  }, { passive: true });
}

function focusBoot() { panelBoot(); }   /* boot()가 부르는 기존 이름 유지 */

/* ============================================================
   v6.3.1 — 오선지 접기 (작업 칸을 볼 때 세로 공간 아끼기)
   접으면 머리줄과 지금 음 한 줄만 남는다. 상태는 이 기기에 기억.
   ============================================================ */
const STAFF_FOLD_KEY = 'vtl.staffFold.v1';
function staffFoldBoot() {
  const btn = $('staffFoldBtn'), card = $('staffCard');
  if (!btn || !card) return;
  const set = (open, persist) => {
    card.classList.toggle('is-folded', !open);
    btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    btn.textContent = open ? '▾ 접기' : '▸ 펼치기';
    if (persist !== false) { try { localStorage.setItem(STAFF_FOLD_KEY, open ? '1' : '0'); } catch (e) { /* ignore */ } }
    try { panelRedraw(); } catch (e) { /* ignore */ }
  };
  let open = true;
  try { if (localStorage.getItem(STAFF_FOLD_KEY) === '0') open = false; } catch (e) { /* ignore */ }
  set(open, false);
  btn.addEventListener('click', () => set(btn.getAttribute('aria-expanded') !== 'true'));
}

/* ============================================================
   v6.1 — 립트릴 정밀 분석
   analyser의 시간영역 버퍼(8192샘플)를 약 4.2ms 블록으로 나눠 RMS
   포락선을 240Hz로 1초 남짓 쌓고, 10–45Hz 자기상관으로 입술 떨림
   주파수·규칙성·유지율을 잰다. 성대 접촉은 최근 1초 프레임의 유성 비율로 본다.
   ============================================================ */
const TRILL_RATE = 240;
const TRILL = { buf: null, n: 0, at: 0, feedAt: 0, hz: null, reg: 0, sustain: 0, depth: 0, voiced: 0, pitch: null, h1h2: null, state: 'idle' };

function trillInit() {
  if (!TRILL.buf) TRILL.buf = new Float32Array(TRILL_RATE * 2);
}
function trillPush(v) {
  trillInit();
  const b = TRILL.buf, n = b.length;
  if (TRILL.n < n) { b[TRILL.n++] = v; } else { b.copyWithin(0, 1); b[n - 1] = v; }
}
function trillFeed(L, buf, sr) {
  if (!buf || !buf.length) return;
  const block = Math.max(24, Math.round(sr / TRILL_RATE));
  const blocks = Math.floor(buf.length / block);
  if (blocks < 6) return;
  trillInit();
  /* 틱 사이에 새로 들어온 시간만큼만 넣는다 — 벽시계가 아니라 오디오 시간 기준이라
     rAF 틱 간격이 흔들려도 240Hz 포락선의 시간축이 정확하다. */
  const now = performance.now();
  const elapsed = TRILL.feedAt ? (now - TRILL.feedAt) / 1000 : 0.05;
  TRILL.feedAt = now;
  let take = Math.round((elapsed * sr) / block);
  take = Math.max(1, Math.min(blocks, take));
  for (let b = blocks - take; b < blocks; b++) {
    const off = b * block;
    let s = 0;
    for (let i = 0; i < block; i++) { const x = buf[off + i] || 0; s += x * x; }
    trillPush(Math.sqrt(s / block));
  }
  TRILL.at = performance.now();
}
function trillSeries(count) {
  const b = TRILL.buf, n = TRILL.n;
  if (!b || !n) return new Float32Array(0);
  const k = Math.min(count, n);
  const out = new Float32Array(k);
  const start = n - k;
  for (let i = 0; i < k; i++) out[i] = b[start + i];
  return out;
}
function trillState(t, hz, reg) {
  const lvl = t.meanDb == null ? (S.live.inDb == null ? -120 : S.live.inDb) : t.meanDb;
  if (!t.at || performance.now() - t.at > 700 || lvl < -62) return 'idle';
  if (hz == null || reg < 22) {
    if (t.depth >= 55 && t.voiced < 25) return 'unvoiced';
    if (t.depth < 45) return 'still';
    return 'broken';
  }
  if (reg < 45 || t.sustain < 45) return 'broken';
  if (hz > 33) return 'fast';
  if (hz < 14 && t.depth > 55 && lvl > -26) return 'press';
  return t.voiced >= 45 ? 'good' : 'unvoiced';
}
function trillAnalyze() {
  const t = TRILL;
  const now = performance.now();
  const W = Math.round(TRILL_RATE * 0.6);
  if (!t.at || now - t.at > 700 || t.n < W) {
    if (t.n < W) { t.state = 'idle'; t.hz = null; t.reg = 0; t.sustain = 0; t.depth = 0; }
    else t.state = trillState(t, null, 0);
    return t;
  }
  const x = trillSeries(W);
  let mean = 0;
  for (let i = 0; i < W; i++) mean += x[i];
  mean /= W;
  let mx = 0, mn = 1e9, ss = 0;
  for (let i = 0; i < W; i++) {
    const d = x[i] - mean;
    ss += d * d;
    if (x[i] > mx) mx = x[i];
    if (x[i] < mn) mn = x[i];
  }
  const rms = Math.sqrt(ss / W);
  t.meanDb = Math.round(20 * Math.log10(Math.max(1e-7, mean)));
  t.segDepth = [];
  t.depth = mean > 1e-5 ? Math.round(clamp((mx - mn) / (mean * 1.2), 0, 1) * 100) : 0;

  /* 정규화 자기상관 — lag 5..24 (48~10Hz) */
  const lo = Math.max(4, Math.floor(TRILL_RATE / 45));
  const hi = Math.min(W >> 1, Math.ceil(TRILL_RATE / 10));
  const rs = [];
  let bestLag = 0, bestR = 0;
  for (let lag = lo; lag <= hi; lag++) {
    let num = 0, a = 0, b2 = 0;
    for (let i = 0; i + lag < W; i++) {
      const p = x[i] - mean, q = x[i + lag] - mean;
      num += p * q; a += p * p; b2 += q * q;
    }
    const r = a > 1e-12 && b2 > 1e-12 ? num / Math.sqrt(a * b2) : 0;
    rs.push(r);
    if (r > bestR) { bestR = r; bestLag = lag; }
  }
  let hz = null, reg = 0;
  if (bestLag && bestR > 0.22 && rms > 0.004) {
    /* 2주기·3주기 지연도 상관이 높아 배음(저주파)으로 잘못 잡힌다 —
       최고 상관의 90% 이상인 가장 짧은 지연을 기본 주기로 고른다 */
    const floorR = Math.max(0.22, bestR * 0.97);
    let pickIdx = bestLag - lo;
    for (let i = 0; i < rs.length; i++) {
      if (rs[i] >= floorR) { pickIdx = i; break; }
    }
    bestLag = lo + pickIdx;
    bestR = rs[pickIdx];
    const r0 = pickIdx > 0 ? rs[pickIdx - 1] : bestR;
    const r2 = pickIdx + 1 < rs.length ? rs[pickIdx + 1] : bestR;
    const den = r0 - 2 * bestR + r2;
    const delta = Math.abs(den) > 1e-9 ? clamp((0.5 * (r0 - r2)) / den, -0.5, 0.5) : 0;
    hz = TRILL_RATE / (bestLag + delta);
    reg = clamp((bestR - 0.22) / 0.6, 0, 1) * 100;
  }

  /* 유지율 — 0.6초 창을 6조각으로 나눠 변조가 살아 있는 비율 */
  const per = Math.max(4, Math.floor(W / 6));
  let seg = 0, good = 0;
  for (let s0 = 0; s0 + per <= W; s0 += per) {
    let hi2 = 0, lo2 = 1e9, m2 = 0;
    for (let i = s0; i < s0 + per; i++) { m2 += x[i]; if (x[i] > hi2) hi2 = x[i]; if (x[i] < lo2) lo2 = x[i]; }
    m2 /= per;
    seg++;
    const sd = m2 > 1e-5 ? (hi2 - lo2) / (m2 * 1.2) : 0;
    t.segDepth.push(+sd.toFixed(2));
    if (sd > 0.28) good++;
  }
  t.sustain = seg ? Math.round((good / seg) * 100) : 0;

  /* 성대 접촉 — 최근 1초 프레임의 유성 비율 */
  const fr = S.live.frames.filter((f) => f.t > S.live.now - 1.0);
  t.voiced = fr.length ? Math.round((fr.filter((f) => f.f0 > 0 && f.conf > 0.5).length / fr.length) * 100) : 0;
  const ps = fr.filter((f) => f.f0 > 0 && f.conf > 0.55).map((f) => f.f0);
  if (ps.length >= 3) {
    const m = median(ps);
    t.pitch = Math.round(std(ps.map((f) => 1200 * Math.log2(f / m))));
  } else t.pitch = null;
  const hs = fr.filter((f) => f.h1h2 != null).map((f) => f.h1h2);
  t.h1h2 = hs.length >= 3 ? median(hs) : null;
  t.hz = hz;
  t.reg = Math.round(reg);
  t.state = trillState(t, hz, reg);
  return t;
}

/* ============================================================
   v6.1 — 칸별 페인트
   ============================================================ */
const VMAP = { cur: null, trail: [] };

function panelErr(part, e) {
  PANEL.err = PANEL.err || {};
  const k = part + ': ' + (e && e.message ? e.message : String(e));
  PANEL.err[k] = (PANEL.err[k] || 0) + 1;
}

function panelPaint(ev) {
  if (!document.body.classList.contains('panel-mode')) return;  const now = performance.now();
  const s = v5Fresh() ? S.live.v5s : null;
  try { panelPaintCq(s, ev); } catch (e) { panelErr('cq', e); }
  try { panelPaintCore(ev); } catch (e) { panelErr('core', e); }
  try { panelPaintMouth(s, ev); } catch (e) { panelErr('mouth', e); }
  try { panelPaintPass(s, ev); } catch (e) { panelErr('pass', e); }
  try { panelPaintTrill(now); } catch (e) { panelErr('trill', e); }
  if (now - (PANEL.drawAt || 0) > 90) {
    PANEL.drawAt = now;
    try { drawVowelMap(); } catch (e) { /* ignore */ }
    try { drawPgzLadder(); } catch (e) { /* ignore */ }
    try { drawPressure(); } catch (e) { /* ignore */ }
    try { drawTrillEnvelope(); } catch (e) { /* ignore */ }
  }
}

/* ---- 1. 성대 접촉률 심층 ---- */
function panelPaintCq(s, ev) {
  const band = genre55Band().cq;
  const zone = $('cqZone');
  if (zone) { zone.style.left = band[0] + '%'; zone.style.width = Math.max(8, band[1] - band[0]) + '%'; }
  const bt = $('cqBandText');
  if (bt) bt.textContent = '적정 ' + band[0] + '–' + band[1] + '% (' + GENRES55[ST55.genre].kr + ')';
  const badge = $('cqStateBadge');
  const needle = $('cqNeedle');
  const ready = !!(s && ev && ev.f0 > 0);
  if (!ready) {
    txt('cqBig', '—');
    if (needle) needle.style.left = '50%';
    txt('cqStateBadge', '측정 대기');
    setTone(badge, 'idle');
    txt('cqH1H2', '—'); txt('cqTilt', '—'); txt('cqStab', '—');
    txt('cqZoneLabel', '적정 구간');
    txt('cqCause', S.live.active ? '소리를 내면 지금 접촉 상태의 원인을 짚어 드립니다' : '실시간 분석을 켜고 소리를 내면 접촉 상태를 분석합니다');
    txt('cqFix', '접촉률 ' + band[0] + '–' + band[1] + '% 밖이면 바로 할 한 가지를 표시합니다');
    return;
  }
  const cq = Math.round(s.cq);
  txt('cqBig', String(cq));
  if (needle) needle.style.left = clamp(s.cq, 0, 100).toFixed(1) + '%';
  txt('cqZoneLabel', cq >= band[0] && cq <= band[1] ? '적정 구간' : cq < band[0] ? '기식 쪽' : '압착 쪽');

  const h = s.h == null ? null : s.h;
  txt('cqH1H2', h == null ? '—' : (h >= 0 ? '+' : '') + h.toFixed(1) + ' dB');
  const tl = ev.tension && ev.tension.bright != null ? ev.tension.bright : null;
  txt('cqTilt', tl == null ? '—' : tl.toFixed(1) + ' dB');
  const rec = v5RecentFrames(2.2).filter((f) => f.cq != null && f.f0 > 0).map((f) => f.cq);
  let stab = null;
  if (rec.length >= 4) {
    const m = median(rec);
    const cv = m > 0.01 ? (std(rec) / m) * 100 : 0;
    stab = Math.round(clamp(100 - cv * 2.2, 0, 100));
    txt('cqStab', stab + '%');
    const el = $('cqStab');
    if (el) el.title = '접촉 변동성 ' + cv.toFixed(1) + '% · 최근 2초';
  } else txt('cqStab', '—');

  let key, label, cause, fix;
  const lowCut = band[0] - 8, highCut = band[1] + 12;
  if (cq < lowCut || (h != null && h > 9)) {
    key = 'leak';
    label = '성문 틈·기식';
    cause = 'H1−H2 ' + (h == null ? '—' : h.toFixed(1) + 'dB') + ' · 성문이 덜 닫혀 첫 배음에 기식이 섞입니다 (접촉률 ' + cq + '%)';
    fix = '공기를 조금 덜 내보내고 성대를 살짝 만나는 느낌으로 [아] 3초 — 숨을 참지 말고 얇게 얹으세요';
  } else if (cq > highCut || (h != null && h < -10)) {
    key = 'press';
    label = '과압 압착';
    cause = 'H1−H2 ' + (h == null ? '—' : h.toFixed(1) + 'dB') + ' · 성대를 눌러 닫아 배음이 깎입니다 (접촉률 ' + cq + '%)';
    fix = '[흐—으] 5초로 성문을 가볍게 연 뒤 같은 음으로 [아] — 턱·설골을 놓고 하복부 탄성만 씁니다';
  } else if (cq > band[1] + 3) {
    key = 'tight';
    label = '고접촉·벨팅';
    cause = '접촉률 ' + cq + '% · ' + GENRES55[ST55.genre].kr + ' 적정 ' + band[0] + '–' + band[1] + '%보다 단단한 접촉입니다';
    fix = '음량을 조금 줄이고 광대·입 공간을 열어 성문 저항을 낮추세요 — 벨팅이면 지금 접촉은 힘을 쓰는 대신 지지로';
  } else {
    key = 'good';
    label = '적정 접촉';
    cause = '접촉률 ' + cq + '% · ' + GENRES55[ST55.genre].kr + ' 적정 ' + band[0] + '–' + band[1] + '% 안, H1−H2 ' + (h == null ? '—' : h.toFixed(1) + 'dB');
    fix = '지금 접촉을 유지하며 모음만 [아]→[오]로 바꿔 보세요 — 접촉이 무너지지 않는지 확인';
  }
  if (stab != null && stab < 62) {
    fix += ' · 접촉이 흔들립니다(안정도 ' + stab + '%) — 음량을 고르게, 한 호흡 안에서';
  }
  txt('cqStateBadge', label);
  setTone(badge, key === 'good' ? 'good' : key === 'leak' || key === 'press' ? 'warn' : 'soft');
  txt('cqCause', cause);
  txt('cqFix', fix);
}

/* ---- 2. 코어·아포지오 ---- */
function panelPaintCore(ev) {
  const sup = ev ? ev.support : null;
  const ten = ev ? ev.tension : null;
  txt('cpSup', sup ? sup.score + '%' : '—');
  if ($('cpSupBar')) $('cpSupBar').style.width = sup ? clamp(sup.score, 0, 100) + '%' : '0%';
  txt('cpCv', sup ? Math.round(sup.cv * 100) + '%' : '—');
  txt('cpRough', sup ? '±' + Math.round(sup.rough) + '¢' : '—');
  txt('cpBadge', sup ? sup.label : '발성 대기');
  setTone($('cpBadge'), sup ? (sup.score >= 70 ? 'good' : sup.score >= 45 ? 'soft' : 'warn') : 'idle');

  const z = ev && ev.f0 > 0 ? ev.zone.code : -1;
  const weak = !!(sup && sup.score < 45);
  const chain = {
    toe: z >= 2 || weak,
    ankle: z >= 2,
    knee: z >= 2,
    pelvis: z >= 1 || weak,
    rib: z >= 0,
    crown: z >= 2,
  };
  for (const el of document.querySelectorAll('#cpChain span')) {
    const k = el.dataset.k;
    el.classList.toggle('is-on', !!chain[k]);
    el.classList.toggle('is-alert', (k === 'pelvis' || k === 'rib') && weak);
  }
  const zip = $('cpAlignMsg');
  if (zip) {
    zip.textContent = z < 0
      ? '몸의 정렬은 시각 가이드 — 무릎은 잠그지 않고, 갈비 확장을 이완으로 유지합니다'
      : z >= 2
        ? '2차 구간 · 발끝까지 지지선 유지, 골반·둔근으로 바닥을 지탱하고 정수리까지 세웁니다'
        : z >= 1
          ? '1차 구간 · 무릎을 잠그지 말고 골반·둔근으로 바닥을 지지, 갈비는 옆으로 연 채'
          : '낮은 구간 · 갈비·횡격막 확장을 이완으로 유지 — 배로 밀어내지 않습니다';
  }

  /* 카메라 자세 스캔 */
  if (CAM.on && CAM.sm) {
    const p = CAM.sm.pitch, r = CAM.sm.roll;
    txt('cpPitch', (p >= 0 ? '+' : '') + p.toFixed(0) + '°');
    txt('cpRoll', (r >= 0 ? '+' : '') + r.toFixed(0) + '°');
    txt('cpCheek', CAM.delta ? (CAM.delta.liftPct >= 0 ? '+' : '') + CAM.delta.liftPct.toFixed(0) + '%' : '—');
    const notes = [];
    if (Math.abs(p) > 10) notes.push(p > 0 ? '고개가 들렸습니다 — 턱을 살짝 당겨 정수리로 세우기' : '고개가 내려갔습니다 — 시선을 정면에');
    if (Math.abs(r) > 7) notes.push('고개가 기울었습니다 — 양 어깨 높이를 맞추기');
    if (CAM.delta && CAM.delta.liftPct < -8) notes.push('광대가 처졌습니다 — 윗볼을 올려 웃는 얼굴');
    const cm = $('cpCamMsg');
    if (cm) { cm.textContent = notes.length ? notes.join(' · ') : '자세 균형 양호 — 고개·어깨·턱이 정렬돼 있습니다 (영상은 기기 안에서만)'; cm.classList.toggle('warn', notes.length > 0); }
  } else {
    txt('cpPitch', '—'); txt('cpRoll', '—'); txt('cpCheek', '—');
    const cm = $('cpCamMsg');
    if (cm) { cm.textContent = '카메라를 켜면 목·어깨·턱 기울기를 함께 스캔합니다 (영상은 기기 안에서만)'; cm.classList.remove('warn'); }
  }

  const adv = $('cpAdvice');
  if (adv) {
    let msg, warn = false;
    if (!sup) msg = S.live.active ? '소리를 조금 길게 내면 지지 안정도를 잽니다' : '실시간 분석을 켜고 소리를 내면 지지·정렬·텐션을 합친 조언이 나옵니다';
    else if (sup.score < 45) { msg = '갈비 확장 유지가 흔들립니다 — 갈비를 옆으로 연 채 “스” 5초로 천천히 내보내고, 같은 압력으로 [아]'; warn = true; }
    else if (sup.score < 70) msg = '지지 보통 — 하복부는 밀지 말고 확장된 상태로 버티며 음량을 고르게';
    else msg = '지지 안정 — 갈비·횡격막 확장이 유지되고 있습니다. 같은 지지로 모음만 바꿔 보세요';
    if (ten && ten.score > 70) { msg += ' · 목·턱 텐션 ' + ten.score + ' — 어깨를 내리고 턱 힘을 빼세요'; warn = true; }
    else if (ten && ten.score < 34 && sup && sup.score >= 45) msg += ' · 이완은 좋지만 성문 접촉이 적습니다 — 공기를 조금 줄이세요';
    adv.textContent = msg;
    adv.classList.toggle('warn', warn);
  }
}

/* ---- 3. 입안·혀·모음 ---- */
function panelPaintMouth(s, ev) {
  const sm = S.live.smooth;
  const cur = (ev && ev.f1 > 0 && ev.f2 > 0)
    ? { f1: ev.f1, f2: ev.f2 }
    : (sm && sm.f1 > 0 && sm.f2 > 0 ? { f1: sm.f1, f2: sm.f2 } : null);
  const ready = !!(s && cur);
  const badge = $('vmNowBadge');
  if (ready) {
    const near = nearestVowel(cur.f1, cur.f2);
    VMAP.cur = { f1: cur.f1, f2: cur.f2, sym: near ? near.sym : '—' };
    if (badge) badge.textContent = '[' + (near ? near.sym : '—') + '] 근처';
    if (VMAP.trail.length === 0 || Math.abs(VMAP.trail[VMAP.trail.length - 1].f1 - cur.f1) > 1) VMAP.trail.push({ f1: cur.f1, f2: cur.f2 });
    while (VMAP.trail.length > 60) VMAP.trail.shift();
  } else {
    VMAP.cur = null;
    if (badge) badge.textContent = '대기';
  }
  const pal = s ? Math.round(s.palatal) : null;
  txt('vmPalatal', pal == null ? '—' : pal + '%');
  const rest = pal == null ? null : 100 - pal;
  const velar = rest == null ? null : Math.round(rest * 0.62);
  txt('vmVelar', velar == null ? '—' : velar + '%');
  txt('vmPharynx', rest == null ? '—' : (rest - velar) + '%');
  const adv = $('vmAdvice');
  if (!adv) return;
  if (!ready) {
    adv.textContent = S.live.active
      ? (ev && ev.f0 > 0 ? 'F1·F2가 안정되면 모음 위치를 표시합니다 — 모음을 조금 길게 불러 보세요' : '소리를 내면 지금 모음과 혀 위치에 맞는 교정을 표시합니다')
      : '실시간 분석을 켜고 [이·에·아·오·우]를 이어 부르면 모음별 위치가 채워집니다';
    adv.classList.remove('warn');
    return;
  }
  const near = ready ? nearestVowel(cur.f1, cur.f2) : null;
  let msg = '[' + (near ? near.sym : '—') + '] 근처 · F1 ' + Math.round(cur.f1) + ' / F2 ' + Math.round(cur.f2) + ' Hz';
  let warn = false;
  if (ev && ev.tongue && ev.tongue.backed) { msg += ' · 혀뿌리가 뒤로 당겨져 소리가 눌립니다 — 혀끝은 아래 치아 뒤, 설대는 넓게'; warn = true; }
  else if (pal != null && pal < 40) { msg += ' · 연구개 쪽(뒤)으로 기울어요 — 윗니 뒤 경구개에 소리가 닿는 느낌으로'; warn = true; }
  else if (pal != null && pal > 62) { msg += ' · 앞쪽에만 몰려 있어요 — [오]·[우]로 목 안쪽을 열어 보세요'; warn = true; }
  else msg += ' · 경구개·연구개 균형 양호, 혀끝·혀등·설대가 떠 있습니다';
  if (near && (near.key === 'i' || near.key === 'e')) msg += ' · 입꼬리는 옆으로, 턱은 그대로';
  else if (near && (near.key === 'o' || near.key === 'u')) msg += ' · 입술은 둥글게, 연구개는 높게';
  adv.textContent = msg;
  adv.classList.toggle('warn', warn);
}

/* ---- 4. 빠사지오·압력 ---- */
function panelPaintPass(s, ev) {
  const v = voiceType();
  txt('pgzBadge', v.kr + ' · 1차 ' + v.primoLabel + ' / 2차 ' + v.secLabel);
  const on = !!(ev && ev.f0 > 0);
  const zone = ev ? ev.zone : null;
  txt('pgzNow', on ? (zone.code === 0 ? '저음역' : zone.label) : '—');
  const f1f0 = ev && ev.f1 > 0 && ev.f0 > 0 ? ev.f1 / ev.f0 : null;
  txt('pgzF1f0', f1f0 ? f1f0.toFixed(2) + '×f0' : '—');
  txt('pgzCt', s ? Math.round(s.ct) + '%' : '—');

  const style = styleMode();
  const lim = style === 'classical' ? 3.4 : 4.6;
  let cover;
  if (!on) cover = '1차·2차 구간에서 모음을 둥글게 좁히는 정도를 봅니다';
  else if (zone.code === 1 || zone.code === 1.5 || zone.code === 2) {
    cover = f1f0 && f1f0 > lim
      ? 'F1이 f0의 ' + f1f0.toFixed(1) + '배 — 목표 ' + lim + '배 안쪽으로 모음을 [ɔ] 쪽으로 더 둥글게, 턱은 그대로'
      : 'F1 ' + (f1f0 ? f1f0.toFixed(1) + '×f0' : '—') + ' · 커버링 안정 — 지금 모음 형태 유지';
  } else if (zone.code >= 3) cover = '고음역 — 모음 수정(aggiustamento)으로 공명을 위로, 턱 힘은 빼기';
  else cover = '저음역 — 말하듯 편하게, 다음 경계 전에 모음을 미리 살짝 좁혀 두세요';

  const lar = $('pgzLarynx');
  if (lar) {
    lar.textContent = !on ? '후두가 올라가지 않고 설골이 놓인 상태를 유지하세요'
      : ev.tongue && ev.tongue.backed ? '혀뿌리·설대가 뒤로 당겨져 후두가 올라갑니다 — 혀끝을 아래 치아 뒤에 두고 설골을 놓으세요'
        : '후두 안정 · 설골이 놓여 있습니다 (혀 상태 ' + (ev.tongue ? ev.tongue.bodyLabel : '—') + ')';
    lar.classList.toggle('warn', !!(on && ev.tongue && ev.tongue.backed));
  }
  const covEl = $('pgzCover');
  if (covEl) { covEl.textContent = cover; covEl.classList.toggle('warn', !!(on && (zone.code === 1 || zone.code === 1.5 || zone.code === 2) && f1f0 && f1f0 > lim)); }

  let ct;
  if (!on) ct = '경계에 가까워지면 CT 신전 전환 타이밍을 알려 드립니다';
  else {
    const f0 = ev.f0;
    let nextHz = 0, which = '';
    if (f0 < v.primo[0]) { nextHz = v.primo[0]; which = '제1'; }
    else if (f0 < v.sec[0]) { nextHz = v.sec[0]; which = '제2'; }
    if (nextHz > f0) {
      const st = 12 * Math.log2(nextHz / f0);
      ct = which + ' 빠사지오까지 ' + st.toFixed(1) + '반음 — ' + (st < 2
        ? 'CT 신전을 미리 걸어 두고 숨은 고르게, 모음은 조금 더 둥글게'
        : '아직 여유 — 지지 유지하며 같은 모음으로 올라가기');
    } else ct = '고음역 — CT 신전(성대 길이) 유지, 모음 수정으로 음정을 얹으세요';
    if (s) ct += ' · CT ' + Math.round(s.ct) + '% / TA ' + Math.round(s.ta) + '%';
  }
  txt('pgzTech', ct);

  /* 압력 지도 */
  const lvl = S.live.inDb == null ? -120 : S.live.inDb;
  const prs = clamp((lvl + 55) / 38, 0, 1);
  const resist = ev ? clamp(0.55 * ev.add.add + 0.45 * (ev.add.h1h2 == null ? 0.5 : clamp(0.5 - ev.add.h1h2 / 40, 0, 1)), 0, 1) : 0.5;
  PANEL.prs = on ? prs : null;
  PANEL.resist = on ? resist : null;
  txt('prPressure', on ? Math.round(prs * 100) + '%' : '—');
  txt('prResist', on ? Math.round(resist * 100) + '%' : '—');
  const pb = $('prBadge');
  let pkey, plabel, padv;
  if (!on) {
    pkey = 'idle'; plabel = '측정 대기';
    padv = '소리를 내면 압력 밸런스와 호흡 압력 조절법을 알려 드립니다';
  } else if (prs >= 0.6 && resist < 0.35) {
    pkey = 'warn'; plabel = '바람 누출(접촉 부족)';
    padv = '공기 압력에 비해 성대가 덜 닫혀 있습니다 — 공기를 조금 덜 내보내고 성대를 살짝 만나는 느낌으로';
  } else if (prs > 0.74 && resist > 0.66) {
    pkey = 'warn'; plabel = '과압 밀어붙이기';
    padv = '공기를 덜 밀고 광대·입 공간을 열어 저항을 낮추세요 — 하복부는 밀지 말고 확장 유지';
  } else if (prs < 0.34 && resist < 0.44) {
    pkey = 'warn'; plabel = '압력 부족(바람 누출)';
    padv = '공기 압력을 살짝 올리고 성대 접촉을 조금 더 — 숨을 참지 말고 얇게 얹으세요';
  } else if (prs < 0.34) {
    pkey = 'soft'; plabel = '압력 부족';
    padv = '갈비 확장을 유지한 채 “스”로 압력을 일정하게 만들고 [아]를 얹어 보세요';
  } else if (resist > 0.78) {
    pkey = 'soft'; plabel = '저항 과다';
    padv = '성대를 눌러 닫고 있습니다 — [흐—으]로 성문을 가볍게 연 뒤 같은 음으로';
  } else {
    pkey = 'good'; plabel = '균형 아포지오';
    padv = '압력·저항 균형 — 지금 호흡 압력으로 모음만 바꿔 접촉이 유지되는지 확인하세요';
  }
  txt('prState', plabel);
  txt('prBadge', plabel);
  setTone(pb, pkey);
  const pa = $('prAdvice');
  if (pa) { pa.textContent = padv; pa.classList.toggle('warn', pkey === 'warn'); }
}

/* ---- 5. 립트릴 ---- */
const TRILL_LABEL = {
  idle: '측정 대기', good: '안정적 유성 립트릴', unvoiced: '무성 바람 립트릴',
  broken: '떨림 끊김', press: '고압 잠김', fast: '빠른 떨림', still: '지속음(립트릴 아님)',
};
const TRILL_TEXT = {
  good: ['입술 떨림이 규칙적이고 성대가 함께 울립니다 — 이 상태로 5–10초 유지해 보세요',
    '같은 떨림을 유지한 채 모음을 [아]로 옮겨 보세요 (SOVT 전환)'],
  unvoiced: ['입술은 떨리지만 성대 접촉이 적어 바람 소리 위주입니다',
    '[브르르]에 목소리의 ‘아’를 조금 섞어 유성 립트릴로 만드세요 — 성대 접촉을 살짝 더'],
  broken: ['떨림이 끊깁니다 — 호흡이 부족하거나 턱·입술에 힘이 들어갔습니다',
    '숨은 70%만 들이쉬고 볼·턱 힘을 빼 입술만 가볍게 떨어뜨리세요'],
  press: ['너무 낮고 무거운 떨림 — 공기 압력이 과해 입술이 잠겼습니다',
    '음량을 줄이고 반음 높은 편한 음에서 가볍게 [브르르]'],
  fast: ['떨림이 33Hz보다 빠릅니다 — 입술 긴장이 높습니다',
    '어금니를 살짝 벌리고 입술을 더 느슨하게, 숨은 일정하게'],
  idle: ['립트릴을 시작하면 유성/무성과 유지 상태를 판정합니다',
    '입술을 가볍게 떨어 [브르르] · 턱 힘을 빼고 숨은 일정하게'],
  still: ['입술 떨림이 감지되지 않습니다 — 지금은 지속음입니다',
    '입술을 가볍게 떨어뜨려 [브르르]로 공기를 밀어 보세요'],
};
function panelPaintTrill() {
  const t = trillAnalyze();
  const idle = t.state === 'idle';
  const showHz = !idle && t.state !== 'still' && t.hz != null;
  txt('trillHz', showHz ? t.hz.toFixed(0) : '—');
  const norm = $('trillNorm');
  if (norm) {
    norm.textContent = idle ? '정상 15–32 Hz' : t.hz == null ? '떨림 불규칙' : t.hz >= 15 && t.hz <= 32 ? '정상 범위 15–32 Hz' : t.hz < 15 ? '느림 (<15 Hz)' : '빠름 (>32 Hz)';
  }
  const badge = $('trillBadge');
  txt('trillBadge', TRILL_LABEL[t.state] || '측정 대기');
  setTone(badge, t.state === 'good' ? 'good' : t.state === 'unvoiced' || t.state === 'fast' ? 'soft' : t.state === 'broken' || t.state === 'press' ? 'warn' : 'idle');
  txt('trillReg', idle || t.state === 'still' ? '—' : t.reg + '%');
  txt('trillSustain', idle || t.state === 'still' ? '—' : t.sustain + '%');
  txt('trillPitch', idle || t.pitch == null ? '—' : '±' + t.pitch + '¢');
  txt('trillVoiced', idle ? '—' : t.voiced >= 55 ? '유성 ' + t.voiced + '%' : t.voiced <= 30 ? '무성 ' + t.voiced + '%' : '혼합 ' + t.voiced + '%');
  txt('trillDepth', idle ? '—' : t.depth + '%');
  const pack = TRILL_TEXT[t.state] || TRILL_TEXT.idle;
  txt('trillMsg', pack[0]);
  const fix = $('trillFix');
  if (fix) { fix.textContent = pack[1]; fix.classList.toggle('warn', t.state === 'broken' || t.state === 'press' || t.state === 'unvoiced'); }
  const copy = $('trillCopy');
  if (copy) {
    copy.textContent = idle
      ? (S.live.active ? '립트릴 [브르르]를 하면 떨림 주파수가 여기에 나옵니다' : '실시간 분석을 켜고 입술을 가볍게 떨어 [브르르]')
      : t.hz == null
        ? '떨림 주기가 잡히지 않습니다 — 소리를 조금 더 크고 길게'
        : '입술 떨림 ' + t.hz.toFixed(1) + ' Hz · 규칙성 ' + t.reg + '% · 유성 ' + t.voiced + '%';
  }
}

/* ---- 캔버스: 5모음 포먼트 맵 ---- */
function drawVowelMap() {
  const cv = $('vmapCanvas');
  if (!cv || !cv.offsetWidth) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(4,13,20,0.92)';
  g.fillRect(0, 0, w, h);
  const padL = 30, padR = 12, padT = 20, padB = 22;
  const f1lo = 200, f1hi = 1050, f2lo = 700, f2hi = 2600;
  const X = (f1) => padL + (clamp(f1, f1lo, f1hi) - f1lo) / (f1hi - f1lo) * (w - padL - padR);
  const Y = (f2) => padT + (1 - (clamp(f2, f2lo, f2hi) - f2lo) / (f2hi - f2lo)) * (h - padT - padB);
  g.strokeStyle = 'rgba(120,220,205,0.12)';
  g.lineWidth = 1;
  g.font = '8px JetBrains Mono, ui-monospace, monospace';
  g.fillStyle = 'rgba(150,220,225,0.45)';
  for (const f of [400, 600, 800, 1000]) {
    g.beginPath(); g.moveTo(X(f), padT); g.lineTo(X(f), h - padB); g.stroke();
    g.fillText(String(f), X(f) - 8, h - padB + 11);
  }
  for (const f of [1000, 1400, 1800, 2200]) {
    g.beginPath(); g.moveTo(padL, Y(f)); g.lineTo(w - padR, Y(f)); g.stroke();
    g.fillText(String(f), 3, Y(f) + 3);
  }
  g.fillStyle = 'rgba(160,230,230,0.6)';
  g.fillText('F1 →', w - padR - 22, 11);
  g.fillText('F2 ↑', 2, 11);
  /* 기준 모음 */
  for (const key of VOWEL_KEYS) {
    const v = TGT[key];
    if (!v) continue;
    const x = X(v.f[0]), y = Y(v.f[1]);
    g.beginPath(); g.arc(x, y, 3.2, 0, Math.PI * 2);
    g.fillStyle = 'rgba(120,225,210,0.55)';
    g.fill();
    g.fillStyle = 'rgba(180,240,235,0.8)';
    g.font = 'bold 9px Pretendard, system-ui, sans-serif';
    g.fillText('[' + v.sym + ']', x + 5, y - 4);
  }
  /* 궤적 */
  const tr = VMAP.trail;
  if (tr.length > 1) {
    g.beginPath();
    for (let i = 0; i < tr.length; i++) {
      const x = X(tr[i].f1), y = Y(tr[i].f2);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.strokeStyle = 'rgba(255,190,120,0.35)';
    g.lineWidth = 1.4;
    g.stroke();
  }
  /* 현재 */
  if (VMAP.cur) {
    const x = X(VMAP.cur.f1), y = Y(VMAP.cur.f2);
    g.beginPath(); g.arc(x, y, 6.5, 0, Math.PI * 2);
    g.fillStyle = 'rgba(255,150,90,0.22)';
    g.fill();
    g.beginPath(); g.arc(x, y, 3.4, 0, Math.PI * 2);
    g.fillStyle = '#ffc48a';
    g.fill();
  } else {
    g.fillStyle = 'rgba(160,220,230,0.4)';
    g.font = '9px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('소리를 내면 현재 모음 위치가 표시됩니다', w / 2, h / 2);
    g.textAlign = 'left';
  }
}

/* ---- 캔버스: 성종별 빠사지오 사다리 ---- */
function drawPgzLadder() {
  const cv = $('pgzCanvas');
  if (!cv || !cv.offsetWidth) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  g.clearRect(0, 0, w, h);
  const v = voiceType();
  const lo = v.f0Lo * 0.75, hi = v.f0Hi * 1.08;
  const P = (f) => clamp(Math.log(clamp(f, lo, hi) / lo) / Math.log(hi / lo), 0, 1) * (w - 8) + 4;
  const y0 = 14, bh = 13;
  const zones = [
    { a: lo, b: v.primo[0], fill: 'rgba(90,150,170,0.28)', text: '저음역' },
    { a: v.primo[0], b: v.primo[1], fill: 'rgba(45,212,191,0.55)', text: '제1' },
    { a: v.primo[1], b: v.sec[0], fill: 'rgba(120,150,190,0.26)', text: '' },
    { a: v.sec[0], b: v.sec[1], fill: 'rgba(251,146,120,0.55)', text: '제2' },
    { a: v.sec[1], b: hi, fill: 'rgba(170,100,190,0.28)', text: '고음역' },
  ];
  for (const z of zones) {
    const x1 = P(z.a), x2 = P(z.b);
    g.fillStyle = z.fill;
    g.fillRect(x1, y0, Math.max(1, x2 - x1), bh);
    if (z.text) {
      g.fillStyle = 'rgba(6,18,26,0.85)';
      g.font = 'bold 8.5px Pretendard, system-ui, sans-serif';
      const tw = g.measureText(z.text).width;
      if (x2 - x1 > tw + 4) g.fillText(z.text, x1 + (x2 - x1 - tw) / 2, y0 + bh - 4);
    }
  }
  /* 눈금 */
  g.font = '8px JetBrains Mono, ui-monospace, monospace';
  g.fillStyle = 'rgba(180,220,230,0.55)';
  g.fillText(v.primoLabel, P(v.primo[0]) - 6, y0 + bh + 12);
  g.fillText(v.secLabel, P(v.sec[0]) - 6, y0 + bh + 12);
  g.fillStyle = 'rgba(150,200,215,0.4)';
  g.fillText(Math.round(lo) + 'Hz', 2, h - 2);
  const hzTxt = Math.round(hi) + 'Hz';
  g.fillText(hzTxt, w - g.measureText(hzTxt).width - 2, h - 2);
  /* 현재 음정 */
  const f0 = PANEL.lastF0;
  if (f0 > 0) {
    const x = P(f0);
    g.beginPath();
    g.moveTo(x, y0 - 6);
    g.lineTo(x - 5, y0 - 12);
    g.lineTo(x + 5, y0 - 12);
    g.closePath();
    g.fillStyle = '#ffd089';
    g.fill();
    g.fillRect(x - 1, y0, 2, bh);
  }
}

/* ---- 캔버스: 압력 2축 지도 ---- */
function drawPressure() {
  const cv = $('pressCanvas');
  if (!cv || !cv.offsetWidth) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(4,13,20,0.92)';
  g.fillRect(0, 0, w, h);
  const padL = 26, padR = 10, padT = 10, padB = 20;
  const X = (v) => padL + v * (w - padL - padR);
  const Y = (v) => h - padB - v * (h - padT - padB);
  /* 구역 */
  g.fillStyle = 'rgba(90,170,200,0.14)';
  g.fillRect(X(0), Y(1), X(0.34) - X(0), Y(0) - Y(1));
  g.fillStyle = 'rgba(60,200,180,0.16)';
  g.beginPath();
  g.moveTo(X(0.30), Y(0.36));
  g.lineTo(X(0.62), Y(0.94));
  g.lineTo(X(0.80), Y(0.90));
  g.lineTo(X(0.50), Y(0.28));
  g.closePath();
  g.fill();
  g.fillStyle = 'rgba(250,120,110,0.16)';
  g.beginPath();
  g.moveTo(X(0.66), Y(0.52));
  g.lineTo(X(1), Y(0.62));
  g.lineTo(X(1), Y(1));
  g.lineTo(X(0.72), Y(1));
  g.closePath();
  g.fill();
  /* 축 */
  g.strokeStyle = 'rgba(140,210,220,0.25)';
  g.lineWidth = 1;
  g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(1), Y(0)); g.stroke();
  g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(0), Y(1)); g.stroke();
  g.font = '8px JetBrains Mono, ui-monospace, monospace';
  g.fillStyle = 'rgba(160,220,225,0.55)';
  g.fillText('성문하압 →', w - 66, h - 5);
  g.fillText('저항 ↑', 3, 10);
  g.fillStyle = 'rgba(150,220,220,0.45)';
  g.fillText('압력 부족', X(0.03), Y(0.06));
  g.fillText('과압', X(0.80), Y(0.96));
  g.fillText('균형 아포지오', X(0.40), Y(0.62));
  const prs = PANEL.prs, res = PANEL.resist;
  if (prs != null && res != null) {
    const x = X(clamp(prs, 0, 1)), y = Y(clamp(res, 0, 1));
    g.beginPath(); g.arc(x, y, 8, 0, Math.PI * 2);
    g.fillStyle = 'rgba(255,220,140,0.18)';
    g.fill();
    g.beginPath(); g.arc(x, y, 4, 0, Math.PI * 2);
    g.fillStyle = '#ffd089';
    g.fill();
  } else {
    g.fillStyle = 'rgba(160,220,230,0.4)';
    g.font = '9px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('소리를 내면 지금 압력 위치가 표시됩니다', padL + (w - padL - padR) / 2, h / 2);
    g.textAlign = 'left';
  }
}

/* ---- 캔버스: 립트릴 포락선 ---- */
function drawTrillEnvelope() {
  const cv = $('trillCanvas');
  if (!cv || !cv.offsetWidth) return;
  const { w, h } = fitCanvas(cv);
  const g = cv.getContext('2d');
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(4,13,20,0.92)';
  g.fillRect(0, 0, w, h);
  const N = Math.round(TRILL_RATE * 1.0);
  const x = trillSeries(N);
  const padT = 10, padB = 14;
  if (!x.length) {
    g.fillStyle = 'rgba(160,220,230,0.4)';
    g.font = '9px Pretendard, system-ui, sans-serif';
    g.textAlign = 'center';
    g.fillText('마이크를 켜면 1초 RMS 포락선이 그려집니다', w / 2, h / 2);
    g.textAlign = 'left';
    return;
  }
  let mx = 1e-5;
  for (const v of x) if (v > mx) mx = v;
  g.beginPath();
  for (let i = 0; i < x.length; i++) {
    const px = (i / Math.max(1, x.length - 1)) * w;
    const py = h - padB - clamp(x[i] / mx, 0, 1) * (h - padT - padB);
    if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
  }
  g.strokeStyle = 'rgba(94,234,212,0.85)';
  g.lineWidth = 1.3;
  g.stroke();
  /* 중앙선 */
  g.strokeStyle = 'rgba(255,255,255,0.06)';
  g.beginPath(); g.moveTo(0, h - padB); g.lineTo(w, h - padB); g.stroke();
  /* 검출 주기 표시 */
  const t = TRILL;
  if (t.hz) {
    const periodPx = (t.hz / TRILL_RATE) * w * (Math.min(N, TRILL.n) / N);
    g.strokeStyle = 'rgba(255,190,120,0.35)';
    g.lineWidth = 1;
    for (let px = w; px > 0; px -= Math.max(4, periodPx)) {
      g.beginPath(); g.moveTo(px, padT); g.lineTo(px, h - padB); g.stroke();
    }
  }
  g.fillStyle = 'rgba(150,220,225,0.5)';
  g.font = '8px JetBrains Mono, ui-monospace, monospace';
  g.fillText('최근 1초 RMS', 4, h - 3);
  if (t.hz) {
    const txt2 = t.hz.toFixed(1) + 'Hz';
    g.fillText(txt2, w - g.measureText(txt2).width - 4, 10);
  }
}

/* ============================================================
   v6.3 — 구름이 발성 코치 대화창 (100% 온디바이스·무료)
   내 마이크가 잰 지금·직전 수치를 근거로 성악/SLS 원리와 드릴을 답한다.
   외부 API 없음 — 규칙과 계산만으로 이 기기에서 만든다.
   ============================================================ */
const COACH63 = { seen: 0, turns: 0 };

function c63Reg(code) {
  return code >= 3 ? '2차 위 고음' : code === 2 ? '2차 빠사지오' : code === 1 ? '1차 빠사지오' : '흉성·중저음';
}
function c63Pct(v, unit) { return v == null || !isFinite(v) ? '—' : Math.round(v) + (unit || '%'); }

function coach63Data() {
  const ev = S.ev || {};
  const fr = frameAt(S.playhead) || {};
  const L = S.live || {};
  const nowT = L.now || 0;
  const rec = (L.frames || []).filter((f) => f.t > nowT - 5 && f.f0 > 0);
  const med = (a) => (a.length ? median(a) : null);
  const nasal = med(rec.map((f) => f.nasal).filter((x) => x != null));
  const cqF = med(rec.map((f) => f.cq).filter((x) => x != null));
  const ringF = med(rec.map((f) => f.ring).filter((x) => x != null));
  const f0 = fr && fr.f0 > 0 ? fr.f0 : (rec.length ? rec[rec.length - 1].f0 : 0);
  const v5s = L.v5s || null;
  const st = SLS || {};
  const paths = PATHS && PATHS.oral != null ? { oral: PATHS.oral, nasal: PATHS.nasal, head: PATHS.head } : null;
  const d = {
    has: !!(f0 > 0),
    live: !!(L.active && f0 > 0),
    note: f0 > 0 ? noteLabel(f0) : '—',
    hz: f0 > 0 ? Math.round(f0) : null,
    cents: fr && fr.f0 > 0 ? Math.round(1200 * Math.log2(fr.f0 / midiToFreq(Math.round(freqToMidi(fr.f0))))) : null,
    reg: c63Reg(ev.zone ? ev.zone.code : 0),
    zone: ev.zone ? ev.zone.code : 0,
    vowel: fr.vkey && VOWELS[fr.vkey] ? '[' + VOWELS[fr.vkey].sym + ']' : '—',
    nasal: nasal == null ? null : Math.round(nasal),
    cq: cqF == null ? (v5s ? Math.round(v5s.cq) : null) : Math.round(cqF),
    contact: v5s ? Math.round(v5s.contact) : null,
    support: ev.support ? Math.round(ev.support.score) : null,
    tension: ev.tension ? Math.round(ev.tension.score) : null,
    h1h2: fr && fr.h1h2 != null ? +fr.h1h2.toFixed(1) : (v5s && v5s.h != null ? +v5s.h.toFixed(1) : null),
    ring: ringF == null ? (ev.ring != null ? +ev.ring.toFixed(1) : null) : +ringF.toFixed(1),
    f1: fr && fr.f1 > 0 ? Math.round(fr.f1) : null,
    f2: fr && fr.f2 > 0 ? Math.round(fr.f2) : null,
    h2: f0 > 0 ? Math.round(f0 * 2) : null,
    ratio: fr && fr.f1 > 0 && f0 > 0 ? fr.f1 / f0 : null,
    cover: v5s && isFinite(v5s.coverN) ? v5s.coverN : null,
    paths,
    pos: POS && POS.band !== 'idle' ? POS.score : null,
    posParts: POS ? POS.parts : null,
    tongue: ev.tongue ? ev.tongue : null,
    weakBand: ev.weakBand === true,
    sls: st,
    mouth: CAM && CAM.sm ? CAM.sm.mouthRatio : null,
    mouthTgt: camMouthTarget(),
    phrase: L.lastPhraseEnd || null,
    n5: rec.length,
  };
  const numBits = [];
  if (d.has) {
    numBits.push(d.note + ' ' + d.hz + 'Hz' + (d.cents == null ? '' : ' (' + (d.cents > 0 ? '+' : '') + d.cents + '¢)'));
    numBits.push(d.reg);
    numBits.push('모음 ' + d.vowel);
    if (d.nasal != null) numBits.push('비음 ' + d.nasal + '%');
    if (d.cq != null) numBits.push('접촉률 ' + d.cq + '%');
    if (d.support != null) numBits.push('지지 ' + d.support);
    if (d.tension != null) numBits.push('텐션 ' + d.tension);
    if (d.ring != null) numBits.push('링 ' + d.ring + 'dB');
    if (d.h1h2 != null) numBits.push('H1−H2 ' + d.h1h2 + 'dB');
    if (d.f1 && d.f2) numBits.push('F1 ' + d.f1 + ' / F2 ' + d.f2 + 'Hz');
    if (d.paths) numBits.push('입 ' + d.paths.oral + ' · 코 ' + d.paths.nasal + ' · 두성 ' + d.paths.head + '%');
    if (d.pos != null) numBits.push('포지션 ' + d.pos + '%');
  }
  d.nums = numBits.join(' · ');
  const when = new Date();
  const p2 = (n) => (n < 10 ? '0' : '') + n;
  d.copy = d.has
    ? '[성대·발성 랩 v' + VER.web + '] 내 소리 수치 · ' + when.getFullYear() + '-' + p2(when.getMonth() + 1) + '-' + p2(when.getDate()) + ' ' + p2(when.getHours()) + ':' + p2(when.getMinutes()) + '\n'
      + '음정 ' + d.note + ' ' + d.hz + 'Hz' + (d.cents == null ? '' : ' (' + (d.cents > 0 ? '+' : '') + d.cents + '¢)') + ' · ' + d.reg + ' · 모음 ' + d.vowel + '\n'
      + '비음 ' + c63Pct(d.nasal) + ' · 접촉률 ' + c63Pct(d.cq) + ' · 지지 ' + c63Pct(d.support, '') + ' · 텐션 ' + c63Pct(d.tension, '') + ' · H1−H2 ' + (d.h1h2 == null ? '—' : d.h1h2 + 'dB') + ' · 링 ' + (d.ring == null ? '—' : d.ring + 'dB') + '\n'
      + 'F1 ' + c63Pct(d.f1, 'Hz') + ' / F2 ' + c63Pct(d.f2, 'Hz') + ' · 입/코/두성 ' + (d.paths ? d.paths.oral + '/' + d.paths.nasal + '/' + d.paths.head + '%' : '—') + '\n'
      + '포지션 ' + c63Pct(d.pos) + (d.posParts ? ' (입 ' + d.posParts.mouth + ' · 광대 ' + d.posParts.lift + ' · 고개 ' + d.posParts.head + ')' : '') + '\n'
      + '최근 5초 유성 ' + d.n5 + '프레임' + (d.phrase && d.phrase.text ? ' · 직전 프레이즈: ' + d.phrase.text : '') + '\n'
      + '질문: '
    : '[성대·발성 랩 v' + VER.web + '] 아직 이번 세션 수치가 없습니다 · 마이크를 켜고 3초 소리 내면 수치가 채워집니다.';
  return d;
}

function c63High(d) {
  if (!d.has) return '고음이 막히는 건 대개 세 가지입니다.\n• 성대가 덜 닫혀 바람이 새며 음이 흐려짐\n• 모음을 너무 열어 F1이 위로 달아나 2f0와 부딪힘\n• 목·턱으로 밀어 올려 후두가 올라감\n\n마이크를 켜고 그 음을 2초만 다시 내 주세요. H2/F1 교차와 텐션을 보고 어느 쪽인지 짚어 드립니다.';
  const out = [];
  out.push(d.note + '(' + d.hz + 'Hz) ' + d.reg + ' 구간이에요.');
  if (d.h2 && d.f1) {
    const r = d.h2 / d.f1;   /* 2f0 / F1 — SLS 교차 판정과 같은 기준 */
    out.push('H2 ' + d.h2 + 'Hz / F1 ' + d.f1 + 'Hz = ' + r.toFixed(2) + ' — ' + (r > 1.1
      ? '2f0가 F1을 넘었어요. 모음을 조금 닫아(커버링) H2가 F1을 부드럽게 넘게 해야 목이 안 잡힙니다.'
      : r >= 0.9
        ? '딱 교차 지점이에요. 턱을 들지 말고 모음을 살짝 닫아 넘기세요(coprire).'
        : '아직 H2가 F1 아래라 편한 구간이에요. 지금 모음 형태와 광대 울림을 유지한 채 올라가면 됩니다.'));
  }
  if (d.tension != null) out.push('목 텐션 ' + d.tension + ' — ' + (d.tension > 70 ? '지금 막힘의 1순위 원인이에요. 힘을 빼는 게 먼저입니다.' : '버틸 만한 편이에요.'));
  if (d.nasal != null && d.nasal >= 30) out.push('비음 ' + d.nasal + '% 로 코로 새고 있어요. 연구개를 올려 코 뒤를 닫으면 고음이 훨씬 앞으로 옵니다.');
  if (d.ring != null && d.ring < -20) out.push('2.5–3.5kHz 링이 ' + d.ring + 'dB 로 약해 고음이 뒤로 넘어갑니다. 광대에 소리를 얹는 감각이 필요해요.');
  out.push('▸ ' + (d.sls && d.sls.drill ? d.sls.drill : '모음 좁히기 [아→오] 4초×3 → 같은 높이에서 립트릴 4초×2'));
  return out.join('\n');
}

function c63Nasal(d) {
  const base = '코로 바람이 새는 건 연구개(물렁입천장)가 덜 올라가 비강 통로가 열려 있기 때문입니다. 비음 %가 높고 880–1120Hz 반공명 딥이 깊으면 그 신호예요.';
  if (!d.has) return base + '\n\n▸ 코를 막고 [아—] 4초 → 손을 떼고 같은 소리 4초 ×3\n▸ [응] 하고 코를 울린 뒤 바로 [아]로 열어 연구개를 올리는 감각\n▸ 빨대 발성 30초 (입술 저항으로 구강 공명을 앞으로)';
  const n = d.nasal == null ? null : d.nasal;
  const out = [base];
  out.push('지금 비음 ' + c63Pct(n) + (n == null ? '' : n >= 30 ? ' — 코로 새는 편이에요.' : n >= 18 ? ' — 경계선이에요.' : ' — 정상 범위예요.'));
  if (d.paths) out.push('공기 몫: 입 ' + d.paths.oral + '% · 코 ' + d.paths.nasal + '% · 두성 ' + d.paths.head + '%');
  if (n != null && n >= 30) {
    out.push('▸ Mum(입 다물고 음) 4초×3 — 코 울림을 느낀 뒤\n▸ 같은 자리에서 [아] 4초×3 — 코에 손을 대고 떨림이 줄면 성공\n▸ Gug 4초×3 — 성대 내전을 잡아 바람을 줄임');
  } else if (n != null && n >= 18) {
    out.push('▸ [아→오] 모음 좁히기 4초×3 — 연구개를 살짝 올린 채 모음만 바꿔 보세요');
  } else {
    out.push('▸ 지금 상태면 코 문제는 아니에요. 같은 소리로 4초 유지하며 링(2.5–3.5kHz)이 유지되는지 보세요.');
  }
  return out.join('\n');
}

function c63Head(d) {
  const base = '두성은 \'코로 보내는 소리\'가 아니라 상인두·경구개 뒤를 넓게 열어 2.5–3.5kHz(싱어스 포먼트)를 세우는 것입니다. 코 길(비강)과는 다른 길이에요.';
  if (!d.has) return base + '\n\n▸ [응] → [아] 로 연구개를 올린 채 광대를 살짝 올리기 4초×3\n▸ 모음 좁히기 [아→오] 4초×3 (F1을 내려 2f0와 맞춤)\n▸ 립트릴 4초 → 같은 자리 모음 4초 (공명 위치 유지)'; 
  const out = [base];
  out.push('지금 두성 ' + (d.paths ? d.paths.head + '%' : '—') + ' · 링 ' + (d.ring == null ? '—' : d.ring + 'dB') + ' (기준 −20dB 이상)');
  if (d.ratio != null) {
    const lim = styleMode() === 'classical' ? 3.4 : 4.6;
    out.push('F1/f0 = ' + d.ratio.toFixed(2) + ' (기준 ' + lim.toFixed(1) + ' 안쪽이면 커버링 유지) — '
      + (d.ratio > lim ? '모음이 열려 F1이 높아요. 조금 닫아야 두성 길로 붙습니다.' : '커버링은 균형 범위예요. 여기서 광대 링을 세우면 두성이 앞으로 옵니다.'));
  }
  if (d.zone === 2 || d.zone === 3) out.push('지금 ' + d.reg + '라서 두성으로 넘기는 지점이에요. 턱을 들지 말고 정수리로 세우세요.');
  out.push('▸ [응] 2초 → 같은 자리 [아] 4초 ×3 (연구개 올린 감각 유지)\n▸ 손을 광대에 대고 [이→에→아] 3초씩 — 진동이 손으로 오면 마스크 공명이 선 것\n▸ ' + (d.sls && d.sls.drill ? d.sls.drill : '모음 좁히기 [아→어] 3초 ×3'));
  return out.join('\n');
}

function c63Drill(d) {
  const items = [];
  const why = [];
  if (d.has && d.nasal != null && d.nasal >= 30) { why.push('비음 ' + d.nasal + '%'); items.push('Mum 4초×3 → 같은 자리 [아] 4초×3 (코 떨림 줄이기)'); }
  if (d.has && d.tension != null && d.tension > 70) { why.push('텐션 ' + d.tension); items.push('턱·목 풀기: 고개 좌우 5회 + 립트릴 4초×3'); }
  if (d.has && d.ring != null && d.ring < -20) { why.push('링 ' + d.ring + 'dB'); items.push('광대 [이→에] 3초×3 (2.5–3.5kHz 링 세우기)'); }
  if (d.has && d.cq != null && d.cq < 42) { why.push('접촉률 ' + d.cq + '%'); items.push('Gug 4초×3 (성대 내전·바람 줄이기)'); }
  if (d.has && d.cq != null && d.cq > 68) { why.push('접촉률 ' + d.cq + '%'); items.push('Mum 4초×3 (과압 빼고 중립 후두)'); }
  if (d.has && (d.zone === 1 || d.zone === 2)) items.push('빠사지오 넘기기: [아→오] 4초×3, 맞으면 반음 위로');
  if (!items.length) items.push('립트릴 4초×3 → [아] 5초 한 호흡 → [이→에→아] 3초씩');
  items.push('마무리: 가장 편한 음에서 [아] 8초 한 호흡 ×2');
  const head = d.has
    ? '지금 수치에서 짚인 것' + (why.length ? ': ' + why.join(' · ') : ': 큰 문제 없음 — 기본기를 다지는 순서로 갑니다') + '.'
    : '아직 수치가 없어 기본 순서로 드립니다.';
  return head + '\n' + items.map((t, i) => (i + 1) + '. ' + t).join('\n')
    + '\n\n세스 릭스(SLS) 원칙: 힘은 빼고, 모음은 좁히고, 후두는 중립. 3초 안에 편해지지 않는 드릴은 그날은 접으세요.';
}

function c63Support(d) {
  const base = '아포지오는 배를 쥐어짜는 게 아니라 늑골을 옆으로 열어 둔 채 이완으로 버티는 것입니다.';
  if (!d.has) return base + '\n\n▸ 갈비에 손을 대고 숨을 들이쉬어 옆으로 3cm 늘리기 → [스—] 8초\n▸ 같은 자리에서 [아] 5초 ×3 (어깨·배가 올라가지 않게)'; 
  const out = [base];
  if (d.support != null) out.push('지지 ' + d.support + ' — ' + (d.support < 45 ? '흔들려요. 숨을 아끼려 하지 말고 일정하게 내보내는 게 먼저입니다.' : d.support < 70 ? '보통이에요. 8초 한 호흡으로 늘려 보세요.' : '좋아요. 이 감각을 유지하세요.'));
  out.push('▸ 갈비 옆 3cm 확장 유지 → [아] 8초 한 호흡 ×3\n▸ 마지막 1초에 음이 떨어지지 않는지 오선지 ‘끝음’ 배지로 확인\n▸ 숨이 모자라면 소리를 줄이지 말고 호흡을 먼저 보충(어깨는 그대로)');
  return out.join('\n');
}

function c63Tension(d) {
  const base = '목이 조이는 신호는 H1−H2가 크게 벌어지고(과압) 2.5–3.5kHz 링이 죽는 조합으로 옵니다.';
  if (!d.has) return base + '\n\n▸ 턱 힘 빼기: 혀를 아래에 두고 턱을 살짝 벌린 채 ‘아—’ 4초\n▸ 립트릴 4초×3 (적은 압력으로 붙는 감각)\n▸ Mum 4초×3 (중립 후두)'; 
  const out = [base];
  if (d.tension != null) out.push('지금 텐션 ' + d.tension + (d.tension > 74 ? ' — 높아요. 고음을 더 밀지 말고 지금 음에서 힘을 빼는 게 먼저입니다.' : ' — 감당 가능한 범위예요.'));
  if (d.h1h2 != null) out.push('H1−H2 ' + d.h1h2 + 'dB' + (d.h1h2 < -6 ? ' — 과압 쪽이에요. 접촉을 조금 풀어 주세요.' : ' — 균형 범위예요.'));
  if (d.tongue && d.tongue.backed) out.push('혀·설대가 눌려 있어요. 혀끝을 아랫니 뒤에 두고 혀등을 띄우세요.');
  out.push('▸ 립트릴 4초×3 → [아] 4초 (같은 음량으로)\n▸ Gug 4초×3 (내전은 잡고 압력은 낮게)\n▸ 어깨·목 스트레칭 30초 후 다시 4초 발성');
  return out.join('\n');
}

function c63Mouth(d) {
  const tgt = d.mouthTgt || 0.5;
  const out = [];
  if (d.mouth != null) out.push('입 벌림 ' + d.mouth.toFixed(2) + ' (목표 ' + tgt.toFixed(2) + ') — ' + (d.mouth < tgt * 0.9 ? '조금 더 벌려 주세요. 턱만 내리지 말고 볼 안쪽을 넓게.' : '좋아요.'));
  if (d.posParts) out.push('포지션 ' + (d.pos == null ? '—' : d.pos + '%') + ' (입 ' + d.posParts.mouth + ' · 광대 ' + d.posParts.lift + ' · 고개 ' + d.posParts.head + ')');
  if (d.f1 && d.f2) out.push('F1 ' + d.f1 + ' / F2 ' + d.f2 + 'Hz · 모음 ' + d.vowel + ' — F2가 낮으면 혀가 뒤로 간 신호예요.');
  if (d.tongue) out.push('혀: 끝 ' + (d.tongue.tipLabel || '—') + ' · 등 ' + (d.tongue.bodyLabel || '—') + ' · 설대 ' + (d.tongue.rootLabel || '—'));
  out.push('▸ [이] 3초 → [에] 3초 → [아] 3초: 혀끝은 아랫니 뒤에 붙인 채 혀등만 움직이기\n▸ 광대에 손을 대고 웃는 입꼬리로 [에] 4초 — 광대 리프트가 포지션 %를 올립니다');
  if (!out.length) out.unshift('얼굴을 켜고 2초 기준점을 잡으면 입 벌림·광대·고개를 수치로 비교해 드립니다.');
  return out.join('\n');
}

function c63Octave(d) {
  return '오선지는 v6.3부터 자동일 때 테너 표기(높은음자리표 8vb)를 씁니다. A3 220Hz는 오선 둘째 칸에 적히고, 실제 소리는 그 한 옥타브 아래예요 — 이게 정상 표기입니다(예전에는 일반 높은음자리표라 오선 아래 덧줄로 내려가 한 옥타브 낮게 보였습니다).\n\n확인법: 오선지 아래 수치의 Hz를 보세요.'
    + (d.hz ? ' 지금 ' + d.note + ' ' + d.hz + 'Hz 입니다. ' + (d.hz < 90 ? '90Hz 아래면 실제로 낮게 나는 중이니 마이크 거리(20~30cm)를 확인하세요.' : '표기와 Hz가 맞습니다.') : '')
    + '\n\n그래도 실제 들리는 음보다 한 옥타브 낮게 잡히면\n▸ 마이크를 20~30cm로 두고 너무 작게 내지 않기\n▸ [아] 대신 [오]처럼 저역이 강한 모음으로 3초 확인\n▸ v6.3에 서브하모닉 보정을 넣었으니, 그래도 이상하면 그 음을 3초만 다시 내 주세요.';
}

function c63Plan(d) {
  const items = [];
  items.push('0–1분 몸: 어깨 돌리기 10회 · 턱 풀기 · 갈비 옆으로 숨 3회');
  items.push('1–3분 립트릴: 4초×3 (적은 압력으로 붙는 감각)');
  items.push('3–6분 모음: [이→에→아→오] 각 3초 ×2 (혀끝 고정, 광대 유지)');
  items.push('6–8분 빠사지오: ' + (d.has && (d.zone >= 1) ? d.note + ' 근처에서 [아→오] 4초×3' : '편한 음에서 반음씩 올려 [아] 4초×3'));
  if (d.has && d.nasal != null && d.nasal >= 30) items.push('8–9분 코 닫기: Mum 4초×3 → [아] 4초×3');
  else items.push('8–9분 공명: 광대 [에] 4초×3');
  items.push('9–10분 한 호흡: 편한 음 [아] 8초 ×2 · 오선지 ‘끝음’ 배지 확인');
  return '오늘 10분 루틴입니다' + (d.has ? ' (지금 ' + d.note + ' · 비음 ' + c63Pct(d.nasal) + ' · 링 ' + (d.ring == null ? '—' : d.ring + 'dB') + ' 기준)' : '') + '.\n' + items.map((t, i) => t).join('\n');
}

function c63Summary(d) {
  if (!d.has) return '아직 이번 세션 수치가 없어요. 마이크를 켜고 3초만 소리 내 주세요 — 그다음엔 "고음 왜 막혀?", "코로 새는 거 어떻게 고쳐?", "두성으로 보내려면?" 처럼 물으시면 내 수치로 답합니다.';
  const out = [];
  out.push('지금 ' + d.note + '(' + d.hz + 'Hz) · ' + d.reg + ' · 모음 ' + d.vowel);
  out.push(d.nums.replace(/^[^·]+·\s*/, ''));
  const pr = [];
  if (d.tension != null && d.tension > 74) pr.push('목 텐션 ' + d.tension + ' → 립트릴·턱 힘 빼기');
  if (d.nasal != null && d.nasal >= 30) pr.push('비음 ' + d.nasal + '% → Mum 4초×3');
  if (d.ring != null && d.ring < -22) pr.push('링 약함 ' + d.ring + 'dB → 광대 [에] 4초');
  if (d.support != null && d.support < 45) pr.push('지지 ' + d.support + ' → 8초 한 호흡');
  out.push(pr.length ? '먼저 할 것: ' + pr[0] : '지금은 큰 문제가 없어요. 같은 음으로 4초 유지하며 링을 확인해 보세요.');
  out.push('더 물어보기: "방금 고음 왜 막혔어?" · "두성 길로 어떻게 보내?" · "오늘 10분 루틴"');
  return out.join('\n');
}

function coach63Ask(qRaw) {
  const q = String(qRaw || '').replace(/\s+/g, ' ').trim();
  const d = coach63Data();
  let text;
  if (/옥타브|낮게|낮아|음이\s*낮|주파수|8vb|테너/.test(q)) text = c63Octave(d);
  else if (/코|비음|콧|비강|새는|새요|바람/.test(q)) text = c63Nasal(d);
  else if (/두성|마스크|울림|포먼트|링|공명|앞으로/.test(q)) text = c63Head(d);
  else if (/고음|막혔|막혀|막힘|높은|빠사지오|브리지/.test(q)) text = c63High(d);
  else if (/드릴|연습|세스|sls|릭스|루틴|워밍|추천|순서/.test(q)) text = c63Drill(d);
  else if (/지지|호흡|아포지오|숨|갈비|배/.test(q)) text = c63Support(d);
  else if (/텐션|목|아프|쉬|긴장|조임|누르/.test(q)) text = c63Tension(d);
  else if (/모음|발음|입|턱|광대|혀|자세|포지션/.test(q)) text = c63Mouth(d);
  else if (/처음|뭐부터|오늘|계획|10분|루틴/.test(q)) text = c63Plan(d);
  else text = c63Summary(d);
  return { text, nums: d.has ? d.nums : '' };
}

function chat63Say(who, text, nums) {
  const log = $('chatLog');
  if (!log) return;
  const el = document.createElement('div');
  el.className = 'msg ' + who;
  if (who === 'co') {
    const w = document.createElement('span');
    w.className = 'msg-who';
    w.textContent = '구름이 코치';
    el.appendChild(w);
  }
  const p = document.createElement('span');
  p.textContent = text;
  el.appendChild(p);
  if (nums) {
    const n = document.createElement('span');
    n.className = 'msg-num';
    n.textContent = nums;
    el.appendChild(n);
  }
  log.appendChild(el);
  while (log.children.length > 12) log.removeChild(log.firstChild);
  log.scrollTop = log.scrollHeight;
  COACH63.turns++;
}

function chat63Ask(q) {
  if (!q) return;
  chat63Say('me', q);
  const a = coach63Ask(q);
  chat63Say('co', a.text, a.nums);
  return a;
}

function chat63Greet() {
  const d = coach63Data();
  if (!d.has) return '내 마이크 수치로 답하는 발성 코치예요. 마이크를 켜고 소리를 내면 음정·비음·링·지지·입/코/두성을 근거로 답합니다.\n아래 질문을 눌러도 되고 직접 물어보셔도 됩니다.';
  return '지금 ' + d.note + ' ' + d.hz + 'Hz 로 듣고 있어요. 비음 ' + c63Pct(d.nasal) + ' · 링 ' + (d.ring == null ? '—' : d.ring + 'dB') + ' · 지지 ' + c63Pct(d.support, '') + '.\n궁금한 걸 그대로 물어보세요 — 예: "방금 고음 왜 막혔어?"';
}

function coach63Copy() {
  const d = coach63Data();
  const text = d.copy;
  const done = () => {
    slToast('📋 내 소리 수치를 복사했어요 · 구름이·씨캣에 붙여넣어 이어서 물어보세요');
    chat63Say('co', '이 수치를 복사했어요. 다른 AI 대화창에 그대로 붙여넣으면 이어서 물어볼 수 있습니다.\n\n' + text);
  };
  const fallback = () => {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.top = '0';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    document.body.removeChild(ta);
    if (ok) done();
    else {
      slToast('복사가 막혔어요 · 아래 글을 길게 눌러 복사해 주세요');
      chat63Say('co', '복사가 막혀서 여기 적어 둘게요. 길게 눌러 복사해 주세요.\n\n' + text);
    }
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(fallback);
  } else fallback();
}

function chat63Boot() {
  const btn = $('btnChat63'), box = $('chat63');
  if (!btn || !box) return;
  const setOpen = (on) => {
    box.hidden = !on;
    btn.setAttribute('aria-expanded', on ? 'true' : 'false');
    btn.classList.toggle('is-on', on);
    if (on && !COACH63.seen) { COACH63.seen = 1; chat63Say('co', chat63Greet()); }
    if (on) {
      const log = $('chatLog');
      if (log) log.scrollTop = log.scrollHeight;
    }
  };
  btn.addEventListener('click', () => setOpen(box.hidden));
  const send = () => {
    const inp = $('chatInput');
    const q = inp ? String(inp.value || '').trim() : '';
    if (!q) return;
    if (inp) inp.value = '';
    chat63Ask(q);
  };
  const sb = $('chatSend');
  if (sb) sb.addEventListener('click', send);
  const inp = $('chatInput');
  if (inp) inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); send(); } });
  Array.from(document.querySelectorAll('#chatChips button')).forEach((b) => {
    b.addEventListener('click', () => chat63Ask(b.dataset.q || b.textContent || ''));
  });
  const cp = $('btnCopy63');
  if (cp) cp.addEventListener('click', coach63Copy);
}

/* ============================================================
   v7.0.0 — 🧍 전신 긴장·코어 / 😊 얼굴·소리 체크 (카메라 두 모드)
   ────────────────────────────────────────────────────────────────
   · 전신: MediaPipe PoseLandmarker(33관절)를 전용 Worker(pose-worker.js)로
     돌려 어깨·목·골반·다리·코어의 긴장을 관절 색으로 보여 준다.
   · 얼굴: 광대·입꼬리·입모양(성악/벨팅/마크툽 믹스 표준별) +
     소리의 전방 배출(2.2–4kHz)·무게감(저역 눌림·무게중심)을 함께 본다.
   모두 이 기기 안에서만 계산한다(서버·유료 API 없음).
   ============================================================ */
const POSE_WORKER_URL = 'pose-worker.js';
const POSE_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const V7MODE_KEY = 'vtl.v7mode.v1';

var V7 = { on: true, mode: 'body', at: 0 };

/* ---------- 7.1 모드 기억 · 전환 ---------- */
function v7LoadMode() {
  try {
    const m = localStorage.getItem(V7MODE_KEY);
    if (m === 'body' || m === 'face') V7.mode = m;
  } catch (e) { /* storage unavailable */ }
}
function v7SaveMode() {
  try { localStorage.setItem(V7MODE_KEY, V7.mode); } catch (e) { /* ignore */ }
}
function v7ModeBtn(m) { return $(m === 'body' ? 'camModeBody' : 'camModeFace'); }

function v7PaintMode() {
  const card = $('camCard');
  if (card) {
    card.classList.toggle('mode-body', V7.mode === 'body');
    card.classList.toggle('mode-face', V7.mode === 'face');
  }
  for (const m of ['body', 'face']) {
    const b = v7ModeBtn(m);
    if (!b) continue;
    const on = V7.mode === m;
    b.classList.toggle('is-on', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  const ttl = $('camCardTitle');
  if (ttl) ttl.textContent = V7.mode === 'body' ? '전신 긴장·코어' : '얼굴·소리 체크';
  const sub = $('camCardSub');
  if (sub) sub.textContent = V7.mode === 'body'
    ? '어깨·목·골반·다리 긴장과 코어 지지를 33관절로 추적'
    : '광대·입꼬리·입모양 + 소리의 전방 배출·무게감';
  const phB = $('camPhBody'), phF = $('camPhFace');
  if (phB) phB.hidden = V7.mode !== 'body';
  if (phF) phF.hidden = V7.mode !== 'face';
  const plus = $('camPlus55');
  if (plus) plus.hidden = V7.mode !== 'face';
  const op = $('camOpacity') ? $('camOpacity').closest('.cam-op') : null;
  if (op) op.hidden = false;
  if (V7.painted !== V7.mode) { V7.painted = V7.mode; CAM.cvDirty = true; }
}

function v7SetMode(mode) {
  const m = mode === 'face' ? 'face' : 'body';
  if (V7.mode === m) { v7PaintMode(); v7Paint(true); return m; }
  V7.mode = m;
  v7SaveMode();
  v7PaintMode();
  if (HAND.on) { try { handStop(); } catch (e) { /* ignore */ } }
  if (m === 'body') {
    /* 얼굴 모델은 내려 두고(메모리) 전신 모델을 올린다 */
    if (CAM.worker) camWorkerKill();
    CAM.workerOk = false;
    CAM.model = 'none';
    CAM.lm = null;
    camNote('전신 모드 · 폰을 세워 두거나 눕혀서 머리부터 발까지 한 화면에 담아 주세요');
    if (CAM.on) poseLoad();
  } else {
    poseStopModel();
    BODY.lm = null; BODY.sm = null; BODY.res = null;
    camNote('얼굴 모드 · 얼굴이 화면 가운데 오게 해 주세요');
    if (CAM.on) camLoadModel();
  }
  BODY.paintAt = 0; V7F.paintAt = 0;
  camPaint();
  v7Paint(true);
  return m;
}

function v7Boot() {
  v7LoadMode();
  const wrap = $('camModes');
  if (wrap) {
    for (const b of wrap.querySelectorAll('button[data-mode]')) {
      b.addEventListener('click', () => v7SetMode(b.dataset.mode));
    }
  }
  v7PaintMode();
  v7Paint(true);
}

/* ---------- 7.2 전신 Worker (pose-worker.js) ---------- */
const BODY = {
  on: false, worker: null, workerOk: false, wOff: false, wDown: false, wBusy: false, wAt: 0,
  wErr: '', wDelegate: '', wInitMs: 0, wGpuErr: '', wSent: 0, wSkipped: 0, wMiss: 0, wFail: 0,
  model: 'none', modelErr: '', lm: null, lmSm: null, vis: null,
  frames: 0, miss: 0, bad: 0, at: 0, lastAt: 0, took: 0, fps: 0, fpsN: 0, fpsT: 0,
  raw: null, sm: null, hist: [], ref: null, refAcc: [], base: null,
  res: null, paintAt: 0, note: '',
};

function bodyNote(msg, warn) {
  BODY.note = msg || '';
  const el = $('bbNote');
  if (el) {
    el.textContent = msg || '영상 뼈대에서 계산한 추정입니다 · 의학적 진단이 아닙니다.';
    el.classList.toggle('warn', !!warn);
  }
}

function poseWorkerKill() {
  const w = BODY.worker;
  BODY.worker = null; BODY.workerOk = false; BODY.wBusy = false;
  if (w) { try { w.terminate(); } catch (e) { /* ignore */ } }
}

/* 전신 모델을 내린다(얼굴 모드로 갈 때 메모리 회수) */
function poseStopModel() {
  poseWorkerKill();
  try { if (BODY.mainModel) BODY.mainModel.close(); } catch (e) { /* ignore */ }
  BODY.mainModel = null;
  BODY.model = 'none';
  BODY.wDown = false; BODY.wOff = false;
}

function poseWorkerStart() {
  return new Promise((resolve) => {
    if (BODY.workerOk) { resolve(true); return; }
    if (BODY.worker || BODY.wOff || BODY.wDown) { resolve(false); return; }
    if (typeof Worker !== 'function') { BODY.wOff = true; BODY.wErr = 'Worker 없음'; resolve(false); return; }
    let w = null;
    try {
      /* 클래식 워커 + 동적 import() — cam-worker.js 와 같은 이유(importScripts 사용) */
      w = new Worker(POSE_WORKER_URL);
    } catch (e) {
      BODY.wOff = true; BODY.wErr = 'worker 생성 실패: ' + ((e && e.message) || e);
      resolve(false); return;
    }
    BODY.worker = w;
    BODY.wErr = '';
    let done = false;
    const finish = (ok) => { if (done) return; done = true; clearTimeout(timer); resolve(ok); };
    const timer = setTimeout(() => {
      if (done) return;
      BODY.wErr = 'worker 초기화 응답 없음(60초)';
      poseWorkerKill();
      finish(false);
    }, 60000);
    w.onerror = (e) => {
      BODY.wErr = 'worker 오류: ' + ((e && e.message) || (e && e.type) || 'load');
      if (!BODY.workerOk) { poseWorkerKill(); finish(false); }
      else poseWorkerDown('error');
    };
    w.onmessage = (ev) => {
      const d = (ev && ev.data) || {};
      if (d.type === 'ready') {
        BODY.workerOk = true;
        BODY.wDelegate = d.delegate || 'CPU';
        BODY.wInitMs = d.ms || 0;
        BODY.wGpuErr = d.gpuError || '';
        BODY.model = 'ready';
        BODY.modelErr = '';
        bodyNote('전신 인식 준비 완료 · ' + (BODY.wDelegate === 'CPU' ? 'CPU' : 'GPU')
          + ' · 머리부터 발까지 화면에 담고 편하게 서 주세요');
        v7Paint(true);
        finish(true);
        return;
      }
      if (d.type === 'result') { poseWorkerResult(d); return; }
      if (d.type === 'fail') {
        BODY.wErr = (d.name || 'Error') + ': ' + (d.message || '');
        if (!BODY.workerOk) { poseWorkerKill(); BODY.model = 'none'; finish(false); }
        else poseWorkerDown('fail');
      }
    };
    try {
      w.postMessage({
        type: 'init', module: MP_MODULE, wasm: MP_WASM, model: POSE_MODEL_URL,
        skipGpu: camIsWebView(), gpuMs: 4000,
        slowMs: (function () { try { const q = /[?&]pslow=(\d+)/.exec(location.search || ''); return q ? +q[1] : 0; } catch (e) { return 0; } })(),
      });
    } catch (e) {
      BODY.wErr = 'worker init 전송 실패: ' + ((e && e.message) || e);
      poseWorkerKill();
      finish(false);
    }
  });
}

function poseWorkerDown(why) {
  BODY.wErr = String(why || 'down');
  poseWorkerKill();
  BODY.wDown = true;
  BODY.model = 'none';
  bodyNote('백그라운드 전신 분석이 멈춰 이 기기에서 바로 분석하도록 바꿨어요', true);
  poseLoadMain().catch(() => {});
}

function poseWorkerFrame(v, now) {
  if (!BODY.worker) { poseWorkerDown('gone'); return; }
  if (BODY.wBusy) {
    BODY.wSkipped++;
    if (BODY.wAt && now - BODY.wAt > 6000) { poseWorkerDown('stall'); return; }
    camLoopNext(120);
    return;
  }
  let bmp = null;
  try { bmp = camBitmapFrom(v); } catch (e) { bmp = null; }
  if (!bmp) {
    if (typeof createImageBitmap === 'function') {
      BODY.wBusy = true; BODY.wAt = now;
      createImageBitmap(v).then((b) => {
        if (!BODY.worker || !BODY.workerOk) { try { b.close(); } catch (e) { /* ignore */ } BODY.wBusy = false; return; }
        BODY.wSent++;
        try { BODY.worker.postMessage({ type: 'frame', bitmap: b, ts: Math.round(performance.now()), w: v.videoWidth || 0, h: v.videoHeight || 0 }, [b]); }
        catch (e) { BODY.wBusy = false; BODY.wFail++; try { b.close(); } catch (err) { /* ignore */ } }
      }).catch(() => { BODY.wBusy = false; BODY.wFail++; });
      camLoopNext(120);
      return;
    }
    poseWorkerDown('bitmap');
    return;
  }
  BODY.wBusy = true; BODY.wAt = now; BODY.wSent++;
  try {
    BODY.worker.postMessage({ type: 'frame', bitmap: bmp, ts: Math.round(now), w: v.videoWidth || 0, h: v.videoHeight || 0 }, [bmp]);
  } catch (e) {
    BODY.wBusy = false; BODY.wFail++;
    try { bmp.close(); } catch (err) { /* ignore */ }
    if (BODY.wFail > 3) { poseWorkerDown('post'); return; }
    camLoopNext(180);
    return;
  }
  camLoopNext(120);
}

function poseWorkerResult(d) {
  BODY.wBusy = false;
  BODY.lastAt = performance.now();
  if (!CAM.on || V7.mode !== 'body') return;
  const now = performance.now();
  bodyFpsTick(now);
  if (!d.n || !d.lm) {
    BODY.wMiss++;
    bodyMiss(now);
    camLoopNext(180);
    return;
  }
  BODY.wMiss = 0;
  const lm = new Array(d.n);
  for (let i = 0; i < d.n; i++) lm[i] = { x: d.lm[i * 3], y: d.lm[i * 3 + 1], z: d.lm[i * 3 + 2] };
  let vis = null;
  if (d.vis) { vis = new Array(d.n); for (let i = 0; i < d.n; i++) vis[i] = d.vis[i]; }
  bodyApply(lm, vis, now);
  camLoopNext(140);
}

async function poseLoad() {
  if (BODY.model === 'loading' || BODY.model === 'ready') return BODY.model;
  BODY.model = 'loading';
  v7Paint(true);
  if (await poseWorkerStart()) return BODY.model;
  if (BODY.model === 'loading') BODY.model = 'none';
  return poseLoadMain();
}

async function poseLoadMain() {
  if (BODY.model === 'loading' || BODY.model === 'ready') return BODY.model;
  BODY.model = 'loading';
  v7Paint(true);
  try {
    if (!window.__vtVision) {
      window.__vtVision = await withTimeout(import(/* webpackIgnore: true */ MP_MODULE), 15000, 'module');
    }
    const vision = window.__vtVision;
    const files = await withTimeout(vision.FilesetResolver.forVisionTasks(MP_WASM), 15000, 'wasm');
    BODY.mainModel = await withTimeout(vision.PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
      runningMode: 'VIDEO', numPoses: 1,
      minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      outputSegmentationMasks: false,
    }), 40000, 'posecpu');
    BODY.model = 'ready';
    BODY.modelErr = '';
    bodyNote('전신 인식 준비 완료 · 이 기기에서 직접 분석해요 · 머리부터 발까지 화면에 담아 주세요');
  } catch (e) {
    BODY.model = 'error';
    BODY.modelErr = String((e && e.message) || e) + ' / ' + ((e && e.name) || 'Error');
    bodyNote('전신 인식을 불러오지 못했어요 · ' + camModelCause(e) + ' · 카메라 영상만 보여 드립니다', true);
  }
  v7Paint(true);
  return BODY.model;
}

function bodyFpsTick(now) {
  if (!BODY.fpsT) BODY.fpsT = now;
  BODY.fpsN++;
  if (now - BODY.fpsT >= 1000) {
    BODY.fps = Math.round(BODY.fpsN * 1000 / (now - BODY.fpsT));
    BODY.fpsN = 0; BODY.fpsT = now;
  }
}

function bodyMiss(now) {
  if (BODY.at && now - BODY.at > 1500) { BODY.at = 0; BODY.sm = null; BODY.lm = null; v7Paint(true); }
}

/* ---------- 7.3 전신 지표 (33관절 → 긴장·코어) ---------- */
const PI = {
  nose: 0, lEar: 7, rEar: 8, lSh: 11, rSh: 12, lEl: 13, rEl: 14, lWr: 15, rWr: 16,
  lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnk: 27, rAnk: 28, lHeel: 29, rHeel: 30, lToe: 31, rToe: 32,
};
const POSE_EDGES = [
  [7, 11], [8, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 12], [23, 24], [11, 23], [12, 24], [11, 24], [12, 23],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [27, 29], [29, 31], [28, 30], [30, 32],
];
const POSE_REGION = (i) => {
  if (i === PI.lSh || i === PI.rSh) return 'sh';
  if (i >= 13 && i <= 22) return 'arm';
  if (i <= 10) return 'neck';
  if (i === PI.lHip || i === PI.rHip) return 'hip';
  return 'leg';
};

function bodyAngle(a, b, c) {
  const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y;
  const d1 = Math.hypot(v1x, v1y), d2 = Math.hypot(v2x, v2y);
  if (d1 < 1e-6 || d2 < 1e-6) return null;
  const cos = clamp((v1x * v2x + v1y * v2y) / (d1 * d2), -1, 1);
  return Math.acos(cos) * 180 / Math.PI;
}

function bodyCompute(lm, vis) {
  if (!lm || lm.length < 33) return { ok: false, why: 'no' };
  const v = $('camVideo');
  const vw = (v && v.videoWidth) || 640, vh = (v && v.videoHeight) || 480;
  const ar = vw > 0 ? vh / vw : 1;
  const G = (i) => {
    const p = lm[i] || {};
    return { x: +p.x || 0, y: (+p.y || 0) * ar, z: +p.z || 0, v: vis && vis[i] != null ? +vis[i] : 1 };
  };
  const nose = G(PI.nose), le = G(PI.lEar), re = G(PI.rEar);
  const ls = G(PI.lSh), rs = G(PI.rSh), lh = G(PI.lHip), rh = G(PI.rHip);
  const lk = G(PI.lKnee), rk = G(PI.rKnee), la = G(PI.lAnk), ra = G(PI.rAnk);
  const visCore = Math.min(le.v, re.v, ls.v, rs.v, lh.v, rh.v);
  if (visCore < 0.45) return { ok: false, why: 'vis', vis: visCore };
  const midSh = { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2, z: (ls.z + rs.z) / 2 };
  const midHip = { x: (lh.x + rh.x) / 2, y: (lh.y + rh.y) / 2, z: (lh.z + rh.z) / 2 };
  const midEar = { x: (le.x + re.x) / 2, y: (le.y + re.y) / 2, z: (le.z + re.z) / 2 };
  const torso = Math.hypot(midSh.x - midHip.x, midSh.y - midHip.y);
  if (!(torso > 0.035)) return { ok: false, why: 'far', torso };
  const earSpan = Math.max(0.02, Math.hypot(re.x - le.x, re.y - le.y));
  const shW = Math.hypot(rs.x - ls.x, rs.y - ls.y);
  const hipW = Math.hypot(rh.x - lh.x, rh.y - lh.y);
  const legsOk = Math.min(lk.v, rk.v, la.v, ra.v) >= 0.4;

  return {
    ok: true, torso, shW, hipW, earSpan,
    /* 어깨-귀 거리(작아지면 어깨 솟음) — 좌/우 각각. 기준 몸통 길이로 나눈다
       (현재 몸통으로 나누면 한쪽 어깨만 올려도 반대쪽이 같이 올라간 것처럼 보인다). */
    shrL: ls.y - le.y,
    shrR: rs.y - re.y,
    shr: midSh.y - midEar.y,
    tilt: rs.y - ls.y,
    hipTilt: rh.y - lh.y,
    lean: midSh.x - midHip.x,
    /* 목 앞빠짐: 귀가 어깨보다 카메라 쪽으로(z 작아짐) 나오는 정도 */
    neckZ: midEar.z - midSh.z,
    /* 턱 들림: 코가 귀선 아래로 떨어진 정도(작아지면 턱 들림) */
    noseBelow: earSpan > 0 ? (nose.y - midEar.y) / earSpan : 0,
    /* 무릎: hip-knee-ankle 각도(180에 가까우면 잠금) */
    kneeL: legsOk ? bodyAngle(lh, lk, la) : null,
    kneeR: legsOk ? bodyAngle(rh, rk, ra) : null,
    kneeGapL: legsOk ? (lk.x - la.x) : null,
    kneeGapR: legsOk ? (rk.x - ra.x) : null,
    legsOk,
    at: performance.now(),
  };
}

/* 기준(2초 또는 시작 1.2초) — 서 있는 편한 자세의 중앙값 */
function bodyRefFrom(arr) {
  if (!arr || arr.length < 6) return null;
  const pick = (k) => {
    const xs = arr.map((s) => s[k]).filter((x) => x != null && isFinite(x));
    return xs.length ? median(xs) : null;
  };
  return {
    torso: pick('torso'), shW: pick('shW'), shr: pick('shr'), shrL: pick('shrL'), shrR: pick('shrR'),
    tilt: pick('tilt'), hipTilt: pick('hipTilt'), lean: pick('lean'), neckZ: pick('neckZ'),
    noseBelow: pick('noseBelow'), at: Date.now(), n: arr.length,
  };
}

function bodyApply(lm, vis, now) {
  const m = bodyCompute(lm, vis);
  BODY.frames++;
  BODY.lm = lm; BODY.vis = vis;
  try { bodySmooth(lm); } catch (eSm) { /* ignore */ }
  if (!m.ok) { BODY.bad++; bodyMiss(now); return; }
  BODY.sm = m;
  BODY.at = now;
  BODY.hist.push(m);
  if (BODY.hist.length > 90) BODY.hist.shift();
  if (!BODY.ref) {
    BODY.refAcc.push(m);
    const need = Math.max(6, Math.round(1200 / Math.max(80, 140)));
    if (BODY.refAcc.length >= need) {
      BODY.ref = bodyRefFrom(BODY.refAcc);
      bodyNote('기준 자세를 잡았어요 · 이제 이 기준에서 어깨·목·코어가 얼마나 흔들리는지 봅니다');
    }
  }
  if (BODY.base) {
    BODY.base.s.push(m);
    if (now - BODY.base.t0 >= 2000) bodyFinishBase();
    else bodyBasePaint();
  }
  bodyJudge();
  v7Paint(false);
  if (now - (BODY.paintAt || 0) > 1000) { BODY.paintAt = now; camPaint(); v7Paint(true); }
}

function bodyBasePaint() {
  const bar = $('camBase');
  if (!bar || !BODY.base) return;
  bar.hidden = false;
  const f = clamp((performance.now() - BODY.base.t0) / 2000, 0, 1);
  const fill = $('camBaseBar');
  if (fill) fill.style.width = (f * 100).toFixed(1) + '%';
  txt('camBaseTxt', '내 기준 자세 2초 측정 중… ' + (f * 100).toFixed(0) + '%');
}

function bodyFinishBase() {
  const b = BODY.base;
  BODY.base = null;
  const bar = $('camBase');
  if (bar) bar.hidden = true;
  if (!b) return;
  if (b.s.length < 8) { bodyNote('유효한 전신 프레임이 부족해요 · 머리부터 발까지 화면에 담고 다시 시도해 주세요', true); return; }
  const ref = bodyRefFrom(b.s);
  if (!ref) { bodyNote('기준을 계산하지 못했어요 · 다시 시도해 주세요', true); return; }
  BODY.ref = ref; BODY.refAcc = [];
  bodyNote('내 기준 자세 저장 · 이 자세 대비 어깨·목·골반·코어의 흔들림을 봅니다');
  v7Paint(true);
}

function bodyStartBase() {
  if (V7.mode !== 'body') return;
  if (!CAM.on) { bodyNote('카메라를 먼저 켜 주세요', true); return; }
  BODY.base = { t0: performance.now(), s: [] };
  bodyBasePaint();
  bodyNote('편하게 서서 2초 그대로 있어 주세요 (기준 자세)');
}

/* 최근 1.6초 흔들림(코어가 상체를 붙들고 있는지) */
function bodyShake() {
  const cutoff = performance.now() - 1600;
  const h = BODY.hist.filter((s) => s.at >= cutoff);
  if (h.length < 4) return { torso: 0, sh: 0, hip: 0, n: h.length };
  const sd = (k) => {
    const xs = h.map((s) => s[k]).filter((x) => isFinite(x));
    if (xs.length < 4) return 0;
    return FM.stdev(xs);
  };
  const shX = h.map((s) => s.lean);
  const sdSh = FM.stdev(shX);
  const torsoM = h.reduce((a, s) => a + (s.torso || 0), 0) / h.length || 1;
  return { torso: sd('torso') / torsoM, sh: sdSh / torsoM, hip: sd('hipTilt') / torsoM, n: h.length };
}

function bodyJudge() {
  const m = BODY.sm;
  if (!m || !m.ok) { BODY.res = null; return null; }
  const ref = BODY.ref;
  const r = ref || m;
  const T = (r.torso && r.torso > 0.02) ? r.torso : m.torso;   /* 기준 몸통 길이(고정 분모) */
  const shake = bodyShake();

  /* 기준 대비 변화 (기준 몸통 길이 비율) */
  const raiseL = ((r.shrL || 0) - m.shrL) / T;     /* +면 왼어깨가 귀 쪽으로 올라감 */
  const raiseR = ((r.shrR || 0) - m.shrR) / T;
  const raise = Math.max(raiseL, raiseR);
  const tilt = Math.abs(m.tilt || 0) / T;
  const lean = Math.abs(m.lean || 0) / T;
  const hipTilt = Math.abs(m.hipTilt || 0) / T;
  const fwd = ((r.neckZ || 0) - m.neckZ) / T;      /* +면 귀가 앞으로 나옴 */
  const chin = (m.noseBelow || 0) - (r.noseBelow || 0);   /* -면 턱 들림 */
  const shrink = r.torso ? (r.torso - m.torso) / r.torso : 0;   /* +면 흉곽-골반이 접힘 */
  const shShrink = r.shW ? (r.shW - m.shW) / r.shW : 0;
  const kneeL = m.kneeL, kneeR = m.kneeR;
  const legsOut = m.legsOk ? Math.max(Math.abs(m.kneeGapL || 0), Math.abs(m.kneeGapR || 0)) / T : 0;

  /* 부위별 0~1 긴장도(색) */
  const tShL = clamp(raiseL / 0.05, 0, 1.3);
  const tShR = clamp(raiseR / 0.05, 0, 1.3);
  const tNeck = clamp(Math.max(fwd / 0.10, Math.max(0, -chin) / 0.55), 0, 1.3);
  const tHip = clamp(Math.max(lean / 0.12, hipTilt / 0.07, Math.max(0, shrink) / 0.05), 0, 1.3);
  const tLeg = clamp(Math.max(Math.max(0, legsOut - 0.05) / 0.05, kneeL && kneeL > 179 ? 0.3 : 0), 0, 1.3);
  const tArm = clamp(Math.max(tShL, tShR) * 0.55, 0, 1);

  /* 어깨·목·골반 점수(0~100) */
  const shScore = Math.round(clamp(100 - Math.max(0, raise) * 1600 - Math.max(0, tilt - 0.02) * 900, 0, 100));
  const neckScore = Math.round(clamp(100 - Math.max(0, fwd) / 0.10 * 70 - Math.max(0, -chin) / 0.55 * 55, 0, 100));
  const hipScore = Math.round(clamp(100 - Math.max(0, lean) / 0.12 * 70 - Math.max(0, hipTilt) / 0.07 * 45 - Math.max(0, shrink) / 0.05 * 45, 0, 100));
  const legScore = m.legsOk ? Math.round(clamp(100 - Math.max(0, legsOut - 0.04) / 0.06 * 60 - (kneeL && kneeL > 179 ? 8 : 0) - (kneeR && kneeR > 179 ? 8 : 0), 0, 100)) : null;

  /* 코어 활성화 — 소리 내는 동안 어깨가 내려간 채 상체가 무너지지 않는가 */
  const voiced = alertVoiceNow() || !!(S.ev && S.ev.f0 > 0);
  const shrugBad = raise > 0.035 || tilt > 0.055;
  const collapse = shrink > 0.035 || lean > 0.09 || shake.sh > 0.035;
  let core;
  if (!voiced) {
    core = { k: 'wait', word: '소리를 내면 판정', sub: '어깨를 내리고 갈비를 옆으로 연 채 [아]로 불러 보세요' };
  } else if (shrugBad) {
    core = { k: 'shoulder', word: '어깨 개입', sub: '소리를 어깨로 들어 올리고 있어요 · 어깨는 내린 채 갈비만 옆으로 버티기' };
  } else if (collapse) {
    core = { k: 'collapse', word: '축 무너짐', sub: '흉곽-골반 축이 접히거나 흔들려요 · 갈비를 연 채 골반을 세우고 무릎은 잠그지 않기' };
  } else if (shScore >= 70 && hipScore >= 65 && neckScore >= 60) {
    core = { k: 'good', word: '코어 지지 활성', sub: '어깨는 내려가고 상체는 단단히 버티고 있어요 · 이 느낌 그대로' };
  } else {
    core = { k: 'near', word: '코어 지지 유지 중', sub: '조금 더 갈비를 옆으로 열고 어깨를 내려 보세요' };
  }

  /* 배지 */
  const badges = [];
  const B = (tone, text) => badges.push({ tone, text });
  if (raiseR > 0.035) B('warn', '⚠️ 오른쪽 어깨 긴장');
  if (raiseL > 0.035) B('warn', '⚠️ 왼쪽 어깨 긴장');
  if (tilt > 0.055) B('warn', '⚠️ 어깨 좌우 기울기');
  if (fwd > 0.08) B('warn', '⚠️ 목 앞빠짐');
  if (chin < -0.40) B('warn', '⚠️ 턱 들림');
  if (lean > 0.09) B('warn', '⚠️ 몸 옆 쏠림');
  if (shrink > 0.035) B('warn', '⚠️ 흉곽-골반 접힘');
  if (m.legsOk && legsOut > 0.07) B('warn', '⚠️ 무릎 안쪽 쏠림');
  if (!badges.length && BODY.ref) B('good', '✅ 목·척추 정렬');
  if (core.k === 'good') B('good', '💪 코어 지지 활성');
  if (core.k === 'shoulder') B('warn', '어깨로 버팀');
  if (core.k === 'collapse') B('warn', '축 무너짐');

  BODY.res = {
    at: performance.now(), core, badges,
    /* 표시는 '긴장 %' — 0이면 이완, 100이면 강한 긴장(막대·색과 같은 방향) */
    parts: {
      sh: Math.round(clamp(100 - shScore, 0, 100)),
      neck: Math.round(clamp(100 - neckScore, 0, 100)),
      hip: Math.round(clamp(100 - hipScore, 0, 100)),
      leg: legScore == null ? null : Math.round(clamp(100 - legScore, 0, 100)),
    },
    tension: { shL: tShL, shR: tShR, neck: tNeck, hip: tHip, leg: tLeg, arm: tArm },
    m: { raise, raiseL, raiseR, tilt, lean, hipTilt, fwd, chin, shrink, shShrink, legsOut, voiced },
    fresh: true,
  };
  return BODY.res;
}

/* 다음 알림 후보로 쓸 전신 조언 — 0.4초 이상 유지된 것만 */
function bodyAdvice() {
  if (V7.mode !== 'body' || !BODY.res || !CAM.on) return null;
  const r = BODY.res;
  if (!BODY.at || performance.now() - BODY.at > 1400) return null;
  const m = r.m;
  if (m.raiseR > 0.05 || m.raiseL > 0.05) {
    const side = m.raiseR >= m.raiseL ? '오른쪽' : '왼쪽';
    return {
      key: 'body-shoulder', level: m.raise > 0.09 ? 'hot' : 'caution', badge: '어깨',
      advice: side + ' 어깨가 귀 쪽으로 올라와 있어요 → 어깨를 아래로 내리고 갈비를 옆으로 연 채 배로 버텨 보세요',
    };
  }
  if (m.fwd > 0.10) {
    return {
      key: 'body-neck', level: 'caution', badge: '목',
      advice: '목이 앞으로 빠졌어요 → 정수리를 천장으로 두고 턱을 살짝 당겨 귀-어깨를 수직으로 세워 보세요',
    };
  }
  if (m.chin < -0.55) {
    return {
      key: 'body-chin', level: 'caution', badge: '고개',
      advice: '고개를 들어 턱이 올라가 있어요 → 고음을 올릴수록 턱은 당기고 시선은 정면에 두세요',
    };
  }
  if (m.shrink > 0.045 || m.lean > 0.11) {
    return {
      key: 'body-axis', level: 'caution', badge: '축',
      advice: '상체 축이 접히거나 옆으로 쏠려요 → 갈비를 옆으로 열고 골반을 세워 흉곽-골반 거리를 유지하세요',
    };
  }
  return null;
}

/* ---------- 7.4 전신 스켈레톤 그리기 ---------- */
function bodyJointColor(t) {
  if (t >= 0.85) return 'rgba(248,113,113,.98)';   /* 빨강 — 강한 긴장 */
  if (t >= 0.55) return 'rgba(251,191,36,.98)';    /* 호박 — 주의 */
  if (t >= 0.28) return 'rgba(94,234,212,.95)';    /* 민트 — 정상 */
  return 'rgba(56,189,248,.95)';                   /* 파랑 — 이완 */
}

function bodyDraw(g, r, sz) {
  if (!CAM.on || !r) return;
  const lm = BODY.lm;
  if (!lm || lm.length < 33) return;
  const res = BODY.res;
  const ten = res ? res.tension : { shL: 0, shR: 0, neck: 0, hip: 0, leg: 0, arm: 0 };
  const sm = BODY.lmSm;
  const map = (i) => {
    const p = (sm && sm[i]) || lm[i];
    if (!p) return null;
    return { x: r.ox + (CAM.mirror ? 1 - p.x : p.x) * r.dw, y: r.oy + p.y * r.dh };
  };
  const P = [];
  for (let i = 0; i < 33; i++) P[i] = map(i);
  const tOf = (i) => {
    const reg = POSE_REGION(i);
    if (i === PI.lSh) return ten.shL;
    if (i === PI.rSh) return ten.shR;
    if (reg === 'neck') return ten.neck;
    if (reg === 'arm') return Math.min(ten.arm, ten.shL > ten.shR ? ten.shL : ten.shR);
    if (reg === 'hip') return ten.hip;
    return ten.leg;
  };
  const visOf = (i) => (BODY.vis && BODY.vis[i] != null ? BODY.vis[i] : 1);
  const w = clamp(r.dw / 190, 1.4, 2.0);
  g.lineCap = 'round';
  g.lineJoin = 'round';
  /* 관절 선 — 두 관절 중 더 긴장한 쪽 색 */
  for (const [a, b] of POSE_EDGES) {
    const A = P[a], B = P[b];
    if (!A || !B) continue;
    if (visOf(a) < 0.35 || visOf(b) < 0.35) continue;
    const t = Math.max(tOf(a), tOf(b));
    g.strokeStyle = bodyJointColor(t);
    g.lineWidth = w;
    g.globalAlpha = t >= 0.55 ? 0.98 : 0.9;
    g.beginPath(); g.moveTo(A.x, A.y); g.lineTo(B.x, B.y); g.stroke();
  }
  g.globalAlpha = 1;
  /* 관절 점 */
  for (let i = 0; i < 33; i++) {
    const p = P[i];
    if (!p || visOf(i) < 0.35) continue;
    const t = tOf(i);
    const big = i === PI.lSh || i === PI.rSh || i === PI.lHip || i === PI.rHip;
    const rad = (big ? 3.0 : 2.1) * clamp(r.dw / 340, 0.85, 1.3);
    g.beginPath(); g.arc(p.x, p.y, rad, 0, TAU);
    g.fillStyle = 'rgba(5,18,26,.85)'; g.fill();
    g.beginPath(); g.arc(p.x, p.y, rad * 0.62, 0, TAU);
    g.fillStyle = bodyJointColor(t); g.fill();
  }
  /* 어깨 솟음 표시 — 귀-어깨 사이 위쪽 화살표 */
  const arrow = (shI, earI, t) => {
    if (t < 0.5) return;
    const s = P[shI], e = P[earI];
    if (!s || !e) return;
    const mx = (s.x + e.x) / 2, my = (s.y + e.y) / 2;
    const ah = 4.5 * clamp(r.dw / 340, 0.8, 1.4);
    g.strokeStyle = bodyJointColor(t);
    g.lineWidth = 1.6;
    g.beginPath();
    g.moveTo(mx, my + ah);
    g.lineTo(mx, my - ah);
    g.moveTo(mx - ah * 0.8, my - ah * 0.1);
    g.lineTo(mx, my - ah);
    g.lineTo(mx + ah * 0.8, my - ah * 0.1);
    g.stroke();
  };
  arrow(PI.lSh, PI.lEar, ten.shL);
  arrow(PI.rSh, PI.rEar, ten.shR);
  /* 목 앞빠짐 — 귀에서 앞(화면 위)쪽 점선 */
  if (ten.neck >= 0.55) {
    const e = P[PI.lEar], e2 = P[PI.rEar];
    if (e && e2) {
      g.setLineDash([3, 3]);
      g.strokeStyle = bodyJointColor(ten.neck);
      g.lineWidth = 1.3;
      g.beginPath();
      g.moveTo(e.x, e.y + 6); g.lineTo(e.x, e.y - 8);
      g.moveTo(e2.x, e2.y + 6); g.lineTo(e2.x, e2.y - 8);
      g.stroke();
      g.setLineDash([]);
    }
  }
  /* 코어 축 — 어깨 중점 ↔ 골반 중점 세로 기준선 */
  const a1 = P[PI.lSh], a2 = P[PI.rSh], h1 = P[PI.lHip], h2 = P[PI.rHip];
  if (a1 && a2 && h1 && h2) {
    const sx = (a1.x + a2.x) / 2, sy = (a1.y + a2.y) / 2;
    const hx = (h1.x + h2.x) / 2, hy = (h1.y + h2.y) / 2;
    g.setLineDash([4, 4]);
    g.strokeStyle = ten.hip >= 0.55 ? bodyJointColor(ten.hip) : 'rgba(56,189,248,.55)';
    g.lineWidth = 1.4;
    g.beginPath(); g.moveTo(sx, sy); g.lineTo(hx, hy); g.stroke();
    g.setLineDash([]);
  }
}

/* ---------- 7.5 얼굴 모드 — 표준(성악/벨팅/마크툽) 판정 ---------- */
const STD_CONF = {
  classical: {
    kr: '성악·클래식', tag: '세로 공간 + 광대 지지 + 턱 풀림',
    band: (st) => ({ lo: 0.34 + 0.09 * st, hi: 0.62 + 0.10 * st }),
    widthTol: 9, openMore: true,
  },
  belting: {
    kr: '벨팅·뮤지컬', tag: '고음에서 살짝 좁혀 모음 집중',
    band: (st) => ({ lo: 0.24, hi: 0.44 - 0.03 * st }),
    widthTol: 7, openMore: false,
  },
  marktube: {
    kr: '🎤 마크툽 믹스', tag: '고음에서 입 더 열지 않기 · 살짝 물고 광대 위로',
    band: (st) => ({ lo: 0.18, hi: 0.38 - 0.04 * st }),
    widthTol: 5, openMore: false,
  },
};
function v7Std() { return S.style === 'marktube' ? 'marktube' : S.style === 'belting' ? 'belting' : 'classical'; }
function v7StdConf() { return STD_CONF[v7Std()]; }

const V7F = { face: null, sound: null, paintAt: 0, at: 0 };

/* 입모양(세로/가로) 판정 — 표준과 지금 음높이(신전)에 맞춰 */
function v7MouthJudge(ratio, st) {
  const c = v7StdConf();
  const b = c.band(clamp(st || 0, 0, 1));
  if (!(ratio > 0)) return { k: 'idle', tone: 'idle', word: '측정 중', bar: 0 };
  if (ratio > b.hi * 1.28) {
    return {
      k: 'high', tone: 'warn', word: '너무 크게 벌어짐',
      bar: clamp(100 - (ratio - b.hi) / Math.max(0.05, b.hi) * 90, 0, 100),
    };
  }
  if (ratio < b.lo * 0.78) {
    return { k: 'low', tone: 'warn', word: '세로 공간 부족', bar: clamp(ratio / Math.max(0.05, b.lo) * 78, 0, 100) };
  }
  if (ratio >= b.lo && ratio <= b.hi) {
    return { k: 'ok', tone: 'good', word: '적정', bar: 100 };
  }
  if (ratio > b.hi) {
    return { k: 'wide', tone: 'soft', word: '조금 넓음', bar: clamp(100 - (ratio - b.hi) / 0.08 * 28, 55, 100) };
  }
  return { k: 'narrow', tone: 'soft', word: '조금 좁음', bar: clamp(60 + (ratio - b.lo * 0.78) / Math.max(0.02, b.lo * 0.22) * 40, 55, 100) };
}

/* ----- 얼굴 3시각 + 소리 2음향 ----- */
function v7FaceAfter(now) {
  if (!CAM.on || !CAM.sm || !CAM.faceAt) { V7F.face = null; return; }
  if (now - (V7F.at || 0) < 160) return;
  V7F.at = now;
  const sm = CAM.sm;
  const d = CAM.delta;
  const ref = CAM.ref && CAM.ref.m ? CAM.ref.m : null;
  const st = S.ev && isFinite(S.ev.stretch) ? S.ev.stretch : 0.3;
  const std = v7Std();
  const conf = v7StdConf();

  /* ① 광대 — 기준 대비 리프팅 */
  const liftPct = d ? d.liftPct : 0;
  const cheekBar = clamp(56 + liftPct * 2.6, 0, 100);
  const cheek = liftPct >= -4
    ? { k: 'ok', tone: liftPct > 26 ? 'soft' : 'good', word: liftPct > 26 ? '살짝 과함' : '지지 좋음', bar: cheekBar }
    : liftPct >= -10
      ? { k: 'soft', tone: 'soft', word: '조금 내려옴', bar: cheekBar }
      : { k: 'low', tone: 'warn', word: '광대 내려옴', bar: cheekBar };

  /* ② 입꼬리 — 옆찢어짐·처짐·좌우 비대칭 */
  const widthPct = d ? d.mouthPct : 0;
  const asym = CAM.plus && CAM.plus.asym != null ? CAM.plus.asym : null;
  const spread = widthPct > conf.widthTol + 2;
  const droop = liftPct <= -8;
  const skew = asym != null && asym >= 24;
  let corner;
  const cornerBar = clamp(88 - Math.max(0, widthPct) * 3.2 - Math.max(0, -liftPct) * 2.4 - (asym || 0) * 0.6, 0, 100);
  if (spread) corner = { k: 'spread', tone: 'warn', word: '옆으로 찢어짐', bar: cornerBar };
  else if (droop) corner = { k: 'droop', tone: 'warn', word: '입꼬리 처짐', bar: cornerBar };
  else if (skew) corner = { k: 'skew', tone: 'soft', word: '좌우 한쪽 쏠림', bar: cornerBar };
  else if (cornerBar >= 78) corner = { k: 'ok', tone: 'good', word: '입꼬리 지지', bar: cornerBar };
  else corner = { k: 'soft', tone: 'soft', word: '조금 낮음', bar: cornerBar };

  /* ③ 입모양 — 세로/가로 비율 */
  const mouth = v7MouthJudge(sm.mouthRatio, st);

  V7F.face = {
    at: now, std, cheek, corner, mouth,
    ratio: sm.mouthRatio, widthPct, liftPct, asym,
    band: conf.band(clamp(st, 0, 1)),
    st,
  };
  if (now - (V7F.paintAt || 0) > 220) { V7F.paintAt = now; v7Paint(false); }
}

/* 소리: 전방 배출(2.2–4kHz) · 무게감(저역 눌림·무게중심) */
function v7Sound(now) {
  const L = S.live;
  if (!L.active) { V7F.sound = null; return null; }
  const fs = L.frames.filter((f) => f.t > L.now - 1.8 && f.voiced && f.f0 > 0);
  const fw = fs.map((f) => f.fwd).filter((x) => x != null && isFinite(x));
  if (fw.length < 3) {
    V7F.sound = { ok: false, live: true };
    return V7F.sound;
  }
  const fwd = median(fw);
  const cents = fs.map((f) => f.cent).filter((x) => x != null && isFinite(x) && x > 0);
  const cent = cents.length ? median(cents) : null;
  const hs = fs.map((f) => f.h1h2).filter((x) => x != null && isFinite(x));
  const h = hs.length ? median(hs) : null;
  const ten = S.ev && S.ev.tension ? S.ev.tension.score : null;

  /* 전방 배출: 2.2–4kHz가 800–2kHz보다 얼마나 살아 있는가(dB) */
  let fwdScore = Math.round(clamp((fwd + 24) / 14 * 100, 0, 100));
  /* 개인 기준(최근 30초 중간값)보다 앞으로 나왔는지 살짝 가산 */
  const past = L.frames.filter((f) => f.t > L.now - 30 && f.fwd != null).map((f) => f.fwd);
  const base = past.length >= 12 ? median(past) : null;
  if (base != null) fwdScore = Math.round(clamp(fwdScore + (fwd - base) * 3.0, 0, 100));

  /* 무게감: 스펙트럼 무게중심이 낮고 + 저역 과잉 + H1−H2 눌림 + 높은 텐션 */
  let wScore = 100;
  if (cent) wScore -= clamp((1100 - cent) / 800 * 26, 0, 26);
  if (h != null && h < -8) wScore -= clamp((-8 - h) * 2.4, 0, 20);
  if (ten != null && ten > 60) wScore -= clamp((ten - 60) * 0.8, 0, 22);
  const lowcFr = fs.map((f) => f.lowc).filter((x) => x != null && isFinite(x));
  if (lowcFr.length >= 3) {
    const lowc = median(lowcFr);
    if (lowc > 0) wScore -= clamp(lowc * 4, 0, 16);
  }
  wScore = Math.round(clamp(wScore, 0, 100));

  const fwdV = fwdScore >= 62
    ? { tone: 'good', word: '맑게 빠져나옴' }
    : fwdScore >= 40 ? { tone: 'soft', word: '조금 먹힘' } : { tone: 'warn', word: '뒤로 먹힘' };
  const wV = wScore >= 68
    ? { tone: 'good', word: '가볍고 탄력적' }
    : wScore >= 45 ? { tone: 'soft', word: '조금 무거움' } : { tone: 'warn', word: '무겁게 눌림' };

  V7F.sound = {
    ok: true, live: true, fwd, cent, h, ten, fwdScore, wScore,
    fwdV, wV, ahead: base != null ? fwd - base : null,
  };
  return V7F.sound;
}

/* 표준별 한 줄 코치 — 얼굴 밴드 상단에 붙는다 */
function v7CoachLine() {
  const f = V7F.face;
  const s = V7F.sound;
  const std = v7Std();
  const zone = S.ev && S.ev.zone ? S.ev.zone.code : 0;
  const high = zone >= 1;
  if (std === 'marktube') {
    if (f && f.mouth.k === 'high') return '고음에서 입 더 열지 말고 앞쪽으로 살짝 물며 광대 위로 띄우기';
    if (f && f.corner.k === 'spread') return '입꼬리를 옆으로 찢지 말고 광대(윗볼)만 살짝 걸기';
    if (s && s.ok && s.wScore < 50) return '저역 누르지 말고 2.5–4k 링만 앞으로 얹기';
    if (s && s.ok && s.fwdScore < 45) return '먹힌 소리 · 모음을 살짝 모아 코 앞쪽으로 던지기';
    if (f && f.cheek.tone === 'warn') return '윗볼을 살짝 들어 앞으로 쏘는 모양 만들기';
    if (high) return '고음 · 입은 지금 크기 그대로, 광대 위로 살짝 물기';
    return '중간~좁은 입 · 앞쪽으로 살짝 물며 광대 위로';
  }
  if (std === 'belting') {
    if (f && f.corner.k === 'spread') return '입꼬리 옆찢어짐 · 모음을 살짝 모아 집중하기';
    if (f && f.mouth.k === 'high') return '입이 커졌어요 · 세로를 조금 줄이고 모음을 좁히기';
    if (s && s.ok && s.wScore < 50) return '무겁게 눌림 · 하복부 탄성으로 가볍게 띄우기';
    if (f && f.cheek.tone === 'warn') return '광대를 올려 링을 앞에 세우기';
    return '고음에서도 링은 앞에 · 입은 과하게 벌리지 않기';
  }
  if (f && f.mouth.k === 'low') return '세로 공간이 부족해요 · 점선 목표까지 조금 더 열기';
  if (f && f.cheek.tone === 'warn') return '광대가 내려왔어요 · 웃듯이 윗볼 들기';
  if (f && f.mouth.k === 'high') return '입이 너무 벌어졌어요 · 세로를 조금 줄이기';
  if (s && s.ok && s.fwdScore < 45) return '소리가 뒤로 먹혀요 · 광대 앞으로 모으기';
  return '세로 공간 + 광대 지지 + 턱 풀림 유지';
}

/* ---------- 7.6 화면(밴드) 그리기 ---------- */
function v7ToneCls(el, tone) {
  if (!el) return;
  el.classList.remove('tone-good', 'tone-soft', 'tone-warn', 'tone-idle');
  el.classList.add('tone-' + (tone || 'idle'));
}

function v7Paint(force) {
  const now = performance.now();
  if (!force && now - (V7.paintAt7 || 0) < 180) return;
  V7.paintAt7 = now;
  /* 소리(전방 배출·무게감)는 모드와 무관하게 늘 갱신해 둔다 — 얼굴로 돌아오면 바로 최신값 */
  try { v7Sound(now); } catch (eS) { /* ignore */ }
  const bodyBand = $('bodyBand');
  const faceBand = $('faceBand');
  if (bodyBand) bodyBand.hidden = V7.mode !== 'body';
  if (faceBand) faceBand.hidden = V7.mode !== 'face';

  if (V7.mode === 'body') {
    const r = BODY.res;
    const coreEl = $('bbCoreWord');
    const subEl = $('bbCoreSub');
    const coreBox = $('bbCore');
    if (coreBox) {
      coreBox.classList.remove('k-good', 'k-shoulder', 'k-collapse', 'k-near', 'k-wait');
      coreBox.classList.add('k-' + (r ? r.core.k : 'wait'));
    }
    if (coreEl) coreEl.textContent = r ? r.core.word : (BODY.model === 'ready' ? '사람을 찾는 중' : BODY.model === 'loading' ? '전신 모델 준비 중…' : '측정 전');
    if (subEl) subEl.textContent = r ? r.core.sub
      : BODY.model === 'error' ? '전신 모델을 불러오지 못했어요 · 영상만 보여 드립니다'
        : '머리부터 발까지 한 화면에 담으면 어깨·목·골반·코어를 봅니다';

    const m = r ? r.m : null;
    const put = (id, score, word) => {
      const el = $(id);
      if (!el) return;
      const v = el.querySelector('.bbp-v');
      const em = el.querySelector('.bbp-track em');
      const s = el.querySelector('.bbp-s');
      if (v) v.textContent = score == null ? '—' : String(score);
      if (em) em.style.width = (score == null ? 0 : clamp(score, 0, 100)).toFixed(0) + '%';
      if (s) s.textContent = score == null ? '—' : word(score);
      el.classList.toggle('good', score != null && score < 22);
      el.classList.toggle('warn', score != null && score >= 50);
    };
    const w = (s) => (s < 20 ? '좋음' : s < 38 ? '거의' : s < 58 ? '주의' : '긴장');
    if (r) {
      put('bbSh', r.parts.sh, w);
      put('bbNeck', r.parts.neck, w);
      put('bbHip', r.parts.hip, w);
      put('bbLeg', r.parts.leg, w);
    } else {
      put('bbSh', null, w); put('bbNeck', null, w); put('bbHip', null, w); put('bbLeg', null, w);
    }
    const badgeBox = $('bbBadges');
    if (badgeBox) {
      const list = r ? r.badges : [];
      const html = list.length
        ? list.slice(0, 4).map((b) => '<span class="bb-badge ' + b.tone + '">' + b.text + '</span>').join('')
        : '<span class="bb-badge idle">카메라를 켜면 배지가 뜹니다</span>';
      if (badgeBox.dataset.html !== html) { badgeBox.innerHTML = html; badgeBox.dataset.html = html; }
    }
    if (m) {
      bodyNote(m.voiced
        ? '소리 내는 동안 어깨·목·축이 그대로인지 보고 있어요 · 영상 뼈대 추정입니다'
        : '소리를 내면 그 순간의 코어 지지를 함께 판정합니다');
    }
  } else {
    const f = V7F.face;
    const s = V7F.sound;
    const conf = v7StdConf();
    txt('fbStd', conf.kr + ' 기준');
    txt('fbStdTag', conf.tag);
    txt('fbCoach', v7CoachLine());
    const row = (id, tone, word, bar, val) => {
      const el = $(id);
      if (!el) return;
      v7ToneCls(el, tone);
      const w = el.querySelector('.fb-v');
      const em = el.querySelector('.fb-track em');
      if (w) w.textContent = word;
      if (em) em.style.width = clamp(bar == null ? 0 : bar, 0, 100).toFixed(0) + '%';
      const vv = el.querySelector('.fb-num');
      if (vv) vv.textContent = val == null ? '' : val;
    };
    if (f) {
      row('fbCheek', f.cheek.tone, f.cheek.word, f.cheek.bar,
        f.liftPct >= 0 ? '+' + Math.round(f.liftPct) + '%' : Math.round(f.liftPct) + '%');
      row('fbCorner', f.corner.tone, f.corner.word, f.corner.bar,
        f.asym != null ? '좌우 ' + Math.round(f.asym) + '%' : null);
      const b = f.band;
      row('fbMouth', f.mouth.tone, f.mouth.word, f.mouth.bar,
        f.ratio.toFixed(2) + ' [' + b.lo.toFixed(2) + '–' + b.hi.toFixed(2) + ']');
    } else {
      row('fbCheek', 'idle', '측정 전', 0, null);
      row('fbCorner', 'idle', '측정 전', 0, null);
      row('fbMouth', 'idle', '측정 전', 0, null);
    }
    if (s && s.ok) {
      row('fbFwd', s.fwdV.tone, s.fwdV.word, s.fwdScore,
        '2.2–4k ' + (s.fwd >= 0 ? '+' : '') + s.fwd.toFixed(1) + 'dB');
      row('fbWeight', s.wV.tone, s.wV.word, s.wScore,
        (s.cent ? Math.round(s.cent) + 'Hz' : '') + (s.h != null ? ' · H1−H2 ' + s.h.toFixed(1) : ''));
    } else {
      row('fbFwd', 'idle', S.live.active ? '소리를 내면 측정' : '마이크를 켜면 측정', 0, null);
      row('fbWeight', 'idle', S.live.active ? '소리를 내면 측정' : '마이크를 켜면 측정', 0, null);
    }
  }
  v7PaintMode();
}

/* ---------- 7.7 밖으로 내보내는 테스트/디버그 훅 ---------- */
function v7Hooks() {
  return {
    mode: () => V7.mode,
    setMode: (m) => v7SetMode(m),
    settings: () => ({
      mode: V7.mode, std: v7Std(), stdKr: v7StdConf().kr,
      band: V7F.face ? V7F.face.band : v7StdConf().band(clamp(S.ev && S.ev.stretch || 0.3, 0, 1)),
      mouthTarget: +camMouthTarget().toFixed(3),
    }),
    face: () => (V7F.face ? {
      cheek: V7F.face.cheek, corner: V7F.face.corner, mouth: V7F.face.mouth,
      ratio: +V7F.face.ratio.toFixed(3), liftPct: +V7F.face.liftPct.toFixed(1),
      widthPct: +V7F.face.widthPct.toFixed(1), asym: V7F.face.asym,
      band: V7F.face.band,
    } : null),
    sound: () => (V7F.sound ? { ...V7F.sound, fwd: V7F.sound.fwd == null ? null : +V7F.sound.fwd.toFixed(2), cent: V7F.sound.cent == null ? null : Math.round(V7F.sound.cent) } : null),
    coach: () => v7CoachLine(),
    body: {
      start: () => poseLoad(),
      stop: () => poseStopModel(),
      inject: (lm, vis) => {
        if (!CAM.on) { CAM.on = true; CAM.status = 'live'; CAM.virtual = true; camPaint(); }
        const now = performance.now();
        BODY.lm = lm; BODY.vis = vis || null;
        bodyApply(lm, vis, now);
        return v7Hooks().body.state();
      },
      base: () => bodyStartBase(),
      setRef: (r) => { BODY.ref = r; BODY.refAcc = []; },
      resetRef: () => { BODY.ref = null; BODY.refAcc = []; BODY.res = null; },
      state: () => ({
        mode: V7.mode, model: BODY.model, modelErr: BODY.modelErr,
        worker: BODY.workerOk ? BODY.wDelegate : 'off', wErr: BODY.wErr,
        sent: BODY.wSent, skipped: BODY.wSkipped, miss: BODY.wMiss, down: !!BODY.wDown,
        frames: BODY.frames, bad: BODY.bad, fps: BODY.fps,
        fresh: BODY.at ? Math.round(performance.now() - BODY.at) : -1,
        ref: BODY.ref ? {
          torso: +BODY.ref.torso.toFixed(4), shr: +BODY.ref.shr.toFixed(4),
          shrL: +BODY.ref.shrL.toFixed(4), shrR: +BODY.ref.shrR.toFixed(4),
          tilt: +BODY.ref.tilt.toFixed(4), neckZ: +BODY.ref.neckZ.toFixed(4),
          noseBelow: +BODY.ref.noseBelow.toFixed(4), n: BODY.ref.n,
        } : null,
        sm: BODY.sm ? {
          torso: +BODY.sm.torso.toFixed(4), shr: +BODY.sm.shr.toFixed(4),
          tilt: +BODY.sm.tilt.toFixed(4), lean: +BODY.sm.lean.toFixed(4),
          neckZ: +BODY.sm.neckZ.toFixed(4), noseBelow: +BODY.sm.noseBelow.toFixed(4),
          legsOk: !!BODY.sm.legsOk, kneeL: BODY.sm.kneeL, kneeR: BODY.sm.kneeR,
        } : null,
        res: BODY.res ? {
          core: BODY.res.core, parts: BODY.res.parts,
          tension: {
            shL: +BODY.res.tension.shL.toFixed(2), shR: +BODY.res.tension.shR.toFixed(2),
            neck: +BODY.res.tension.neck.toFixed(2), hip: +BODY.res.tension.hip.toFixed(2),
            leg: +BODY.res.tension.leg.toFixed(2),
          },
          m: BODY.res.m, badges: BODY.res.badges,
        } : null,
      }),
      advice: () => bodyAdvice(),
    },
    tail: () => ({
      jitter: (() => { const q = /[?&]pslow=(\d+)/.exec(location.search || ''); return q ? +q[1] : 0; })(),
    }),
  };
}

/* 전신 랜드마크 스무딩 (얇은 선이 떨리지 않게) */
function bodySmooth(lm) {
  const prev = BODY.lmSm;
  if (!prev || prev.length !== lm.length) { BODY.lmSm = lm.map((p) => ({ x: p.x, y: p.y, z: p.z })); return BODY.lmSm; }
  const out = new Array(lm.length);
  for (let i = 0; i < lm.length; i++) {
    const p = lm[i] || prev[i];
    const q = prev[i];
    out[i] = { x: q.x + ((p.x || 0) - q.x) * 0.34, y: q.y + ((p.y || 0) - q.y) * 0.34, z: q.z + ((p.z || 0) - q.z) * 0.34 };
  }
  BODY.lmSm = out;
  return out;
}


/* 전신 모델을 메인 스레드에서 직접 돌리는 폴백 경로 */
function poseMainTick(v, now) {
  if (!BODY.mainModel) return;
  if (BODY.wBusy) { camLoopNext(180); return; }
  BODY.wBusy = true;
  const t0 = performance.now();
  bodyFpsTick(t0);
  let res = null;
  try { res = BODY.mainModel.detectForVideo(v, now); } catch (e) { res = null; BODY.bad++; }
  BODY.wBusy = false;
  const t = performance.now() - t0;
  BODY.took = t;
  const lms = res && res.landmarks && res.landmarks[0];
  if (!lms || !lms.length) { BODY.wMiss++; bodyMiss(now); camLoopNext(220); return; }
  BODY.wMiss = 0;
  bodyApply(lms, null, now);
  camLoopNext(Math.max(160, Math.min(340, t * 1.6)));
}

async function boot() {
  loadPrefs();
  loadAlertPref();
  refreshVoice();
  buildControls();
  buildLab();
  updateSimControls();
  updateCalUI();
  updateStyleUI();
  updateTrUI();
  renderAB();
  renderWarmLog();
  attachEvents();
  v5FoldBoot();
  focusBoot();
  staffFoldBoot();
  syncTransport();
  setAlertOn(AL.on);
  armAudioUnlock();
  micDspButton();
  studioBoot();
  v7Boot();
  st55Boot();
  chat63Boot();
  bootEmbedded();
  requestAnimationFrame(loop);
  window.__VTL = {
    S,
    ready: false,
    v7: () => (V7.on ? v7Hooks() : null),
    theme: () => ({ dark: isDarkTheme(), cls: document.documentElement.className, saved: (() => { try { return localStorage.getItem(THEME_KEY); } catch (e) { return null; } })(), metaColor: (document.querySelector('meta[name="color-scheme"]') || {}).content || null, metaTheme: (document.querySelector('meta[name="theme-color"]') || {}).content || null, bodyBg: getComputedStyle(document.body).backgroundColor }),
    setTheme: (dark) => { themeSet(!!dark, true); return isDarkTheme(); },
    panels: () => ({
      ids: PANEL_IDS.slice(),
      core: PANEL_CORE.slice(),
      tab: PANEL.tab,
      all: !!PANEL.all,
      on: PANEL_IDS.filter((id) => PANEL.on[id]),
      count: document.querySelectorAll('.panel:not([hidden])').length,
      chips: Array.from(document.querySelectorAll('.pchip[data-panel]')).map((c) => ({ id: c.dataset.panel, on: c.getAttribute('aria-pressed') === 'true', cur: c.getAttribute('aria-current') === 'true', text: c.textContent.trim() })),
      hint: $('pbHint') ? $('pbHint').textContent : '',
      err: PANEL.err || null,
      overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    }),
    setPanel: (id, on) => { panelSet(id, on); return PANEL_IDS.filter((k) => PANEL.on[k]); },
    trill: () => ({
      hz: TRILL.hz == null ? null : +TRILL.hz.toFixed(2),
      reg: TRILL.reg, sustain: TRILL.sustain, depth: TRILL.depth,
      voiced: TRILL.voiced, pitch: TRILL.pitch, state: TRILL.state,
      freshMs: TRILL.at ? Math.round(performance.now() - TRILL.at) : null,
      samples: TRILL.n,
      meanDb: TRILL.meanDb == null ? null : TRILL.meanDb,
      segDepth: TRILL.segDepth || null,
      inDb: S.live.inDb == null ? null : +S.live.inDb.toFixed(1),
      badge: $('trillBadge') ? $('trillBadge').textContent : '',
      hzText: $('trillHz') ? $('trillHz').textContent : '',
      regText: $('trillReg') ? $('trillReg').textContent : '',
      sustainText: $('trillSustain') ? $('trillSustain').textContent : '',
      voicedText: $('trillVoiced') ? $('trillVoiced').textContent : '',
      msg: $('trillMsg') ? $('trillMsg').textContent : '',
    }),
    cq: () => ({
      cq: $('cqBig') ? $('cqBig').textContent : '',
      band: $('cqBandText') ? $('cqBandText').textContent : '',
      h1h2: $('cqH1H2') ? $('cqH1H2').textContent : '',
      tilt: $('cqTilt') ? $('cqTilt').textContent : '',
      stab: $('cqStab') ? $('cqStab').textContent : '',
      state: $('cqStateBadge') ? $('cqStateBadge').textContent : '',
      cause: $('cqCause') ? $('cqCause').textContent : '',
      fix: $('cqFix') ? $('cqFix').textContent : '',
    }),
    frameAt,
    seek: (t) => seek(t),
    play,
    pause,
    summary: () => (S.analysis ? JSON.parse(JSON.stringify(S.analysis.summary)) : null),
    simulate: (patch) => { Object.assign(S.sim, patch || {}); updateSimControls(); return regenerate({ play: false }); },
    setVoice: (key) => { if (VOICE_TYPES[key]) { S.voice = key; refreshVoice(); updateCalUI(); savePrefs(); } return voiceType().kr; },
    calibrate: startCalibration,
    eval: () => { const ev = evaluateVoice(); return JSON.parse(JSON.stringify(ev)); },
    alert: () => {
      const box = $('liveAlert'), adv = $('laAdvice');
      return {
        on: AL.on,
        level: box ? box.dataset.level : null,
        badge: $('laBadge') ? $('laBadge').textContent : '',
        state: $('laState') ? $('laState').textContent : '',
        metrics: $('laMetrics') ? $('laMetrics').textContent : '',
        advice: adv ? adv.textContent : '',
        adviceShown: adv ? !adv.hidden : false,
        key: AL.cur ? AL.cur.key : null,
        voiced: alertVoiceNow(),
        hold: AL_HOLD_MS,
        switchMs: AL_SWITCH_MS,
      };
    },
    setAlert: (on) => { setAlertOn(on); return AL.on; },
    alertTiming: () => ({
      switchMs: AL_SWITCH_MS, fastMs: AL_SWITCH_FAST_MS, minDwellMs: AL_MIN_DWELL_MS, holdMs: AL_HOLD_MS,
      inputThreshDb: INPUT_DB_THRESH, inputFreshMs: INPUT_FRESH_MS,
      sameFamilyKept: alertFamily('pass-ok1@good') === alertFamily('pass-ok2@good'),
      diffFamilyKept: alertFamily('pass-ok1@good') === alertFamily('press@hot'),
    }),
    alertNow: () => ({
      level: $('liveAlert') ? $('liveAlert').dataset.level : null,
      badge: $('laBadge') ? $('laBadge').textContent : '',
      state: $('laState') ? $('laState').textContent : '',
      action: $('laAction') ? $('laAction').textContent : '',
      actionShown: $('laAction') ? !$('laAction').hidden : false,
      advice: $('laAdvice') ? $('laAdvice').textContent : '',
      curKey: AL.cur ? AL.cur.key : null,
    }),
    coachFeed: {
      report: () => (COACH.data ? JSON.parse(JSON.stringify(COACH.data)) : null),
      show: () => coachReportShow(),
      hide: coachReportHide,
      drill: (sec) => { coachStartDrill(sec); return { on: DRILL.on, guide: !!DRILL.guide, key: DRILL.key, name: $('drillName') ? $('drillName').textContent : '' }; },
      state: () => ({ hidden: $('coachModal') ? $('coachModal').hidden : null, meta: $('coachRepMeta') ? $('coachRepMeta').textContent : '', good: $('coachRepGood') ? $('coachRepGood').textContent : '', fix: $('coachRepFix') ? $('coachRepFix').textContent : '', drill: $('coachRepDrill') ? $('coachRepDrill').textContent : '' }),
    },
    meter: () => {
      const L = S.live;
      const bar = $('lvlBar');
      return {
        inDb: L.inDb == null ? null : +L.inDb.toFixed(1),
        inputAlive: !!(L.inAt && performance.now() - L.inAt < INPUT_FRESH_MS && L.inDb > INPUT_DB_THRESH),
        width: bar ? bar.style.width : '',
        lockText: $('liveLockText') ? $('liveLockText').textContent : '',
        lockSub: $('liveLockSub') ? $('liveLockSub').textContent : '',
        deadAudio: !!L.deadAudio,
        audioState: L.audioState || (actx ? actx.state : null),
        snr: L.snr == null ? null : +L.snr.toFixed(1),
        noiseFloor: L.noiseFloor,
        gateOpen: !!(L.frames.length && L.frames[L.frames.length - 1].f0 > 0),
      };
    },
    dsp: () => micDspPref(),
    setDsp: (p) => { saveMicDspPref(p || {}); micDspButton(); return micDspPref(); },
    camState: () => ({
      status: CAM.status, on: CAM.on, model: CAM.model, modelErr: CAM.modelErr || null,
      constraintTag: CAM.constraintTag || null, attempts: CAM.attempts ? CAM.attempts.slice() : [],
      note: CAM.note, noteWarn: CAM.noteWarn,
      fixVisible: $('btnCamFix') ? !$('btnCamFix').hidden : false,
      fixLabel: $('btnCamFix') ? $('btnCamFix').textContent : '',
      embedShown: $('camEmbed') ? !$('camEmbed').hidden : false,
      embedNoteShown: $('embedNote') ? !$('embedNote').hidden : false,
      embedded: inEmbeddedFrame(),
      videoW: $('camVideo') ? $('camVideo').videoWidth : 0,
    }),
    supportRx: () => { const ev = evaluateVoice(); return supportRx(ev); },
    panelText: (id) => { const el = $(id); return el ? el.textContent : null; },
    phraseEnd: () => (S.live.lastPhraseEnd ? JSON.parse(JSON.stringify(S.live.lastPhraseEnd)) : null),
    session: () => ({ events: (S.session && S.session.events ? S.session.events.slice(-40) : []), open: $('sumModal') ? !$('sumModal').hidden : false, body: $('sumBody') ? $('sumBody').textContent : '' }),
    showSummary: () => { maybeSessionSummary(); return $('sumModal') ? !$('sumModal').hidden : false; },
    vow5: () => ({ on: VOW5.on, buckets: VOW5.buckets ? Object.keys(VOW5.buckets).map((k) => k + ':' + VOW5.buckets[k].length) : [], score: $('v5Score') ? $('v5Score').textContent : '', msg: $('v5Msg') ? $('v5Msg').textContent : '' }),
    sovt: () => ({ phase: SOVT.phase, step: $('sovtStep') ? $('sovtStep').textContent : '', delta: $('sovtDelta') ? $('sovtDelta').textContent : '', a1: SOVT.a1, a2: SOVT.a2 }),
    v6: () => {
      const ctV = V6.ct == null ? null : clamp((V6.ct - 6) / 70, 0, 1);
      return {
        on: V6.on, rest: +V6.rest.toFixed(3), instDb: +V6.instDb.toFixed(1),
        ct: V6.ct == null ? null : Math.round(V6.ct),
        ta: V6.ta == null ? null : Math.round(V6.ta),
        cq: V6.cq == null ? null : Math.round(V6.cq),
        leak: V6.leak, press: V6.press, fresh: V6.fresh,
        lenPct: ctV == null ? null : Math.round((0.58 + 0.37 * ctV) * 100),
        thickPct: ctV == null ? null : Math.round((1 - ctV) * 100),
        phase: +(S.gPhase % 1).toFixed(4),
        mode: S.mode,
        trail: V6.trail.length, notes: V6.notes.length,
        breaks: V6.breaks.map((b) => v6NoteName(b.midi)),
      };
    },
    v6Feed: (pts) => {
      for (const q of (pts || [])) {
        V6.trail.push({ t: performance.now(), midi: q.midi, ta: q.ta, f0: midiToFreq(q.midi) });
      }
      V6.notesAt = 0;
      v6NoteStats(performance.now());
      return { notes: V6.notes.length, breaks: V6.breaks.map((b) => v6NoteName(b.midi)) };
    },
    focus: () => ({ on: !!PANEL.all, tab: PANEL.tab, panels: PANEL_IDS.filter((id) => PANEL.on[id]) }),
    setFocus: (on) => {
      PANEL.all = !!on;
      panelApply();
      return PANEL_IDS.filter((id) => PANEL.on[id]);
    },
    v5: () => {
      const L = S.live;
      const s = L.v5s;
      const rec = L.frames.filter((f) => f.t > L.now - 2.6);
      const fresh = v5Fresh();
      const ui = { depth: fresh ? v5Depth(rec, camStillScore()) : null };
      ui.vib = L.summary && L.summary.vib ? L.summary.vib : null;
      ui.focus = fresh ? v5Focus(rec, L.frames.length ? L.frames[L.frames.length - 1].f0 : 0, s) : null;
      ui.split = s ? v5StyleSplit(s, ui.vib) : null;
      ui.leak = fresh ? v5Leak(rec, s, S.ev && S.ev.tension ? S.ev.tension.score : null, S.ev ? S.ev.ring : null, ui.depth ? ui.depth.score : null) : null;
      const out = {
        ready: !!(s && fresh), values: s || null, raw: L.v5raw || null, depth: ui.depth, focus: ui.focus, split: ui.split, leak: ui.leak,
        flows: L.flows, onset: L.onsetHist.slice(-3), prep: L.prepHist.slice(-3), legato: L.legatoHist.slice(-3),
        recovery: L.recHist.slice(-3), vib: ui.vib, map: L.noteMap,
        drill: { on: DRILL.on, done: DRILL.done, key: DRILL.key, count: DRILL.count, msg: DRILL.msg },
        rx: (DRILL.lastItems || []).map((x) => ({ key: x.key, title: x.title, goal: x.goal ? x.goal.label : null })),
        specShare: v5SpecShare(styleMode() === 'classical' ? 2500 : 3000, styleMode() === 'classical' ? 3500 : 4000),
      };
      return JSON.parse(JSON.stringify(out));
    },
    v5texts: () => {
      const g = (id) => ($(id) ? $(id).textContent : '');
      return {
        cq: g('v5Cq'), cqSub: g('v5CqSub'), nasal: g('v5Nasal'), nasalSub: g('v5NasalSub'),
        focus: g('v5Focus'), focusSub: g('v5FocusSub'),
        palatalL: g('v5PalatalL'), palatalR: g('v5PalatalR'), classic: g('v5ClassicL'), vocal: g('v5StyleR'),
        leak: g('v5LeakBadge'), leakMsg: g('v5LeakMsg'), depth: g('v5Depth'), depthSub: g('v5DepthSub'),
        vib: g('v5VibRate') + ' ' + g('v5VibDepth') + ' ' + g('v5VibReg'), vibStatus: g('v5VibStatus'),
        onset: g('v5OnsetBadge'), prep: g('v5PrepBadge'), legato: g('v5Legato'), recovery: g('v5Recovery'),
        foldCt: g('foldCt'), foldTa: g('foldTa'), foldContact: g('foldContact'),
        specShare: g('specShare'), pmap: g('pmapNote'), drift: g('driftNow') + ' ' + g('driftTrend'),
        drillCount: g('drillCount'), drillMsg: g('drillMsg'),
        rx: $('rxList') ? $('rxList').textContent.replace(/\s+/g, ' ').slice(0, 260) : '',
      };
    },
    v5drill: (k) => { v5DrillStart(k); return { on: DRILL.on, key: DRILL.key }; },
    v5scan: () => { v5ScanFlows(); return JSON.parse(JSON.stringify({ flows: S.live.flows, legato: S.live.legatoHist.slice(-4), rec: S.live.recHist.slice(-4), prep: S.live.prepHist.slice(-4), onset: S.live.onsetHist.slice(-4) })); },
    v5dbg: (n) => S.live.frames.slice(-(n || 60)).map((f) => ({ t: +f.t.toFixed(2), f0: Math.round(f.f0), vk: f.vkey, vc: f.vconf == null ? null : +f.vconf.toFixed(2), f1: Math.round(f.f1), f2: Math.round(f.f2), cq: f.cq == null ? null : Math.round(f.cq), nas: f.nasal == null ? null : Math.round(f.nasal), pal: f.palatal == null ? null : Math.round(f.palatal), lv: +(f.level || 0).toFixed(3), v: !!f.voiced })),
    v5stop: () => { v5DrillStop(); return true; },
    st55raw: () => ST55,
    st55: () => ({
      genre: ST55.genre, genreBand: genre55Band(), tab: ST55.tab,
      monitor: ST55.monitor, trans: ST55.pnTrans, bpm: PN.bpm,
      cal: { floor: ST55.cal.floor, gain: ST55.cal.gain, at: ST55.cal.at, active: ST55.cal.active },
      best: ST55.best ? { cq: ST55.best.cq, nasal: ST55.best.nasal, at: ST55.best.at } : null,
      fatigue: { ...ST55.fatigue },
      warm: { on: ST55.warm.on, i: ST55.warm.i, badge: $('warm55Badge') ? $('warm55Badge').textContent : '' },
      messa: { on: ST55.messa.on, result: ST55.messa.result, score: $('messa55Score') ? $('messa55Score').textContent : '' },
      endur: { results: ST55.endur.results.slice(-3), best: ST55.endur.best },
      chord: { ...ST55.chord },
      ribbon: { on: ST55.ribbon.on, good: ST55.ribbon.good, total: ST55.ribbon.total, score: $('ribbon55Score') ? $('ribbon55Score').textContent : '' },
      camPlus: CAM.plus ? { asym: CAM.plus.asym, neck: CAM.plus.neck, frameTxt: CAM.plus.frameTxt, mouthOpen: CAM.plus.mouthOpen, tongue: CAM.plus.tongue } : null,
      ghost: !!ST55.ghost, hud: $('stageHud55') ? !$('stageHud55').hidden : false,
      lyrics: ST55.lyrics.length,
      rec: { sync: (REC.sync || []).length, wave: (REC.wave || []).length, ab: REC.ab ? { ...REC.ab } : null, rev: !!(RECAUD && RECAUD.rev), rate: $('recVideo') ? $('recVideo').playbackRate : 1 },
    }),
    st55warm: () => { warm55Start(); return true; },
    st55messa: () => { messa55Start(); return ST55.messa.on; },
    st55ribbon: () => { ribbon55Start(); return ST55.ribbon.on; },
    st55hud: (on) => { hud55Toggle(on); return $('stageHud55') ? !$('stageHud55').hidden : false; },
    st55genre: (k) => { st55Genre(k); return ST55.genre; },
    ...studioHooks(),
    fit: (f1f2) => fitVowelEnvelope,
    loadWavBase64: async (b64, name) => {
      const bin = atob(b64);
      const arr = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      const file = new File([arr], name || 'test.wav', { type: 'audio/wav' });
      return loadFile(file);
    },
    get state() { return { mode: S.mode, playhead: S.playhead, playing: S.playing, duration: S.duration, src: S.sourceName }; },
    dbg: () => ({ lpcCoeffs, lpcEnvelope, pickFormants, frames: S.analysis ? S.analysis.frames.slice(0, 6) : null }),
    liveState: () => ({
      active: S.live.active,
      status: S.live.status,
      frames: S.live.frames.length,
      now: +S.live.now.toFixed(2),
      duration: +S.duration.toFixed(2),
      reg: S.live.reg,
      loopCount: S.loopCount || 0,
      loopErr: S.loopErr || null,
      sampleRate: actx ? actx.sampleRate : 0,
      lastPump: S.live.lastPump,
      summary: S.live.summary ? JSON.parse(JSON.stringify(S.live.summary)) : null,
      msg: $('micStatus') ? $('micStatus').textContent : '',
      mode: S.mode,
      last: S.live.frames.length ? { ...S.live.frames[S.live.frames.length - 1] } : null,
    }),
    dbgVib: () => {
      const L = S.live;
      const recent = L.frames.filter((f) => f.t > L.now - 8 && f.f0 > 0);
      const cents = recent.map((f) => +(1200 * Math.log2(f.f0 / 220)).toFixed(1));
      return { now: L.now, total: L.frames.length, recent: recent.length, span: recent.length ? +(recent[recent.length - 1].t - recent[0].t).toFixed(2) : 0, cents: cents.slice(-40), scan: recent.length ? vibratoScan(recent) : null };
    },
    dbgPitch: () => {
      const L = S.live;
      if (!L.analyser) return null;
      const sr = actx ? actx.sampleRate : 48000;
      L.analyser.getFloatTimeDomainData(L.buf);
      let sum = 0;
      for (let i = 0; i < L.buf.length; i++) sum += L.buf[i] * L.buf[i];
      const rms = Math.sqrt(sum / L.buf.length);
      const ds = resample(L.buf, sr, 16000);
      const off = Math.max(0, ds.length - 512);
      const y = yinFrame(ds, off, 512, 16000, 60, 1250);
      const t = trackPitch(ds, off, 512, 16000, 60, 1250);
      return { sr, rms: +rms.toFixed(4), len: ds.length, yin: { f0: +y.f0.toFixed(2), clarity: +y.clarity.toFixed(3) }, track: { f0: +t.f0.toFixed(2), clarity: +t.clarity.toFixed(3) } };
    },
    startMic,
    stopMic,
    setStyle: (s) => { S.style = (s === 'belting' || s === 'marktube') ? s : 'classical'; savePrefs(); updateStyleUI(); updateTrUI(); return styleKr(); },
    phrase: () => { const r = phraseReport(5); return r ? JSON.parse(JSON.stringify(r)) : null; },
    renderPhrase: () => { renderPhrase(phraseReport(5), false); return true; },
    coach: () => { const ev = evaluateVoice(); return coachLine(ev); },
    tension: () => { const ev = evaluateVoice(); return ev.tension ? JSON.parse(JSON.stringify(ev.tension)) : null; },
    tongue: () => { const ev = evaluateVoice(); return JSON.parse(JSON.stringify(ev.tongue)); },
    saveTake: (slot) => { saveTake(slot || 'A'); return S.ab[slot || 'A']; },
    abState: () => JSON.parse(JSON.stringify(S.ab)),
    saveWarmup: () => { saveWarmup(); return loadWarmLogs(); },
    warmLogs: () => loadWarmLogs(),
    trainer: {
      state: () => ({ playing: TR.playing, pattern: TR.pattern, tempo: TR.tempo, shift: TR.shift, base: trBaseMidi(), seq: trSeq(), elapsed: TR.elapsed }),
      play: () => trPlay(),
      stop: () => trStop(),
      set: (patch) => { Object.assign(TR, patch || {}); TR.seq = []; updateTrUI(); return TR; },
    },
    registerTable: async () => {
      const out = [];
      const keep = { ...S.sim };
      const vowels = (new URL(location.href)).searchParams.get('vowels') || 'aiu';
      for (const vowelKey of vowels) {
        for (const reg of ['M1', 'M2', 'F']) {
          for (const midi of [48, 55, 60, 64, 69, 74, 79]) {
            Object.assign(S.sim, { vowel: vowelKey, midi, register: reg, vib: false, nasal: false });
            const sm = synthesize(S.sim);
            const res = await analyzeBuffer(sm, 44100, null);
            const fr = res.frames.filter((f) => f.f0 > 0 && f.h1h2 != null);
            const mid = res.frames[Math.floor(res.frames.length / 2)];
            const h = fr.length ? fr.reduce((s, f) => s + f.h1h2, 0) / fr.length : null;
            out.push({
              vowel: vowelKey, reg, midi,
              f0: Math.round(res.summary.f0avg),
              h1h2: h == null ? null : +h.toFixed(1),
              bright: +(res.frames.reduce((s, f) => s + (f.bright || 0), 0) / res.frames.length).toFixed(1),
              guess: frameRegister(mid, 'file', S.sim),
            });
          }
        }
      }
      Object.assign(S.sim, keep);
      return out;
    },
    dbgPoles: (vowel, midi) => {
      const keep = { ...S.sim };
      Object.assign(S.sim, { vowel, midi, register: 'M1', vib: false, nasal: false });
      const sm = synthesize(S.sim);
      Object.assign(S.sim, keep);
      const ds = resample(resample(sm, 44100, ANALYSIS_SR), ANALYSIS_SR, 8000);
      const fW = 256, win = hamming(fW);
      const pe = new Float32Array(ds.length);
      pe[0] = ds[0];
      for (let i = 1; i < ds.length; i++) pe[i] = ds[i] - 0.97 * ds[i - 1];
      const off = 12000;
      const seg = new Float32Array(fW);
      for (let k = 0; k < fW; k++) seg[k] = pe[off + k] * win[k];
      const a = lpcCoeffs(seg, 14);
      return { truth: VOWELS[vowel].f.slice(0, 3), poles: formantPoles(a, 8000).map((p) => ({ f: Math.round(p.f), bw: Math.round(p.bw) })), cep: cepstralFormants((() => { const cw = 512, cwin = hamming(cw); const s2 = new Float32Array(cw); for (let k = 0; k < cw; k++) s2[k] = pe[off + k] * cwin[k]; return s2; })(), 8000, midiToFreq(midi)) };
    },
    dbgAll: async () => {
      const out = {};
      const keep = { ...S.sim };
      for (const key of ['a', 'e', 'i', 'o', 'u']) {
        for (const midi of [48, 60, 69]) {
          Object.assign(S.sim, { vowel: key, midi, register: 'M1', vib: true, nasal: false });
          const sm = synthesize(S.sim);
          const res = await analyzeBuffer(sm, 44100, null);
          out[key + '_' + midi] = {
            truth: VOWELS[key].f.slice(0, 3),
            got: [Math.round(res.summary.f1), Math.round(res.summary.f2), Math.round(res.summary.f3)],
            vowel: res.summary.vowel ? res.summary.vowel.key : null,
            f0: Math.round(res.summary.f0avg),
          };
        }
      }
      Object.assign(S.sim, keep);
      return out;
    },
    dbgEnv: () => {
      const s = synthesize(S.sim);
      const ds2 = resample(s, 44100, ANALYSIS_SR);
      const fW = 512, win2 = hamming(fW);
      const pe = new Float32Array(ds2.length);
      pe[0] = ds2[0];
      for (let i = 1; i < ds2.length; i++) pe[i] = ds2[i] - 0.97 * ds2[i - 1];
      const fr = []; for (let f = 150; f <= 4600; f += 25) fr.push(f);
      const out = [];
      for (const off of [16000, 44100, 70000]) {
        const seg = new Float32Array(fW);
        for (let k = 0; k < fW; k++) seg[k] = pe[off + k] * win2[k];
        const a = lpcCoeffs(seg, 12);
        const env = new Float32Array(fr.length);
        lpcEnvelope(a, fr, ANALYSIS_SR, env);
        const rr = [];
        for (let k = 0; k <= 4; k++) { let s2 = 0; for (let i = k; i < seg.length; i++) s2 += seg[i] * seg[i - k]; rr.push(+(s2 / (seg[0] * seg[0] * seg.length + 1e-12)).toFixed(3)); }
        out.push({ off, a: Array.from(a).map((v) => +v.toFixed(3)), pe: pickFormants(env, fr), r: rr, rms: +Math.sqrt(seg.reduce((s2, v) => s2 + v * v, 0) / seg.length).toFixed(4), env: Array.from(env).map((v) => Math.round(v)) });
      }
      return out;
    },
  };
  await regenerate({ play: false });
  window.__VTL.ready = true;
}

boot().catch((err) => {
  console.error(err);
  const el = $('sourceLabel');
  if (el) el.textContent = '초기화 오류';
});
})();
