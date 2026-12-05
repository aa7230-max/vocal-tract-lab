/* 전신(포즈) 인식 전용 Web Worker (v7.0.0)
   ────────────────────────────────────────────────────────────────
   MediaPipe PoseLandmarker(WebAssembly + WASM SIMD / WebGL delegate)를
   메인 스레드 밖에서 초기화·추론한다. cam-worker.js(얼굴)와 같은 방식 —
   클래식 Worker + 동적 import(), Android WebView 는 CPU 로 직행.
   메인 스레드는 영상 한 장을 ImageBitmap 으로 떠서 넘기고,
   결과 좌표(33개 관절 + 가시성)만 돌려받는다.

   메시지
     in  { type:'init', module, wasm, model, skipGpu, gpuMs, slowMs }
     in  { type:'frame', bitmap, ts, w, h }
     in  { type:'close' }
     out { type:'ready', delegate, ms, gpuError }
     out { type:'result', ts, n, took, lm:Float32Array([x,y,z,...]), vis:Float32Array(n) }
     out { type:'fail', stage, name, message }
*/
'use strict';

/* MediaPipe WASM이 INFO 로그를 console.error로 내보내 브라우저 콘솔에 빨간 줄로 남는다.
   앱 오류가 아니므로 정보성 줄만 걸러 낸다. */
const __origErr = console.error.bind(console);
console.error = function () {
  try {
    const msg = Array.prototype.map.call(arguments, (x) => String(x)).join(' ');
    if (/^INFO:\s|XNNPACK delegate|TensorFlow Lite/i.test(msg) && !/error|fail/i.test(msg.replace(/INFO:[^]*/, ''))) return;
  } catch (e) { /* ignore */ }
  __origErr.apply(null, arguments);
};

let landmarker = null;
let visionMod = null;
let delegate = 'CPU';
let lastTs = 0;
let slowMs = 0;

function send(msg, transfer) {
  try { self.postMessage(msg, transfer || []); } catch (e) { /* ignore */ }
}

function withTimeout(promise, ms, tag) {
  let timer = 0;
  return Promise.race([
    Promise.resolve(promise).then((v) => { clearTimeout(timer); return v; }),
    new Promise((_, rej) => {
      timer = setTimeout(() => {
        const e = new Error('__timeout_' + tag);
        e.name = 'TimeoutError';
        rej(e);
      }, Math.max(200, ms | 0));
    }),
  ]);
}

function opts(m, d) {
  return {
    baseOptions: { modelAssetPath: m.model, delegate: d },
    runningMode: 'VIDEO',
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputSegmentationMasks: false,
  };
}

async function init(m) {
  const t0 = (self.performance || Date).now();
  let gpuError = '';

  /* 안드로이드 WebView 는 GPU delegate 생성이 WebGL 합성기와 교착되어
     끝나지 않거나 프로세스를 죽인다. 그래서 WebView 에서는 GPU 를 아예 건너뛴다. */
  if (!m.skipGpu) {
    try {
      visionMod = visionMod || await withTimeout(import(m.module), 20000, 'module');
      const files = await withTimeout(visionMod.FilesetResolver.forVisionTasks(m.wasm), 15000, 'wasm');
      landmarker = await withTimeout(
        Promise.resolve().then(() => visionMod.PoseLandmarker.createFromOptions(files, opts(m, 'GPU'))),
        m.gpuMs || 3500, 'gpu');
      delegate = 'GPU';
    } catch (e) {
      gpuError = ((e && e.name) || 'Error') + ': ' + String((e && e.message) || e).slice(0, 120);
      try { if (landmarker) landmarker.close(); } catch (err) { /* ignore */ }
      landmarker = null;
    }
  }

  if (!landmarker) {
    visionMod = visionMod || await withTimeout(import(m.module), 20000, 'module');
    const files = await withTimeout(visionMod.FilesetResolver.forVisionTasks(m.wasm), 15000, 'wasm');
    landmarker = await withTimeout(
      visionMod.PoseLandmarker.createFromOptions(files, opts(m, 'CPU')), 45000, 'cpu');
    delegate = 'CPU';
  }

  send({ type: 'ready', delegate, gpuError, ms: Math.round((self.performance || Date).now() - t0) });
}

function closeBitmap(b) {
  try { if (b && typeof b.close === 'function') b.close(); } catch (e) { /* ignore */ }
}

async function frame(m) {
  const bmp = m.bitmap;
  if (!landmarker) {
    closeBitmap(bmp);
    send({ type: 'result', ts: m.ts, n: 0, took: 0 });
    return;
  }
  const t0 = (self.performance || Date).now();
  if (slowMs > 0) { while ((self.performance || Date).now() - t0 < slowMs) { /* 시험용 지연 */ } }
  let res = null;
  let err = null;
  try {
    /* MediaPipe VIDEO 모드는 타임스탬프가 커져야 한다 */
    const ts = Math.max(Math.round(m.ts || 0), lastTs + 1);
    lastTs = ts;
    res = landmarker.detectForVideo(bmp, ts);
  } catch (e) {
    err = ((e && e.name) || 'Error') + ': ' + String((e && e.message) || e).slice(0, 120);
  }
  closeBitmap(bmp);
  if (err) {
    send({ type: 'fail', stage: 'detect', name: 'DetectError', message: err });
    return;
  }
  const lms = res && res.landmarks && res.landmarks[0];
  if (!lms || !lms.length) {
    send({ type: 'result', ts: m.ts, n: 0, took: Math.round((self.performance || Date).now() - t0) });
    return;
  }
  const n = lms.length;
  const pos = new Float32Array(n * 3);
  const vis = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = lms[i] || {};
    pos[i * 3] = +p.x || 0;
    pos[i * 3 + 1] = +p.y || 0;
    pos[i * 3 + 2] = +p.z || 0;
    vis[i] = p.visibility == null ? 1 : +p.visibility;
  }
  send({
    type: 'result', ts: m.ts, n, took: Math.round((self.performance || Date).now() - t0),
    delegate, lm: pos, vis,
  }, [pos.buffer, vis.buffer]);
}

self.onmessage = (ev) => {
  const m = (ev && ev.data) || {};
  if (m.type === 'init') {
    slowMs = Math.max(0, Math.min(2000, m.slowMs | 0));
    init(m).catch((e) => {
      send({ type: 'fail', stage: 'init', name: (e && e.name) || 'Error', message: String((e && e.message) || e).slice(0, 200) });
    });
  } else if (m.type === 'frame') {
    frame(m).catch((e) => {
      closeBitmap(m.bitmap);
      send({ type: 'fail', stage: 'frame', name: (e && e.name) || 'Error', message: String((e && e.message) || e).slice(0, 200) });
    });
  } else if (m.type === 'close') {
    try { if (landmarker) landmarker.close(); } catch (e) { /* ignore */ }
    landmarker = null;
    self.close();
  }
};
