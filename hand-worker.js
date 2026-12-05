/* 손 인식 전용 Web Worker (v6.2.0)
   ────────────────────────────────────────────────────────────────
   MediaPipe HandLandmarker(WebAssembly + WASM SIMD / WebGL delegate)를
   메인 스레드 밖에서 초기화·추론한다. 메인 스레드는 영상 한 장을
   ImageBitmap 으로 떠서 넘기고, 결과 좌표(21점)만 돌려받는다.
   손 제스처는 사용자가 켤 때만(기본 OFF) 2~3프레임 간격으로 돌아 CPU를
   거의 쓰지 않는다. 로드 실패·오프라인이어도 얼굴·음성 기능은 그대로다.

   메시지
     in  { type:'init', module, wasm, model, skipGpu, gpuMs }
     in  { type:'frame', bitmap, ts, w, h }
     in  { type:'close' }
     out { type:'ready', delegate, ms, gpuError }
     out { type:'result', ts, n, took, handed, lm:Float32Array([x,y,z,...]) }
     out { type:'fail', stage, name, message }
*/
'use strict';

/* MediaPipe WASM이 INFO 로그를 console.error로 내보내는 것을 걸러 낸다 */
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
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
}

async function init(m) {
  const t0 = (self.performance || Date).now();
  let gpuError = '';
  if (!m.skipGpu) {
    try {
      visionMod = visionMod || await withTimeout(import(m.module), 20000, 'module');
      const files = await withTimeout(visionMod.FilesetResolver.forVisionTasks(m.wasm), 15000, 'wasm');
      landmarker = await withTimeout(
        Promise.resolve().then(() => visionMod.HandLandmarker.createFromOptions(files, opts(m, 'GPU'))),
        m.gpuMs || 3000, 'gpu');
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
      visionMod.HandLandmarker.createFromOptions(files, opts(m, 'CPU')), 40000, 'cpu');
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
  let res = null;
  let err = null;
  try {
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
  let handed = '';
  try {
    const h = res.handedness && res.handedness[0] && res.handedness[0][0];
    if (h) handed = h.categoryName || h.displayName || '';
  } catch (e) { /* ignore */ }
  const out = new Float32Array(lms.length * 3);
  for (let i = 0; i < lms.length; i++) {
    out[i * 3] = lms[i].x;
    out[i * 3 + 1] = lms[i].y;
    out[i * 3 + 2] = lms[i].z || 0;
  }
  send({ type: 'result', ts: m.ts, n: lms.length, took: Math.round((self.performance || Date).now() - t0), delegated: delegate, handed, lm: out }, [out.buffer]);
}

self.onmessage = (ev) => {
  const m = (ev && ev.data) || {};
  if (m.type === 'init') {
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
