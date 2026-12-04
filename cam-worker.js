/* 얼굴 인식 전용 Web Worker (v5.0.0)
   ────────────────────────────────────────────────────────────────
   MediaPipe FaceLandmarker(WebAssembly + WASM SIMD / WebGL delegate)를
   메인 스레드 밖에서 초기화·추론한다. 메인 스레드는 영상 한 장을
   ImageBitmap 으로 떠서 넘기고, 결과 좌표(478점)만 돌려받는다.
   그래서 모델을 만드는 동안에도, 추론하는 동안에도 버튼·스크롤·오디오
   분석이 1ms 도 멈추지 않는다.

   메시지
     in  { type:'init', module, wasm, model, skipGpu, gpuMs }
     in  { type:'frame', bitmap, ts, w, h }
     in  { type:'close' }
     out { type:'ready', delegate, ms, gpuError }
     out { type:'result', ts, n, took, lm:Float32Array([x,y,z,...]) }
     out { type:'fail', stage, name, message }   ← 치명적 실패(메인 스레드 폴백)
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
let bitmapsOpen = 0;
let lastTs = 0;
let slowMs = 0;   /* 시험 전용: 추론처럼 Worker 안을 잠깐 잡아 둔다 */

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
    numFaces: 1,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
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
        Promise.resolve().then(() => visionMod.FaceLandmarker.createFromOptions(files, opts(m, 'GPU'))),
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
      visionMod.FaceLandmarker.createFromOptions(files, opts(m, 'CPU')), 40000, 'cpu');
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
  if (slowMs > 0) { while ((self.performance || Date).now() - t0 < slowMs) { /* Worker 안에서만 바쁨 */ } }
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
  const lms = res && res.faceLandmarks && res.faceLandmarks[0];
  if (!lms || !lms.length) {
    send({ type: 'result', ts: m.ts, n: 0, took: Math.round((self.performance || Date).now() - t0) });
    return;
  }
  /* v5 — 자세(롤·요·피치) 힌트. 앱은 이 값으로 프레임을 일찍 거르고
     머리가 움직이는 동안 스무딩을 더 세게 한다. */
  let pose = null;
  const EA = lms[33], EB = lms[263], EF = lms[10], EC = lms[152];
  if (EA && EB && EF && EC) {
    const ar = (m.w > 0 && m.h > 0) ? m.h / m.w : 1;
    const dx = EB.x - EA.x, dy = (EB.y - EA.y) * ar, dz = EB.z - EA.z;
    const roll = Math.atan2(dy, dx) * 180 / Math.PI;
    const yaw = Math.atan2(dz, dx) * 180 / Math.PI;
    const pitch = Math.atan2(EF.z - EC.z, (EC.y - EF.y) * ar) * 180 / Math.PI;
    if (isFinite(roll) && isFinite(yaw) && isFinite(pitch)) {
      pose = { roll: +roll.toFixed(1), yaw: +yaw.toFixed(1), pitch: +pitch.toFixed(1) };
    }
  }
  const out = new Float32Array(lms.length * 3);
  for (let i = 0; i < lms.length; i++) {
    out[i * 3] = lms[i].x;
    out[i * 3 + 1] = lms[i].y;
    out[i * 3 + 2] = lms[i].z || 0;
  }
  send({ type: 'result', ts: m.ts, n: lms.length, took: Math.round((self.performance || Date).now() - t0), delegate, pose, lm: out }, [out.buffer]);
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
