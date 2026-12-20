/* ================================================================
   Vivic 视频通话 · video.js
   纯原生 ESM，零外部依赖。
   功能：微信视频通话 2×3 界面 + 右上角唯一设置入口
         + 双向实时摄像头画面与 tagged-v1 (0x01) 上行视觉
         + 分块映射音频播放头 + 硬件延迟扣除 + 手动音画微调
         + 锚点闭合表情短片 + AVF1 实时口型帧 + 本地录屏（三种模式）
   ================================================================ */

const $ = (id) => document.getElementById(id);
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const ASSETS_BASE = '/avatar-assets';
const DEFAULT_CHAR = 'gta2_yujie';
const IDLE_DELAY_MS = 6000;
const CROSSFADE_MS = 160;
const REC_MAX_MS = 15 * 60 * 1000;
const OUT_RATE = 48000;
const CAM_UPLOAD_INTERVAL_MS = 1000;
const CAM_MAX_LONG_SIDE = 512;
const CAM_JPEG_QUALITY = 0.75;
const WS_BACKPRESSURE_BYTES = 65536;

const CLIP_KEYS = [
  'listen_focus', 'idle_daydream', 'think_glance', 'expr_nod', 'expr_smile',
  'expr_laugh', 'expr_surprise', 'expr_eyeroll', 'expr_note_down',
];
const EXPR_MAP = {
  nod: 'expr_nod', smile: 'expr_smile', laugh: 'expr_laugh', surprise: 'expr_surprise',
  eye_roll: 'expr_eyeroll', eyeroll: 'expr_eyeroll',
  think: 'think_glance', note_down: 'expr_note_down',
};
const STATE_MAP = { think_glance: 'think_glance', note_down: 'expr_note_down' };
const DEFAULT_VOICE = 'multi_female_shuangkuaisisi_v3_uranus_bigtts';
const DEFAULT_VOICE_LABEL = '5号 思思';

function getBoundVoice() {
  return avatar.manifest?.voice || DEFAULT_VOICE;
}
function getBoundVoiceLabel() {
  return avatar.manifest?.voiceLabel || DEFAULT_VOICE_LABEL;
}

/* ================= 通用工具 ================= */
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smoothstep = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const fmtClock = (ms) => {
  const s = Math.floor(ms / 1000);
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
};
let toastTimer = 0;
function toast(text) {
  const el = $('toast');
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2600);
}
function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
const assetUrl = (charId, file) => (file && (file.startsWith('/') || /^https?:\/\//.test(file))) ? file : `${ASSETS_BASE}/${charId}/${file}`;

/* ================= 音画同步状态（分块映射播放头 + 硬件输出延迟 + 手动微调） ================= */
const avSync = {
  offsetMs: Number(localStorage.vv_av_offset || 0) || 0,
  exprQueue: [],        // { runId, seq, key, audioMs }
};

/**
 * 根据已调度的 PCM 块时间表计算此刻用户耳朵实际听到的音频毫秒位置。
 * 遇到音频断供空隙时停在上一块结尾，绝不随系统时钟漂移领先。
 */
function getAudiblePlayheadMs(runId) {
  const p = call.player;
  if (!audio.ctx || !p || (runId && p.run !== runId) || !p.timeline.length) return null;
  const hwLatency = (Number(audio.ctx.outputLatency) || 0) + (Number(audio.ctx.baseLatency) || 0);
  const audibleSec = audio.ctx.currentTime - hwLatency + (avSync.offsetMs / 1000);
  const tl = p.timeline;
  if (audibleSec < tl[0].at) return null;
  let lastEnd = 0;
  for (let i = 0; i < tl.length; i++) {
    const seg = tl[i];
    if (audibleSec < seg.at) return lastEnd; // 音频空隙期间定住播放头
    const segEndSec = seg.at + seg.dur;
    if (audibleSec <= segEndSec) {
      return seg.audioStartMs + (audibleSec - seg.at) * 1000;
    }
    lastEnd = seg.audioEndMs;
  }
  return lastEnd;
}

function flushExprQueue(runId, keptSeq = -1) {
  if (!runId) { avSync.exprQueue = []; return; }
  avSync.exprQueue = avSync.exprQueue.filter((item) => item.runId !== runId || (keptSeq >= 0 && item.seq <= keptSeq));
}

function drainExprQueue() {
  if (!avSync.exprQueue.length) return;
  const liveRunId = call.player?.run;
  const playhead = liveRunId ? getAudiblePlayheadMs(liveRunId) : null;
  const remain = [];
  for (const item of avSync.exprQueue) {
    if (liveRunId && item.runId === liveRunId) {
      if (playhead == null || playhead < item.audioMs) { remain.push(item); continue; }
      /* 真实 FlashHead 口型帧在播时不插播闭嘴表情短片，避免口型脱节 */
      if (!renderer.hasLiveFrames(liveRunId)) playExpr(item.key);
    } else if (!liveRunId) {
      playExpr(item.key);
    }
  }
  avSync.exprQueue = remain;
}

/* ================= 画布渲染引擎 ================= */
const renderer = (() => {
  const canvas = $('stage');
  const g = canvas.getContext('2d');
  const snap = document.createElement('canvas');
  snap.width = canvas.width; snap.height = canvas.height;
  const snapCtx = snap.getContext('2d');

  let current = null;
  let fade = null;
  let liveRun = null; // { id, frames: [{ms, bmp}], suppressUntil }
  let rafOn = false;

  function drawCover(src) {
    if (!src) return;
    const cw = canvas.width, ch = canvas.height;
    const sw = src.videoWidth || src.width || cw;
    const sh = src.videoHeight || src.height || ch;
    const scale = Math.max(cw / sw, ch / sh);
    const dw = sw * scale, dh = sh * scale;
    g.drawImage(src, (cw - dw) / 2, (ch - dh) / 2, dw, dh);
  }

  function frame() {
    rafOn = true;
    drainExprQueue();
    const liveBmp = liveRun ? pickLiveFrame() : null;
    if (liveBmp) {
      /* 真实口型帧已就绪：优先渲染，不被 listen_focus 过渡淡入遮挡 */
      fade = null;
      drawCover(liveBmp);
    } else if (fade) {
      const t = smoothstep((performance.now() - fade.start) / fade.dur);
      g.globalAlpha = 1; drawCover(fade.from);
      g.globalAlpha = t; drawCover(fade.to);
      g.globalAlpha = 1;
      if (t >= 1) { current = fade.to; fade = null; }
    } else if (current) {
      drawCover(current);
    }
    requestAnimationFrame(frame);
  }

  function crossfade(target) {
    if (!target || target === current) return;
    if (REDUCED || !current) { current = target; fade = null; return; }
    snapCtx.clearRect(0, 0, snap.width, snap.height);
    snapCtx.drawImage(canvas, 0, 0);
    fade = { from: snap, to: target, start: performance.now(), dur: CROSSFADE_MS };
  }

  function pushFrame(runId, ptsMs, bmp) {
    if (!liveRun || liveRun.id !== runId) {
      liveRun = { id: runId, frames: [], suppressUntil: 0 };
    }
    const frames = liveRun.frames;
    frames.push({ ms: ptsMs, bmp });
    if (frames.length > 1 && ptsMs < frames[frames.length - 2].ms) frames.sort((a, b) => a.ms - b.ms);
    while (frames.length > 240) {
      const dropped = frames.shift();
      dropped?.bmp?.close?.();
    }
  }

  function pickLiveFrame() {
    if (!liveRun || !liveRun.frames.length) return null;
    if (performance.now() < liveRun.suppressUntil) return null;
    const playheadMs = getAudiblePlayheadMs(liveRun.id);
    if (playheadMs == null) return null;
    const frames = liveRun.frames;
    let chosen = null;
    for (let i = 0; i < frames.length; i++) {
      if (frames[i].ms <= playheadMs) chosen = frames[i]; else break;
    }
    if (chosen && frames.length > 60) {
      const idx = frames.indexOf(chosen);
      if (idx > 30) {
        const old = frames.splice(0, idx - 30);
        old.forEach((f) => f.bmp?.close?.());
      }
    }
    return chosen ? chosen.bmp : null;
  }

  function enterLive(runId) {
    if (liveRun?.id === runId) return;
    exitLive();
    liveRun = { id: runId, frames: [], suppressUntil: 0 };
  }
  function suppressLive(untilMs) { if (liveRun) liveRun.suppressUntil = untilMs; }
  function exitLive(runId) {
    if (runId && liveRun?.id !== runId) return;
    const old = liveRun; liveRun = null;
    if (old) old.frames.forEach((f) => f.bmp?.close?.());
  }
  function isLive(runId) { return !!liveRun && (!runId || liveRun.id === runId); }
  function hasLiveFrames(runId) { return !!liveRun && (!runId || liveRun.id === runId) && liveRun.frames.length > 0; }

  function start() { if (!rafOn) requestAnimationFrame(frame); }
  return { start, crossfade, pushFrame, enterLive, suppressLive, exitLive, isLive, hasLiveFrames, get live() { return liveRun; } };
})();

/* ================= 角色清单与短片预加载 ================= */
const avatar = {
  chars: [], currentId: null, manifest: null, clips: new Map(), poster: null, pool: null,
};

function createVideoPool() {
  if (avatar.pool) return;
  const pool = document.createElement('div');
  pool.setAttribute('aria-hidden', 'true');
  pool.style.cssText = 'position:fixed;left:-2px;top:-2px;width:1px;height:1px;opacity:0;pointer-events:none;overflow:hidden;';
  document.body.appendChild(pool);
  avatar.pool = pool;
}
async function safePlay(video) {
  try { await video.play(); } catch { video.addEventListener('pointerdown', () => video.play().catch(() => {}), { once: true }); }
}
async function fetchJson(url) {
  const res = await fetch(url, { headers: { Accept: 'application/json' } });
  if (!res.ok) throw new Error(`HTTP ${res.status} ${url}`);
  return res.json();
}
async function loadCharacterList() {
  try {
    const data = await fetchJson(`${ASSETS_BASE}/characters.json`);
    const list = Array.isArray(data) ? data : (data.characters || data.items || []);
    const chars = list.map((c) => (typeof c === 'string' ? { id: c } : c)).filter((c) => c && c.id);
    if (chars.length) { avatar.chars = chars; return; }
    throw new Error('characters.json 为空');
  } catch {
    const manifest = await fetchJson(assetUrl(DEFAULT_CHAR, 'manifest.json'));
    avatar.chars = [{ id: manifest.id || DEFAULT_CHAR, name: manifest.name, voice: manifest.voice, voiceLabel: manifest.voiceLabel }];
  }
}
async function loadCharacter(id) {
  const manifest = await fetchJson(assetUrl(id, 'manifest.json'));
  stopAllClips();
  avatar.clips.forEach((c) => c.video.remove());
  avatar.clips.clear();
  avatar.manifest = manifest;
  avatar.currentId = manifest.id || id;

  const poster = new Image();
  poster.src = assetUrl(avatar.currentId, manifest.poster || 'poster.jpg');
  await poster.decode().catch(() => {});
  avatar.poster = poster;

  const entries = Object.entries(manifest.clips || {});
  await Promise.all(entries.map(([key, spec]) => preloadClip(key, spec)));
  renderCharList();
  renderBoundVoiceHint();
}
function preloadClip(key, spec) {
  return new Promise((resolve) => {
    const video = document.createElement('video');
    video.src = assetUrl(avatar.currentId, spec.file || `${key}.mp4`);
    video.muted = true; video.loop = !!spec.loop; video.playsInline = true;
    video.preload = 'auto'; video.crossOrigin = 'anonymous';
    avatar.pool.appendChild(video);
    const clip = { key, video, loop: !!spec.loop, duration: spec.duration || 0, label: spec.label || key };
    avatar.clips.set(key, clip);
    let done = false;
    const finish = () => { if (!done) { done = true; resolve(); } };
    video.addEventListener('canplaythrough', finish, { once: true });
    video.addEventListener('error', finish, { once: true });
    setTimeout(finish, 8000);
  });
}
function stopAllClips() {
  avatar.clips.forEach((c) => { c.video.pause(); c.video.currentTime = 0; });
}

/* ================= 视线礼仪状态机 ================= */
const fsm = {
  clip: null, userSpeaking: false, aiSpeaking: false, pendingExpr: false, idleAt: 0, idleTimer: 0,
};
function playClip(key, { oneShot = false, force = false } = {}) {
  const clip = avatar.clips.get(key);
  if (!clip) return;
  if (!force && fsm.clip === key && !clip.video.paused) return;
  stopAllClips();
  fsm.clip = key;
  clip.video.currentTime = 0;
  renderer.crossfade(clip.video);
  void safePlay(clip.video);
  fsm.pendingExpr = oneShot;
  if (oneShot) {
    clip.video.onended = () => {
      clip.video.onended = null;
      fsm.pendingExpr = false;
      if (fsm.userSpeaking || !renderer.hasLiveFrames()) playClip('listen_focus');
    };
  } else {
    clip.video.onended = null;
  }
  markIdleMoment();
}
function playExpr(key) {
  if (!avatar.clips.has(key)) return;
  if (renderer.hasLiveFrames()) return; // 实时口型帧在播时不切闭嘴表情短片
  playClip(key, { oneShot: true, force: true });
}
function markIdleMoment() { fsm.idleAt = performance.now(); }
function forceListenFocus(reason) {
  if (reason === 'user') fsm.userSpeaking = true;
  markIdleMoment();
  if (!renderer.hasLiveFrames() && fsm.clip !== 'listen_focus') playClip('listen_focus');
}
function releaseUser() { fsm.userSpeaking = false; markIdleMoment(); }

function startIdleWatcher() {
  clearInterval(fsm.idleTimer);
  fsm.idleTimer = setInterval(() => {
    if (renderer.isLive() || fsm.userSpeaking || fsm.aiSpeaking || fsm.pendingExpr) return;
    if (fsm.clip === 'idle_daydream') return;
    if (performance.now() - fsm.idleAt >= IDLE_DELAY_MS) playClip('idle_daydream');
  }, 500);
}

/* ================= WebAudio：干湿声 + 独立扬声器静音门 + 录音总线 ================= */
const audio = {
  ctx: null, ctxOwned: false, micStream: null, micNode: null, micSource: null,
  outGain: null, speakerGain: null, wetGain: null, bedGain: null, convolver: null,
  mediaDest: null, roomOn: false, speakerOn: true,
};

function makeImpulse(ctx, seconds = 0.09) {
  const rate = ctx.sampleRate;
  const len = Math.floor(rate * seconds);
  const ir = ctx.createBuffer(2, len, rate);
  for (let ch = 0; ch < 2; ch++) {
    const data = ir.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      const t = i / len;
      data[i] = (Math.random() * 2 - 1) * Math.pow(1 - t, 2.6) * (ch ? 0.92 : 1);
    }
  }
  return ir;
}

function buildAudioGraph(ctx) {
  const outGain = ctx.createGain();
  const speakerGain = ctx.createGain();
  speakerGain.gain.value = audio.speakerOn ? 1 : 0;

  const convolver = ctx.createConvolver();
  convolver.buffer = makeImpulse(ctx);
  const wetGain = ctx.createGain(); wetGain.gain.value = 0;
  const lowpass = ctx.createBiquadFilter();
  lowpass.type = 'lowpass'; lowpass.frequency.value = 1200; lowpass.Q.value = 0.4;
  const bedGain = ctx.createGain(); bedGain.gain.value = 0;

  /* 干声 + 混响 + 低频底噪全部先汇入 speakerGain 再进 destination，静音输出绝不中断 AudioContext 与录像 */
  outGain.connect(speakerGain);
  outGain.connect(convolver); convolver.connect(wetGain); wetGain.connect(speakerGain);
  outGain.connect(lowpass); lowpass.connect(bedGain); bedGain.connect(speakerGain);
  speakerGain.connect(ctx.destination);

  const mediaDest = ctx.createMediaStreamDestination();
  outGain.connect(mediaDest);

  audio.outGain = outGain; audio.speakerGain = speakerGain;
  audio.convolver = convolver; audio.wetGain = wetGain;
  audio.bedGain = bedGain; audio.mediaDest = mediaDest;
}
function setRoom(on) {
  audio.roomOn = on;
  if (!audio.ctx || !audio.wetGain) return;
  const t = audio.ctx.currentTime;
  audio.wetGain.gain.setTargetAtTime(on ? 0.16 : 0, t, 0.05);
  audio.bedGain.gain.setTargetAtTime(on ? 0.0025 : 0, t, 0.05);
}
function setSpeaker(on) {
  audio.speakerOn = on;
  if (audio.ctx && audio.speakerGain) {
    audio.speakerGain.gain.setTargetAtTime(on ? 1 : 0, audio.ctx.currentTime, 0.02);
  }
  syncControlUI();
}

/* ---- 麦克风采集 worklet（16k PCM16；tagged-v1 启用后统一前置 0x00） ---- */
const workletSrc = `
class Mic extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Int16Array(320); this.n = 0; this.acc = 0; this.sum = 0; this.cnt = 0; this.prev = 0; this.ratio = sampleRate / 16000; }
  process(inputs) {
    const ch = inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.sum += ch[i]; this.cnt += 1; this.acc += 1;
      if (this.acc >= this.ratio) {
        this.acc -= this.ratio;
        const avg = this.sum / this.cnt;
        const lp = 0.25 * this.prev + 0.75 * avg;
        this.prev = avg; this.sum = 0; this.cnt = 0;
        const s = Math.max(-1, Math.min(1, lp));
        this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.n === 320) { this.port.postMessage(this.buf.buffer.slice(0)); this.n = 0; }
      }
    }
    return true;
  }
}
registerProcessor('mic', Mic);`;

function packTagged(tag, payload) {
  const src = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const out = new Uint8Array(1 + src.byteLength);
  out[0] = tag;
  out.set(src, 1);
  return out;
}

async function attachMicStream(stream) {
  const moduleUrl = URL.createObjectURL(new Blob([workletSrc], { type: 'application/javascript' }));
  try {
    if (!audio.workletLoaded) {
      await audio.ctx.audioWorklet.addModule(moduleUrl);
      audio.workletLoaded = true;
    }
    const audioOnly = new MediaStream(stream.getAudioTracks());
    const src = audio.ctx.createMediaStreamSource(audioOnly);
    const mic = new AudioWorkletNode(audio.ctx, 'mic');
    src.connect(mic);
    const silencePcm = new Uint8Array(640);
    mic.port.onmessage = (e) => {
      if (ws?.readyState !== 1 || !call.ready) return;
      const pcm = call.muted ? silencePcm : new Uint8Array(e.data);
      ws.send(call.tagged ? packTagged(0x00, pcm) : pcm);
    };
    audio.micStream = audioOnly; audio.micNode = mic; audio.micSource = src;
    const track = audioOnly.getAudioTracks()[0];
    if (track) {
      track.onended = () => {
        if (ws && call.ready) void healMicrophone();
      };
    }
    if ($('optRecMic').checked && audio.mediaDest) src.connect(audio.mediaDest);
  } finally {
    URL.revokeObjectURL(moduleUrl);
  }
}

async function healMicrophone() {
  try {
    const s = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    if (!ws || !audio.ctx) { s.getTracks().forEach((t) => t.stop()); return; }
    audio.micNode?.disconnect();
    audio.micStream?.getTracks().forEach((t) => t.stop());
    await attachMicStream(s);
  } catch { /* 静默保留当前状态 */ }
}

/* ================= 双向摄像头小窗 + tagged-v1 (0x01) 实时视觉上行 ================= */
const cam = {
  stream: null,
  enabled: true,            // 期望状态：通话默认开启摄像头（像微信视频通话一样）
  facing: 'user',           // 'user' | 'environment'
  uploadAllowed: false,     // 默认关闭；手动开启后每秒发 1 帧到服务器内存供 AI 按需查看（不存盘）
  uploadTimer: 0,
  visionEnabledSent: false,
  visionRejected: false,
  canvas: document.createElement('canvas'),
};

function updatePipMirror() {
  $('pipVideo').classList.toggle('mirror', cam.facing === 'user');
}

function attachCameraTrack(videoTracks) {
  stopCameraTracksOnly();
  if (!videoTracks.length) return false;
  cam.stream = new MediaStream(videoTracks);
  $('pipVideo').srcObject = cam.stream;
  updatePipMirror();
  $('pip').hidden = false;
  return true;
}

function stopCameraTracksOnly() {
  cam.stream?.getTracks().forEach((t) => t.stop());
  cam.stream = null;
  $('pipVideo').srcObject = null;
}

function stopCameraUploadLoop() {
  clearInterval(cam.uploadTimer);
  cam.uploadTimer = 0;
}

function syncVisionState() {
  if (!ws || ws.readyState !== 1 || !call.tagged || cam.visionRejected) return;
  const shouldUpload = Boolean(cam.enabled && cam.stream && cam.uploadAllowed);
  if (shouldUpload && !cam.visionEnabledSent) {
    send({ action: 'video.state', source: 'camera', enabled: true });
    send({ action: 'video.stream_focus', source: 'camera' });
    cam.visionEnabledSent = true;
    startCameraUploadLoop();
  } else if (!shouldUpload && cam.visionEnabledSent) {
    stopCameraUploadLoop();
    send({ action: 'video.state', source: 'camera', enabled: false });
    cam.visionEnabledSent = false;
  }
}

function startCameraUploadLoop() {
  stopCameraUploadLoop();
  const captureAndSend = () => {
    if (!ws || ws.readyState !== 1 || !call.tagged || !cam.visionEnabledSent) return;
    if (document.hidden || ws.bufferedAmount > WS_BACKPRESSURE_BYTES) return;
    const v = $('pipVideo');
    if (!v || v.readyState < 2 || !v.videoWidth || !v.videoHeight) return;
    const scale = Math.min(1, CAM_MAX_LONG_SIDE / Math.max(v.videoWidth, v.videoHeight));
    const w = Math.max(2, Math.round(v.videoWidth * scale));
    const h = Math.max(2, Math.round(v.videoHeight * scale));
    if (cam.canvas.width !== w || cam.canvas.height !== h) {
      cam.canvas.width = w; cam.canvas.height = h;
    }
    const ctx = cam.canvas.getContext('2d');
    /* 上传原始未镜像画面，确保镜头里的文字和物体方向对视觉模型正确 */
    ctx.drawImage(v, 0, 0, w, h);
    cam.canvas.toBlob(async (blob) => {
      if (!blob || !ws || ws.readyState !== 1 || !call.tagged || !cam.visionEnabledSent) return;
      if (ws.bufferedAmount > WS_BACKPRESSURE_BYTES) return;
      const buf = await blob.arrayBuffer();
      ws.send(packTagged(0x01, buf));
    }, 'image/jpeg', CAM_JPEG_QUALITY);
  };
  /* 首帧立即送出，之后每秒 1 帧 */
  setTimeout(captureAndSend, 220);
  cam.uploadTimer = setInterval(captureAndSend, CAM_UPLOAD_INTERVAL_MS);
}

async function setCamera(on, { silent = false } = {}) {
  cam.enabled = on;
  if (on) {
    if (!navigator.mediaDevices?.getUserMedia) {
      cam.enabled = false;
      if (!silent) toast('当前环境不支持摄像头');
      syncControlUI();
      return false;
    }
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: cam.facing }, width: { ideal: 720 }, height: { ideal: 1280 } },
        audio: false,
      });
      attachCameraTrack(s.getVideoTracks());
      syncVisionState();
      syncControlUI();
      return true;
    } catch (err) {
      cam.enabled = false;
      $('pip').hidden = true;
      $('callShell').classList.remove('swapped');
      if (!silent) toast(err.name === 'NotAllowedError' ? '摄像头未授权，已切为纯对方画面' : '摄像头开启失败');
      syncControlUI();
      return false;
    }
  } else {
    stopCameraUploadLoop();
    stopCameraTracksOnly();
    $('pip').hidden = true;
    $('callShell').classList.remove('swapped');
    syncVisionState();
    syncControlUI();
    return false;
  }
}

async function flipCamera() {
  cam.facing = cam.facing === 'user' ? 'environment' : 'user';
  if (!cam.enabled || !cam.stream) {
    updatePipMirror();
    toast(cam.facing === 'user' ? '已切到前置镜头' : '已切到后置镜头');
    return;
  }
  stopCameraTracksOnly();
  try {
    const s = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: cam.facing }, width: { ideal: 720 }, height: { ideal: 1280 } },
      audio: false,
    });
    attachCameraTrack(s.getVideoTracks());
    toast(cam.facing === 'user' ? '已切到前置镜头' : '已切到后置镜头');
  } catch {
    /* 设备只有单个摄像头时优雅回退 */
    cam.facing = cam.facing === 'user' ? 'environment' : 'user';
    await setCamera(true, { silent: true });
    toast('当前设备只有一个可用摄像头');
  }
}

/* ================= 字幕（单一状态源） ================= */
let subTimer = 0;
let subsVisible = true;
function setSubsVisible(on) {
  subsVisible = on;
  document.body.classList.toggle('nosubs', !on);
  $('optSubs').checked = on;
  $('moreSubsLabel').textContent = on ? '隐藏字幕' : '显示字幕';
  localStorage.vv_subs = on ? '1' : '0';
}
function setSub(text, hold = 9000) {
  const el = $('subLine');
  el.textContent = text || '';
  el.classList.toggle('show', !!text);
  clearTimeout(subTimer);
  if (text) subTimer = setTimeout(() => el.classList.remove('show'), hold);
}

/* ================= 底部按钮状态同步 ================= */
function syncControlUI() {
  const micOn = !call.muted;
  $('btnMic').classList.toggle('active', micOn);
  $('btnMic').setAttribute('aria-pressed', String(micOn));
  $('btnMic').setAttribute('aria-label', micOn ? '麦克风已开' : '麦克风已关');
  $('lblMic').textContent = micOn ? '麦克风已开' : '麦克风已关';

  const spkOn = audio.speakerOn;
  $('btnSpeaker').classList.toggle('active', spkOn);
  $('btnSpeaker').setAttribute('aria-pressed', String(spkOn));
  $('btnSpeaker').setAttribute('aria-label', spkOn ? '扬声器已开' : '扬声器已静音');
  $('lblSpeaker').textContent = spkOn ? '扬声器已开' : '扬声器已静音';

  const camOn = Boolean(cam.enabled && cam.stream);
  $('btnCamera').classList.toggle('active', camOn);
  $('btnCamera').setAttribute('aria-pressed', String(camOn));
  $('btnCamera').setAttribute('aria-label', camOn ? '摄像头已开' : '摄像头已关');
  $('lblCamera').textContent = camOn ? '摄像头已开' : '摄像头已关';

  const inCall = Boolean(ws);
  $('btnCall').classList.toggle('live', inCall);
  $('btnCall').classList.toggle('accept', !inCall);
  $('btnCall').setAttribute('aria-label', inCall ? '挂断' : '开始视频通话');
  $('lblCall').textContent = inCall ? '挂断' : '视频通话';

  $('moreRecordLabel').textContent = recorder.active ? '停止本地录屏' : '开始本地录屏';
  $('moreRecord').classList.toggle('is-rec', recorder.active);
}

/* ================= 顶部状态与计时 ================= */
const call = {
  gen: 0, ready: false, tagged: false, muted: false, serverAvatarEnabled: false,
  startedAt: 0, timer: 0, speakGuard: 0, player: null, pendingCtx: null, lastPingAt: 0,
};
let voiceChanging = false, voiceSilentInit = false, lastGoodVoice = '';
function setLine(text) { $('stateLine').textContent = text || ''; }
function tickClock() {
  $('dur').textContent = fmtClock(Date.now() - call.startedAt);
  const now = Date.now();
  if (ws?.readyState === 1 && now - call.lastPingAt >= 10000) {
    call.lastPingAt = now;
    send({ action: 'ping', timestamp: now });
  }
}

/* ================= WebSocket /v1/realtime + /v1/avatar ================= */
let ws = null, avatarWs = null;
const send = (obj) => { if (ws?.readyState === 1) ws.send(JSON.stringify(obj)); };

function defaultEndpoint() {
  const q = new URLSearchParams(location.search);
  if (q.get('endpoint')) return q.get('endpoint');
  const u = new URL('v1/realtime?model=duplex-live-1', document.baseURI);
  u.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return u.href;
}
function avatarEndpoint(session, token) {
  const base = new URL($('endpointInput').value || defaultEndpoint(), document.baseURI);
  base.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  base.pathname = '/v1/avatar';
  base.search = '';
  base.searchParams.set('session', session);
  base.searchParams.set('token', token);
  return base.href;
}

function connectAvatar(session, token) {
  try {
    avatarWs?.close();
    const sock = new WebSocket(avatarEndpoint(session, token));
    sock.binaryType = 'arraybuffer';
    avatarWs = sock;
    sock.onmessage = (e) => {
      if (typeof e.data === 'string') {
        try {
          const msg = JSON.parse(e.data);
          if (msg.type === 'flush' && msg.run_id) renderer.exitLive?.(msg.run_id);
          else if (msg.type === 'degraded' && msg.run_id) renderer.exitLive?.(msg.run_id);
        } catch {}
        return;
      }
      void onAvatarFrame(e.data);
    };
    sock.onclose = () => { if (avatarWs === sock) avatarWs = null; };
    sock.onerror = () => sock.close();
  } catch (err) { console.warn('[avatar] 连接失败', err); }
}

function isAvf1(buf) {
  const head = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
  return head.length === 4 && head[0] === 0x41 && head[1] === 0x56 && head[2] === 0x46 && head[3] === 0x31;
}

async function onAvatarFrame(buf) {
  try {
    if (!isAvf1(buf) || buf.byteLength < 8) return;
    const dv = new DataView(buf);
    const headerLen = dv.getUint32(4, true);
    if (8 + headerLen > buf.byteLength) return;
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, headerLen)));
    const jpeg = buf.slice(8 + headerLen);
    const bmp = await createImageBitmap(new Blob([jpeg], { type: 'image/jpeg' }));
    const runId = header.run_id;
    const ptsMs = Number.isFinite(Number(header.pts_ms))
      ? Number(header.pts_ms)
      : Math.max(0, (Number(header.audio_ms) || 0) - 40);
    if (!renderer.isLive(runId)) renderer.enterLive(runId);
    renderer.pushFrame(runId, ptsMs, bmp);
  } catch (err) { console.warn('[avatar] 帧解析失败', err); }
}

function onEvent(ev) {
  const d = ev.data || {};
  switch (ev.action) {
    case 'session_attached': {
      /* 严格先切 tagged-v1 再允许发麦克风(0x00)和摄像头(0x01)，绝不错位 */
      send({ action: 'media.mode', binary_protocol: 'tagged-v1' });
      call.tagged = true;
      cam.visionEnabledSent = false;
      cam.visionRejected = false;

      const serverAvatar = Boolean(d.avatar?.available || d.avatar?.enabled || d.avatar?.token);
      call.serverAvatarEnabled = serverAvatar;
      if (serverAvatar && d.avatar?.token) {
        connectAvatar(d.avatar.session_id || d.session_id, d.avatar.token);
      }
      if (serverAvatar) {
        send({
          action: 'session.update',
          session: { avatar: { enabled: true, character: avatar.currentId } },
        });
      }
      send({ action: 'client_context.update', context: { time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone } });
      /* 服务端开启数字人时由 session.update(avatar.character) 自动绑定角色音色；未开启时由前端切到该角色默认音色 */
      if (!serverAvatar) {
        const wantedVoice = getBoundVoice();
        if (wantedVoice) {
          voiceChanging = true;
          voiceSilentInit = true;
          send({ action: 'change_voice', voice_name: wantedVoice });
          setTimeout(() => { voiceChanging = false; voiceSilentInit = false; }, 4000);
        }
        if (!call.ready) { call.ready = true; setLine(''); }
      }
      syncVisionState();
      break;
    }
    case 'voice_changed':
      voiceChanging = false;
      lastGoodVoice = String(d.name || getBoundVoice());
      if (!voiceSilentInit && d.label) toast('已匹配角色音色：' + d.label);
      voiceSilentInit = false;
      break;
    case 'session.updated':
      if (d.error) { toast('会话配置失败：' + (d.error.message || d.error)); break; }
      if (!call.ready) { call.ready = true; setLine(''); }
      syncVisionState();
      break;
    case 'session.ready':
      call.ready = true; setLine('');
      syncVisionState();
      break;
    case 'session.warming':
      setLine('准备中…');
      break;
    case 'error': {
      const message = d.error?.message || d.error?.code || '连接出错';
      if (voiceChanging && /voice_name|音色|语音/.test(String(message))) {
        voiceChanging = false;
        voiceSilentInit = false;
        toast('当前服务未启用该角色专属音色，已沿用默认声音');
        break;
      }
      /* 试用模式不支持视觉上行时，仅停用视觉上传，保留本地自拍小窗 */
      if (/画面共享|video\.state/.test(String(message))) {
        cam.visionRejected = true;
        cam.visionEnabledSent = false;
        stopCameraUploadLoop();
        break;
      }
      toast(message);
      break;
    }

    case 'input.speech.started':
      forceListenFocus('user');
      setLine('');
      break;
    case 'input.speech.stopped':
      releaseUser();
      break;
    case 'input.transcript.updated':
      setSub(d.text, 4000);
      break;
    case 'input.transcript.done':
      setSub(d.text);
      releaseUser();
      break;

    case 'response.audio.started':
      call.player = {
        run: d.run_id, turn: d.turn_id, sources: [], timeline: [],
        audioCursorMs: 0, next: audio.ctx.currentTime + 0.05, done: false,
      };
      fsm.aiSpeaking = true; markIdleMoment();
      clearTimeout(call.speakGuard);
      call.speakGuard = setTimeout(() => {
        if (fsm.aiSpeaking && (!call.player || !call.player.sources.length)) {
          fsm.aiSpeaking = false;
          renderer.exitLive();
          playClip('listen_focus');
          markIdleMoment();
        }
      }, 30000);
      renderer.enterLive(d.run_id);
      if (fsm.clip === 'think_glance' || fsm.clip === 'idle_daydream') {
        fsm.pendingExpr = false;
        playClip('listen_focus', { force: true });
      }
      setLine('');
      break;
    case 'response.audio.context':
      call.pendingCtx = d;
      break;
    case 'output.transcript.updated':
    case 'output.transcript.done':
      if (d.text) setSub(d.text, ev.action.endsWith('done') ? 9000 : 3000);
      break;
    case 'response.audio.done':
      if (call.player?.run === d.run_id) call.player.done = true;
      maybeComplete();
      break;
    case 'response.audio.stop':
      stopPlayback(d.run_id, d.reason);
      if (d.reason === 'paused') setLine('已暂停');
      break;
    case 'response.interrupted':
      if (d.text) setSub(d.text + '…', 4000);
      stopPlayback(d.run_id, 'interrupted');
      forceListenFocus('interrupt');
      break;
    case 'response.ended':
      if (!call.player) { fsm.aiSpeaking = false; markIdleMoment(); releaseUser(); }
      break;

    /* ---- 微表情按 audio_ms 对齐播放头排队触发 ---- */
    case 'response.avatar.expr': {
      const key = EXPR_MAP[d.expression || d.expr];
      if (!key) break;
      const runId = d.run_id || call.player?.run || '';
      const targetMs = Number(d.audio_ms);
      if (runId && Number.isFinite(targetMs) && call.player?.run === runId) {
        avSync.exprQueue.push({ runId, seq: Number(d.seq) || 0, key, audioMs: targetMs });
      } else if (!renderer.hasLiveFrames()) {
        playExpr(key);
      }
      break;
    }
    case 'response.avatar.expr.cut':
      flushExprQueue(d.run_id || call.player?.run, Number.isFinite(Number(d.kept_seq)) ? Number(d.kept_seq) : -1);
      forceListenFocus('expr_cut');
      break;
    case 'response.avatar.state':
    case 'avatar.state': {
      if (d.state === 'listen_focus') { forceListenFocus('state'); setLine(''); }
      else if (d.state === 'idle_daydream') { playClip('idle_daydream'); }
      else {
        const key = STATE_MAP[d.state];
        if (key) playExpr(key);
        if (d.state === 'note_down') setLine('正在记录…');
      }
      break;
    }
  }
}

function onAudio(buf) {
  if (isAvf1(buf)) { void onAvatarFrame(buf); return; }
  if (!call.player || !call.pendingCtx || call.pendingCtx.run_id !== call.player.run) return;
  const c = call.pendingCtx; call.pendingCtx = null;
  const pcm = new Int16Array(buf);
  const ab = audio.ctx.createBuffer(1, pcm.length, OUT_RATE);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const node = audio.ctx.createBufferSource();
  node.buffer = ab; node.connect(audio.outGain);
  const at = Math.max(call.player.next, audio.ctx.currentTime + 0.02);
  node.start(at);

  const durMs = ab.duration * 1000;
  const audioStartMs = call.player.audioCursorMs;
  const audioEndMs = audioStartMs + durMs;
  call.player.audioCursorMs = audioEndMs;
  call.player.timeline.push({ audioStartMs, audioEndMs, at, dur: ab.duration });
  if (call.player.timeline.length > 240) call.player.timeline.shift();

  call.player.next = at + ab.duration;
  const p = call.player;
  const entry = { node, at, dur: ab.duration };
  p.sources.push(entry);
  node.onended = () => {
    if (p.stopped) return;
    p.sources = p.sources.filter((s) => s !== entry);
    send({ action: 'playback.chunk.completed', run_id: p.run, turn_id: p.turn, chunk_id: c.chunk_id });
    maybeComplete();
  };
}

function maybeComplete() {
  const p = call.player;
  if (p && p.done && !p.sources.length) {
    clearTimeout(call.speakGuard);
    flushExprQueue(p.run);
    send({ action: 'playback.completed', run_id: p.run, turn_id: p.turn });
    call.player = null;
    fsm.aiSpeaking = false;
    renderer.exitLive(p.run);
    playClip('listen_focus');
    markIdleMoment();
  }
}
function stopPlayback(runId, reason) {
  const p = call.player;
  if (!p || (runId && p.run !== runId)) return;
  clearTimeout(call.speakGuard);
  flushExprQueue(p.run);
  p.stopped = true; call.player = null; call.pendingCtx = null;
  let played = 0;
  for (const s of p.sources) {
    if (audio.ctx.currentTime >= s.at && audio.ctx.currentTime < s.at + s.dur) {
      played = Math.round((audio.ctx.currentTime - s.at) * 1000);
    }
    try { s.node.stop(); } catch {}
  }
  send({ action: 'playback.stopped', run_id: p.run, turn_id: p.turn, played_audio_ms: played });
  fsm.aiSpeaking = false;
  renderer.exitLive(p.run);
  if (reason !== 'paused') playClip('listen_focus');
  markIdleMoment();
}

/* ================= 通话生命周期 ================= */
let starting = false;
async function startCall() {
  const gen = ++call.gen;
  setLine('连接中…');
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('需要 HTTPS 或 localhost 才能视频通话');

  const reused = !!audio.ctx;
  const ctx = audio.ctx ?? new AudioContext({ sampleRate: OUT_RATE, latencyHint: 'interactive' });
  audio.ctx = ctx; audio.ctxOwned = !reused;
  await ctx.resume();
  if (!audio.outGain) buildAudioGraph(ctx);
  setRoom($('optRoom').checked);

  /* 单次请求音视频，避免 iOS Safari 二次 getUserMedia 导致麦克风中断；摄像头失败时自动回退纯音频 */
  stopCameraTracksOnly();
  let mediaStream;
  if (cam.enabled) {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
        video: { facingMode: { ideal: cam.facing }, width: { ideal: 720 }, height: { ideal: 1280 } },
      });
    } catch {
      cam.enabled = false;
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      toast('未开启摄像头，继续视频通话');
    }
  } else {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  }

  if (call.gen !== gen || !audio.ctx) {
    mediaStream.getTracks().forEach((t) => t.stop());
    return;
  }

  await attachMicStream(mediaStream);
  const vTracks = mediaStream.getVideoTracks();
  if (vTracks.length) attachCameraTrack(vTracks);
  else { $('pip').hidden = true; cam.enabled = false; }

  const protocols = ['realtime'];
  const key = $('keyInput').value.trim();
  if (key) protocols.push('bearer.' + key);
  const sock = new WebSocket($('endpointInput').value, protocols);
  ws = sock;
  call.tagged = false;
  sock.binaryType = 'arraybuffer';
  sock.onopen = () => send({ action: 'attach_session' });
  sock.onmessage = (e) => {
    if (ws !== sock) return;
    if (typeof e.data === 'string') onEvent(JSON.parse(e.data)); else onAudio(e.data);
  };
  sock.onclose = (e) => {
    if (ws !== sock) return;
    const wasOpen = call.ready;
    stopCall(false);
    if (!wasOpen) { setLine('连接未成功'); toast('连接失败，可检查地址与密钥后重试'); }
    else { setLine(''); toast(`通话已断开（${e.code}）`); }
  };
  sock.onerror = () => {};

  call.startedAt = Date.now();
  call.timer = setInterval(tickClock, 250);
  $('dur').textContent = '00:00';
  syncControlUI();
}

function stopCall(closeWs = true) {
  call.gen++; call.ready = false; call.tagged = false; call.muted = false;
  clearInterval(call.timer); clearTimeout(call.speakGuard);
  flushExprQueue();
  stopCameraUploadLoop();
  if (closeWs) {
    if (cam.visionEnabledSent && ws?.readyState === 1) {
      try { send({ action: 'video.state', source: 'camera', enabled: false }); } catch {}
    }
    try { ws?.close(); } catch {}
    try { avatarWs?.close(); } catch {}
  }
  cam.visionEnabledSent = false;
  ws = null; avatarWs = null;
  if (call.player) { call.player.stopped = true; call.player = null; }
  call.pendingCtx = null;

  /* 挂断立即关闭麦克风与摄像头，绝不残留摄像头指示灯 */
  audio.micNode?.disconnect(); audio.micNode = null;
  audio.micStream?.getTracks().forEach((t) => t.stop());
  audio.micStream = null; audio.micSource = null;
  stopCameraTracksOnly();
  $('pip').hidden = true;
  $('callShell').classList.remove('swapped');
  cam.enabled = true; // 下次拨通仍默认开启摄像头

  if (audio.ctxOwned) {
    audio.ctx?.close().catch(() => {});
    audio.ctx = null; audio.outGain = null; audio.speakerGain = null;
    audio.mediaDest = null; audio.workletLoaded = false;
  }
  renderer.exitLive();
  setLine('');
  $('dur').textContent = '00:00';
  if (recorder.active) stopRecording();
  if (avatar.clips.has('listen_focus')) playClip('listen_focus');
  markIdleMoment();
  syncControlUI();
}

async function toggleCall() {
  if (starting) return;
  if (ws) { stopCall(); return; }
  starting = true;
  $('btnCall').classList.add('busy');
  try { await startCall(); }
  catch (err) {
    console.error(err);
    stopCall();
    toast(err.name === 'NotAllowedError' ? '需要允许使用麦克风' : '启动失败：' + err.message);
    setLine('');
  } finally {
    starting = false;
    $('btnCall').classList.remove('busy');
  }
}

/* ================= 本地录屏（支持双人同框 / 仅AI / 仅自己，仅存浏览器不上传） ================= */
const recorder = {
  mr: null, chunks: [], mime: '', ext: '', startedAt: 0, timer: 0, raf: 0,
  lastBlob: null, lastName: '', active: false, canvas: document.createElement('canvas'),
};
function pickMime() {
  for (const [mime, ext] of [
    ['video/mp4', 'mp4'],
    ['video/webm;codecs=vp9,opus', 'webm'],
    ['video/webm;codecs=vp8,opus', 'webm'],
    ['video/webm', 'webm'],
  ]) {
    if (window.MediaRecorder?.isTypeSupported?.(mime)) return { mime, ext };
  }
  return null;
}
function drawCoverTo(ctx, src, dx, dy, dw, dh, mirror = false) {
  const sw = src.videoWidth || src.width;
  const sh = src.videoHeight || src.height;
  if (!sw || !sh) return;
  const scale = Math.max(dw / sw, dh / sh);
  const rw = sw * scale, rh = sh * scale;
  ctx.save();
  ctx.beginPath();
  ctx.rect(dx, dy, dw, dh);
  ctx.clip();
  if (mirror) {
    ctx.translate(dx + dw, dy);
    ctx.scale(-1, 1);
    ctx.drawImage(src, (dw - rw) / 2, (dh - rh) / 2, rw, rh);
  } else {
    ctx.drawImage(src, dx + (dw - rw) / 2, dy + (dh - rh) / 2, rw, rh);
  }
  ctx.restore();
}
function renderRecordFrame(mode) {
  const rc = recorder.canvas;
  const ctx = rc.getContext('2d');
  const W = rc.width, H = rc.height;
  ctx.fillStyle = '#0D0D10';
  ctx.fillRect(0, 0, W, H);
  const pipV = $('pipVideo');
  const hasSelf = Boolean(cam.enabled && cam.stream && pipV && pipV.readyState >= 2);
  const mirrorSelf = cam.facing === 'user';
  if (mode === 'self') {
    if (hasSelf) drawCoverTo(ctx, pipV, 0, 0, W, H, mirrorSelf);
    else drawCoverTo(ctx, $('stage'), 0, 0, W, H, false);
  } else if (mode === 'ai') {
    drawCoverTo(ctx, $('stage'), 0, 0, W, H, false);
  } else {
    /* dual：双人同框（AI 全屏 + 右上角 9:16 圆角自拍小窗） */
    drawCoverTo(ctx, $('stage'), 0, 0, W, H, false);
    if (hasSelf) {
      const pw = Math.round(W * 0.27), ph = Math.round(pw * 16 / 9);
      const px = W - pw - 18, py = 72;
      ctx.save();
      ctx.beginPath();
      ctx.roundRect?.(px, py, pw, ph, 14) || ctx.rect(px, py, pw, ph);
      ctx.clip();
      drawCoverTo(ctx, pipV, px, py, pw, ph, mirrorSelf);
      ctx.restore();
    }
  }
  if (recorder.active) recorder.raf = requestAnimationFrame(() => renderRecordFrame(mode));
}
async function startRecording() {
  if (!window.MediaRecorder || !recorder.canvas.captureStream) { toast('当前浏览器不支持本地录屏'); return; }
  const picked = pickMime();
  if (!picked) { toast('当前浏览器不支持 MediaRecorder'); return; }
  const rawMode = $('recMode').value || 'dual';
  let mode = rawMode;
  if (mode === 'self' && !(cam.enabled && cam.stream)) {
    mode = 'ai';
    toast('未开启摄像头，已自动切为仅录 AI 画面');
  }
  if (!audio.ctx) {
    const ctx = new AudioContext({ sampleRate: OUT_RATE });
    audio.ctx = ctx; buildAudioGraph(ctx);
  }
  recorder.canvas.width = 540;
  recorder.canvas.height = 960;
  recorder.active = true;
  renderRecordFrame(mode);

  const stream = recorder.canvas.captureStream(25);
  for (const track of audio.mediaDest.stream.getAudioTracks()) stream.addTrack(track);
  let mr;
  try { mr = new MediaRecorder(stream, { mimeType: picked.mime, videoBitsPerSecond: 2_500_000 }); }
  catch { mr = new MediaRecorder(stream); }
  recorder.mr = mr; recorder.mime = picked.mime; recorder.ext = picked.ext;
  recorder.chunks = []; recorder.startedAt = Date.now();
  mr.ondataavailable = (e) => { if (e.data && e.data.size) recorder.chunks.push(e.data); };
  mr.onstop = () => {
    cancelAnimationFrame(recorder.raf);
    const blob = new Blob(recorder.chunks, { type: recorder.mime || 'video/webm' });
    recorder.lastBlob = blob;
    recorder.lastName = `vivic-call-${mode}-${Date.now()}.${recorder.ext}`;
    recorder.active = false;
    $('btnDownloadRec').hidden = false;
    downloadBlob(blob, recorder.lastName);
    toast('录屏已停止并开始下载');
    syncControlUI();
  };
  mr.start(2000);
  $('recLabel').textContent = '停止录屏';
  $('btnRecord').classList.add('recording');
  clearInterval(recorder.timer);
  recorder.timer = setInterval(() => {
    const elapsed = Date.now() - recorder.startedAt;
    $('recTimer').textContent = fmtClock(elapsed);
    if (elapsed >= REC_MAX_MS) { stopRecording(); toast('已达 15 分钟上限，自动保存录屏'); }
  }, 500);
  syncControlUI();
  toast('已开始本地录屏（仅存本机）');
}
function stopRecording() {
  clearInterval(recorder.timer);
  cancelAnimationFrame(recorder.raf);
  $('recTimer').textContent = '00:00';
  $('recLabel').textContent = '开始录屏';
  $('btnRecord').classList.remove('recording');
  if (recorder.mr && recorder.mr.state !== 'inactive') recorder.mr.stop();
  else recorder.active = false;
  syncControlUI();
}

/* ================= 小窗点击互换 + 安全区拖拽 ================= */
function enableFloatingWindow(el, isFloatingFn) {
  let sx = 0, sy = 0, ox = 0, oy = 0, dragging = false, moved = false;
  el.addEventListener('pointerdown', (e) => {
    if (!isFloatingFn()) return;
    dragging = true; moved = false;
    el.setPointerCapture(e.pointerId);
    sx = e.clientX; sy = e.clientY;
    ox = el.offsetLeft; oy = el.offsetTop;
  });
  el.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - sx, dy = e.clientY - sy;
    if (!moved && Math.hypot(dx, dy) < 6) return;
    moved = true;
    const shell = $('callShell').getBoundingClientRect();
    const rect = el.getBoundingClientRect();
    const minY = 64, maxY = Math.max(minY, shell.height - 236 - rect.height);
    const x = clamp(ox + dx, 12, Math.max(12, shell.width - rect.width - 12));
    const y = clamp(oy + dy, minY, maxY);
    el.style.left = `${x}px`; el.style.top = `${y}px`; el.style.right = 'auto'; el.style.bottom = 'auto';
  });
  el.addEventListener('pointerup', () => {
    if (!dragging) return;
    dragging = false;
    if (!moved) {
      /* 短按互换大小窗（纯 CSS class，不重排 DOM） */
      $('pip').style.left = $('pip').style.top = $('pip').style.right = $('pip').style.bottom = '';
      $('stageWrap').style.left = $('stageWrap').style.top = $('stageWrap').style.right = $('stageWrap').style.bottom = '';
      $('callShell').classList.toggle('swapped');
      return;
    }
    const shell = $('callShell').getBoundingClientRect();
    const rect = el.getBoundingClientRect();
    const cx = rect.left - shell.left + rect.width / 2;
    const cy = rect.top - shell.top + rect.height / 2;
    const left = cx < shell.width / 2;
    const top = cy < (shell.height - 170) / 2;
    el.style.left = left ? '12px' : 'auto';
    el.style.right = left ? 'auto' : '12px';
    el.style.top = top ? 'calc(env(safe-area-inset-top, 0px) + 64px)' : 'auto';
    el.style.bottom = top ? 'auto' : 'calc(env(safe-area-inset-bottom, 0px) + 236px)';
  });
}

/* ================= 抽屉与更多气泡 ================= */
function openSettings() {
  closeMore();
  const s = $('sheetSettings');
  s.removeAttribute('inert');
  s.classList.add('open');
  $('scrim').classList.add('open');
}
function closeSettings() {
  const s = $('sheetSettings');
  s.classList.remove('open');
  s.setAttribute('inert', '');
  $('scrim').classList.remove('open');
}
function toggleMore() {
  const pop = $('morePopover');
  const open = pop.hidden;
  pop.hidden = !open;
  $('btnMore').setAttribute('aria-expanded', String(open));
}
function closeMore() {
  $('morePopover').hidden = true;
  $('btnMore').setAttribute('aria-expanded', 'false');
}

function renderCharList() {
  const box = $('charList');
  box.replaceChildren();
  for (const c of avatar.chars) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'char-item' + (c.id === avatar.currentId ? ' active' : '');
    const thumb = document.createElement('img');
    thumb.src = assetUrl(c.id, c.poster || 'poster.jpg'); thumb.alt = c.name || c.id;
    const meta = document.createElement('span');
    meta.className = 'char-meta';
    meta.innerHTML = '<b></b><small></small>';
    meta.querySelector('b').textContent = c.name || avatar.manifest?.name || c.id;
    meta.querySelector('small').textContent = c.subtitle || c.voiceLabel || avatar.manifest?.voiceLabel || c.id;
    b.append(thumb, meta);
    b.onclick = async () => {
      if (c.id === avatar.currentId) return;
      try {
        await loadCharacter(c.id);
        playClip('listen_focus');
        if (call.ready && call.serverAvatarEnabled) {
          send({ action: 'session.update', session: { avatar: { enabled: true, character: c.id } } });
        } else if (call.ready) {
          voiceChanging = true;
          voiceSilentInit = false;
          send({ action: 'change_voice', voice_name: getBoundVoice() });
          setTimeout(() => { voiceChanging = false; }, 4000);
        }
        toast(`已切换角色：${avatar.manifest?.name || c.id}（${getBoundVoiceLabel()}）`);
      } catch { toast('角色资源加载失败'); }
    };
    box.appendChild(b);
  }
}

function renderBoundVoiceHint() {
  const el = $('boundVoiceHint');
  if (el) el.textContent = `专属绑定音色：${getBoundVoiceLabel()}（随角色自动匹配，不可单独修改）`;
}

/* ================= 演示模式（仅 ?demo=1 或设置里点演示体验才显示） ================= */
const DEMO = new URLSearchParams(location.search).has('demo');
function buildDemoBar() {
  const chips = $('demoChips');
  chips.replaceChildren();
  const add = (label, fn, accent = false) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip' + (accent ? ' accent' : '');
    b.textContent = label;
    b.onclick = fn;
    chips.appendChild(b);
  };
  for (const key of CLIP_KEYS) {
    add(avatar.clips.get(key)?.label || key, () => playClip(key, { oneShot: !avatar.clips.get(key)?.loop }));
  }
  add('模拟打断闭嘴', () => {
    setSub('我正说到一半的这句话…', 3000);
    forceListenFocus('demo');
    toast('已模拟打断：画面立即回到专注听话');
  }, true);
  $('demoBar').hidden = false;
}

function enterDemo() {
  if (!avatar.clips.size) toast('角色资源未就绪，演示条仅部分可用');
  $('boot').classList.add('hide');
  if (avatar.clips.has('listen_focus')) playClip('listen_focus');
  buildDemoBar();
  setLine('演示体验');
  markIdleMoment();
}

/* ================= 事件绑定 ================= */
function bindUI() {
  $('btnCall').onclick = () => { closeMore(); void toggleCall(); };
  $('btnMic').onclick = () => {
    call.muted = !call.muted;
    if (call.ready) send({ action: 'mic_state', enabled: !call.muted });
    syncControlUI();
  };
  $('btnSpeaker').onclick = () => setSpeaker(!audio.speakerOn);
  $('btnCamera').onclick = () => void setCamera(!(cam.enabled && cam.stream));
  $('btnFlip').onclick = () => void flipCamera();
  $('btnMore').onclick = (e) => { e.stopPropagation(); toggleMore(); };

  $('moreSubs').onclick = () => { setSubsVisible(!subsVisible); closeMore(); };
  $('moreRecord').onclick = () => { closeMore(); recorder.active ? stopRecording() : void startRecording(); };

  $('btnSettings').onclick = () => openSettings();
  $('btnCloseSettings').onclick = () => closeSettings();
  $('scrim').onclick = () => closeSettings();
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { closeSettings(); closeMore(); }
  });

  /* 点画面空白处收起「更多」气泡或切换 HUD 显示 */
  $('stage').addEventListener('click', () => {
    if (!$('morePopover').hidden) { closeMore(); return; }
    if (!$('callShell').classList.contains('swapped')) {
      $('callShell').classList.toggle('hud-hidden');
    }
  });

  enableFloatingWindow($('pip'), () => !$('callShell').classList.contains('swapped') && !$('pip').hidden);
  enableFloatingWindow($('stageWrap'), () => $('callShell').classList.contains('swapped'));

  $('optRoom').addEventListener('change', () => setRoom($('optRoom').checked));
  $('optSubs').addEventListener('change', () => setSubsVisible($('optSubs').checked));
  $('optVisionUpload').addEventListener('change', () => {
    cam.uploadAllowed = $('optVisionUpload').checked;
    localStorage.vv_vision_upload = cam.uploadAllowed ? '1' : '0';
    syncVisionState();
  });
  $('avOffsetRange').addEventListener('input', () => {
    avSync.offsetMs = Number($('avOffsetRange').value) || 0;
    $('avOffsetVal').textContent = `${avSync.offsetMs > 0 ? '+' : ''}${avSync.offsetMs} ms`;
    localStorage.vv_av_offset = String(avSync.offsetMs);
  });

  $('endpointInput').addEventListener('change', () => { localStorage.vv_endpoint = $('endpointInput').value; });
  $('keyInput').addEventListener('change', () => { localStorage.vv_key = $('keyInput').value; });

  $('btnRecord').onclick = () => (recorder.active ? stopRecording() : void startRecording());
  $('btnDownloadRec').onclick = () => { if (recorder.lastBlob) downloadBlob(recorder.lastBlob, recorder.lastName); };
  $('recMode').addEventListener('change', () => { localStorage.vv_rec_mode = $('recMode').value; });
  $('optRecMic').addEventListener('change', () => {
    if (audio.micSource && audio.mediaDest) {
      if ($('optRecMic').checked) audio.micSource.connect(audio.mediaDest);
      else try { audio.micSource.disconnect(audio.mediaDest); } catch {}
    }
  });

  $('demoCollapse').onclick = () => {
    const bar = $('demoBar');
    bar.classList.toggle('collapsed');
    $('demoCollapse').setAttribute('aria-expanded', String(!bar.classList.contains('collapsed')));
  };
  $('btnDemoMode').onclick = () => { closeSettings(); enterDemo(); };
  $('bootDemo').onclick = () => enterDemo();
  $('bootRetry').onclick = () => void boot();

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && cam.visionEnabledSent) startCameraUploadLoop();
    else if (document.hidden) stopCameraUploadLoop();
  });
}

/* ================= 启动 ================= */
async function boot() {
  createVideoPool();
  $('bootRetry').hidden = true;
  $('bootTitle').textContent = '正在载入角色';
  $('bootSub').textContent = '准备视频通话画面…';
  try {
    await loadCharacterList();
    const id = avatar.chars.some((c) => c.id === DEFAULT_CHAR) ? DEFAULT_CHAR : (avatar.chars[0]?.id || DEFAULT_CHAR);
    $('bootSub').textContent = '预加载 10 个锚点表情短片…';
    await loadCharacter(id);
    renderer.start();
    if (avatar.poster) renderer.crossfade(avatar.poster);
    playClip('listen_focus');
    startIdleWatcher();
    $('boot').classList.add('hide');
    if (DEMO) buildDemoBar();
  } catch (err) {
    console.error(err);
    $('bootTitle').textContent = '角色资源暂未就绪';
    $('bootSub').textContent = '请确认 /avatar-assets 已由服务端挂载；也可以先进入演示体验。';
    $('bootRetry').hidden = false;
    renderer.start();
  }
}

(function init() {
  const q = new URLSearchParams(location.search);
  $('endpointInput').value = q.get('endpoint') || localStorage.vv_endpoint || defaultEndpoint();
  $('keyInput').value = q.get('key') || localStorage.vv_key || '';
  setSubsVisible(localStorage.vv_subs !== '0');
  cam.uploadAllowed = localStorage.vv_vision_upload === '1';
  $('optVisionUpload').checked = cam.uploadAllowed;
  if (localStorage.vv_rec_mode) $('recMode').value = localStorage.vv_rec_mode;
  $('avOffsetRange').value = String(clamp(avSync.offsetMs, -300, 300));
  $('avOffsetVal').textContent = `${avSync.offsetMs > 0 ? '+' : ''}${avSync.offsetMs} ms`;
  bindUI();
  syncControlUI();
  void boot();
})();
