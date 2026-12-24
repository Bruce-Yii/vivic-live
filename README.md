<div align="center">

# Vivic Live

**Full-Duplex Real-Time Voice AI Gateway & Local Offline Deployment Suite**

*Listen, think, speak, and get interrupted naturally — with both Cloud API and 100% Air-Gapped Local GPU deployment.*

[简体中文](./README_ZH.md) · [Live Demo (4 Scenarios)](https://example.com/live/) · [Local Deployment Guide](./docs/local-inference.md) · [Video Call & Avatar Guide](./docs/avatar.md) · [Realtime Protocol](./docs/reference/moss-live-realtime-api.txt)

[![Node.js](https://img.shields.io/badge/Node.js-%E2%89%A524-339933?logo=node.js&logoColor=white)](#cloud-api-quickstart-3-minutes)
[![Protocol](https://img.shields.io/badge/API-MOSS--Live%20%2F%20OpenAI%20Realtime-1D4E89)](#realtime-cloud-api)
[![Local GPU](https://img.shields.io/badge/Local%20GPU-SGLang%20%7C%20Ollama%20%7C%20Qwen3--TTS-0A66C2)](#local-gpu-deployment-100-offline)
[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue.svg)](./LICENSE)

</div>

---

## Highlights

- **True Full-Duplex Turn-Taking & Noise Rejection**: Adaptive noise-floor & relative SNR gating, idle non-verbal/cough filtering, engagement-window bystander suppression (`input.transcript.ignored`), streaming ASR barge-in detection, backchannel filtering, and self-echo suppression.
- **MOSS-Live / OpenAI-Realtime Compatible API (`/v1/realtime`)**: Drop-in WebSocket realtime voice gateway (`duplex-live-1` & zero-TTS silent-action `vivic-live-dive` with `output_voice: full|brief|off`) with multi-tenant API keys (`src/admin.ts`), per-key usage metering, file upload (`/v1/files`), and long-term user memory backed by native `node:sqlite`.
- **Cloud API + 100% Air-Gapped Local GPU**: Switch between Cloud providers (DeepSeek / OpenAI-compatible LLM + Volcengine SeedASR 2.0 / Alibaba Bailian ASR + Volcengine Seed-TTS 3.0) and completely offline local inference (SGLang / Ollama + CPU Sherpa-ONNX Paraformer + Qwen3-TTS streaming voice cloning) via environment variables alone.
- **Audio-Visual Sync & Structured Cards**: Stream inline `[cue:...]` board/slide cues synchronized to exact audio frames (`response.cue`), rich UI cards (`show_card`), live voice switching (`change_voice`), polite automatic hang-up (`end_call`), and background task delegation.
- **Low-Latency Pipeline & On-Demand Read-Only Vision**: Six-clock end-to-end latency telemetry, zero-LLM deterministic fast controls (volume/speed/pause/resume/single-task cancel), optional cloud prefix preheat and output-gated pause-window speculation (`LIVE_SPECULATIVE_MODE=prefill|gated`), plus opt-in read-only `look_screen` over `tagged-v1` frames with DOM element-snapped overlays and dual privacy gates while keeping the main chat LLM pure-text.
- **Built-In Offline Demo Desk (`/demo`)**: Zero-CDN local web workspace for museum docent, meeting notes, and free-talk scenarios with live voice cloning and structured card rendering.

---

## Live Demos & Showcase Videos

Replace the placeholder `example.com` with your own domain after deploying the four demo scenarios.
- **Museum Docent**: [example.com/live/?scene=museum](https://example.com/live/?scene=museum)
- **Meeting Copilot**: [example.com/live/?scene=meeting](https://example.com/live/?scene=meeting)
- **Bookstore Interactive Quest**: [example.com/live/?scene=bookstore](https://example.com/live/?scene=bookstore)
- **IELTS Speaking Tutor**: [example.com/live/?scene=ielts](https://example.com/live/?scene=ielts)

### Visual Previews

| Museum Docent | Meeting Copilot |
| :---: | :---: |
| ![Museum Demo](./docs/assets/demo-museum.png) | ![Meeting Demo](./docs/assets/demo-meeting.png) |

| IELTS Speaking Tutor | Local Offline GPU Desk (`/demo`) |
| :---: | :---: |
| ![IELTS Demo](./docs/assets/demo-ielts.png) | ![Local Desk Demo](./docs/assets/demo-local-desk.png) |

### Full Unedited Demo Recordings (`demos/`)

All 6 end-to-end real-audio recordings are included directly in this repository:

| Demo | Deployment Mode | Highlights Shown | Video File |
| --- | --- | --- | --- |
| 01. Quanzhou Song Ship Museum | **Local Single GPU** (A100 40GB, `qwen3.8:27b`) | Natural interruption, live male/female voice switch, synchronized museum cards | [`demos/01-local-gpu-museum.mp4`](./demos/01-local-gpu-museum.mp4) |
| 02. Meeting Copilot | **Local Single GPU** (A100 40GB, `qwen3.8:27b`) | Silent listening, speaks only when called by name, post-meeting summary card | [`demos/02-local-gpu-meeting.mp4`](./demos/02-local-gpu-meeting.mp4) |
| 03. Mobile Museum Docent | Cloud API (Mobile Web) | Low-latency guided tour with instant barge-in | [`demos/03-mobile-museum.mp4`](./demos/03-mobile-museum.mp4) |
| 04. Mobile Meeting Assistant | Cloud API (Mobile Web) | Live note-taking and Q&A on mobile | [`demos/04-mobile-meeting.mp4`](./demos/04-mobile-meeting.mp4) |
| 05. Mobile Bookstore Quest | Cloud API (Mobile Web) | Interactive storytelling & roleplay | [`demos/05-mobile-bookstore.mp4`](./demos/05-mobile-bookstore.mp4) |
| 06. Mobile IELTS Speaking Tutor | Cloud API (Mobile Web) | Real-time English speaking practice & feedback | [`demos/06-mobile-ielts.mp4`](./demos/06-mobile-ielts.mp4) |

---

## System Architecture

```text
┌───────────────────────────────────────────────────────────────────────────┐
│   Clients (Web /demo · Mobile App · Custom SDK · OpenClaw Voice Plugin)   │
└──────────────────┬───────────────────────────────────▲────────────────────┘
                   │ 16kHz PCM16 Audio + JSON Events   │ Streaming PCM16 + Subtitles / Cards / Cues
                   │ (WS / WSS  /v1/realtime)          │ (~500ms paced buffer, instant barge-in)
┌──────────────────▼───────────────────────────────────┴────────────────────┐
│                       Vivic Live Core (Node.js ≥ 24)                      │
│  • Full-Duplex Turn Engine: Soft-pause VAD · Backchannel & Echo Filter    │
│  • Streaming Pipeline: [cue:...] Extractor · Sentence Chunker · KV Prefix │
│  • Tools & State: Cards · Voice Switch · Polite Hang-Up · SQLite Tenants  │
└───────────┬──────────────────────────┬───────────────────────────┬────────┘
            │                          │                           │
            ▼                          ▼                           ▼
   ┌─────────────────┐      ┌─────────────────────┐      ┌──────────────────┐
   │  Streaming ASR  │      │     Chat / Tool     │      │  Streaming TTS   │
   ├─────────────────┤      ├─────────────────────┤      ├──────────────────┤
   │ Cloud:          │      │ Cloud:              │      │ Cloud:           │
   │ • Volc SeedASR  │      │ • DeepSeek Flash    │      │ • Volc Seed-TTS  │
   │ • Bailian ASR   │      │ • OpenAI-Compatible │      │ • DeepSeek TTS   │
   │ • DeepSeek ASR  │      │                     │      │                  │
   │ Local Offline:  │      │ Local Offline:      │      │ Local Offline:   │
   │ • Sherpa-ONNX   │      │ • SGLang (:30000)   │      │ • Qwen3-TTS      │
   │   Paraformer    │      │ • Ollama / vLLM     │      │   (Voice Clone)  │
   └─────────────────┘      └─────────────────────┘      └──────────────────┘
```

---

## Measured Local & Cloud Benchmarks

Measured on real runs (NVIDIA L4 24GB / Colab A100 40GB / Cloud mobile web):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| Cloud mobile first-sentence latency | **2.3 – 3.0 s** | End-to-end voice in → first spoken audio out |
| Local GPU (`qwen3.8:27b`) explanation latency | **2.3 – 4.2 s** | Full museum/meeting scene with structured cards |
| Local GPU (`qwen3.8:27b`) short mention reply | **~0.5 s** | Quick response when called by name |
| KV Cache prefix hit (NVIDIA L4) | **394 → 1,695 tokens** | Static system prefix + background session warmup |
| Local CPU ASR (`sherpa-onnx` Paraformer) | **0 GB VRAM, <20 ms** | Finalization latency; 800 ms default endpointing |
| Single 24GB GPU VRAM (`qwen3.5:9b` full stack) | **11.4 GB** | Down from 16.8 GB after local stack optimization |
| Single 24GB GPU VRAM (`qwen3.8:27b` compact preset) | **19.8 GB** | 100% GPU-resident on one 24GB card (L4 / RTX 4090 / PRO 4000) |

---

## Cloud API Quickstart (3 Minutes)

### 1. Install & Configure

Requires **Node.js ≥ 24** (runs TypeScript natively with built-in `node:sqlite`; only 1 runtime dependency: `ws`).

```bash
git clone https://github.com/ECdison6227/vivic-live.git
cd vivic-live
npm install
cp .env.example .env
```

Edit `.env` with your Cloud API credentials (e.g., DeepSeek + Volcengine, or any OpenAI-compatible LLM + Bailian ASR):

```env
PORT=18790
HOST=127.0.0.1
LIVE_API_KEYS=sk-vivic-dev-key

# LLM (DeepSeek default, or set LIVE_LLM_PROFILE=openai-compatible + LIVE_LLM_BASE_URL)
DEEPSEEK_API_KEY=your_deepseek_api_key

# Streaming ASR & TTS (Volcengine SeedASR 2.0 + Seed-TTS 3.0)
LIVE_ASR_PROVIDER=volc
LIVE_TTS_PROVIDER=volc
VOLC_API_KEY=your_volc_api_key
```

### 2. Start Server & Verify Health

```bash
npm start
# Health check
curl http://127.0.0.1:18790/healthz
```

Open `http://127.0.0.1:18790/` for the debug console or `http://127.0.0.1:18790/demo` for the interactive voice desk.

### 3. Realtime Cloud API

Authenticate using `Authorization: Bearer <API_KEY>` (or WebSocket subprotocol `["realtime", "bearer.<API_KEY>"]` in browsers):

| Endpoint | Purpose |
| --- | --- |
| `WS /v1/realtime?model=...&user=...` | MOSS-Live / OpenAI-Realtime compatible full-duplex voice WebSocket |
| `POST/GET/DELETE /v1/files` | Upload & manage session attachments (`multipart/form-data`) |
| `GET /v1/models` | List active backend models |
| `GET /v1/usage` | Query per-tenant audio/token metering |
| `GET /healthz` | Liveness probe & active session counts |

#### Minimal Client Example (Node.js / WebSocket)

```js
import WebSocket from 'ws';

const ws = new WebSocket('ws://127.0.0.1:18790/v1/realtime?model=duplex-live-1&user=demo-user', {
  headers: { Authorization: 'Bearer sk-vivic-dev-key' },
});

ws.on('open', () => {
  // 1. Attach session first
  ws.send(JSON.stringify({ action: 'attach_session' }));
  // 2. Configure persona & optional board cues
  ws.send(JSON.stringify({
    action: 'session.update',
    session: {
      persona: { name: 'Vivic', prompt: 'You are a concise, friendly museum docent.' },
      cues: true,
    },
  }));
});

ws.on('message', (raw, isBinary) => {
  if (isBinary) {
    // Downlink audio arrives as raw binary PCM16 frames (clear player buffer on response.audio.stop)
    return;
  }
  const ev = JSON.parse(raw.toString());
  if (ev.action === 'response.cue') {
    console.log('Sync cue:', ev.data);
  } else if (ev.action === 'output.transcript.done') {
    console.log('Assistant:', ev.data?.text);
  }
});
```

> Send uplink microphone audio as raw binary 16 kHz 16-bit mono PCM frames (e.g., 640 bytes every 20 ms). See [`probes/e2e.ts`](./probes/e2e.ts) and [`docs/reference/moss-live-realtime-api.txt`](./docs/reference/moss-live-realtime-api.txt) for the complete protocol.

### 4. Multi-Tenant API Key Management

```bash
node src/admin.ts keys create "partner-app"   # Issues a new isolated tenant key
node src/admin.ts keys list                   # List tenants
node src/admin.ts keys disable <tenant_id>    # Revoke access immediately
node src/admin.ts usage [tenant_id]           # Inspect metered usage
```

### Optional streaming voice and StepAudio 3

Keep the DeepSeek and Volcengine keys above and set `STEPFUN_API_KEY` in the server environment. This example uses a fixed [StepAudio WebSocket voice](https://platform.stepfun.com/docs/zh/api-reference/audio/ws-audio). To use streaming controls with Volcengine instead, keep `LIVE_TTS_PROVIDER=volc` and omit the StepAudio speaker and key.

```env
LIVE_LLM_PROFILE=deepseek
LIVE_LLM_MODEL=deepseek-flash
LIVE_LLM_EXTRA_BODY={"thinking":{"type":"disabled"}}
LIVE_ASR_PROVIDER=volc
LIVE_ASR_END_WINDOW_MS=500
LIVE_TTS_PROVIDER=stepfun
LIVE_TTS_SPEAKER=jingdiannvsheng
LIVE_STREAMING_VOICE=1
LIVE_SPECULATIVE_MODE=gated
LIVE_SPECULATIVE_STABLE_MS=200
LIVE_SPECULATIVE_MAX_ATTEMPTS=3
LIVE_EARLY_TTS=0
```

- **Playback.** Full sessions with the server avatar feature off can opt in. The web console negotiates `audio_hold: true` via `media.configure` when advertised in `session_attached`. Custom clients should opt in only if they can freeze queued audio for the matching `run_id` on `response.audio.hold`, resume at the same sample on `response.audio.release`, and discard it on `response.audio.stop`. Keep capturing the mic. Acknowledge chunks only after playback. Other clients retain a short server-side lead in streaming mode.
- **Latency and cost.** Streaming overlaps the StepAudio handshake with speech recognition and keeps at most one idle socket per session. A small playback reserve can delay the first packet when synthesis stalls. Set `LIVE_EARLY_TTS=1` to additionally send one draft clause per eligible gated attempt to TTS before the ASR final. Discarded clauses can incur charges. Only a promoted draft with matching text, voice and output settings can reuse its audio. This option defaults off.
- **Diagnostics.** `LIVE_VOICE_TIMING=1` adds bounded numeric timing data and reason codes to usage logs. Compare `stepTimings[].waitMs` (waiting for a ready socket), `afterTextMs` (text to first audio), `maxGapMs` and `endWaitMs`. Compare `earlyTtsAttempts` with `earlyTtsHits` to check waste. The StepAudio estimate assumes CNY 95 per million weighted characters and includes discarded previews. Check your provider invoice for actual charges.
- **Compatibility.** StepAudio uses a fixed server voice without live voice, speed or volume changes. Its native 24 kHz PCM is converted to the negotiated output rate. The default provider and speculative settings are unchanged.

---

## Local GPU Deployment (Air-Gapped Offline & Colab Quick-Boot)

Vivic Live supports **100% air-gapped offline GPU servers** (with pre-downloaded local models and zero internet access) as well as a **one-command Google Colab GPU demo bootstrapper**:

### Option A: Air-Gapped SGLang Production Profile (`LIVE_LLM_PROFILE=sglang`, 100% Offline)

Designed for single-GPU (24GB–48GB NVIDIA / AMD ROCm) strictly offline environments with local model weights pre-downloaded:

```bash
# 1. Start local SGLang server (strict offline)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -m sglang.launch_server \
  --model-path /models/Qwen2.5-14B-Instruct \
  --host 127.0.0.1 --port 30000 --tool-call-parser qwen

# 2. Start local CPU ASR & Qwen3-TTS voice server
python3 local/asr_server.py --model-dir /models/sherpa-onnx-streaming-paraformer-bilingual-zh-en --port 6006 &
python3 local/qwen_tts_server.py --port 6007 &

# 3. Start Vivic Live in strict offline mode (auto-probes /v1/models & local TTS /health, disables web search)
LIVE_LLM_PROFILE=sglang \
LIVE_LLM_BASE_URL=http://127.0.0.1:30000/v1 \
LIVE_LLM_MODEL= \
LIVE_ASR_PROVIDER=local \
LIVE_LOCAL_ASR_ENGINE="Sherpa-ONNX · Paraformer" \
LIVE_TTS_PROVIDER=local \
LIVE_TTS_SPEAKER=0 \
LIVE_SEARCH_PROVIDER=off \
LOCAL_ASR_URL=ws://127.0.0.1:6006 \
LOCAL_TTS_URL=http://127.0.0.1:6007 \
LIVE_DEV_OPEN=1 \
npm start
# Then open http://127.0.0.1:18790/demo (shows probed local stack, 0.5x–2.0x speed, volume & pause/resume)
```

Reference voice clips for out-of-the-box local voice cloning live in `local/voices/` (`female_3_clear.wav`, `male_2_warm.wav`). See the full step-by-step guide in [`docs/local-inference.md`](./docs/local-inference.md).

### Option B: Google Colab GPU Quick-Boot (`quick_live_boot.py`)

If you want to spin up the full local GPU stack (Paraformer ASR + Qwen3-TTS `chunk_size=2` + Ollama + Vivic Live `/demo` desk + HTTPS tunnel) on a fresh Google Colab GPU runtime (~90s, requires internet to download models and open the tunnel):

```bash
python3 quick_live_boot.py
```

---

## Testing & Verification

```bash
npm run typecheck   # TypeScript strict check
npm test            # Full unit & integration test suite
```

## Project Structure

```text
vivic-live/
├── src/                  # Core Node.js ≥ 24 TypeScript full-duplex gateway
│   ├── server.ts         # HTTP + WebSocket /v1/realtime + /demo static server
│   ├── session.ts        # Full-duplex state machine, barge-in, cards, farewell
│   ├── turn.ts           # Turn-taking, backchannel & self-echo filters
│   ├── providers/        # Volcengine, DeepSeek, Bailian, SGLang/OpenAI, Local speech
│   ├── tools/            # Card display, live voice switching, web search
│   └── admin.ts          # Multi-tenant API keys & usage CLI
├── local/                # Local Python ASR (Sherpa-ONNX / Qwen) & Qwen3-TTS servers + sample voices
├── web/                  # Built-in / debug console & /demo offline interactive desk
├── demos/                # 6 full unedited MP4 demo recordings (local GPU & mobile cloud)
├── docs/                 # Realtime API spec, local SGLang guide, screenshots
├── quick_live_boot.py    # One-command local GPU stack launcher
└── test/                 # Comprehensive automated test suite
```

## License

Vivic Live is licensed under the [PolyForm Noncommercial License 1.0.0](./LICENSE). Personal study, research and other noncommercial uses are permitted. Commercial use is prohibited.
