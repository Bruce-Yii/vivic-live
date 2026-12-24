<div align="center">

# Vivic Live

**全双工实时语音交互网关与全离线本地部署套件**

*边听、边想、边说、随时自然打断——同时支持云端 API 接入与 100% 断网本地显卡部署。*

[English](./README.md) · [在线体验（四场景）](https://example.com/live/) · [本地 SGLang 离线部署指南](./docs/local-inference.md) · [实时协议说明](./docs/reference/moss-live-realtime-api.txt)

[![Node.js](https://img.shields.io/badge/Node.js-%E2%89%A524-339933?logo=node.js&logoColor=white)](#云端-api-快速上手3-分钟跑起)
[![Protocol](https://img.shields.io/badge/API-MOSS--Live%20%2F%20OpenAI%20Realtime-1D4E89)](#云端实时接口说明)
[![Local GPU](https://img.shields.io/badge/Local%20GPU-SGLang%20%7C%20Ollama%20%7C%20Qwen3--TTS-0A66C2)](#本地显卡部署100-全离线)
[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue.svg)](./LICENSE)

</div>

---

## 核心特性

- **自然全双工打断与抗噪防误触**：自适应环境噪底与相对信噪比门禁、空闲态咳嗽/非语言声静默过滤、对话活跃窗口旁人防误触（`input.transcript.ignored`）、流式语音识别即时打断与扬声器自回声过滤。
- **兼容 MOSS-Live / OpenAI Realtime 的实时接口（`/v1/realtime`）**：开箱即用的 WebSocket 实时语音服务（支持标准档 `duplex-live-1` 与零 TTS 省钱无声行动档 `vivic-live-dive` / `output_voice: full|brief|off`），内置独立密钥分发与用量计量（`src/admin.ts`）、附件上传（`/v1/files`）与基于原生 `node:sqlite` 的用户长期记忆。
- **云端 API 与全离线本地部署一键切换**：仅改环境变量，即可在云端方案（DeepSeek / 任意 OpenAI 兼容大模型 + 火山豆包流式识别 2.0 / 阿里百炼识别 + 火山豆包语音合成 3.0）与 100% 断网本地显卡方案（SGLang / Ollama + CPU Sherpa-ONNX Paraformer + Qwen3-TTS 流式语音克隆）间无缝切换。
- **音画同步与交互卡片**：支持边说话边按帧触发 `[cue:...]` 展板/黑板高亮标记（`response.cue`）、右侧结构化卡片弹出（`show_card`）、一句话实时切换音色（`change_voice`）、说「拜拜」后播完道别再温和挂断（`end_call`）以及后台任务委派。
- **低延迟优化与按需只读看屏**：内置全链路六段时钟遥测、确定性零大模型快控（音量/语速/暂停/继续/取消单任务）、可选云端连接预热与停顿窗安全推测执行（`LIVE_SPECULATIVE_MODE=prefill|gated`，定稿前不向客户端播放音频或执行工具，另行开启提前合成可能计费），并支持基于 `tagged-v1` 的按需只读看屏与控件吸附画圈标注（`look_screen` + 双重隐私闸门，主对话模型保持纯文本低成本）。
- **自带零外链离线交互工作台（`/demo`）**：内置博物馆讲解、会议纪要与自由对话三种交互场景，支持本地预置音色切换、5 秒本人音色复刻与 9 类卡片渲染。

---

## 在线体验与实拍演示视频

以下四个场景使用占位域名 `example.com`，部署后请换成自己的域名。
- **海船博物馆讲解**：[example.com/live/?scene=museum](https://example.com/live/?scene=museum)
- **智能会议纪要助手**：[example.com/live/?scene=meeting](https://example.com/live/?scene=meeting)
- **书店互动闯关**：[example.com/live/?scene=bookstore](https://example.com/live/?scene=bookstore)
- **雅思口语实时陪练**：[example.com/live/?scene=ielts](https://example.com/live/?scene=ielts)

### 界面实拍

| 博物馆讲解场景 | 会议纪要场景 |
| :---: | :---: |
| ![博物馆讲解](./docs/assets/demo-museum.png) | ![会议纪要](./docs/assets/demo-meeting.png) |

| 雅思口语实时陪练 | 本地离线交互台（`/demo`） |
| :---: | :---: |
| ![雅思口语陪练](./docs/assets/demo-ielts.png) | ![本地离线交互台](./docs/assets/demo-local-desk.png) |

### 6 条一镜到底实测录屏（`demos/`）

仓库已随附全部 6 条完整原声演示视频，涵盖单卡本地部署与云端手机体验：

| 演示条目 | 运行环境 | 展示亮点 | 视频文件 |
| --- | --- | --- | --- |
| 01. 泉州宋代海船博物馆 | **本地单卡部署**（A100 40GB，`qwen3.8:27b`） | 随时插话打断、一句话换男声、同步弹出文物卡片 | [`demos/01-local-gpu-museum.mp4`](./demos/01-local-gpu-museum.mp4) |
| 02. 智能会议纪要 | **本地单卡部署**（A100 40GB，`qwen3.8:27b`） | 安静旁听、点名才开口、会后自动生成结构化纪要卡 | [`demos/02-local-gpu-meeting.mp4`](./demos/02-local-gpu-meeting.mp4) |
| 03. 手机端博物馆讲解 | 云端 API（手机网页） | 移动端低延迟导览与即时插话 | [`demos/03-mobile-museum.mp4`](./demos/03-mobile-museum.mp4) |
| 04. 手机端会议助手 | 云端 API（手机网页） | 移动端实时记录与问答 | [`demos/04-mobile-meeting.mp4`](./demos/04-mobile-meeting.mp4) |
| 05. 手机端书店闯关 | 云端 API（手机网页） | 互动叙事与多角色剧情对话 | [`demos/05-mobile-bookstore.mp4`](./demos/05-mobile-bookstore.mp4) |
| 06. 手机端雅思陪练 | 云端 API（手机网页） | 实时英语口语对话与纠错点评 | [`demos/06-mobile-ielts.mp4`](./demos/06-mobile-ielts.mp4) |

---

## 系统架构

```text
┌───────────────────────────────────────────────────────────────────────────┐
│        客户端（内置 /demo 工作台 · 手机端 · 自有业务客户端 · 语音插件）       │
└──────────────────┬───────────────────────────────────▲────────────────────┘
                   │ 16kHz PCM16 音频流 + JSON 事件    │ 流式 PCM16 语音 + 字幕 / 卡片 / 同步标记
                   │ (WS / WSS  /v1/realtime)          │ (提前约 500ms 缓冲，随时秒打断)
┌──────────────────▼───────────────────────────────────┴────────────────────┐
│                       Vivic Live 核心网关 (Node.js ≥ 24)                   │
│  • 全双工打断引擎：软暂停 VAD · 附和词过滤 · 自回声过滤                      │
│  • 流式管线：[cue:...] 音画同步提取 · 逐句切分 · 静态前缀缓存加速             │
│  • 工具与状态：结构化卡片 · 实时换声 · 礼貌挂断 · SQLite 独立密钥与计量       │
└───────────┬──────────────────────────┬───────────────────────────┬────────┘
            │                          │                           │
            ▼                          ▼                           ▼
   ┌─────────────────┐      ┌─────────────────────┐      ┌──────────────────┐
   │   流式语音识别   │      │    对话与工具模型    │      │   流式语音合成   │
   ├─────────────────┤      ├─────────────────────┤      ├──────────────────┤
   │ 云端接入：       │      │ 云端接入：          │      │ 云端接入：       │
   │ • 火山 SeedASR  │      │ • DeepSeek Flash    │      │ • 火山 Seed-TTS  │
   │ • 阿里百炼 ASR  │      │ • 任意 OpenAI 兼容   │      │ • DeepSeek TTS   │
   │ • DeepSeek ASR  │      │                     │      │                  │
   │ 全离线本地：     │      │ 全离线本地：        │      │ 全离线本地：     │
   │ • Sherpa-ONNX   │      │ • SGLang (:30000)   │      │ • Qwen3-TTS      │
   │   Paraformer    │      │ • Ollama / vLLM     │      │   (支持音色克隆) │
   └─────────────────┘      └─────────────────────┘      └──────────────────┘
```

---

## 实测性能与单卡显存表现

基于真实跑测数据（NVIDIA L4 24GB / Colab A100 40GB / 云端手机网页）：

| 指标 | 实测结果 | 说明 |
| --- | --- | --- |
| 云端手机版首句延迟 | **2.3 – 3.0 秒** | 说完到听到首句语音 |
| 本地显卡（`qwen3.8:27b`）讲解首句延迟 | **2.3 – 4.2 秒** | 博物馆/会议全场景带卡片输出 |
| 本地显卡（`qwen3.8:27b`）点名短答延迟 | **约 0.5 秒** | 会议旁听中被点名时的快速应答 |
| 固定前缀缓存命中（NVIDIA L4） | **394 → 1,695 tokens** | 静态系统前缀 + 会话后台预热优化 |
| 本地 CPU 语音识别（Sherpa-ONNX Paraformer） | **0 显存占用，<20 毫秒定稿** | 默认 800 毫秒停顿切分，防止一句话被切半 |
| 单张 24GB 显卡整套显存（`qwen3.5:9b`） | **11.4 GB** | 优化前 16.8 GB |
| 单张 24GB 显卡整套显存（`qwen3.8:27b` 精简音色） | **19.8 GB** | 100% 全显存装进单张 24G 卡（L4 / 4090 / PRO 4000） |

---

## 云端 API 快速上手（3 分钟跑起）

### 1. 安装与配置

需要 **Node.js ≥ 24**（原生直跑 TypeScript 并内置 `node:sqlite`，唯一运行依赖为 `ws`）：

```bash
git clone https://github.com/ECdison6227/vivic-live.git
cd vivic-live
npm install
cp .env.example .env
```

在 `.env` 中填入你的云端服务密钥（支持 DeepSeek、任意 OpenAI 兼容模型、火山引擎或阿里百炼）：

```env
PORT=18790
HOST=127.0.0.1
LIVE_API_KEYS=sk-vivic-dev-key

# 对话模型（默认 DeepSeek，也可改 LIVE_LLM_PROFILE=openai-compatible 并填 LIVE_LLM_BASE_URL）
DEEPSEEK_API_KEY=your_deepseek_api_key

# 流式语音识别与合成（默认火山引擎豆包识别 2.0 + 语音合成 3.0）
LIVE_ASR_PROVIDER=volc
LIVE_TTS_PROVIDER=volc
VOLC_API_KEY=your_volc_api_key
```

### 2. 启动与检查

```bash
npm start
# 健康检查
curl http://127.0.0.1:18790/healthz
```

启动后浏览器访问 `http://127.0.0.1:18790/` 打开调试台，或访问 `http://127.0.0.1:18790/demo` 打开离线交互工作台。

### 3. 云端实时接口说明

全部接口使用 `Authorization: Bearer <密钥>` 鉴权（浏览器 WebSocket 可用子协议 `["realtime", "bearer.<密钥>"]`）：

| 接口路径 | 用途 |
| --- | --- |
| `WS /v1/realtime?model=duplex-live-1&user=...` | 兼容 MOSS-Live 的全双工语音流接口（连上后先发 `action: "attach_session"`，再发 `action: "session.update"`；上下行音频均为裸二进制 PCM16 帧，详见 [`probes/e2e.ts`](./probes/e2e.ts)） |
| `POST/GET/DELETE /v1/files` | 会话附件上传、查询与删除 |
| `GET /v1/models` | 获取当前启用的对话模型列表 |
| `GET /v1/usage` | 查询按密钥统计的语音时长与用量 |
| `GET /healthz` | 服务健康状态与当前并发通话数 |

### 4. 给团队或外部应用签发独立密钥

```bash
node src/admin.ts keys create "业务方名称"   # 签发独立密钥（数据与记忆隔离）
node src/admin.ts keys list                 # 查看所有密钥
node src/admin.ts keys disable <租户编号>    # 立即停用指定密钥
node src/admin.ts usage [租户编号]           # 查看用量统计
```

### 可选的流式播放与阶跃语音合成

保留上面的 DeepSeek 和火山密钥，在服务端环境中设置 `STEPFUN_API_KEY`。下面的示例使用[阶跃 WebSocket 语音合成](https://platform.stepfun.com/docs/zh/api-reference/audio/ws-audio)。使用火山合成时，保留 `LIVE_TTS_PROVIDER=volc`，去掉阶跃音色和密钥即可单独试用流式播放。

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

- **插话与续播**。服务端关闭数字人功能后，完整会话可以开启流式播放。网页看到 `session_attached` 声明支持 `audio_hold` 后，通过 `media.configure` 发送 `audio_hold: true`。自有客户端只有在支持以下行为时才应开启。收到 `response.audio.hold` 时暂停对应 `run_id` 的输出，保持麦克风采集。收到 `response.audio.release` 时从暂停位置续播，收到 `response.audio.stop` 时丢弃余音。每块音频实际播完才发送回执。未协商的客户端在流式模式下使用较短的服务端缓冲。
- **等待与费用**。识别期间可以预先连接阶跃，每通电话最多保留一个空闲连接。合成不稳定时，起播前会短暂等待音频积累。另开 `LIVE_EARLY_TTS=1` 后，每次符合条件的 gated 草稿最多提前送出首个分句，废弃的合成也可能计费。仅当识别定稿命中草稿且播报文字、音色和输出设置一致时才复用。提前合成默认关闭。
- **诊断**。开启 `LIVE_VOICE_TIMING=1` 后，用量日志会增加有条数上限的耗时与原因记录。`stepTimings[].waitMs` 是等待连接就绪的时间，`afterTextMs` 是提交文字到收到首包的时间，`maxGapMs` 和 `endWaitMs` 分别记录最大包间隔与末包后的等待。对比 `earlyTtsAttempts` 和 `earlyTtsHits` 可检查无效合成。阶跃按每百万加权字符 95 元估算，包含废弃的提前合成，实际费用以账单为准。
- **兼容性**。阶跃使用服务端固定音色，不支持通话中切换音色、语速和音量。原始音频为 24 kHz PCM，按会话协商的采样率输出。默认供应商和推测设置保持原样。

---

## 本地显卡部署（全离线 SGLang & Colab 快速演示）

### 方式一：SGLang 严格断网生产部署（`LIVE_LLM_PROFILE=sglang`，100% 离线）

适用于已预先下载本地权重的单张 24GB–48GB 显卡（NVIDIA / AMD ROCm）严格内网或离线环境：

```bash
# 1. 启动本地 SGLang 推理服务（严格离线）
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -m sglang.launch_server \
  --model-path /models/Qwen2.5-14B-Instruct \
  --host 127.0.0.1 --port 30000 --tool-call-parser qwen

# 2. 启动本地 CPU 语音识别与 Qwen3-TTS 语音合成服务
python3 local/asr_server.py --model-dir /models/sherpa-onnx-streaming-paraformer-bilingual-zh-en --port 6006 &
python3 local/qwen_tts_server.py --port 6007 &

# 3. 以严格离线档案启动 Vivic Live（自动探测模型与本地 TTS 服务、禁用联网搜索）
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
# 启动后浏览器打开 http://127.0.0.1:18790/demo（底部按实测服务展示本地推理配置，支持 0.5x-2.0x 语速、音量与暂停续播）
```

仓库 `local/voices/` 已附带两条 10 秒合成示例参考音（清晰女声、温暖男声），下载即可体验本地克隆效果。完整配置说明与超时/工具降级细节见 [`docs/local-inference.md`](./docs/local-inference.md)。

### 方式二：Google Colab 云显卡快速一键体验（`quick_live_boot.py`）

若在全新的 Google Colab GPU 实例中快速体验整套本地栈（联网下载权重并自动拉起 Paraformer 识别 + Qwen3-TTS 流式合成 + Ollama + `/demo` 交互台与公网 HTTPS 隧道，约 90 秒就绪）：

```bash
python3 quick_live_boot.py
```

---

## 自动化测试

```bash
npm run typecheck   # TypeScript 类型检查
npm test            # 全量单元与集成测试
```

## 开源协议

Vivic Live 采用 [PolyForm Noncommercial License 1.0.0](./LICENSE)，允许个人学习、研究等非商业用途，禁止商用。
