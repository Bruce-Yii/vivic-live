# Vivic Live 本地推理与断网部署指南（SGLang）

本文档说明如何只改环境变量，把 `vivic-live` 从线上云服务切换成本地 SGLang 推理与本地语音链路，满足全断网环境（如 Build on SGLang 黑客松单张 AMD 48G 显卡）和 Vivic 本地版部署需求。

---

## 1. 文字架构图

在 `LIVE_LLM_PROFILE=sglang` 的默认配置下，所有音频识别、对话推理、工具调用、语音合成与长期记忆均在单机或局域网闭环内完成，不向公网发起任何连接：

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ 客户端（手机 App / OpenClaw vivic-voice 插件 / 本地浏览器测试页）          │
└───────────────────┬───────────────────────────────────▲───────────────────┘
                    │ 上行 16kHz PCM16 + 控制 JSON       │ 下行 PCM16 音频块 + 字幕/卡片/板书事件
                    │ (WS/WSS /v1/realtime)             │ (提前约 500ms 节流下发，支持随时打断)
┌───────────────────▼───────────────────────────────────┴───────────────────┐
│                          vivic-live                              │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │ RealtimeSession (src/session.ts) + 打断与回声过滤 (src/turn.ts)      │  │
│  │  - 能量 VAD 软暂停 -> 流式识别部分结果判定打断 / 附和词 / 自回声     │  │
│  │  - MarkExtractor 剥离 [cue:...] 板书标记 -> SentenceChunker 切句    │  │
│  │  - 工具调度：show_card / 服务端离线文件委派                         │  │
│  └────────┬──────────────────────────────┬─────────────────────┬───────┘  │
│           │                              │                     │          │
│           ▼                              ▼                     ▼          │
│  LocalStreamingAsr              LlmProvider (llm.ts)     synthesizeLocal  │
│  (localSpeech.ts)               - 档案: sglang           (localSpeech.ts) │
│  - 断线重连 + 2s 音频回放       - 启动探测 /v1/models    - 按句流式拉取   │
│                                 - 首字/总请求/空闲超时    - 2 字节对齐    │
│                                 - 工具调用自动降级                        │
│                                          │                                │
│                                 Store (src/store.ts)                      │
│                                 - 本地 SQLite: 租户密钥 / 用量 / 长期记忆  │
└───────────┬──────────────────────────────┬─────────────────────┬──────────┘
            │ WS 二进制 PCM16               │ HTTP SSE            │ HTTP POST /tts
            │ LOCAL_ASR_URL                │ LIVE_LLM_BASE_URL   │ LOCAL_TTS_URL
            │ (默认 127.0.0.1:6006)        │ (默认 :30000/v1)    │ (默认 127.0.0.1:6007)
┌───────────▼───────────┐    ┌─────────────▼─────────────┐    ┌──▼──────────────────┐
│ local/asr_server.py   │    │      SGLang Server        │    │ local/tts_server.py │
│ sherpa-onnx           │    │ 单张 AMD 48G GPU (ROCm)   │    │ sherpa-onnx         │
│ 流式 Paraformer (CPU) │    │ /v1/models                │    │ Kokoro / Matcha     │
│                       │    │ /v1/chat/completions      │    │ 流式 PCM16 (CPU)    │
└───────────────────────┘    └───────────────────────────┘    └─────────────────────┘
  ================ 整虚线框外无任何公网 DNS / HTTP / WebSocket 请求 ================
```

---

## 2. 三种推理后端档案与配置示例

`src/config.ts` 通过 `LIVE_LLM_PROFILE` 提供三种明确的推理后端档案。不配置 `LIVE_LLM_PROFILE` 时保持原有自动推断逻辑，线上现有部署无需改动任何配置。

### 档案一：`deepseek`（默认现状，线上云服务）

不设 `LIVE_LLM_PROFILE` 且 `LIVE_LLM_BASE_URL` 未改（或地址含 `deepseek`）时自动选中；也可显式指定（例如经自建网关转发 DeepSeek 时保留默认模型与禁思考参数）。

```sh
# 线上默认配置（LIVE_LLM_PROFILE 不填即默认 deepseek）
LIVE_LLM_PROFILE=deepseek
DEEPSEEK_API_KEY=sk-xxxx
VOLC_API_KEY=volc-xxxx
LIVE_API_KEYS=dl_client_key_1
```

默认行为：
- `baseUrl`：`https://api.deepseek.com`
- `model`：`deepseek-flash`
- `extraBody`：`{"thinking":{"type":"disabled"}}`
- `toolMode`：`native`（原生 OpenAI `tools` 字段）
- 语音与搜索：火山引擎流式 ASR/TTS，DeepSeek 搜索与网页抓取可用。

### 档案二：`openai-compatible`（通用 OpenAI 兼容接口）

适合接入 OpenAI、vLLM、Ollama、llama.cpp 或第三方兼容网关。当 `LIVE_LLM_BASE_URL` 指向非 DeepSeek 地址且未设 `LIVE_LLM_PROFILE` 时也会自动归入此档案。回环地址（`127.0.0.1` / `localhost` / `::1`）允许无密钥启动，显式选择此档案时，远程地址必须提供 `LIVE_LLM_API_KEY`。只有沿用自动推断或显式选择 `deepseek` 时，模型请求才会回退使用 `DEEPSEEK_API_KEY`。

```sh
LIVE_LLM_PROFILE=openai-compatible
LIVE_LLM_BASE_URL=http://127.0.0.1:8000/v1
LIVE_LLM_MODEL=Qwen2.5-14B-Instruct
# 本机回环地址可省略 LIVE_LLM_API_KEY；远程接口必填
# LIVE_LLM_API_KEY=sk-xxxx
LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS=15000
LIVE_LLM_REQUEST_TIMEOUT_MS=60000
LIVE_LLM_TOOL_MODE=auto
```

### 档案三：`sglang`（本地 SGLang 断网全双工档案）

专为本地 SGLang 与离线比赛环境设计，只需改这一组环境变量即可全链路本地运行：

```sh
LIVE_LLM_PROFILE=sglang
LIVE_LLM_BASE_URL=http://127.0.0.1:30000/v1
# 清空云端模型名，启动时请求 GET /v1/models 选择本机模型
LIVE_LLM_MODEL=
# LIVE_LLM_API_KEY 留空即可（无密钥时不发送 Authorization 请求头）

# 超时保护（毫秒，设为 0 可关闭对应超时）
LIVE_LLM_FIRST_TOKEN_TIMEOUT_MS=15000
LIVE_LLM_REQUEST_TIMEOUT_MS=60000
LIVE_LLM_IDLE_TIMEOUT_MS=20000

# 工具调用降级：auto（默认，先试原生，失败一次自动降级并记日志）| prompt | native | off
LIVE_LLM_TOOL_MODE=auto
LIVE_LLM_TOOL_FALLBACK=prompt
# 默认禁用客户端工具与客户端委派。确认宿主机、插件及其模型全部离线后才可设为 1
LIVE_OFFLINE_ALLOW_CLIENT_TOOLS=0

# 若跑 Qwen3 系列模型，建议在请求体里关掉思考链，避免拖慢首字延迟：
# LIVE_LLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'

# 本地语音与搜索设置（显式覆盖 .env 中可能残留的云端配置）
LIVE_ASR_PROVIDER=local
LIVE_TTS_PROVIDER=local
LIVE_TTS_SPEAKER=0
LIVE_SEARCH_PROVIDER=off
LOCAL_ASR_URL=ws://127.0.0.1:6006
LOCAL_TTS_URL=http://127.0.0.1:6007

# 本机开发免鉴权（仅绑 127.0.0.1 时可用）或设置正式本地密钥
LIVE_DEV_OPEN=1
# LIVE_API_KEYS=local-hackathon-key
```

`sglang` 档案内置行为说明：
1. **无密钥直连**：无论绑定本机 `127.0.0.1` 还是比赛局域网内推理机地址，均允许不配 `LIVE_LLM_API_KEY`；无密钥时请求不附带 `Authorization` 头。
2. **启动自动探测模型**：服务启动时自动请求 `GET /v1/models` 获取当前加载的模型 ID；若 SGLang 还在加载权重尚未就绪，服务会打印中文告警并继续监听，在首通电话第一次请求时自动重试探测并缓存模型名。
3. **工具调用自动降级**。默认 `LIVE_LLM_TOOL_MODE=auto`。遇到明确指向工具或模板不兼容的错误（如 HTTP 400/422 提示缺少解析器），或 HTTP 501 时，会按 `LIVE_LLM_TOOL_FALLBACK` 降级并记住选择。模型在成功响应里以 `<tool_call>...</tool_call>` 返回调用时，默认按提示词模式解析，标签和参数从语音中剥离。降级目标设为 `off` 时，本次文本调用也会丢弃。普通上下文超长错误会返回给调用方。小模型可用 `LIVE_LLM_TOOL_MODE=off` 直接关闭工具。
4. **离线连接**。服务忽略环境里残留的 `DEEPSEEK_API_KEY` 与 `VOLC_API_KEY`，跳过火山 TTS 预热，关闭联网搜索与网页抓取。模型探测、对话和本地语音合成请求均拒绝 HTTP 重定向。配置了云端语音或搜索提供方时，服务会在启动时报错。
5. **离线工具**。默认忽略 `session.update` 传入的工具（包括 `openclaw_agent_consult`）。请求 `delegation.type="client"` 时，会话回报 `delegation="none"`。模型仍可显示卡片，全功能会话可用 `delegation.type="server"` 启用本地后台执行器，读取附件、统计 CSV 和生成文件。只有确认宿主机上的 OpenClaw、模型及插件均已全离线，才可显式设置 `LIVE_OFFLINE_ALLOW_CLIENT_TOOLS=1`，允许向客户端派发工具参数和委派上下文。

---

## 3. SGLang 与本地语音启动命令示例

### 3.1 启动 SGLang（单张 AMD 48G 显卡 / ROCm 离线环境）

断网前请先把模型权重完整下载到本机目录（如 `/models/Qwen2.5-14B-Instruct`），切勿在断网后传 HuggingFace 在线仓库名。

```sh
# 强制离线，禁止 huggingface_hub / transformers 联网检查更新
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HIP_VISIBLE_DEVICES=0

# 启动 SGLang OpenAI 兼容服务（端口 30000；需 SGLang ≥ 0.5.4 或 1.0+）
python3 -m sglang.launch_server \
  --model-path /models/Qwen2.5-14B-Instruct \
  --host 127.0.0.1 \
  --port 30000 \
  --tp 1 \
  --dtype bfloat16 \
  --context-length 16384 \
  --mem-fraction-static 0.82 \
  --tool-call-parser qwen
# 注：若机器预装旧版 SGLang（≤ 0.5.3，尚无 qwen 解析器），把最后一行改为 --tool-call-parser qwen25
```

补充说明：
- 如果使用 Docker 跑 ROCm 版 SGLang（镜像标签如 `lmsysorg/sglang:latest-rocm`，具体 tag 名称属**推测**，以比赛机器预装或赛前拉取核实的镜像为准），需映射 `--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --network=host` 并挂载本地 `/models` 目录。
- 上述 `--tool-call-parser qwen` 适用于 SGLang **0.5.4 及以上版本（含 1.0+）**；若预装镜像为 **0.5.3 及更早版本**（仅支持 `qwen25`、尚未新增 `qwen`），需改传 `--tool-call-parser qwen25`。具体可用解析器以所用镜像内 `python3 -m sglang.launch_server --help` 列出的选项为准。
- 如果忘记加 `--tool-call-parser` 或所选模型没有现成解析器，去掉 `--tool-call-parser` 也能跑——`vivic-live` 的 `sglang` 档案会在首次工具调用时自动降级到提示词约束模式。
- 启动后可用一条命令确认就绪：
  ```sh
  curl -s http://127.0.0.1:30000/v1/models
  ```

### 3.2 启动本地流式 ASR 与本地流式 TTS（CPU 运行，不抢显卡显存）

`local/asr_server.py` 与 `local/tts_server.py` 默认使用 `sherpa-onnx` 在 CPU 上跑，把整张 48G 显卡留给 SGLang：

```sh
# 终端 1：流式语音识别（默认 127.0.0.1:6006）
python3 local/asr_server.py \
  --model-dir /models/sherpa-onnx-streaming-paraformer-bilingual-zh-en \
  --host 127.0.0.1 \
  --port 6006 \
  --threads 4

# 终端 2：流式语音合成（默认 127.0.0.1:6007，支持 kokoro-multi-lang-v1_1 或 matcha-icefall-zh-baker）
python3 local/tts_server.py \
  --model-dir /models/kokoro-multi-lang-v1_1 \
  --host 127.0.0.1 \
  --port 6007 \
  --threads 6
```

### 3.3 启动 `vivic-live`

```sh
# 从 vivic-live 仓库根目录启动（显式覆盖 .env 中可能残留的云端模型、语音和搜索配置）
LIVE_LLM_PROFILE=sglang LIVE_LLM_BASE_URL=http://127.0.0.1:30000/v1 LIVE_LLM_MODEL= LIVE_ASR_PROVIDER=local LIVE_LOCAL_ASR_ENGINE="Sherpa-ONNX · Paraformer" LIVE_TTS_PROVIDER=local LIVE_TTS_SPEAKER=0 LIVE_SEARCH_PROVIDER=off LIVE_DEV_OPEN=1 npm start
```

### 3.4 本地播控能力、音色稳定参数与真实配置栏探测

- **播控对齐（`0.5×–2.0×` 语速、音量、暂停与零大模型续播）**：
  - 本地语音服务（`local/qwen_tts_server.py` 与 `local/tts_server.py` 均支持）接收 `speed`（`0.5–2.0`）与 `volume_db`（接口范围 `-20..16 dB`，前端按钮与语音快控步进范围 `-18..16 dB`，正增益内置软限幅防削波）。
  - 支持 `playback.pause` / `playback.resume`（含口头“暂停一下 / 继续说”），续播直接本地合成未播完部分，不重新请求大模型；播报中点击调速/调音量会以 `immediate: true` 当场截断并按新参数重播未听完的文本。
- **Qwen3-TTS 音色稳定参数（`local/qwen_tts_server.py`）**：
  - `--temperature` / `TTS_TEMPERATURE`（默认 `0.55`）降低逐句采样漂移，配合 `--seed`（未指定时按说话人编号固定确定性种子）、句首静音裁剪、全音色流式 WSOLA 变速与响度归一。
- **`/demo` 底部“100% 本地推理”配置栏（只显示真实探测到的项，未探测到的留空）**：
  - LLM 名称来自 `/v1/models` 探测或 `LIVE_LLM_MODEL`；
  - 本地 TTS 名称与 GPU 型号在启动时自动向 `LOCAL_TTS_URL/health` 读取（`qwen_tts_server.py` 上报 CUDA GPU 型号与模型名，`tts_server.py` 上报 `Kokoro TTS` / `Matcha TTS`），可用 `LIVE_LOCAL_TTS_NAME`、`LIVE_LOCAL_GPU_NAME` 显式覆盖；
  - 本地 ASR 名称通过 `LIVE_LOCAL_ASR_ENGINE` 声明（如 `Sherpa-ONNX · Paraformer` 或 `qwen`，不设则不显示）。

---

## 4. 单卡 AMD 48G 模型与量化建议

实时全双工语音对模型的核心要求是：**首字延迟（TTFT）低于 300–500ms、中文口语自然简短、工具 JSON 稳定、绝不先吐一大段思考过程**。

由于比赛现场单张 AMD 48G 显卡的具体架构可能不同（常见为 Radeon PRO W7900 48GB RDNA3 `gfx1100`，或云端切分的 Instinct 计算卡，具体卡型在未拿到机器前属**推测**），而 AMD ROCm 上许多专为英伟达编写的 Marlin / CUDA INT4 算子不可用，建议赛前准备“一主一备”两套权重：

### 推荐方案对比

| 优先级 | 模型建议 | 精度 / 量化 | 权重显存估算 | 适用性说明 |
| --- | --- | --- | --- | --- |
| **首选保底（最稳）** | **Qwen2.5-14B-Instruct** 或 **Qwen3-14B** | **BF16 / FP16** | 约 28–29 GB | **强烈推荐先跑通这档**。完全不依赖特定量化算子，ROCm 原生 `bfloat16` 最稳；48G 显存剩余约 15–18 GB 足够支撑 16K 上下文与多轮并发，首字快，中文口语和工具调用都很扎实。跑 Qwen3 时务必通过 `LIVE_LLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'` 关掉思考。 |
| **高智商冲刺（需实测算子）** | **Qwen2.5-32B-Instruct** 或 **Qwen3-32B** | **AWQ / GPTQ INT4** | 约 18–20 GB | 复杂指令遵循和卡片结构化输出上限更高，48G 显存装 4-bit 权重加 KV Cache 绰绰有余。但 SGLang 在不同 AMD ROCm 架构（尤其 RDNA3 `gfx1100`）上的 INT4 Triton/hipBLAS 反量化核兼容性与实际解码吞吐存在差异（**推测**），务必在目标卡上实测首字延迟后再决定是否替换 14B BF16。 |
| **高吞吐 MoE 备选（需实测）** | **Qwen3-30B-A3B-Instruct** | **INT8 / INT4**（若为支持原生 FP8 的 CDNA3 卡可用 **FP8**，**推测**） | INT4 约 16–18 GB；8-bit 约 31–33 GB（**推测**） | 总参数 30B、每次推理仅激活 3B，理论上语音首字和流式吐字速度远快于 32B 稠密模型（**推测**）；但 MoE 量化算子在具体 ROCm 版本上的支持度需现场验证（**推测**）。 |
| **同卡多服务兜底** | **Qwen2.5-7B-Instruct** 或 **Qwen3-8B** | **BF16** | 约 15–16 GB | 如果现场需要在同一张 48G 显卡上同时跑 GPU 版语音合成/识别或视觉模型，7B/8B BF16 可留出近 30 GB 显存；简单问答够用，多工具复杂卡片准确率弱于 14B，若工具不稳可配 `LIVE_LLM_TOOL_MODE=prompt` 或 `off`。 |

量化避坑提示：
- **不要盲目选 FP8**：FP8 硬件加速需要特定架构支持（如 AMD CDNA3；Radeon PRO W7900 等 RDNA3 架构通常没有原生 FP8 矩阵核，**推测**），不支持时启动会报错或退回慢速模拟。
- **实时语音务必关思考**：DeepSeek-R1 蒸馏版或默认开启 `<think>` 的 Qwen3 模型若不关思考，每次说话前先生成几百字思考会导致严重冷场，甚至把思考内容念出来。优先选非推理 Instruct 模型，或通过 `chat_template_kwargs` 关闭思考。

---

## 5. 断网检查清单

### 5.1 断网前准备清单（联网阶段完成）

- [ ] **SGLang 镜像与运行环境就绪**：确认 `python3 -m sglang.launch_server --help` 可直接运行，ROCm 驱动（`rocm-smi`）能识别到 48G 显卡。
- [ ] **LLM 权重完整落盘**：模型目录内含完整的 `config.json`、`tokenizer.json`、`tokenizer_config.json` 与全部 `.safetensors` 分片。
- [ ] **本地语音环境与模型落盘**：Python 虚拟环境已装好 `sherpa-onnx`、`numpy`、`websockets`；已下载流式识别模型 `sherpa-onnx-streaming-paraformer-bilingual-zh-en` 和合成模型 `kokoro-multi-lang-v1_1`（或 `matcha-icefall-zh-baker` + `vocos-22khz-univ.onnx`）。
- [ ] **使用 Qwen3-TTS 预设音色或本人复刻时**：提前准备与机器匹配的 PyTorch、SoX、NumPy、SciPy、SoundFile，以及 `faster-qwen3-tts` 与兼容的 Transformers（或 `qwen-tts` 原生后端及其匹配依赖）。将 `Qwen3-TTS-12Hz-1.7B-CustomVoice`（内置说话人）和 `Qwen3-TTS-12Hz-1.7B-Base`（参考音色与本人复刻）完整模型目录、分词器及语音编解码权重放到本地，保留仓库 `local/voices` 的清单和参考音频。在离线环境以 `python3 local/qwen_tts_server.py --model /models/Qwen3-TTS-12Hz-1.7B-CustomVoice --clone-model /models/Qwen3-TTS-12Hz-1.7B-Base --port 6007` 替代该端口的 sherpa 合成服务，用预设音色和复刻音色各合成一句。
- [ ] **Node 依赖已安装**：`node_modules`（`ws` 等）及仓库所需依赖均已本地安装完毕，无需再跑 `npm install`。

### 5.2 拔网线后逐项核验清单

- [ ] **SGLang 离线环境变量已设**：`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，`--model-path` 指向本地绝对路径，访问 `http://127.0.0.1:30000/v1/models` 返回 200 与模型名。
- [ ] **本地 ASR / TTS 健康检查通过**：`asr_server.py` 监听 `127.0.0.1:6006`；请求 `curl http://127.0.0.1:6007/health` 返回 `{"ok":true,...}`。
- [ ] **`vivic-live` 启用 `sglang` 档案**：启动日志显示 `profile=sglang, asr=local, tts=local, search=off` 且打印出 `[sglang] 已探测本地模型：...`。
- [ ] **确认本服务零外网请求**（`sglang` 档案已在代码层切断以下历史外网点）：
  - 火山 TTS 会话预热（`warmTts` 仅在 `tts.provider === 'volc'` 时执行，`local` 模式不再连接 `openspeech.bytedance.com`）。
  - DeepSeek 工具接口（`sglang` 档案强制清空 `deepseek.apiKey`，不调用 DeepSeek ASR / TTS / Search / Fetch）。
  - 内置联网搜索与网页抓取（`search.provider` 固定为 `off`，实时会话不挂载 `web_search`，后台委派 `runAgent` 自动隐藏并拦截 `web_search` 与 `open_url`）。
  - 长期记忆提炼（`memory_scope=user` 时复用本地 `cfg.llm` SGLang 接口并写入本地 SQLite，不连云端模型）。
- [ ] **检查整套系统中仍可能触发外网的周边模块**（不在 `vivic-live` 推理层内部，联调时需同步改配置）：
  1. **`plugins/voice` 客户端插件配置**：服务端使用 `PUBLIC_BASE_URL` 生成试用连接地址；`vt_` 开头的安装试用凭证还受客户端的可信域名限制。本地断网联调时，必须在网关配置或环境变量设置 `VIVIC_VOICE_URL=ws://127.0.0.1:18790/v1/realtime`（局域网跨机用 `wss://`）并配置本机正式密钥 `VIVIC_VOICE_KEY`（与 `LIVE_API_KEYS` 一致）。
  2. **`vivic-live` 试用领券接口返回字段**：`/v1/trial/token` 与 `/v1/trial/install` 响应里的 `url` 均由 `PUBLIC_BASE_URL` 生成，未设置时指向本机回环地址及 `PORT`。离线部署可直接配 `LIVE_API_KEYS` 或本机 `LIVE_DEV_OPEN=1`。
  3. **OpenClaw 主网关侧模型与面板刷新**：如果手机或大屏同时使用文字聊天、显式放开后的客户端工具与委派，或 `vivic-space` 的网页来源定时刷新（`refresh.source.type="url"`），OpenClaw 网关本身若仍指向云端 ChatGPT / Kimi / DeepSeek 接口或公网 URL，会在 `vivic-live` 之外产生外网请求，需在 OpenClaw 配置中同步切到本地 SGLang 地址并停用公网面板刷新源。
