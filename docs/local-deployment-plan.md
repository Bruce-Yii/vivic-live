# 全本地部署方案（8 卡测试）

目标：把 Duplex Live 的三个云端零件全部换成本地开源模型，对外仍是 MOSS-Live 兼容的 `/v1/realtime`，
打断、附和不打断、回声过滤、工具调用、后台委派这些能力全部保留（它们在我们的服务层，不依赖云厂商）。
同时跑一个开源端到端全双工模型做对照。

## 组件选型

| 环节 | 首选 | 备选 | 理由 |
|---|---|---|---|
| 流式识别 | FunASR 2pass：Paraformer-zh-streaming 出实时字幕 + 离线 Paraformer/SenseVoice 出终稿，自带 VAD 和标点 | Qwen3-ASR-1.7B（更准，但流式用约 2 s 分块，延迟高，适合做终稿复核） | 中文流式最成熟，220M 参数，自带 WebSocket 服务 |
| 对话模型 | vLLM 部署 Qwen3-30B-A3B-Instruct（MoE，激活 3B，首 token 快，工具调用好） | Qwen3-32B（稠密，更稳）；届时更新的 Qwen 版本 | vLLM 提供 OpenAI 兼容接口，我们的 `llm.ts` 改个地址就能用 |
| 语音合成 | CosyVoice 3（0.5B，Apache-2.0，官方称首包约 150 ms，支持文本流式输入，可用 vLLM 加速） | Qwen3-TTS（vLLM-Omni，调优后首包约 100–160 ms） | 中文音质与延迟兼顾，支持音色克隆 |
| 端到端对照 | MiniCPM-o 4.5（9B，Apache-2.0，原生全双工） | Qwen3-Omni-30B-A3B（Thinker-Talker） | 看开源端到端离 MOSS 还有多远 |

## 实际设备：NVIDIA GB10（DGX Spark 同款芯片）单机

用户说明明天的设备是"英伟达 Spark、约 60 GB 内存"的笔记本，按 GB10 估算：CPU 与 GPU 共享统一内存，
带宽约 273 GB/s，ARM64（aarch64）+ Blackwell。要点：

- 内存够放下整套：Qwen3-30B-A3B 4bit 约 17 GB，FunASR 约 2 GB，CosyVoice 3 约 4 GB，MiniCPM-o 4.5 4bit 约 6 GB，合计约 30 GB。
- 对话模型单路解码约 50–85 token/s（第三方实测，4bit + vLLM），语音对话每秒只需十几个 token，足够；首 token 预计 0.1–0.3 s。
- 风险在环境：aarch64 + Blackwell 上部分 Python 包（onnxruntime-gpu、CosyVoice 依赖）可能要自己编译。优先用 NVIDIA 官方 DGX Spark 的 vLLM 容器，FunASR/CosyVoice 用 Docker 隔离。
- 定位是演示和效果对比，能撑少量并发，不是生产容量。

## 8 卡分配（备用：如果之后有 8 卡服务器）

| 卡 | 服务 |
|---|---|
| 0–1 | vLLM：Qwen3-30B-A3B（张量并行 2） |
| 2 | FunASR 2pass（在线 + 离线 + VAD + 标点） |
| 3 | CosyVoice 3（vLLM 加速） |
| 4 | Qwen3-ASR-1.7B（终稿复核 / 对比） |
| 5 | MiniCPM-o 4.5（端到端对照） |
| 6–7 | 备用：Qwen3-32B 或 Qwen3-Omni，对比更大的模型 |

## 预期延迟（待实测）

| 指标 | 云端级联（今天实测） | 本地级联（预计） | MOSS-Live |
|---|---|---|---|
| 说完 → 识别终稿 | 0.26–0.49 s | 0.2–0.4 s | 0.38–0.48 s |
| 大模型首 token | 0.6–1.0 s | 0.1–0.2 s | — |
| 合成首包 | 0.5 s | 0.15 s | — |
| 说完 → 开口 | 1.0–1.5 s | **0.5–0.8 s** | 0.84 s |
| 打断 → 停播 | 0.92 s | 0.6–0.8 s | 0.62 s |

本地最大的收益在大模型和合成两段：没有公网往返，首 token 和首包都快很多。

## 今晚要做的代码准备

1. 识别、合成改成可替换的接口：现有火山实现保留，新增 FunASR、CosyVoice 适配器，配置切换。
2. 一键部署脚本（每个模型一条命令启动、健康检查），以及模型下载清单（Hugging Face / ModelScope）。
3. 把 `probes/e2e.ts` 扩成对照测试：同一段语音依次测本地级联、云端级联、MOSS、MiniCPM-o，输出一张对比表。

## 明天需要确认

- 显卡型号和显存、CUDA 版本、操作系统；能否联网下载模型（约 60–100 GB）。
- 机器能否开放一个端口，或从这台 Mac / 服务器能 SSH 过去。
- 能用多久（决定测几组对比）。
