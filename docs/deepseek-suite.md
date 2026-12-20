# DeepSeek 全家桶 API 评估（2026-11-20）

DeepSeek 于 2026-11-13 开放了"全家桶应用 API"，用同一个 DeepSeek Key 就能调用：Search、Fetch、OCR、ASR、TTS，对话接口也内置了 `deepseek_web_search` 和 `deepseek_read_url` 两个工具。
文档：https://api-docs.deepseek.com/zh-cn/news/news261113

## 实测（本机 → api.deepseek.com，现有 Key 直接可用）

| 能力 | DeepSeek | 现方案（火山） |
|---|---|---|
| 搜索 | 455 ms，自研引擎，返回长摘要、日期、权威度 | 原先用免 Key 的 Bing 抓取 |
| 读网页 | 80 ms 起，返回 Markdown，在 DeepSeek 服务端抓取，我们这边没有 SSRF 风险 | 本地抓取（带 SSRF 防护） |
| 语音识别 | **只能整句上传，没有流式**：句尾到出字 1.0–1.4 s；一个 4 s 的句子要 0.7–0.9 s | 流式：句尾到出字 0.43–0.53 s |
| 语音合成 | 首包 0.76–1.3 s，24 kHz，只有 2 个音色（海星、暗潮），不能调语速 | 首包约 0.42 s，48 kHz，音色多，可调语速和音量 |

### 端到端（probes/e2e.ts，同一段真人录音）

| 指标 | 火山 ASR + 火山 TTS | DeepSeek ASR + DeepSeek TTS |
|---|---|---|
| 说完到出字 | 0.43–0.53 s | 0.98–1.41 s |
| 说完到第一声 | 1.5–1.8 s | 2.5–3.1 s |
| 打断后停播 | 0.89 s | 1.42–1.52 s |
| 打断识别、工具调用、续答 | ✅ | ✅ |

## 价格

| 项目 | DeepSeek | 火山 / 其他 |
|---|---|---|
| ASR | 0.78 元/小时（目前 5 折：0.39） | 流式 2.0：1 元/小时 |
| TTS | 3 元/万计费字符，**一个汉字算 2 个字符**，即 6 元/万汉字（目前 5 折：3 元） | 3 元/万字 |
| 搜索 | 5 元/千次（0.005 元/次）；对话里由服务端自动搜索的部分只收 token 费用 | 博查约 0.036 元/次 |
| 读网页 | 5 元/千次 | — |

折算成每分钟对话（大模型费用相同）：

- **ASR**：DeepSeek 只对说话片段计费，比火山按整段音频流计费更省，但差额每分钟不到 1 分钱。
- **TTS**：DeepSeek 的折扣价和火山持平，原价是火山的 2 倍。TTS 是成本大头。
- **结论**：全换成 DeepSeek 并不更便宜。折扣期内价格和火山差不多，恢复原价后每分钟约贵 0.03–0.04 元。

## 结论与当前接法

- **搜索、读网页**：已默认切到 DeepSeek。前台语音的 `web_search` 和后台代理的 `web_search`、`open_url` 都走它，比免费的 Bing 抓取稳定得多，也便宜（0.005 元/次）。
- **ASR、TTS**：做成了可切换选项。默认仍用火山，因为它的延迟和打断体验明显更好。DeepSeek 的 ASR 没有流式，这是硬伤：说完到出字慢约 0.6 s，打断也慢约 0.5 s。
- **"一个 DeepSeek 搞定全部"**：功能上可行，已经跑通。代价是延迟明显变差，可选音色也少。它适合想只开一个账号、对延迟不敏感的客户。

## 怎么切换

- 测试台：在"音色"里选 DeepSeek 海星或暗潮，在"语音识别"里选 DeepSeek。选择会记住。
- 接入方：在 `attach_session` 里传 `asr_provider: "deepseek"`（这是我们加的扩展字段，MOSS 客户端不传，不受影响），再用 `change_voice` 选 `stella` 或 `tide`。
- 全局默认：环境变量 `LIVE_ASR_PROVIDER=deepseek`、`LIVE_TTS_PROVIDER=deepseek`；`LIVE_SEARCH_PROVIDER=bing|bocha|tavily|deepseek`。

## 实现说明

- `src/providers/deepseekAsr.ts`：用本地能量 VAD 切句，按句上传 WAV。助手说话时每 0.7 s 发一次截至当前的录音，拿到中间结果，供打断判断用；助手不说话时不发，因为这部分也计费。
- `src/providers/deepseekTts.ts`：HTTP 流式返回 24 kHz 音频，在我们这边重采样到客户端要的采样率。
- 音色对比样本：`recordings/音色对比/`，同一句话。
