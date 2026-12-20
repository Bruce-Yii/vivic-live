# Duplex Live 与 MOSS-Live 1.0 功能对照（2026-11-20）

依据：MOSS 官方接口参考 `docs/reference/moss-live-realtime-api.txt`、场景指南、官方博客。

## 已具备

| 能力 | MOSS 协议 | 我们 |
|---|---|---|
| 全双工：边说边听、随时打断 | input.speech.* / response.audio.stop / interrupted | ✅ 停播约 0.9 s（MOSS 约 0.6 s） |
| 附和不打断、回声过滤 | 模型语义判断 | ✅ 规则 + 回声比对 |
| 打断后按实际播放截断上下文 | playback.* 回执 | ✅ |
| 实时字幕 | input/output.transcript.* | ✅（无 revised） |
| 人设、会话指令 | session.update persona / instructions | ✅ |
| 自定义工具：同步 / 异步查询 / 异步办事 | tools + execution_mode | ✅ |
| 应用自己的后台（client 委派） | session.delegation.created + commentary/thinking/instructions.append | ✅ |
| 平台托管后台（server 委派） | MOSS 沙箱：CSV 分析、会议整理、简单联网搜索、文件 | ✅ 联网搜索、读网页、读文件、表格统计、写交付文件（`src/sandbox/agent.ts`）；浏览器真实办事交给 client 委派 |
| 音色切换 | change_voice | ✅ 火山音色 |
| 音量、语速 | media.output.configure | ✅ |
| 时区 | client_context.update | ✅（位置未用） |
| 播放回执由服务端代确认 | playback=server | ✅ |
| 会话内上下文 | 会话记忆 | ✅ 最近 40 条，工具结果保留 |
| 内置联网搜索 | web_search | ✅ 工具 `web_search`，搜索服务按 `LIVE_SEARCH_PROVIDER` 选 |

## 缺少（按对 Vivic 的重要性排序）

| 能力 | 说明 | 补法 |
|---|---|---|
| 摄像头 / 屏幕画面 | tagged-v1 视频帧 | 抽帧交给视觉模型（豆包视觉 / Qwen-VL），结果作为上下文 |
| 多人场景"不是对我说的话不接" | 语义判断 | 让模型输出"无需回应"标记，或加小模型判断 |
| 同声传译模式 | 独立模式 | ASR + 翻译 + TTS，级联天然适合 |
| 会话恢复 session_id | 断线重连接着聊 | 会话状态短期保存 |
| Opus / MP3 下行 | 省带宽 | 服务端编码 |
| 异步任务改参/取消 | session.tool_task.revise/cancel | 补协议 |
| 声音复刻 | 克隆音色 | 火山声音复刻 2.0 已有接口 |

## 结论

- 对 Vivic Core：Core 用到的协议面（attach、persona+tools、client 委派、commentary、函数调用、播放回执）全部覆盖，可以直接改地址替换；还需要在 Core 上做一次真机联调。
- 对外当通用 MOSS 平替：核心的语音对话 + 工具 + 后台任务已具备，约七成功能；差距主要在视频输入和"语义级"的打断判断（长期记忆已有：URL 带 `user` 并选 `memory_scope=user`）。
- 体验差距：开口和打断各慢约 0.3–1 s，本地部署（大模型 + TTS 本地化）有望追平。
