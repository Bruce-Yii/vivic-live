# Vivic Live 视频通话与实时数字人接入指南

Vivic Live 现提供旁路式视频通话模式（默认关闭，对现有 `/v1/realtime` 与 MOSS-Live 客户端零影响）。

## 1. 页面入口与演示模式

- **视频通话页**：`GET /video`（手机 9:16 全出血，桌面端居中 9:16 视频通话窗；主画布统一 `576×1024` 9:16 内部分辨率，与 9:16 高清表情素材 1:1 像素对齐，512×512 实时口型帧经居中 cover 裁切为同一中心视窗实现无跳变衔接）
- **离线界面与表情库体验**：`GET /video?demo=1`（无需 GPU 即可体验全部 9 种表情短片（含 Google Flow 9:16 高清重做与 LivePortrait 基础段）、小房间声场开关与本地录屏（双人同框 / 仅录 AI / 仅录自己））
- **静态角色素材**：`GET /avatar-assets/characters.json` 与 `GET /avatar-assets/<character_id>/*`

## 2. 服务端环境变量（全部默认关闭）

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `LIVE_AVATAR_ENABLED` | `0`（关闭） | 设为 `1` 开启数字人旁路、在 `session_attached` 下发一次性 `avatar.token` 并开放 `/v1/avatar` |
| `LIVE_AVATAR_URL` | `""` | FlashHead GPU Sidecar WebSocket 地址（例如 `ws://127.0.0.1:8765/ws`） |
| `LIVE_AVATAR_GATE_TIMEOUT_MS` | `2500` | 视频帧等待硬超时（ms），最多等待该时长；超时后本轮自动降级为纯音频 + 片段模式，不再阻塞后续音频 |
| `LIVE_AVATAR_MAX_ACTIVE_RUNS` | `1` | 单张 GPU 同时允许的说话推理路数（按 run 粒度准入与释放，倾听不占卡） |

## 3. 实时协议补充

- **独立视频通道**：`WSS /v1/avatar?session=<session_id>&token=<one_time_token>`，由 `session_attached.avatar.token` 一次性鉴权绑定，不污染 `/v1/realtime` 二进制 PCM 流。
- **二进制帧格式 (`AVF1`)**：4 字节魔数 `AVF1` + 4 字节小端 `header_len` + UTF-8 JSON (`{ run_id, seq, audio_ms, pts_ms, mime: "image/jpeg" }`) + JPEG 原始字节。其中 `audio_ms` 表示已覆盖音频截止时刻（供服务端视频闸门判定），`pts_ms` 表示该帧起始展示时刻（供浏览器分块音频播放头对齐，配合硬件输出延迟扣除与设置内手动偏移滑块消除音画领先）；单轮正常推理结束时 Sidecar 发送 `{"type": "run_ended", "run_id": "..."}` 释放 GPU 槽位。
- **双向摄像头与实时视觉上行**：`/video` 在 `session_attached` 后切换 `media.mode (tagged-v1)`，麦克风音频前缀 `0x00`；「允许 AI 看我的摄像头画面」默认关闭，用户手动开启且开着摄像头时才发 `video.state { source: "camera", enabled: true }` 并每秒上传 1 帧长边 ≤512px 的未镜像 JPEG（前缀 `0x01`）到服务器内存，供 `look_screen` 工具按需看图（不存盘）；挂断自动关闭摄像头与推流。音色与角色 1 对 1 绑定（由角色 `manifest.json` 定义，不支持单独乱换）。
- **内容驱动微表情与状态事件**：
  - LLM 内联标记 `[expr:smile|laugh|surprise|eye_roll|nod|think]`（兼容全角 `【expr：...】`）由 `MarkExtractor` 随音频时间线剥离、对时并经 `response.avatar.expr` 推送（绝不进入 `response.cue`、TTS 或对话历史）；被打断时发 `response.avatar.expr.cut`。
  - 确定性状态事件 `response.avatar.state`：用户开口强制 `listen_focus`（直视）；工具调用与后台委派触发 `note_down`（低头记录）；ASR final 且用户停说 300ms 后触发 `think_glance`。

## 4. GPU Sidecar 与离线表情库生成

```bash
# 1) 启动 SoulX-FlashHead Lite（Apache 2.0）GPU 旁路服务（单卡 24GB L4/4090）
python3 avatar/flashhead_server.py \
  --port 8765 \
  --flashhead-dir /path/to/SoulX-FlashHead \
  --ckpt-dir /path/to/SoulX-FlashHead-1_3B \
  --wav2vec-dir /path/to/wav2vec2-base-960h \
  --frame-num 25

# 2) 离线生成新角色的基础微表情短片（纯 MIT LivePortrait，零 InsightFace；默认跳过 manifest.json 中 source 非 liveportrait 的外部高清段，如 Flow 9:16 素材，除非加 --force-overwrite-all）
python3 avatar/build_clips.py \
  --portrait /path/to/portrait.jpg \
  --out web/avatar-assets/my_character \
  --id my_character \
  --name "角色名"
```

> 注：`avatar/flashhead_server.py` 已在单卡 GPU 上完成启动预热与协议联调，详细性能数据待补测；正式上线前仍需在同机房 GPU 与 `src/server.ts` + 真实手机浏览器间完成长稳压测，并核实所用模型权重与人物素材的商用授权范围。
