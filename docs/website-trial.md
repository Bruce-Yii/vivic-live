# 官网语音体验：接口约定

所有限制都在服务端强制。前端只负责展示，不能绕过任何一条。

## 限制

| 规则 | 数值 | 实现 |
|---|---|---|
| 单次时长 | 3 分钟（180 秒） | 服务端到点发 `session.closing`（`code: "trial_limit"`），随后用 1000 关闭连接 |
| 每人每天 | 不限 | 不设个人上限；IP 和浏览器 cookie 仍会计数，仅用于统计 |
| 全站每天 | 300 分钟 | 按实际通话时长累计；进行中的通话和已领未用的令牌各按 3 分钟预占，所以剩余不足 3 分钟时就不再发令牌 |
| 同时体验 | 4 路 | 保护语音识别并发，给 Vivic Core 留出余量 |
| 不开放 API | — | 令牌只发给官网页面（检查 `Origin`），60 秒内有效，只能用一次，只能建一路体验通话 |

"一天"按北京时间自然日计算。计数存在 SQLite 里，服务重启不清零。

用 `TRIAL_ORIGINS` 填写允许领取体验令牌的网页来源，多个来源用逗号分隔，默认为空。以下示例使用 `TRIAL_ORIGINS=https://vivic.example.org,https://example.org` 和 `PUBLIC_BASE_URL=https://example.org/duplex`。

## 1. 查询余量（可选，用于展示全站剩余分钟）

同源页面（`example.org`）直接 GET 即可；跨子域页面（`vivic.example.org`）由浏览器自动带上 Origin，需要加 `credentials: 'include'`。

```
GET https://example.org/duplex/v1/trial/status
fetch(url, { credentials: 'include' })
→ 200 { "remaining_today": null, "site_minutes_left": 300, "max_seconds": 180 }
```

## 2. 领取令牌（每次点"开始体验"时调用一次）

```
POST https://example.org/duplex/v1/trial/token
fetch(url, { method: 'POST', credentials: 'include' })   // 不需要请求体
```

必须带 `credentials: 'include'`：服务端首次访问时会下发 HttpOnly cookie `dl_trial`，用来按浏览器计数。

成功：

```json
{
  "token": "trial.xxxx",
  "expires_in": 60,
  "max_seconds": 180,
  "remaining_today": null,
  "url": "wss://example.org/duplex/v1/realtime?model=duplex-live-1",
  "protocols": ["realtime", "bearer.trial.xxxx"]
}
```

失败时返回 `{ error: { code, message }, remaining_today, site_minutes_left, max_seconds }`（`remaining_today` 在不设个人上限时为 `null`）。前端直接显示 `message` 即可：

| HTTP | code | message |
|---|---|---|
| 429 | `site_quota_exhausted` | 今天的体验名额满了 |
| 429 | `busy` | 体验的人有点多，请稍后再试 |
| 403 | `forbidden_origin` | 只能从官网页面体验 |

## 3. 建立通话

```js
const ws = new WebSocket(r.url, r.protocols);   // 令牌放在子协议里，浏览器无法设置 Authorization 头
ws.binaryType = 'arraybuffer';
```

之后的协议与 MOSS-Live `/v1/realtime` 完全相同，可以直接复用测试台 `web/index.html` 里的实现：`attach_session` → `session.update` → 16 kHz PCM16 上行 → 48 kHz PCM16 下行（`response.audio.context` 加二进制）→ 播放回执。

- 令牌在第一次握手成功时作废。断线后要重新领，并且会再算一次。
- 握手被拒（401）通常是令牌过期、已用过，或者不是从官网页面发起的。
- 收到 `session.closing` 且 `code === "trial_limit"` 时，提示"体验时间到了"，界面回到初始状态。连接随后由服务端关闭。
- 建议在页面上按 `max_seconds` 放一个倒计时，与服务端同步结束。
- 体验会话只开放语音对话：服务端会强制关闭后台任务委派和文件功能，`attach_session` 里的 `delegation` 参数会被忽略。前端自定义的工具（`session.update` 的 `tools`）仍然可以使用。

## 可调参数（服务端环境变量）

`TRIAL_SECONDS`（180）、`TRIAL_PER_PERSON`（0 = 不限；设为正数可恢复每人每天上限，届时会返回 429 `daily_limit`）、`TRIAL_SITE_MINUTES`（300）、`TRIAL_MAX_CONCURRENT`（4）、`TRIAL_ORIGINS`。
