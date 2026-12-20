# 华硕 ProArt（RTX Spark）本地部署

两件事互不冲突，可以并行，但共用约 55 GB 统一内存：视频模型约 40 GB，27B 对话模型约 17 GB。
所以 `gen-video.ps1` 会先让 Ollama 释放 27B，生成完再卸掉视频模型、把 27B 加载回来。

## 本地全双工（识别、合成、对话都在本机；每次接通仍会预热火山接口，内置搜索仍走外网）
- 对话模型：Windows 上的 Ollama `qwen3.8:27b`（127.0.0.1:11434，关闭思考 `reasoning_effort: none`）
- WSL `vivic-ubuntu`（镜像网络模式，`%USERPROFILE%\.wslconfig`）里的 `/opt/duplex`：
  - sherpa-onnx 流式 Paraformer 识别（6006）、Kokoro 中文合成（6007，默认音色 3）
  - duplex-live 服务（127.0.0.1:18790）。服务首页读 `web/index.html`，仓库里的测试台在 `test/web/index.html`，部署时先复制到 `web/` 再用浏览器打开
- 登录后自动启动：计划任务 `DuplexLocal` → `run-local.sh --hold`（守护，挂了 20 秒内拉起）
- 安装脚本 `setup2.sh`，配置 `local.env`

## 生视频（MiniMax H3，ComfyUI 秋叶整合包）
- 计划任务 `ComfyH3Headless`：登录后无界面启动 ComfyUI（127.0.0.1:8188）
- 一条命令出片：
  `powershell -ExecutionPolicy Bypass -File %USERPROFILE%\gen-video.ps1 -Prompt "……" -Seconds 5 -Ratio "9:16 竖屏"`
- 0.4 MP 竖屏（480×864）5 秒大约 6–7 分钟，带环境声；输出在 `ComfyUI\output\H3_Simple\日期\*-audio.mp4`
