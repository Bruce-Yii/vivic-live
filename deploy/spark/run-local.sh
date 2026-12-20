#!/bin/bash
# Starts the local duplex stack (ASR 6006, TTS 6007, duplex-live 18790). Idempotent.
D=/opt/duplex; L=$D/logs; mkdir -p $L
up() { curl -s -m 2 "$1" >/dev/null 2>&1; }
cd $D/app
pgrep -f asr_server.py >/dev/null || setsid nohup $D/venv/bin/python local/asr_server.py --model-dir $D/models/sherpa-onnx-streaming-paraformer-bilingual-zh-en --port 6006 >> $L/asr.log 2>&1 &
pgrep -f tts_server.py >/dev/null || setsid nohup $D/venv/bin/python local/tts_server.py --model-dir $D/models/${TTS_MODEL:-kokoro-multi-lang-v1_1} --port 6007 >> $L/tts.log 2>&1 &
for _ in $(seq 1 20); do up http://127.0.0.1:6007/health && break; sleep 1; done
set -a; [ -f $D/local.env ] && . $D/local.env; set +a
export LIVE_LOCAL_ASR_ENGINE="${LIVE_LOCAL_ASR_ENGINE:-Sherpa-ONNX · Paraformer}"
if [ -z "${LIVE_LOCAL_GPU_NAME:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  LIVE_LOCAL_GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '\r')"
  [ -n "$LIVE_LOCAL_GPU_NAME" ] && export LIVE_LOCAL_GPU_NAME
fi
pgrep -f "node src/server.ts" >/dev/null || setsid nohup $D/node/bin/node src/server.ts >> $L/server.log 2>&1 &
sleep 4; pgrep -af "asr_server|tts_server|server.ts"
# Keep this wsl.exe session alive (WSL stops the distro when no session remains); restart anything that dies.
if [ "$1" = "--hold" ]; then
  while sleep 20; do
    pgrep -f asr_server.py >/dev/null && pgrep -f tts_server.py >/dev/null && pgrep -f "node src/server.ts" >/dev/null || exec "$0" --hold
  done
fi
