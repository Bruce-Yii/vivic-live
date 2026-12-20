#!/usr/bin/env bash
# One-command launcher for Vivic Live 100% local Apple Silicon demo
# Reverse tunnel to VIVIC_DEPLOY_HOST. VIVIC_PUBLIC_BASE_URL is the site's root URL.
# Usage: bash deploy/m4-local-demo.sh [start|stop|status]
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STATE_DIR="${LOCAL_DEMO_STATE_DIR:-$HOME/.vivic-runs/local-m4-live}"
LOGS="$STATE_DIR/logs"
PY="${LOCAL_DEMO_PYTHON:-python3}"
MODELS_DIR="${LOCAL_DEMO_MODELS_DIR:-$STATE_DIR/models}"
ASR_MODEL="$MODELS_DIR/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
LLM_MODEL="${LOCAL_DEMO_LLM_MODEL:-mlx-community/Qwen2.5-7B-Instruct-4bit}"
TTS_MODEL="${LOCAL_DEMO_TTS_MODEL:-mlx-community/Fun-CosyVoice3-0.5B-2512-fp16}"
SSH_KEY="${VIVIC_SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_HOST="${VIVIC_DEPLOY_HOST:-user@your-server.example.com}"
PUBLIC_BASE_URL="${VIVIC_PUBLIC_BASE_URL:-https://example.com}"
DEMO_URL="${PUBLIC_BASE_URL%/}/local-demo/"
REMOTE_PORT="18891"
LOCAL_PORT="18790"
KEY_FILE="$STATE_DIR/demo.key"
TUNNEL_PID_FILE="$STATE_DIR/tunnel-loop.pid"

mkdir -p "$LOGS" "$STATE_DIR/data"

ensure_key() {
  if [ ! -f "$KEY_FILE" ]; then
    openssl rand -hex 16 > "$KEY_FILE"
    chmod 600 "$KEY_FILE"
  fi
  cat "$KEY_FILE"
}

stop_all() {
  if [ -f "$TUNNEL_PID_FILE" ]; then
    kill "$(cat "$TUNNEL_PID_FILE")" 2>/dev/null || true
    rm -f "$TUNNEL_PID_FILE"
  fi
  pkill -f "ssh.*-R 127\.0\.0\.1:${REMOTE_PORT}:127\.0\.0\.1:${LOCAL_PORT}" 2>/dev/null || true
  pkill -f "vivic-live.*src/server\.ts" 2>/dev/null || true
  pkill -f "mlx_lm.*server.*--port 30000" 2>/dev/null || true
  pkill -f "local/cosyvoice3_server\.py.*--port 6017" 2>/dev/null || true
  pkill -f "local/(sensevoice_|mlx_qwen_)?asr_server\.py.*--port 6016" 2>/dev/null || true
  echo "stopped all local-demo services"
}

status_all() {
  echo "ASR (6016):   $(lsof -iTCP:6016 -sTCP:LISTEN -t >/dev/null 2>&1 && echo UP || echo DOWN)"
  echo "TTS (6017):   $(curl -sf http://127.0.0.1:6017/health || echo DOWN)"
  echo "LLM (30000):  $(curl -sf http://127.0.0.1:30000/v1/models >/dev/null 2>&1 && echo UP || echo DOWN)"
  echo "Vivic (18790):$(curl -sf http://127.0.0.1:18790/healthz || echo DOWN)"
  echo "Public HTTPS: $(curl -s -o /dev/null -w '%{http_code}' "${DEMO_URL}healthz")"
}

start_all() {
  local gpu_name
  gpu_name="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"

  local asr_engine_label="SenseVoiceSmall"
  local asr_extra_args=()
  if [ -f "$MODELS_DIR/dpdfnet2.onnx" ]; then
    asr_extra_args+=(--denoiser-model "$MODELS_DIR/dpdfnet2.onnx" --denoiser-kind dpdfnet)
    asr_engine_label="${asr_engine_label} + DPDFNet2"
  fi
  if [ -f "$MODELS_DIR/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx" ]; then
    asr_extra_args+=(--speaker-model "$MODELS_DIR/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
    asr_engine_label="${asr_engine_label} + 3D-Speaker"
  fi

  # 1. SenseVoiceSmall CPU ONNX ASR (+ optional DPDFNet2 Online Denoiser + Silero VAD + 3D-Speaker) (6016)
  if ! lsof -iTCP:6016 -sTCP:LISTEN -t >/dev/null 2>&1; then
    nohup "$PY" "$APP_DIR/local/sensevoice_asr_server.py" \
      --model-dir "$ASR_MODEL" \
      --vad-model "$MODELS_DIR/silero_vad.onnx" \
      ${asr_extra_args[@]+"${asr_extra_args[@]}"} \
      --threads 4 --host 127.0.0.1 --port 6016 --endpoint-ms 450 --partial-ms 300 \
      > "$LOGS/asr.log" 2>&1 < /dev/null &
  fi

  # 2. Fun-CosyVoice 3 TTS (6017, streaming 25-token chunks + barge-in cancel)
  if ! curl -sf http://127.0.0.1:6017/health >/dev/null 2>&1; then
    nohup "$PY" "$APP_DIR/local/cosyvoice3_server.py" \
      --model "$TTS_MODEL" \
      --voices-dir "$APP_DIR/local/voices" \
      --extra-voices "$STATE_DIR/extra-voices" \
      --n-timesteps 8 \
      --host 127.0.0.1 --port 6017 \
      > "$LOGS/tts.log" 2>&1 < /dev/null &
  fi

  # 3. Local MLX LLM (30000)
  if ! curl -sf http://127.0.0.1:30000/v1/models >/dev/null 2>&1; then
    nohup "$PY" -m mlx_lm server \
      --model "$LLM_MODEL" --host 127.0.0.1 --port 30000 \
      > "$LOGS/llm.log" 2>&1 < /dev/null &
  fi

  echo "Waiting for SenseVoiceSmall ASR, Fun-CosyVoice 3, and MLX LLM..."
  for _ in $(seq 1 90); do
    if lsof -iTCP:6016 -sTCP:LISTEN -t >/dev/null 2>&1 \
      && curl -sf http://127.0.0.1:6017/health >/dev/null 2>&1 \
      && curl -sf http://127.0.0.1:30000/v1/models >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done

  # 4. Vivic Live (18790) — keyless on-demand demo on loopback (off when stopped!)
  pkill -f "vivic-live.*src/server\.ts" 2>/dev/null || true
  sleep 0.5
  nohup env \
    LIVE_API_KEYS="" \
    LIVE_DEV_OPEN=1 \
    LIVE_MAX_SESSIONS=2 \
    LIVE_MAX_SESSIONS_PER_KEY=2 \
    HOST=127.0.0.1 PORT="$LOCAL_PORT" \
    LIVE_LOCAL_GPU_NAME="$gpu_name" \
    LIVE_LOCAL_ASR_ENGINE="$asr_engine_label" \
    LIVE_LLM_PROFILE=openai-compatible \
    LIVE_LLM_BASE_URL=http://127.0.0.1:30000/v1 \
    LIVE_LLM_MODEL="$LLM_MODEL" \
    LIVE_LLM_API_KEY="" \
    LIVE_LLM_TOOL_MODE=auto \
    LIVE_LLM_TOOL_FALLBACK=prompt \
    LIVE_ASR_PROVIDER=local \
    LOCAL_ASR_URL=ws://127.0.0.1:6016 \
    LIVE_TTS_PROVIDER=local \
    LOCAL_TTS_URL=http://127.0.0.1:6017 \
    LIVE_TTS_SPEAKER=2 \
    LIVE_SEARCH_PROVIDER=off \
    LIVE_DATA_DIR="$STATE_DIR/data" \
    node "$APP_DIR/src/server.ts" > "$LOGS/vivic.log" 2>&1 < /dev/null &
  disown 2>/dev/null || true

  for _ in $(seq 1 20); do
    curl -sf http://127.0.0.1:18790/healthz >/dev/null 2>&1 && break
    sleep 0.5
  done

  # 5. Auto-reconnecting reverse SSH tunnel to the remote loopback port.
  if [ -f "$TUNNEL_PID_FILE" ]; then
    kill "$(cat "$TUNNEL_PID_FILE")" 2>/dev/null || true
    rm -f "$TUNNEL_PID_FILE"
  fi
  pkill -f "ssh.*-R 127\.0\.0\.1:${REMOTE_PORT}:127\.0\.0\.1:${LOCAL_PORT}" 2>/dev/null || true
  sleep 0.5
  nohup bash -c 'while true; do ssh -i "$1" -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -o ExitOnForwardFailure=yes -N -R "$2" "$3"; sleep 1; done' \
    tunnel "$SSH_KEY" "127.0.0.1:${REMOTE_PORT}:127.0.0.1:${LOCAL_PORT}" "$REMOTE_HOST" \
    > "$LOGS/tunnel.log" 2>&1 < /dev/null &
  echo $! > "$TUNNEL_PID_FILE"

  for _ in $(seq 1 20); do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' "${DEMO_URL}healthz")" = "200" ]; then
      break
    fi
    sleep 0.5
  done

  status_all
  echo "READY_URL=$DEMO_URL"
}

case "${1:-start}" in
  start) start_all ;;
  stop) stop_all ;;
  status) status_all ;;
  *) echo "Usage: $0 [start|stop|status]"; exit 1 ;;
esac
