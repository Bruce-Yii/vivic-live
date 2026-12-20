#!/bin/bash
# Local duplex stack inside WSL: Node 26, sherpa-onnx ASR/TTS, duplex-live server.
set -x
exec >> /var/log/duplex-setup.log 2>&1
echo "=== start $(date)"
mkdir -p /opt/duplex && cd /opt/duplex
# 1. Node 26
if ! /opt/duplex/node/bin/node -v 2>/dev/null | grep -q v26; then
  curl -fL --retry 3 -o node.tar.xz https://registry.npmmirror.com/-/binary/node/v26.10.0/node-v26.10.0-linux-arm64.tar.xz \
    && mkdir -p node && tar -xJf node.tar.xz -C node --strip-components=1 && rm node.tar.xz
fi
/opt/duplex/node/bin/node -v
# 2. app
mkdir -p app && tar -xzf "${DUPLEX_ARCHIVE:-/opt/duplex/duplex.tgz}" -C app
cd app && PATH=/opt/duplex/node/bin:$PATH npm install --omit=dev --registry=https://registry.npmmirror.com && cd ..
# 3. python
[ -d venv ] || python3 -m venv venv
venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple sherpa-onnx numpy websockets
venv/bin/python -c "import sherpa_onnx; print('sherpa', sherpa_onnx.__version__)"
# 4. models (github, falling back to a mirror)
mkdir -p models && cd models
get() { # $1 = release tag path, $2 = dir name
  [ -d "$2" ] && return 0
  for base in https://github.com https://ghfast.top/https://github.com https://gh-proxy.com/https://github.com; do
    curl -fL --retry 2 --connect-timeout 15 -o "$2.tar.bz2" "$base/k2-fsa/sherpa-onnx/releases/download/$1/$2.tar.bz2" && tar -xjf "$2.tar.bz2" && rm -f "$2.tar.bz2" && return 0
  done
  return 1
}
get asr-models sherpa-onnx-streaming-paraformer-bilingual-zh-en
get tts-models kokoro-multi-lang-v1_1
get tts-models matcha-icefall-zh-baker
[ -f matcha-icefall-zh-baker/vocos-22khz-univ.onnx ] || for base in https://github.com https://ghfast.top/https://github.com; do
  curl -fL --retry 2 -o matcha-icefall-zh-baker/vocos-22khz-univ.onnx "$base/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx" && break; done
ls -la
echo "=== SETUP2_DONE $(date)"
