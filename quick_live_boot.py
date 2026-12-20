"""
Fast parallel live-demo bootstrapper on Google Colab GPU (skips Stack A benchmark,
spins up local ASR + Qwen TTS + Ollama + duplex-live + public HTTPS tunnel in ~90s).
"""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import socket
import subprocess
import time
import urllib.request

BASE = "/content/vivic-local"
APP = Path(__file__).resolve().parent
LOGS = f"{BASE}/logs"
ASR_PY = f"{BASE}/venv_asr/bin/python"
TTS_PY = f"{BASE}/venv_tts/bin/python"
NODE = f"{BASE}/node/bin/node"
API_KEY = os.environ.get("LIVE_API_KEY") or ("vivic_" + secrets.token_urlsafe(14))

for d in (BASE, LOGS, f"{BASE}/data"):
    os.makedirs(d, exist_ok=True)


def run_sh(cmd: str, label: str):
    t0 = time.time()
    print(f"[{label}] starting...", flush=True)
    res = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True)
    dt = time.time() - t0
    if res.returncode != 0:
        print(f"[{label}] FAILED ({dt:.1f}s):\nSTDOUT:\n{res.stdout[-1000:]}\nSTDERR:\n{res.stderr[-1500:]}", flush=True)
        raise RuntimeError(f"{label} failed with exit code {res.returncode}")
    print(f"[{label}] done in {dt:.1f}s", flush=True)


def wait_port(host: str, port: int, timeout_s: float = 300.0):
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(1.0)
    raise TimeoutError(f"Port {host}:{port} did not open within {timeout_s}s")


def wait_http(url: str, timeout_s: float = 300.0):
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return r.read().decode("utf-8", errors="replace")
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"HTTP {url} not ready within {timeout_s}s")


def main():
    t_start = time.time()
    asr_engine = os.environ.get("LIVE_LOCAL_ASR_ENGINE", "paraformer").lower()
    if asr_engine not in {"paraformer", "qwen"}:
        raise ValueError("LIVE_LOCAL_ASR_ENGINE must be paraformer or qwen")
    model_dir = Path(BASE, "models", "sherpa-onnx-streaming-paraformer-bilingual-zh-en")
    if asr_engine == "paraformer" and not model_dir.is_dir():
        print(f"[asr] {model_dir} unavailable; using Qwen ASR", flush=True)
        asr_engine = "qwen"
    if asr_engine == "paraformer":
        asr_model = model_dir.name
        asr_args = ["local/asr_server.py", "--model-dir", str(model_dir), "--endpoint-ms", "800"]
        asr_packages = "sherpa-onnx numpy websockets"
    else:
        asr_model = "Qwen/Qwen3-ASR-0.6B"
        asr_args = ["local/qwen_asr_server.py", "--model", asr_model]
        asr_packages = "qwen-asr numpy soundfile websockets"
    asr_log = f"{LOGS}/{asr_engine}_asr.log"
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    vram_mb = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0].strip())
    print(f"=== GPU: {gpu_info} ({vram_mb} MB) ===", flush=True)
    for pat in ("local/[a]sr_server.py", "[q]wen_asr_server.py", "[q]wen_tts_server.py", "[s]rc/server.ts"):
        subprocess.run(["pkill", "-f", pat], check=False)

    run_sh(
        "(command -v sox >/dev/null 2>&1 && command -v uv >/dev/null 2>&1) || (apt-get update -qq && apt-get install -y -qq zstd pciutils sox libsox-fmt-all >/dev/null 2>&1 && pip install -q uv)",
        "sys-deps",
    )

    llm_model = os.environ.get("DEMO_LLM_MODEL") or ("qwen2.5:7b-instruct" if vram_mb >= 36000 else "qwen3:4b-instruct")
    # CustomVoice supplies presets 1/2/4/5. A Base-only stack silently substitutes voice 0 for them.
    tts_model = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    clone_model = "Qwen/Qwen3-TTS-12Hz-1.7B-Base" if vram_mb >= 20000 else "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

    cmd_node = f"""
    set -euo pipefail
    if ! {NODE} -v 2>/dev/null | grep -Eq 'v2[456]'; then
      curl -fsSL https://nodejs.org/dist/v24.12.0/node-v24.12.0-linux-x64.tar.xz -o /tmp/node.tar.xz
      mkdir -p {BASE}/node
      tar -xJf /tmp/node.tar.xz -C {BASE}/node --strip-components=1
      rm -f /tmp/node.tar.xz
    fi
    export PATH="{BASE}/node/bin:$PATH"
    cd {shlex.quote(str(APP))} && npm ci --omit=dev --no-audit --no-fund
    if [ ! -x {BASE}/cloudflared ]; then
      curl -fsSL -o {BASE}/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
      chmod +x {BASE}/cloudflared
    fi
    """

    ollama_ctx = "8192" if vram_mb >= 36000 else ("4096" if vram_mb >= 20000 else "2048")
    cmd_ollama = f"""
    set -euo pipefail
    if ! command -v ollama >/dev/null 2>&1; then
      curl -fsSL https://ollama.com/install.sh | sh
    fi
    pkill -x ollama || true
    sleep 1
    OLLAMA_HOST=127.0.0.1:11434 OLLAMA_KEEP_ALIVE=24h \
      OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_CONTEXT_LENGTH={ollama_ctx} OLLAMA_MAX_LOADED_MODELS=1 \
      setsid nohup ollama serve > {LOGS}/ollama.log 2>&1 < /dev/null &
    for i in $(seq 1 30); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break || sleep 1; done
    ollama pull {llm_model}
    """

    cmd_asr_env = f"""
    set -euo pipefail
    [ -x {ASR_PY} ] || uv venv -q -p python3 {BASE}/venv_asr
    uv pip install -q --python {ASR_PY} {asr_packages}
    """

    cmd_tts_env = f"""
    set -euo pipefail
    [ -x {TTS_PY} ] || uv venv -q -p python3 {BASE}/venv_tts
    uv pip install -q --python {TTS_PY} faster-qwen3-tts "transformers==5.15.1" scipy soundfile numpy || uv pip install -q --python {TTS_PY} qwen-tts "transformers==4.57.6" scipy soundfile numpy
    """

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(run_sh, cmd_node, "node+app+cf"),
            ex.submit(run_sh, cmd_ollama, f"ollama+{llm_model}"),
            ex.submit(run_sh, cmd_asr_env, "venv_asr"),
            ex.submit(run_sh, cmd_tts_env, "venv_tts"),
        ]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    print(f"=== All environments installed in {time.time() - t_start:.1f}s! Starting servers... ===", flush=True)

    subprocess.run(["pkill", "-f", "local/[a]sr_server.py"], check=False)
    subprocess.run(["pkill", "-f", "qwen_asr_server.py"], check=False)
    subprocess.run(["pkill", "-f", "qwen_tts_server.py"], check=False)
    subprocess.run(["pkill", "-f", "src/server.ts"], check=False)
    time.sleep(1.0)

    asr_proc = subprocess.Popen(
        [ASR_PY, *asr_args, "--port", "6016"],
        cwd=APP, stdout=open(asr_log, "w"), stderr=subprocess.STDOUT, start_new_session=True,
    )
    tts_env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    tts_proc = subprocess.Popen(
        [TTS_PY, "local/qwen_tts_server.py", "--model", tts_model, "--clone-model", clone_model, "--chunk-size", os.environ.get("TTS_CHUNK_SIZE", "2"), "--port", "6017"],
        cwd=APP, env=tts_env, stdout=open(f"{LOGS}/qwen_tts.log", "w"), stderr=subprocess.STDOUT, start_new_session=True,
    )

    # Stream warmup progress while waiting for both 6016 and 6017
    asr_ok = False
    tts_ok = False
    deadline = time.time() + 480
    pos_a, pos_t = 0, 0
    while time.time() < deadline and not (asr_ok and tts_ok):
        for tag, path, pos_ref in (("asr", asr_log, "a"), ("tts", f"{LOGS}/qwen_tts.log", "t")):
            if os.path.exists(path):
                with open(path, "r", errors="replace") as f:
                    f.seek(pos_a if pos_ref == "a" else pos_t)
                    chunk = f.read()
                    if chunk:
                        for ln in chunk.splitlines():
                            if "Loading weights" not in ln and "Fetching" not in ln and ln.strip():
                                print(f"[{tag}] {ln}", flush=True)
                        if pos_ref == "a":
                            pos_a = f.tell()
                        else:
                            pos_t = f.tell()
        if not asr_ok:
            if asr_proc.poll() is not None:
                raise RuntimeError(f"{asr_engine} ASR exited with {asr_proc.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", 6016), timeout=0.5):
                    asr_ok = True
                    print("[asr] port 6016 READY!", flush=True)
            except OSError:
                pass
        if not tts_ok:
            if tts_proc.poll() is not None:
                raise RuntimeError(f"qwen_tts_server exited with {tts_proc.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:6017/health", timeout=1.0) as r:
                    if r.status == 200:
                        h_raw = r.read().decode()
                        h_obj = json.loads(h_raw)
                        if (h_obj.get("model") != tts_model or h_obj.get("clone_model") != clone_model
                                or h_obj.get("brand_presets") != ["0", "3"]
                                or not all(str(i) in h_obj.get("speakers", {}) for i in range(6))):
                            raise RuntimeError(f"configured TTS models or brand voices unavailable: {h_raw}")
                        if vram_mb >= 20000 and (h_obj.get("engine") != "faster_qwen3_tts"
                                                 or h_obj.get("dtype") != "torch.bfloat16"):
                            raise RuntimeError(f"brand voices require bfloat16 CUDA-Graph streaming: {h_raw}")
                        tts_ok = True
                        print("[tts] port 6017 READY:", h_raw, flush=True)
            except RuntimeError:
                raise
            except Exception:
                pass
        if not (asr_ok and tts_ok):
            time.sleep(2.0)

    if not (asr_ok and tts_ok):
        raise TimeoutError("Speech servers timed out during startup")

    # Warm Ollama into remaining free GPU VRAM after TTS CUDA-Graphs settle
    req = urllib.request.Request(
        "http://127.0.0.1:11434/v1/chat/completions",
        data=json.dumps({
            "model": llm_model,
            "messages": [{"role": "user", "content": "你好"}],
            "max_tokens": 16,
            "reasoning_effort": "none",
        }).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        r.read()
    # A short prompt never runs the full 512-token prefill batch, so the first real
    # turn (~1.2k tokens of system prompt + tools) paid a ~38s one-off GPU warmup.
    # Run one long prompt here so the first user turn answers in ~1s.
    t_long = time.time()
    long_req = urllib.request.Request(
        "http://127.0.0.1:11434/v1/chat/completions",
        data=json.dumps({
            "model": llm_model,
            "messages": [
                {"role": "system", "content": "你是实时语音助手，回答简短口语化。" + "预热文本，请忽略。" * 300},
                {"role": "user", "content": "你好"},
            ],
            "max_tokens": 8,
            "reasoning_effort": "none",
        }).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"},
        method="POST",
    )
    with urllib.request.urlopen(long_req, timeout=300) as r:
        r.read()
    print(f"[ollama] warm ok! (long-prompt prefill warmup {time.time() - t_long:.1f}s)", flush=True)

    # Start duplex-live on 18790
    open(f"{BASE}/live_api.key", "w").write(API_KEY)
    gpu_name = ""
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, timeout=5,
        ).splitlines()[0].strip()
    except Exception:
        gpu_name = ""
    env = dict(
        os.environ,
        PATH=f"{BASE}/node/bin:" + os.environ["PATH"],
        HOST="127.0.0.1",
        PORT="18790",
        LIVE_API_KEYS=API_KEY,
        LIVE_ASR_PROVIDER="local",
        LOCAL_ASR_URL="ws://127.0.0.1:6016",
        LIVE_LOCAL_ASR_ENGINE="Sherpa-ONNX · Paraformer",
        LIVE_TTS_PROVIDER="local",
        LOCAL_TTS_URL="http://127.0.0.1:6017",
        LIVE_TTS_SPEAKER="0",
        LIVE_LLM_BASE_URL="http://127.0.0.1:11434/v1",
        LIVE_LLM_PROFILE="openai-compatible",
        LIVE_LLM_API_KEY="",
        LIVE_SEARCH_PROVIDER="off",
        LIVE_LLM_MODEL=llm_model,
        LIVE_LLM_EXTRA_BODY=json.dumps({"reasoning_effort": "none"}),
        LIVE_DATA_DIR=f"{BASE}/data",
        LIVE_USAGE_LOG=f"{LOGS}/usage.jsonl",
    )
    if gpu_name:
        env["LIVE_LOCAL_GPU_NAME"] = gpu_name
    subprocess.Popen(
        [NODE, "src/server.ts"],
        cwd=APP, env=env,
        stdout=open(f"{LOGS}/duplex_server.log", "w"), stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    wait_http("http://127.0.0.1:18790/healthz", 30)
    print("[duplex-live] READY on 18790!", flush=True)

    # Start public HTTPS tunnel
    url = ""
    cf_url_strip_re = re.compile(r"https://(?!api\.)[a-z0-9-]+(?:\.trycloudflare\.com|\.lhr\.life)\b", re.I)
    cf_err_re = re.compile(
        r"(?:(?:status(?:\s+code)?|code|error|http(?:/\d(?:\.\d)?)?)[\s:=]+429\b|:\s*429\b|\b429\s+too\s+many\s+requests\b|too many requests|failed to (?:request|dial|connect|serve|create)|open failed|connect failed|unable to reach|terminated|connection refused)",
        re.I,
    )
    has_tunnel_err = lambda s: bool(cf_err_re.search(cf_url_strip_re.sub(" ", s)))
    for attempt in range(4):
        subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
        time.sleep(1.5 * (attempt + 1))
        cf_log = f"{LOGS}/cf.log"
        open(cf_log, "w").close()
        cf_proc = subprocess.Popen(
            [f"{BASE}/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:18790"],
            stdout=open(cf_log, "w"), stderr=subprocess.STDOUT, start_new_session=True,
        )
        candidate = ""
        for _ in range(12):
            time.sleep(1.0)
            txt = open(cf_log, errors="replace").read()
            if cf_proc.poll() is not None or has_tunnel_err(txt):
                candidate = ""
                break
            m = re.findall(r"https://(?!api\.)[a-z0-9-]+-[a-z0-9-]+\.trycloudflare\.com", txt)
            if m:
                candidate = m[0]
                time.sleep(1.0)
                txt2 = open(cf_log, errors="replace").read()
                if cf_proc.poll() is not None or has_tunnel_err(txt2):
                    candidate = ""
                break
        if candidate and cf_proc.poll() is None:
            url = candidate
            break

    if not url:
        print("[tunnel] trycloudflare unavailable, falling back to localhost.run...", flush=True)
        subprocess.run(["pkill", "-f", "localhost.run"], check=False)
        lhr_log = f"{LOGS}/lhr.log"
        open(lhr_log, "w").close()
        lhr_proc = subprocess.Popen(
            [
                "ssh", "-tt",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ServerAliveInterval=20",
                "-o", "ExitOnForwardFailure=yes",
                "-R", "80:127.0.0.1:18790",
                "nokey@localhost.run",
            ],
            stdin=subprocess.DEVNULL,
            stdout=open(lhr_log, "w"), stderr=subprocess.STDOUT, start_new_session=True,
        )
        for _ in range(20):
            time.sleep(1.0)
            txt = open(lhr_log, errors="replace").read()
            if lhr_proc.poll() is not None or has_tunnel_err(txt):
                break
            m = re.findall(r"https://[a-z0-9-]+\.lhr\.life", txt)
            if m:
                time.sleep(1.0)
                txt2 = open(lhr_log, errors="replace").read()
                if lhr_proc.poll() is None and not has_tunnel_err(txt2):
                    url = m[-1]
                break

    if not url:
        raise RuntimeError("Both trycloudflare and localhost.run tunnels failed to establish a public HTTPS URL")

    vram_after = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"\n=== ALL READY in {time.time() - t_start:.1f}s ===", flush=True)
    print(f"GPU_VRAM={vram_after}", flush=True)
    print(f"MODELS={asr_model} + {llm_model} + {tts_model} + {clone_model}", flush=True)
    print(f"LIVE_URL={url}/demo#key={API_KEY}", flush=True)


if __name__ == "__main__":
    main()
