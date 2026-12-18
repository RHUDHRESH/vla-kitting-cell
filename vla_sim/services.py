"""Start/stop the local model servers (llama.cpp, whisper.cpp). Everything binds to 127.0.0.1."""
from __future__ import annotations

import atexit
import os
import subprocess
import time
import urllib.request
from pathlib import Path

TOOLS = Path(os.environ.get("VLA_TOOLS", "/root/vla-tools"))
MODELS = TOOLS / "models"
LLM_MODEL = Path(os.environ.get("VLA_LLM", MODELS / "Qwen3-1.7B-Q8_0.gguf"))
STT_MODEL = MODELS / "ggml-base.en-q8_0.bin"
PIPER_BIN = TOOLS / "piper/piper"
PIPER_VOICE = MODELS / "en_US-lessac-medium.onnx"

LLM_URL, STT_URL = "http://127.0.0.1:8081", "http://127.0.0.1:8082"
_procs: list[subprocess.Popen] = []


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def _start(cmd: list[str], health: str, name: str, timeout: float = 180) -> None:
    if _healthy(health):
        return
    log = open(f"/tmp/{name}.log", "w")
    _procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _healthy(health):
            print(f"[services] {name} ready in {time.time() - t0:.1f}s", flush=True)
            return
        if _procs[-1].poll() is not None:
            raise RuntimeError(f"{name} exited; see /tmp/{name}.log")
        time.sleep(0.5)
    raise TimeoutError(f"{name} not healthy after {timeout}s; see /tmp/{name}.log")


def start_llm(threads: int = 6) -> None:
    _start([str(TOOLS / "llama.cpp/build/bin/llama-server"), "-m", str(LLM_MODEL),
            "--host", "127.0.0.1", "--port", "8081", "-c", "4096", "-t", str(threads),
            "--jinja", "--no-webui"], LLM_URL + "/health", "llm")


def start_stt(threads: int = 4) -> None:
    _start([str(TOOLS / "whisper.cpp/build/bin/whisper-server"), "-m", str(STT_MODEL),
            "--host", "127.0.0.1", "--port", "8082", "-t", str(threads)],
           STT_URL + "/", "stt")


@atexit.register
def stop_all() -> None:
    for p in _procs:
        if p.poll() is None:
            p.terminate()
