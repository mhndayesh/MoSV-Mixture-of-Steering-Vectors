"""llama.cpp: start a server on a card, stream one answer. Cards, ports and the program come from mosv.toml."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from mosv.config import CONFIG, path

SERVER = path("tools", "llama_server", "llama.cpp/build/bin/llama-server")
ROCM_SERVER = Path(r"C:\Users\mhnda\.lmstudio\extensions\backends\llama.cpp-win-x86_64-amd-rocm-avx2-2.86.1\llama-server.exe")
ROCM_VENDOR_BIN = Path(r"C:\Users\mhnda\.lmstudio\extensions\backends\vendor\win-llama-rocm-vendor-v6\bin")
ROCM_CARDS = (("ROCm0", 8101), ("ROCm1", 8102))  # ROCm0 = headless 16 GB, ROCm1 = display 16 GB
WRITER = CONFIG.get("writer", {})
CARDS = tuple(zip(WRITER.get("cards", ["Vulkan0"]), WRITER.get("ports", [8101, 8102])))
LOOP_WINDOW, LOOP_REPEATS, LOOP_CHECK_EVERY = 400, 4, 200  # chars, earlier copies, chars between checks
SHORT_LOOP_WINDOW, SHORT_LOOP_REPEATS = 80, 6


def start(model: Path, card: str, port: int, slot_ctx: int, slots: int, kv: str = "f16", extra: tuple = (),
          backend: str = "vulkan") -> subprocess.Popen:
    use_rocm = backend == "rocm" or card.startswith("ROCm")
    exe = ROCM_SERVER if use_rocm else SERVER
    if not exe.exists():
        raise SystemExit(f"llama-server not found at {exe}: set [tools] llama_server in mosv.toml")
    env = None
    if use_rocm:
        # Filter custom tq-vulkan-only flags like `-bs` and prepend LM Studio's ROCm vendor DLL folder
        clean_extra = [f for f in extra if f != "-bs"]
        if "--no-mmap" not in clean_extra:
            clean_extra.append("--no-mmap")
        cmd = [str(exe), "-m", str(model), "-dev", card, "-ngl", "999", "--host", "127.0.0.1", "--port", str(port),
               "--no-webui", "--jinja", "-fa", "on", "-c", str(slot_ctx * slots), "-np", str(slots),
               "-t", "10", "-tb", "14", "-b", "2048", "-ub", "512", "-ctk", kv, "-ctv", kv, *clean_extra]
        env = os.environ.copy()
        for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            if env.get(var, "").strip() in ("-1", ""):
                env.pop(var, None)
        env["PATH"] = str(ROCM_VENDOR_BIN) + os.pathsep + str(exe.parent) + os.pathsep + env.get("PATH", "")
    else:
        cmd = [str(exe), "-m", str(model), "-dev", card, "-ngl", "99", "--port", str(port), "-fa", "on",
               "-c", str(slot_ctx * slots), "-np", str(slots), "-b", "4096", "-ub", "1024", "-ctk", kv, "-ctv", kv, *extra]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(1200):
        if proc.poll() is not None:
            raise SystemExit(f"server on {card} exited early with code {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return proc
        except Exception:
            time.sleep(0.15)
    proc.terminate()
    raise SystemExit(f"server on {card} did not start")


def is_loop(text: str) -> bool:
    if len(text) > LOOP_WINDOW * (LOOP_REPEATS + 1):
        tail = text[-LOOP_WINDOW:]
        if text[:-LOOP_WINDOW].count(tail) >= LOOP_REPEATS:
            return True
    if len(text) > 1200:
        stail = text[-SHORT_LOOP_WINDOW:]
        if stail.strip() and text[:-SHORT_LOOP_WINDOW].count(stail) >= SHORT_LOOP_REPEATS:
            return True
    return False


def answer(row: dict, port: int, max_new: int, sampling: str, seed: int = 0, thinking: str = "off", guide: str = "") -> dict:
    """Stream one answer to row["prompt"]; closing the stream on a loop makes llama-server stop that slot.

    sampling = the sampler settings as a JSON string; thinking = "on" or "off"; guide = an optional system message.
    """
    system = [{"role": "system", "content": guide}] if guide else []
    request = {"messages": [*system, {"role": "user", "content": row["prompt"]}], **json.loads(sampling), "seed": seed,
               "max_tokens": max_new, "cache_prompt": True, "stream": True, "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"enable_thinking": thinking == "on"}}
    body = json.dumps(request).encode()
    for attempt in range(3):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
        parts, size, checked, finish, tokens = [], 0, 0, None, None
        try:
            with urllib.request.urlopen(req, timeout=7200) as stream:
                for line in stream:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if chunk.get("usage"):
                        tokens = chunk["usage"]["completion_tokens"]
                    for choice in chunk.get("choices", []):
                        text = choice.get("delta", {}).get("content") or ""
                        parts.append(text)
                        size += len(text)
                        finish = choice.get("finish_reason") or finish
                    if size - checked >= LOOP_CHECK_EVERY:
                        checked = size
                        if is_loop("".join(parts)):
                            finish = "loop"
                            break
            ans = "".join(parts)
            if tokens is None:
                tokens = max(1, len(ans) // 4) if ans else 0
            if finish is None:
                finish = "length" if ans else "error"
            return {"id": row["id"], "prompt": row["prompt"], "answer": ans, "tokens": int(tokens), "finish": finish}
        except Exception:  # noqa: BLE001
            if attempt == 2:
                return {"id": row["id"], "prompt": row["prompt"], "answer": "", "tokens": 0, "finish": "error"}
            time.sleep(2 * (attempt + 1))
