"""llama.cpp: start a server on a card, stream one answer. Cards, ports and the program come from mosv.toml."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

from v6_0_1.config import CONFIG, path

SERVER = path("tools", "llama_server", "llama.cpp/build/bin/llama-server")
WRITER = CONFIG.get("writer", {})
CARDS = tuple(zip(WRITER.get("cards", ["Vulkan0"]), WRITER.get("ports", [8101, 8102])))
LOOP_WINDOW, LOOP_REPEATS, LOOP_CHECK_EVERY = 400, 4, 200  # chars, earlier copies, chars between checks


def start(model: Path, card: str, port: int, slot_ctx: int, slots: int, kv: str = "f16", extra: tuple = ()) -> subprocess.Popen:
    if not SERVER.exists():
        raise SystemExit(f"llama-server not found at {SERVER}: set [tools] llama_server in mosv.toml")
    cmd = [str(SERVER), "-m", str(model), "-dev", card, "-ngl", "99", "--port", str(port), "-fa", "on",
           "-c", str(slot_ctx * slots), "-np", str(slots), "-b", "4096", "-ub", "1024", "-ctk", kv, "-ctv", kv, *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise SystemExit(f"server on {card} did not start")


def is_loop(text: str) -> bool:
    tail = text[-LOOP_WINDOW:]
    return len(text) > LOOP_WINDOW * (LOOP_REPEATS + 1) and text[:-LOOP_WINDOW].count(tail) >= LOOP_REPEATS


def sampling_fields(sampling: str, seed: int) -> dict:
    if sampling == "greedy":
        return {"temperature": 0}
    return {**json.loads(sampling), "seed": seed}


def answer(row: dict, port: int, max_new: int, sampling: str = "greedy", seed: int = 0, thinking: str = "off",
           guide: str = "") -> dict:
    """Stream one answer; closing the stream on a loop makes llama-server stop that slot."""
    system = [{"role": "system", "content": guide}] if guide else []
    request = {"messages": [*system, {"role": "user", "content": row["prompt"]}], **sampling_fields(sampling, seed),
               "max_tokens": max_new, "stream": True, "stream_options": {"include_usage": True}}
    if thinking != "template":
        request["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    body = json.dumps(request).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t, parts, size, checked, finish, tokens, thought = time.time(), [], 0, 0, None, None, []
    with urllib.request.urlopen(req, timeout=7200) as stream:
        for line in stream:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                thought.append(delta.get("reasoning_content") or "")
                text = delta.get("content") or ""
                parts.append(text)
                size += len(text)
                finish = choice.get("finish_reason") or finish
            if size - checked >= LOOP_CHECK_EVERY:
                checked = size
                if is_loop("".join(parts)):
                    finish = "loop"
                    break
    text = "".join(parts)
    return {"id": row["id"], "source": row["source"], "prompt": row["prompt"], "answer": text,
            "tokens": tokens, "chars": len(text), "finish": finish, "seconds": round(time.time() - t, 2),
            "thinking": "".join(thought)}
