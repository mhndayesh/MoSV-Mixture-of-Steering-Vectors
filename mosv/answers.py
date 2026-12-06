"""Write answers with llama.cpp on the cards named in mosv.toml, in one of two ways:

  plain  the user's prompt alone: how the model answers by itself, and how the trained model is tested;
  told   the same prompt with the topic's rules (behaviors.guide) in a system message: the teacher's answers.

Settings, the same for every answer so that numbers compare: the model's recommended sampling with every sampler
written out, thinking off, a q8_0 KV cache, 2,048 new tokens at most. How many answers a card writes at once comes
from the model's slots (model.py, mosv.toml). The server start, the streaming request and the loop stop rule are in
llama.py.

Other modules call record(). Every answer is appended the moment it ends; a rerun skips what is already written.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mosv.behaviors import guide, has_rules
from mosv.core import recommended_sampling  # reads the model's own generation_config.json
from mosv.files import append_row, read_rows
from mosv.llama import CARDS, answer, start
from mosv.model import TARGET, need

SLOTS = TARGET.slots  # parallel answers per card, in the order of the [writer] cards in mosv.toml
SLOT_CTX = 3072    # tokens one answer may use in total: prompt + rules + answer
KV = "q8_0"        # KV cache type
MAX_NEW = 2048     # answer tokens at most


def job_seed(seed: int, row_id: str, variant: str, copy: int) -> int:
    """A fixed sampling seed for one answer, so a rerun writes the same text. crc32 works for any id format."""
    return seed * 100003 + zlib.crc32(f"{row_id}|{variant}|{copy}".encode())


def slot_ports(use: list[tuple[str, int, int]]) -> list[int]:
    """One port entry per parallel slot, interleaved across cards so small batches use every card at once."""
    return [port for i in range(max((n for _, _, n in use), default=0)) for _, port, n in use if i < n]


def record(rows: list[dict], plan: dict[str, int], model: Path, out: Path, seed: int = 6, card: str | None = None) -> int:
    """Answer every prompt in `rows` as the plan says and append the answers to `out`. Returns how many failed.

    plan maps a variant to a number of copies, e.g. {"plain": 1, "told": 2} = one plain answer and two told answers
    per prompt. card = a llama.cpp device name such as "Vulkan0": write on that card only, so another one can train
    meanwhile. A topic with no rules (none, math_solving) cannot be told, so it only gets its plain answers.
    """
    done = {(r["id"], r["variant"], r["copy"]) for r in read_rows(out)}
    todo = [(row, variant, copy) for row in rows for variant, copies in plan.items()
            if variant == "plain" or has_rules(row["topic"])
            for copy in range(copies) if (row["id"], variant, copy) not in done]
    if not todo:
        return 0
    need(TARGET.hf / "generation_config.json", model)
    sampling = json.dumps(recommended_sampling(TARGET.hf))  # answer() takes the sampler settings as a JSON string
    use = [(c, port, n) for (c, port), n in zip(CARDS, SLOTS) if card in (None, c)]
    ports = slot_ports(use)  # one entry per slot, interleaved across cards so small runs do not starve card 2
    free = queue.Queue()  # the slots not writing right now. Picking the card by job number instead let one card queue
    for port in ports:    # answers beyond its slots while the other card sat idle (measured 2026-11-30: 379 tok/s on two cards)
        free.put(port)
    lock, failed, t0, count = threading.Lock(), [], time.time(), [0]

    def work(numbered: tuple) -> None:
        _, (row, variant, copy) = numbered
        ask = {"id": row["id"], "prompt": row["prompt"]}  # the row shape answer() expects
        rules = guide(row["topic"]) if variant == "told" else ""
        port = free.get()
        try:
            got = answer(ask, port, MAX_NEW, sampling, job_seed(seed, row["id"], variant, copy), "off", rules)
        except Exception as error:  # noqa: BLE001 - one failed answer must not stop a long run: report it, a rerun retries it
            with lock:
                failed.append((row["id"], variant, copy))
                print(f"answer failed {row['id']} {variant} {copy}: {type(error).__name__}: {error}", flush=True)
            return
        finally:
            free.put(port)
        with lock:  # one writer at a time keeps the lines of the file whole
            append_row(out, {"id": row["id"], "topic": row["topic"], "variant": variant, "copy": copy,
                             "prompt": row["prompt"], "answer": got["answer"], "tokens": got["tokens"] or 0,
                             "finish": got["finish"]})
            count[0] += 1
            if count[0] % 25 == 0 or count[0] == len(todo):
                print(f"answers {count[0]}/{len(todo)}, {round(time.time() - t0)} s", flush=True)

    servers = []
    try:
        for name, port, n in use:  # one llama-server per card, each with its own separate slots
            servers.append(start(model, name, port, SLOT_CTX, n, KV, TARGET.server_flags))
        with ThreadPoolExecutor(len(ports)) as pool:  # one thread per slot: every slot always has an answer to write
            list(pool.map(work, enumerate(todo)))
    finally:
        for s in servers:
            s.terminate()
        for s in servers:
            s.wait()  # wait until the VRAM is really free before the next stage starts its own servers
    print(f"answers done: {len(todo) - len(failed)} written, {len(failed)} failed, {round(time.time() - t0)} s", flush=True)
    return len(failed)
