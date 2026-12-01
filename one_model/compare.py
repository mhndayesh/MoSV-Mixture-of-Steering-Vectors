"""Answer the same test questions with several sets of vectors on the one model, and judge them with the released rubric.

The plain model, the released vectors and a new run answer under identical conditions: same engine (writer.py), same
sampling, same seed per question, no rules told. Haiku's v6.0.1 yes/no checks judge every answer alone. Questions are
test prompts (never trained on): all debugging ones first, then system design up to --count.

    python -m one_model.compare --new vectors_direct/steer_0069.pt      # MOSV_MODEL=qwen4b, ai-training venv, one card
"""

from __future__ import annotations

import argparse
import json
import os

RELEASED = "qwen_sd_dbg/steer_0069.pt"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--new", required=True, help="checkpoint inside the runs folder")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--torch-hip", default="0")
    args = p.parse_args(argv)
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = args.torch_hip
    import torch
    from one_model.train import MEMORY_SHARE, write
    torch.cuda.set_per_process_memory_fraction(MEMORY_SHARE, 0)
    import v6.train
    v6.train.torch = torch
    from one_model.writer import Writer, use_fast_cores
    from v6_0_1 import checks
    from v6_0_1.behaviors import fingerprint
    from v6_0_1.evaluate import compare, summary
    from v6_0_1.files import RESULTS, RUNS, claim, prompts
    from v6_0_1.model import ROOT, TARGET, make_steer
    from v6_0_1.train import load_learner

    use_fast_cores()
    name = args.new.replace("/", "_").removesuffix(".pt")
    data = ROOT / "data_review" / "one_model" / f"compare_{name}"
    claim(data, fingerprint(), fresh=False)
    rows = prompts("debugging", "test", 10**6)
    rows += prompts("system_design", "test", args.count - len(rows))
    print({t: sum(r["topic"] == t for r in rows) for t in ("debugging", "system_design")}, flush=True)
    tok, model, _, width = load_learner(torch)
    sampling, stop = v6.train.recommended_sampling(TARGET.hf), tuple(model.generation_config.eos_token_id)
    found, repeat = {}, {}
    for label, file in (("base", None), ("released", RELEASED), ("new", args.new)):
        steer = None
        if file:
            state = torch.load(RUNS / file, map_location="cpu", weights_only=False)["steer"]
            steer = make_steer(state["classes"], width, "cuda:0")
            steer.load(state)
        print(label, file, flush=True)
        answers = write(tok, Writer(model, steer, stop=stop), rows, {"plain": 1}, data / f"{label}.jsonl", 6, sampling)
        first = checks.run(answers, data / f"{label}_checks.jsonl", 1)
        found[label] = summary(answers, first)
        again = {checks.key(v): v["pass"] for v in checks.run(answers, data / f"{label}_checks.jsonl", 2)}
        pairs = [(v["pass"][k], again[checks.key(v)][k]) for v in first if checks.key(v) in again for k in v["pass"]]
        repeat[label] = round(sum(a == b for a, b in pairs) / len(pairs), 3)
    report = {"questions": len(rows), "released": RELEASED, "new": args.new, "checker_repeat": repeat,
              "released_vs_base": compare(found["base"], found["released"]), "new_vs_base": compare(found["base"], found["new"]),
              "new_vs_released": compare(found["released"], found["new"])}
    (RESULTS / f"one_model_compare_{name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for pair in ("released_vs_base", "new_vs_base", "new_vs_released"):
        for topic, r in report[pair].items():
            print(f"{pair:17s} {topic:14s} behavior {r['base']['behavior']:.3f} -> {r['trained']['behavior']:.3f} | guard "
                  f"{r['base']['guard']:.2f} -> {r['trained']['guard']:.2f} | tokens {r['base']['tokens']} -> "
                  f"{r['trained']['tokens']} | better on {r['trained_wins_pct']}%", flush=True)
    print("checker repeat", repeat, flush=True)


if __name__ == "__main__":
    main()
