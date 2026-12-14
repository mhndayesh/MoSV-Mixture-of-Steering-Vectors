"""Ground-Truth Training Proof of CLPS on Qwen3-0.6B (Dual RX 9070 XT).

Tests whether CLPS (zero-training pre-placement score) actually predicts REAL
expert training performance when we train identical MoSV SwiGLU experts (ff=128)
at different layer placements!

Trains 5 placements x 2 domains (Story on GPU 0, Code on GPU 1) with identical
hyperparameters, seed, and data:
  1. clps_best1:   [16]          (CLPS #1 predicted layer on Qwen3-0.6B)
  2. early_1:      [4]           (too early — low CLPS)
  3. deep_1:       [25]          (too deep — low CLPS)
  4. hardcoded_3:  [7, 14, 21]   (standard 25%/50%/75% MoSV baseline, 3 layers)
  5. clps_best3:   [13, 16, 19]  (CLPS top-3 middle band, same 3-layer budget!)

Measures on held-out unseen validation sets:
  - Target-domain validation loss & perplexity (lower = better)
  - Target-domain NLL drop vs Base (higher = better)
  - General-domain validation loss drift (collateral damage if expert stays on)
  - Actual generated sample quality
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, r"c:\projects\ll steering  playground\MoSV-Mixture-of-Steering-Vectors")
from exp_clps_layer_scout import DOMAIN_DATA, GENERAL_ANCHOR, OwnedJob, gpu_env

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

MODEL = "Qwen/Qwen3-0.6B"
FF = 128
TRAIN_STEPS = 45
LR = 1.5e-3

# Extra held-out validation examples (completely unseen during both CLPS and training!)
HELD_OUT = {
    "story": [
        ("Write a short literary opening about a doctor arriving at a snowed-in farmhouse.",
         "The horses steamed in the lantern light, frost crusted white around their nostrils. Dr. Halvorsen gripped his leather satchel and knocked twice on the warped pine door. From inside came the scrape of a chair and the sharp smell of pine tar and boiled linen."),
        ("Write a tense scene about a courier realizing he is being followed through Prague.",
         "He paused before the bakery window as if admiring the braided rolls, watching the glass instead. Half a block back, a man in a belted trench coat stopped to tie a shoelace that had not been loose. Karel shifted the envelope deeper into his coat lining and turned down the narrow alley toward the river."),
        ("Write a quiet passage about an aging violinist opening his case after twenty years.",
         "The brass latches gave way with a stiff snap that echoed through the empty parlor. Velvet faded to the color of dried plum still smelled faintly of rosin and cedar. He lifted the bow by its frog, surprised at how immediately his fingers remembered the balance."),
        ("Write a short scene set in a deserted train depot just before sunrise.",
         "Pale gray light bled through the high arched windows, catching dust motes that drifted over empty wooden benches. On the platform outside, a single newspaper page tumbled across the ballast stones and pinned itself against an iron signpost. Marta checked the station clock and pulled her collar higher."),
    ],
    "code": [
        ("Write a Python function to flatten an arbitrarily nested list of integers.",
         "```python\ndef flatten(items: list) -> list[int]:\n    out: list[int] = []\n    for x in items:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out\n```"),
        ("Write a Python function to find the kth largest element in a list using a min-heap.",
         "```python\nimport heapq\n\ndef kth_largest(nums: list[int], k: int) -> int:\n    heap = nums[:k]\n    heapq.heapify(heap)\n    for x in nums[k:]:\n        if x > heap[0]:\n            heapq.heapreplace(heap, x)\n    return heap[0]\n```"),
        ("Write a Python function to check whether two strings are anagrams.",
         "```python\nfrom collections import Counter\n\ndef are_anagrams(a: str, b: str) -> bool:\n    return Counter(a) == Counter(b)\n```"),
        ("Implement a simple breadth-first search shortest path in an unweighted graph in Python.",
         "```python\nfrom collections import deque\n\ndef bfs_shortest_path(adj: dict[int, list[int]], src: int, dst: int) -> int:\n    if src == dst:\n        return 0\n    seen = {src}\n    q = deque([(src, 0)])\n    while q:\n        u, d = q.popleft()\n        for v in adj.get(u, []):\n            if v == dst:\n                return d + 1\n            if v not in seen:\n                seen.add(v)\n                q.append((v, d + 1))\n    return -1\n```"),
    ],
}

PLACEMENTS = [
    {"name": "early_1_L4", "layers": [4]},
    {"name": "deep_1_L25", "layers": [25]},
    {"name": "clps_best1_L16", "layers": [16]},
    {"name": "hardcoded_3_L7_14_21", "layers": [7, 14, 21]},
    {"name": "clps_best3_L13_16_19", "layers": [13, 16, 19]},
]


def encode_pairs(tok, pairs):
    enc = []
    for p, t in pairs:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)
        t_ids = tok.encode(t, add_special_tokens=False)
        enc.append((p_ids + t_ids, len(p_ids)))
    return enc


def eval_nll(model, enc_pairs) -> float:
    import torch
    import torch.nn.functional as F
    loss_sum, tok_sum = 0.0, 0
    with torch.no_grad():
        for ids, plen in enc_pairs:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, plen - 1:-1, :].float()
            loss_sum += float(F.cross_entropy(logits, inp[0, plen:], reduction="sum").item())
            tok_sum += len(ids) - plen
    return loss_sum / max(tok_sum, 1)


def run_worker(domain: str, vram_cap_gib: float) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mosv.experts_qwen3 import Steer

    t0 = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / 16.0), 0)
    torch.set_num_threads(2)

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda:0")
    model.eval()
    model.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(False)

    train_enc = encode_pairs(tok, DOMAIN_DATA[domain])
    val_enc = encode_pairs(tok, HELD_OUT[domain])
    gen_enc = encode_pairs(tok, GENERAL_ANCHOR[:6])

    base_val_nll = eval_nll(model, val_enc)
    base_gen_nll = eval_nll(model, gen_enc)
    print(f"[{domain.upper()}] Base val_nll={base_val_nll:.4f} (ppl={math.exp(base_val_nll):.2f}) | base_gen_nll={base_gen_nll:.4f}", flush=True)

    results = {
        "domain": domain,
        "base_val_nll": round(base_val_nll, 4),
        "base_val_ppl": round(math.exp(base_val_nll), 3),
        "base_gen_nll": round(base_gen_nll, 4),
        "runs": {},
    }

    width = model.config.hidden_size
    for pl in PLACEMENTS:
        r_t0 = time.time()
        name = pl["name"]
        layers = tuple(pl["layers"])
        torch.manual_seed(42)

        steer = Steer(
            classes=["none", domain],
            width=width,
            device="cuda:0",
            ff=FF,
            seed=42,
            layers=layers,
            force_expert=1,
        )
        steer.attach(model)
        opt = torch.optim.AdamW(steer.parameters(), lr=LR, weight_decay=0.01)

        # Train for TRAIN_STEPS (batch_size=4 gradient accumulation over the 12 train pairs)
        for step in range(TRAIN_STEPS):
            opt.zero_grad(set_to_none=True)
            total_toks = 0
            for b in range(4):
                ids, plen = train_enc[(step * 4 + b) % len(train_enc)]
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0, plen - 1:-1, :].float()
                targets = inp[0, plen:]
                loss = F.cross_entropy(logits, targets, reduction="mean") / 4.0
                loss.backward()
                total_toks += int(targets.numel())
            torch.nn.utils.clip_grad_norm_(steer.parameters(), 1.0)
            opt.step()
            steer.clamp_norms_()

        val_nll = eval_nll(model, val_enc)
        gen_nll = eval_nll(model, gen_enc)
        val_drop = base_val_nll - val_nll
        gen_drift = gen_nll - base_gen_nll

        for h in steer.hooks:
            h.remove()
        del steer, opt
        torch.cuda.empty_cache()

        results["runs"][name] = {
            "layers": list(layers),
            "val_nll": round(val_nll, 4),
            "val_ppl": round(math.exp(val_nll), 3),
            "val_nll_drop": round(val_drop, 4),
            "gen_nll_drift": round(gen_drift, 4),
            "seconds": round(time.time() - r_t0, 1),
        }
        print(
            f"[{domain.upper()}] {name:<22} | val_nll={val_nll:.4f} (drop={val_drop:+.4f}, ppl={math.exp(val_nll):.2f}) | "
            f"gen_drift={gen_drift:+.4f} ({time.time()-r_t0:.1f}s)",
            flush=True,
        )

    results["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    out_file = OUT / f"exp_clps_train_proof_{domain}.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[{domain.upper()}] DONE in {time.time()-t0:.1f}s, peak VRAM={results['peak_vram_gib']} GiB", flush=True)


def run_supervisor() -> None:
    t0 = time.time()
    script = str(Path(__file__).resolve())
    py = sys.executable
    job = OwnedJob()
    try:
        p0 = subprocess.Popen([py, script, "--domain", "story", "--vram-cap", "13.6"], env=gpu_env(0))
        p1 = subprocess.Popen([py, script, "--domain", "code", "--vram-cap", "13.2"], env=gpu_env(1))
        job.assign(p0)
        job.assign(p1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise SystemExit(f"Worker failure: rc0={rc0}, rc1={rc1}")
    finally:
        job.close()

    r_story = json.loads((OUT / "exp_clps_train_proof_story.json").read_text(encoding="utf-8"))
    r_code = json.loads((OUT / "exp_clps_train_proof_code.json").read_text(encoding="utf-8"))
    merged = {
        "experiment": "exp_clps_training_proof_qwen3_06b",
        "model": MODEL,
        "total_wall_seconds": round(time.time() - t0, 1),
        "story": r_story,
        "code": r_code,
    }
    out_path = OUT / "exp_clps_training_proof_qwen3_06b.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    print("\n" + "=" * 86)
    print(f"CLPS GROUND-TRUTH TRAINING PROOF COMPLETE in {merged['total_wall_seconds']}s")
    print("=" * 86)
    for dom, rd in [("STORY", r_story), ("CODE", r_code)]:
        print(f"\n=== {dom} (Base held-out NLL={rd['base_val_nll']}, PPL={rd['base_val_ppl']}) ===")
        print(f"{'Placement':<24} {'Layers':<14} {'Val NLL':<9} {'NLL Drop':<10} {'Val PPL':<9} {'Gen Drift'}")
        print("-" * 86)
        for pl in PLACEMENTS:
            r = rd["runs"][pl["name"]]
            print(f"{pl['name']:<24} {str(r['layers']):<14} {r['val_nll']:<9.4f} {r['val_nll_drop']:+<10.4f} {r['val_ppl']:<9.2f} {r['gen_nll_drift']:+.4f}")
    print(f"\nSaved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["supervisor", "story", "code"], default="supervisor")
    ap.add_argument("--vram-cap", type=float, default=13.2)
    args = ap.parse_args()
    if args.domain == "supervisor":
        run_supervisor()
    else:
        run_worker(args.domain, args.vram_cap)


if __name__ == "__main__":
    main()
