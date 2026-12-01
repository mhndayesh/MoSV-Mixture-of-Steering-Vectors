"""Measure the one-model writer on the real Qwen3-4B: is its text the training model's text, and how fast is it?

One card only. Memory is capped below the card's size, so a too-big setting fails instead of spilling into system RAM
(that is what makes the PC crawl). Train prompts only.

    python -m one_model.bench --answers 24 --new 256 --fidelity --train-step      # fixed load, stop tokens ignored
    python -m one_model.bench --answers 64 --real                                 # real answers, up to 2,048 tokens
(ai-training-rocm-windows venv, repo root, MOSV_MODEL=qwen4b)
"""

from __future__ import annotations

import argparse
import os
import time

MEMORY_SHARE = 0.90


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--answers", type=int, default=24)
    p.add_argument("--real", action="store_true", help="stop at the stop token, up to 2,048 new tokens, half of them told the rules")
    p.add_argument("--new", type=int, default=128, help="tokens per answer (stop tokens are ignored, so the load is fixed)")
    p.add_argument("--steer", default="checkpoints/qwen4b/qwen_sd_dbg/steer_0069.pt", help="experts to write with; empty = plain model")
    p.add_argument("--fidelity", action="store_true", help="also compare with the training forward pass, token by token")
    p.add_argument("--train-step", action="store_true", help="also run one real training step in the same process")
    p.add_argument("--torch-hip", default="0", help="HIP 0 = the card without the display")
    args = p.parse_args(argv)
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = args.torch_hip
    import torch
    torch.cuda.set_per_process_memory_fraction(MEMORY_SHARE, 0)

    import v6.train
    v6.train.torch = torch
    from one_model.writer import LANES, Job, Writer, use_fast_cores
    use_fast_cores()
    from v6_0_1.files import DATA, prompts, read_rows
    from v6_0_1.model import make_steer
    from v6_0_1.train import load_learner, pairs, teach

    gb = lambda: round(torch.cuda.max_memory_allocated() / 1e9, 2)  # noqa: E731
    t = time.time()
    tok, model, softcap, width = load_learner(torch)
    print(f"{torch.cuda.get_device_name(0)}, model loaded {time.time() - t:.0f} s, {gb()} GB", flush=True)
    steer = None
    if args.steer:
        state = torch.load(args.steer, map_location="cpu", weights_only=False)["steer"]
        steer = make_steer(state["classes"], width, "cuda:0")
        steer.load(state)
        steer.attach(model)

    rows = [{**r, "answer": ""} for r in prompts("system_design", "train", 4 * args.answers)]
    greedy, sampled = {"temperature": 0, "top_k": 0, "top_p": 1.0}, {"temperature": 0.7, "top_k": 20, "top_p": 0.8}
    stop = tuple(model.generation_config.eos_token_id) if args.real else ()
    new = 2048 if args.real else args.new
    half = args.answers // 2 if args.real else 0
    ids = [a for a, _ in pairs(tok, rows[:half], told=True)] + [a for a, _ in pairs(tok, rows[half:])]
    ids = [i for i in ids if len(i) < LANES[-1][1] - 256][:args.answers]

    writer = Writer(model, steer, stop=stop)
    writer.run([Job(ids[0], 16)], sampled)  # warm-up: the first kernels
    torch.cuda.reset_peak_memory_stats()
    for name, sampling in (("sampled", sampled), *([("greedy", greedy)] if args.fidelity else [])):
        torch.cuda.synchronize()
        t = time.time()
        done = writer.run([Job(i, new, seed=n) for n, i in enumerate(ids)], sampling)
        torch.cuda.synchronize()
        took, made = time.time() - t, sum(len(j.out) for j in done)
        ends = {f: sum(j.finish == f for j in done) for f in ("stop", "length")}
        print(f"{name}: {len(done)} answers, prompts {sum(map(len, ids))} tokens, wrote {made} tokens in {took:.1f} s = "
              f"{made / took:.0f} tok/s, ends {ends}, peak {gb()} GB", flush=True)

    if args.fidelity:
        same = total = 0
        gaps = []
        with torch.inference_mode():
            for j in done:
                logits = model(input_ids=torch.tensor([j.prompt + j.out], device="cuda:0"), use_cache=False).logits[0]
                at = logits[len(j.prompt) - 1:-1].float()
                want = torch.tensor(j.out, device="cuda:0")
                same += int((at.argmax(-1) == want).sum())
                total += len(j.out)
                best = at.max(-1).values
                gaps += (best - at.gather(1, want[:, None]).squeeze(1)).tolist()
        print(f"fidelity: the training forward picks the same token {same}/{total} = {same / total:.4f}; where it differs, "
              f"the written token scores at most {max(gaps):.3f} below the best", flush=True)

    if args.train_step and steer is not None:
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(steer.parameters(), lr=1e-3, weight_decay=0.0)
        batch = pairs(tok, [r for r in read_rows(DATA / "train.jsonl")][:16])
        for step in range(2):
            t = time.time()
            loss = teach(torch, model, softcap, opt, steer, batch, 4096)
            print(f"train step {step}: loss {loss:.4f}, {time.time() - t:.1f} s, peak {gb()} GB", flush=True)
        t = time.time()
        done = Writer(model, steer).run([Job(i, 64, seed=n) for n, i in enumerate(ids)], sampled)
        print(f"wrote again with the trained experts: {sum(len(j.out) for j in done)} tokens in {time.time() - t:.1f} s, "
              f"peak {gb()} GB", flush=True)
        print("sample:", tok.decode(done[0].out)[:300].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
