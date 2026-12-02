# Router data pipeline

A full worked example: the router of MoSV-Qwen3-4B-Coder (classes locked 2026-12-02). To use your own groups, change
`router_data/groups.py` and `sources.py`, or only write `train.jsonl` and `held.jsonl` (`{"label", "prompt"}`, optional `"answer"`) in
a folder and train with `--router-data FOLDER`. Parts of this example's data (the old design pool, bug reports, everyday
prompts) are research data that is not in the repo; `fetch` gets the public part.

The router sends every token to one of four classes. It is trained first, then the experts.

| Class | What goes in | Where its data comes from |
|---|---|---|
| `debugging` | bug reports | one data set, one topic: no labeling needed (locked) |
| `performance` | speed, scaling, caching, data models and queries, services and APIs, events, consistency, failover | design questions, sorted by Haiku |
| `security` | access, encryption, privacy, attacks, audit, deployment, hosting, rollout, monitoring, backups | design questions, sorted by Haiku |
| `none` | everything else: the model stays unchanged | everyday prompts |

Database questions: choosing, modelling, querying or scaling data is `performance`; access, auditing, backup or
administering the server is `security`. The definition Haiku gets is `router_data/groups.py`, the only copy.

## Run it, start to end (PowerShell, repo root)

```powershell
python -m router_data.fetch                  # 0. download the public sources (about 700 MB, skipped if there)
python -m router_data.collect                # 1. read, filter, drop repeats and locked prompts
python -m router_data.label --limit 30       # 2. look at 30 labels first (costs about a cent)
python -m router_data.label                  #    label the rest (24,152 of 24,175 labeled, 23 failed: 17 min, $2.78; a rerun does only what is missing)
python -m router_data.build                  # 3. join everything -> train.jsonl, held.jsonl
$env:MOSV_MODEL = "qwen4b"
python -m mosv.train --run router_v1 --router-only --router-data data_review/router_data    # 4. the router
python -m router_data.write_answers --per-group 100                                           # 5. the model writes the answers
python -m router_data.eval_answers --card Vulkan0                                             # 6. base answers to compare with, while the other card trains
python -m mosv.train --run NAME --data data_review/qwen4b/groups_train.jsonl --reuse-router checkpoints/qwen4b/router_v1/router.pt   # 7. the experts
```

Step 7 needs answers with the topics named `debugging`, `performance`, `security`. Own answers work too (`--data FILE`).
One command can do steps 4 and 7 together: `--data FILE --router-data data_review/router_data`.

## How to make data in groups

1. **Choose few groups that do not overlap.** If a person would often say "both", merge them. Six branches got
   61-63 % of unseen tokens right; two groups got 86-87 %. More data did not fix the six (100 -> 900 prompts per
   branch: +6 to 8 points).
2. **One data set, one topic? Use it as it is** (debugging, everyday prompts). **Mixed data set? Sort it** with one
   Haiku call per question. A site name is only a hint: part of the DBA questions are about security, and the other way round.
3. **Write the group definitions as decisions, not keywords**, and say where the border cases go (databases above).
4. **Look at 30 labels before paying for all.** Check the border cases by hand.
5. **Filter first, then label:** a fitting tag, votes, an answer, not closed, 60+ words, 3,000 characters at most, prose.
6. **Never let dev or test prompts in** (`collect.locked()`), drop repeats, and hold out one prompt in ten. A prompt and
   all its answers stay on one side: copies on both sides made an earlier check read 78-84 % when it was about 50 %.
7. **Do not cut the big groups.** The training counts every class the same.
8. **Add answers, not only prompts.** The router also picks for every answer token.
9. **More of a weak group:** add tags to `fetch.TAGS` or a reader to `sources.SOURCES`, then rerun steps 1-4.

Changing the groups: edit `groups.py`, move `labels.jsonl` away (a stamp refuses to mix old and new labels), run again.

## Memory

To fit the router, the model's hidden state is kept at every sampled token (16 per prompt, 128 per answered text): for
Gemma 4 12B 3,840 numbers each. The all-topics Gemma router has 78,620 texts: about 1.9 million sampled tokens, which
would need about 44 GB of RAM and 14.6 GB of card memory per layer if kept in memory (estimate, 2026-12-02; the run was
stopped before). So they go to disk in 2.5 GB pieces and are read back piece by piece while the card trains: at most
5 GB of RAM, about 49 GB of disk for that run, deleted at the end (`mosv/router.py`, `Store`).

## Files

| File | Job |
|---|---|
| `router_data/groups.py` | the locked classes and the sorting prompt |
| `router_data/fetch.py`, `sources.py` | downloads with checksums; one reader and filter per source |
| `router_data/collect.py`, `label.py`, `build.py` | steps 1, 2, 3 |
| `router_data/write_answers.py`, `eval_answers.py` | the training answers; answers to compare models with |
| `mosv/router.py` | fitting and checking the router (step 4) |
| `tests/test_router_data.py` | tests |
| `data_review/router_data/` | `rows`, `labels`, `train`, `held` (private, not in git) |

Sources: Software Engineering, DBA, Information Security, Stack Overflow, Server Fault and DevOps Stack Exchange
(CC BY-SA), and architecture decision records. Keep the data private.

## Result

Router (`router_v1`, Qwen3-4B, 36,458 texts, 19 min), tokens of unseen text sent to the right expert (range over the
three layers; 4,137 held-out texts):

| | none | debugging | performance | security |
|---|---|---|---|---|
| Prompts | 99-100 % | 97-98 % | 83-87 % | 87-89 % |
| Answers | 99-100 % | 99-100 % | 94-96 % | 62-67 % (only 8 answers) |

Experts (`experts3`, 350 answers, 11 min, 10.2 GB, best step 50): held-out loss 1.205 -> 0.519 (the plain model told the
rules: 0.433). On 120 prompts nobody trained on, base -> trained, plain prompts, yes/no checks (Haiku):

| | Behavior | Guard | Better / worse | Mean tokens | Cut at 2,048 tokens |
|---|---|---|---|---|---|
| debugging (40) | 0.09 -> 0.59 | 0.97 -> 1.00 | 39 / 0 | 1,533 -> 912 | 0 -> 0 |
| performance (40) | 0.21 -> 0.47 | 0.50 -> 0.62 | 26 / 2 | 1,544 -> 1,488 | 10 -> 1 |
| security (40) | 0.34 -> 0.78 | 0.70 -> 0.75 | 29 / 2 | 1,538 -> 1,431 | 9 -> 1 |

The checks ask for the taught habits; they do not test whether the facts are right. One judging round, no locked test yet.
