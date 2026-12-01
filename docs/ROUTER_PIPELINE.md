# Router data pipeline - LOCKED by the owner 2026-12-02

The router sends every token to one of four classes. It is trained first, then the experts.

| Class | What goes in | Where its data comes from |
|---|---|---|
| `debugging` | bug reports | one data set, one topic: no labeling needed (locked) |
| `performance` | speed, scaling, caching, data models and queries, services and APIs, events, consistency, failover | design questions, sorted by Haiku |
| `security` | access, encryption, privacy, attacks, audit, deployment, hosting, rollout, monitoring, backups | design questions, sorted by Haiku |
| `none` | everything else: the model stays unchanged | everyday prompts |

Database questions: choosing, modelling, querying or scaling data is `performance`; access, auditing, backup or
administering the server is `security`. The definition Haiku gets is `router_data/groups.py`, the only copy.

## Run it, start to end (PowerShell, repo root, `ai-training-rocm-windows` venv)

```powershell
python -m router_data.fetch                  # 0. download the public sources (about 700 MB, skipped if there)
python -m router_data.collect                # 1. read, filter, drop repeats and locked prompts
python -m router_data.label --limit 30       # 2. look at 30 labels first (costs about a cent)
python -m router_data.label                  #    label the rest (24,175: 17 min, $2.78; a rerun does only what is missing)
python -m router_data.build                  # 3. join everything -> train.jsonl, held.jsonl
$env:MOSV_MODEL = "qwen4b"
python -m v6_0_1.train --run router_v1 --router-only --router-data data_review/router_data    # 4. the router
python -m router_data.write_answers --per-group 400                                           # 5. the model writes the answers
python -m router_data.eval_answers --card Vulkan0                                             # 6. base answers to compare with, while the other card trains
python -m v6_0_1.train --run NAME --data data_review/qwen4b/groups_train.jsonl --reuse-router checkpoints/qwen4b/router_v1/router.pt   # 7. the experts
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

## Files

| File | Job |
|---|---|
| `router_data/groups.py` | the locked classes and the sorting prompt |
| `router_data/fetch.py`, `sources.py` | downloads with checksums; one reader and filter per source |
| `router_data/collect.py`, `label.py`, `build.py` | steps 1, 2, 3 |
| `router_data/write_answers.py`, `eval_answers.py` | the training answers; answers to compare models with |
| `v6_0_1/router.py` | fitting and checking the router (step 4) |
| `test_router_data.py` | tests |
| `data_review/router_data/` | `rows`, `labels`, `train`, `held` (private, not in git) |

Sources: Software Engineering, DBA, Information Security, Stack Overflow, Server Fault and DevOps Stack Exchange
(CC BY-SA), and architecture decision records. Keep the data private.

## Result

First measurement (about a third of the labels, prompts only, 2026-12-02), tokens of unseen prompts sent to the right
expert: none 99-100 %, debugging 97-98 %, performance 87-89 %, security 85-86 %. Weak: security questions from outside
the security site, 64-65 %. The full run is still training; its numbers replace these.
