# System-design branches - REPLACED on 2026-12-02

> **History.** A record of an earlier generation, true when written. Its commands no longer run on `main`: the code it
> names is at git tag `pre-cleanup-2026-12-01` (up to v6.0.1 on Gemma) or commit `8de5985` (after it). Current method: [QUICKSTART.md](../QUICKSTART.md).

The owner merged the six branches into two groups, `performance` and `security`: the router could not tell six apart
(61-63 % of unseen tokens). Now: [ROUTER_PIPELINE.md](../ROUTER_PIPELINE.md). Below is the history.

Six branches under `system_design`, plus `general` (the parent). Definitions used for labeling live in
`reports/label_design_branches.py` (`BRANCHES`); this file holds the decision and why.

| Branch | Distinct habit to teach |
|---|---|
| `databases` | start from how data is read and written, then choose |
| `security` | name what is protected, from whom, and what is left exposed |
| `performance` | find the bottleneck and a number before proposing a fix |
| `reliability_events` | say what happens on duplicates, delays and crashes |
| `services_apis` | say who owns what, and what breaks when it changes |
| `cloud_ops` | cover rollout, rollback, cost and who runs it |
| `general` | today's five system-design rules |

## Rules

- A branch needs its own habits, not only its own words: experts teach how to answer, not facts.
- Every branch keeps the general system-design habits too: the router picks one expert per token.
- Labels come first. A branch gets its own expert only if its rules beat the general rules by at least 15 points on
  the branch checks, with the guard dropping at most 10. Otherwise its prompts stay in the shared expert.
- Own expert: about 420 prompts (300 train, 60 dev, 60 test).
- Not branches: frontend / realtime, data pipelines, monitoring (too little data on 2026-12-01).

## Status

Labeled 2026-12-01 with Haiku: 3,630 of 3,630, 0 failed (`data_review/system_design_raw/branches.jsonl`, not in git).
Main branch repeated on 91.5 % of 200 items labeled twice; second branch on 76.5 %. 92 % of items got a second branch.

| Branch | Kept (score >= 13) | Near-miss (12) | All suitable | Short of 420 |
|---|---|---|---|---|
| `services_apis` | 239 | 115 | 992 | 181 |
| `reliability_events` | 182 | 65 | 534 | 238 |
| `databases` | 130 | 59 | 522 | 290 |
| `performance` | 74 | 23 | 193 | 346 |
| `cloud_ops` | 62 | 57 | 577 | 358 |
| `security` | 54 | 27 | 344 | 366 |
| `general` | 101 | 41 | 468 | - |

Weak point: `general` repeats least (17 of 24; the swaps are mostly with `services_apis`).

## Rules and checks (2026-12-01)

Written in `v6_0_1/branches.py`, v6.0.1 style: the general system-design rules plus four branch rules, four yes/no
checks, and the released system-design guard. Tests: `test_branches.py`. Owner, 2026-12-01: keep the latest model's
methods and style.

Trial: branch checks on answers saved from the released build (train prompts, no branch rules told), judged twice.

| Branch | Prompts | Plain | General-told | Guard, told | Repeat (plain / told) |
|---|---|---|---|---|---|
| `databases` | 25 | 0.24 | 0.26 | 0.72 | 98 / 97 % |
| `security` | 11 | 0.43 | 0.36 | 0.73 | 91 / 95 % |
| `performance` | 25 | 0.35 | 0.45 | 0.84 | 96 / 97 % |
| `reliability_events` | 25 | 0.11 | 0.07 | 0.40 | 94 / 96 % |
| `services_apis` | 25 | 0.31 | 0.28 | 0.60 | 91 / 96 % |
| `cloud_ops` | 10 | 0.17 | 0.03 | 0.80 | 96 / 100 % |

There is room on every branch and the checks repeat. Not measured yet: whether the model follows the branch rules when
told (the gate). Small samples: security and cloud_ops. Watch: performance check b4 is already 1.00 general-told, and
the reliability guard of 0.40 would drop many answers at the keep rule.
