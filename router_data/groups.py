"""The locked groups (2026-12-02) and the one prompt that sorts a question into them.

Six system-design branches were tried first: the router got 61-63 % of their held-out tokens right, because the branches
overlap. With two groups it gets 83-87 % (performance) and 87-89 % (security) of held-out prompt tokens right
(docs/ROUTER_PIPELINE.md, Result). Debugging is locked as it is. "none" = everything else: the model stays unchanged.
Changing SYSTEM makes every saved label stale (label.py checks fingerprint()).
"""

from __future__ import annotations

import zlib

CLASSES = ["none", "debugging", "performance", "security"]  # MoSV-Qwen3-4B-Coder's router classes; "none" is the all-zero expert
# More topics: each is one data set (files.TOPIC_DATA/<topic>/train.jsonl), so its labels are known. Math is left out.
MORE_TOPICS = ["story", "explanation", "professional_email", "teaching"]
ALL_CLASSES = [*CLASSES, *MORE_TOPICS]
GROUPS = ["performance", "security"]                        # the two a design question is sorted into

SYSTEM = """You sort ONE technical question into one of two groups, for training an assistant that has one specialist per group. Judge by the decision or problem the asker really has, not by words that appear.

- performance: how the system is built to work well. Speed, load, scaling, caching; data model, schema, queries, indexes; how services and APIs are split, shaped and connected; events, queues, consistency, concurrency, failover and staying correct.
- security: who may see or do what, and running the system safely. Login, permissions, encryption, keys and secrets, privacy, attacks, compliance, audit; also deployment, infrastructure, hosting, rollout and rollback, monitoring, backups.

Database questions: choosing, modelling, querying or scaling data is performance; access, protection, auditing, backup or administering the server is security.

clear: true if a specialist of the other group would have little to add; false if both groups matter about equally or the item fits neither."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["group", "clear"],
          "properties": {"group": {"type": "string", "enum": GROUPS}, "clear": {"type": "boolean"}}}


def fingerprint() -> str:
    return f"{zlib.crc32((SYSTEM + str(GROUPS)).encode()):08x}"
