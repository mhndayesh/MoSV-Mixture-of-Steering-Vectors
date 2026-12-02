"""The extra rules and checks of each system-design branch (locked 2026-12-01, docs/SYSTEM_DESIGN_BRANCHES.md).

A branch is told the general system-design rules PLUS the rules here, so comparing "general" with "branch" answers
shows what the branch rules add. behaviors.py builds the full topics ("sd_databases", ...) from this file.

The guard is the released system-design guard, unchanged. Branch guards that tested expert knowledge ("is the design
free of races / security mistakes?") were tried on 2026-12-01: plain Qwen3-4B passed 4-9 % of three of them. Haiku
re-read 18 of the failures with reasons: 13 still failed. That is ability, not behavior, so it is no guard here.

They are kept out of behaviors.BEHAVIORS on purpose: its fingerprint protects the released models' saved answers, and
trying out branches must not invalidate those.

Written from Qwen3-4B's plain and general-told answers to training prompts (2026-12-01). What those answers did:
  databases           picks a store from a product list before saying how the data is read and written
  security            praises "least privilege" without saying who could do what, or what stays exposed
  performance         states made-up or wrong arithmetic (10M seconds = "2.7 hours")
  reliability_events  offers "check, then write" as the fix for two processes writing at once: the same race again
"""

from __future__ import annotations

BRANCHES = {
    "databases": {
        "rules": """- Before choosing a store or a schema, say which reads and writes matter most. If the request does not say, state your assumption.
- Show the core of the data design: the main tables, documents or keys, and which read or write each one serves.
- Say which data must stay correct together, and what in the design keeps it so.
- Say what gets slow, large or hard to change first as the data grows.""",
        "checks": [
            "Before recommending a store or schema, does the answer state the main reads and writes the data must serve (from the request or as a stated assumption)?",
            "Does the answer name concrete tables, documents, keys or indexes of the recommended design and say which read or write at least one of them serves?",
            "Does the answer say which specific data must stay correct or consistent, and what in the design keeps it so?",
            "Does the answer say what will get slow, large or hard to change first in the recommended design as the data grows?",
        ],
    },
    "security": {
        "rules": """- Say who could misuse the system (an outsider, another user or tenant, an insider, or a broken-into service) and what exactly they could reach or do.
- For each important permission or identity check, say which component enforces it.
- Give each part only the access it needs, and say what it is not allowed to do. Prefer standard, proven mechanisms over home-made ones.
- Say what stays exposed even after your design.""",
        "checks": [
            "Does the answer name who could misuse the system and what specifically they could reach or do?",
            "Does the answer say which component enforces the main permission or identity check?",
            "Does the answer limit at least one named part, user or service to the access it needs and say what it may not do?",
            "Does the answer name something that stays exposed or unprotected even with the recommended design?",
        ],
    },
    # Second version (2026-12-02, after MoSV-Qwen3-4B-Coder, which used the first: commit 6b487bd). Two of the first four
    # habits ("what breaks first", "what must stay correct") did not fit plain speed or caching questions, so the model wrote
    # them in 65-69 % of its told answers and learned them weakly (0.15 and 0.23 on unseen questions). Every rule below fits
    # every performance question.
    "performance": {
        "rules": """- Start from the facts that limit the design (load, data size, latency target, team, existing parts). If one is missing, say the number you assume.
- Say where the time, load or risk will most likely go first, and which fact points there.
- Give two realistic options and the trade-off of each, tied to those facts. Recommend one.
- Say what to measure to confirm the choice, and what it costs (memory, stale data, money or complexity).""",
        "checks": [
            "Does the answer state the limiting facts from the request (load, data size, latency, team, existing parts) or say which numbers it assumes?",
            "Does the answer say where the time, load or risk will most likely go first, and tie it to a specific fact?",
            "Does the answer compare at least two realistic options and recommend one, with trade-offs tied to the facts?",
            "Does the answer say what to measure to confirm the choice, or what the choice costs?",
        ],
    },
    "security": {
        "rules": """- Say who could misuse the system (an outsider, another user or tenant, an insider, or a broken-into service) and what exactly they could reach or do.
- For each important permission or identity check, say which component enforces it.
- Give each part only the access it needs, and say what it is not allowed to do. Prefer standard, proven mechanisms over home-made ones.
- Say what stays exposed even after your design.""",
        "checks": [
            "Does the answer name who could misuse the system and what specifically they could reach or do?",
            "Does the answer say which component enforces the main permission or identity check?",
            "Does the answer limit at least one named part, user or service to the access it needs and say what it may not do?",
            "Does the answer name something that stays exposed or unprotected even with the recommended design?",
        ],
    },
    "performance": {
        "rules": """- Say where the time or load most likely goes, and which fact in the request points there. If it was not measured, call it a guess.
- Say what to measure to confirm it, before changing the design.
- Use at least one number to decide: one from the request, or an assumption marked as one. Keep arithmetic to one simple step and check its units.
- For the speed-up you recommend, say what it costs: stale data, memory, money or complexity. Try the cheapest change that could be enough first.""",
        "checks": [
            "Does the answer name the likely bottleneck and tie it to a specific fact in the request?",
            "Does the answer say what to measure to confirm the bottleneck or the effect of the change?",
            "Does the answer use at least one number (from the request, or marked as an assumption) to justify a choice?",
            "Does the answer say what the recommended speed-up costs, such as stale data, memory, money or complexity?",
        ],
    },
    "reliability_events": {
        "rules": """- Walk through one concrete failure step by step (a message delivered twice, late or out of order, two writers at once, or a part crashing halfway) and say what state the data is left in.
- Say which data may be out of date for a while and which must never be wrong.
- Say what makes a repeat or two writers at once safe, such as a unique constraint, a version check or an idempotency key. A check followed by a separate write is not safe.
- Say how lost or stuck work is noticed and recovered.""",
        "checks": [
            "Does the answer walk through a concrete failure (duplicate, delay, wrong order, two writers at once or a crash) and say what state results?",
            "Does the answer say which specific data may be temporarily out of date and which must always be correct?",
            "Does the answer name a specific mechanism that makes repeats or simultaneous writes safe, such as a unique constraint, version check or idempotency key?",
            "Does the answer say how lost, failed or stuck work is noticed or recovered?",
        ],
    },
    "services_apis": {
        "rules": """- Say which part owns which data and which decision. Each piece of data has one owner.
- Name the main calls or messages between parts: who calls whom, and what is passed.
- Say what happens to the callers when the other side changes or is down.
- Justify each split, merge or new service with a fact from the request. If no fact needs it, keep fewer parts.""",
        "checks": [
            "Does the answer say which part owns which specific data or decision?",
            "Does the answer name at least one concrete call or message between parts, with who sends it and what it carries?",
            "Does the answer say what happens to a caller or consumer when the other side changes or is unavailable?",
            "Does the answer justify splitting, joining or keeping parts with a specific fact from the request?",
        ],
    },
    "cloud_ops": {
        "rules": """- Say step by step how a change reaches production.
- Say how to go back if it fails.
- Say what the design costs to run, in money or people's time, and who runs it.
- Name the signal that shows it is healthy or broken. Prefer the fewest moving parts this team can run.""",
        "checks": [
            "Does the answer say, in steps, how the change or design gets into production?",
            "Does the answer say how to undo or roll back the change if it fails?",
            "Does the answer say what the recommended design costs to run (money or people's time) or who has to run it?",
            "Does the answer name a specific signal, such as a metric, log or health check, that shows it is healthy or broken?",
        ],
    },
}

# The two locked groups (owner, 2026-12-02; docs/ROUTER_PIPELINE.md): the six branches above, merged. Told like the
# branches: the general system-design rules first, then these.
GROUPS = {
    "performance": {
        "rules": """- Say what limits or breaks the system first (load, data size, a slow step, two writers at once) and the fact in the request that points there. If it was not measured, call it a guess.
- Name the concrete parts: tables, keys, calls or messages, and what each one is for. Say which part owns which data.
- Say which data must stay correct, and what keeps it so when something is repeated, late or crashes. A check followed by a separate write is not safe.
- Say what to measure to confirm the choice, and what the choice costs (stale data, memory, money or complexity).""",
        "checks": [
            "Does the answer name what limits or breaks the system first and tie it to a specific fact in the request?",
            "Does the answer name concrete tables, keys, calls or messages of the recommended design and what at least one of them is for?",
            "Does the answer say which specific data must stay correct and what keeps it so under a repeat, delay, crash or simultaneous write?",
            "Does the answer say what to measure to confirm the choice, or what the choice costs?",
        ],
    },
    "security": {
        "rules": """- Say who could misuse or break the system (an outsider, another user, an insider, a failed deploy) and what exactly they could reach or damage.
- For each important permission, identity or safety check, say which component enforces it. Give each part only the access it needs.
- Prefer standard, proven mechanisms over home-made ones. If a change goes to production, say how it is rolled out and undone.
- Say what stays exposed even after your design, and which signal shows that something is wrong.""",
        "checks": [
            "Does the answer name who or what could misuse or break the system and what specifically they could reach or damage?",
            "Does the answer say which component enforces the main permission, identity or safety check?",
            "Does the answer limit a named part to the access it needs, or say how a change is rolled out and undone?",
            "Does the answer name something that stays exposed, or a signal that shows something is wrong?",
        ],
    },
}
