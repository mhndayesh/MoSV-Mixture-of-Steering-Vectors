"""MoSV v2 Writing Reward: span-weighted 4-way comparative judge + anti-slop programmatic penalties.

Supports both:
- 7-dimension single-item scoring (`WEIGHTS`, `compute_reward`, `score_batch`)
- Fast 4-way comparative scoring (`score_group_sync`) returning `good_spans` & `bad_spans`
  so GRPO can nudge the exact responsible sentences instead of spreading 1 scalar over 1,000 tokens.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LMSTUDIO_DIR = Path(r"C:\Users\mhnda\.lmstudio")
LMS_CLI = LMSTUDIO_DIR / "bin" / "lms.exe"
LOCAL_JUDGE_MODEL_KEY = "qwen4-35b-a3b"
LOCAL_JUDGE_GGUF = (
    LMSTUDIO_DIR / "models" / "unsloth" / "Qwen4-35B-A3B-GGUF" / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
)
LOCAL_JUDGE_ROCM_SERVER = (
    LMSTUDIO_DIR / "extensions" / "backends" / "llama.cpp-win-x86_64-amd-rocm-avx2-2.86.1" / "llama-server.exe"
)
LOCAL_JUDGE_ROCM_VENDOR_BIN = (
    LMSTUDIO_DIR / "extensions" / "backends" / "vendor" / "win-llama-rocm-vendor-v6" / "bin"
)

WEIGHTS = {
    "instruction_adherence": 0.20,
    "narrative_progression": 0.20,
    "lore_consistency": 0.15,
    "prose_quality": 0.15,
    "character_behavior": 0.10,
    "emotional_depth": 0.10,
    "originality": 0.10,
}

EXPERT_RUBRICS = {
    "general": (
        "Balanced Literary Craft: strong scene-by-scene progression and stakes; show-don't-tell concrete action "
        "over abstract summary; distinct believable characters with subtext-rich natural dialogue; fresh restrained "
        "prose without purple prose or AI clichés; and earned, unsentimental endings (penalize neat moralizing "
        "wrap-ups or forced upbeat epilogues)."
    ),
    "prose": (
        "Prose Craft: natural varied sentence rhythm; concrete sensory detail over abstract telling; "
        "scene-appropriate pacing; clean narrative voice without purple prose, cliché metaphors, or filler."
    ),
    "narrative": (
        "Narrative & Plot: clear cause-and-effect progression; character choices alter events; "
        "organic conflict and tension; meaningful turns without convenient deus-ex-machina fixes."
    ),
    "character_dialogue": (
        "Character & Dialogue: distinct voices and motives revealed through action and subtext; "
        "proportional emotional reactions; natural friction/disagreement without 'as you know' lore-dump dialogue."
    ),
    "world_continuity": (
        "World & Continuity: strict consistency with established facts, timeline, geography, and physical rules; "
        "lived-in setting emerging naturally from daily life, culture, and constraints rather than encyclopedia exposition."
    ),
}

PREAMBLE_RE = re.compile(
    r"^(?:sure[,!:\s]|here(?:'s| is)\b|certainly[,!:\s]|of course[,!:\s]|i(?:'d| would) be happy)",
    re.I,
)

SLOP_PHRASES = (
    "palpable", "testament to", "tapestry of", "symphony of", "chills down",
    "breath caught", "knuckles turned white", "electric silence", "unspoken promise",
    "weight of the world", "a dance of", "echoed in the stillness", "eyes widened in",
    "let out a breath", "didn't realize they were holding",
)

JUDGE_SYSTEM = """You are a strict literary critic evaluating a creative-writing response to a prompt.
Score each of the 7 dimensions from 0.0 to 10.0, and assign a penalty from 0.0 to 5.0 for concrete defects.

Context-dependent scoring rules:
- Judge against what the prompt actually asks for. A slow, quiet, or emotional scene must NOT be penalized for lacking action.
- A short poem, flash fiction, or character sketch should be judged at its requested scale.
- Penalize only real defects: contradictions, repetitive loops, chat preambles ("Sure, here is..."), cliché overload, or dropped prompt constraints.

Return ONLY a JSON object with this exact schema:
{
  "instruction_adherence": <0-10>,
  "narrative_progression": <0-10>,
  "lore_consistency": <0-10>,
  "prose_quality": <0-10>,
  "character_behavior": <0-10>,
  "emotional_depth": <0-10>,
  "originality": <0-10>,
  "penalty": <0-5>
}"""

GROUP_JUDGE_SYSTEM = """You are an unforgiving fiction editor ranking {n} anonymous drafts (labeled {labels}) for the same prompt.
Compare them directly against each other so stronger drafts clearly separate from weaker ones.

Target craft focus ({expert}):
{rubric}

Rules:
- Judge what is actually written, not length or fancy adjectives. Never reward verbosity or purple prose.
- Context matters: a quiet character moment should NOT be penalized for lacking action.
- Penalize chat preambles, AI clichés, repetition, dropped prompt rules, or abrupt cutoffs.
- For each label, score 0.0-10.0 on:
  S = target craft focus ({expert})
  I = instruction adherence (follows prompt constraints, tone, POV, scale)
  Q = overall writing quality (clarity, voice, engagement)
  penalty = 0.0-5.0 for serious defects (0.0 if clean)
- Also quote 1-2 short exact phrases/sentences (`good_spans`) that earned points and 1-2 short exact phrases (`bad_spans`) that lost points.

Return ONLY valid JSON:
{{
  "scores": {{
    "A": {{
      "S": 0.0, "I": 0.0, "Q": 0.0, "penalty": 0.0,
      "good_spans": ["exact quote from draft"],
      "bad_spans": ["exact quote from draft"],
      "note": "max 6 words"
    }}
  }}
}}"""


READER_STAGE_RULES: dict[str, tuple[str, str]] = {
    "CH1_OPEN": (
        "R1 = The Hook (1-5: immediately sparks curiosity and pulls the reader into page 1)",
        "R2 = Story Promise & Restraint (1-5: sets clear tone/promise WITHOUT rushing climax or wrapping up early)",
    ),
    "CH1_MID": (
        "R1 = First Active Protagonist Choice (1-5: character actively drives scene friction rather than staying passive)",
        "R2 = Seamless Rhythm Continuation (1-5: matches CURRENT CHAPTER SO FAR cadence without stalling or ending early)",
    ),
    "CH1_END": (
        "R1 = Chapter-1 Inciting Turn (1-5: lands an earned turn locking the novel's conflict into motion)",
        "R2 = Pull Into Chapter 2 (1-5: compels turning to Ch 2; score 1 if it wraps up like a standalone short story)",
    ),
    "CH_BRIDGE_OPEN": (
        "R1 = Seamless Novel-by-Novel Chapter Bridge (1-5: honors prior chapter ending, time-skip, or POV switch naturally without clumsy recap dumps)",
        "R2 = Renewed Chapter Momentum (1-5: establishes fresh forward pull without resolving the chapter prematurely)",
    ),
    "CH_MID": (
        "R1 = Mid-Chapter Tension Escalation (1-5: stakes, conflict, or leverage shift meaningfully across the passage)",
        "R2 = Anti-Slump Drive (1-5: seamless continuation from CURRENT CHAPTER SO FAR with zero repetitive monologue or premature wrap-up)",
    ),
    "CH_TURN_END": (
        "R1 = Earned Novel-Specific Chapter Turn (1-5: fresh complication, reveal, or shift rather than a formulaic cliché)",
        "R2 = Page-Turn Hook (1-5: leaves strong forward pull into the next chapter rather than closing the book)",
    ),
    "PENULTIMATE_CLIMAX_END": (
        "R1 = Climax Convergence & Earned Choice (1-5: threads collide at peak pressure via high-cost character agency, zero deus-ex-machina)",
        "R2 = Emotional Resonance & Finale Setup (1-5: evokes real tension/dread/catharsis propelling into the final chapter)",
    ),
    "NOVEL_FINALE": (
        "R1 = Story Promise Payoff & Emotional Resonance (1-5: genuinely fulfills the story's promise and makes the reader feel something)",
        "R2 = Ending & Lingering Impact (1-5: resonates after the final line; penalize rushed 1-paragraph summary or preachy moralizing)",
    ),
    "FULL_CH1": (
        "R1 = Chapter-1 Genesis Shape (1-5: strong opening hook + lived-in world + active mid-chapter build)",
        "R2 = Inciting Chapter-1 Turn (1-5: propels into Chapter 2 without prematurely ending the novel)",
    ),
    "FULL_CH2_3": (
        "R1 = Seamless Inter-Chapter Bridge & Rhythm (1-5: connects naturally from the preceding chapter's prose and ending)",
        "R2 = Full-Chapter Escalation & Turn (1-5: zero mid-chapter sag; ends on an earned escalating turn)",
    ),
    "FULL_MID": (
        "R1 = Sustained Full-Chapter Pacing Curve (1-5: rises and breathes cleanly from opening through middle with zero urge to skim)",
        "R2 = Meaningful Chapter Shift & Hook (1-5: alters story state by the end of the chapter)",
    ),
    "FULL_PENULTIMATE": (
        "R1 = Penultimate Climax Build & Convergence (1-5: brings major threads to peak confrontation without mid-chapter sag)",
        "R2 = High-Cost Turn Into Final Chapter (1-5: earned decisive choice setting up the final resolution)",
    ),
    "FULL_FINALE": (
        "R1 = Earned Full-Chapter Resolution & Emotional Resonance (1-5: delivers emotional weight without rushing)",
        "R2 = Payoff & Lingering Final Line (1-5: sticks with the reader afterward; zero preachy wrap-up)",
    ),
    "ESCALATE_2CH": (
        "R1 = Two-Chapter Arc & `## Chapter` Handoff (1-5: places a natural chapter break and bridges across chapters seamlessly)",
        "R2 = Compounding Momentum Across Both Chapters (1-5: Chapter B escalates beyond Chapter A with zero mid-run slump)",
    ),
    "ENDGAME_2CH": (
        "R1 = Penultimate Climax-to-Finale Handoff (1-5: peaks in the first chapter, breaks cleanly at `## Chapter`, and transitions into earned aftermath)",
        "R2 = Ultimate Novel Payoff & Lingering Impact (1-5: fulfills the book's promise with lasting resonance)",
    ),
    "STANDALONE_STORY": (
        "R1 = Opening Hook & Sustained Tension Curve (1-5: instant intrigue that builds smoothly without middle sag)",
        "R2 = Earned Payoff & Lingering Impact (1-5: memorable, emotionally earned ending without clichés)",
    ),
}

V5_READER_JUDGE_SYSTEM = """You are an unforgiving reader-focused novel editor ranking {n} anonymous drafts (labeled {labels}) for the same writing task.
Use the 1-5 Reader Enjoyment Scale (1 = Lost the reader, 2 = Weak/dragging, 3 = Solid/engaging, 4 = Strong page-turner, 5 = Couldn't put it down). Spread scores honestly across drafts so stronger craft separates clearly from weaker or sagging drafts.

Score EVERY draft on 4 Always-On Reader Pillars (1-5) + 2 Task-Specific Structural Rules (1-5):
  V = Voice, Rhythm & Readability (1-5: natural, enjoyable prose matching established story rhythm; penalize stiff phrasing, purple prose, or AI clichés)
  P = Pacing & Flow — "Zero Urge to Skim" (1-5: effortless momentum; penalize dragging middle filler, repetitive internal monologue, or rushed summary)
  C = Character Agency & Chemistry (1-5: active choices and sharp, believable dialogue/subtext rather than passive characters)
  W = Clarity & World Immersion (1-5: vivid movie-in-the-mind sensory staging; penalize floating white-void scenes or encyclopedia lore-dumps)
  {r1_desc}
  {r2_desc}

{zone_instruction}

Also assign `penalty` (0.0-5.0 for chat preambles, AI slop clichés, repetition, abrupt cutoffs, or violating task boundaries) and quote 1-2 short exact phrases (`good_spans`) that worked best and 1-2 short exact phrases (`bad_spans`) where prose sagged or used clichés.

Return ONLY valid JSON matching this exact structure for ALL {n} drafts ({labels}):
{json_skeleton}"""

CHAPTER_BREAK_RE = re.compile(r"(?m)^\s*(?:#{1,3}\s*chapter\b|chapter\s+(?:\d+|[ivxlcdm]+|one|two|three|four|five))", re.I)


LENGTH_FIT_DEAD_ZONE = (0.80, 1.30)  # output/reference word-count ratio considered on-target


def length_fit_penalty(answer_words: int, ref_words: int | None) -> float:
    """Penalty in [0, 2] for drafts that miss the reference span's length budget.

    SFT-v3 wrote 553 words against a 2,992-word mid-section reference (0.18x) and ran full chapters to the
    length cap; neither was scored anywhere before. Undershoot is penalized harder than overshoot: thin drafts
    drop required beats entirely, while overshoot at least contains them (and finish=="length" already adds +1.5).
    """
    if not ref_words or ref_words <= 0 or answer_words <= 0:
        return 0.0
    ratio = answer_words / ref_words
    lo, hi = LENGTH_FIT_DEAD_ZONE
    pen = 0.0
    if ratio < lo:
        pen += min(2.0, (lo - ratio) * 4.5)
    elif ratio > hi:
        pen += min(1.5, (ratio - hi) * 2.0)
    return round(pen, 3)


_PUNCT_NORM_RE = re.compile(r"[^a-z0-9' ]+")
_DIGIT_RUN_RE = re.compile(r"\d+")


def _normalize_paragraph(p: str) -> str:
    return _PUNCT_NORM_RE.sub(" ", p.lower()).strip()


def paragraph_repetition_penalty(text: str, sim_threshold: float = 0.62, min_words: int = 15) -> tuple[float, dict]:
    """Penalty in [0, 2.5] for plot-level filler loops that word-level 4-grams miss.

    Two failure modes seen in SFT-v3 full chapters: (a) near-duplicate paragraphs restating the same beat with
    different wording, and (b) template bulletins ("On January 14th he wrote..." x dozens) whose structure repeats
    even though vocabulary varies. Returns (penalty, counts)."""
    import difflib

    paras = [p.strip() for p in re.split(r"\n\s*\n", text or "") if len(p.strip().split()) >= min_words]
    counts: dict[str, object] = {}
    if len(paras) < 6:
        return 0.0, counts
    norms = [_normalize_paragraph(p)[:500] for p in paras]

    # (a) near-duplicate paragraphs vs any earlier paragraph
    n_dup = 0
    for i in range(1, len(norms)):
        if any(difflib.SequenceMatcher(None, norms[i], norms[j]).ratio() >= sim_threshold for j in range(i)):
            n_dup += 1
    dup_frac = n_dup / len(paras)
    counts["near_duplicate_paras"] = n_dup
    pen = min(1.8, (dup_frac - 0.12) * 6.0) if dup_frac > 0.12 else 0.0

    # (b) template openings: same digit-normalized first-4-word prefix in >=3 paragraphs
    prefixes: dict[str, int] = {}
    for nrm in norms:
        toks = _DIGIT_RUN_RE.sub("#", nrm).split()[:4]
        if len(toks) == 4:
            key = " ".join(toks)
            prefixes[key] = prefixes.get(key, 0) + 1
    worst_key, worst_n = max(prefixes.items(), key=lambda kv: kv[1], default=("", 0))
    counts["template_opening_max"] = worst_n
    if len(paras) >= 8 and worst_n >= 3:
        pen += min(1.2, 0.4 * (worst_n - 2))
        counts["template_opening"] = worst_key

    return round(min(2.5, pen), 3), counts


def programmatic_penalty(prompt: str, answer: str, finish: str = "stop", zone_mode: str = "single",
                         ref_words: int | None = None) -> float:
    """Fast deterministic penalty in [0, 5] for loops, truncation, chat preambles, slop, length-fit misses, or empty output."""
    text = (answer or "").strip()
    if not text:
        return 5.0
    penalty = 0.0
    if finish == "loop":
        penalty += 4.0
    elif finish == "length":
        penalty += 1.5
    if PREAMBLE_RE.match(text):
        penalty += 1.0
    lower = text.lower()
    words = lower.split()
    if len(words) >= 40:
        grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
        unique_ratio = len(set(grams)) / len(grams)
        if unique_ratio < 0.55:
            penalty += 2.5
    slop_hits = sum(lower.count(p) for p in SLOP_PHRASES)
    if slop_hits >= 2:
        penalty += min(1.5, 0.4 * (slop_hits - 1))
    if zone_mode == "4zone_2ch" and not CHAPTER_BREAK_RE.search(text):
        penalty += 1.2
    penalty += length_fit_penalty(len(words), ref_words)
    rep_pen, _ = paragraph_repetition_penalty(text)
    penalty += rep_pen
    return min(5.0, round(penalty, 3))


def compute_reward(scores: dict[str, float], judge_penalty: float = 0.0, auto_penalty: float = 0.0) -> float:
    """Compute R(y) = sum(w_i * S_i(y)) - P(y) in [-5.0, 10.0]."""
    weighted = sum(w * max(0.0, min(10.0, float(scores.get(k, 0.0)))) for k, w in WEIGHTS.items())
    total_penalty = max(0.0, float(judge_penalty)) + max(0.0, float(auto_penalty))
    return round(weighted - total_penalty, 4)


def compute_expert_reward(s: float, i: float, q: float, judge_penalty: float = 0.0, auto_penalty: float = 0.0) -> float:
    """Compute R = 0.60*S + 0.25*I + 0.15*Q - P in [-5.0, 10.0]."""
    clip = lambda v: max(0.0, min(10.0, float(v)))
    base = 0.60 * clip(s) + 0.25 * clip(i) + 0.15 * clip(q)
    return round(base - max(0.0, float(judge_penalty)) - max(0.0, float(auto_penalty)), 4)


def compute_v5_reader_reward(pillars: list[float], judge_penalty: float = 0.0, auto_penalty: float = 0.0) -> float:
    """Map 6 1-5 Reader Rubric scores (sum 6..30) onto [0.0, 10.0] minus penalties."""
    clipped = [max(1.0, min(5.0, float(x))) for x in pillars]
    if not clipped:
        return round(-max(0.0, float(auto_penalty)), 4)
    norm_10 = ((sum(clipped) / len(clipped)) - 1.0) * 2.5
    return round(norm_10 - max(0.0, float(judge_penalty)) - max(0.0, float(auto_penalty)), 4)


def trim_prompt_for_judge(prompt: str, max_context_words: int = 2100) -> str:
    """Keep full Story Context + Task + last ~2,100 words of immediate preceding prose so 4 long drafts fit 24.5k/slot."""
    if len(prompt) <= 15000 or "=== TASK ===" not in prompt:
        return prompt
    ctx_part, task_part = prompt.split("=== TASK ===", 1)
    lines = ctx_part.strip().splitlines()
    header_lines = []
    body_start = 0
    for idx, ln in enumerate(lines):
        if ln.startswith("=== "):
            body_start = idx
            break
        header_lines.append(ln)
    else:
        body_start = len(lines)
    prose_words = "\n".join(lines[body_start:]).split()
    if len(prose_words) <= max_context_words:
        return prompt
    tail_prose = " ".join(prose_words[-max_context_words:])
    header_txt = "\n".join(header_lines).strip()
    return (
        f"{header_txt}\n\n"
        f"=== IMMEDIATE PRECEDING STORY TEXT (FINAL {max_context_words} WORDS BEFORE CONTINUATION) ===\n"
        f"... {tail_prose}\n\n=== TASK ==={task_part}"
    )


def split_text_zones(text: str, zone_mode: str = "single") -> list[tuple[int, int]]:
    """Partition `text` into contiguous character intervals matching `single`, `3zone`, or `4zone_2ch`."""
    L = len(text)
    if L == 0:
        return []
    if zone_mode == "single" or L < 600:
        return [(0, L)]

    breaks = [m.end() for m in re.finditer(r"\n\s*\n", text)]

    def snap(target: int, lo: int, hi: int) -> int:
        cands = [b for b in breaks if lo < b < hi]
        return min(cands, key=lambda b: abs(b - target)) if cands else max(lo + 1, min(hi - 1, target))

    if zone_mode == "4zone_2ch":
        m = CHAPTER_BREAK_RE.search(text, pos=max(1, L // 6))
        ch_split = m.start() if (m and L // 6 <= m.start() <= (5 * L) // 6) else snap(L // 2, L // 4, (3 * L) // 4)
        c0 = snap(int(ch_split * 0.80), max(1, int(ch_split * 0.50)), max(2, ch_split - 1))
        rem = L - ch_split
        c2 = snap(ch_split + int(rem * 0.28), ch_split + 1, max(ch_split + 2, L - 2))
        c3 = snap(ch_split + int(rem * 0.75), min(L - 2, c2 + 1), max(c2 + 2, L - 1))
        if 0 < c0 < c2 < c3 < L:
            return [(0, c0), (c0, c2), (c2, c3), (c3, L)]

    # 3zone: Opening (~25%), Middle (~50%), Ending (~25%)
    c1 = snap(int(L * 0.25), max(1, int(L * 0.12)), max(2, int(L * 0.42)))
    c2 = snap(int(L * 0.75), max(c1 + 1, int(L * 0.58)), max(c1 + 2, int(L * 0.90)))
    if 0 < c1 < c2 < L:
        return [(0, c1), (c1, c2), (c2, L)]
    return [(0, L)]


def zone_span_token_weights(
    text: str,
    offsets: list[tuple[int, int]],
    overall_adv: float,
    zone_advs: list[float] | None = None,
    zone_mode: str = "single",
    good_spans: list[str] | None = None,
    bad_spans: list[str] | None = None,
    bg_scale: float = 0.35,
) -> list[float]:
    """Per-token credit combining independent structural zone advantages (Open/Mid/End) + verbatim good/bad spans."""
    n = len(offsets)
    if n == 0:
        return []
    zones = split_text_zones(text, zone_mode)
    if not zone_advs or len(zone_advs) != len(zones) or len(zones) <= 1:
        return span_token_weights(text, offsets, overall_adv, good_spans, bad_spans, bg_scale=bg_scale)
    if overall_adv == 0.0 and all(z == 0.0 for z in zone_advs):
        return [0.0] * n

    tok_z_adv = [overall_adv] * n
    weights = [0.0] * n
    for idx, (a, b) in enumerate(offsets):
        mid_c = (a + b) // 2
        z_a = zone_advs[-1]
        for (zs, ze), za in zip(zones, zone_advs):
            if zs <= mid_c < ze:
                z_a = za
                break
        tok_z_adv[idx] = z_a
        weights[idx] = z_a * bg_scale

    lower = text.lower()
    if good_spans:
        for ph in good_spans:
            q = (ph or "").strip().lower()
            if len(q) < 4:
                continue
            start = 0
            while True:
                pos = lower.find(q, start)
                if pos == -1:
                    break
                end = pos + len(q)
                for idx, (a, b) in enumerate(offsets):
                    if b > pos and a < end and tok_z_adv[idx] > 0.0:
                        weights[idx] = 1.5 * abs(tok_z_adv[idx])
                start = end

    bad_all = list(bad_spans or []) + [p for p in SLOP_PHRASES if p in lower]
    m = PREAMBLE_RE.match(text.strip())
    if m:
        bad_all.append(m.group(0))
    if bad_all:
        for ph in bad_all:
            q = (ph or "").strip().lower()
            if len(q) < 4:
                continue
            start = 0
            while True:
                pos = lower.find(q, start)
                if pos == -1:
                    break
                end = pos + len(q)
                for idx, (a, b) in enumerate(offsets):
                    if b > pos and a < end:
                        mag = max(abs(overall_adv), abs(tok_z_adv[idx]))
                        if mag > 0.0:
                            weights[idx] = -1.6 * mag
                start = end
    return weights


def span_token_weights(
    text: str,
    offsets: list[tuple[int, int]],
    base_adv: float,
    good_spans: list[str] | None = None,
    bad_spans: list[str] | None = None,
    bg_scale: float = 0.35,
) -> list[float]:
    """Build per-token weights from story advantage + exact quoted good/bad spans + anti-slop phrases.

    2026-12-08 fixes (audit): no signal when the group advantage is 0 (ties / judge fallback used to still push spans);
    good spans inside a below-average draft are neutral (they used to be pushed UP at +0.4); weights scale with |adv|
    (the old 0.5 floor made tiny advantages act like big ones). Bad spans / slop are still pushed down even in a
    winning draft - that token-level credit assignment is the point of span weighting.
    """
    n = len(offsets)
    if n == 0:
        return []
    if base_adv == 0.0:
        return [0.0] * n
    weights = [base_adv * bg_scale] * n
    lower = text.lower()
    mag = abs(base_adv)

    def mark(phrases: list[str], target_w: float) -> None:
        for ph in phrases:
            q = (ph or "").strip().lower()
            if len(q) < 4:
                continue
            start = 0
            while True:
                pos = lower.find(q, start)
                if pos == -1:
                    break
                end = pos + len(q)
                for idx, (a, b) in enumerate(offsets):
                    if b > pos and a < end:
                        weights[idx] = target_w
                start = end

    if good_spans:
        good_w = 1.5 * mag if base_adv > 0 else 0.0
        mark(good_spans, good_w)

    bad_all = list(bad_spans or []) + [p for p in SLOP_PHRASES if p in lower]
    if PREAMBLE_RE.match(text.strip()):
        m = PREAMBLE_RE.match(text.strip())
        if m:
            bad_all.append(m.group(0))
    if bad_all:
        mark(bad_all, -1.6 * mag)

    return weights


def load_deepseek_key(allow_local: bool = False) -> str:
    """Return an active judge endpoint URL or DeepSeek-V3 API key (direct sk-... or OpenRouter sk-or-...)."""
    if os.environ.get("MOSV_JUDGE_URL"):
        return os.environ["MOSV_JUDGE_URL"].strip()
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"].strip()
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    # Prefer open router.txt when present (direct deepseek.txt hit 402 insufficient balance on 2026-12-08)
    for fname, prefix in (("open router.txt", "sk-or-"), ("deepseek.txt", "sk-")):
        p = Path(r"C:\projects\api") / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith(prefix):
                    return s
    if allow_local and LOCAL_JUDGE_GGUF.exists():
        return "local"
    raise SystemExit("No API key found in MOSV_JUDGE_URL, DEEPSEEK_API_KEY, OPENROUTER_API_KEY, open router.txt, or deepseek.txt")


def deepseek_url_and_model(api_key: str, model: str = "deepseek-chat") -> tuple[str, str]:
    if api_key.startswith(("http://", "https://")):
        resolved = LOCAL_JUDGE_MODEL_KEY if model in ("deepseek-chat", "local") else model
        return api_key, resolved
    if api_key.startswith("sk-or-"):
        m = f"deepseek/{model}" if "/" not in model else model
        return "https://openrouter.ai/api/v1/chat/completions", m
    return "https://api.deepseek.com/chat/completions", model


def sample_wddm_vram() -> dict[str, list[float]]:
    """Read Windows WDDM Dedicated & Shared GPU memory (GiB) across adapters via typeperf."""
    try:
        out = subprocess.check_output(
            ["typeperf", "-sc", "1", r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Adapter Memory(*)\Shared Usage"],
            text=True, timeout=8, stderr=subprocess.DEVNULL,
        )
        lines = [l for l in out.splitlines() if l.strip() and not l.startswith(("Exiting", "The command"))]
        if len(lines) < 2:
            return {}
        headers = [h.strip('"') for h in lines[0].split(",")[1:]]
        vals = [round(float(v.strip('"')) / (1024 ** 3), 2) for v in lines[1].split(",")[1:]]
        ded = [v for h, v in zip(headers, vals) if "Dedicated Usage" in h and v > 0.0]
        shr = [v for h, v in zip(headers, vals) if "Shared Usage" in h and v > 0.0]
        return {"dedicated_gib": ded, "shared_gib": shr}
    except Exception:  # noqa: BLE001
        return {}


def build_qwen4_rocm_cmd(
    gguf: Path = LOCAL_JUDGE_GGUF,
    server_exe: Path = LOCAL_JUDGE_ROCM_SERVER,
    port: int = 8199,
    slots: int = 4,
    ctx: int = 98304,
    kv_type: str = "q8_0",
    unified_kv: bool = False,
    tensor_split: str | None = "60,40",
) -> list[str]:
    """Build tuned 2-GPU ROCm 2.86.1 CLI flags for Qwen4-35B-A3B (97.5 gen tok/s, 966 prompt tok/s, 0.00 GiB spill).

    2026-12-09 benchmark matrix (4 concurrent 4-draft chapter judge calls, 13,760 prompt + ~1,400 gen tokens):
      - ctx=338699 / 98304, unified=True, no tensor_split: 60.0s (24.7 gen tok/s, 2.15 GiB shared-RAM spill on display GPU)
      - ctx=98304, q8_0, unified=True,  tensor_split=60,40: 27.0s (82.7 gen tok/s, 0.00 GiB spill)
      - ctx=98304, q8_0, unified=False, tensor_split=60,40: 14.2s (97.5 gen tok/s, 966 prompt tok/s, 13.56/14.66 GiB VRAM)
        Disabling --kv-unified gives each of the 4 slots an isolated 24,576-token slice so Qwen4's Lightning Indexer
        scans 4x fewer KV cells per step while q8_0 preserves 8-bit recall across 4 full-chapter drafts.
    """
    cmd = [
        str(server_exe),
        "--model", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
        "--jinja",
        "--lazy-mode", "off",
        "--ctx-size", str(ctx),
        "--main-gpu", "0",
        "--split-mode", "layer",
        "--ctx-checkpoints", "32",
        "--batch-size", "2048",
        "--ubatch-size", "512",
        "--threads", "16",
        "--threads-batch", "24",
        "--parallel", str(slots),
        "--cache-type-k", kv_type,
        "--cache-type-v", kv_type,
        "--flash-attn", "on",
        "--kv-offload",
        "--load-mode", "none",
        "--override-tensor", "per_layer_token_embd.weight=CPU",
        "--n-cpu-moe", "0",
        "--n-gpu-layers", "999",
    ]
    if unified_kv:
        cmd.append("--kv-unified")
    if tensor_split:
        cmd.extend(["--tensor-split", tensor_split])
    return cmd


def clean_rocm_server_env(vendor_bin: Path, server_dir: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess env for ROCm llama-server, stripping HIP/CUDA_VISIBLE_DEVICES=-1 set by CPU orchestrators."""
    env = dict(os.environ if base_env is None else base_env)
    for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if env.get(var, "").strip() in ("-1", ""):
            env.pop(var, None)
    env["PATH"] = str(vendor_bin) + os.pathsep + str(server_dir) + os.pathsep + env.get("PATH", "")
    return env


@contextmanager
def local_judge_server(
    gguf: Path = LOCAL_JUDGE_GGUF,
    port: int = 8199,
    slots: int = 4,
    ctx: int = 98304,
    kv_type: str = "q8_0",
    unified_kv: bool = False,
    tensor_split: str | None = "60,40",
    mode: str = "rocm",
):
    """Run local Qwen4-35B-A3B judge (direct 4-slot zero-spill ROCm 2.86.1 at 97.5 tok/s, or via lms.exe port 1234)."""
    if mode == "lmstudio":
        if not LMS_CLI.exists():
            raise SystemExit(f"LM Studio CLI not found: {LMS_CLI}")
        subprocess.check_call([str(LMS_CLI), "load", LOCAL_JUDGE_MODEL_KEY, "-y"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            yield "http://127.0.0.1:1234/v1/chat/completions"
        finally:
            subprocess.call([str(LMS_CLI), "unload", LOCAL_JUDGE_MODEL_KEY],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return

    if not gguf.exists():
        raise SystemExit(f"Local judge GGUF not found: {gguf}")
    if not LOCAL_JUDGE_ROCM_SERVER.exists():
        raise SystemExit(f"LM Studio ROCm 2.86.1 llama-server not found: {LOCAL_JUDGE_ROCM_SERVER}")
    cmd = build_qwen4_rocm_cmd(
        gguf=gguf, server_exe=LOCAL_JUDGE_ROCM_SERVER, port=port, slots=slots,
        ctx=ctx, kv_type=kv_type, unified_kv=unified_kv, tensor_split=tensor_split,
    )
    env = clean_rocm_server_env(LOCAL_JUDGE_ROCM_VENDOR_BIN, LOCAL_JUDGE_ROCM_SERVER.parent)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(1200):
            if proc.poll() is not None:
                raise SystemExit(f"Local Qwen4-35B-A3B judge server exited early (code {proc.returncode})")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.15)
        else:
            raise SystemExit(f"Local Qwen4-35B-A3B judge server on port {port} did not start")
        yield f"http://127.0.0.1:{port}/v1/chat/completions"
    finally:
        proc.terminate()
        proc.wait()


def _extract_json_dict(raw: str) -> dict:
    """Parse JSON from model reply without requiring grammar-constrained `response_format`."""
    content = (raw or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end > start:
            return json.loads(content[start:end + 1])
        raise


def _post_deepseek(messages: list[dict], api_key: str, max_tokens: int = 400, model: str = "deepseek-chat",
                   temperature: float = 0.0, seed: int | None = None, force_json_grammar: bool = True) -> dict:
    url, resolved_model = deepseek_url_and_model(api_key, model)
    is_local = api_key.startswith(("http://", "https://"))
    is_lmstudio_proxy = is_local and ":1234/" in url
    req_messages = messages
    if is_lmstudio_proxy and messages and messages[0].get("role") == "system":
        sys_txt = messages[0].get("content", "")
        if "Reasoning effort is set to off." not in sys_txt:
            req_messages = [{"role": "system", "content": "Reasoning effort is set to off.\n" + sys_txt}, *messages[1:]]
    payload: dict = {
        "model": resolved_model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": req_messages,
    }
    # Local Qwen4-35B-A3B follows the prompt's explicit JSON schema natively at full speed without 248k-vocab grammar;
    # only attach grammar-constrained response_format for remote APIs or if explicitly requested on a retry.
    if (not is_local) or (force_json_grammar and not is_lmstudio_proxy):
        payload["response_format"] = {"type": "json_object"}
    if is_local and not is_lmstudio_proxy:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if is_local and seed is not None:
        payload["seed"] = int(seed)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if not is_local:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    if choice.get("finish_reason") not in (None, "stop"):
        raise ValueError(f"judge reply cut off: finish_reason={choice.get('finish_reason')}")
    return _extract_json_dict(choice["message"]["content"] or "")


def _call_deepseek(prompt: str, answer: str, api_key: str, model: str = "deepseek-chat") -> dict:
    user_msg = f"<prompt>\n{prompt}\n</prompt>\n\n<response>\n{answer}\n</response>"
    return _post_deepseek([
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user_msg},
    ], api_key, max_tokens=1200, model=model)


def _num(v, default=None):
    """Judge numbers can come back as 8, "8", "8/10" or "8.5 out of 10"."""
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v or ""))
    return float(m.group(0)) if m else default


def score_group_sync(
    prompt: str,
    candidates: list[dict],
    expert: str = "general",
    api_key: str | None = None,
    model: str = "deepseek-chat",
    seed: int = 0,
    prompt_meta: dict | None = None,
) -> list[dict]:
    """Compare G candidates side-by-side in one shuffled API call and return aligned reward dicts + spans (+ zones for v5)."""
    api_key = api_key or load_deepseek_key()
    meta = prompt_meta or {}
    use_v5_reader = expert == "v5_reader" or bool(meta.get("stage_role"))
    stage_role = str(meta.get("stage_role") or "STANDALONE_STORY")
    zone_mode = str(meta.get("zone_mode") or "single")
    n_zones = 4 if zone_mode == "4zone_2ch" else (3 if zone_mode == "3zone" else 1)

    n = len(candidates)
    labels = [chr(ord("A") + idx) for idx in range(n)]
    order = list(range(n))
    random.Random(seed).shuffle(order)

    ref_words = meta.get("reference_words")
    auto_ps = [programmatic_penalty(prompt, c.get("answer", ""), c.get("finish", "stop"), zone_mode=zone_mode,
                                    ref_words=int(ref_words) if ref_words else None) for c in candidates]
    blocks = []
    for label, orig_idx in zip(labels, order):
        ans = (candidates[orig_idx].get("answer") or "").strip() or "[EMPTY]"
        blocks.append(f"=== DRAFT {label} ===\n{ans}")

    judge_prompt_text = trim_prompt_for_judge(prompt)
    user_msg = f"<prompt>\n{judge_prompt_text}\n</prompt>\n\n" + "\n\n".join(blocks)

    if use_v5_reader:
        r1_desc, r2_desc = READER_STAGE_RULES.get(stage_role, READER_STAGE_RULES["STANDALONE_STORY"])
        if n_zones == 4:
            zone_inst = (
                "Multi-Zone Anti-Slump Scoring (`zones` = 4 integers 1-5): Score each of the 4 structural zones of each draft "
                "independently so a strong Chapter A cannot hide a weak bridge or sagging Chapter B: "
                "`[z1_chA, z2_break_and_bridge, z3_chB_middle, z4_chB_ending]`."
            )
            zone_ex = "[3, 3, 3, 3]"
        elif n_zones == 3:
            zone_inst = (
                "Multi-Zone Anti-Slump Scoring (`zones` = 3 integers 1-5): Score the Opening (~first 25%), Middle (~middle 50%), "
                "and Ending (~final 25%) of each draft INDEPENDENTLY (`[z1_opening, z2_middle, z3_ending]`). If a draft starts "
                "strong (5) but goes downhill in the middle (2), score `[5, 2, ...]` honestly!"
            )
            zone_ex = "[3, 3, 3]"
        else:
            zone_inst = "Zone Score (`zones` = 1 integer 1-5): `[z1_overall]` matching overall section enjoyment."
            zone_ex = [3]
        if isinstance(zone_ex, str):
            zone_ex_list = json.loads(zone_ex)
        else:
            zone_ex_list = zone_ex
        skel_obj = {
            "scores": {
                lb: {
                    "V": 3, "P": 3, "C": 3, "W": 3, "R1": 3, "R2": 3,
                    "zones": zone_ex_list, "penalty": 0.0,
                    "good_spans": ["exact quote from draft"],
                    "bad_spans": ["exact quote from draft"],
                    "note": "max 6 words",
                }
                for lb in labels
            }
        }
        sys_msg = V5_READER_JUDGE_SYSTEM.format(
            n=n, labels=", ".join(labels), r1_desc=r1_desc, r2_desc=r2_desc,
            zone_instruction=zone_inst, json_skeleton=json.dumps(skel_obj, indent=2),
        )
    else:
        rubric = EXPERT_RUBRICS.get(expert, EXPERT_RUBRICS["general"])
        sys_msg = GROUP_JUDGE_SYSTEM.format(n=n, labels=", ".join(labels), expert=expert, rubric=rubric)

    def fallback(reason: str) -> list[dict]:
        return [{"S": 5.0, "I": 5.0, "Q": 5.0, "judge_penalty": 0.0, "auto_penalty": auto_ps[idx],
                 "reward": compute_expert_reward(5.0, 5.0, 5.0, 0.0, auto_ps[idx]),
                 "zones": [3.0] * n_zones, "zone_mode": zone_mode,
                 "good_spans": [], "bad_spans": [], "note": "judge_fallback", "judge_fallback": True,
                 "fallback_reason": reason[:200]} for idx in range(n)]

    req_keys = ("V", "P", "C", "W", "R1", "R2") if use_v5_reader else ("S", "I", "Q")
    parsed, last_err = None, ""
    for attempt in range(3):
        try:
            parsed = _post_deepseek([
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ], api_key, max_tokens=max(2200, 450 + 500 * n), model=model,
               temperature=0.0 if attempt == 0 else 0.3, seed=seed + 97 * attempt,
               force_json_grammar=True)
            by_label = parsed.get("scores", parsed)
            missing = [lb for lb in labels if not isinstance(by_label.get(lb), dict)
                       or any(_num(by_label[lb].get(k)) is None for k in req_keys)]
            if missing:
                raise ValueError(f"judge omitted scores for drafts {missing}")
            break
        except Exception as e:  # noqa: BLE001
            parsed, last_err = None, repr(e)
    if parsed is None:
        return fallback(last_err)

    out = [None] * n
    for label, orig_idx in zip(labels, order):
        item = by_label[label]
        jp = max(0.0, min(5.0, _num(item.get("penalty"), 0.0) or 0.0))
        ap = auto_ps[orig_idx]
        if use_v5_reader:
            pillars = [max(1.0, min(5.0, _num(item.get(k), 3.0))) for k in req_keys]
            raw_z = item.get("zones") if isinstance(item.get("zones"), list) else []
            zones = [max(1.0, min(5.0, _num(z, sum(pillars) / 6.0) or 3.0)) for z in raw_z[:n_zones]]
            while len(zones) < n_zones:
                zones.append(round(sum(pillars) / 6.0, 2))
            if ap >= 4.0:
                r = compute_v5_reader_reward([1.0] * 6, 0.0, ap)
                zones = [1.0] * n_zones
            else:
                r = compute_v5_reader_reward(pillars, jp, ap)
            out[orig_idx] = {
                "pillars": dict(zip(req_keys, pillars)),
                "zones": zones,
                "zone_mode": zone_mode,
                "stage_role": stage_role,
                "judge_penalty": jp,
                "auto_penalty": ap,
                "reward": r,
                "good_spans": list(item.get("good_spans") or []),
                "bad_spans": list(item.get("bad_spans") or []),
                "note": item.get("note", ""),
            }
        else:
            s, i, q = (max(0.0, min(10.0, _num(item.get(k)))) for k in ("S", "I", "Q"))
            r = compute_expert_reward(0.0, 0.0, 0.0, 0.0, ap) if ap >= 4.0 else compute_expert_reward(s, i, q, jp, ap)
            out[orig_idx] = {
                "S": s, "I": i, "Q": q,
                "judge_penalty": jp,
                "auto_penalty": ap,
                "reward": r,
                "good_spans": list(item.get("good_spans") or []),
                "bad_spans": list(item.get("bad_spans") or []),
                "note": item.get("note", ""),
            }
    return out


# ---------------------------------------------------------------------------------------------------------------
# v6: grade every draft against the REAL author's continuation (DeepSeek V4.1 Flash, no thinking, prefix-cached)
# ---------------------------------------------------------------------------------------------------------------

V6_JUDGE_MODEL = "deepseek-flash"
V6_DIMS = {"reader": 0.30, "voice": 0.20, "continuity": 0.20, "pacing": 0.20, "task": 0.10}

# Static system prompt (one per zone mode) so every call shares the same cached prefix.
V6_REF_SYSTEM = """You are a senior fiction editor. You get the story so far, the TASK, the REFERENCE (what the published author actually wrote for this task), and {n} anonymous DRAFTS ({labels}) written by student models for the same task.
Grade every DRAFT against the REFERENCE and against each other. The reference sets the quality bar, voice, and continuity - it is NOT the only valid plot. Never reward copying its events; a different but equally good continuation can score 10.

Scale for every score (integers 0..10) where the REFERENCE = 10: 9 = nearly as good, 7 = competent but clearly weaker, 5 = noticeably amateur, 3 = poor, 1 = unreadable. When two drafts differ in quality their scores MUST differ - use the whole range.
  reader     = would a reader keep reading?
  voice      = sounds like this author and these characters; natural prose. Punish AI habits: "not X, but Y", stacked similes, heavy *italics*, ominous one-line paragraphs, melodrama, sermon-like dialogue.
  continuity = consistent with the story so far (names, objects, who-knows-what, positions, time); no contradictions.
  pacing     = keeps momentum to the last line; no filler; the ending does not collapse into fragments or nonsense.
  task       = does what the TASK asks for this point of the book (section role, POV, chapter turn/hook or payoff).
{zone_rule}
For each draft also give (write "why" FIRST, before the scores):
  why            = max 20 words: the draft's biggest strength and biggest weakness compared with the reference
  rank           = 1 = best draft in this group, {n} = worst (no ties)
  contradictions = up to 2 short exact quotes that contradict the story so far ([] if none)
  bad_spans      = up to 2 short exact quotes that read worst
  good_spans     = up to 1 short exact quote that reads best

Return ONLY JSON with one entry per draft label:
{json_skeleton}"""

V6_ZONE_RULES = {
    "single": ("  zones      = [overall] one integer 0..10.", [0]),
    "3zone": ("  zones      = [opening, middle, ending] of the draft, each 0..10, judged independently "
              "(a strong opening must not hide a sagging middle or a collapsing ending).", [0, 0, 0]),
    "4zone_2ch": ("  zones      = [chapter A, the chapter break and bridge, chapter B middle, chapter B ending], each 0..10, "
                  "judged independently.", [0, 0, 0, 0]),
}

# Measurable AI-prose habits. Rates are per 1,000 words; thresholds sit above what the real novels in our corpus use.
V6_HABITS = (
    # name, regex, free allowance per 1k words, penalty per extra hit per 1k words, cap
    ("not_x_but_y", re.compile(r"\bnot (?:just |only |merely )?(?:a |an |the )?[\w'-]+(?: [\w'-]+){0,3}[,;:\u2014\u2013-]+\s*(?:but|it was|he was|she was|just|only)\b", re.I), 1.0, 0.25, 1.0),
    ("not_fragments", re.compile(r"(?:^|[.!?\u2014]\s+)Not [^.!?\n]{1,40}[.!?]\s+Not ", re.M), 0.5, 0.35, 1.0),
    ("italics", re.compile(r"(?<![*\w])\*(?!\*)[^*\n]{1,60}\*(?!\*)"), 3.0, 0.08, 0.8),
    ("similes", re.compile(r"\b(?:like a|like the|like some|as if|as though)\b", re.I), 9.0, 0.06, 0.8),
)
META_LABEL_RE = re.compile(r"^\s*(?:\*\*[^*\n]{2,60}\*\*|#+ [^\n]{0,60}(?:ending|opening|middle|section|continued)[^\n]*|[^\n]{0,60}\(continued\))\s*$", re.I)
BROKEN_TAIL_RE = re.compile(r"(?:\.\.\.|\u2026)\s*\**\s*$|^\s*\*\*[^*\n]+\*\*\s*(?:\.\.\.|\u2026)?\s*$")


def v6_habit_penalty(answer: str) -> tuple[float, dict, list[str]]:
    """Code-counted AI-prose habits -> (penalty 0..3, per-habit counts, exact phrases to push down token-wise)."""
    text = (answer or "").strip()
    words = max(1, len(text.split()))
    k = words / 1000.0
    pen, counts, spans = 0.0, {}, []
    for name, rx, free, per, cap in V6_HABITS:
        hits = [m.group(0) for m in rx.finditer(text)]
        counts[name] = len(hits)
        extra = len(hits) / max(k, 0.3) - free
        if extra > 0:
            pen += min(cap, extra * per)
            spans.extend(h.strip(" *") for h in hits[:6] if len(h.strip(" *")) >= 4)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) >= 8:
        short = [p for p in paras if len(p.split()) <= 6 and not p.startswith(("\u201c", '"', "\u2018", "'"))]
        counts["one_line_paras"] = len(short)
        frac = len(short) / len(paras)
        if frac > 0.22:
            pen += min(0.8, (frac - 0.22) * 4.0)
    first = text.splitlines()[0] if text else ""
    if META_LABEL_RE.match(first) and not re.match(r"^\s*#+\s*chapter\b", first, re.I):
        counts["meta_label"] = 1
        pen += 0.4
        spans.append(first.strip(" *#"))
    tail = paras[-1] if paras else ""
    if BROKEN_TAIL_RE.search(tail) or (len(paras) >= 3 and len(tail.split()) <= 4 and not tail.endswith((".", "!", "?", "\u201d", '"'))):
        counts["broken_tail"] = 1
        pen += 1.0
        if len(tail) >= 4:
            spans.append(tail[:80])
    return round(min(3.0, pen), 3), counts, spans


def load_deepseek_direct_key() -> str:
    """Direct DeepSeek key (never OpenRouter) from DEEPSEEK_API_KEY or C:\\projects\\api\\deepseek.txt."""
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"].strip()
    p = Path(r"C:\projects\api") / "deepseek.txt"
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("sk-") and not s.startswith("sk-or-"):
            return s
    raise SystemExit("No direct DeepSeek key in DEEPSEEK_API_KEY or C:\\projects\\api\\deepseek.txt")


V6_USAGE = {"calls": 0, "cache_hit": 0, "cache_miss": 0, "out": 0, "errors": 0}
_V6_LOCK = threading.Lock()


class DeepSeekOutOfCredit(RuntimeError):
    """DeepSeek answered 402 (insufficient balance): training must stop and save, not keep going without a judge."""


def deepseek_balance(api_key: str | None = None) -> float | None:
    """Remaining DeepSeek USD balance, or None if it cannot be read (network hiccup)."""
    try:
        key = api_key or load_deepseek_direct_key()
        req = urllib.request.Request("https://api.deepseek.com/user/balance", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("is_available", True):
            return 0.0
        usd = [b for b in data.get("balance_infos", []) if b.get("currency") == "USD"]
        return float(usd[0]["total_balance"]) if usd else None
    except Exception:  # noqa: BLE001
        return None


def _post_v6(system: str, user: str, api_key: str, max_tokens: int = 420) -> dict:
    payload = {
        "model": V6_JUDGE_MODEL, "temperature": 0.0, "max_tokens": max_tokens,
        "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", json.dumps(payload).encode("utf-8"),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 402:
            raise DeepSeekOutOfCredit("DeepSeek balance exhausted (HTTP 402)") from e
        raise
    u = data.get("usage") or {}
    with _V6_LOCK:
        V6_USAGE["calls"] += 1
        V6_USAGE["cache_hit"] += int(u.get("prompt_cache_hit_tokens", 0))
        V6_USAGE["cache_miss"] += int(u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0)))
        V6_USAGE["out"] += int(u.get("completion_tokens", 0))
    choice = data["choices"][0]
    if choice.get("finish_reason") not in (None, "stop"):
        raise ValueError(f"judge reply cut off: {choice.get('finish_reason')}")
    return _extract_json_dict(choice["message"]["content"] or "")


def _v6_rel(item: dict) -> float:
    """Weighted 0..10 score where the real author's text = 10."""
    return sum(w * max(0.0, min(10.0, _num(item.get(k), 5.0))) for k, w in V6_DIMS.items())


def v6_reward(item: dict, habit_pen: float, auto_pen: float) -> float:
    """Reward on the judge's 0..10 scale (10 = as good as the published author) minus contradiction/habit/auto penalties."""
    n_contra = len([c for c in (item.get("contradictions") or []) if str(c).strip()])
    return round(_v6_rel(item) - min(2.0, 0.75 * n_contra) - habit_pen - auto_pen, 4)


def score_group_vs_reference(prompt: str, candidates: list[dict], reference: str, prompt_meta: dict | None = None,
                             api_key: str | None = None, context_words: int = 1200, seed: int = 0,
                             passes_n: int = 2) -> list[dict]:
    """Grade a group of drafts side by side against the real author's text in ONE DeepSeek call.

    Message order is fixed for prefix caching: static system -> story so far + task -> reference -> shuffled drafts.
    Retries and later passes over the same prompt reuse the cached prefix."""
    api_key = api_key or load_deepseek_direct_key()
    meta = prompt_meta or {}
    zone_mode = str(meta.get("zone_mode") or "single")
    if zone_mode not in V6_ZONE_RULES:
        zone_mode = "single"
    n_zones = {"single": 1, "3zone": 3, "4zone_2ch": 4}[zone_mode]
    zone_rule, zone_ex = V6_ZONE_RULES[zone_mode]
    n = len(candidates)
    if n == 0:
        return []
    labels = [chr(ord("A") + i) for i in range(n)]
    skel = {lb: {"why": "...", "rank": 0, "reader": 0, "voice": 0, "continuity": 0, "pacing": 0, "task": 0, "zones": zone_ex,
                 "contradictions": [], "bad_spans": [], "good_spans": []} for lb in labels}
    system = V6_REF_SYSTEM.format(n=n, labels=", ".join(labels), zone_rule=zone_rule, json_skeleton=json.dumps(skel))
    ctx = trim_prompt_for_judge(prompt, max_context_words=context_words) if len(prompt) > 9000 else prompt

    order = list(range(n))
    random.Random(seed).shuffle(order)
    ref_words = len(reference.split()) if reference else None
    pens = []
    for c in candidates:
        ans = (c.get("answer") or "").strip()
        pens.append((programmatic_penalty(prompt, ans, c.get("finish", "stop"), zone_mode=zone_mode, ref_words=ref_words),
                     *v6_habit_penalty(ans)))
    head = f"<story_so_far_and_task>\n{ctx}\n</story_so_far_and_task>\n\n<reference>\n{reference.strip()}\n</reference>\n\n"

    def judge_once(order: list[int]) -> dict[int, dict] | None:
        blocks = "\n\n".join(f"<draft {lb}>\n{(candidates[i].get('answer') or '').strip() or '[EMPTY]'}\n</draft {lb}>"
                             for lb, i in zip(labels, order))
        nonlocal last
        for attempt in range(3):
            try:
                parsed = _post_v6(system, head + blocks, api_key, max_tokens=300 + 280 * n)
                by_label = parsed.get("scores", parsed)
                missing = [lb for lb in labels if not isinstance(by_label.get(lb), dict)
                           or any(_num(by_label[lb].get(k)) is None for k in V6_DIMS)]
                if missing:
                    raise ValueError(f"judge omitted drafts {missing}")
                return {i: by_label[lb] for lb, i in zip(labels, order)}
            except DeepSeekOutOfCredit:
                raise
            except Exception as e:  # noqa: BLE001
                last = repr(e)
                time.sleep(1.5 * (attempt + 1))
        return None

    last = ""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    # Two passes, the second in reversed order, cancel the judge's position bias. Sequential so pass 2 hits the
    # cached prefix (system + story so far + reference).
    passes = [p for p in (judge_once(order), judge_once(order[::-1]) if passes_n > 1 else None) if p is not None]
    if not passes:
        with _V6_LOCK:
            V6_USAGE["errors"] += 1
        return [{"reward": 0.0, "zones": [0.0] * n_zones, "zone_mode": zone_mode, "judge_fallback": True,
                 "note": "judge_fallback", "fallback_reason": last[:200], "good_spans": [], "bad_spans": []} for _ in range(n)]

    out: list[dict | None] = [None] * n
    for i in range(n):
        items = [p[i] for p in passes]
        item = {k: sum(max(0.0, min(10.0, _num(it.get(k), 5.0))) for it in items) / len(items) for k in V6_DIMS}
        auto_p, habit_p, counts, habit_spans = pens[i]
        rel = _v6_rel(item)
        zones = []
        for z_i in range(n_zones):
            vals = []
            for it in items:
                rz = it.get("zones") if isinstance(it.get("zones"), list) else []
                vals.append(max(0.0, min(10.0, _num(rz[z_i], rel) or 0.0)) if z_i < len(rz) else rel)
            zones.append(round(sum(vals) / len(vals), 3))
        contra_lists = [[str(x) for x in (it.get("contradictions") or []) if str(x).strip()][:2] for it in items]
        contra = list(dict.fromkeys(c for cl in contra_lists for c in cl))[:3]
        n_contra = sum(len(cl) for cl in contra_lists) / len(items)
        broken = auto_p >= 4.0 or not (candidates[i].get("answer") or "").strip()
        reward = rel - min(2.0, 0.75 * n_contra) - habit_p - auto_p
        ranks = [_num(it.get("rank")) for it in items if _num(it.get("rank")) is not None]
        out[i] = {
            "reward": round(-auto_p - habit_p, 4) if broken else round(reward, 4),
            "scores": {k: round(v, 3) for k, v in item.items()},
            "rank": round(sum(ranks) / len(ranks), 2) if ranks else None,
            "why": " | ".join(str(it.get("why", ""))[:160] for it in items),
            "judge_passes": len(items),
            "zones": [0.0] * n_zones if broken else zones, "zone_mode": zone_mode,
            "auto_penalty": auto_p, "habit_penalty": habit_p, "habits": counts,
            "contradictions": contra,
            "good_spans": list(dict.fromkeys(str(x) for it in items for x in (it.get("good_spans") or [])[:1]))[:2],
            "bad_spans": list(dict.fromkeys(str(x) for it in items for x in (it.get("bad_spans") or [])[:2]))[:4] + contra + habit_spans,
            "verdict_draft_ge_ref": rel >= 9.5,
        }
    return out


async def score_batch(items: list[dict], concurrency: int = 16, model: str = "deepseek-chat") -> list[dict]:
    """Score a batch of {"prompt", "answer", optional "finish"} dicts concurrently."""
    api_key = load_deepseek_key()
    sem = asyncio.Semaphore(concurrency)

    async def one(row: dict) -> dict:
        auto_p = programmatic_penalty(row["prompt"], row["answer"], row.get("finish", "stop"))
        if auto_p >= 4.0:
            return {"scores": {k: 0.0 for k in WEIGHTS}, "judge_penalty": 0.0, "auto_penalty": auto_p,
                    "reward": compute_reward({}, 0.0, auto_p)}
        async with sem:
            try:
                parsed = await asyncio.to_thread(_call_deepseek, row["prompt"], row["answer"], api_key, model)
                jp = float(parsed.get("penalty", 0.0))
                return {
                    "scores": {k: float(parsed.get(k, 0.0)) for k in WEIGHTS},
                    "judge_penalty": jp,
                    "auto_penalty": auto_p,
                    "reward": compute_reward(parsed, jp, auto_p),
                }
            except Exception as exc:  # noqa: BLE001
                return {"scores": {k: 5.0 for k in WEIGHTS}, "judge_penalty": 0.0, "auto_penalty": auto_p,
                        "reward": 5.0 - auto_p, "error": f"{type(exc).__name__}: {exc}"}

    return await asyncio.gather(*(one(r) for r in items))
