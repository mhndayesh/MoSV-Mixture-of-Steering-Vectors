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
import time
import urllib.request
from pathlib import Path

LOCAL_JUDGE_GGUF = Path(r"C:\llm\models\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")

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


def programmatic_penalty(prompt: str, answer: str, finish: str = "stop") -> float:
    """Fast deterministic penalty in [0, 5] for loops, truncation, chat preambles, slop, or empty output."""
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
        return api_key, model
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


@contextmanager
def local_judge_server(
    gguf: Path = LOCAL_JUDGE_GGUF,
    port: int = 8199,
    cards: str = "Vulkan0,Vulkan1",
    tensor_split: str = "24,76",
    slots: int = 6,
    ctx: int = 36864,
):
    """Run local Qwen3.6-35B-A3B judge across 2 GPUs with 24/76 split (<9.1 GB on display GPU even at 4.6 GB desktop load)."""
    from mosv import llama

    if not gguf.exists():
        raise SystemExit(f"Local judge GGUF not found: {gguf}")
    cmd = [
        str(llama.SERVER), "-m", str(gguf), "-dev", cards, "-ts", tensor_split, "-ngl", "99",
        "--port", str(port), "-fa", "on", "-c", str(ctx), "-np", str(slots),
        "-b", "2048", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmap",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(1200):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.15)
        else:
            raise SystemExit(f"Local judge server on port {port} did not start")
        yield f"http://127.0.0.1:{port}/v1/chat/completions"
    finally:
        proc.terminate()
        proc.wait()


def _post_deepseek(messages: list[dict], api_key: str, max_tokens: int = 400, model: str = "deepseek-chat",
                   temperature: float = 0.0, seed: int | None = None) -> dict:
    url, resolved_model = deepseek_url_and_model(api_key, model)
    is_local = api_key.startswith(("http://", "https://"))
    payload: dict = {
        "model": resolved_model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    if is_local:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        if seed is not None:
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
    content = (choice["message"]["content"] or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
    return json.loads(content)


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
) -> list[dict]:
    """Compare G candidates side-by-side in one shuffled API call and return aligned reward dicts + spans."""
    api_key = api_key or load_deepseek_key()
    rubric = EXPERT_RUBRICS.get(expert, EXPERT_RUBRICS["general"])
    n = len(candidates)
    labels = [chr(ord("A") + idx) for idx in range(n)]
    order = list(range(n))
    random.Random(seed).shuffle(order)

    auto_ps = [programmatic_penalty(prompt, c.get("answer", ""), c.get("finish", "stop")) for c in candidates]
    blocks = []
    for label, orig_idx in zip(labels, order):
        ans = (candidates[orig_idx].get("answer") or "").strip() or "[EMPTY]"
        blocks.append(f"=== DRAFT {label} ===\n{ans}")

    sys_msg = GROUP_JUDGE_SYSTEM.format(n=n, labels=", ".join(labels), expert=expert, rubric=rubric)
    user_msg = f"<prompt>\n{prompt}\n</prompt>\n\n" + "\n\n".join(blocks)

    def fallback(reason: str) -> list[dict]:
        return [{"S": 5.0, "I": 5.0, "Q": 5.0, "judge_penalty": 0.0, "auto_penalty": auto_ps[idx],
                 "reward": compute_expert_reward(5.0, 5.0, 5.0, 0.0, auto_ps[idx]),
                 "good_spans": [], "bad_spans": [], "note": "judge_fallback", "judge_fallback": True,
                 "fallback_reason": reason[:200]} for idx in range(n)]

    parsed, last_err = None, ""
    for attempt in range(3):
        try:
            # 2026-12-08: was 320+160n (960 for G=4) -> replies were cut off mid-JSON, retried identically at t=0,
            # then silently became S=I=Q=5 for every draft. Callers must drop groups flagged judge_fallback.
            parsed = _post_deepseek([
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ], api_key, max_tokens=max(2000, 400 + 450 * n), model=model,
               temperature=0.0 if attempt == 0 else 0.3, seed=seed + 97 * attempt)
            by_label = parsed.get("scores", parsed)
            missing = [lb for lb in labels if not isinstance(by_label.get(lb), dict)
                       or any(_num(by_label[lb].get(k)) is None for k in ("S", "I", "Q"))]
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
        s, i, q = (max(0.0, min(10.0, _num(item.get(k)))) for k in ("S", "I", "Q"))
        jp = _num(item.get("penalty"), 0.0)
        ap = auto_ps[orig_idx]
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
