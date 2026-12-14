"""
Qwen4-35B-A3B (LM Studio: unsloth/Qwen4-35B-A3B-UD-Q4_K_XL-GGUF) generator for
300 distinct step-by-step "How to Write a Story" examples grounded in 8 real
fiction-writing playbooks (WRITING_PLAYBOOKS.md).

Works with either:
  - LM Studio local server (http://127.0.0.1:1234)
  - Direct llama-server.exe on Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf (http://127.0.0.1:8081)

Supports seamless resume and automatic health-check retry.

Usage:
  # Preview & save the 300 unique story-playbook seeds (CPU only):
  python tools/generate_300_story_playbooks.py --dry-run-seeds

  # Generate all 300 examples using Qwen4-35B-A3B:
  python tools/generate_300_story_playbooks.py --base-url http://127.0.0.1:8081 --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data_review" / "qwen4b" / "story_playbooks"
PLAYBOOK_MD_PATH = DEFAULT_OUT_DIR / "WRITING_PLAYBOOKS.md"

# ---------------------------------------------------------------------------
# 8 Authoritative Fiction-Writing Playbooks (structured from WRITING_PLAYBOOKS.md)
# ---------------------------------------------------------------------------
PLAYBOOKS: List[Dict[str, object]] = [
    {
        "id": "snowflake_method",
        "name": "The Snowflake Method (Randy Ingermanson)",
        "steps": [
            "Step 1 — One-Sentence Hook (under 20 words, no character names, clear stake)",
            "Step 2 — Five-Sentence Arc (Setup/Inciting Incident, Disaster 1, Disaster 2, Disaster 3/Black Moment, Resolution)",
            "Step 3 — Core Character Sheets (Protagonist, Antagonist, Foil: Goal, Motivation, Conflict, Epiphany)",
            "Step 4 — Expanded Cause-and-Effect Synopsis (how each disaster forces the next decision)",
            "Step 5 — Key Scene Cards (4–5 pivotal scenes with POV, Scene Goal, Conflict, Outcome)",
            "Step 6 — Live Opening Beat (2 grounded paragraphs executing Scene 1 with concrete sensory detail)",
        ],
    },
    {
        "id": "scene_and_sequel",
        "name": "Scene & Sequel Engine (Dwight V. Swain)",
        "steps": [
            "Step 1 — Premise & Immediate Ticking Situation (POV, place, immediate pressure)",
            "Step 2 — Scene Goal (one concrete, testable objective for this specific scene)",
            "Step 3 — Scene Conflict (active, escalating pushback from opponent or environment)",
            "Step 4 — Scene Disaster (No / Yes, but... / No, and furthermore... leaving them worse off)",
            "Step 5 — Sequel Reaction (visceral physical/emotional blow before rational thought)",
            "Step 6 — Sequel Dilemma (2–3 bad options, each with a painful cost)",
            "Step 7 — Sequel Decision -> Next Scene Goal (risky commitment that launches the next scene)",
            "Step 8 — Live Scene Beat (2–3 tight paragraphs showing Conflict turning into Disaster)",
        ],
    },
    {
        "id": "seven_point_lie_truth",
        "name": "7-Point Structure + Ghost/Lie/Truth Arc (Dan Wells & K.M. Weiland)",
        "steps": [
            "Step 1 — Internal Engine (Ghost wound, Lie belief, external Want, internal Need, Truth antidote)",
            "Step 2 — Hook (protagonist trapped in the Lie; opposite of the Resolution)",
            "Step 3 — Plot Turn 1 & Pinch Point 1 (disruption forces action; antagonist exploits the Lie)",
            "Step 4 — Midpoint (glimpse of the Truth; shift from passive reaction to active agency)",
            "Step 5 — Pinch Point 2 & Plot Turn 2 (faltering between Lie/Truth -> Black Moment -> Epiphany)",
            "Step 6 — Resolution (protagonist acts on the Truth; final image mirrors and contrasts the Hook)",
            "Step 7 — Live Opening Beat (2 grounded paragraphs establishing the Hook and Lie in action)",
        ],
    },
    {
        "id": "sanderson_save_the_cat",
        "name": "Sanderson's Laws of Worldbuilding + Save the Cat! Beats",
        "steps": [
            "Step 1 — Core World Rule (1st Law: clear hard/soft mechanics the reader understands)",
            "Step 2 — Limitations & Costs (2nd Law: what the system cannot do, its price, and loopholes)",
            "Step 3 — Ripple Effects (3rd Law — Expand, Don't Add: how this one rule shapes law, economy, daily life)",
            "Step 4 — Act I Beats (Opening Image, Theme Stated, Setup, Catalyst, Debate)",
            "Step 5 — Act II Beats (Break into Two, Fun & Games, Midpoint, Bad Guys Close In, All Is Lost)",
            "Step 6 — Act III Beats (Dark Night, Break into Three, Finale using the rule's limitation, Final Image)",
            "Step 7 — Live Opening Beat (2 grounded paragraphs showing the world rule through daily habit)",
        ],
    },
    {
        "id": "mice_quotient",
        "name": "M.I.C.E. Quotient Nested Threads (Orson Scott Card & Mary Robinette Kowal)",
        "steps": [
            "Step 1 — Nested Thread Stack (pick 3 nested threads from Milieu/Inquiry/Character/Event: Outer -> Middle -> Inner)",
            "Step 2 — Opening Triggers (exact moment each thread opens cleanly)",
            "Step 3 — Thread-Matched Obstacles (barriers, false leads, internal resistance, escalations)",
            "Step 4 — Reverse-Order FILO Resolution (close Inner first -> Middle second -> Outer last)",
            "Step 5 — Opening/Ending Promise Check (prove the ending directly answers the opening promise)",
            "Step 6 — Live Opening Beat (2 grounded paragraphs opening the outer thread)",
        ],
    },
    {
        "id": "christie_fair_play_mystery",
        "name": "Fair-Play Mystery Architecture (Agatha Christie Method)",
        "steps": [
            "Step 1 — Backward Crime Blueprint (Victim, Culprit, True Motive, Method, exact Timeline)",
            "Step 2 — Closed-Circle Setting (bounded location and finite suspect pool)",
            "Step 3 — Secret-Hiding Matrix (4 suspects with motive/opportunity + unrelated secrets they lie about)",
            "Step 4 — Fair-Play Clues in Plain Sight (3 concrete behavioral, object, or timing clues)",
            "Step 5 — Layered Red Herrings (how suspicion rotates cleanly before the true clue reframes everything)",
            "Step 6 — The Reveal & Opening Beat (how deduction closes every gap + 2-paragraph opening scene)",
        ],
    },
    {
        "id": "iceberg_subtext_dialogue",
        "name": "Iceberg Subtext & Dialogue-as-Action (Hemingway & Robert McKee)",
        "steps": [
            "Step 1 — Above vs. Below the Water (mundane 1/8 surface activity vs. 7/8 unspoken history/stakes)",
            "Step 2 — Three Tiers (Said aloud / Consciously Unsaid / Subconsciously Unsayable for each character)",
            "Step 3 — Transitive Action Verbs (active -ing tactics each speaker uses and how tactics shift mid-scene)",
            "Step 4 — Physical Behavior Anchors (concrete props, pauses, and environment carrying emotion)",
            "Step 5 — The Hemingway Cut (show 1 on-the-nose draft line cut down to sharp oblique subtext)",
            "Step 6 — Live Subtext Scene (short dialogue-and-action scene executing the iceberg method)",
        ],
    },
    {
        "id": "hitchcock_bomb_suspense",
        "name": "Bomb Under the Table Suspense (Alfred Hitchcock Method)",
        "steps": [
            "Step 1 — Innocent Baseline (ordinary low-stakes setting and mundane conversation for maximum contrast)",
            "Step 2 — Plant the Bomb (the exact dramatic-irony threat the reader sees that characters miss)",
            "Step 3 — The Ticking Clock (concrete shrinking margin of time or safety)",
            "Step 4 — Escalation Tactics (False Departure near-miss, micro-distractions, unwitting proximity, partial clue)",
            "Step 5 — Earned Payoff (detonation or razor-thin defusal and immediate fallout)",
            "Step 6 — Live Peak-Tension Beat (2–3 paragraphs stretching the final seconds before payoff)",
        ],
    },
]

# ---------------------------------------------------------------------------
# 300 Unique Story Seed Building Blocks (10 genres x diverse concrete elements)
# ---------------------------------------------------------------------------
GENRES = [
    "Hard Sci-Fi",
    "Noir & Detective Mystery",
    "Literary Family Drama",
    "Historical Fiction",
    "Low Fantasy & Political Intrigue",
    "Psychological Thriller",
    "Alternate History",
    "Wilderness & Survival",
    "Heist & Crime",
    "Quiet Horror & Dread",
]

SETTINGS_BY_GENRE: Dict[str, List[str]] = {
    "Hard Sci-Fi": [
        "a tidal-locked mining relay orbiting a red dwarf",
        "an under-ice geothermal research station on Europa",
        "a generational seed-ship suffering slow oxygen drift",
        "a pressurized glass-domed kelp farm in the Mariana Trench",
        "a decommissioned orbital elevator tether above Quito",
        "a lunar radio-quiet observatory on the far side",
    ],
    "Noir & Detective Mystery": [
        "a rain-slicked port district in 1954 Marseille",
        "a snowed-in Alpine sanitarium in winter 1937",
        "an overnight sleeper train crossing the Scottish Highlands",
        "a fading neon bowling alley and pawn strip in 1978 Newark",
        "a fogbound lighthouse supply island off Maine",
        "a private rare-book auction house in London after closing",
    ],
    "Literary Family Drama": [
        "a closing family-owned olive mill in southern Greece",
        "a three-story brownstone being cleared out after a matriarch's stroke",
        "a summer ferry town on Lake Superior during an unseasonal heatwave",
        "an aging vineyard in Mendoza split between three estranged siblings",
        "a cramped bakery in Osaka preparing for its final week before demolition",
        "a rural county fairground the morning after a tornado",
    ],
    "Historical Fiction": [
        "a 1665 plague-quarantined printing shop in London",
        "a 1919 telegraph office on the Trans-Siberian railway",
        "a 1490 Venetian glassmaking guild island under lockdown",
        "a 1883 coal-mining company town in West Virginia during a strike",
        "a 1943 wartime rationing archive in neutral Lisbon",
        "a 1792 astronomical expedition ship stalled in the South Atlantic",
    ],
    "Low Fantasy & Political Intrigue": [
        "a salt-tax fortress city built inside a dry canyon",
        "a river delta capital where treaties are signed in blood-ink",
        "a mountain monastery that guards the kingdom's grain-weight standards",
        "a sunken canal republic ruled by rival maritime guilds",
        "a border toll-bridge town between two empires pretending to be at peace",
        "a winter royal court trapped by an avalanche in a hunting palace",
    ],
    "Psychological Thriller": [
        "a remote acoustic-testing clinic in the Scottish moors",
        "a luxury glass house rented for a weekend reunion of five old roommates",
        "a night-shift sleep-study laboratory in Montreal",
        "a quiet suburban HOA where two neighbors share a basement wall",
        "an isolated island art residency with no ferry until Monday",
        "a corporate crisis-negotiation hotel suite on the 42nd floor",
    ],
    "Alternate History": [
        "a 2001 world where synthetic biology replaced silicon microchips",
        "a 1968 airship-dominated Atlantic where jet aviation was banned",
        "a 1924 Cairo where the Library of Alexandria never burned",
        "a 1989 East Berlin where the Wall became a permanent underground transit nation",
        "a 1895 Pacific empire powered entirely by tidal clockwork",
        "a 1975 world where the Apollo 11 crew never returned and space stayed closed",
    ],
    "Wilderness & Survival": [
        "a flooded cypress swamp in Louisiana after a levee break",
        "a high-altitude weather station in Patagonia after the supply helicopter crashes",
        "a drifting research barge trapped in Hudson Bay pack ice",
        "a wildfire lookout tower in Idaho cut off by a shifting crown fire",
        "a dry salt flat in Atacama after a solar-car test breaks down",
        "a subterranean limestone cave system during a sudden flash flood",
    ],
    "Heist & Crime": [
        "a bonded freeport art vault inside Geneva Airport",
        "a floating casino riverboat docked during a hurricane warning",
        "an armored-car depot undergoing a software migration on New Year's Eve",
        "a state mint decommissioning its last batch of copper plates",
        "a high-security botanical seed bank in northern Norway",
        "a vintage watchmaker's auction gala aboard a chartered yacht",
    ],
    "Quiet Horror & Dread": [
        "a decommissioned coastal sanatorium being catalogued for demolition",
        "a small town where every household's analog clocks lose 7 minutes at midnight",
        "a rural highway rest stop during a three-day fog bank",
        "an inherited farmhouse whose cellar door was bricked over from the inside",
        "a quiet museum basement storing unmarked wax anatomical models",
        "a night-shift hydro-dam control room where the water level rises with no rain",
    ],
}

PROTAGONISTS = [
    "a forensic accountant with a tremor in her left hand",
    "a retired shipwright trying to settle his late brother's debts",
    "a junior cartographer who notices a border line shifted by two miles",
    "a night-shift hospital pharmacist hiding a revoked license",
    "a deaf acoustic engineer who reads vibrations through floorboards",
    "an elderly archivist on her last week before forced retirement",
    "a disgraced structural inspector called back for one final sign-off",
    "a rookie customs officer assigned to inspect a diplomatic crate",
    "a widow who runs a rural tow-truck service alone",
    "a former chess prodigy now working as a hotel night auditor",
    "a botanist cataloging extinct seed samples",
    "a court stenographer who transcribes a confession no one else hears",
    "a municipal water-quality tester who finds an impossible chemical trace",
    "a stage lighting technician who spots a discrepancy from the catwalk",
    "an apprentice bell-founder guarding a cracked bronze mold",
    "a freelance insurance adjuster investigating a suspiciously clean claim",
    "a pediatric nurse returning to the hometown she fled twelve years ago",
    "a marine salvage diver with forty minutes of air left on his contract",
    "a bilingual interpreter hired for a secret back-channel negotiation",
    "a small-town funeral director who recognizes an unclaimed body",
    "a veteran air-traffic controller working the graveyard shift",
    "a museum conservator X-raying a supposedly worthless portrait",
    "a struggling vineyard foreman facing a hostile buyout",
    "a quiet school bus driver who memorizes every passenger's routine",
    "a clockmaker asked to repair a device that shouldn't exist",
    "a freight-train brakeman carrying an unmanifested passenger",
    "a local radio host taking an anonymous call at 2:14 a.m.",
    "a civil-defense surveyor mapping forgotten Cold War bunkers",
    "a pastry chef who discovers a coded ledger baked into an estate sale box",
    "a wildlife tracker hired to find a missing billionaire's dog",
]

INCITING_PRESSURES = [
    "discovers a falsified safety log that implicates their own mentor",
    "receives a sealed envelope posted by someone officially dead for six years",
    "finds a single missing hour in an otherwise airtight surveillance record",
    "is offered a fortune to certify a dangerous lie before sunrise",
    "realizes the stranger asking for help is carrying their stolen identity",
    "overhears a quiet ultimatum meant for someone else in the next room",
    "uncovers a hidden clause in a will that turns two allies into enemies",
    "spots a recurring mathematical anomaly that points to deliberate sabotage",
    "watches the only exit close twelve hours ahead of schedule",
    "inherits a locked ledger with their own child's name on the final page",
    "catches a trusted colleague swapping out a critical physical sample",
    "decodes an emergency distress signal coming from inside their own building",
    "realizes the local authorities are actively covering up the first disappearance",
    "finds an unrecorded room that matches a blueprint from forty years ago",
    "is blackmailed over an old mistake right as a bigger catastrophe begins",
    "discovers that the rescue team sent for them has orders not to leave witnesses",
    "notices everyone in the room is lying about the same trivial ten-minute window",
    "accidentally breaks a fragile containment seal nobody admits exists",
    "recognizes a forged signature on the contract that ruined their family",
    "intercepts a private courier carrying proof of an imminent collapse",
]

MORAL_STAKES = [
    "exposing the truth will destroy the only person who ever protected them",
    "staying silent guarantees innocent people pay the price within 48 hours",
    "saving their own reputation means letting a rival take the fall for a crime they didn't commit",
    "choosing survival requires abandoning a promise made on a deathbed",
    "trusting the one person who can help means handing over their deepest secret",
    "winning the prize will turn them into the exact tyrant they swore to stop",
    "walking away is legal and safe, but it erases an entire community's history",
    "proving their innocence requires confessing to a smaller, unforgiveable betrayal",
    "keeping the peace inside the family means burying a crime that is still hurting someone",
    "finishing the job on time requires cutting a corner that might kill a stranger",
]


def build_300_seeds(seed: int = 2026) -> List[Dict[str, object]]:
    """Deterministically construct 300 completely unique story + playbook assignments."""
    rng = random.Random(seed)
    items: List[Dict[str, object]] = []
    seen_sigs = set()

    idx = 0
    for g_idx, genre in enumerate(GENRES):
        settings = SETTINGS_BY_GENRE[genre]
        for j in range(30):
            for attempt in range(200):
                setting = settings[(j + attempt) % len(settings)]
                protag = PROTAGONISTS[(g_idx * 7 + j + attempt * 3) % len(PROTAGONISTS)]
                pressure = INCITING_PRESSURES[(g_idx * 5 + j * 3 + attempt) % len(INCITING_PRESSURES)]
                stake = MORAL_STAKES[(g_idx * 3 + j + attempt * 2) % len(MORAL_STAKES)]
                sig = (genre, setting, protag, pressure)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    break

            playbook = PLAYBOOKS[idx % len(PLAYBOOKS)]
            story_id = f"story_{idx + 1:03d}"

            premise = (
                f"In {setting}, {protag} {pressure} — "
                f"and {stake}."
            )

            user_prompt = (
                f"Show me step-by-step how to design and write a {genre} story using "
                f"{playbook['name']}.\n\n"
                f"Story concept: {premise}\n\n"
                f"Walk through every stage of the playbook cleanly — from core idea, "
                f"characters, and world/conflict architecture through structure and a "
                f"short live opening beat. Invent specific, grounded character names "
                f"and concrete details."
            )

            items.append({
                "id": story_id,
                "index": idx,
                "genre": genre,
                "playbook_id": playbook["id"],
                "playbook_name": playbook["name"],
                "playbook_steps": playbook["steps"],
                "premise": premise,
                "prompt": user_prompt,
            })
            idx += 1

    rng.shuffle(items)
    for new_i, it in enumerate(items):
        it["run_order"] = new_i
    return items


def build_messages(item: Dict[str, object]) -> List[Dict[str, str]]:
    steps_txt = "\n".join(f"- {s}" for s in item["playbook_steps"])
    sys_msg = (
        "You are a master fiction editor and novelist teaching step-by-step story craft. "
        "Follow the exact playbook steps provided below in order, using clear headings for each step. "
        "Be concrete, specific, and original: invent realistic, grounded names (NEVER use cliché AI "
        "names like Elara, Silas, Aris, Vance, Thorne, Lyra, Kael, or Marcus). "
        "Show real cause-and-effect plotting, sharp character psychology, and end with a vivid, "
        "grounded live prose beat (no melodrama, no purple clichés, no meta-commentary)."
    )
    user_msg = (
        f"{item['prompt']}\n\n"
        f"Playbook checklist to follow in order:\n{steps_txt}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def wait_for_health(base_url: str, timeout_s: int = 360, is_remote: bool = False) -> None:
    if is_remote:
        return
    urls = [f"{base_url.rstrip('/')}/health", f"{base_url.rstrip('/')}/v1/models"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        for u in urls:
            try:
                with urllib.request.urlopen(u, timeout=5) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
        time.sleep(2.0)
    raise RuntimeError(f"Server at {base_url} did not become healthy in {timeout_s}s")


def call_chat_completion(
    base_url: str,
    model_alias: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    api_key: str = "",
    is_remote: bool = False,
    max_retries: int = 8,
) -> Tuple[str, int]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    body: Dict[str, object] = {
        "model": model_alias,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if not is_remote:
        body["repeat_penalty"] = 1.07
    payload = json.dumps(body).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            comp_toks = int(data.get("usage", {}).get("completion_tokens", len(text.split())))
            if text:
                return text, comp_toks
        except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, json.JSONDecodeError, OSError, Exception) as e:
            wait_s = min(30, 3 * (attempt + 1))
            print(f"[retry {attempt+1}/{max_retries}] {type(e).__name__}: {e} -> waiting {wait_s}s...", flush=True)
            time.sleep(wait_s)
            wait_for_health(base_url, timeout_s=240, is_remote=is_remote)
    raise RuntimeError("Exceeded max_retries calling chat completion API")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8081")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b", help="Model alias on llama-server, LM Studio, or remote API")
    ap.add_argument("--api-key-file", type=str, default="", help="Optional path to API key file (e.g. C:\\projects\\api\\deepseek.txt)")
    ap.add_argument("--out-name", type=str, default="", help="Optional output JSONL filename")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--workers", type=int, default=4, help="Concurrent request workers")
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke test")
    ap.add_argument("--dry-run-seeds", action="store_true")
    args = ap.parse_args()

    api_key = ""
    if args.api_key_file:
        raw = Path(args.api_key_file).read_text(encoding="utf-8").strip()
        if "=" in raw and not raw.startswith("sk-"):
            raw = raw.split("=", 1)[1].strip()
        api_key = raw.splitlines()[0].strip().strip('"').strip("'")
    is_remote = not (args.base_url.startswith("http://127.0.0.1") or args.base_url.startswith("http://localhost"))
    gen_label = args.model if is_remote else "Qwen4-35B-A3B-UD-Q4_K_XL"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = build_300_seeds()
    seeds_path = out_dir / "seeds_300.json"
    seeds_path.write_text(json.dumps(seeds, indent=2, ensure_ascii=False), encoding="utf-8")

    unique_premises = len({s["premise"] for s in seeds})
    print(f"Built {len(seeds)} seeds ({unique_premises} unique premises) -> {seeds_path}")
    by_pb: Dict[str, int] = {}
    for s in seeds:
        by_pb[s["playbook_id"]] = by_pb.get(s["playbook_id"], 0) + 1
    print("By playbook:", by_pb)
    if args.dry_run_seeds:
        print("\nSample seed #1:\n", seeds[0]["prompt"])
        return

    default_name = "deepseek_300_story_playbooks.jsonl" if is_remote else "qwen4_35b_300_story_playbooks.jsonl"
    out_jsonl = out_dir / (args.out_name or default_name)
    done_ids = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    todo = [it for it in seeds if it["id"] not in done_ids]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"Target: {out_jsonl} | already_done={len(done_ids)} | remaining={len(todo)} | "
        f"workers={args.workers} | server={args.base_url}",
        flush=True,
    )
    if not todo:
        print("All 300 examples already generated!")
        return

    wait_for_health(args.base_url, timeout_s=180, is_remote=is_remote)
    print(f"Connected to {gen_label} at {args.base_url}!", flush=True)

    lock = threading.Lock()
    stats = {"done": 0, "toks": 0}
    t0 = time.time()

    def process_one(item: Dict[str, object]) -> None:
        text, comp_toks = call_chat_completion(
            args.base_url,
            args.model,
            build_messages(item),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            api_key=api_key,
            is_remote=is_remote,
        )
        rec = {
            "id": item["id"],
            "genre": item["genre"],
            "playbook_id": item["playbook_id"],
            "playbook_name": item["playbook_name"],
            "premise": item["premise"],
            "prompt": item["prompt"],
            "reference": text,
            "words": len(text.split()),
            "generator": gen_label,
        }
        with lock:
            with out_jsonl.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["done"] += 1
            stats["toks"] += comp_toks
            dt = max(time.time() - t0, 0.1)
            total_now = len(done_ids) + stats["done"]
            eta_m = (dt / stats["done"]) * (len(todo) - stats["done"]) / 60.0
            print(
                f"[{total_now:3d}/{len(done_ids)+len(todo)}] {item['id']} ({item['playbook_id']}) "
                f"| {rec['words']}w | agg={stats['toks']/dt:.1f} tok/s | ETA {eta_m:.1f}m",
                flush=True,
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, it) for it in todo]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    # Write summary
    all_recs = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    words = [r["words"] for r in all_recs]
    summary = {
        "total_examples": len(all_recs),
        "avg_words": round(sum(words) / max(1, len(words)), 1),
        "min_words": min(words) if words else 0,
        "max_words": max(words) if words else 0,
        "generator": gen_label,
        "playbooks_doc": str(PLAYBOOK_MD_PATH),
    }
    (out_dir / "summary_300.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL DONE: {len(all_recs)} examples in {(time.time()-t0)/60:.1f}m -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
