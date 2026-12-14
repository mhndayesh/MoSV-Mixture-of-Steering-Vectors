"""
Generate 300 brand-new, highly diverse fiction-writing & steering examples via
DeepSeek API (`deepseek-chat`, thinking OFF) covering 10 real author workflows:
  1. chapter_2_continuation   (30) - Move cleanly from Ch 1 -> Ch 2 (new place, real conflict)
  2. midpoint_chapter         (30) - Mid-book turning point (Ch 8-12, reaction -> action)
  3. dark_night_chapter       (30) - Late-book Black Moment / penultimate collapse
  4. finale_chapter           (30) - Final chapter climax, payoff, and closing image
  5. change_character         (30) - "Change the character to X" + rewritten live chapter
  6. change_world_rule        (30) - "Make the world have X" + rewritten/expanded chapter
  7. make_more_engaging       (30) - Escalate a flat scene with tension, stakes, & sensory detail
  8. mid_story_directive      (30) - Execute a live author steer (new faction, betrayal, etc.)
  9. dialogue_subtext_rewrite (30) - Turn on-the-nose dialogue into iceberg subtext & action
 10. pov_flip_chapter         (30) - Pivotal chapter from antagonist/witness POV

Then merges with our existing 300 playbook examples into a 600-example master
craft + RL/SFT JSONL:
  data_review/qwen4b/story_playbooks/deepseek_600_master_craft_rl.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data_review" / "qwen4b" / "story_playbooks"
OLD_300_PATH = OUT_DIR / "deepseek_300_story_playbooks_full.jsonl"
NEW_300_PATH = OUT_DIR / "deepseek_300_diverse_craft_rl.jsonl"
MASTER_600_PATH = OUT_DIR / "deepseek_600_master_craft_rl.jsonl"

GENRES = [
    "Hard Sci-Fi",
    "Noir Detective Mystery",
    "Literary Family Drama",
    "Historical Fiction",
    "Low Fantasy Political Intrigue",
    "Psychological Thriller",
    "Alternate History",
    "Wilderness Survival",
    "Heist & Crime",
    "Quiet Horror",
]

WORLDS = [
    "a flooded coastal megacity in 2041 where elevated freight bridges act as neighborhoods",
    "a 1962 border town in northern Greece split by a closed railway tunnel",
    "an orbital salvage ring above Saturn where air is billed by the liter",
    "a 1996 biotech research valley where engineered organisms replaced antibiotics",
    "a salt-marsh republic where treaties are enforced by blind ledger-keepers",
    "a snowbound logging county in 1974 Oregon cut off by a collapsed highway bridge",
    "a subterranean geothermal city beneath Reykjavik during a grid brownout",
    "a 1928 Mediterranean passenger steamer quarantined three miles off Naples",
    "a dry-lake solar array in New Mexico staffed by a twelve-person night crew",
    "a 1715 Baltic port city where amber guilds control the winter grain supply",
    "a quiet Midwest rail junction town where freight trains never stop on schedule",
    "a deep-sea fiber-optic repair vessel anchored over the Mid-Atlantic Ridge",
    "a 1984 East European film archive slated for quiet liquidation",
    "a high-desert telescope observatory in Chile during an unpredicted dust storm",
    "a terraced mountain monastery that mints copper weights for three rival valleys",
    "a 1953 Chicago meatpacking district during a sudden heatwave strike",
    "a floating hydroponic barge collective drifting through the Sargasso Sea",
    "an abandoned provincial opera house converted into a refugee transit hall",
    "a 2012 Arctic weather station where the icebreaker is three weeks overdue",
    "a hillside quarry town in Portugal built above flooded Roman silver mines",
    "a near-future Tokyo ward where old analog subway lines serve as black markets",
    "a 1871 riverboat landing on the Mississippi after a bank collapse",
    "a remote Scottish hydro-dam village where the reservoir hides a drowned parish",
    "a 1947 postwar Vienna printing cooperative running on rationed paper",
    "a glass-domed botanical quarantine station in the Canary Islands",
    "a border customs depot in the Andes where altitude sickness slows every inspection",
    "a coastal lighthouse supply town in Nova Scotia during a seven-day fog",
    "a 1999 financial clearinghouse in Zurich on the night before a currency switch",
    "an ancient dry-stone caravan town surviving on one shrinking underground aquifer",
    "a decommissioned nuclear icebreaker moored as a floating clinic in the North Sea",
]

CHARACTER_SHIFTS = [
    "make the protagonist 64 years old, semi-retired, and hiding a worsening tremor instead of a young idealist",
    "turn the protagonist from an innocent bystander into someone who quietly profited from the original cover-up",
    "make the antagonist genuinely polite, soft-spoken, and convinced they are saving lives rather than a cartoon villain",
    "change the sidekick into the protagonist's estranged adult sibling who refuses to forgive a ten-year-old debt",
    "make the protagonist deaf, reading rooms through floorboards, reflections, and lip-reading",
    "change the mentor from a wise protector into a terrified bureaucrat trying to bury their own paper trail",
    "make the protagonist obsessively methodical and emotionally guarded, expressing panic only through tiny habits",
    "change the rival from an outsider into the protagonist's former spouse who knows every weak spot",
    "make the protagonist a rookie who is visibly out of their depth and improvising on sheer stubbornness",
    "turn the calm authority figure into someone secretly dying and running out of time to finish one final job",
]

WORLD_RULES = [
    "every written contract loses legal force unless witnessed inside a running-water courtyard",
    "synthetic biology replaced silicon microchips in 1998, so buildings, locks, and archives are grown from living tissue",
    "any iron left un-oiled rusts to powder within twelve hours due to an airborne industrial catalyst",
    "sleep is rationed by municipal chime towers, and people who stay awake past curfew lose legal protections",
    "all long-distance communication runs through pneumatic brass tubes that can be tapped by guild inspectors",
    "artificial memory-grafts exist, but every borrowed memory erases one of your own childhood memories permanently",
    "the tide rises forty feet every nine hours, submerging the lower half of the city twice a day",
    "weather forecasts are classified state property, and private barometers carry a prison sentence",
    "electricity fails above the third floor of every building, forcing all power and wealth into the basements",
    "a quiet pathogen makes people unable to lie aloud without their pulse spiking audibly on brass cuff-monitors",
]

MID_STORY_DIRECTIVES = [
    "move the story completely out of the lab/office into a hostile public street and introduce a rival faction hunting the same ledger",
    "reveal that the protagonist's closest ally has been feeding coordinates to the opposition since Chapter 1",
    "cut off all communications and power right as a third party arrives with a worse offer",
    "kill off the safety net (the mentor is arrested or disappears) so the protagonist has to make an irreversible choice alone",
    "introduce a stubborn local investigator who doesn't care about the grand conspiracy—only about one missing person",
    "force the protagonist to team up temporarily with the exact person who tried to ruin them two chapters ago",
    "expose that the prize everyone is fighting over is actually a decoy, and the real one is already in transit",
    "flip the ticking clock from three days down to forty minutes because of an unexpected weather or security shift",
    "bring an ordinary civilian witness into the middle of the operation who refuses to stay quiet",
    "reveal that the organization funding the protagonist is quietly preparing to erase the entire town once the job is done",
]

CONFLICTS = [
    "a missing shipment manifest that proves a bridge collapse was deliberate",
    "an undocumented biological sample that starts altering the building's air filters",
    "a forged signature on a water-rights deed that will bankrupt forty families by Friday",
    "a dead courier's locked satchel containing two passports with the same photograph",
    "a hidden room behind the archive shelving that doesn't appear on any municipal blueprint",
    "an off-the-books medical trial whose surviving patients are starting to remember the same place",
    "a sabotaged turbine bearing that will blow during tonight's peak load unless someone shuts the grid down",
    "a stolen cipher key hidden inside a child's brass music box",
    "an unscheduled quarantine order sealed before the first symptom was even reported",
    "a quiet blackmail note naming the exact minute a witness stepped off the ferry",
]

CATEGORIES = [
    "chapter_2_continuation",
    "midpoint_chapter",
    "dark_night_chapter",
    "finale_chapter",
    "change_character",
    "change_world_rule",
    "make_more_engaging",
    "mid_story_directive",
    "dialogue_subtext_rewrite",
    "pov_flip_chapter",
]


def build_300_diverse_seeds(seed: int = 2027) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    items: List[Dict[str, object]] = []

    idx = 0
    for c_idx, cat in enumerate(CATEGORIES):
        for j in range(30):
            genre = GENRES[(c_idx * 3 + j) % len(GENRES)]
            world = WORLDS[(c_idx * 5 + j * 2 + (j // 10)) % len(WORLDS)]
            conflict = CONFLICTS[(c_idx * 7 + j) % len(CONFLICTS)]
            char_shift = CHARACTER_SHIFTS[(c_idx + j) % len(CHARACTER_SHIFTS)]
            world_rule = WORLD_RULES[(c_idx * 2 + j) % len(WORLD_RULES)]
            directive = MID_STORY_DIRECTIVES[(c_idx * 3 + j) % len(MID_STORY_DIRECTIVES)]

            sid = f"craft_{idx + 1:03d}"

            if cat == "chapter_2_continuation":
                prompt = (
                    f"Write Chapter 2 of a {genre} novel set in {world}.\n\n"
                    f"Recap of Chapter 1: Our protagonist uncovered {conflict} and barely escaped the initial confrontation, "
                    f"leaving them with one clue and a suspicious local contact.\n\n"
                    f"Now write Chapter 2: move the story into a new location, introduce active opposition, advance the plot "
                    f"without repeating Chapter 1's beats, and end on a sharp complication or setback."
                )
            elif cat == "midpoint_chapter":
                prompt = (
                    f"Write a pivotal Midpoint Chapter (Chapter 9) of a {genre} novel set in {world}.\n\n"
                    f"Story state so far: For eight chapters, the protagonist has been reacting defensively to {conflict}, "
                    f"trying to keep their head down and protect their normal life.\n\n"
                    f"Write Chapter 9 so a concrete revelation shatters their old assumption and forces them to shift from "
                    f"passive survivor to proactive hunter. Ground every beat in sensory detail and dialogue."
                )
            elif cat == "dark_night_chapter":
                prompt = (
                    f"Write a tense late-book Dark Night / Black Moment chapter (Chapter 17) of a {genre} novel set in {world}.\n\n"
                    f"Story state: The protagonist's careful plan to resolve {conflict} just collapsed publicly, an ally has "
                    f"walked away or been captured, and the antagonist holds all the leverage.\n\n"
                    f"Write Chapter 17 showing the visceral fallout, an impossible dilemma where every remaining option carries "
                    f"a heavy personal cost, and the quiet, gritty decision that launches the final act."
                )
            elif cat == "finale_chapter":
                prompt = (
                    f"Write the Final Chapter (climax and resolution) of a {genre} novel set in {world}.\n\n"
                    f"Story state: Everything surrounding {conflict} comes to a head tonight. The protagonist can no longer "
                    f"rely on brute force or luck—they have to use a flaw or limitation of the antagonist's own system.\n\n"
                    f"Write the complete Final Chapter: tight climactic confrontation, earned resolution of the core stakes, "
                    f"and a restrained, memorable final image."
                )
            elif cat == "change_character":
                prompt = (
                    f"I'm revising a {genre} chapter set in {world} centered on {conflict}, and the protagonist feels too generic.\n\n"
                    f"Change the character: {char_shift}.\n\n"
                    f"Briefly explain in 3–4 crisp lines how this character change alters the scene's choices and subtext, "
                    f"then write the full rewritten chapter showing the new character in live action and dialogue."
                )
            elif cat == "change_world_rule":
                prompt = (
                    f"Take a {genre} story set in {world} dealing with {conflict}, and make the world have this concrete rule: "
                    f"{world_rule}.\n\n"
                    f"First note in 3 short lines how this rule reshapes daily habits and the chapter's obstacle, then write "
                    f"a full, immersive chapter where the rule actively drives the plot and dialogue (no info-dumping)."
                )
            elif cat == "make_more_engaging":
                prompt = (
                    f"My draft for a {genre} chapter set in {world} about {conflict} reads like a flat summary—too much "
                    f"explaining, people standing in one room talking about the plot, zero physical tension.\n\n"
                    f"Make it genuinely engaging: put the characters in motion under a ticking clock, replace exposition with "
                    f"sharp sensory detail and subtext, and end the chapter on an earned hook."
                )
            elif cat == "mid_story_directive":
                prompt = (
                    f"Continue my {genre} novel set in {world} (centered on {conflict}) into the next chapter, and apply this "
                    f"exact steering change right now: {directive}.\n\n"
                    f"Write the full next chapter executing this turn naturally, with concrete setting details, crisp dialogue, "
                    f"and escalating stakes."
                )
            elif cat == "dialogue_subtext_rewrite":
                prompt = (
                    f"Write a tense two-person confrontation scene from a {genre} novel set in {world} where {conflict} is "
                    f"hanging over both characters—but neither person is allowed to state the real accusation aloud.\n\n"
                    f"Use Hemingway's Iceberg subtext: anchor the scene in a mundane physical task (repairing something, "
                    f"serving food, sorting papers), keep dialogue sparse and tactical, and let pauses and small actions carry the dread."
                )
            else:  # pov_flip_chapter
                prompt = (
                    f"Write a pivotal chapter of a {genre} novel set in {world} about {conflict} strictly from the "
                    f"antagonist's or a compromised witness's point of view.\n\n"
                    f"Make their internal logic chillingly reasonable, show what the protagonist doesn't know yet (dramatic irony), "
                    f"and end with a quiet action that sets a trap for the next chapter."
                )

            items.append({
                "id": sid,
                "category": cat,
                "genre": genre,
                "world": world,
                "conflict": conflict,
                "prompt": prompt,
            })
            idx += 1

    rng.shuffle(items)
    return items


def build_messages(item: Dict[str, object]) -> List[Dict[str, str]]:
    sys_msg = (
        "You are a master novelist and fiction editor writing publication-grade scenes and chapters. "
        "Follow the user's exact story directive directly with zero preamble (NEVER open with 'Certainly!', "
        "'Absolutely!', or 'Here is your chapter'), zero emojis, and zero summary tables or author's notes at the end. "
        "Invent grounded, realistic names (NEVER use cliché AI names like Elara, Silas, Aris, Vance, Thorne, Lyra, Kael, or Marcus). "
        "Write crisp, sensory, character-driven prose with real subtext, concrete physical actions, and forward narrative momentum."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": str(item["prompt"])},
    ]


def call_deepseek(
    api_key: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 4200,
    temperature: float = 0.80,
    top_p: float = 0.92,
    max_retries: int = 8,
) -> Tuple[str, int]:
    url = "https://api.deepseek.com/v1/chat/completions"
    payload = json.dumps({
        "model": "deepseek-chat",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            comp_toks = int(data.get("usage", {}).get("completion_tokens", len(text.split())))
            if text:
                return text, comp_toks
        except Exception as e:
            wait_s = min(30, 3 * (attempt + 1))
            print(f"[retry {attempt+1}/{max_retries}] {type(e).__name__}: {e} -> sleeping {wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError("Exceeded max_retries calling DeepSeek API")


def merge_master_600() -> None:
    old_rows = [json.loads(l) for l in OLD_300_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_rows = [json.loads(l) for l in NEW_300_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    master = []
    for r in old_rows:
        master.append({
            "id": r["id"],
            "split": "playbook_300",
            "category": r.get("playbook_id", "playbook"),
            "genre": r.get("genre", ""),
            "prompt": r["prompt"],
            "reference": r["reference"],
            "words": r.get("words", len(r["reference"].split())),
            "generator": r.get("generator", "deepseek-chat"),
        })
    for r in new_rows:
        master.append({
            "id": r["id"],
            "split": "diverse_craft_300",
            "category": r.get("category", "craft"),
            "genre": r.get("genre", ""),
            "prompt": r["prompt"],
            "reference": r["reference"],
            "words": r.get("words", len(r["reference"].split())),
            "generator": r.get("generator", "deepseek-chat"),
        })

    with MASTER_600_PATH.open("w", encoding="utf-8") as f:
        for row in master:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    words = [m["words"] for m in master]
    by_cat: Dict[str, int] = {}
    for m in master:
        by_cat[m["category"]] = by_cat.get(m["category"], 0) + 1
    summary = {
        "total_examples": len(master),
        "old_playbooks": len(old_rows),
        "new_diverse_craft": len(new_rows),
        "avg_words": round(sum(words) / max(1, len(words)), 1),
        "min_words": min(words) if words else 0,
        "max_words": max(words) if words else 0,
        "by_category": by_cat,
    }
    (OUT_DIR / "summary_600_master.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nMerged {len(master)} examples ({len(old_rows)} old + {len(new_rows)} new, avg {summary['avg_words']}w) -> {MASTER_600_PATH}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key-file", type=str, default=r"C:\projects\api\deepseek.txt")
    ap.add_argument("--workers", type=int, default=25)
    ap.add_argument("--max-tokens", type=int, default=4200)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = build_300_diverse_seeds()
    seeds_path = OUT_DIR / "seeds_300_diverse_craft.json"
    seeds_path.write_text(json.dumps(seeds, indent=2, ensure_ascii=False), encoding="utf-8")

    by_cat: Dict[str, int] = {}
    for s in seeds:
        by_cat[s["category"]] = by_cat.get(s["category"], 0) + 1
    print(f"Built {len(seeds)} unique diverse craft seeds ({len({s['prompt'] for s in seeds})} unique prompts)")
    print("By category:", by_cat)
    if args.dry_run:
        print("\nSample prompt:\n", seeds[0]["prompt"])
        return

    raw = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    if "=" in raw and not raw.startswith("sk-"):
        raw = raw.split("=", 1)[1].strip()
    api_key = raw.splitlines()[0].strip().strip('"').strip("'")

    done_ids = set()
    if NEW_300_PATH.exists():
        for line in NEW_300_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    todo = [it for it in seeds if it["id"] not in done_ids]
    print(f"Target: {NEW_300_PATH} | already_done={len(done_ids)} | remaining={len(todo)} | workers={args.workers}", flush=True)

    lock = threading.Lock()
    stats = {"done": 0, "toks": 0}
    t0 = time.time()

    def run_one(item: Dict[str, object]) -> None:
        text, comp_toks = call_deepseek(api_key, build_messages(item), max_tokens=args.max_tokens)
        rec = {
            "id": item["id"],
            "category": item["category"],
            "genre": item["genre"],
            "prompt": item["prompt"],
            "reference": text,
            "words": len(text.split()),
            "generator": "deepseek-chat",
        }
        with lock:
            with NEW_300_PATH.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["done"] += 1
            stats["toks"] += comp_toks
            dt = max(time.time() - t0, 0.1)
            now = len(done_ids) + stats["done"]
            eta_m = (dt / stats["done"]) * (len(todo) - stats["done"]) / 60.0
            print(
                f"[{now:3d}/300] {item['id']} ({item['category']}) | {rec['words']}w | "
                f"agg={stats['toks']/dt:.0f} tok/s | ETA {eta_m:.1f}m",
                flush=True,
            )

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, it) for it in todo]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    merge_master_600()


if __name__ == "__main__":
    main()
