"""One reader per source of design questions. Each yields {"title", "text", "source"}. What each one keeps:

  old_pool              the older private pool: Software Engineering questions with a system tag, 2+ votes and an answer,
                        and architecture decision records (only their Context), where an earlier Haiku pass kept the item
                        as a real system-design situation (sorted.jsonl). Texts are cut at 3,000 characters.
  dba                   2+ votes, an answer, not closed, a design tag (DBA_TAGS), 60+ words and 3,000 characters at most
  security              the same, with SECURITY_TAGS
  software_engineering  1+ votes, an answer, a design tag (DESIGN_TAGS), 60+ words and 3,000 characters at most
  stack_exchange_api    60+ words and 3,000 characters at most, under 15 % code. Its tags and votes are fetch's choice:
                        questions 101-200 by votes of each tag of fetch.TAGS.
A reader whose raw files are missing gives nothing and says so in one line: dba, security and stack_exchange_api come
from fetch; old_pool and software_engineering read private files that fetch does not download.
"""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from router_data.files import RAW, read

FETCH = "run python -m router_data.fetch first"
PRIVATE = "optional: the older private pool, which fetch does not download"
DBA_TAGS = re.compile(r"database-design|^schema$|normaliz|partition|shard|data-warehouse|nosql|high-avail|^replication|multi-tenan|"
                      r"architect|scalab|data-model|erd|star-schema|best-practices|^eav$|denormal|time-series|audit|history|temporal|"
                      r"disaster|hierarchy|inheritance|database-recommendation")
SECURITY_TAGS = re.compile(r"authenticat|authoriz|access-control|oauth|openid|saml|sso|single-sign|^api|^rest$|web-service|"
                           r"key-management|session-manag|jwt|microserv|architect|cloud|^aws|amazon|azure|secur.*design|threat-model|"
                           r"multi-tenan|secret|database|web-application|pci-dss|hipaa|data-leak|audit|network-design|dmz|docker|"
                           r"container|defense|isolation|segment|iot|credit-card|file-upload|backup|encryption|tokens?$")
DESIGN_TAGS = re.compile(r"^(performance|optimization|caching|cache|scalability|latency|throughput|load-balancing|high-performance|"
                         r"profiling|event-sourcing|event-driven.*|message-queue|messaging|saga|eventual-consistency|distributed-.*|"
                         r"high-availability|idempotent|concurrency|microservices|api|api-design|rest|web-services|soa|service|"
                         r"integration|deployment|continuous-.*|devops|docker|azure|aws|cloud-computing|hosting|database|"
                         r"database-design|relational-database|nosql|sql|security|authentication|authorization|encryption|oauth2?|"
                         r"access-control)$")
# Tags of the Software Engineering questions that went to the earlier Haiku pass (old_pool).
SYS_TAGS = re.compile(r"architect|microservice|scalab|distributed|event-sourcing|cqrs|message-queue|messaging|caching|"
                      r"load-balanc|high-availab|replication|sharding|cloud|event-driven|kafka|queue|system-design|fault-toler")
DECISION = chr(10) * 2 + "Decision:" + chr(10)  # what follows it in a decision record is the answer


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", text or "")).strip()


def fits(text: str) -> bool:
    return len(text.split()) >= 60 and len(text) <= 3000


def prose(body: str) -> bool:
    return sum(map(len, re.findall(r"<pre.*?</pre>", body, re.S))) < 0.15 * max(1, len(body))


def tagged(tags: list[str], pattern: re.Pattern) -> bool:
    return any(pattern.search(t) for t in tags)


def ready(source: str, why: str, *paths: Path) -> bool:
    """False, and one line that says so, when a raw file of the source is missing: its reader then gives nothing."""
    gone = next((p for p in paths if not p.exists()), None)
    if gone:
        print(f"skipped {source}: {gone} not found ({why})", flush=True)
    return gone is None


def old_items(questions: Path, records: list[Path]) -> list[dict]:
    """Everything the earlier Haiku pass read, under the ids it used in sorted.jsonl."""
    out = [{"id": f"se_{q['id']}", "source": "stackexchange", "title": q["title"], "text": plain(q["body"])[:3000]}
           for q in json.loads(questions.read_text(encoding="utf-8"))
           if tagged(q["tags"], SYS_TAGS) and q["score"] >= 2 and q["answers"] >= 1]
    out += [{"id": f"adr_{a['PrimaryKey']}", "source": "adr", "title": a["Title"],
             "text": f"Context:\n{a['Context']}\n\nDecision:\n{a['Decision']}"[:3000]} for path in records for a in read(path)]
    return out


def old_pool():
    """Software Engineering questions and decision records that Haiku kept as system design on 2026-11-30 (3,630)."""
    kept_file, questions = RAW / "sorted.jsonl", RAW / "stackexchange" / "questions.json"
    records = [RAW / "adr" / f"{split}.jsonl" for split in ("train", "val", "test")]
    if not ready("old_pool", PRIVATE, kept_file, questions, *records):
        return
    kept = {r["id"] for r in read(kept_file) if r.get("suitable")}
    for item in old_items(questions, records):
        if item["id"] in kept and item["source"] == "adr":
            yield {"title": "", "text": item["text"].split(DECISION)[0], "source": "old"}  # decision records: only their Context
        elif item["id"] in kept:
            yield {"title": item["title"], "text": item["text"], "source": "old"}


def dba():
    path = RAW / "dba" / "train.parquet"
    if not ready("dba", FETCH, path):
        return
    import pyarrow.parquet as pq
    columns = ["Title", "Body", "Tags", "Score", "AnswerCount", "ClosedDate"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=5000, columns=columns):
        for q in batch.to_pylist():
            text, tags = plain(q["Body"]), [t for t in re.split(r"[<>|]", q["Tags"] or "") if t]
            if (q["Score"] or 0) >= 2 and (q["AnswerCount"] or 0) >= 1 and not q["ClosedDate"] and tagged(tags, DBA_TAGS) and fits(text):
                yield {"title": q["Title"] or "", "text": text, "source": "dba"}


def security():
    path = RAW / "security" / "Posts.xml"
    if not ready("security", FETCH, path):
        return
    for _, post in ET.iterparse(path):
        if post.tag == "row":
            q = post.attrib
            if q.get("PostTypeId") == "1" and int(q.get("Score", 0)) >= 2 and int(q.get("AnswerCount", 0)) >= 1 and "ClosedDate" not in q:
                text, tags = plain(q.get("Body", "")), [t for t in re.split(r"[<>|]", q.get("Tags", "")) if t]
                if tagged(tags, SECURITY_TAGS) and fits(text):
                    yield {"title": q.get("Title", ""), "text": text, "source": "security"}
            post.clear()


def software_engineering():
    path = RAW / "stackexchange" / "questions.json"
    if not ready("software_engineering", PRIVATE, path):
        return
    for q in json.loads(path.read_text(encoding="utf-8")):
        text = plain(q["body"])
        if q["answers"] >= 1 and q["score"] >= 1 and tagged(q["tags"], DESIGN_TAGS) and fits(text):
            yield {"title": q["title"], "text": text, "source": "software_engineering"}


def stack_exchange_api():
    path = RAW / "se_api" / "questions.json"
    if not ready("stack_exchange_api", FETCH, path):
        return
    for q in json.loads(path.read_text(encoding="utf-8")):
        text = q["text"] if "text" in q else plain(q["body"])  # a file saved before fetch.py holds plain text and its share of code
        if fits(text) and (q["code"] < 0.15 if "code" in q else prose(q["body"])):
            yield {"title": html.unescape(q["title"]), "text": text, "source": q["site"]}


SOURCES = [old_pool, dba, security, software_engineering, stack_exchange_api]  # the first source to have a text keeps it
