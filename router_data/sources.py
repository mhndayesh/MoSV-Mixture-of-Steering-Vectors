"""One reader per source of design questions. Each yields {"title", "text", "source"} and only questions worth using:
a design tag, enough votes, an answer, not closed, 60+ words, 3,000 characters at most, mostly prose."""

from __future__ import annotations

import html
import json
import re
import sys
import xml.etree.ElementTree as ET

from router_data.files import RAW, ROOT, read

sys.path.insert(0, str(ROOT / "reports"))  # the old pool's reader; the reports scripts import each other by plain name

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


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", text or "")).strip()


def fits(text: str) -> bool:
    return len(text.split()) >= 60 and len(text) <= 3000


def prose(body: str) -> bool:
    return sum(map(len, re.findall(r"<pre.*?</pre>", body, re.S))) < 0.15 * max(1, len(body))


def tagged(tags: list[str], pattern: re.Pattern) -> bool:
    return any(pattern.search(t) for t in tags)


def old_pool():
    """Software Engineering questions and decision records that Haiku kept as system design on 2026-11-30 (3,630)."""
    from label_design_branches import prompt_text
    from sort_design_data import items
    kept = {r["id"] for r in read(RAW / "sorted.jsonl") if r.get("suitable")}
    for item in items():
        if item["id"] in kept and item["source"] == "adr":
            yield {"title": "", "text": prompt_text(item), "source": "old"}  # decision records: only their Context
        elif item["id"] in kept:
            yield {"title": item["title"], "text": item["text"], "source": "old"}


def dba():
    import pyarrow.parquet as pq
    columns = ["Title", "Body", "Tags", "Score", "AnswerCount", "ClosedDate"]
    for batch in pq.ParquetFile(RAW / "dba" / "train.parquet").iter_batches(batch_size=5000, columns=columns):
        for q in batch.to_pylist():
            text, tags = plain(q["Body"]), [t for t in re.split(r"[<>|]", q["Tags"] or "") if t]
            if (q["Score"] or 0) >= 2 and (q["AnswerCount"] or 0) >= 1 and not q["ClosedDate"] and tagged(tags, DBA_TAGS) and fits(text):
                yield {"title": q["Title"] or "", "text": text, "source": "dba"}


def security():
    for _, post in ET.iterparse(RAW / "security" / "Posts.xml"):
        if post.tag == "row":
            q = post.attrib
            if q.get("PostTypeId") == "1" and int(q.get("Score", 0)) >= 2 and int(q.get("AnswerCount", 0)) >= 1 and "ClosedDate" not in q:
                text, tags = plain(q.get("Body", "")), [t for t in re.split(r"[<>|]", q.get("Tags", "")) if t]
                if tagged(tags, SECURITY_TAGS) and fits(text):
                    yield {"title": q.get("Title", ""), "text": text, "source": "security"}
            post.clear()


def software_engineering():
    for q in json.loads((RAW / "stackexchange" / "questions.json").read_text(encoding="utf-8")):
        text = plain(q["body"])
        if q["answers"] >= 1 and q["score"] >= 1 and tagged(q["tags"], DESIGN_TAGS) and fits(text):
            yield {"title": q["title"], "text": text, "source": "software_engineering"}


def stack_exchange_api():
    for q in json.loads((RAW / "se_api" / "questions.json").read_text(encoding="utf-8")):
        text = q["text"] if "text" in q else plain(q["body"])  # the first download (2026-12-02) saved plain text
        if fits(text) and (q["code"] < 0.15 if "code" in q else prose(q["body"])):
            yield {"title": html.unescape(q["title"]), "text": text, "source": q["site"]}


SOURCES = [old_pool, dba, security, software_engineering, stack_exchange_api]  # the first source to have a text keeps it
