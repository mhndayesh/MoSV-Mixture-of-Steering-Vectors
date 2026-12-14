"""Step 0: download the public sources into data_review/system_design_raw/. Skips what is already there.

    python -m router_data.fetch            # about 700 MB to download, 1 GB on disk; needs 7-Zip (https://www.7-zip.org)
Downloads: DBA Stack Exchange (one parquet file), the Information Security Stack Exchange dump (unpacked with 7-Zip),
and the questions of TAGS from the Stack Exchange API. A rerun fetches only the tags of TAGS the file does not hold yet.
Not downloaded: the older private pool (stackexchange/questions.json, adr/, sorted.jsonl); collect skips it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import time
import urllib.parse
import urllib.request

from router_data.files import RAW

SEVEN_ZIP = shutil.which("7z") or shutil.which("C:/Program Files/7-Zip/7z.exe")
DBA = ("https://huggingface.co/datasets/HuggingFaceTB/stackexchange_2025_md/resolve/refs%2Fconvert%2Fparquet/dba.stackexchange.com/train/0000.parquet",
       "4a4bb6faf3532cfbddf28aa2dbf00ad64c8a122fe83939c3f94be97a5e1f8c0d")
SECURITY = ("https://archive.org/download/stackexchange/security.stackexchange.com.7z", "cc6de9272d9a9edcecdbbfd4f85a8b9e")
API = "https://api.stackexchange.com/2.3/questions?"
TAGS = {  # Stack Exchange API: one request of 100 questions per tag (300 free requests a day). More tags = more data
    "softwareengineering": ["performance", "caching", "scalability", "optimization", "microservices", "api-design"],
    "stackoverflow": ["scalability", "load-testing", "caching", "latency", "throughput", "event-sourcing", "saga", "message-queue",
                      "eventual-consistency", "distributed-transactions", "high-availability", "idempotent", "microservices",
                      "api-design", "api-gateway", "bounded-contexts", "api-versioning", "blue-green-deployment",
                      "infrastructure-as-code", "autoscaling"],
    "serverfault": ["performance", "load-balancing", "scalability", "high-availability", "failover", "deployment", "monitoring",
                    "infrastructure"],
    "devops": ["deployment", "continuous-deployment", "kubernetes"]}
PAGE = 2  # on purpose: questions 101-200 by votes of each tag are what the labeled data set was made from (3,516 questions)


def digest(path, kind: str) -> str:
    h = hashlib.new(kind)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, path, kind: str, want: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    if digest(path, kind) != want:
        raise SystemExit(f"{path} does not match its checksum: delete it and run again")
    print(f"ok {path}", flush=True)


def api_page(site: str, tag: str) -> list[dict]:
    query = dict(site=site, tagged=tag, sort="votes", order="desc", pagesize=100, page=PAGE, filter="withbody")
    request = urllib.request.Request(API + urllib.parse.urlencode(query), headers={"Accept-Encoding": "gzip"})
    data = json.loads(gzip.decompress(urllib.request.urlopen(request, timeout=60).read()))
    time.sleep(data.get("backoff", 0) + 0.2)
    return [{"site": site, "tag": tag, "title": q["title"], "body": q["body"], "score": q["score"], "tags": q["tags"]} for q in data["items"]]


def api_questions(path) -> None:
    """Add the questions of every tag of TAGS that the file does not hold yet. Saved after each tag: a stopped run goes on."""
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if any("tag" not in q for q in saved):
        print(f"{path} does not say which tag each question came from: delete it to fetch again", flush=True)
        return
    have = {(q["site"], q["tag"]) for q in saved}
    todo = [(site, tag) for site, tags in TAGS.items() for tag in tags if (site, tag) not in have]
    path.parent.mkdir(parents=True, exist_ok=True)
    for site, tag in todo:
        saved += api_page(site, tag)
        path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    print(f"ok {path} ({len(todo)} new tags)", flush=True)


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    archive = RAW / "security" / "security.7z"
    unpacked = (archive.parent / "Posts.xml").exists()
    if not unpacked and not SEVEN_ZIP:
        raise SystemExit("needs 7-Zip on PATH: https://www.7-zip.org")
    download(DBA[0], RAW / "dba" / "train.parquet", "sha256", DBA[1])
    download(SECURITY[0], archive, "md5", SECURITY[1])
    if not unpacked:
        subprocess.run([SEVEN_ZIP, "e", "-y", "security.7z", "Posts.xml"], cwd=archive.parent, check=True)
    api_questions(RAW / "se_api" / "questions.json")


if __name__ == "__main__":
    main()
