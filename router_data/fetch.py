"""Step 0: download the public sources into data_review/system_design_raw/. Skips what is already there.

    python -m router_data.fetch            # about 700 MB; needs 7-Zip
The old design pool (stackexchange/, adr/) is described in that folder's README.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import time
import urllib.parse
import urllib.request

from router_data.files import RAW

SEVEN_ZIP = shutil.which("7z") or "C:/Program Files/7-Zip/7z.exe"
DBA = ("https://huggingface.co/datasets/HuggingFaceTB/stackexchange_2025_md/resolve/refs%2Fconvert%2Fparquet/dba.stackexchange.com/train/0000.parquet",
       "4a4bb6faf3532cfbddf28aa2dbf00ad64c8a122fe83939c3f94be97a5e1f8c0d")
SECURITY = ("https://archive.org/download/stackexchange/security.stackexchange.com.7z", "cc6de9272d9a9edcecdbbfd4f85a8b9e")
API = "https://api.stackexchange.com/2.3/questions?"
TAGS = {  # Stack Exchange API: one page of 100 per tag. More pages = more data (300 free requests a day)
    "softwareengineering": ["performance", "caching", "scalability", "optimization", "microservices", "api-design"],
    "stackoverflow": ["scalability", "load-testing", "caching", "latency", "throughput", "event-sourcing", "saga", "message-queue",
                      "eventual-consistency", "distributed-transactions", "high-availability", "idempotent", "microservices",
                      "api-design", "api-gateway", "bounded-contexts", "api-versioning", "blue-green-deployment",
                      "infrastructure-as-code", "autoscaling"],
    "serverfault": ["performance", "load-balancing", "scalability", "high-availability", "failover", "deployment", "monitoring",
                    "infrastructure"],
    "devops": ["deployment", "continuous-deployment", "kubernetes"]}
PAGE = 2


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


def api_questions() -> list[dict]:
    found = []
    for site, tags in TAGS.items():
        for tag in tags:
            query = dict(site=site, tagged=tag, sort="votes", order="desc", pagesize=100, page=PAGE, filter="withbody")
            request = urllib.request.Request(API + urllib.parse.urlencode(query), headers={"Accept-Encoding": "gzip"})
            data = json.loads(gzip.decompress(urllib.request.urlopen(request, timeout=60).read()))
            found += [{"site": site, "title": q["title"], "body": q["body"], "score": q["score"], "tags": q["tags"]} for q in data["items"]]
            time.sleep(data.get("backoff", 0) + 0.2)
    return found


def main() -> None:
    download(DBA[0], RAW / "dba" / "train.parquet", "sha256", DBA[1])
    archive = RAW / "security" / "security.7z"
    download(SECURITY[0], archive, "md5", SECURITY[1])
    if not (archive.parent / "Posts.xml").exists():
        subprocess.run([SEVEN_ZIP, "e", "-y", "security.7z", "Posts.xml"], cwd=archive.parent, check=True)
    api = RAW / "se_api" / "questions.json"
    if not api.exists():
        api.parent.mkdir(parents=True, exist_ok=True)
        api.write_text(json.dumps(api_questions(), ensure_ascii=False), encoding="utf-8")
    print(f"ok {api}", flush=True)


if __name__ == "__main__":
    main()
