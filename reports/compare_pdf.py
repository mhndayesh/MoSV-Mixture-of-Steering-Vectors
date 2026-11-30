"""Side-by-side PDF of plain vs trained answers for the trained topics, so a person can read every answer.

Reads one evaluation (answers and Haiku verdicts written by `v6_0_1.evaluate`) and prints, per prompt: the prompt,
the plain model's full answer next to the trained model's full answer, and which yes/no checks each one passed.

Run (any Python with `markdown`; Microsoft Edge prints the PDF):
    python reports/compare_pdf.py --eval-dir data_review/qwen4b/eval --tag test_qwen_sd_dbg_steer_0069 \
        --topics debugging system_design --title "MoSV Qwen3-4B v6.0.1" --out results/qwen4b_test_answers.pdf
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from v6_0_1.behaviors import questions  # noqa: E402

EDGE = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
CSS = """
body{font-family:Segoe UI,Arial,sans-serif;font-size:9.5pt;margin:0}
h1{font-size:18pt} h2{font-size:14pt;page-break-before:always}
.item{page-break-before:always}
.prompt{background:#f3f3f3;padding:6px 8px;border-left:4px solid #888;white-space:pre-wrap}
table.side{width:100%;border-collapse:collapse;table-layout:fixed}
table.side td{vertical-align:top;width:50%;padding:4px 8px;border:1px solid #ccc;overflow-wrap:anywhere}
table.side th{background:#e8e8e8;padding:4px} pre,code{white-space:pre-wrap;font-size:8.5pt}
.yes{color:#1a7f37;font-weight:bold} .no{color:#b42318;font-weight:bold}
table.sum{border-collapse:collapse} table.sum td,table.sum th{border:1px solid #ccc;padding:3px 8px}
"""


def rows(path: Path) -> dict[str, dict]:
    """jsonl rows keyed by prompt id (evaluation writes one plain answer per prompt)."""
    return {r["id"]: r for r in map(json.loads, filter(str.strip, path.read_text(encoding="utf-8").splitlines()))}


def share(verdict: dict) -> float:
    """Share of behavior checks (b1..bN) passed."""
    b = [ok for k, ok in verdict["pass"].items() if k.startswith("b")]
    return sum(b) / len(b)


def checks_html(topic: str, verdict: dict) -> str:
    """One line per question: pass / fail, behavior checks first, then the correctness guard."""
    asked = questions(topic)
    return "<br>".join(f'<span class="{"yes" if ok else "no"}">{"PASS" if ok else "fail"}</span> {k}: {html.escape(asked[k])}'
                       for k, ok in verdict["pass"].items())


def md(text: str) -> str:
    """Markdown to HTML with raw HTML shown as text: answers are model output, never markup to run."""
    m = markdown.Markdown(extensions=["fenced_code", "tables"])
    m.preprocessors.deregister("html_block")
    m.inlinePatterns.deregister("html")
    return m.convert(text)


def item(n: int, topic: str, base: dict, new: dict, vb: dict, vn: dict) -> str:
    head = lambda who, v, a: f"{who} (behavior {share(v):.2f}, {a['tokens']} tokens)"  # noqa: E731
    return (f'<div class="item"><h3>{topic} #{n}</h3><div class="prompt">{html.escape(base["prompt"])}</div>'
            f'<table class="side"><tr><th>{head("BEFORE: plain model", vb, base)}</th>'
            f'<th>{head("AFTER: MoSV trained", vn, new)}</th></tr>'
            f'<tr><td>{checks_html(topic, vb)}</td><td>{checks_html(topic, vn)}</td></tr>'
            f'<tr><td>{md(base["answer"])}</td><td>{md(new["answer"])}</td></tr></table></div>')


def page(args) -> str:
    d, split = Path(args.eval_dir), args.tag.split("_")[0]
    base, new = rows(d / f"{split}_base.jsonl"), rows(d / f"{args.tag}.jsonl")
    vb, vn = rows(d / f"{split}_base_checks.jsonl"), rows(d / f"{args.tag}_checks.jsonl")
    parts, summary = [], []
    for topic in args.topics:
        ids = [i for i, r in base.items() if r["topic"] == topic and i in new and i in vb and i in vn]
        sb, sn = (sum(share(v[i]) for i in ids) / len(ids) for v in (vb, vn))
        wins = sum((share(vn[i]) > share(vb[i])) + 0.5 * (share(vn[i]) == share(vb[i])) for i in ids)
        summary.append(f"<tr><td>{topic}</td><td>{len(ids)}</td><td>{sb:.2f} &rarr; {sn:.2f}</td>"
                       f"<td>{100 * wins / len(ids):.1f}%</td></tr>")
        parts.append(f"<h2>{topic}: {len(ids)} prompts</h2>")
        parts += [item(n, topic, base[i], new[i], vb[i], vn[i]) for n, i in enumerate(ids, 1)]
    return (f"<!doctype html><meta charset='utf-8'><style>{CSS}</style><h1>{html.escape(args.title)}: before vs after</h1>"
            f"<p>Split: <b>{split}</b>. Plain prompts, no rules given. Left: the base model. Right: the same model with the "
            f"trained experts (the shipped GGUF). Checks: Claude Haiku yes/no verdicts, one answer per call; b1-b4 are the "
            f"behaviors taught, g1 is the correctness guard.</p><table class='sum'><tr><th>Topic</th><th>Prompts</th>"
            f"<th>Behavior, before &rarr; after</th><th>After better</th></tr>{''.join(summary)}</table>" + "".join(parts))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--tag", required=True, help="e.g. test_qwen_sd_dbg_steer_0069")
    p.add_argument("--topics", nargs="+", required=True)
    p.add_argument("--title", default="MoSV")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out).resolve()
    page_file = out.with_suffix(".html")
    page_file.write_text(page(args), encoding="utf-8")
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", page_file.as_uri()], check=True, timeout=600)
    page_file.unlink()
    print(f"saved {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
