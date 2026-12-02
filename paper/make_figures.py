"""Make every chart of paper/mosv.md from the two result files, and from nothing else.

    python paper/make_figures.py          # run from the repo root; writes paper/figures/*.png (200 dpi) and *.svg

Reads results/mosv_qwen3_4b.json and results/mosv_gemma4_12b.json. The test charts (F1, F2, F3, F6) show the final
model of each file: the key "test_after_router_tune". Needs matplotlib; no GPU, no network.

Colors: base model blue, model with MoSV experts orange, in every chart that shows the two. Each chart also says its
numbers in text, so no reading depends on color alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
FILES = {"Qwen3-4B": "results/mosv_qwen3_4b.json", "Gemma 4 12B": "results/mosv_gemma4_12b.json"}
FINAL = "test_after_router_tune"  # the final model of each file

BASE, MODEL = "#2a78d6", "#eb6834"            # base model, model with MoSV experts: the same in every chart
BETTER, WORSE, SAME = "#1baf7a", "#6250d6", "#c9c8c2"
TOLD = "#0b0b0b"
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3de"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
WIDTH = 10.0  # inches; at 200 dpi the PNG is 2,000 px wide, twice what GitHub shows

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK_SOFT,
    "axes.edgecolor": GRID, "xtick.color": INK_SOFT, "ytick.color": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "svg.hashsalt": "mosv",
})


def load() -> dict[str, dict]:
    return {name: json.loads((ROOT / path).read_text(encoding="utf-8")) for name, path in FILES.items()}


def words(topic: str) -> str:
    return topic.replace("_", " ")


def panels(height: float, right_text: bool = True):
    """One row, two panels (one per model) that share the topic axis."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, height), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.885 if right_text else 0.97, top=0.80, bottom=0.17, wspace=0.50 if right_text else 0.12)
    return fig, axes


def rows_axis(ax, labels: list[str], xlabel: str) -> None:
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)  # the first row on top
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)


def side_text(ax, row: float, text: str, bold: bool = False) -> None:
    """A value written to the right of the panel, on the row's height."""
    ax.text(1.03, row, text, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9,
            color=INK, fontweight="bold" if bold else "normal")


def dumbbell(ax, row: float, base: float, model: float) -> None:
    ax.plot([base, model], [row, row], color="#9a9992", linewidth=2, zorder=2, solid_capstyle="round")
    # the base dot is the larger one, so it still shows as a ring when both values are the same
    ax.scatter([base], [row], s=120, color=BASE, edgecolor="white", linewidth=1.5, zorder=3, clip_on=False)
    ax.scatter([model], [row], s=40, color=MODEL, marker="D", edgecolor="white", linewidth=1.2, zorder=4, clip_on=False)


def two_marks(fig, extra: list = ()) -> None:
    marks = [Line2D([], [], marker="o", color="none", markerfacecolor=BASE, markeredgecolor="white", markersize=11, label="base model"),
             Line2D([], [], marker="D", color="none", markerfacecolor=MODEL, markeredgecolor="white", markersize=7,
                    label="same model with MoSV experts"), *extra]
    fig.legend(handles=marks, loc="upper center", ncol=len(marks), frameon=False, bbox_to_anchor=(0.5, 1.0), handletextpad=0.3)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, metadata={"Software": None})
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)
    print(f"wrote paper/figures/{name}.png and .svg")


def f1_habits(results: dict) -> None:
    """Share of habit checks passed per topic: behavior_base -> behavior_mosv."""
    fig, axes = panels(3.9)
    for ax, (name, r) in zip(axes, results.items()):
        topics = r[FINAL]["topics"]
        for row, t in enumerate(topics.values()):
            dumbbell(ax, row, t["behavior_base"], t["behavior_mosv"])
            side_text(ax, row, f"{t['behavior_base']:.2f} → {t['behavior_mosv']:.2f}")
        rows_axis(ax, [words(t) for t in topics], "share of the four habit checks passed")
        ax.set_xlim(0, 1)
        ax.set_title(f"{name}  ({r[FINAL]['total']['prompts']} test prompts)")
    two_marks(fig)
    save(fig, "f1_habits")


def f2_better_worse_same(results: dict) -> None:
    """Prompts where the model passes more, fewer or as many habit checks as the base: better, worse, same."""
    fig, axes = panels(3.9)
    for ax, (name, r) in zip(axes, results.items()):
        topics, total = r[FINAL]["topics"], r[FINAL]["total"]
        for row, t in enumerate(topics.values()):
            left = 0
            for key, color in (("better", BETTER), ("worse", WORSE), ("same", SAME)):
                ax.barh(row, t[key], left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5, zorder=2)
                if t[key] >= 4:
                    ax.text(left + t[key] / 2, row, str(t[key]), ha="center", va="center", fontsize=8.5,
                            color="white" if key == "worse" else INK, zorder=3)
                left += t[key]
            side_text(ax, row, f"{t['better']} / {t['worse']} / {t['same']}")
        rows_axis(ax, [words(t) for t in topics], "test prompts")
        ax.set_xlim(0, 44)
        ax.set_title(f"{name}  ({total['better']} / {total['worse']} / {total['same']} of {total['prompts']})")
    fig.legend(handles=[Patch(color=BETTER, label="better: more habit checks passed than the base answer"),
                        Patch(color=WORSE, label="worse: fewer"), Patch(color=SAME, label="same")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.4)
    save(fig, "f2_better_worse_same")


def passed(share: float, prompts: int) -> int:
    """A share of a topic's prompts as a count (each topic has one guard question, so share x prompts is whole)."""
    return round(share * prompts)


def f3_guard(results: dict) -> None:
    """Answers that pass the topic's guard question: guard_base -> guard_mosv, as counts."""
    fig, axes = panels(3.9)
    for ax, (name, r) in zip(axes, results.items()):
        topics, total = r[FINAL]["topics"], r[FINAL]["total"]
        for row, t in enumerate(topics.values()):
            dumbbell(ax, row, 100 * t["guard_base"], 100 * t["guard_mosv"])
            side_text(ax, row, f"{passed(t['guard_base'], t['prompts'])} → {passed(t['guard_mosv'], t['prompts'])} of {t['prompts']}")
        rows_axis(ax, [words(t) for t in topics], "answers that pass the guard question (%)")
        ax.set_xlim(0, 103)
        ax.set_xticks(range(0, 101, 20))
        ax.set_title(f"{name}  ({total['guard_passed_base']} → {total['guard_passed_mosv']} of {total['prompts']})")
    two_marks(fig)
    save(fig, "f3_guard")


def f4_router(results: dict) -> None:
    """Held-out tokens routed to the right class, per class (rows) and expert layer (columns), prompts and answers.
    The routers of the final model, measured with the experts acting: router_tune.after.held_out_accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.6), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.90, top=0.82, bottom=0.09, wspace=0.10)
    for ax, (name, r) in zip(axes, results.items()):
        accuracy = r["router_tune"]["after"]["held_out_accuracy"]
        layers, classes = list(accuracy), r["classes"]
        columns = [(part, layer) for part in ("prompt", "answer") for layer in layers]
        grid = [[accuracy[layer][part][c] for part, layer in columns] for c in classes]
        xs = [k + (0.25 if part == "answer" else 0) for k, (part, _) in enumerate(columns)]  # a gap between the two groups
        for i, values in enumerate(grid):
            for x, v in zip(xs, values):
                ax.add_patch(plt.Rectangle((x - 0.48, i - 0.46), 0.96, 0.92, color=BLUES((v - 0.3) / 0.7), linewidth=0))
                ax.text(x, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 0.62 else INK)
        ax.set_xlim(-0.55, xs[-1] + 0.55)
        ax.set_ylim(len(classes) - 0.5, -0.5)
        ax.set_xticks(xs, [f"layer\n{layer}" for _, layer in columns], fontsize=8.5)
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0)
        ax.set_yticks(range(len(classes)), [words(c) for c in classes])
        ax.spines["bottom"].set_visible(False)
        for part, x in (("prompt tokens", 1.0), ("answer tokens", 4.25)):
            ax.text(x, len(classes) - 0.25, part, ha="center", va="top", fontsize=9.5, color=INK_SOFT)
        ax.set_title(name, pad=34)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(30, 100), cmap=BLUES), ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("held-out tokens sent to the right class (%)")
    bar.outline.set_visible(False)
    save(fig, "f4_router")


def f5_loss(results: dict) -> None:
    """Held-out loss per answer token: base, model, and for all topics together the base told the rules."""
    fig, axes = panels(4.3)
    for ax, (name, r) in zip(axes, results.items()):
        e = r["experts"]
        dumbbell(ax, 0, e["held_out_loss_base"], e["held_out_loss"])
        ax.scatter([e["held_out_loss_told_the_rules"]], [0], s=120, color=TOLD, marker="|", linewidth=2.5, zorder=5)
        side_text(ax, 0, f"{e['held_out_loss_base']:.2f} → {e['held_out_loss']:.2f}", bold=True)
        for row, topic in enumerate(e["held_out_loss_by_topic"], start=1):
            dumbbell(ax, row, e["held_out_loss_base_by_topic"][topic], e["held_out_loss_by_topic"][topic])
            side_text(ax, row, f"{e['held_out_loss_base_by_topic'][topic]:.2f} → {e['held_out_loss_by_topic'][topic]:.2f}")
        rows_axis(ax, ["all topics", *(words(t) for t in e["held_out_loss_by_topic"])], "held-out loss per answer token (lower is better)")
        ax.axhline(0.5, color=GRID, linewidth=1)
        ax.set_xlim(0, 2.0)
        ax.set_title(f"{name}  (told the rules: {e['held_out_loss_told_the_rules']:.2f})")
    two_marks(fig, [Line2D([], [], marker="|", color="none", markeredgecolor=TOLD, markersize=12, markeredgewidth=2.5,
                           label="base model told the rules (all topics only)")])
    save(fig, "f5_loss")


def f6_tokens(results: dict) -> None:
    """Mean answer length per topic, in tokens: tokens_base and tokens_mosv."""
    fig, axes = panels(4.3, right_text=False)
    for ax, (name, r) in zip(axes, results.items()):
        topics = r[FINAL]["topics"]
        for row, t in enumerate(topics.values()):
            for shift, key, color in ((-0.19, "tokens_base", BASE), (0.19, "tokens_mosv", MODEL)):
                ax.barh(row + shift, t[key], height=0.34, color=color, zorder=2)
                ax.text(t[key] + 25, row + shift, f"{t[key]:,}", ha="left", va="center", fontsize=8.5, color=INK)
        rows_axis(ax, [words(t) for t in topics], "mean answer length (tokens)")
        ax.set_xlim(0, 2100)
        ax.set_xticks(range(0, 2001, 500), [f"{v:,}" for v in range(0, 2001, 500)])
        ax.set_title(name)
    fig.legend(handles=[Patch(color=BASE, label="base model"), Patch(color=MODEL, label="same model with MoSV experts")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    save(fig, "f6_tokens")


def main() -> None:
    results = load()
    for chart in (f1_habits, f2_better_worse_same, f3_guard, f4_router, f5_loss, f6_tokens):
        chart(results)


if __name__ == "__main__":
    main()
