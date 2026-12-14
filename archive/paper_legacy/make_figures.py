"""Make every chart and every diagram of paper/mosv.md.

    python paper/make_figures.py          # run from the repo root; writes paper/figures/*.png (200 dpi)

Charts F1-F6: from the two result files, results/mosv_qwen3_4b.json and results/mosv_gemma4_12b.json, and from nothing
else. The test charts (F1, F2, F3, F6) show the final model of each file: the key "test_after_router_tune".
Diagrams D1-D5: shapes and text that say what the code does; each function names the files its facts come from.
Numbers in a diagram come from the two result files or from the constants below, each with its source.
Needs matplotlib; no GPU, no network, no model.

Colors, the same in every figure: base model blue, experts (and the model with MoSV experts) orange, router green,
"none" grey, data and files white with an outline. Every chart also says its numbers in text and every diagram labels
its boxes, so no reading depends on color alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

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
    plt.close(fig)
    print(f"wrote paper/figures/{name}.png")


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


# ---------------------------------------------------------------------------------------------------------------------
# Diagrams. Coordinates: 1 unit = 0.1 inch, the canvas is 100 units wide, so shapes keep their proportions.

# fill and edge of each kind of box: the same meaning in every diagram
PARTS = {"base": ("#dce9f9", BASE), "expert": ("#fde3d6", MODEL), "router": ("#d6f1e5", BETTER), "none": ("#e9e8e3", "#8a8982"),
         "data": ("white", INK_SOFT), "step": ("white", INK), "plain": ("white", "#8a8982")}
COLOR_KEY = [("base", "base model: frozen, never trained", 33), ("router", "router: new, trained", 22),
             ("expert", "experts: new, trained", 23), ("none", "“none”: adds zero", 0)]
MONO = "DejaVu Sans Mono"
# Facts that are in no result file, with their source:
TOTAL_LAYERS = {"Qwen3-4B": 36, "Gemma 4 12B": 48}   # num_hidden_layers in each model's Hugging Face config.json (not in git);
                                                     # 36 is also in docs/history/QWEN3_4B_V6_0_1.md ("9, 18, 27 (of 36")
WIDTHS = {"Qwen3-4B": 2560, "Gemma 4 12B": 3840}     # hidden_size in the same config.json; README.md ("128 x 2,560") and
                                                     # docs/ROUTER_PIPELINE.md ("3,840 numbers (Gemma 4 12B)")
INNER = 128                                          # FF in mosv/experts_qwen3.py and mosv/experts_gemma4.py


def canvas(height: float, title: str, subtitle: str = ""):
    """An empty diagram of `height` inches with its title lines. Returns (fig, ax)."""
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height * 10)
    ax.axis("off")
    write(ax, 2, height * 10 - 3.2, title, size=13.5, weight="bold", ha="left")
    if subtitle:
        write(ax, 2, height * 10 - 6.6, subtitle, size=10, color=INK_SOFT, ha="left")
    return fig, ax


def write(ax, x: float, y: float, text: str, size: float = 9.5, weight: str = "normal", color: str = INK, ha: str = "center",
          va: str = "center", mono: bool = False, **more) -> None:
    ax.text(x, y, text, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, family=MONO if mono else "DejaVu Sans",
            zorder=6, **more)


def block(ax, x: float, y: float, w: float, h: float, kind: str, rows: list[str], size: float = 9.5) -> None:
    """A box of one kind with centered lines of text. A line starting with "*" is bold, with "`" bold monospace."""
    fill, edge = PARTS[kind]
    shape = "square,pad=0" if kind == "data" else "round,pad=0,rounding_size=0.7"  # data and files have square corners
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=shape, facecolor=fill, edgecolor=edge, linewidth=1.3, zorder=2))
    step = size * 0.2
    top = y + h / 2 + step * (len(rows) - 1) / 2
    for i, row in enumerate(rows):
        write(ax, x + w / 2, top - i * step, row.lstrip("*`"), size=size, weight="bold" if row[:1] in "*`" else "normal",
              mono=row.startswith("`"))


def arrow(ax, *points: tuple, color: str = INK_SOFT) -> None:
    """A line through `points` with an arrow head at its end."""
    if len(points) > 2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=color, linewidth=1.5, solid_capstyle="projecting", solid_joinstyle="miter", zorder=3)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=13, color=color, linewidth=1.5,
                                 shrinkA=0, shrinkB=0, zorder=3))


def sign(ax, x: float, y: float, text: str) -> None:
    """A small circle with an operator in it: + (add) or × (multiply)."""
    ax.add_patch(Circle((x, y), 1.4, facecolor="white", edgecolor=INK, linewidth=1.3, zorder=4))
    write(ax, x, y - 0.05, text, size=12, weight="bold")


def key(ax, x: float, y: float, entries: list[tuple]) -> None:
    """One row that says what each box color means. entries: (kind, label, distance to the next entry)."""
    for kind, label, advance in entries:
        fill, edge = PARTS[kind]
        ax.add_patch(Rectangle((x, y - 0.9), 2.8, 1.8, facecolor=fill, edgecolor=edge, linewidth=1.3))
        write(ax, x + 3.7, y, label, ha="left")
        x += advance


def tag(ax, x: float, y: float, text: str, fill: str) -> None:
    """A small filled label, its right end at x."""
    write(ax, x, y, text, size=9, weight="bold", color="white", ha="right",
          bbox={"boxstyle": "round,pad=0.3", "facecolor": fill, "edgecolor": "none"})


def d1_where(results: dict) -> None:
    """Where MoSV sits: the frozen stack of layers of both models, the three expert layers marked.
    Facts: expert layers = "layers" in the result files (mosv/model.py TARGETS); totals = TOTAL_LAYERS; experts beside the
    layer's own MLP = the mlp hooks in mosv/experts_qwen3.py and experts_gemma4.py; 7 experts = "classes" minus "none";
    one file with every base tensor copied unchanged = mosv/build.py; file size = test_after_router_tune.gguf.bytes."""
    fig, ax = canvas(7.1, "Where MoSV sits in the model",
                     "Three layers get a router and one expert per topic, beside the layer's own MLP. All other weights are the base model's, unchanged.")
    key(ax, 2, 61.0, COLOR_KEY)
    for x0, (name, r) in zip((1, 50.6), results.items()):
        (a, b, c), total, experts = r["layers"], TOTAL_LAYERS[name], len(r["classes"]) - 1
        write(ax, x0 + 1, 56.2, f"{name}: {total} layers, numbered 0 to {total - 1}", size=11, weight="bold", ha="left")
        y = 15.4
        for group in ((0, a - 1), a, (a + 1, b - 1), b, (b + 1, c - 1), c, (c + 1, total - 1)):
            if isinstance(group, tuple):  # layers without experts, drawn as one block
                block(ax, x0 + 5, y, 21, 3.6, "base", [f"layers {group[0]} to {group[1]}: unchanged"])
                y += 4.2
                continue
            block(ax, x0 + 5, y, 21, 5.6, "base", [])
            write(ax, x0 + 6.2, y + 3.8, f"layer {group}", size=10, weight="bold", ha="left")
            write(ax, x0 + 6.2, y + 1.8, "attention +", size=9, ha="left")
            ax.add_patch(FancyBboxPatch((x0 + 15.6, y + 0.8), 9.6, 4.0, boxstyle="round,pad=0,rounding_size=0.5", facecolor="#bcd6f6",
                                        edgecolor=BASE, linewidth=1.1, zorder=3))
            write(ax, x0 + 20.4, y + 2.8, "its own MLP", size=9)
            write(ax, x0 + 27.6, y + 2.75, "+", size=13, weight="bold")
            block(ax, x0 + 29.2, y, 8.0, 5.6, "router", ["*router", "picks one"], size=9)
            arrow(ax, (x0 + 37.2, y + 2.8), (x0 + 39.4, y + 2.8))
            block(ax, x0 + 39.4, y + 2.5, 9.0, 3.1, "expert", [f"*{experts} experts"], size=9)
            block(ax, x0 + 39.4, y, 9.0, 2.5, "none", ["or “none”"], size=9)
            y += 6.2
        arrow(ax, (x0 + 2.5, 14.6), (x0 + 2.5, y + 0.8))  # the token's way up, beside the stack
        write(ax, x0 + 0.8, 13.2, "in: one token's state", ha="left")
        write(ax, x0 + 0.8, y + 2.2, "out: to the output layer", ha="left")
        size = r[FINAL]["gguf"]["bytes"] / 1e9
        block(ax, x0 + 1, 2.0, 47.4, 7.4, "data", [f"*shipped as one GGUF file for llama.cpp ({size:.2f} GB)",
                                                   "every base weight copied unchanged", "+ 3 routers + the experts of the three layers"])
    save(fig, "d1_where")


def layer_panel(ax, y0: float, title: str, classes: list[str], width: int, gemma: bool) -> None:
    """One family's expert layer, left to right, with its formula under it (d2_expert_layer). The text of every box and
    the formula are the module docstrings of mosv/experts_qwen3.py (gemma=False) and mosv/experts_gemma4.py (gemma=True)."""
    if gemma:
        formula = "out = post_ffw_norm( rms(m) + w2 * rms( expert_k( rms(h) ) ) )     k = argmax( router @ rms(h) / sqrt(width) )"
        notes = ["h = the state entering the feed-forward block;  m = the output of the layer's own MLP;  rms(v) = v scaled to root mean square 1",
                 "w2 = one trained vector per layer, shared by its experts; it starts at zero, so untrained experts add nothing"]
    else:
        formula = "out = mlp(x) + expert_k(x)     k = argmax( router @ x )"
        notes = ["x = normed MLP input;  down_k starts at zero (untrained = plain model);  training caps gate_k, up_k, down_k norms (clamp_norms_)"]
    strip = 3.1 + 1.9 * len(notes)
    ax.add_patch(Rectangle((1.5, y0), 97, strip, facecolor="#f5f4f0", edgecolor="none", zorder=1))
    write(ax, 3, y0 + strip - 1.6, formula, weight="bold", ha="left", mono=True)
    for i, note in enumerate(notes):
        write(ax, 3, y0 + strip - 3.7 - 1.9 * i, note, size=9, color=INK_SOFT, ha="left")

    low = y0 + strip + 6.7             # the lower path: router and experts
    top, mid = low + 9.1, low + 4.55   # the upper path: the layer's own MLP; between them the input and the sum
    write(ax, 2, low + 13.5, title, size=11, weight="bold", ha="left")
    block(ax, 1.5, mid - 4, 10, 8, "plain", ["`h" if gemma else "`x", "one token's", "state"], size=9)
    arrow(ax, (11.5, mid), (13.2, mid), (13.2, top), (20, top))
    if gemma:
        arrow(ax, (13.2, mid), (13.2, low), (14.6, low))
        block(ax, 14.6, low - 1.5, 3.8, 3, "plain", ["rms"], size=9)
        arrow(ax, (18.4, low), (20, low))
    else:
        arrow(ax, (13.2, mid), (13.2, low), (20, low))
    block(ax, 20, top - 2.1, 48.5, 4.2, "base", ["*the layer's own norm and MLP: frozen" if gemma else "*the layer's own MLP: frozen"])
    block(ax, 20, low - 4.3, 16.5, 8.6, "router", ["*router", "one linear map", f"{len(classes)} classes × {width:,}", "picks one: argmax"], size=9)
    arrow(ax, (36.5, low), (39.5, low))
    ax.add_patch(Rectangle((39.5, low - 5.7), 29, 11.4, facecolor="white", edgecolor="#8a8982", linewidth=1.1, zorder=1))  # the eight classes
    write(ax, 54, low + 4.4, "one expert per topic, or “none”", size=9)
    topics = [c for c in classes if c != "none"]
    longest = max(topics, key=len)  # the longest name shares the last, two-box row with "none"
    rest = [t for t in topics if t != longest]
    for row, (names, widths) in enumerate(((rest[:3], (8.3, 9.2, 9.7)), (rest[3:], (8.3, 9.2, 9.7)), ([longest, "none"], (14.4, 13.1)))):
        x = 40.1
        for name, w in zip(names, widths):
            block(ax, x, low + 0.75 - row * 2.75, w, 2.3, "none" if name == "none" else "expert",
                  ["none: adds zero" if name == "none" else words(name)], size=9)
            x += w + 0.3
    end = 68.5
    if gemma:
        for y in (top, low):
            arrow(ax, (68.5, y), (70.3, y))
            block(ax, 70.3, y - 1.5, 3.8, 3, "plain", ["rms"], size=9)
        block(ax, 74.1, low - 1.5, 6.0, 3, "expert", ["*× w2"], size=9)
        end = 74.1
    arrow(ax, (end, top), (83, top), (83, mid + 1.4))
    arrow(ax, (80.1 if gemma else end, low), (83, low), (83, mid - 1.4))
    sign(ax, 83, mid, "+")
    if gemma:
        arrow(ax, (84.4, mid), (86, mid))
        block(ax, 86, mid - 2.2, 8.2, 4.4, "base", ["own norm:", "frozen"], size=9)
    arrow(ax, (94.2 if gemma else 84.4, mid), (98.5, mid))
    write(ax, 98.5, mid + 3.5, "out, to the next layer", ha="right")


def expert_inset(ax, y0: float, widths: dict) -> None:
    """What one expert is inside: three matrices (gate, up, down in both experts files), inner width INNER."""
    ax.add_patch(Rectangle((1.5, y0), 97, 17.4, facecolor="white", edgecolor=MODEL, linewidth=1.3, zorder=1))
    write(ax, 3, y0 + 15.4, "Inside one expert: three small matrices", size=11, weight="bold", ha="left")
    mid, high, low = y0 + 9.2, y0 + 11.6, y0 + 6.8
    block(ax, 3, mid - 1.6, 7.5, 3.2, "plain", ["its input"], size=9)
    arrow(ax, (10.5, mid), (12.5, mid), (12.5, high), (14.5, high))
    arrow(ax, (12.5, mid), (12.5, low), (14.5, low))
    block(ax, 14.5, high - 1.6, 17.5, 3.2, "expert", [f"*gate_k:  {INNER} × width"], size=9)
    block(ax, 14.5, low - 1.6, 17.5, 3.2, "expert", [f"*up_k:  {INNER} × width"], size=9)
    arrow(ax, (32, high), (34, high))
    block(ax, 34, high - 1.6, 9.5, 3.2, "plain", ["silu or gelu"], size=9)
    arrow(ax, (43.5, high), (47, high), (47, mid + 1.4))
    arrow(ax, (32, low), (47, low), (47, mid - 1.4))
    sign(ax, 47, mid, "×")
    arrow(ax, (48.4, mid), (51, mid))
    block(ax, 51, mid - 1.6, 18.5, 3.2, "expert", [f"*down_k:  width × {INNER}"], size=9)
    arrow(ax, (69.5, mid), (72, mid))
    write(ax, 73, mid + 1.0, "the steering vector", weight="bold", ha="left")
    write(ax, 73, mid - 1.0, "of this token: width numbers", size=9, ha="left")
    sizes = " and ".join(f"{w:,} in {name}" for name, w in widths.items())
    write(ax, 3, y0 + 3.3, "expert_k(x) = down_k( act( gate_k x ) * ( up_k x ) )", weight="bold", ha="left", mono=True)
    write(ax, 3, y0 + 1.3, f"act = silu in Qwen3, gelu in Gemma 4;  width = {sizes};  the inner width is {INNER} in both", size=9,
          color=INK_SOFT, ha="left")


def d2_expert_layer(results: dict) -> None:
    """Inside one expert layer, for one token: the two paths and how they are added, per family, and an expert's inside.
    Facts: mosv/experts_qwen3.py and mosv/experts_gemma4.py (docstrings, hooks, shapes), mosv/model.py (router_hooks: what
    the router reads), the 8 classes = "classes" in the result files, widths = WIDTHS."""
    classes = [r["classes"] for r in results.values()]
    if classes[0] != classes[1]:
        raise SystemExit("d2: the two result files have different classes; the diagram lists one set")
    if len(classes[0]) != 8:
        raise SystemExit("d2: the box of classes is laid out for 7 topics and none")
    fig, ax = canvas(8.95, "Inside one expert layer, for one token",
                     "Two paths are added: the layer's own MLP, and the one expert the router picks. Left to right; the formula is under each model.")
    key(ax, 2, 79.4, COLOR_KEY)
    layer_panel(ax, 50.2, "Qwen3-4B  (llama.cpp architecture hy_v3)", classes[0], WIDTHS["Qwen3-4B"], gemma=False)
    layer_panel(ax, 20.4, "Gemma 4 12B  (llama.cpp architecture gemma4)", classes[0], WIDTHS["Gemma 4 12B"], gemma=True)
    expert_inset(ax, 1.5, WIDTHS)
    save(fig, "d2_expert_layer")


def layer_mean(accuracy: dict) -> float:
    """One number per layer of a router report: the mean over its classes, prompt and answer tokens together
    (mean_share in mosv/router.py, the mean the tune's keep rule uses)."""
    values = [v for part in accuracy.values() for v in part.values() if v is not None]
    return sum(values) / len(values)


# d3's example: which class each layer picks for each token of one made-up debugging answer. Not measured.
EXAMPLE_TOKENS = ["The", "log", "shows", "a", "leak", ",", "so", "check", "the", "cache", "size", "first"]
EXAMPLE_PICKS = {"third expert layer": "D D D D D n D D D P P D", "second expert layer": "n D D D D D D D D P D D",
                 "first expert layer": "n D D D D n D D D D D D"}
EXAMPLE_KINDS = {"D": ("expert", ""), "P": ("expert", "perf."), "n": ("none", "none")}


def d3_routing(results: dict) -> None:
    """One answer, three layers: every token is routed again at each expert layer (an illustration), and how often the
    three layers agree (measured). Facts: per-token routing at each layer = the hooks in mosv/experts_*.py; agreement =
    router_tune.after.layers_agree and layers_agree_and_right (agreement() in mosv/router.py); per-layer accuracy =
    layer_mean of router_tune.after.held_out_accuracy; why the tune exists = tune_router in mosv/train.py."""
    fig, ax = canvas(6.9, "One answer, three layers: each token is routed again at each layer",
                     "The three routers decide separately, so one token can go to different experts at different layers.")
    write(ax, 2, 58.6, "ILLUSTRATION, not measured data:", weight="bold", ha="left")
    write(ax, 30, 58.6, "a made-up debugging answer; each cell is the class one router picks for one token", ha="left")
    x0, w, h = 22, 5.0, 4.0
    for row, (layer, picks) in enumerate(EXAMPLE_PICKS.items()):
        y = 51.2 - row * (h + 0.5)
        write(ax, x0 - 1.5, y + h / 2, layer, ha="right")
        for column, pick in enumerate(picks.split()):
            kind, label = EXAMPLE_KINDS[pick]
            fill, edge = PARTS[kind]
            other = pick == "P"  # another topic's expert: a darker orange and a label, so it does not depend on color alone
            ax.add_patch(Rectangle((x0 + column * w, y), w - 0.5, h, facecolor="#f3a27e" if other else fill, edgecolor=edge, linewidth=1.3))
            write(ax, x0 + column * w + (w - 0.5) / 2, y + h / 2, label, size=9, weight="bold" if other else "normal")
    rows = list(EXAMPLE_PICKS.values())
    for column, token in enumerate(EXAMPLE_TOKENS):
        x = x0 + column * w + (w - 0.5) / 2
        write(ax, x, 40.0, token, mono=True)
        same = len({picks.split()[column] for picks in rows}) == 1
        write(ax, x, 36.6, "yes" if same else "no", size=9, weight="normal" if same else "bold", color=INK_SOFT if same else INK)
    write(ax, x0 - 1.5, 40.0, "token", ha="right", color=INK_SOFT)
    write(ax, x0 - 1.5, 36.6, "same at all three?", ha="right", color=INK_SOFT)
    arrow(ax, (84.2, 43.2), (84.2, 54.6))
    write(ax, 85.6, 51.6, "each layer's", size=9, ha="left", color=INK_SOFT)
    write(ax, 85.6, 49.8, "experts change", size=9, ha="left", color=INK_SOFT)
    write(ax, 85.6, 48.0, "what the next", size=9, ha="left", color=INK_SOFT)
    write(ax, 85.6, 46.2, "router reads", size=9, ha="left", color=INK_SOFT)
    for x, (kind, fill, label) in zip((22, 55, 74), (("expert", None, "the answer's topic: debugging expert"),
                                                     ("expert", "#f3a27e", "another expert"), ("none", None, "“none”: adds zero"))):
        ax.add_patch(Rectangle((x, 32.1), 2.8, 1.8, facecolor=fill or PARTS[kind][0], edgecolor=PARTS[kind][1], linewidth=1.3))
        write(ax, x + 3.7, 33.0, label, ha="left")

    ax.plot([2, 98], [29.4, 29.4], color=GRID, linewidth=1.2)
    write(ax, 2, 26.6, "MEASURED on held-out texts, the final models, experts on:", weight="bold", ha="left")
    write(ax, 47.5, 26.6, "share of tokens (result files, key router_tune.after)", ha="left")
    for x, (name, r) in zip((2, 51), results.items()):
        after = r["router_tune"]["after"]
        ax.add_patch(Rectangle((x, 7.8), 47, 16.4, facecolor="white", edgecolor=INK_SOFT, linewidth=1.3))
        write(ax, x + 1.5, 21.9, name, size=11, weight="bold", ha="left")
        for row, (label, share) in enumerate((("all three layers pick the same class", after["layers_agree"]),
                                              ("the same class, and the right one", after["layers_agree_and_right"]))):
            y = 18.3 - row * 3.4
            write(ax, x + 1.5, y, label, size=9, ha="left")
            ax.add_patch(Rectangle((x + 26.5, y - 0.9), 12, 1.8, facecolor=GRID, edgecolor="none"))
            ax.add_patch(Rectangle((x + 26.5, y - 0.9), 12 * share, 1.8, facecolor=BETTER, edgecolor="none"))
            write(ax, x + 39.4, y, f"{100 * share:.2f} %", weight="bold", ha="left")
        layers = after["held_out_accuracy"]
        write(ax, x + 1.5, 10.4, f"right class at layer {' / '.join(layers)}:", size=9, ha="left")
        write(ax, x + 45.5, 10.4, " / ".join(f"{100 * layer_mean(a):.1f}" for a in layers.values()) + " %", weight="bold", ha="right")
    write(ax, 2, 5.0, "Why the router tune exists: every router is first fitted on the plain model, but the second and third then read states "
          "that the experts", size=9.5, ha="left")
    write(ax, 2, 2.8, "before them have changed. The tune fits those two routers again with the trained experts on.", size=9.5, ha="left")
    save(fig, "d3_routing")


JUDGE, TRAINS_EXPERTS = ("judge: Claude Haiku", INK), ("trains the experts", MODEL)
# d4: (command, tag, kind of box, two lines, what it writes). Each line is what the named module does (its docstring).
ROAD = [
    ("mosv.gate", JUDGE, "step", ["The base model answers 40 training prompts per topic", "twice: plain, and told the rules. Do the rules help?"],
     ["*gate report", "PASS or FAIL per topic;", "it only reports"]),
    ("mosv.make_answers --check", JUDGE, "step", ["The base model answers each training prompt, told the", "rules. Answers that show the habits are kept."],
     ["`answers.jsonl", "the kept answers:", "the training data"]),
    ("mosv.train, its step 1", ("trains the 3 routers", BETTER), "router", ["One linear map per expert layer is fitted on labeled", "texts and on the run's own answers."],
     ["`router.pt", "the three routers"]),
    ("mosv.train, its step 2", TRAINS_EXPERTS, "expert", ["Input: the plain prompt, no rules. Target: the kept", "answer. Only the experts change; the routers pick."],
     ["`steer_XXXX.pt", "checkpoints; the best has", "the lowest held-out loss"]),
    ("mosv.train --tune-router", ("refits 2 routers", BETTER), "router", ["With the trained experts on, the routers of the second", "and third expert layer are fitted again; the better is kept."],
     ["`steer_tuned.pt", "the final checkpoint"]),
    ("mosv.build", None, "step", ["Every base tensor is copied unchanged; the routers", "and the experts are added. Runs on the CPU."],
     ["`model.gguf", "one file for llama.cpp"]),
    ("mosv.compare --check", JUDGE, "step", ["Base model and built model answer the same held-out", "prompts, plain. Each answer is judged alone, blind."],
     ["`report.md  report.json", "every answer, and the", "numbers per topic"]),
    ("mosv.summary", None, "step", ["The run's log and the test reports become one file", "of numbers: no prompts, no answers."],
     ["`results/NAME.json", "one result file"]),
]


def d4_training_road() -> None:
    """From topics to a model: the commands in the order they run, what each reads and writes, what is trained, where the
    judge acts. Facts: the module docstrings and main() of mosv/gate.py, make_answers.py, train.py (steps 1, 2 and
    tune_router), build.py, compare.py, summary.py; the judge = MODEL in mosv/checks.py; 40 prompts = --per-topic in gate.py."""
    fig, ax = canvas(8.6, "From topics to a model: the training road",
                     "Top to bottom, in the order the commands run. Left: what you provide. Right: what each step writes.")
    block(ax, 1.5, 72.4, 97, 4.4, "base", ["*The base model is frozen: no step changes its weights. The only trained parts are the routers and the experts."])
    for x, head in ((11.75, "reads"), (48, "step:  python -m ..."), (86.25, "writes")):
        write(ax, x, 70.2, head, color=INK_SOFT, weight="bold")
    tops = [68.4 - i * 8.6 for i in range(len(ROAD))]
    for i, (top, (command, mark, kind, lines, writes)) in enumerate(zip(tops, ROAD)):
        block(ax, 27, top - 6.2, 42, 6.2, kind, [])
        write(ax, 28.2, top - 1.5, command, size=10, weight="bold", ha="left", mono=True)
        for n, line in enumerate(lines):
            write(ax, 28.2, top - 3.4 - n * 1.8, line, size=9, ha="left")
        if mark:
            tag(ax, 68.2, top - 1.5, mark[0], mark[1])
        block(ax, 74, top - 6.2, 24.5, 6.2, "data", writes, size=9)
        arrow(ax, (69, top - 3.1), (74, top - 3.1))
        if i:
            arrow(ax, (48, top + 2.4), (48, top))
    reads = {0: (2, "data", ["`topics.toml", "rules, checks and guards", "of each topic", "", "`prompts_train.jsonl", "the training prompts"]),
             2: (1, "data", ["*labeled texts", "--router-data FOLDER, or", "--none everyday prompts"]),
             5: (1, "base", ["*the base model's GGUF", "frozen"]),
             6: (1, "data", ["*test prompts", "held out: used in", "no step above"])}
    for first, (rows_spanned, kind, rows) in reads.items():
        bottom = tops[first + rows_spanned - 1] - 6.2
        block(ax, 1.5, bottom, 20.5, tops[first] - bottom, kind, rows, size=9)
        for row in range(first, first + rows_spanned):
            arrow(ax, (22, tops[row] - 3.1), (27, tops[row] - 3.1))
    save(fig, "d4_training_road")


def d5_told() -> None:
    """What "told" means: the same prompt answered plain and told the rules, and what the experts are trained to do.
    Facts: plain and told = mosv/answers.py (docstring); the judge keeps told answers = good() in mosv/make_answers.py;
    the experts train on the plain prompt with the kept answer as target = pairs() and the docstring of mosv/train.py."""
    fig, ax = canvas(4.7, "What “told” means", "The experts are trained so that the plain prompt gets the answer the base model gives when it is told the rules.")
    for y, lane, reads, model, writes in (
            (32.5, "plain", ["*the prompt", "alone"], ["*base model"], ["*plain answer", "shows the topic's habits less often"]),
            (21.0, "told", ["*the topic's rules", "in a system message,", "then the same prompt"], ["*base model"],
             ["*told answer", "shows the habits more often;", "the judge keeps the good ones"]),
            (7.0, "trained", ["*the prompt", "alone: no rules"], None, ["*the model's answer", "trained to match the kept told answer"])):
        write(ax, 2, y, lane, size=11, weight="bold", ha="left")
        block(ax, 13, y - 4, 22, 8, "data", reads, size=9)
        arrow(ax, (35, y), (41, y))
        block(ax, 41, y - 4, 20, 8, "base" if model else "plain", model or [], size=9)
        arrow(ax, (61, y), (67, y))
        block(ax, 67, y - 4, 31.5, 8, "data", writes, size=9)
    block(ax, 41.6, 7.3, 18.8, 3.1, "base", ["*base model, frozen"], size=9)  # the trained model: the same base plus the new parts
    block(ax, 41.6, 3.6, 9.1, 3.1, "router", ["*router"], size=9)
    block(ax, 51.3, 3.6, 9.1, 3.1, "expert", ["*experts"], size=9)
    arrow(ax, (82.75, 17), (82.75, 11))
    write(ax, 84.2, 14.0, "the training target", size=9, ha="left")
    write(ax, 2, 30.3, "how the base", size=9, color=INK_SOFT, ha="left")
    write(ax, 2, 28.6, "model answers", size=9, color=INK_SOFT, ha="left")
    write(ax, 2, 18.8, "makes the", size=9, color=INK_SOFT, ha="left")
    write(ax, 2, 17.1, "training data", size=9, color=INK_SOFT, ha="left")
    write(ax, 2, 4.8, "what MoSV", size=9, color=INK_SOFT, ha="left")
    write(ax, 2, 3.1, "learns", size=9, color=INK_SOFT, ha="left")
    save(fig, "d5_told")


def main() -> None:
    results = load()
    for chart in (f1_habits, f2_better_worse_same, f3_guard, f4_router, f5_loss, f6_tokens):
        chart(results)
    for diagram in (d1_where, d2_expert_layer, d3_routing):
        diagram(results)
    d4_training_road()
    d5_told()


if __name__ == "__main__":
    main()
