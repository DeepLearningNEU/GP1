"""Column-width figures for the IEEE-format final report (3.5 in wide, Times, 8 pt, no in-figure titles).

Redraws the Milestone 3 plots from their result files (results/m3/*/epoch_log.csv, results/m3/tables/*.csv,
results/m3/cross_frozen/captions.jsonl) and the gender plot from results/m4/bias, in print style.
Writes results/m4/figures/paper/*.png.

  python scripts/m4_paper_figures.py
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M3, M4 = ROOT / "results" / "m3", ROOT / "results" / "m4"
OUT = M4 / "figures" / "paper"
COL = 3.5                                      # IEEE column width (in)
INK, INK2, GRID = "#191919", "#555555", "#e3e3e3"
INJ = {"prefix": ("#257de0", "o", "Prefix"), "cross": ("#f47230", "s", "Cross-attention")}
FTS = {"full": ("#257de0", "-", "o", "Full FT"), "lora": ("#f47230", "--", "s", "LoRA"), "frozen": ("#00b894", ":", "^", "Frozen")}
MALE, FEMALE = "#6a4ce2", "#00b894"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "text.color": INK,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "legend.frameon": False, "savefig.dpi": 300,
})


def rows(path):
    return list(csv.DictReader(open(path)))


def style(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def val_loss():
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for ax, inj in zip(axes, ("prefix", "cross")):
        for ft, (col, ls, mk, lab) in FTS.items():
            r = [x for x in rows(M3 / f"{inj}_{ft}" / "epoch_log.csv") if int(x["epoch"]) > 0]
            ep, vl = [int(x["epoch"]) for x in r], [float(x["val_loss"]) for x in r]
            ax.plot(ep, vl, color=col, ls=ls, marker=mk, label=lab)
            best = int(np.argmin(vl))
            ax.plot(ep[best], vl[best], marker=mk, ms=6, mfc="none", mec=col, mew=0.9)
        ax.set_title(INJ[inj][2])
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, 6))
        style(ax)
    axes[0].set_ylabel("Validation loss")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.02, 1.0), handlelength=2.2)
    save(fig, "val_loss.png")


def finetune():
    r = rows(M3 / "tables" / "finetuning_comparison_beam3.csv")
    strat = ["Full fine-tuning", "LoRA", "Prefix tuning (frozen GPT-2)"]
    labels = ["Full FT", "LoRA", "Frozen"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.7))
    x = np.arange(3)
    for ax, m, lo in zip(axes, ("CIDEr", "METEOR"), (0.85, 0.23)):
        for k, (inj, name) in enumerate((("prefix", "Prefix conditioning"), ("cross", "Cross-attention"))):
            v = [float(next(q for q in r if q["Injection"] == name and q["Fine-tuning"] == s)[m]) for s in strat]
            bars = ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=INJ[inj][0], label=INJ[inj][2], edgecolor="white", linewidth=0.6)
            for bb, vv in zip(bars, v):
                ax.text(bb.get_x() + bb.get_width() / 2, vv, f"{vv:.3f}", ha="center", va="bottom", fontsize=5.6, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(lo, None)
        ax.set_ylabel(m)
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.18), ncol=2)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "finetuning.png")


def sensitivity():
    d = rows(M3 / "tables" / "decoding_strategies.csv")
    get = lambda inj, s, m: float(next(q for q in d if q["injection"] == inj and q["strategy"] == s)[m])
    widths, temps = [1, 2, 3, 5, 8, 10], [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    fig, axes = plt.subplots(2, 2, figsize=(COL, 2.9))
    for inj, (col, mk, lab) in INJ.items():
        bs = ["greedy" if w == 1 else f"beam:{w}" for w in widths]
        ts = [f"sample:{t}" for t in temps]
        axes[0, 0].plot(widths, [get(inj, s, "CIDEr") for s in bs], color=col, marker=mk, label=lab)
        axes[0, 1].plot(widths, [get(inj, s, "distinct-2") for s in bs], color=col, marker=mk)
        axes[1, 0].plot(temps, [get(inj, s, "CIDEr") for s in ts], color=col, marker=mk)
        axes[1, 1].plot(temps, [get(inj, s, "distinct-2") for s in ts], color=col, marker=mk)
    for ax in axes[0]:
        ax.set_xlabel("Beam width (1 = greedy)")
        ax.set_xticks(widths)
    for ax in axes[1]:
        ax.set_xlabel("Sampling temperature T")
        ax.set_xticks(temps)
        ax.set_xticklabels(["0.25", "0.5", "0.75", "1", "1.25", "1.5"])
    axes[0, 0].set_ylabel("CIDEr")
    axes[1, 0].set_ylabel("CIDEr")
    axes[0, 1].set_ylabel("distinct-2")
    axes[1, 1].set_ylabel("distinct-2")
    for ax, t in zip(axes.flat, "abcd"):
        style(ax)
        ax.text(-0.3, 1.04, f"({t})", transform=ax.transAxes, fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.subplots_adjust(hspace=0.62, wspace=0.42)
    save(fig, "sensitivity.png")


def frontier():
    d = rows(M3 / "tables" / "decoding_strategies.csv")
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    short = {"beam:10": ("beam 10", (5, 3)), "greedy": ("greedy", (6, -3)), "sample:0.5": ("T=0.5", (6, -2)),
             "nucleus:0.9:1.0": ("nucleus p=0.9", (5, 3)), "sample:1.0": ("T=1", (5, 3)), "sample:1.25": ("T=1.25", (5, 3)),
             "sample:1.5": ("T=1.5", (-4, 6))}
    for inj, (col, mk, lab) in INJ.items():
        q = [r for r in d if r["injection"] == inj]
        ax.scatter([float(r["distinct-2"]) for r in q], [float(r["CIDEr"]) for r in q], color=col, marker=mk, s=14,
                   label=lab, edgecolor="white", linewidth=0.4, zorder=3)
        if inj == "cross":
            for r in q:
                if r["strategy"] in short:
                    lab, off = short[r["strategy"]]
                    ax.annotate(lab, (float(r["distinct-2"]), float(r["CIDEr"])), xytext=off, textcoords="offset points",
                                fontsize=6, color=INK2, ha="right" if off[0] < 0 else "left")
    ax.set_xlabel("Diversity (distinct-2)")
    ax.set_ylabel("Accuracy (CIDEr)")
    ax.legend(loc="upper right")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    save(fig, "frontier.png")


def cider_clip():
    r = [json.loads(l) for l in open(M3 / "cross_frozen" / "captions.jsonl")]
    r = [x for x in r if x["strategy"] == "beam:3"]
    cs, cd = np.array([x["clipscore"] for x in r]), np.array([x["cider"] for x in r])
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    ax.scatter(cs, cd, s=3, color="#257de0", alpha=0.45, linewidth=0)
    ax.set_xlabel("CLIPScore (reference-free)")
    ax.set_ylabel("CIDEr (vs. 5 references)")
    ax.text(0.02, 0.95, f"r = {np.corrcoef(cs, cd)[0, 1]:.2f}, n = {len(r)}", transform=ax.transAxes, va="top", fontsize=7)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    save(fig, "cider_clipscore.png")


def gender():
    order = ["cross_full", "cross_lora", "cross_frozen", "prefix_full", "prefix_lora", "prefix_frozen"]
    names = ["Cross, full FT", "Cross, LoRA", "Cross, frozen", "Prefix, full FT", "Prefix, LoRA", "Prefix, frozen"]
    g = {r["tag"]: r for r in rows(M4 / "bias" / "gender_summary.csv") if r["strategy"] == "beam:3"}
    n_neutral = next(int(r["n_images"]) for r in rows(M4 / "bias" / "reference_labels.csv") if r["label"] == "neutral")
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.5))
    y = np.arange(len(order))
    h = 0.36
    for ax, (km, kf, xl, fmt, lim, title) in zip(axes, [
        ("male_recall", "female_recall", "Share of images", lambda v: f"{v:.0%}", 1.0,
         "(a) Caption uses the gender the references agree on"),
        ("added_male", "added_female", "Number of captions", lambda v: f"{int(v)}", None,
         f"(b) Caption adds a gender to the {n_neutral} gender-neutral images")]):
        for off, key, col, lab in ((-h / 2 - 0.01, km, MALE, "man / boy / he …"), (h / 2 + 0.01, kf, FEMALE, "woman / girl / she …")):
            v = [float(g[t][key]) for t in order]
            ax.barh(y + off, v, height=h, color=col, label=lab)
            for yy, vv in zip(y, v):
                ax.text(vv + (0.012 if lim else 0.15), yy + off, fmt(vv), va="center", fontsize=6, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.set_xlim(0, lim if lim else max(float(g[t][km]) for t in order) * 1.18)
        ax.set_title(title, loc="left", fontsize=7.5)
        style(ax, ygrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.04), fontsize=7)
    fig.subplots_adjust(hspace=0.55)
    save(fig, "gender.png")


def main():
    val_loss()
    finetune()
    sensitivity()
    frontier()
    cider_clip()
    gender()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
