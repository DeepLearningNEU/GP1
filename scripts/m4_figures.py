"""Milestone 4: curated caption gallery figures, model-overview diagram and docs/gallery.md.

Reads results/m4/gallery/gallery_spec.json (which images go where), the captions in results/m3/<tag>/captions.jsonl,
and the references in results/m4/test_references.jsonl.
Writes
  results/m4/gallery/images/<id>.jpg     test images, resized to 480 px (downloaded from COCO once if missing)
  results/m4/figures/gallery_*.png       gallery figures for the final report
  docs/gallery.md                        the gallery as a GitHub page (images and captions side by side)

  python scripts/m4_figures.py [--src DIR_WITH_VAL2017_JPGS]
"""
import argparse, csv, json, shutil, textwrap, urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
M3, M4, DOCS = ROOT / "results" / "m3", ROOT / "results" / "m4", ROOT / "docs"
GAL, FIG = M4 / "gallery", M4 / "figures"
IMG = GAL / "images"
TAGS = ["cross_full", "cross_lora", "cross_frozen", "prefix_full", "prefix_lora", "prefix_frozen"]
NAME = {"cross_full": "Cross-attn / full FT", "cross_lora": "Cross-attn / LoRA", "cross_frozen": "Cross-attn / frozen",
        "prefix_full": "Prefix / full FT", "prefix_lora": "Prefix / LoRA", "prefix_frozen": "Prefix / frozen"}
STRAT = {"greedy": "Greedy", "beam:3": "Beam 3", "beam:10": "Beam 10", "nucleus:0.9:1.0": "Nucleus p=0.9",
         "sample:1.0": "Sampling T=1.0", "sample:1.5": "Sampling T=1.5"}
INK, INK2, MUTED = "#191919", "#666666", "#9c9c9c"
BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1-2 (light mode)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def fetch(ids, src):
    IMG.mkdir(parents=True, exist_ok=True)
    for i in ids:
        out = IMG / f"{i}.jpg"
        if out.exists():
            continue
        tmp = IMG / f"{i}.orig.jpg"
        if src and (Path(src) / f"{i}.jpg").exists():
            shutil.copy(Path(src) / f"{i}.jpg", tmp)
        else:
            urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{i}.jpg", tmp)
        im = Image.open(tmp).convert("RGB")
        im.thumbnail((480, 480))
        im.save(out, quality=85)
        tmp.unlink()


def wrap(s, n):
    return "\n".join(textwrap.wrap(s, n))


def cell_grid(items, ncols, path, title, wrapw=29, fs=9.5):
    """items: (image id, [(text, weight, color), ...]). Image on top, captions underneath; row heights fit the text."""
    LH, GAP = fs * 1.32, 4.5            # points per text line, points between caption blocks
    wrapped = [[(wrap(t, wrapw - (4 if w == "bold" else 0)), w, c) for t, w, c in ls] for _, ls in items]
    need = [sum(LH * (t.count("\n") + 1) + GAP for t, _, _ in ls) / 72 + 0.08 for ls in wrapped]
    nrows = -(-len(items) // ncols)
    text_h = [max(need[r * ncols:(r + 1) * ncols]) for r in range(nrows)]
    img_h, head = 1.85, 0.05
    H = nrows * img_h + sum(text_h) + head
    fig = plt.figure(figsize=(2.55 * ncols, H))
    gs = fig.add_gridspec(nrows * 2, ncols, height_ratios=[x for r in range(nrows) for x in (img_h, text_h[r])],
                          hspace=0.03, wspace=0.08, top=1 - head / H, bottom=0, left=0, right=1)
    for k, ((i, _), ls) in enumerate(zip(items, wrapped)):
        r, c = divmod(k, ncols)
        ax = fig.add_subplot(gs[2 * r, c])
        im = Image.open(IMG / f"{i}.jpg")
        w, h = im.size
        s = min(w, h * 4 / 3)       # center-crop to 4:3 so the grid stays aligned
        ax.imshow(im.crop(((w - s) / 2, (h - s * 3 / 4) / 2, (w + s) / 2, (h + s * 3 / 4) / 2)))
        ax.axis("off")
        tx = fig.add_subplot(gs[2 * r + 1, c])
        tx.axis("off")
        off = 3.0
        for t, weight, color in ls:
            tx.annotate(t, xy=(0, 1), xycoords="axes fraction", xytext=(0, -off), textcoords="offset points",
                        va="top", ha="left", fontsize=fs, fontweight=weight, color=color)
            off += LH * (t.count("\n") + 1) + GAP
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table_rows(rows, path, title, fs=10, wrapw=60):
    """rows: (image id, [(label, caption), ...]). Image left, labelled captions right; heights fit the wrapped text."""
    LH, GAP, LAB = fs * 1.3, 3.0, 1.85          # points per line, points between captions, label column (inches)
    W_IMG, W_TXT = 2.2, 6.6
    blocks = [[(lab, wrap(cap, wrapw)) for lab, cap in caps] for _, caps in rows]
    need = [max(1.75, (sum(LH * (t.count("\n") + 1) + GAP for _, t in b) + 8) / 72) for b in blocks]
    head = 0.05
    H = sum(need) + head + 0.12 * len(rows)
    fig = plt.figure(figsize=(W_IMG + W_TXT, H))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[W_IMG, W_TXT], height_ratios=need, hspace=0.12, wspace=0.03,
                          top=1 - head / H, bottom=0, left=0, right=1)
    for k, ((i, _), b) in enumerate(zip(rows, blocks)):
        ax = fig.add_subplot(gs[k, 0])
        ax.imshow(Image.open(IMG / f"{i}.jpg"))
        ax.axis("off")
        tx = fig.add_subplot(gs[k, 1])
        tx.axis("off")
        off = 4.0
        for lab, t in b:
            tx.annotate(lab, xy=(0, 1), xycoords="axes fraction", xytext=(8, -off), textcoords="offset points",
                        va="top", fontsize=fs, fontweight="bold", color=INK2)
            tx.annotate(t, xy=(0, 1), xycoords="axes fraction", xytext=(8 + LAB * 72, -off), textcoords="offset points",
                        va="top", fontsize=fs, color=INK)
            off += LH * (t.count("\n") + 1) + GAP
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture_figure(path):
    """Model overview sized for one IEEE column (3.5 in)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, lines, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25", fc=fill, ec="#333333", lw=0.8))
        for k, (t, bold) in enumerate(lines):
            ax.text(x + w / 2, y + h / 2 + (len(lines) - 1) * 0.42 - k * 0.84, t, ha="center", va="center", fontsize=7.2,
                    fontweight="bold" if bold else "normal", family="Times New Roman")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))

    box(3.4, 8.7, 3.2, 1.1, [("Image (224 \u00d7 224)", False)])
    box(2.6, 6.3, 4.8, 1.8, [("CLIP ViT-L/14 vision encoder", True), ("frozen; features cached", False)], "#eef2f7")
    box(0.1, 3.3, 4.6, 2.2, [("(a) Prefix conditioning", True), ("[CLS] 768-d \u2192 2-layer MLP", False), ("\u2192 10 prefix vectors", False)])
    box(5.3, 3.3, 4.6, 2.2, [("(b) Cross-attention", True), ("257 patch tokens \u2192 Linear", False), ("+ cross-attention in 12 blocks", False)])
    box(2.6, 0.9, 4.8, 1.8, [("GPT-2 small (124M)", True), ("full FT / LoRA / frozen", False)], "#fdf0e6")
    arrow(5, 8.7, 5, 8.1)
    arrow(3.6, 6.3, 2.4, 5.5)
    arrow(6.4, 6.3, 7.6, 5.5)
    arrow(2.4, 3.3, 3.8, 2.7)
    arrow(7.6, 3.3, 6.2, 2.7)
    ax.text(5, 0.15, "caption tokens", ha="center", va="center", fontsize=7.2, family="Times New Roman", style="italic")
    arrow(5, 0.9, 5, 0.45)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.02)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", help="folder with original val2017 jpgs (otherwise downloaded from images.cocodataset.org)")
    a = p.parse_args()
    S = json.load(open(GAL / "gallery_spec.json"))
    fail = {f["id"]: f for f in S["failure"]}
    ids = list(dict.fromkeys(S["success"] + S["random"] + list(fail) + S["models"] + S["decoding"]))
    fetch(ids, a.src)
    FIG.mkdir(parents=True, exist_ok=True)

    cap = {t: {(r["file_name"][-16:-4], r["strategy"]): r for r in map(json.loads, open(M3 / t / "captions.jsonl"))}
           for t in TAGS}
    refs = {r["file_name"][-16:-4]: r["references"] for r in map(json.loads, open(M4 / "test_references.jsonl"))}
    best = lambda i: cap[S["model"]][(i, S["strategy"])]

    def lines(i, tag=None):
        r = best(i)
        out = [(tag, "bold", INK)] if tag else []
        return out + [("Model: " + r["caption"], "bold" if not tag else "normal", INK),
                      ("Human: " + refs[i][0], "normal", INK2),
                      (f"CIDEr {r['cider']:.2f} · CLIPScore {r['clipscore']:.2f}", "normal", MUTED)]

    sub = "cross-attention, frozen GPT-2, beam 3"
    cell_grid([(i, lines(i)) for i in S["success"][:S["success_in_report"]]], 4, FIG / "gallery_success.png",
              f"Successful captions ({sub})")
    cell_grid([(i, lines(i)) for i in S["random"]], 4, FIG / "gallery_random.png",
              f"Random test images, not curated ({sub})")
    cell_grid([(i, lines(i, f["type"] + ": " + f["note"])) for i, f in fail.items()], 4, FIG / "gallery_failures.png",
              f"Typical failure modes ({sub})")
    table_rows([(i, [(NAME[t], cap[t][(i, "beam:3")]["caption"]) for t in TAGS] + [("Human", refs[i][0])])
                for i in S["models"][:S["models_in_report"]]], FIG / "gallery_models.png", "Same image, six models (beam 3)")
    dm = S["decoding_model"]
    table_rows([(i, [(STRAT[s], cap[dm][(i, s)]["caption"]) for s in S["decoding_strategies"]] + [("Human", refs[i][0])])
                for i in S["decoding"][:S["decoding_in_report"]]], FIG / "gallery_decoding.png",
               "Same image, six decoding settings (cross-attention, full fine-tuning)")
    architecture_figure(FIG / "architecture.png")

    # GitHub page
    rel = lambda i: f"../results/m4/gallery/images/{i}.jpg"
    md = ["# Caption gallery", "",
          "Held-out COCO val2017 test images (never seen in training or checkpoint selection). Unless noted, captions come "
          f"from the best model ({sub}). *Human* is the first of the five COCO reference captions.", ""]

    def block(head, ids, note=None, ncol=3):
        md.extend([f"## {head}", ""])
        for k in range(0, len(ids), ncol):
            chunk = ids[k:k + ncol]
            md.append("| " + " | ".join(f'<img src="{rel(i)}" width="260">' for i in chunk) + " |")
            md.append("|" + "---|" * len(chunk))
            md.append("| " + " | ".join(
                (f"**{fail[i]['type']}** ({fail[i]['note']})<br>" if note else "") +
                f"**Model:** {best(i)['caption']}<br>*Human:* {refs[i][0]}<br>"
                f"<sub>CIDEr {best(i)['cider']:.2f} · CLIPScore {best(i)['clipscore']:.2f}</sub>" for i in chunk) + " |")
            md.append("")

    block("Successes", S["success"])
    block("Random sample (not curated)", S["random"])
    block("Failure modes", list(fail), note=True)
    for head, rowsrc, labels in [("Six models on the same image (beam 3)", S["models"], None),
                                 ("Decoding settings on the same image (cross-attention, full fine-tuning)", S["decoding"], 1)]:
        md.extend([f"## {head}", ""])
        for i in rowsrc:
            if labels:
                pairs = [(STRAT[s], cap[dm][(i, s)]["caption"]) for s in S["decoding_strategies"]]
            else:
                pairs = [(NAME[t], cap[t][(i, "beam:3")]["caption"]) for t in TAGS]
            pairs.append(("*Human*", refs[i][0]))
            md.append(f'<img src="{rel(i)}" width="300">')
            md.append("")
            md.append("| Setting | Caption |")
            md.append("|---|---|")
            md.extend(f"| {k} | {v} |" for k, v in pairs)
            md.append("")
    (DOCS / "gallery.md").write_text("\n".join(md) + "\n")
    print("wrote figures to", FIG, "and docs/gallery.md")


if __name__ == "__main__":
    main()
