"""Compare decoding strategies (greedy / beam search / nucleus sampling) for a trained captioner.

Example:
  python scripts/eval_decoding.py --data ./data --injection prefix
Writes to results/m2_caption/<injection>/:
  decoding_comparison.csv   BLEU-1/4, CIDEr, CLIPScore, length, diversity, speed per strategy
  decoding_captions.jsonl   every generated caption
"""
import argparse
from pathlib import Path

import torch
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from transformers import GPT2TokenizerFast

from caption_model import GPT2_NAME, load_captioner
from common import ROOT, device, read_jsonl, write_csv, write_jsonl
from evaluation import clip_cos, clipscore, generate, load_clip, norm, text_stats
from train_caption import CaptionPairs

STRATEGIES = {
    "greedy": ("greedy", {}),
    "beam-3": ("beam", {"beam": 3}),
    "beam-5": ("beam", {"beam": 5}),
    "nucleus p=0.5": ("nucleus", {"top_p": 0.5}),
    "nucleus p=0.9": ("nucleus", {"top_p": 0.9}),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--injection", choices=["prefix", "cross"], default="prefix")
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--bs", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    dev = device()
    out = ROOT / "results" / "m2_caption" / a.injection
    model, _ = load_captioner(ROOT / "checkpoints" / f"m2_{a.injection}.pt", dev)
    tok = GPT2TokenizerFast.from_pretrained(GPT2_NAME)
    va = CaptionPairs(a.data / "val", a.injection)
    idx = list(range(min(a.n_images, len(va.rows))))           # metrics are computed on these images
    # also caption the fixed sample images logged during training (for the galleries), metrics exclude them
    pos = {r["file_name"]: i for i, r in enumerate(va.rows)}
    sp = out / "samples_by_stage.jsonl"
    extra_idx = [] if not sp.exists() else [i for i in dict.fromkeys(pos[r["file_name"]] for r in read_jsonl(sp)) if i not in set(idx)]
    gen_idx = idx + extra_idx
    refs = {i: [norm(c) for c in va.rows[i]["captions"]] for i in idx}
    raw_cls = torch.load(a.data / "val" / "clip_cls.pt")["emb"]
    clip, proc = load_clip(dev)

    rows, all_caps = [], []
    for name, (strategy, kw) in STRATEGIES.items():
        all_gen, sec = generate(model, va, gen_idx, tok, strategy, kw, dev, a.bs, a.seed)
        caps = all_gen[:len(idx)]
        hyp = {i: [norm(c) or "empty"] for i, c in zip(idx, caps)}
        bleu, _ = Bleu(4).compute_score(refs, hyp, verbose=0)
        cider, _ = Cider().compute_score(refs, hyp)
        stats = text_stats([norm(c) for c in caps])
        stats["repeated_bigram_rate"] = stats.pop("repeated_bigram")
        row = {"strategy": name, "BLEU-1": bleu[0], "BLEU-4": bleu[3], "CIDEr": cider,
               "CLIPScore": clipscore(clip_cos(clip, proc, raw_cls[idx], caps, dev)).mean().item(),
               **stats, "sec_per_image": sec}
        rows.append(row)
        all_caps += [{"strategy": name, "file_name": va.rows[i]["file_name"], "caption": c, "in_metrics": i in set(idx)}
                     for i, c in zip(gen_idx, all_gen)]
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    write_csv(out / "decoding_comparison.csv", rows, ndigits=4)
    write_jsonl(out / "decoding_captions.jsonl", all_caps)
    print("wrote", out / "decoding_comparison.csv")


if __name__ == "__main__":
    main()
