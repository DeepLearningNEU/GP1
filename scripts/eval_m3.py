"""Milestone 3 evaluation: caption metrics for trained captioners under different decoding settings.

Decoding specs (--strategies):
  greedy            argmax decoding
  beam:K            beam search with K beams (length-normalized)
  sample:T          pure sampling from softmax(logits / T)            (top_p = 1)
  nucleus:P:T       nucleus (top-p) sampling with temperature T

Metrics on the held-out test images (first --n_images val2017 images, never used for checkpoint selection):
  BLEU-1..4, METEOR, ROUGE-L, CIDEr (pycocoevalcap; captions lower-cased, punctuation removed)
  CLIPScore = 2.5 * max(cos(CLIP image, CLIP caption), 0)  -- reference-free image-caption alignment
  avg words, distinct-1/2, unique-caption share, repeated-bigram share, seconds per image

Example:
  python scripts/eval_m3.py --data $GP1_DATA --tags prefix_full --strategies greedy beam:3 sample:0.7
Writes results/m3/<tag>/metrics.csv (one row per strategy) and results/m3/<tag>/captions.jsonl
(every caption with its per-image CIDEr and CLIPScore).
"""
import argparse
from pathlib import Path

import torch
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from transformers import GPT2TokenizerFast

from caption_model import GPT2_NAME, load_captioner
from common import ROOT, device, write_csv, write_jsonl
from evaluation import clip_cos, clipscore, generate, load_clip, norm, text_stats
from train_caption import CaptionPairs


def parse(spec):
    """'beam:5' -> ('beam', {'beam': 5}, 'beam width', 5) etc."""
    kind, *v = spec.split(":")
    if kind == "greedy":
        return "greedy", {}, "greedy", None
    if kind == "beam":
        return "beam", {"beam": int(v[0])}, "beam width", int(v[0])
    if kind == "sample":
        return "nucleus", {"top_p": 1.0, "temperature": float(v[0])}, "temperature", float(v[0])
    if kind == "nucleus":
        return "nucleus", {"top_p": float(v[0]), "temperature": float(v[1])}, "top-p", float(v[0])
    raise ValueError(spec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--results", default="m3")
    p.add_argument("--ckpt_dir", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--strategies", nargs="+", default=["greedy", "beam:3"])
    p.add_argument("--n_images", type=int, default=1000)
    p.add_argument("--bs", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    dev = device()
    tok = GPT2TokenizerFast.from_pretrained(GPT2_NAME)
    clip, proc = load_clip(dev)
    scorers = {"bleu": Bleu(4), "meteor": Meteor(), "rouge": Rouge(), "cider": Cider()}
    va = {}

    for tag in a.tags:
        model, cfg = load_captioner(a.ckpt_dir / f"{a.results}_{tag}.pt", dev)
        inj = cfg["injection"]
        if inj not in va:
            va[inj] = CaptionPairs(a.data / "val", inj)
        ds = va[inj]
        idx = list(range(min(a.n_images, len(ds.rows))))
        refs = {i: [norm(c) for c in ds.rows[i]["captions"]] for i in idx}
        raw_cls = torch.load(a.data / "val" / "clip_cls.pt")["emb"][idx]
        out = ROOT / "results" / a.results / tag
        out.mkdir(parents=True, exist_ok=True)
        rows, cap_rows = [], []
        for spec in a.strategies:
            strategy, kw, family, value = parse(spec)
            caps, sec = generate(model, ds, idx, tok, strategy, kw, dev, a.bs, a.seed)
            nc = [norm(c) or "empty" for c in caps]
            hyp = {i: [c] for i, c in zip(idx, nc)}
            bleu, _ = scorers["bleu"].compute_score(refs, hyp, verbose=0)
            meteor, _ = scorers["meteor"].compute_score(refs, hyp)
            rouge, _ = scorers["rouge"].compute_score(refs, hyp)
            cider, cider_each = scorers["cider"].compute_score(refs, hyp)
            cos = clip_cos(clip, proc, raw_cls, caps, dev)
            row = {"tag": tag, "injection": inj, "finetune": cfg.get("finetune", "full"), "strategy": spec,
                   "family": family, "value": value, "BLEU-1": bleu[0], "BLEU-2": bleu[1], "BLEU-3": bleu[2],
                   "BLEU-4": bleu[3], "METEOR": meteor, "ROUGE-L": rouge, "CIDEr": cider,
                   "CLIPScore": clipscore(cos).mean().item(), **text_stats(nc),
                   "sec_per_image": sec, "n_images": len(idx), "epoch": cfg.get("epoch")}
            rows.append(row)
            cap_rows += [{"strategy": spec, "file_name": ds.rows[i]["file_name"], "caption": c,
                          "cider": round(float(ce), 4), "clipscore": round(2.5 * max(float(co), 0), 4)}
                         for i, c, ce, co in zip(idx, caps, cider_each, cos.tolist())]
            print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                        if k in ("strategy", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CLIPScore", "distinct-2", "sec_per_image")}, flush=True)
        write_csv(out / "metrics.csv", rows, ndigits=4)
        write_jsonl(out / "captions.jsonl", cap_rows)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
