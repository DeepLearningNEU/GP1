"""Caption generation and metrics shared by eval_decoding.py (Milestone 2) and eval_m3.py (Milestone 3)."""
import re, time
from collections import Counter

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from common import CLIP_NAME
from decoding import decode


def parse(spec):
    """Decoding spec -> (strategy, kwargs, family, value), e.g. 'beam:5' -> ('beam', {'beam': 5}, 'beam width', 5) etc."""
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


def norm(s):
    """Lower-case, drop punctuation: the text form all metrics are computed on."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def distinct(caps, n):
    grams = [tuple(w[i:i + n]) for w in (c.split() for c in caps) for i in range(len(w) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def text_stats(nc):
    """Length and diversity of normalized captions."""
    return {"avg_words": float(np.mean([len(c.split()) for c in nc])),
            "distinct-1": distinct(nc, 1), "distinct-2": distinct(nc, 2),
            "unique_captions": len(set(nc)) / len(nc),
            "repeated_bigram": float(np.mean([max(Counter(zip(w, w[1:])).values(), default=0) > 1
                                              for w in (c.split() for c in nc)]))}


def load_clip(dev):
    return CLIPModel.from_pretrained(CLIP_NAME).to(dev).eval(), CLIPProcessor.from_pretrained(CLIP_NAME)


@torch.no_grad()
def clip_cos(clip, proc, img_emb, caps, dev):
    """Cosine similarity between each image embedding and its caption. CLIPScore = 2.5 * max(cos, 0) (Hessel et al. 2021)."""
    t = []
    for i in range(0, len(caps), 64):
        x = proc(text=caps[i:i + 64], return_tensors="pt", padding=True, truncation=True).to(dev)
        t.append(clip.get_text_features(**x).float().cpu())
    t = torch.nn.functional.normalize(torch.cat(t), dim=-1)
    return (torch.nn.functional.normalize(img_emb, dim=-1) * t).sum(-1)


def clipscore(cos):
    return 2.5 * cos.clamp(min=0)


def generate(model, ds, idx, tok, strategy, kw, dev, bs=50, seed=0):
    """Caption the images ds.rows[idx] in batches. Returns (captions, seconds per image)."""
    g = torch.Generator().manual_seed(seed)
    extra = {"generator": g} if strategy == "nucleus" else {}
    caps, t0 = [], time.time()
    for s in range(0, len(idx), bs):
        cond = ds.cond(model, idx[s:s + bs], dev)
        caps += [tok.decode(c).strip() for c in decode(model, cond, strategy, **kw, **extra)]
    return caps, (time.time() - t0) / len(idx)
