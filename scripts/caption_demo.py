"""Live demo: caption raw image files with a trained checkpoint.

Runs the whole inference pipeline on JPEGs: frozen CLIP ViT-L/14 -> image features -> ClipCaptioner (GPT-2) -> caption.
The features are computed exactly as in extract_clip_features.py, so the model sees the same input as in training.

  python scripts/caption_demo.py --ckpt $SCRATCH_DIR/checkpoints/m3_cross_frozen.pt
  python scripts/caption_demo.py --ckpt ... --images my_photo.jpg --strategies greedy beam:3 nucleus:0.9:1.0

Without --images it captions three held-out test images from results/m4/gallery/images.
"""
import argparse, time
from pathlib import Path

import torch
from PIL import Image
from transformers import GPT2TokenizerFast
from transformers.utils import logging as hf_logging

from caption_model import GPT2_NAME, load_captioner
from common import ROOT, device
from decoding import decode
from evaluation import load_clip, parse

GALLERY = ROOT / "results" / "m4" / "gallery" / "images"
DEFAULT_IMAGES = [GALLERY / n for n in ["000000007088.jpg", "000000017029.jpg", "000000086483.jpg"]]
NAMES = {"prefix": "prefix conditioning", "cross": "cross-attention", "full": "fully fine-tuned", "lora": "LoRA",
         "frozen": "frozen"}


@torch.no_grad()
def image_condition(model, clip, proc, images, dev):
    """Raw images -> what GPT-2 is conditioned on (same features as extract_clip_features.py + CaptionPairs)."""
    px = proc(images=images, return_tensors="pt")["pixel_values"].to(dev)
    out = clip.vision_model(pixel_values=px)
    if model.injection == "prefix":
        emb = clip.visual_projection(out.pooler_output).float()             # projected [CLS] embedding (768)
        return model.condition(clip_emb=torch.nn.functional.normalize(emb, dim=-1))
    return model.condition(patches=out.last_hidden_state.half().float())    # 257 patch tokens, stored as fp16 in training


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True, help="checkpoint saved by train_caption.py")
    p.add_argument("--images", type=Path, nargs="+", default=DEFAULT_IMAGES)
    p.add_argument("--strategies", nargs="+", default=["greedy", "beam:3"], help="same specs as eval_m3.py")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    hf_logging.set_verbosity_error()   # hide "newly initialized cross-attention" warnings: the checkpoint fills those weights
    dev = device()
    t0 = time.time()
    model, cfg = load_captioner(a.ckpt, dev)
    clip, proc = load_clip(dev)
    tok = GPT2TokenizerFast.from_pretrained(GPT2_NAME)
    ft = cfg.get("finetune", "full")
    print(f"model : {NAMES[cfg['injection']]}, GPT-2 {NAMES[ft]} | epoch {cfg.get('epoch', '?')}, "
          f"val loss {cfg.get('val_loss', float('nan')):.3f} | device {dev} | loaded in {time.time() - t0:.1f}s\n")

    images = [Image.open(f).convert("RGB") for f in a.images]
    cond = image_condition(model, clip, proc, images, dev)
    caps, secs = {}, {}
    for spec in a.strategies:
        strategy, kw, _, _ = parse(spec)
        extra = {"generator": torch.Generator().manual_seed(a.seed)} if strategy == "nucleus" else {}
        t = time.time()
        caps[spec] = [tok.decode(c).strip() for c in decode(model, cond, strategy, **kw, **extra)]
        secs[spec] = (time.time() - t) / len(images)

    w = max(map(len, a.strategies))
    for i, f in enumerate(a.images):
        print(f"[{i + 1}] {f.name}")
        for spec in a.strategies:
            print(f"    {spec:<{w}} : {' '.join(caps[spec][i].split())}")
        print()
    print("seconds per image: " + ", ".join(f"{s} {secs[s]:.3f}" for s in a.strategies))


if __name__ == "__main__":
    main()
