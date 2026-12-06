# GP1 — From Words to Worlds: Image Captioning with a Frozen CLIP Encoder and a GPT-2 Decoder

IE 7615 Deep Learning for AI — Generative Project. Team: Zhiming Hu, Wan Luo.

A frozen **CLIP ViT-L/14** vision Transformer reads the image and **GPT-2 small** writes the caption. We compare two ways of
injecting the image into GPT-2 (a learned **prefix**, or new **cross-attention** layers over the 257 CLIP patch tokens) and three
ways of adapting GPT-2 (**full fine-tuning**, **LoRA**, **frozen**), study decoding strategies, curate a caption gallery, and analyse
gender bias and harmful content in the generated captions. Trained on 5,000 COCO images, tested on 1,000 held-out images.

**Final report (IEEE format):** [`docs/final_report.pdf`](docs/final_report.pdf) ([`.docx`](docs/final_report.docx)) · **Caption gallery:** [`docs/gallery.md`](docs/gallery.md)

The project began as text-to-image generation with Stable Diffusion v1.5 (Milestone 1, kept in `results/m1_test/` and Appendix A
of the report). From Milestone 2 on, the milestones asked for a CLIP encoder with a GPT-2 decoder, so the project moved to captioning
with the same data and CLIP model.

## Results

Test set: 1,000 COCO val2017 images never used for training or checkpoint selection; beam search, width 3.

| Injection | GPT-2 | Trainable params | BLEU-4 | METEOR | ROUGE-L | CIDEr | CLIPScore |
|---|---|---:|---:|---:|---:|---:|---:|
| Cross-attention | full fine-tuning | 153.6M | **0.334** | 0.267 | **0.557** | 1.075 | 0.601 |
| Cross-attention | LoRA | 29.6M | 0.313 | 0.268 | 0.547 | 1.073 | 0.606 |
| Cross-attention | **frozen** | 29.2M | 0.331 | **0.268** | 0.556 | **1.103** | 0.604 |
| Prefix | full fine-tuning | 156.9M | 0.302 | 0.255 | 0.531 | 0.992 | 0.604 |
| Prefix | LoRA | 32.9M | 0.298 | 0.251 | 0.533 | 1.001 | **0.607** |
| Prefix | frozen | 32.5M | 0.272 | 0.239 | 0.527 | 0.925 | 0.594 |

- **Cross-attention beats prefix conditioning** for every adaptation strategy; with it, a **frozen GPT-2 is the best model**.
- **Beam width 3–5** is the best decoding choice; higher temperatures trade accuracy and image alignment for diversity.
- **Ethics:** models rarely swap a gender the annotators agree on (1–4 of 362 images), but when the references are gender-neutral
  and a model adds a gender it picks "man" 52 times and "woman" 11 times. Deterministic decoding produced no violent or sexual
  words unsupported by the references; sampling at T = 1.5 produced 29 in 2,000 captions.

<table>
<tr>
<td><img src="results/m4/gallery/images/000000007088.jpg" width="230"></td>
<td><img src="results/m4/gallery/images/000000017029.jpg" width="230"></td>
<td><img src="results/m4/gallery/images/000000086483.jpg" width="230"></td>
</tr>
<tr>
<td>A little girl holding an umbrella in the rain.</td>
<td>A dog jumping in the air to catch a Frisbee.</td>
<td><i>Failure:</i> A sign on the side of a road that says "No Smoking" on it.</td>
</tr>
</table>

More in the [gallery](docs/gallery.md): successes, an uncurated random sample, failure modes, six models side by side, and decoding settings side by side.

## Repository layout

| Path | Purpose |
|---|---|
| `scripts/common.py` | Shared helpers: paths, model names and order, device, COCO caption loading, CSV/JSONL I/O, HTML → PDF |
| `scripts/evaluation.py` | Shared caption generation and metric helpers for `eval_decoding.py` and `eval_m3.py` |
| `scripts/prepare_coco.py` | Builds the datasets: 5,000 COCO train2017 images + all 5,000 val2017 images |
| `scripts/dataset.py` | M1: PyTorch `Dataset` (512×512 image in [-1, 1] + CLIP token ids) for Stable Diffusion |
| `scripts/generate.py` | M1: prompt → image with Stable Diffusion v1.5 |
| `notebooks/01_image_embedding.ipynb` | M1: image → CLIP embedding, GPT-2 caption tokenization, 5 image:caption test runs |
| `scripts/extract_clip_features.py` | Frozen CLIP ViT-L/14 features ([CLS] embedding + 257 patch tokens) and all COCO captions |
| `scripts/caption_model.py` | CLIP → GPT-2 captioner: prefix or cross-attention injection; full / LoRA / frozen GPT-2 |
| `scripts/train_caption.py` | Training with held-out test split, early stopping, step/epoch logs, captions during training |
| `scripts/decoding.py` | Greedy, beam search, temperature and nucleus sampling |
| `scripts/eval_decoding.py`, `scripts/m2_figures.py`, `scripts/m2_report.py` | M2: decoding comparison, figures, report |
| `scripts/caption_demo.py` | Live demo: caption raw image files with a trained checkpoint (CLIP runs on the fly) |
| `scripts/eval_m3.py` | M3: BLEU-1..4, METEOR, ROUGE-L, CIDEr, CLIPScore and diversity for any decoding setting |
| `notebooks/03_evaluation.ipynb`, `scripts/m3_report.py` | M3: all evaluation tables and plots; report |
| `scripts/m4_bias.py` | M4: gender analysis and unsupported sensitive words in captions; writes the test references |
| `scripts/m4_figures.py` | M4: curated gallery figures, architecture diagram, `docs/gallery.md` |
| `scripts/m4_paper_figures.py` | M4: column-width plots for the IEEE report (loss curves, metrics, decoding, gender) |
| `scripts/final_report.py` | M4: builds the IEEE-format `docs/final_report.docx` / `.pdf` from the result files, using `docs/proposal_ieee.docx` as the template |
| `slurm/` | Job scripts for the NEU Explorer cluster |
| `results/m1_*`, `results/m2_caption/` | M1 and M2 outputs |
| `results/m3/` | Per model `<injection>_<finetune>/`: `metrics.csv`, `captions.jsonl` (every caption with its CIDEr and CLIPScore), logs; `tables/`, `figures/` |
| `results/m4/` | `test_references.jsonl`, `bias/` (gender and sensitive-word tables), `gallery/` (spec + images), `figures/` |
| `docs/` | Proposal, milestone reports, **final report**, **gallery** |

## Data

COCO 2017 Captions (downloaded by `prepare_coco.py`, not stored in git):

- **Training:** 5,000 random train2017 images (seed 42) with all of their captions (25,007 pairs).
- **Model selection:** val2017 images 1,001–5,000 (validation loss for early stopping).
- **Test:** the first 1,000 val2017 images with their 5 reference captions (`results/m4/test_references.jsonl`).
- Images are center-cropped to 224×224 for CLIP; captions use GPT-2's byte-level BPE, framed as `<|endoftext|> caption <|endoftext|>`.

## Reproducing

On the NEU Explorer HPC cluster (paths in `slurm/env.sh`):

```bash
git clone git@github.com:DeepLearningNEU/GP1.git && cd GP1
sbatch slurm/setup_env.sbatch      # conda env at ~/gp1_env (Python 3.11, CUDA 12.1 PyTorch)
sbatch slurm/prepare_data.sbatch   # COCO -> /scratch/$USER/gp1/data
sbatch slurm/m1_gpu.sbatch         # M1: embedding notebook + Stable Diffusion samples
sbatch slurm/m2_gpu.sbatch         # M2: CLIP features, both captioners, decoding study (~1.5 h on a P100)
sbatch slurm/m3_gpu.sbatch prefix  # M3: full / LoRA / frozen GPT-2 + evaluation (also run with: cross)
sbatch slurm/m3_notebook.sbatch    # M3: evaluation notebook -> results/m3/tables, results/m3/figures
```

The final analysis and report run on a laptop from the committed results (needs `numpy matplotlib pillow python-docx`; the PDF
is exported with Microsoft Word on macOS, or use `--no-pdf` and export the .docx yourself):

```bash
python scripts/m4_bias.py          # gender + sensitive-word analysis -> results/m4/bias
                                   # (first run only: --coco_captions annotations/captions_val2017.json)
python scripts/m4_figures.py       # gallery figures (downloads the gallery images from COCO if missing)
python scripts/m4_paper_figures.py # report plots -> results/m4/figures/paper
python scripts/final_report.py     # docs/final_report.docx + .pdf (IEEE two-column)
```

## Milestones

- [x] M1 — Setup and data: environment, 5,000 COCO pairs, image → embedding notebook with GPT-2 tokenization, 5 test runs, proposal
- [x] M2 — CLIP image encoder + GPT-2 decoder (prefix conditioning and cross-attention), baseline captions, decoding strategies
- [x] M3 — Evaluation on 1,000 held-out images: BLEU / METEOR / ROUGE-L / CIDEr / CLIPScore; beam width, temperature, injection method; full vs. LoRA vs. frozen GPT-2
- [x] M4 — Final report with ethical reflection, curated caption gallery, complete code and results
