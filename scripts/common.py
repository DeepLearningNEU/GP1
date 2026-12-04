"""Helpers shared by several scripts: paths, model names, device, COCO captions, CSV / JSONL files, HTML -> PDF.

Only the standard library is imported at module level, so the report scripts can use this without torch.
"""
import base64, csv, json, subprocess, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIP_NAME = "openai/clip-vit-large-patch14"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
TAGS = ["cross_full", "cross_lora", "cross_frozen", "prefix_full", "prefix_lora", "prefix_frozen"]   # the six M3 models
INJ_LABEL = {"prefix": "Prefix conditioning", "cross": "Cross-attention"}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_captions(raw_dir, split):
    """Return {image_file_name: [all COCO captions]} for train / val, downloading the annotation zip once."""
    ann_zip = raw_dir / "annotations_trainval2017.zip"
    if not ann_zip.exists():
        import requests
        ann_zip.write_bytes(requests.get(ANN_URL, timeout=600).content)
    with zipfile.ZipFile(ann_zip) as z:
        ann = json.load(z.open(f"annotations/captions_{split}2017.json"))
    names = {im["id"]: im["file_name"] for im in ann["images"]}
    caps = {}
    for a in ann["annotations"]:
        caps.setdefault(names[a["image_id"]], []).append(" ".join(a["caption"].split()))
    return caps


def read_csv(path, missing_ok=False):
    path = Path(path)
    if missing_ok and not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, ndigits=None):
    """Write a list of dicts; floats are rounded to `ndigits` if given."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if ndigits is not None:
        rows = [{k: (round(v, ndigits) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def img_tag(path, width):
    """<img> with the file embedded as base64, so the HTML report is a single file."""
    path = Path(path)
    ext = path.suffix.lstrip(".").replace("jpg", "jpeg")
    return f'<img src="data:image/{ext};base64,{base64.b64encode(path.read_bytes()).decode()}" style="width:{width}">'


def html_to_pdf(html_path, pdf_path):
    """Print an HTML file to PDF with headless Chrome (macOS path)."""
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
                    Path(html_path).as_uri()], check=True, capture_output=True)
