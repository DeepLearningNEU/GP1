"""Build the final report in the IEEE conference format of docs/proposal_ieee.docx -> docs/final_report.docx (+ .pdf).

The proposal is used as the template: its styles, page setup (Letter, two columns) and the formatting of the title block,
headings, captions, tables and references are copied; its body is replaced. Wide figures and tables span both columns
(floating full-width figures anchored to the top of the page). Every number is read from the result files:
results/m3/tables (notebooks/03_evaluation.ipynb), results/m3/*/config.json, results/m4/bias (scripts/m4_bias.py) and
the figures in results/m4/figures (scripts/m4_figures.py, scripts/m4_paper_figures.py). The PDF is exported with Microsoft Word
(macOS, via AppleScript).

  python scripts/final_report.py            # docx + pdf
  python scripts/final_report.py --no-pdf   # docx only
"""
import argparse, copy, csv, io, json, re, shutil, subprocess
from pathlib import Path

from PIL import Image

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES, DOCS = ROOT / "results", ROOT / "docs"
TEMPLATE = DOCS / "proposal_ieee.docx"
ORDER = ["cross_full", "cross_lora", "cross_frozen", "prefix_full", "prefix_lora", "prefix_frozen"]
NAME = {"cross_full": "Cross, full FT", "cross_lora": "Cross, LoRA", "cross_frozen": "Cross, frozen",
        "prefix_full": "Prefix, full FT", "prefix_lora": "Prefix, LoRA", "prefix_frozen": "Prefix, frozen"}
FONT = "Times New Roman"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

REFS = [
    ("lin2014", "T.-Y. Lin et al., “Microsoft COCO: Common objects in context,” in *Proc. ECCV*, 2014, pp. 740–755."),
    ("radford2021", "A. Radford et al., “Learning transferable visual models from natural language supervision,” in *Proc. ICML*, 2021."),
    ("radford2019", "A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, “Language models are unsupervised multitask learners,” OpenAI, Tech. Rep., 2019."),
    ("vaswani2017", "A. Vaswani et al., “Attention is all you need,” in *Proc. NeurIPS*, 2017."),
    ("dosovitskiy2021", "A. Dosovitskiy et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” in *Proc. ICLR*, 2021."),
    ("vinyals2015", "O. Vinyals, A. Toshev, S. Bengio, and D. Erhan, “Show and tell: A neural image caption generator,” in *Proc. CVPR*, 2015."),
    ("xu2015", "K. Xu et al., “Show, attend and tell: Neural image caption generation with visual attention,” in *Proc. ICML*, 2015."),
    ("anderson2018", "P. Anderson et al., “Bottom-up and top-down attention for image captioning and visual question answering,” in *Proc. CVPR*, 2018."),
    ("mokady2021", "R. Mokady, A. Hertz, and A. H. Bermano, “ClipCap: CLIP prefix for image captioning,” arXiv:2111.09734, 2021."),
    ("alayrac2022", "J.-B. Alayrac et al., “Flamingo: A visual language model for few-shot learning,” in *Proc. NeurIPS*, 2022."),
    ("li2022", "J. Li, D. Li, C. Xiong, and S. Hoi, “BLIP: Bootstrapping language-image pre-training for unified vision-language understanding and generation,” in *Proc. ICML*, 2022."),
    ("hu2022", "E. J. Hu et al., “LoRA: Low-rank adaptation of large language models,” in *Proc. ICLR*, 2022."),
    ("lili2021", "X. L. Li and P. Liang, “Prefix-tuning: Optimizing continuous prompts for generation,” in *Proc. ACL*, 2021."),
    ("holtzman2020", "A. Holtzman, J. Buys, L. Du, M. Forbes, and Y. Choi, “The curious case of neural text degeneration,” in *Proc. ICLR*, 2020."),
    ("papineni2002", "K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “BLEU: A method for automatic evaluation of machine translation,” in *Proc. ACL*, 2002."),
    ("banerjee2005", "S. Banerjee and A. Lavie, “METEOR: An automatic metric for MT evaluation with improved correlation with human judgments,” in *Proc. ACL Workshop on Intrinsic and Extrinsic Evaluation Measures*, 2005."),
    ("lin2004", "C.-Y. Lin, “ROUGE: A package for automatic evaluation of summaries,” in *Text Summarization Branches Out*, 2004."),
    ("vedantam2015", "R. Vedantam, C. L. Zitnick, and D. Parikh, “CIDEr: Consensus-based image description evaluation,” in *Proc. CVPR*, 2015."),
    ("hessel2021", "J. Hessel, A. Holtzman, M. Forbes, R. Le Bras, and Y. Choi, “CLIPScore: A reference-free evaluation metric for image captioning,” in *Proc. EMNLP*, 2021."),
    ("hendricks2018", "L. A. Hendricks, K. Burns, K. Saenko, T. Darrell, and A. Rohrbach, “Women also snowboard: Overcoming bias in captioning models,” in *Proc. ECCV*, 2018."),
    ("zhao2017", "J. Zhao, T. Wang, M. Yatskar, V. Ordonez, and K.-W. Chang, “Men also like shopping: Reducing gender bias amplification using corpus-level constraints,” in *Proc. EMNLP*, 2017."),
    ("rohrbach2018", "A. Rohrbach, L. A. Hendricks, K. Burns, T. Darrell, and K. Saenko, “Object hallucination in image captioning,” in *Proc. EMNLP*, 2018."),
    ("birhane2021", "A. Birhane, V. U. Prabhu, and E. Kahembwe, “Multimodal datasets: Misogyny, pornography, and malignant stereotypes,” arXiv:2110.01963, 2021."),
    ("gurari2020", "D. Gurari, Y. Zhao, M. Zhang, and N. Bhattacharya, “Captioning images taken by people who are blind,” in *Proc. ECCV*, 2020."),
    ("macleod2017", "H. MacLeod, C. L. Bennett, M. R. Morris, and E. Cutrell, “Understanding blind people’s experiences with computer-generated captions of social media images,” in *Proc. CHI*, 2017."),
    ("keyes2018", "O. Keyes, “The misgendering machines: Trans/HCI implications of automatic gender recognition,” *Proc. ACM Hum.-Comput. Interact.*, vol. 2, no. CSCW, 2018."),
    ("mitchell2019", "M. Mitchell et al., “Model cards for model reporting,” in *Proc. FAccT*, 2019."),
    ("strubell2019", "E. Strubell, A. Ganesh, and A. McCallum, “Energy and policy considerations for deep learning in NLP,” in *Proc. ACL*, 2019."),
    ("rombach2022", "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-resolution image synthesis with latent diffusion models,” in *Proc. CVPR*, 2022."),
]
IDX = {k: i + 1 for i, (k, _) in enumerate(REFS)}


def c(*keys):
    return ", ".join(f"[{IDX[k]}]" for k in keys)


def compact(path):
    """Large figures are re-encoded as JPEG (max 2400 px wide) so the docx and PDF stay small."""
    path = Path(path)
    if path.stat().st_size < 300_000:
        return str(path)
    im = Image.open(path).convert("RGB")
    if im.width > 2400:
        im = im.resize((2400, round(im.height * 2400 / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    buf.seek(0)
    return buf


def export_pdf(docx_path, pdf_path):
    """Export with Microsoft Word (macOS). Word is sandboxed, so the file goes through Word's own container folder."""
    box = Path.home() / "Library/Containers/com.microsoft.Word/Data/gp1_export"
    box.mkdir(parents=True, exist_ok=True)
    src, dst = box / docx_path.name, box / pdf_path.name
    shutil.copy(docx_path, src)
    dst.unlink(missing_ok=True)
    script = f'''tell application "Microsoft Word"
  open file name (POSIX file "{src}" as text)
  delay 3
  set d to active document
  save as d file name (POSIX file "{dst}" as text) file format format PDF
  close d saving no
end tell'''
    subprocess.run(["osascript", "-e", script], check=True, timeout=300)
    shutil.copy(dst, pdf_path)


# ---------------------------------------------------------------------------------------------- docx writing helpers
class Writer:
    def __init__(self):
        self.doc = Document(TEMPLATE)
        body = self.doc.element.body
        tsect = [el for el in body if el.tag == qn("w:p") and el.find(".//" + qn("w:sectPr")) is not None]
        self.sect1 = copy.deepcopy(tsect[0].find(".//" + qn("w:sectPr")))      # one column (title block)
        self.sect2 = copy.deepcopy(body.find(qn("w:sectPr")))                  # two columns, continuous
        self.title_table = copy.deepcopy([el for el in body if el.tag == qn("w:tbl")][0])
        for para in self.title_table.iter(qn("w:p")):                  # names and university only, no city line
            if "".join(t.text or "" for t in para.iter(qn("w:t"))).strip() == "Boston, MA, USA":
                para.getparent().remove(para)
        for tc in self.title_table.iter(qn("w:tc")):                   # gap between the author block and both text columns
            last = tc.findall(qn("w:p"))[-1]
            ppr = last.find(qn("w:pPr"))
            if ppr is None:
                ppr = OxmlElement("w:pPr")
                last.insert(0, ppr)
            for old in ppr.findall(qn("w:spacing")):
                ppr.remove(old)
            sp = OxmlElement("w:spacing")
            sp.set(qn("w:after"), "200")
            ps = ppr.find(qn("w:pStyle"))
            ppr.insert(0 if ps is None else 1, sp)
        for el in list(body):
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        self.body = body
        self.h1n = 0
        self.h2n = 0
        self.fign = 0
        self.tabn = 0

    # paragraphs -------------------------------------------------------------------------------------------------
    def _p(self):
        p = self.doc.add_paragraph()
        if getattr(self, "_new_page", False):                  # set by page_break(): this paragraph opens a new page
            p.paragraph_format.page_break_before = True
            self._new_page = False
        return p

    @staticmethod
    def _run(p, text, size, bold=False, italic=False, smallcaps=False, mono=False):
        r = p.add_run(text)
        face = "Courier New" if mono else FONT
        r.font.name = face
        fonts = r._element.get_or_add_rPr().find(qn("w:rFonts"))
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(a), face)
        r.font.size = Pt(size - (1 if mono else 0))
        r.bold, r.italic = bold or None, italic or None
        if smallcaps:
            r.font.small_caps = True
        return r

    def rich(self, p, text, size, bold=False, italic=False):
        """**bold**, *italic*, `code` markup."""
        for tok in re.split(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                self._run(p, tok[2:-2], size, bold=True, italic=italic)
            elif tok.startswith("*"):
                self._run(p, tok[1:-1], size, bold=bold, italic=not italic)
            elif tok.startswith("`"):
                self._run(p, tok[1:-1], size, bold=bold, mono=True)
            else:
                self._run(p, tok, size, bold=bold, italic=italic)

    @staticmethod
    def fmt(p, align="both", before=0, after=0, first=None, left=None, hanging=None, keep=False):
        """Spacing and indents in twentieths of a point (as in the template XML)."""
        pf = p.paragraph_format
        p.alignment = {"both": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                       "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
        pf.space_before, pf.space_after = Pt(before / 20), Pt(after / 20)
        pf.line_spacing = 1.0
        if first is not None:
            pf.first_line_indent = Pt(first / 20)
        if left is not None:
            pf.left_indent = Pt(left / 20)
        if hanging is not None:
            pf.first_line_indent = Pt(-hanging / 20)
        if keep:
            pf.keep_with_next = True

    def para(self, text, first=True, after=0, size=10):
        p = self._p()
        self.fmt(p, "both", after=after, first=202 if first else 0)
        self.rich(p, text, size)
        return p

    def runin(self, head, text):
        """Paragraph with an italic run-in head, IEEE style: *Head:* text."""
        return self.para(f"*{head}:* {text}")

    def item(self, label, text):
        """Enumerated item with a hanging indent."""
        p = self._p()
        self.fmt(p, "both", after=20, left=360, hanging=200)
        self.rich(p, f"{label} {text}", 10)
        return p

    def h1(self, text, numbered=True):
        if numbered:
            self.h1n += 1
            self.h2n = 0
        p = self._p()
        self.fmt(p, "center", before=160, after=80, keep=True)
        if numbered:
            self._run(p, f"{ROMAN[self.h1n - 1]}. ", 10)
        self._run(p, text, 10, smallcaps=True)

    def h2(self, text):
        self.h2n += 1
        p = self._p()
        self.fmt(p, "left", before=80, after=40, keep=True)
        self._run(p, f"{'ABCDEFGHIJ'[self.h2n - 1]}. {text}", 10, italic=True)

    # sections ---------------------------------------------------------------------------------------------------
    def _section_break(self, sect, after=0):
        p = self._p()
        self.fmt(p, "left", after=after)
        pr = p._p.get_or_add_pPr()
        pr.append(copy.deepcopy(sect))
        rpr = OxmlElement("w:rPr")
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "2")
        rpr.append(sz)
        pr.append(rpr)

    def end_title(self):
        self._section_break(self.sect1)

    def wide_begin(self):
        """End the current two-column section; what follows spans both columns."""
        self._section_break(self.sect2)

    def page_break(self):
        """The next paragraph starts a new page."""
        self._new_page = True

    def wide_end(self, start="continuous"):
        """Close the one-column region opened by wide_begin; `start` is how that region begins (continuous or nextPage)."""
        s = copy.deepcopy(self.sect1)
        t = OxmlElement("w:type")
        t.set(qn("w:val"), start)
        s.insert(0, t)
        self._section_break(s)

    # figures and tables -----------------------------------------------------------------------------------------
    def figure(self, paths, widths, caption):
        self.fign += 1
        p = self._p()
        self.fmt(p, "center", before=60, keep=True)
        for k, (path, w) in enumerate(zip(paths, widths)):
            if k:
                self._run(p, "  ", 8)
            p.add_run().add_picture(compact(path), width=Inches(w))
        cap = self._p()
        self.fmt(cap, "both", before=40, after=120)
        self._run(cap, f"Fig. {self.fign}.  ", 8)
        self.rich(cap, caption, 8)
        return self.fign

    def float_figure(self, paths, widths, caption):
        """Full-width figure in a floating table anchored to the top of its page; both text columns flow below it."""
        self.fign += 1
        t = self.doc.add_table(rows=1, cols=1)
        tblPr = t._tbl.tblPr
        pp = OxmlElement("w:tblpPr")
        for k, v in {"w:leftFromText": "0", "w:rightFromText": "0", "w:topFromText": "0", "w:bottomFromText": "240",
                     "w:vertAnchor": "margin", "w:horzAnchor": "margin", "w:tblpXSpec": "center", "w:tblpYSpec": "top"}.items():
            pp.set(qn(k), v)
        style = tblPr.find(qn("w:tblStyle"))
        tblPr.insert(0 if style is None else 1, pp)
        ov = OxmlElement("w:tblOverlap")
        ov.set(qn("w:val"), "never")
        pp.addnext(ov)
        for tag, attrs in (("w:tblW", {"w:type": "dxa", "w:w": "10440"}), ("w:tblLayout", {"w:type": "fixed"})):
            e = OxmlElement(tag)
            for k, v in attrs.items():
                e.set(qn(k), v)
            tblPr.append(e)
        bd = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "nil")
            bd.append(e)
        tblPr.append(bd)
        mar = OxmlElement("w:tblCellMar")
        for side in ("top", "left", "bottom", "right"):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:type"), "dxa")
            e.set(qn("w:w"), "0")
            mar.append(e)
        tblPr.append(mar)
        t._tbl.tblGrid.findall(qn("w:gridCol"))[0].set(qn("w:w"), "10440")
        cell = t.cell(0, 0)
        w = OxmlElement("w:tcW")
        w.set(qn("w:type"), "dxa")
        w.set(qn("w:w"), "10440")
        cell._tc.get_or_add_tcPr().append(w)
        p = cell.paragraphs[0]
        self.fmt(p, "center", keep=True)
        for k, (path, wd) in enumerate(zip(paths, widths)):
            if k:
                self._run(p, "    ", 8)
            p.add_run().add_picture(compact(path), width=Inches(wd))
        cap = cell.add_paragraph()
        self.fmt(cap, "both", before=60)
        self._run(cap, f"Fig.\u00a0{self.fign}.\u00a0\u00a0", 8)
        self.rich(cap, caption, 8)
        return self.fign

    def table(self, title, head, rows, widths, align=None, note=None):
        """IEEE table: TABLE N / small-caps title above; rules above and below the header and below the last row."""
        self.tabn += 1
        p = self._p()
        self.fmt(p, "center", before=120, keep=True)
        self._run(p, f"TABLE {ROMAN[self.tabn - 1]}", 8)
        p = self._p()
        self.fmt(p, "center", after=60, keep=True)
        self._run(p, title, 8, smallcaps=True)
        align = align or (["left"] + ["center"] * (len(head) - 1))
        t = self.doc.add_table(rows=len(rows) + 1, cols=len(head))
        tbl = t._tbl
        tblPr = tbl.tblPr
        for tag, attrs in (("w:jc", {"w:val": "center"}), ("w:tblW", {"w:type": "dxa", "w:w": str(sum(widths))}),
                           ("w:tblLayout", {"w:type": "fixed"})):
            e = OxmlElement(tag)
            for k, v in attrs.items():
                e.set(qn(k), v)
            tblPr.append(e)
        for gc, w in zip(tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(w))
        n = len(rows) + 1
        for i, row in enumerate([head] + rows):
            trPr = t.rows[i]._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trPr.append(OxmlElement("w:tblHeader"))
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                tcPr = cell._tc.get_or_add_tcPr()
                w = OxmlElement("w:tcW")
                w.set(qn("w:type"), "dxa")
                w.set(qn("w:w"), str(widths[j]))
                tcPr.append(w)
                bd = OxmlElement("w:tcBorders")
                for side in ("top", "left", "bottom", "right"):
                    e = OxmlElement(f"w:{side}")
                    rule = (side == "top" and i == 0) or (side == "bottom" and i in (0, n - 1))
                    e.set(qn("w:val"), "single" if rule else "nil")
                    if rule:
                        e.set(qn("w:sz"), "6" if (i == 0 and side == "top") or i == n - 1 else "4")
                        e.set(qn("w:color"), "000000")
                    bd.append(e)
                tcPr.append(bd)
                mar = OxmlElement("w:tcMar")
                for side, v in (("top", 20), ("left", 50), ("bottom", 20), ("right", 50)):
                    e = OxmlElement(f"w:{side}")
                    e.set(qn("w:type"), "dxa")
                    e.set(qn("w:w"), str(v))
                    mar.append(e)
                tcPr.append(mar)
                va = OxmlElement("w:vAlign")
                va.set(qn("w:val"), "center")
                tcPr.append(va)
                cp = cell.paragraphs[0]
                self.fmt(cp, align[j], keep=i < n - 1)            # keep the whole table in one column
                self.rich(cp, str(val), 8, bold=(i == 0))
        p = self._p()
        if note:
            self.fmt(p, "both", before=30, after=100)
            self.rich(p, note, 7.5)
        else:
            self.fmt(p, "left", after=60)
        return self.tabn

    def references(self):
        self.h1("References", numbered=False)
        for i, (_, text) in enumerate(REFS, 1):
            p = self._p()
            self.fmt(p, "both", after=20, left=360, hanging=360)
            p.paragraph_format.tab_stops.add_tab_stop(Pt(18))
            self.rich(p, f"[{i}]\t{text}", 8)

    def save(self, path):
        self.doc.save(path)


# ---------------------------------------------------------------------------------------------------- the report
def rows_of(path):
    return list(csv.DictReader(open(path)))


def f3(v):
    return f"{float(v):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()

    m3, m4 = RES / "m3", RES / "m4"
    F3, F4 = m3 / "figures", m4 / "figures"
    cfg = {t: json.load(open(m3 / t / "config.json")) for t in ORDER}
    c0 = cfg["prefix_full"]
    train = {r["tag"]: r for r in rows_of(m3 / "tables" / "training_summary.csv")}
    ft = rows_of(m3 / "tables" / "finetuning_comparison_beam3.csv")
    D = {(r["injection"], r["strategy"]): r for r in rows_of(m3 / "tables" / "decoding_strategies.csv")}
    gs = {(r["tag"], r["strategy"]): r for r in rows_of(m4 / "bias" / "gender_summary.csv")}
    reflab = {r["label"]: int(r["n_images"]) for r in rows_of(m4 / "bias" / "reference_labels.csv")}
    sens = {(r["tag"], r["strategy"]): int(r["unsupported_sensitive"]) for r in rows_of(m4 / "bias" / "sensitive_terms.csv")}
    qs = json.load(open(m3 / "tables" / "qualitative_summary.json"))
    m1log = json.load(open(RES / "m1_test" / "log.json"))
    tag_of = {("Cross-attention", "Full fine-tuning"): "cross_full", ("Cross-attention", "LoRA"): "cross_lora",
              ("Cross-attention", "Prefix tuning (frozen GPT-2)"): "cross_frozen",
              ("Prefix conditioning", "Full fine-tuning"): "prefix_full", ("Prefix conditioning", "LoRA"): "prefix_lora",
              ("Prefix conditioning", "Prefix tuning (frozen GPT-2)"): "prefix_frozen"}
    FT = {tag_of[(r["Injection"], r["Fine-tuning"])]: r for r in ft}
    b = FT["cross_frozen"]
    M = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CLIPScore"]

    n_gender = reflab["male"] + reflab["female"]
    g3 = {t: gs[(t, "beam:3")] for t in ORDER}
    add_m, add_f = sum(int(g["added_male"]) for g in g3.values()), sum(int(g["added_female"]) for g in g3.values())
    add_m_all, add_f_all = sum(int(r["added_male"]) for r in gs.values()), sum(int(r["added_female"]) for r in gs.values())
    swaps = [int(g["male_as_female"]) + int(g["female_as_male"]) for g in g3.values()]
    halluc = [int(g["person_hallucinated"]) for g in g3.values()]
    share_pred = [float(g["male_share_pred"]) for g in g3.values()]
    share_ref = float(g3["cross_full"]["male_share_ref"])
    neutral = [float(g["gender_to_neutral"]) for g in g3.values()]
    det = ["greedy", "beam:2", "beam:3", "beam:5", "beam:8", "beam:10"]
    sens_det = sum(sens[(t, s)] for t in ("cross_full", "prefix_full") for s in det)
    sens_hot = sens[("cross_full", "sample:1.5")] + sens[("prefix_full", "sample:1.5")]
    tr_min = {k: sum(float(train[t]["Train min"]) for t in ORDER if t.startswith(k)) for k in ("cross", "prefix")}
    gpu = {k: cfg[f"{k}_full"]["gpu"] for k in ("cross", "prefix")}
    sd_sec = sum(r["seconds"] for r in m1log["runs"][1:]) / (len(m1log["runs"]) - 1)
    Dc = lambda s, m: float(D[("cross", s)][m])

    W = Writer()
    # ---- title block (one column) ----
    p = W._p(); W.fmt(p, "center", after=120)
    W._run(p, "From Words to Worlds: Image Captioning with a Frozen CLIP Encoder and a GPT-2 Decoder", 24)
    p = W._p(); W.fmt(p, "center", after=240)
    W._run(p, "Final Report — IE 7615 Deep Learning for AI, Generative Project", 10, italic=True)
    W.body.insert(len(W.body) - 1, W.title_table)
    W.end_title()

    # ---- abstract ----
    p = W._p(); W.fmt(p, "both", after=80, first=202)
    W._run(p, "Abstract", 9, bold=True, italic=True); W._run(p, "—", 9, bold=True)
    W.rich(p, f"We build an image captioner from two pre-trained Transformers: a frozen CLIP ViT-L/14 vision encoder reads the "
              f"image and GPT-2 small writes the caption. We compare two ways of injecting the image into the decoder, a learned "
              f"prefix of 10 vectors and new cross-attention layers over the 257 CLIP patch tokens, and three ways of adapting "
              f"GPT-2: full fine-tuning, LoRA, and keeping it frozen. All six models are trained on 5,000 COCO images and tested "
              f"on 1,000 held-out images. The best model, cross-attention with a frozen GPT-2, reaches CIDEr {f3(b['CIDEr'])}, "
              f"BLEU-4 {f3(b['BLEU-4'])} and METEOR {f3(b['METEOR'])} with beam search while training only "
              f"{float(b['Trainable params (M)']):.1f}M parameters. Beam width 3–5 is the best decoding choice; higher sampling "
              f"temperatures trade accuracy and image alignment for diversity. A curated caption gallery shows the typical failures: "
              f"unfamiliar objects, invented people and text, and confident errors that CLIPScore does not catch. An ethics analysis "
              f"finds that the models rarely swap a gender the annotators agree on ({min(swaps)}–{max(swaps)} of {n_gender} images), "
              f"but when the references are gender-neutral and a model adds a gender, it chooses “man” {add_m} times and "
              f"“woman” {add_f} times. Deterministic decoding never produced violent or sexual words that the references did "
              f"not contain; sampling at T = 1.5 produced {sens_hot} in 2,000 captions. "
              f"Code and results: https://github.com/DeepLearningNEU/GP1.", 9, bold=True)
    p = W._p(); W.fmt(p, "both", after=120, first=202)
    W._run(p, "Index Terms", 9, bold=True, italic=True); W._run(p, "—", 9, bold=True)
    W._run(p, "image captioning, vision–language models, CLIP, GPT-2, LoRA, decoding strategies, bias in captioning, COCO", 9, bold=True)

    # ---- I. Introduction ----
    W.h1("Introduction")
    W.para(f"Image captioning turns a picture into one sentence that says what it shows. It is a small, well-studied generative "
           f"task, but it touches most of what modern generative models do: a Transformer encoder {c('vaswani2017', 'dosovitskiy2021')} "
           f"turns the input into embeddings, a language model generates text conditioned on them, and the decoding strategy decides "
           f"which of many possible outputs the user sees. Captioning also has a direct social use, automatic alt-text for blind and "
           f"low-vision users {c('gurari2020', 'macleod2017')}, where a wrong caption can do real harm.")
    W.para(f"Our project started as text-to-image generation with Stable Diffusion {c('rombach2022')} (Appendix A). From Milestone 2 "
           f"on, the course milestones asked for a Transformer image encoder combined with a GPT-2 decoder, so we re-scoped the project "
           f"to the inverse direction, image → text, keeping the same COCO data and the same CLIP ViT-L/14 model. We asked four "
           f"questions. *Injection:* is a short learned prefix enough, or does the decoder need to attend to the spatial patch features? "
           f"*Adaptation:* how much of GPT-2 must be trained on only 5,000 images: all of it, low-rank adapters, or nothing? "
           f"*Decoding:* how do beam width, temperature and nucleus sampling trade accuracy against diversity? *Responsibility:* what "
           f"does the model get wrong about people, and what would safe deployment require?")
    W.para("Our contributions are a reproducible pipeline (SLURM jobs for the NEU Explorer cluster, one script per step), a controlled "
           "six-model comparison on a held-out test set with seven caption metrics, a decoding study over 14 settings, a curated caption "
           "gallery, and an analysis of gender and sensitive content in the generated captions.")

    # ---- II. Related work ----
    W.h1("Related Work")
    W.runin("Neural captioning", f"Show-and-Tell {c('vinyals2015')} fed a CNN image vector into an LSTM. Show-Attend-and-Tell "
            f"{c('xu2015')} let the decoder attend to spatial features at every step, and bottom-up attention {c('anderson2018')} "
            f"attended to detected object regions. Our two injection methods mirror this split: the prefix gives the decoder a fixed "
            f"summary, while cross-attention lets it look back at the patch grid for every word.")
    W.runin("Captioning with pre-trained models", f"ClipCap {c('mokady2021')} maps a CLIP embedding to a prefix for GPT-2 and works "
            f"even with GPT-2 frozen. Flamingo {c('alayrac2022')} inserts new gated cross-attention layers into a frozen language model, "
            f"and BLIP {c('li2022')} pre-trains encoder and decoder jointly on web data. Our prefix model is ClipCap-style; our "
            f"cross-attention model is a small-scale version of the Flamingo design trained on 5,000 images.")
    W.runin("Parameter-efficient adaptation", f"LoRA {c('hu2022')} adds trainable low-rank updates to frozen weight matrices. Prefix "
            f"tuning {c('lili2021')} keeps the language model frozen and learns only continuous input vectors; our frozen-GPT-2 prefix "
            f"model is exactly this, with the prefix computed from the image.")
    W.runin("Decoding and evaluation", f"Holtzman et al. {c('holtzman2020')} showed that beam search produces bland, repetitive text and "
            f"proposed nucleus sampling. Captions are scored against human references with BLEU {c('papineni2002')}, METEOR "
            f"{c('banerjee2005')}, ROUGE-L {c('lin2004')} and CIDEr {c('vedantam2015')}, and without references by CLIPScore "
            f"{c('hessel2021')}.")
    W.runin("Bias and hallucination", f"COCO-trained captioners guess gender from context such as kitchens or snowboards and can "
            f"amplify dataset bias {c('hendricks2018', 'zhao2017')}, and they name objects that are not in the image {c('rohrbach2018')}. "
            f"Large image–text datasets contain stereotypes and offensive content {c('birhane2021')}, and automatic gender labels "
            f"harm the people they misgender {c('keyes2018')}. Section VII applies these ideas to our models.")

    # ---- III. Data ----
    W.h1("Data")
    W.para(f"We use COCO 2017 Captions {c('lin2014')}, where each image has five human-written captions. The *training set* is 5,000 "
           f"random train2017 images (seed 42) with all of their captions, {c0['train_pairs']:,} image–caption pairs. The "
           f"*model-selection set* is val2017 images 1,001–5,000; their validation loss picks the checkpoint (early stopping). "
           f"The *test set* is the first 1,000 val2017 images with their five references. These images are never used for training "
           f"or model selection, and every number in Sections V–VII is measured on them.")
    W.para("Images are resized and center-cropped to 224×224 with CLIP’s normalization; the CLIP features are computed once "
           "and cached. Captions are tokenized with GPT-2’s byte-level BPE (50,257 tokens) and framed as "
           "`<|endoftext|> caption <|endoftext|>`, so the same token is the start and the end marker.")

    # ---- IV. Method ----
    W.h1("Method")
    W.figure([F4 / "architecture.png"], [3.2], "Model overview. The frozen CLIP encoder feeds GPT-2 through one of two injection "
             "methods; GPT-2 is fully fine-tuned, adapted with LoRA, or frozen.")
    W.h2("Encoder")
    W.para("CLIP ViT-L/14 splits the image into 16×16 patches of 14×14 pixels and runs 24 Transformer layers. We keep two "
           "outputs: the projected [CLS] embedding (768-d), which CLIP aligns with text, and the 257 last-layer tokens (1,024-d), "
           "which keep spatial detail. The encoder is frozen in every experiment.")
    W.h2("Embedding Injection")
    W.para(f"*Prefix conditioning* (ClipCap-style): a 2-layer MLP maps the normalized [CLS] embedding to {c0['prefix_len']} vectors in "
           f"GPT-2’s 768-d input space. They are prepended to the caption embeddings, and GPT-2 reads them through its ordinary "
           f"causal self-attention; its architecture is unchanged.")
    W.para(f"*Cross-attention:* the 257 patch tokens are projected to 768-d (Linear + LayerNorm). Each of GPT-2’s 12 blocks gets "
           f"a new cross-attention sub-layer between self-attention and the MLP, with its own LayerNorm and residual connection, which "
           f"attends from the caption tokens to the patches. This adds {cfg['cross_full']['params_new_M']}M parameters.")
    W.h2("Adapting GPT-2")
    W.para(f"The new image layers are always trained. *Full fine-tuning* also updates all GPT-2 weights (learning rate {c0['lr_gpt']}; "
           f"new layers {c0['lr_new']}). *LoRA* {c('hu2022')} freezes GPT-2 and adds rank-{c0['lora_r']} adapters "
           f"(α = {2 * c0['lora_r']}, dropout 0.05) to every self-attention projection, learning rate {c0['lr_lora']}. "
           f"*Frozen GPT-2* trains only the image layers; with prefix injection this is prefix tuning {c('lili2021')}, where the "
           f"image-conditioned prefix is the only thing that steers the language model.")
    W.h2("Training and Decoding")
    W.para(f"The loss is the cross-entropy on the caption tokens and the end token (not on the prefix). We use AdamW, batch "
           f"{c0['bs']}, {c0['warmup']} warm-up steps then linear decay, gradient clipping 1.0, and at most {c0['epochs']} epochs, "
           f"keeping the checkpoint with the lowest validation loss. The prefix models were trained on a {gpu['prefix']} "
           f"({tr_min['prefix']:.0f} min for all three) and the cross-attention models on a {gpu['cross']} ({tr_min['cross']:.0f} min).")
    W.para(f"We decode with greedy search; beam search with K ∈ {{2, 3, 5, 8, 10}} and length normalization; pure sampling with "
           f"temperature T ∈ {{0.25, 0.5, …, 1.5}}; and nucleus sampling {c('holtzman2020')} with p ∈ {{0.5, 0.9}}. "
           f"Generation stops at the end token or after 30 tokens. All 14 settings were run with both fully fine-tuned models; the "
           f"other four models were decoded with greedy, beam 3 and nucleus p = 0.9.")
    W.h2("Metrics")
    W.para(f"BLEU-1..4, METEOR, ROUGE-L and CIDEr compare each caption with its five references (pycocoevalcap, lower-cased, "
           f"punctuation removed). CLIPScore = 2.5·max(cos(image, caption), 0) with CLIP ViT-L/14 {c('hessel2021')} needs no "
           f"references and measures image–text alignment. Diversity is distinct-2 (unique bigrams over all bigrams of the 1,000 "
           f"captions) and the share of unique captions.")

    # ---- V. Results ----
    P = F4 / "paper"
    W.h1("Experiments and Results")
    W.h2("Training")
    trows = [[NAME[t], f"{float(train[t]['Trainable params (M)']):.1f}", train[t]["Best epoch"], f3(train[t]["Best val loss"]),
              f3(train[t]["Val loss @ epoch 5"]), f"{float(train[t]['Train min']):.0f}"] for t in ORDER]
    W.para(f"Table I summarizes training. Full fine-tuning reaches the lowest validation loss but overfits after epoch "
           f"{train['cross_full']['Best epoch']} (cross-attention) or {train['prefix_full']['Best epoch']} (prefix): its loss rises "
           f"again by epoch 5 (Fig. 2). LoRA and frozen GPT-2 overfit much less, and the frozen prefix model is still improving at "
           f"epoch 5. Early stopping keeps the checkpoint with the lowest validation loss, so every model is tested at its best epoch.")
    W.table("Training Summary", ["Model", "Params (M)", "Best epoch", "Best val. loss", "Val. loss, epoch 5", "Minutes"], trows,
            [1400, 700, 700, 760, 780, 700],
            note=f"Validation loss: mean per-token cross-entropy on the 4,000 model-selection images. Prefix models trained on a "
                 f"{gpu['prefix']}, cross-attention models on a {gpu['cross']}.")
    W.figure([P / "val_loss.png"], [3.4], "Validation loss after each epoch on the 4,000 model-selection images. Circles mark the "
             "checkpoint kept by early stopping.")
    snaps = {}
    for x in map(json.loads, open(m3 / "cross_frozen" / "samples_by_stage.jsonl")):
        snaps.setdefault(x["file_name"], {})[x["stage"]] = x["generated"]
        snaps[x["file_name"]]["Human"] = x["reference"]
    untrained = snaps["images/000000044279.jpg"]["untrained"]
    erows = []
    for fn in ("images/000000044279.jpg", "images/000000117744.jpg"):
        for st in ("step 100", "step 300", "epoch 1", "epoch 3", "epoch 5", "Human"):
            txt = snaps[fn][st]
            erows.append([st[0].upper() + st[1:], f"*{txt}*" if st == "Human" else txt])
    W.para(f"Table II follows two fixed test images through the training of the best model. The untrained decoder ignores the "
           f"image and writes the same news sentence for every input (“{untrained[:56].rstrip()}…”). After 100 steps it has learned "
           f"the caption format but not the image, and most images become “a man is standing on a bench with a bag of food.” The "
           f"subject the model learns first is “a man”, the same male default that Section VII measures in the final captions. By "
           f"step 300 the captions name the right scene, and later epochs add detail (“two chefs”, “tennis racquet”).")
    W.table("Captions of Two Test Images During Training (Cross-Attention, Frozen GPT-2, Greedy)", ["Stage", "Generated caption"],
            erows, [900, 4140], align=["left", "left"],
            note="Rows 1–6: a restaurant kitchen; rows 7–12: a girl on a tennis court. Human: first COCO reference (italic).")

    W.h2("Injection Method and Fine-Tuning Strategy")
    mx = {m: max(float(r[m]) for r in ft) for m in M}
    M5 = ["BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CLIPScore"]
    rows = []
    for t in ORDER:
        r = FT[t]
        rows.append([NAME[t], f"{float(r['Trainable params (M)']):.1f}"]
                    + [(f"**{f3(r[m])}**" if float(r[m]) == mx[m] else f3(r[m])) for m in M5])
    W.para(f"Table III compares the six models. *Cross-attention beats prefix conditioning* for every adaptation strategy (CIDEr "
           f"{f3(FT['cross_full']['CIDEr'])} vs. {f3(FT['prefix_full']['CIDEr'])} with full fine-tuning) and for every deterministic "
           f"decoder. Reading all 257 patch tokens at every step helps the model name objects and their relations; a single pooled "
           f"vector loses spatial detail.")
    W.table("Test Results of the Six Models (Beam 3)", ["Model", "Params (M)"] + M5, rows, [1400, 640, 600, 600, 600, 600, 600],
            note="1,000 held-out test images. Params: trainable parameters. Bold: best in each column. BLEU-1 is in "
                 "results/m3/tables/finetuning_comparison_beam3.csv.")
    W.para(f"*Freezing GPT-2 costs nothing with cross-attention.* The frozen model has the best CIDEr of all six "
           f"({f3(FT['cross_frozen']['CIDEr'])}) and ties on METEOR with {float(FT['cross_frozen']['Trainable params (M)']):.1f}M instead "
           f"of {FT['cross_full']['Trainable params (M)']}M trainable parameters. The new cross-attention layers give enough capacity to "
           f"read the image, and on 5,000 images a frozen language model also acts as a regularizer: full fine-tuning reaches the "
           f"lowest validation loss ({f3(train['cross_full']['Best val loss'])} for cross-attention, Table I) but does not caption better.")
    W.para(f"*With prefix injection, LoRA matches full fine-tuning* (CIDEr {f3(FT['prefix_lora']['CIDEr'])} vs. "
           f"{f3(FT['prefix_full']['CIDEr'])}), but a fully frozen GPT-2 is clearly weaker ({f3(FT['prefix_frozen']['CIDEr'])}). Ten "
           f"prefix vectors are a narrow channel for steering a frozen model, and its validation loss was still falling at epoch 5. "
           f"*CLIPScore barely moves* ({min(float(r['CLIPScore']) for r in ft):.3f}–{max(float(r['CLIPScore']) for r in ft):.3f}): "
           f"all six models describe the image about equally well and differ mainly in how closely their wording matches the "
           f"references (Fig. 3).")
    W.figure([P / "finetuning.png"], [3.4], "CIDEr and METEOR by fine-tuning strategy and injection method (beam 3).")

    W.h2("Decoding Strategies")
    W.para(f"Fig. 4 and Table IV show the decoding study. *Beam search* raises CIDEr over greedy by "
           f"{Dc('beam:3', 'CIDEr') - Dc('greedy', 'CIDEr'):.3f} (cross-attention) at width 3. Beyond width 3–5 the gain stops, "
           f"while diversity keeps falling (distinct-2 {f3(Dc('greedy', 'distinct-2'))} → {f3(Dc('beam:10', 'distinct-2'))}) and "
           f"decoding becomes about {Dc('beam:10', 'sec_per_image') / Dc('greedy', 'sec_per_image'):.0f}× slower.")
    W.figure([P / "sensitivity.png"], [3.4], "Effect of beam width (a, b) and sampling temperature (c, d) on accuracy (CIDEr) and "
             "diversity (distinct-2), fully fine-tuned models.")
    W.para(f"*Temperature* moves accuracy and diversity in opposite directions at every step. CIDEr halves at T = 1.0 "
           f"({f3(Dc('sample:1.0', 'CIDEr'))}) and is near zero at T = 1.5, and CLIPScore drops from {f3(Dc('greedy', 'CLIPScore'))} to "
           f"{f3(Dc('sample:1.5', 'CLIPScore'))}, so hot sampling drifts away from the image itself, not only from the reference wording. "
           f"*Nucleus sampling* improves on pure sampling at the same temperature (CIDEr {f3(Dc('nucleus:0.9:1.0', 'CIDEr'))} vs. "
           f"{f3(Dc('sample:1.0', 'CIDEr'))} at T = 1). For several varied captions per image, nucleus p = 0.5 keeps "
           f"{Dc('nucleus:0.5:1.0', 'CIDEr') / Dc('beam:3', 'CIDEr'):.0%} of the beam-3 CIDEr with "
           f"{Dc('nucleus:0.5:1.0', 'distinct-2') / Dc('beam:3', 'distinct-2'):.2f}× its distinct-2. All settings of both models lie "
           f"on one accuracy–diversity frontier (Fig. 5).")
    dec_sel = [("greedy", "Greedy"), ("beam:3", "Beam 3"), ("beam:5", "Beam 5"), ("beam:10", "Beam 10"),
               ("sample:0.5", "T = 0.5"), ("sample:1.0", "T = 1.0"), ("sample:1.5", "T = 1.5"),
               ("nucleus:0.5:1.0", "Nucleus p = 0.5"), ("nucleus:0.9:1.0", "Nucleus p = 0.9")]
    drows = []
    for s, lab in dec_sel:
        x, y = D[("cross", s)], D[("prefix", s)]
        drows.append([lab, f3(x["CIDEr"]), f3(x["CLIPScore"]), f3(x["distinct-2"]), f3(y["CIDEr"]), f3(y["distinct-2"]),
                      str(sens[("cross_full", s)] + sens[("prefix_full", s)])])
    W.table("Decoding Settings, Fully Fine-Tuned Models",
            ["Decoding", "Cross CIDEr", "Cross CLIP-Score", "Cross dist-2", "Prefix CIDEr", "Prefix dist-2", "Sens."], drows,
            [1290, 620, 640, 620, 620, 620, 630],
            note="T: pure sampling at temperature T. Sens.: captions (of 2,000, both models) containing a violent, sexual or hateful "
                 "word found in none of the image’s references (Section VII-B). All 14 settings are in "
                 "results/m3/tables/decoding_strategies.csv.")
    W.figure([P / "frontier.png"], [3.4], "Accuracy against diversity for every decoding setting of both models; labels name the "
             "cross-attention settings.")
    W.h2("Reference-Based and Reference-Free Metrics")
    W.para(f"Per image, CIDEr and CLIPScore correlate only weakly (r = {qs['corr_cider_clipscore']:.2f}, Fig. 6). CIDEr penalizes "
           f"correct captions that use other words than the annotators; CLIPScore checks the image–text match but can be fooled by "
           f"captions that sound right (Section VI). Neither alone is a reliable judge, so we report both and read the captions.")
    W.figure([P / "cider_clipscore.png"], [3.4], "Per-image CIDEr against CLIPScore for the best model (cross-attention, frozen "
             "GPT-2, beam 3).")

    # ---- VI. Gallery ----
    W.h1("Caption Gallery")
    W.para("All gallery images are test images. Captions come from the best model (cross-attention, frozen GPT-2, beam 3) unless a "
           "figure says otherwise. Successes (Fig. 7) and failures (Fig. 8) were picked by hand from the 25 highest-CIDEr and the 25 "
           "lowest-CLIPScore test images; an uncurated random sample is in Appendix B. The full gallery, with images and captions "
           "side by side, is docs/gallery.md in the repository.")
    W.runin("Unfamiliar objects are replaced by familiar ones", "Guinea fowl become “zebras” (spotted texture) and carved "
            "jack-o’-lanterns become a “rainbow flag”. None of our 5,000 training captions mentions a pumpkin, so the decoder "
            "falls back on what it knows.")
    W.runin("The language model fills gaps with likely text", "Bottles and bananas on a table become “a group of five people”, "
            "and a street sign “says No Smoking”. The model cannot read text in images, so it invents plausible words.")
    W.wide_begin()
    W.figure([F4 / "gallery_success.png"], [5.8], "Successful captions (cross-attention, frozen GPT-2, beam 3). The model names "
                   "the main object, its attributes (“little girl”, “yellow school bus”) and the action, often in the "
                   "annotators’ words. “Human” is the first of the five COCO references.")
    W.figure([F4 / "gallery_failures.png"], [5.8], "Failure modes of the same model. The bold label above each caption is our "
                   "diagnosis.")
    W.figure([F4 / "gallery_models.png"], [5.5], "The same test images captioned by all six models (beam 3). The prefix models "
                   "with LoRA or a frozen GPT-2 call the yellow bus “red”; prefix full fine-tuning adds a knife that is not there.")
    W.figure([F4 / "gallery_decoding.png"], [5.6], "The same images under six decoding settings (cross-attention, full "
             "fine-tuning).")
    W.wide_end(start="nextPage")
    W.page_break()                                    # the text after the figure pages starts on a fresh page
    W.runin("Errors are confident and fluent", f"The statue “flying a kite” has a CLIPScore of 0.85, among the highest in the "
            f"test set, so automatic metrics do not flag it. The repetition loop (“a hand holding up a hand …”) is the "
            f"classic degeneration of likelihood-maximizing decoding {c('holtzman2020')} on an unusual close-up.")
    W.runin("People are described by appearance", "Two men in ties become “a man and a woman”; Section VII measures how often "
            "this happens.")
    W.para("Figs. 9 and 10 compare models and decoders on the same images. The deterministic decoders agree with each other, nucleus "
           "sampling adds details that are not there (“a person jumping”, “white urinals”), and T = 1.5 produces word "
           "salad.")

    # ---- VII. Ethics ----
    W.h1("Ethical Reflection")
    W.para("A captioner decides what is worth saying about a picture and about the people in it. Used for alt-text, search or content "
           "moderation, its mistakes reach people who cannot check them. We examined four risks, measured two of them on our test "
           "set, and end with what we would require before deployment.")
    W.h2("How the Models Describe People’s Gender")
    W.para(f"*Method.* Following Hendricks et al. {c('hendricks2018')}, we label each test image from its five references: *male* if "
           f"at least one reference uses a male word (man, boy, he, …) and none a female word; *female* likewise; *mixed* if both "
           f"appear; *neutral* if people are mentioned only with neutral words (person, child, skier, …); and *none* if no person is "
           f"mentioned. The 1,000 test images split into {reflab['male']} male, {reflab['female']} female, {reflab['mixed']} mixed, "
           f"{reflab['neutral']} neutral and {reflab['none']} none. Each generated caption gets the same kind of label "
           f"(scripts/m4_bias.py). These labels record how annotators *perceived* people, not anyone’s actual gender, which cannot "
           f"be seen in a photo; we use them only to compare the models with the annotators.")
    grows = []
    for t in ORDER:
        g = g3[t]
        grows.append([NAME[t], f"{float(g['male_recall']):.0%}", f"{float(g['female_recall']):.0%}",
                      str(int(g["male_as_female"]) + int(g["female_as_male"])), f"{g['added_male']} / {g['added_female']}",
                      g["person_hallucinated"]])
    W.table("Gender in Generated Captions (Beam 3)",
            ["Model", "Same gender (male imgs)", "Same gender (female imgs)", f"Swapped (of {n_gender})",
             f"Added man / woman (of {reflab['neutral']})", f"Person invented (of {reflab['none']})"], grows,
            [1300, 750, 750, 700, 840, 700],
            note="Same gender: share of images whose references agree on one gender and whose caption uses it. Added: captions that "
                 "add a gender to an image whose references are gender-neutral. Person invented: images whose references mention no "
                 "person but whose caption does.")
    W.para(f"*The data is skewed, and the models inherit the skew without amplifying it.* Of the test images the annotators gendered, "
           f"{share_ref:.0%} are male; among the models’ gendered captions, {min(share_pred):.0%}–{max(share_pred):.0%} are male, "
           f"so the models do not exaggerate the ratio, and male and female images are recognized about equally often (Fig. 11a). "
           f"*Outright swaps are rare:* {min(swaps)}–{max(swaps)} of {n_gender} gendered images per model. The models more often "
           f"fall back to neutral words ({min(neutral):.0%}–{max(neutral):.0%} of gendered images), which we consider the safer error.")
    W.figure([P / "gender.png"], [3.4], "Gender in captions, all models, beam 3. (a) Images whose references agree on one gender. "
             "(b) Images whose references use only gender-neutral person words.")
    W.para(f"*When a model adds a gender, it defaults to male.* On the {reflab['neutral']} images where all five annotators used "
           f"neutral words, the six models together added “man” {add_m} times and “woman” {add_f} times with beam "
           f"search ({add_m_all} vs. {add_f_all} over all 18 model–decoder pairs, Fig. 11b). A rider, a pedestrian or a group holding "
           f"frisbees becomes “a man” or “young men”. This male default is the bias that matters most here: it is "
           f"invisible in the overall ratio, and it erases the uncertainty the annotators expressed. *Invented people:* "
           f"{min(halluc)}–{max(halluc)} of the {reflab['none']} images without people get a caption that mentions one (a table with "
           f"wine and pizza becomes “a man sitting at a table with a glass of wine”), the person-specific form of object "
           f"hallucination {c('rohrbach2018')}.")
    W.h2("Harmful Content from Sampling")
    W.para(f"We counted captions containing a violent, sexual or hateful word (e.g., naked, gun, dead, blood, kill) that appears in none "
           f"of the image’s five references, for both fully fine-tuned models (Table IV, last column). All {2 * len(det)} "
           f"deterministic settings (greedy and every beam width) produced {sens_det} such captions in {2 * len(det) * 1000:,}. The count "
           f"rises with temperature, to {sens_hot} of 2,000 at T = 1.5. Examples from T ≥ 1.0 include “the sexy woman sits on a "
           f"bed”, “a half naked tan child holding a Wii controller” (T = 1.25), and a caption mentioning “Klan” "
           f"for a photo of a teddy bear (T = 1.5). The language model brings these words from its pre-training and from rare COCO "
           f"captions, and sampling gives them a chance to surface. The word list is crude, so these counts are a lower bound.")
    W.h2("Data, Consent and Privacy")
    W.para("COCO images come from Flickr under Creative Commons licenses; the people in them did not consent to being part of a "
           "machine-learning dataset. We use COCO only for course research, show only test images that COCO already distributes, and "
           "add no names or identities. Captions can disclose sensitive attributes (gender, age, body, location) and attach them to a "
           "photo at scale; a deployed system should be audited for attributes such as race, religion or health as well, which we did "
           "not measure. Our 5,000 training images also reflect COCO’s choices: mostly North American and European scenes, a few "
           "hundred object categories, and English captions by crowd workers. Objects outside that world, such as the "
           "jack-o’-lanterns, are described as something else.")
    W.h2("Accessibility and Over-Trust")
    W.para(f"Blind and low-vision users tend to trust automatic alt-text even when it is wrong {c('macleod2017')}, and they cannot check "
           f"a caption against the picture. A fluent wrong caption (“the sign says No Smoking”, “a person flying a "
           f"kite” for a statue) is worse for them than no caption, and our automatic metrics missed exactly these cases. Captioning "
           f"for assistive use needs human evaluation with the people who rely on it {c('gurari2020')}.")
    W.h2("Compute and Environment")
    W.para(f"Training all six final models took about {(tr_min['cross'] + tr_min['prefix']) / 60:.1f} GPU-hours ({gpu['prefix']} and "
           f"{gpu['cross']}), and Milestone 2 about 1.5 more; feature extraction and evaluation add a few hours. With a frozen encoder "
           f"and cached features this is small compared with pre-training {c('strubell2019')}, and our results point in the efficient "
           f"direction: a frozen GPT-2 with {float(FT['cross_frozen']['Trainable params (M)']):.1f}M trained parameters captions as "
           f"well as full fine-tuning with {FT['cross_full']['Trainable params (M)']}M.")
    W.h2("Requirements Before Deployment")
    W.item("1)", "Use deterministic decoding (beam 3–5); never sample at high temperature for user-facing captions.")
    W.item("2)", "Describe people with neutral words (“a person”) unless gender is needed and certain, and train or "
                 "post-process for this.")
    W.item("3)", "Filter sensitive words that the image does not support, and flag low-confidence captions instead of presenting "
                 "them as fact.")
    W.item("4)", f"Evaluate with human raters, including the target users, on images outside COCO, and report results by subgroup in a "
                 f"model card {c('mitchell2019')}.")

    # ---- VIII. Limitations ----
    W.h1("Limitations and Future Work")
    W.para("*Scale:* we trained on 5,000 images for at most 5 epochs. Published COCO captioners use the full 118k images, so our CIDEr "
           "is comparable only across our own models, and the frozen-prefix model was still improving. *One run per model:* we did not "
           "repeat training with other seeds, so differences of about 0.01 CIDEr (e.g., LoRA vs. full fine-tuning) are within noise. "
           "*Hardware:* the two injection methods were trained and decoded on different GPUs, so their times are not comparable. "
           "*Ethics measurements* rely on word lists and on the annotators’ wording; they detect patterns but not every error, and "
           "they cover gender only.")
    W.para(f"Next steps are training on the full COCO set, fine-tuning CLIP’s last layers, measuring object hallucination with "
           f"CHAIR {c('rohrbach2018')}, and testing a gender-neutral training target to see whether it removes the male default "
           f"without hurting accuracy.")

    # ---- IX. Conclusion ----
    W.h1("Conclusion")
    W.para(f"Two pre-trained Transformers and a few million new parameters are enough for a working captioner. Letting the decoder "
           f"attend to the image patches matters more than how much of the language model is trained: with cross-attention, a frozen "
           f"GPT-2 is the best of our six models (CIDEr {f3(FT['cross_frozen']['CIDEr'])}), and beam search with width 3–5 is the "
           f"right default. The gallery and the ethics analysis show the other side: the model replaces what it does not know with what "
           f"is likely, says it fluently, and defaults to “man” when it is unsure. Metrics alone do not reveal these problems; "
           f"looking at the captions, and at who they describe, does.")

    # ---- appendices ----
    W.h1("Appendix A: Milestone 1 Text-to-Image Baseline", numbered=False)
    W.para(f"The original plan was text-to-image generation, with CLIP ViT-L/14 text embeddings conditioning Stable Diffusion v1.5 "
           f"{c('rombach2022')}. In Milestone 1 we set up this pipeline and generated five COCO-style prompts with "
           f"{m1log['config']['steps']} {m1log['config']['scheduler']} steps, guidance scale {m1log['config']['guidance']} and seed "
           f"{m1log['config']['seed']} (about {sd_sec:.1f} s per image after warm-up; Fig. 12). We also checked the image → embedding "
           f"side that the captioner later reused: on five sampled COCO pairs, CLIP image embeddings matched every image to its own "
           f"caption. When the milestones moved to a CLIP encoder with a GPT-2 decoder, we kept the data and the CLIP model and "
           f"reversed the direction of generation.")
    W.float_figure([RES / "m1_test" / "grid.png"], [7.0], "Stable Diffusion v1.5 samples for five prompts (Milestone 1): "
                   + "; ".join(r["prompt"] for r in m1log["runs"]) + ".")
    W.h1("Appendix B: Uncurated Random Sample", numbered=False)
    W.para("Fig. 13 shows the first eight images of a seed-7 random sample of the test set, captioned by the best model without "
           "selection.")
    W.float_figure([F4 / "gallery_random.png"], [7.0], "Random test images, not curated (cross-attention, frozen GPT-2, beam 3).")
    W.h1("Appendix C: Reproducing the Results", numbered=False)
    W.para("Every step is a script in scripts/ with a SLURM job in slurm/, and the README lists the commands. The final analysis runs "
           "on a laptop from the committed result files: scripts/m4_bias.py (gender and sensitive-word analysis), "
           "scripts/m4_figures.py and scripts/m4_paper_figures.py (gallery and figures) and scripts/final_report.py (this report).")

    W.h1("Team Contributions", numbered=False)
    W.para("Zhiming Hu (50%) and Wan Luo (50%) shared the work equally across all milestones: data preparation, model code, training "
           "and evaluation on the HPC cluster, analysis, and the reports.")
    W.references()

    out = DOCS / "final_report.docx"
    W.save(out)
    print("wrote", out, f"({W.fign} figures, {W.tabn} tables)")
    if not a.no_pdf:
        export_pdf(out, DOCS / "final_report.pdf")
        print("wrote", DOCS / "final_report.pdf")


if __name__ == "__main__":
    main()
