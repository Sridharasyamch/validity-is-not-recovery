"""ACS Table-of-Contents graphic, 3.25 x 1.75 in: one broken SMILES, two systems that
are both 100% valid, and how often each returns the intended molecule.

The percentages are read from the result files and the molecules are a real test item
(the first Kekulization item EnumRank recovers), so the graphic cannot disagree with
the paper. Writes a vector/hi-res PDF for the manuscript and a 300 dpi RGB TIFF.
"""
from __future__ import annotations
import io, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
RDLogger.DisableLog("rdApp.*")
from figures_recovery import _best_layout, _first, rows

plt.rcParams.update({"savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
BLUE, RED, INK, SOFT = "#1b6ca8", "#c0392b", "#222222", "#6b6f76"
R = "results_recovery"
agg = lambda t: json.load(open(f"{R}/{t}.summary.json"))


def mol_img(smi, w=1500, h=760):
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.bondLineWidth, o.scaleBondWidth, o.padding = 9, False, 0.02
    o.fixedBondLength, o.minFontSize, o.maxFontSize = 190, 70, 78
    d.DrawMolecule(_best_layout(Chem.MolFromSmiles(smi)))
    d.FinishDrawing()
    im = Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB")
    box = Image.eval(im.convert("L"), lambda v: 255 if v < 250 else 0).getbbox()
    return im.crop((box[0] - 12, box[1] - 12, box[2] + 12, box[3] + 12))


E, S = rows("TEST_enumrank_domainlm_prune"), rows("smiself_nostrict")
i = _first(E, lambda e: e["category"] == "semantic_kekulize" and e["exact_recovery"])
ours, smi = agg("TEST_enumrank_domainlm_prune"), agg("smiself_nostrict")

fig = plt.figure(figsize=(3.25, 1.75))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 325); bg.set_ylim(0, 175); bg.axis("off")

bg.text(5, 165, "Invalid SMILES", fontsize=7, fontweight="bold", color=INK, va="center")
bg.text(80, 164.6, E[i]["corrupted"], fontsize=5.6, color=SOFT, va="center", family="monospace")

for y0, name, sub, col, pred, a in (
        (84, "EnumRank", "select from all valid one-token edits", BLUE, E[i]["pred"], ours),
        (4, "SmiSelf", "convert to a decodable string", RED, S[i]["pred"], smi)):
    bg.add_patch(FancyBboxPatch((4, y0), 317, 71, boxstyle="round,pad=0,rounding_size=4",
                                lw=0.9, ec=col, fc="white"))
    bg.text(10, y0 + 62, name, fontsize=7.5, fontweight="bold", color=col, va="center")
    bg.text(10, y0 + 51.5, sub, fontsize=5.4, color=SOFT, va="center")
    ax = fig.add_axes([10 / 325, (y0 + 2) / 175, 132 / 325, 45 / 175]); ax.axis("off")
    ax.imshow(mol_img(pred), interpolation="none")
    for k, (lab, val, c) in enumerate((("valid", a["validity"], "#aeb4bb"),
                                       ("intended", a["exact_recovery"], col))):
        yb = y0 + 40 - 25 * k
        bg.text(186, yb + 7, lab, fontsize=6.5, color=INK, ha="right", va="center")
        bg.add_patch(Rectangle((190, yb), 92, 14, fc="#eef0f2", ec="none"))
        bg.add_patch(Rectangle((190, yb), max(92 * val, 1.2), 14, fc=c, ec="none"))
        txt = "100%" if val == 1 else f"{val * 100:.1f}%"
        bg.text(286, yb + 7, txt, fontsize=7.5, fontweight="bold", color=c if k else INK,
                ha="left", va="center")

os.makedirs("paper_vnr/figures", exist_ok=True)
fig.savefig("paper_vnr/figures/toc_graphic.pdf", bbox_inches=None, dpi=600)
fig.savefig("paper_vnr/figures/TOC_graphic.png", dpi=300, bbox_inches=None)
im = Image.open("paper_vnr/figures/TOC_graphic.png").convert("RGB")
im.save("paper_vnr/figures/TOC_graphic.tif", dpi=(300, 300), compression="tiff_lzw")
os.remove("paper_vnr/figures/TOC_graphic.png")
print(f"  toc_graphic.pdf + TOC_graphic.tif  {im.size} px (ACS max 3.25 x 1.75 in), item {i}")
