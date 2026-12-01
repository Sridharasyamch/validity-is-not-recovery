"""Figures for the 'Validity is not Recovery' paper.

Every number is read from the result files in results_recovery/ so the figures
cannot drift from the tables.
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "results_recovery"
OUT = "paper/figures_recovery"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    # Type 3 fonts are rejected by IEEE PDF eXpress; 42 embeds TrueType
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 200, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False,
})

C_OURS = "#1b6ca8"
C_SUP = "#e07b39"
C_LLM = "#7a9e3f"
C_REF = "#9aa0a6"
C_PRIOR = "#c0392b"
C_TLM = "#8e6bbf"

CATN = {"semantic_kekulize": "Kekulisation", "syntax_ring": "Ring closure",
        "semantic_valence": "Valence", "syntax_other": "Other syntax",
        "syntax_parens": "Parentheses", "syntax_brackets": "Brackets"}


def rows(tag):
    return [json.loads(l) for l in open(f"{R}/{tag}.jsonl") if l.strip()]


def agg(tag):
    d = json.load(open(f"{R}/{tag}.summary.json"))
    return d


def fig_validity_recovery_plane():
    """Exact recovery against validity, one point per system."""
    pts = [
        ("EnumRank (ours)", "TEST_enumrank_domainlm_prune", C_OURS, "o", 75),
        ("Supervised seq2seq", "TEST_seq2seq_supervised", C_SUP, "s", 55),
        ("Enumerate + general LLM", "TEST_enumrank_llm_prune", C_LLM, "^", 60),
        ("Enumerate + shortest", "TEST_enum_shortest", C_REF, "v", 48),
        ("Enumerate + uniform", "TEST_enum_uniform", C_REF, "D", 42),
        ("Free LLM loop", "TEST_looprich_k5_minedit_s0", "#5f6368", "P", 60),
        ("Rule-based", "rule", C_REF, "X", 50),
        ("SmiSelf, check off", "smiself_nostrict", C_PRIOR, "*", 150),
        ("SmiSelf, default", "smiself", "#e8a49c", "*", 110),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    xs = np.linspace(0.001, 1.0, 200)
    for ratio, lab in ((1, "1:1"), (3, "3:1"), (10, "10:1")):
        ax.plot(xs * 100, xs / ratio * 100, color="0.87", lw=0.9, zorder=0)
        ax.text(66, 66 / ratio + (2.5 if ratio > 1 else 4.0), lab, color="0.5", fontsize=7,
                ha="center", va="bottom")
    for lab, tag, c, m, s_ in pts:
        a = agg(tag)
        ax.scatter(a["validity"] * 100, a["exact_recovery"] * 100, c=c, marker=m, s=s_,
                   zorder=3, edgecolor="white", linewidth=0.6, label=lab, clip_on=False)
    ax.set_xlabel("validity (% of outputs that parse)")
    ax.set_ylabel("exact recovery (% intended molecule)")
    ax.set_xlim(-2, 103); ax.set_ylim(-3, 92)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderpad=0.1,
              labelspacing=0.35, fontsize=7.5)
    a = agg("smiself_nostrict"); b = agg("TEST_looprich_k5_minedit_s0"); o = agg("TEST_enumrank_domainlm_prune")
    for txt, r, xy in ((f"{o['exact_recovery']*100:.1f}%", o, (-20, 0)),
                       (f"{a['exact_recovery']*100:.1f}%", a, (0, 11)),
                       (f"{b['exact_recovery']*100:.1f}%", b, (0, 10))):
        ax.annotate(txt, (r["validity"] * 100, r["exact_recovery"] * 100),
                    textcoords="offset points", xytext=xy, fontsize=7.5, color="0.25",
                    ha="center", va="center")
    fig.savefig(f"{OUT}/fig_validity_recovery_plane.pdf")
    plt.close(fig)
    print("  fig_validity_recovery_plane")


def fig_ranking_ladder():
    """Where the improvement comes from, with Wilson 95% intervals."""
    steps = [("Free LLM\nloop", "TEST_looprich_k5_minedit_s0", "#5f6368"),
             ("Enumerate\n+ uniform", "TEST_enum_uniform", C_REF),
             ("Enumerate\n+ shortest", "TEST_enum_shortest", C_REF),
             ("Enumerate\n+ general\nLLM", "TEST_enumrank_llm_prune", C_LLM),
             ("Enumerate\n+ domain\nTransformer", "TEST_enumrank_tlm_prune", C_TLM),
             ("Enumerate\n+ domain\nLSTM (ours)", "TEST_enumrank_domainlm_prune", C_OURS)]
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    xs = np.arange(len(steps))
    A = [agg(t) for _, t, _ in steps]
    rec = np.array([a["exact_recovery"] for a in A]) * 100
    val = np.array([a["validity"] for a in A]) * 100
    ci = np.array([wilson(round(a["exact_recovery"] * a["n"]), a["n"]) for a in A]).T * 100
    ax.bar(xs, rec, color=[c for _, _, c in steps], width=0.62, zorder=2,
           yerr=[rec - ci[0], ci[1] - rec], error_kw=dict(lw=1.0, capsize=3, ecolor="0.15"))
    ax.plot(xs, val, color="0.2", marker="o", ms=4, lw=1.1, ls="--", zorder=3)
    ax.text(0, val[0] - 3, f"validity {val[0]:.1f}%", fontsize=8, color="0.2", ha="center", va="top")
    ax.text(5.35, 103, "validity 100%", fontsize=8, color="0.2", ha="right", va="bottom")
    for x, r, h in zip(xs, rec, ci[1]):
        ax.text(x, h + 1.5, f"{r:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([s_ for s_, _, _ in steps], fontsize=8)
    ax.set_ylabel("exact recovery (%)")
    ax.set_ylim(0, 112); ax.set_yticks([0, 20, 40, 60, 80, 100])
    fig.savefig(f"{OUT}/fig_ranking_ladder.pdf")
    plt.close(fig)
    print("  fig_ranking_ladder")


def fig_candidate_space():
    """The repair space is small, and it almost always contains the answer."""
    cands = [json.loads(l) for l in open("data/recovery/cands_test.jsonl")]
    sizes = np.array([len(c["candidates"]) for c in cands])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw=dict(wspace=0.62))
    a1.hist(np.clip(sizes, 0, 300), bins=60, color=C_OURS, alpha=0.85)
    a1.axvline(np.median(sizes), color="0.25", ls="--", lw=1.0)
    a1.text(np.median(sizes) + 8, a1.get_ylim()[1] * 0.85,
            f"median {int(np.median(sizes))}", fontsize=8, color="0.25")
    a1.set_xlabel("valid molecules within one token edit")
    a1.set_ylabel("benchmark items")

    cats, cov, unif = [], [], []
    by = {}
    for c in cands:
        by.setdefault(c.get("category"), []).append(c)
    order = sorted(by, key=lambda k: -len(by[k]))
    for k in order:
        sub = by[k]
        cats.append(f"{CATN[k]} ({len(sub):,})")
        cov.append(sum(1 for r in sub if r.get("truth_in_candidates")) / len(sub))
        unif.append(sum(1.0 / max(len(r["candidates"]), 1) for r in sub
                        if r.get("truth_in_candidates")) / len(sub))
    y = np.arange(len(cats))
    a2.barh(y, cov, color=C_OURS, alpha=0.85, label="truth in candidate set")
    a2.barh(y, unif, color=C_PRIOR, alpha=0.9, height=0.45,
            label="uniform choice")
    a2.set_yticks(y); a2.set_yticklabels(cats, fontsize=8)
    a2.invert_yaxis(); a2.set_xlim(0, 1.05)
    a2.set_xlabel("fraction of items")
    # the legend must sit outside the axes: its swatches are the same colours as
    # the bars, so inside it reads as bar and hides the one category (brackets)
    # whose coverage is not ~1
    a2.legend(frameon=False, fontsize=7.5, loc="lower center",
              bbox_to_anchor=(0.35, 1.0), ncol=2, columnspacing=1.2,
              handletextpad=0.4)
    fig.savefig(f"{OUT}/fig_candidate_space.pdf")
    plt.close(fig)
    print("  fig_candidate_space")


def fig_per_category():
    systems = [("SmiSelf", "smiself_nostrict", C_PRIOR),
               ("Free LLM loop", "TEST_looprich_k5_minedit_s0", "#5f6368"),
               ("Supervised seq2seq", "TEST_seq2seq_supervised", C_SUP),
               ("EnumRank (ours)", "TEST_enumrank_domainlm_prune", C_OURS)]
    base = agg("TEST_enumrank_domainlm_prune")["per_category"]
    cats = sorted(base, key=lambda k: -base[k]["n"])
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    w = 0.2
    xs = np.arange(len(cats))
    for i, (lab, tag, c) in enumerate(systems):
        pc = agg(tag)["per_category"]
        v = np.array([(pc[k]["exact_recovery"] or 0) for k in cats]) * 100
        ci = np.array([wilson(round(pc[k]["exact_recovery"] * pc[k]["n"]), pc[k]["n"])
                       for k in cats]).T * 100
        ax.bar(xs + (i - 1.5) * w, v, width=w, color=c, label=lab, zorder=2,
               yerr=[np.maximum(v - ci[0], 0), ci[1] - v],
               error_kw=dict(lw=0.8, capsize=1.6, ecolor="0.25"))
        if lab.startswith("EnumRank"):
            for x, y, h in zip(xs, v, ci[1]):
                ax.text(x + 1.5 * w, h + 1.2, f"{y:.1f}", ha="center", va="bottom",
                        fontsize=8, color=C_OURS)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{CATN[k]}\nn = {base[k]['n']:,}" for k in cats], fontsize=8)
    ax.set_ylabel("exact recovery (%)")
    ax.set_ylim(0, 108); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              fontsize=8, columnspacing=1.3, handletextpad=0.4)
    fig.savefig(f"{OUT}/fig_per_category.pdf")
    plt.close(fig)
    print("  fig_per_category")


def fig_risk_coverage():
    rr = rows("TEST_enumrank_domainlm_prune")
    sc = sorted([(r["margin"], r["exact_recovery"]) for r in rr
                 if r.get("margin") is not None], key=lambda t: -t[0])
    n = len(sc)
    covs = np.linspace(0.02, 1.0, 99)
    prec = [sum(1 for _, h in sc[:max(1, int(n * f))] if h) / max(1, int(n * f)) for f in covs]
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.plot(covs * 100, np.array(prec) * 100, color=C_OURS, lw=1.8)
    for f, off in ((0.2, (2, -13)), (0.3, (14, -15)), (0.5, (24, 8))):
        k = int(n * f)
        y = sum(1 for _, h in sc[:k] if h) / k * 100
        ax.plot([f * 100], [y], "o", ms=5, color=C_OURS)
        ax.annotate(f"{y:.1f}%", (f * 100, y), textcoords="offset points", xytext=off,
                    fontsize=8.5, color="0.15", ha="center")
    full = sum(1 for r in rr if r["exact_recovery"]) / len(rr)
    ax.axhline(full * 100, color="0.45", ls="--", lw=1.0)
    ax.text(2, full * 100 - 0.7, f"all 4,200 items answered: {full*100:.1f}%",
            fontsize=8, color="0.3", va="top")
    ax.set_xlabel(f"coverage (% of the {n:,} items with a ranking decision)")
    ax.set_ylabel("precision (% exact)")
    ax.set_xlim(0, 101); ax.set_ylim(74, 102)
    fig.savefig(f"{OUT}/fig_risk_coverage.pdf")
    plt.close(fig)
    print("  fig_risk_coverage")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_repair_size():
    """Exp 6: how much of each real failure a repair rewrites, both systems measured
    the same two ways."""
    ed = json.load(open(f"{R}/REALFAIL_edits.json"))
    ours = np.sort([r["edit"] for r in rows("REALFAIL_ours") if r["edit"] is not None])
    sm = [r for r in rows("REALFAIL_smiself_nostrict") if r["valid"]]
    smi = np.sort([r["edit"] for r in sm]); smc = np.sort([r["edit_canonical"] for r in sm])
    fig, ax = plt.subplots(figsize=(4.5, 2.9))
    single = ed["ours_frac_single_token"] * 100
    cdf = lambda v: np.arange(1, len(v) + 1) / len(v) * 100
    ax.step([0, 1, 80], [0, single, single], where="post", color=C_OURS, lw=2.0,
            label=f"EnumRank, edit applied (median {ed['ours_witness_median']})")
    ax.step(np.r_[0, ours], np.r_[0, cdf(ours)], where="post", color=C_OURS, lw=1.3, ls="--",
            label=f"EnumRank, canonical output (median {int(np.median(ours))})")
    ax.step(np.r_[0, smi], np.r_[0, cdf(smi)], where="post", color=C_PRIOR, lw=2.0,
            label=f"SmiSelf, string emitted (median {int(np.median(smi))})")
    ax.step(np.r_[0, smc], np.r_[0, cdf(smc)], where="post", color=C_PRIOR, lw=1.3, ls="--",
            label=f"SmiSelf, canonical output (median {int(np.median(smc))})")
    ax.set_xlim(0, 75); ax.set_ylim(0, 104)
    ax.set_xlabel("repair size (token edit distance from the input)")
    ax.set_ylabel("cumulative % of repairs")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.47, 1.0),
              ncol=2, columnspacing=1.0, handlelength=1.8, handletextpad=0.5)
    fig.savefig(f"{OUT}/fig_repair_size.pdf")
    plt.close(fig)
    print("  fig_repair_size")


def fig_twoedit_cost():
    """Exp 7: what a second edit costs. Small n, so intervals are drawn."""
    k2 = [json.loads(l) for l in open("data/recovery_multi/cands_k2.jsonl")]
    one_k = sum(1 for r in k2 if r.get("truth_in_candidates"))
    c1 = json.load(open(f"{R}/twoedit/oneedit_k2_cost.json"))
    lo, hi = wilson(one_k, len(k2))
    pts = [(c1["mean_parses_per_item"], one_k / len(k2), lo, hi, len(k2), "one edit")]
    for f in ("cands2_k2_probe", "cands2_k2_mid", "cands2_k2_generous"):
        d = json.load(open(f"{R}/twoedit/{f}.summary.json"))
        k = round(d["truth_in_candidates"] * d["n"])
        lo, hi = wilson(k, d["n"])
        pts.append((d["mean_parses_per_item"], k / d["n"], lo, hi, d["n"],
                    f"beam {d['beam']}, {d['budget_s']:g} s"))
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]) * 100
    err = np.array([[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]]) * 100
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.errorbar(x, y, yerr=err, fmt="o-", color=C_OURS, lw=1.5, ms=5.5, capsize=3,
                elinewidth=1.0)
    for (px, py, _, hi, n, lab) in pts:
        ax.annotate(f"{lab}\n{py*100:.1f}%, n = {n}", (px, hi * 100), textcoords="offset points",
                    xytext=(0, 4), fontsize=7.8, color="0.2", ha="center", va="bottom",
                    linespacing=1.0)
    ax.set_xscale("log"); ax.set_xlim(1.8e3, 1.15e6)
    ax.set_xticks([3e3, 1e4, 3e4, 1e5, 3e5])
    ax.set_xticklabels(["3k", "10k", "30k", "100k", "300k"]); ax.minorticks_off()
    ax.set_ylim(-3, 104)
    ax.set_xlabel("candidate strings parsed per item (log scale)")
    ax.set_ylabel("truth reachable, $k$ = 2 (%)")
    fig.savefig(f"{OUT}/fig_twoedit_cost.pdf")
    plt.close(fig)
    print("  fig_twoedit_cost")


def _pct1(k, n):
    """k/n as a percentage, rounded half-up to one decimal like the paper."""
    from decimal import Decimal, ROUND_HALF_UP
    return str((Decimal(k) * 100 / Decimal(n)).quantize(Decimal("0.1"), ROUND_HALF_UP))


def fig_generator_ranker():
    """Exp 9: the 2x2 as an interaction plot; crossing lines are the finding."""
    cells = {("LSTM", "LSTM"): "GENDIST_ours", ("LSTM", "Transformer"): "GENDIST_A_tlm",
             ("Transformer", "LSTM"): "GENDIST_B_lstm",
             ("Transformer", "Transformer"): "GENDIST_B_tlm"}
    gens = ["LSTM", "Transformer"]
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    for ranker, c, m, dx in (("LSTM", C_OURS, "o", -0.03), ("Transformer", C_TLM, "s", 0.03)):
        ys, lo, hi, lab = [], [], [], []
        for g in gens:
            a = agg(cells[(g, ranker)])
            k = round(a["exact_recovery"] * a["n"])
            l, h = wilson(k, a["n"])
            ys.append(k / a["n"] * 100); lo.append(l * 100); hi.append(h * 100)
            lab.append(_pct1(k, a["n"]))
        xs = np.arange(2) + dx
        ys = np.array(ys)
        ax.errorbar(xs, ys, yerr=[ys - np.array(lo), np.array(hi) - ys], fmt=m + "-",
                    color=c, lw=1.5, ms=6, capsize=3.5, elinewidth=1.1,
                    label=f"{ranker} ranker")
        for i, (xx, yy, tx) in enumerate(zip(xs, ys, lab)):
            ax.annotate(tx, (xx, yy), textcoords="offset points",
                        xytext=(-13, 0) if i == 0 else (13, 0), fontsize=9, color=c,
                        ha="right" if i == 0 else "left", va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["LSTM generator\n(n = 2,000)", "Transformer generator\n(n = 2,000)"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(60, 83)
    ax.set_ylabel("exact recovery (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(f"{OUT}/fig_generator_ranker.pdf")
    plt.close(fig)
    print("  fig_generator_ranker")


def _spread(m):
    """Smallest distance between non-bonded atoms, in bond lengths (higher = cleaner)."""
    xy = m.GetConformer().GetPositions()[:, :2]
    bonded = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m.GetBonds()}
    bl = np.median([np.linalg.norm(xy[i] - xy[j]) for i, j in bonded]) if bonded else 1.0
    d = [np.linalg.norm(xy[i] - xy[j]) for i in range(len(xy)) for j in range(i + 1, len(xy))
         if (i, j) not in bonded]
    return (min(d) / bl) if d else 9.0


def _best_layout(m):
    """Try RDKit's default, CoordGen and its clash-reducing sampler; keep the cleanest."""
    from rdkit.Chem import rdDepictor
    from rdkit import Chem
    best, score = None, -1.0
    for mode in ("default", "coordgen", "sampled"):
        c = Chem.Mol(m)
        rdDepictor.SetPreferCoordGen(mode == "coordgen")
        if mode == "sampled":
            rdDepictor.Compute2DCoords(c, nFlipsPerSample=3, nSample=200, sampleSeed=7,
                                       permuteDeg4Nodes=True)
        else:
            rdDepictor.Compute2DCoords(c)
        sc = _spread(c)
        if sc > score:
            best, score = c, sc
    rdDepictor.SetPreferCoordGen(False)
    return best


def _mol_png(smi, ref=None, w=2480, h=1280):
    """2D depiction as PNG. An output identical to ref reuses ref's layout so the two
    panels can be compared by eye; anything else gets its own cleanest layout."""
    import io
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    from PIL import Image
    m = Chem.MolFromSmiles(smi)
    if ref is not None and Chem.MolToSmiles(m) == Chem.MolToSmiles(ref):
        hit = m.GetSubstructMatch(ref)
        conf = Chem.Conformer(m.GetNumAtoms())
        rc = ref.GetConformer()
        for ri, mi in enumerate(hit):
            conf.SetAtomPosition(mi, rc.GetAtomPosition(ri))
        m.RemoveAllConformers(); m.AddConformer(conf)
    else:
        m = _best_layout(m)
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    # sized for print: ACS asks for lettering >= 4.5 pt and lines >= 0.5 pt, and a
    # panel ends up about 134 pt wide, so 2480 px makes 4.5 pt = 83 px, 0.5 pt = 9.3 px
    o.bondLineWidth = 12
    o.scaleBondWidth = False
    o.fixedBondLength = 250
    o.padding = 0.03
    o.minFontSize = 92
    o.maxFontSize = 104
    d.DrawMolecule(m)
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText()))


def _first(rows_e, cond):
    from rdkit import Chem
    for i, e in enumerate(rows_e):
        m = Chem.MolFromSmiles(e["ground_truth"])
        if m is not None and 12 <= m.GetNumHeavyAtoms() <= 26 and cond(e):
            return i
    raise ValueError("no item matches the selection rule")


def fig_structures():
    """Real test items as structures. Selection is a fixed rule, not a choice."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    E = rows("TEST_enumrank_domainlm_prune")
    S = rows("smiself_nostrict")
    assert all(a["corrupted"] == b["corrupted"] for a, b in zip(E, S))
    sel = [("Ring closure", _first(E, lambda e: e["category"] == "syntax_ring" and e["exact_recovery"])),
           ("Kekulisation", _first(E, lambda e: e["category"] == "semantic_kekulize" and e["exact_recovery"])),
           ("Valence", _first(E, lambda e: e["category"] == "semantic_valence" and e["exact_recovery"])),
           ("EnumRank error", _first(E, lambda e: e["valid"] and not e["exact_recovery"]))]
    fig = plt.figure(figsize=(7.0, 6.6))
    gs = fig.add_gridspec(4, 3, left=0.01, right=0.99, top=0.925, bottom=0.01,
                          hspace=0.44, wspace=0.04)
    for c, head in enumerate(["intended molecule", "EnumRank", "SmiSelf"]):
        fig.text((c + 0.5) / 3, 0.995, head, ha="center", va="top", fontsize=9,
                 fontweight="bold", color=[ "0.15", C_OURS, C_PRIOR][c])
    for r, (lab, i) in enumerate(sel):
        e, sm = E[i], S[i]
        truth = _best_layout(Chem.MolFromSmiles(e["ground_truth"]))
        cells = [(e["ground_truth"], None), (e["pred"], e), (sm["pred"] if sm["valid"] else None, sm)]
        for c, (smi, res) in enumerate(cells):
            ax = fig.add_subplot(gs[r, c])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(c > 0); sp.set_color("0.85"); sp.set_linewidth(0.6)
            if smi is None:
                ax.text(0.5, 0.5, "no valid molecule", ha="center", va="center",
                        fontsize=8, color="0.45", transform=ax.transAxes)
                continue
            ax.imshow(_mol_png(smi, ref=truth), interpolation="none")
            if res is not None:
                if res["exact_recovery"]:
                    txt, col = "identical to intended", C_OURS
                else:
                    txt, col = f"different molecule (Tanimoto {res['tanimoto']:.2f})", C_PRIOR
                ax.text(0.5, -0.03, txt, ha="center", va="top", fontsize=7, color=col,
                        transform=ax.transAxes)
        top = gs[r, 0].get_position(fig).y1
        t = fig.text(0.01, top + 0.012, f"{lab}.  Input:", fontsize=7.5, fontweight="bold",
                     va="bottom", ha="left")
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        x1 = fig.transFigure.inverted().transform((bb.x1, bb.y1))[0]
        fig.text(x1 + 0.012, top + 0.012, e["corrupted"], fontsize=7, family="monospace",
                 va="bottom", ha="left", color="0.25")
    fig.savefig(f"{OUT}/fig_structures.pdf", dpi=300)
    plt.close(fig)
    print("  fig_structures items:", [i for _, i in sel])


if __name__ == "__main__":
    which = sys.argv[1:] or ["plane", "ladder", "space", "cat", "risk",
                              "repair", "cost", "gxr", "structures"]
    if "plane" in which: fig_validity_recovery_plane()
    if "ladder" in which: fig_ranking_ladder()
    if "space" in which: fig_candidate_space()
    if "cat" in which: fig_per_category()
    if "risk" in which: fig_risk_coverage()
    if "repair" in which: fig_repair_size()
    if "cost" in which: fig_twoedit_cost()
    if "gxr" in which: fig_generator_ranker()
    if "structures" in which: fig_structures()
    print(f"figures -> {OUT}/")
