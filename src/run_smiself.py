"""Run SmiSelf (Tao et al., EMNLP 2025) on the recovery benchmark and on the real
generator failures, with its encoder's `strict` flag on (default) or off.

strict=True raises EncoderError for any string that breaks a valence limit, so it
returns nothing for those inputs. strict=False encodes them anyway and lets the
decoder drop the bonds that do not fit. Both are reported in the paper.

  git clone https://github.com/wentao228/SmiSelf third_party/SmiSelf
  python src/run_smiself.py --strict 1 --out_tag smiself
  python src/run_smiself.py --strict 0 --out_tag smiself_nostrict
  python src/run_smiself.py --strict 1 --realfail --out_tag REALFAIL_smiself
"""
from __future__ import annotations
import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.dirname(__file__))
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import metrics as M
import recovery_metrics as RM

sys.path.insert(0, os.environ.get("SMISELF_PATH", "third_party/SmiSelf"))
import smiself


def repair(smi, strict):
    try:
        return smiself.decoder(smiself.encoder(smi, strict=strict))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/recovery/recovery_test.jsonl")
    ap.add_argument("--realfail_src", default="results_recovery/REALFAIL_ours.jsonl",
                    help="any file listing the real failures (corrupted, category)")
    ap.add_argument("--realfail", action="store_true")
    ap.add_argument("--strict", type=int, default=1)
    ap.add_argument("--mcs_n", type=int, default=400)
    ap.add_argument("--out_dir", default="results_recovery")
    ap.add_argument("--out_tag", required=True)
    args = ap.parse_args()
    strict = bool(args.strict)

    recs = []
    if args.realfail:
        for r in (json.loads(l) for l in open(args.realfail_src) if l.strip()):
            p = repair(r["corrupted"], strict)
            ok = bool(p) and Chem.MolFromSmiles(p) is not None
            canon = Chem.MolToSmiles(Chem.MolFromSmiles(p)) if ok else None
            recs.append({"corrupted": r["corrupted"], "category": r["category"],
                         "pred": p if ok else None, "valid": ok,
                         "edit": M.token_edit_distance(r["corrupted"], p) if ok else None,
                         "edit_canonical": M.token_edit_distance(r["corrupted"], canon) if ok else None})
        e = [r["edit"] for r in recs if r["valid"]]
        ec = [r["edit_canonical"] for r in recs if r["valid"]]
        agg = {"n": len(recs), "strict": strict, "yield": round(len(e) / len(recs), 4),
               "median_edit": statistics.median(e), "mean_edit": round(statistics.mean(e), 3),
               "median_edit_canonical": statistics.median(ec),
               "mean_edit_canonical": round(statistics.mean(ec), 3)}
    else:
        rows = [json.loads(l) for l in open(args.benchmark) if l.strip()]
        for i, r in enumerate(rows):
            p = repair(r["corrupted"], strict)
            recs.append({"ground_truth": r["ground_truth"], "corrupted": r["corrupted"],
                         "category": r["observed_category"], "pred": p,
                         **RM.score(r["ground_truth"], p, with_mcs=(i < args.mcs_n))})
        agg = RM.aggregate(recs)
        agg["method"] = args.out_tag
        agg["strict"] = strict
        agg["per_category"] = {}
        for c in sorted({r["category"] for r in recs}):
            a = RM.aggregate([r for r in recs if r["category"] == c])
            agg["per_category"][c] = {k: a[k] for k in ("n", "validity", "exact_recovery",
                                                        "tanimoto_given_valid")}
    with open(f"{args.out_dir}/{args.out_tag}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(agg, open(f"{args.out_dir}/{args.out_tag}.summary.json", "w"), indent=2)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
