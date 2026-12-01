"""Overlap between each benchmark and the ranker's training corpus, and the external
(PAPYRUS) results split by it.

PAPYRUS and GuacaMol both draw on ChEMBL, so an external molecule is not
automatically one the ranker has never seen. Every figure here compares canonical
SMILES against the full GuacaMol training split.
"""
from __future__ import annotations
import json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")


def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def rows(f):
    return [json.loads(l) for l in open(f) if l.strip()]


def stats(x):
    ans = [o for o in x if o["valid"]]
    reach = [o for o in x if o["truth_in_candidates"]]
    miss = [o for o in x if not o["truth_in_candidates"]]
    ex = lambda z: sum(bool(o["exact_recovery"]) for o in z)
    return {"n": len(x), "reachable": len(reach), "answered": len(ans),
            "exact": ex(x), "exact_answered": ex(ans), "exact_reachable": ex(reach),
            "exact_unreachable": ex(miss), "unreachable": len(miss),
            "tanimoto_given_valid": sum(o["tanimoto"] for o in ans) / len(ans),
            "scaffold_given_valid": sum(bool(o["scaffold_match"]) for o in ans) / len(ans)}


def main():
    lines = [l.split()[0] for l in open("data/guacamol_train.smiles") if l.strip()]
    with Pool(4) as p:
        cans = list(p.imap(canon, lines, chunksize=5000))
    train = set(cans) - {None}
    # the LSTM ranker was trained on the first 500,000 strings, at most 120 characters
    lstm = {c for c, l in zip(cans[:500000], lines[:500000]) if c and len(l) <= 120}
    # the Transformer used the first 600,000 strings of at most 158 characters,
    # the first 5,000 of them for validation
    short = [c for c, l in zip(cans, lines) if len(l) <= 158][:600000]
    tlm = set(short[5000:]) - {None}
    ext = rows("data/recovery_external/papyrus_ext.jsonl")
    ours = rows("results_recovery/EXT_papyrus_ours.jsonl")
    assert all(a["corrupted"] == b["corrupted"] for a, b in zip(ext, ours)) and len(ext) == len(ours)
    seen = [o for a, o in zip(ext, ours) if canon(a["ground_truth"]) in train]
    unseen = [o for a, o in zip(ext, ours) if canon(a["ground_truth"]) not in train]
    trained = [o for a, o in zip(ext, ours) if canon(a["ground_truth"]) in lstm]
    held = [o for a, o in zip(ext, ours)
            if canon(a["ground_truth"]) in train and canon(a["ground_truth"]) not in lstm]
    out = {"train_unique_canonical": len(train), "lstm_unique_canonical": len(lstm),
           "external": {"all": stats(ours), "in_split": stats(seen), "outside_split": stats(unseen),
                        "lstm_trained_on": stats(trained), "in_split_not_trained_on": stats(held)}}
    for name, f in (("main_test", "data/recovery/recovery_test.jsonl"),
                    ("main_dev", "data/recovery/recovery_dev.jsonl"),
                    ("k1", "data/recovery_multi/k1.jsonl"),
                    ("gendist_lstm", "data/recovery_gendist/gendist.jsonl"),
                    ("gendist_transformer", "data/recovery_gendist_B/gendistB.jsonl")):
        r = rows(f)
        out[name] = {"n": len(r), "in_split": sum(canon(x["ground_truth"]) in train for x in r),
                     "lstm_trained_on": sum(canon(x["ground_truth"]) in lstm for x in r),
                     "transformer_trained_on": sum(canon(x["ground_truth"]) in tlm for x in r)}
    json.dump(out, open("results_recovery/TRAIN_overlap.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
