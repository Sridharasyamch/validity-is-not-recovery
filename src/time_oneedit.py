"""Cost of the plain one-edit enumeration on the k=2 benchmark, single process:
the reference row of the two-edit cost table (parses are machine-independent,
seconds are not)."""
from __future__ import annotations
import json, os, platform, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import enumerate_repairs as ER
from ambiguity import build_vocab, one_edit_neighbours
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

rows = [json.loads(l) for l in open("data/recovery_multi/k2.jsonl")]
vocab = build_vocab(rows)
ER._init(vocab)
parses, secs = [], []
for r in rows:
    parses.append(len(one_edit_neighbours(r["corrupted"], vocab)))
    t = time.perf_counter()
    ER._enumerate(r["corrupted"])
    secs.append(time.perf_counter() - t)
out = {"n": len(rows), "vocab": len(vocab),
       "mean_parses_per_item": round(sum(parses) / len(rows), 1),
       "mean_seconds_per_item": round(sum(secs) / len(rows), 3),
       "machine": platform.machine(), "processes": 1}
json.dump(out, open("results_recovery/twoedit/oneedit_k2_cost.json", "w"), indent=2)
print(json.dumps(out))
