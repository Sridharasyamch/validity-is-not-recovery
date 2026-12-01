"""Print the rows of the examples table (input, output, truth, candidate-set size)
from the per-item results."""
import json

INPUTS = ["COc1cccc(CNC(=O)c2cc3ccc(-c4ccnc(N)c4)cc3[nH]2)1",
          "CCN(CC)Cc1c(O)c(Cl)ccc(C)cc(=O)oc12",
          "CC1=CC23OC2(CC(C)(C)C3=O)C(C)CFC1O",
          "CSc1ccc(Oc2ccncc2CN(C)Ccc1Cl",
          "Cc1cc(C)cc(NC(==S)N2CCC(C(=O)c3ccc(F)cc3)CC2)c1"]
rows = {r["corrupted"]: r for r in map(json.loads, open("results_recovery/TEST_enumrank_domainlm_prune.jsonl"))}
for s in INPUTS:
    r = rows[s]
    print(r["category"], "|C| =", r["n_cands"])
    print("  in   ", s)
    print("  out  ", r["pred"])
    print("  truth", r["ground_truth"])
