# Validity Is Not Recovery

Benchmark, code and per-item results for *"Validity Is Not Recovery: Constrained
Candidate Selection for Molecular String Repair."*

Generative models for molecules frequently emit SMILES strings that no chemistry
toolkit will parse, and systems that correct them are compared mainly by
**validity**, the fraction of repaired strings that parse. Validity does not show
whether the *intended* molecule was recovered.

On a leakage-controlled benchmark of 6,000 corrupted SMILES with known ground
truth (4,200 test items), a published corrector and EnumRank both reach 100%
validity, but the corrector returns the intended molecule for 1.2% of inputs and
EnumRank for 80.7%. A supervised corrector trained on 245,000 in-distribution pairs
reaches 59.4%.

## Method

Six stages, of which only one is learned:

1. **Diagnose** – RDKit parse, then sanitise, yielding an error category.
2. **Enumerate** – every string one token edit from the input.
3. **Verify** – keep those RDKit accepts; the surviving set is sound by construction.
4. **Prune** – drop edits inconsistent with the diagnosis (lossless on dev).
5. **Rank** – score survivors by chemical-language-model likelihood.
6. **Recover or abstain** – return the top candidate, or decline when unsure.

## Layout

```
src/                     all code
data/recovery/           the 6,000-item benchmark (dev 1,800 / test 4,200)
data/recovery_multi/     k = 1, 2, 3 simultaneous-edit benchmarks
data/recovery_external/  benchmark built with UnCorrupt's operators on PAPYRUS
data/recovery_gendist*/  corruptions of each generator's own outputs
data/benchmark/          real invalid SMILES harvested from a char-level generator
results_recovery/        per-item outputs and summaries for every system
```

## Splits and seeds

| Set | Files | Seed |
|---|---|---|
| Main benchmark, dev / test | `data/recovery/recovery_{dev,test}.jsonl` | 1234 |
| Multi-edit, k = 1, 2, 3 | `data/recovery_multi/k{1,2,3}.jsonl` | 909 |
| Generator-derived | `data/recovery_gendist/`, `data/recovery_gendist_B/` | 4242 |
| External (PAPYRUS) | `data/recovery_external/papyrus_ext.jsonl` | 31337 |
| Supervised-training pairs | release asset `train_pairs.jsonl.gz` (first 400,000 GuacaMol training strings) | 777 |

The LSTM generator and ranker was trained on the first 500,000 strings of the
GuacaMol training split and the Transformer on the first 600,000 (5,000 of them for
validation). No test molecule is in either set. `src/external_overlap.py` measures
the overlap of every benchmark with both.

## Reproducing

```bash
pip install -r requirements-analysis.txt   # analysis and figures (pinned)
python src/check_results.py                # checks the reported numbers against the result files
python src/figures_recovery.py             # every figure
```

`requirements.txt` is for the GPU box (vLLM, training). The checker and Figure 3 read
the candidate-set caches, and the checker reads the LSTM checkpoint, so rebuild or
download those first (see below). Put the release checkpoints at `runs/lm/best.pt`
(`lm_best.pt`), `runs/tlm/best.pt` (`tlm_best.pt`) and `runs/seq2seq_corrector.pt`.

| Table or figure | Command |
|---|---|
| Figures 1–9 | `python src/figures_recovery.py` |
| Table of Contents graphic | `python src/make_toc_graphic.py` |
| Candidate sets (Figure 3) | `python src/enumerate_repairs.py` |
| Tables 1 and 2, EnumRank | `python src/rank_domain_lm.py --cands data/recovery/cands_test.jsonl --mode mean --prune` |
| Table 2, Transformer ranker | `python src/rank_transformer_lm.py --cands data/recovery/cands_test.jsonl --mode mean --prune` |
| Tables 1 and 2, general LLM | `python src/run_enum_rank.py --cands data/recovery/cands_test.jsonl --policy lm_sum --prune` |
| Table 1, supervised corrector | `python src/train_seq2seq.py`, then `python src/infer_seq2seq.py` |
| Table 1, free LLM loop | `python src/run_recovery_llm.py --benchmark data/recovery/recovery_test.jsonl --condition iterative_rich --k 5 --select min_edit --seed 0 --model Qwen2.5-14B-Instruct` |
| Table 1, SmiSelf | `python src/run_smiself.py --strict 0 --out_tag smiself_nostrict` (and `--strict 1 --out_tag smiself`) |
| Table 1, rule-based and SELFIES | `python src/run_recovery.py --benchmark data/recovery/recovery_test.jsonl --method rule` |
| Table 3, examples | `python src/show_examples.py` |
| Table 4, real failures | `python src/run_realfail.py`; `python src/run_smiself.py --strict 0 --realfail --out_tag REALFAIL_smiself_nostrict` |
| Table 5, multi-edit | `python src/corrupt_multi.py --k 2`, then `src/enumerate_repairs.py` |
| Table 6, two-edit cost | `python src/enumerate_repairs2.py`; `python src/time_oneedit.py` |
| Table 7, external benchmark | `python src/corrupt_external.py`; `python src/external_overlap.py` |
| Table 8, generator and ranker | `src/transformer_lm.py`, then the two ranking scripts |
| Table 9, significance | `python src/recovery_analysis.py` |

## Not in this repository

| | Why | How to obtain |
|---|---|---|
| GuacaMol corpora | publicly distributed | [GuacaMol](https://github.com/BenevolentAI/guacamol) |
| Candidate-set caches (~195 MB) | regenerable | `src/enumerate_repairs.py` |
| Supervised-training pairs (71 MB) | size | release asset `train_pairs.jsonl.gz` |
| Model checkpoints (~128 MB) | size | release assets |
| SmiSelf / UnCorrupt | third-party | clone into `third_party/`, then set `SMISELF_PATH` / `UNCORRUPT_PATH` |

## Scope

This is a precise repair mechanism, not a general molecule reconstructor. It is
near-complete for single-token corruptions (99.79% candidate coverage) and of
almost no use when two errors coincide (0.50%). Roughly 29% of the external
benchmark lies beyond edit-bounded enumeration altogether. Where the method
cannot answer, it returns the input unchanged rather than guessing.

## Licence

MIT. See `LICENSE`.
