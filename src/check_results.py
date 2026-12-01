"""Check the numbers reported in the paper against the raw result files.

Each line gives a reported value, the value recomputed from results_recovery/ or data/,
and a small tolerance for rounding. Needs the candidate-set caches
(src/enumerate_repairs.py) and the LSTM checkpoint in runs/lm/best.pt.
"""
from __future__ import annotations
import json, os, re, sys
R = 'results_recovery'
fails, checks = ([], 0)

def summ(tag):
    return json.load(open(f'{R}/{tag}.summary.json'))

def check(label, claimed, actual, tol=0.05):
    global checks
    checks += 1
    if actual is None:
        fails.append(f'{label}: no actual value')
        return
    if abs(claimed - actual) > tol:
        fails.append(f'{label}: reported {claimed}, result files give {actual:.4f}')
rows = [('ours', 'TEST_enumrank_domainlm_prune', 100.0, 80.7, 0.937, 84.7), ('supervised', 'TEST_seq2seq_supervised', 74.8, 59.4, 0.946, 84.1), ('llm rank', 'TEST_enumrank_llm_prune', 100.0, 50.2, 0.805, 57.9), ('shortest', 'TEST_enum_shortest', 100.0, 23.1, 0.683, 28.5), ('free loop', 'TEST_looprich_k5_minedit_s0', 47.7, 13.8, 0.66, 34.9), ('uniform', 'TEST_enum_uniform', 100.0, 13.6, 0.629, 19.7), ('smiself', 'smiself', 86.6, 1.2, 0.356, 3.4), ('smiself, strict check off', 'smiself_nostrict', 100.0, 1.2, 0.344, 3.5)]
for lab, tag, v, e, t, sc in rows:
    a = summ(tag)
    check(f'{lab} validity', v, a['validity'] * 100, 0.06)
    check(f'{lab} exact', e, a['exact_recovery'] * 100, 0.06)
    check(f'{lab} tanimoto', t, a['tanimoto_given_valid'], 0.0006)
    check(f'{lab} scaffold', sc, a['scaffold_match_given_valid'] * 100, 0.06)
for lab, tag, v, e in [('nofb', 'TEST_nofb_k1', 23.4, 8.9), ('fb', 'TEST_fb_k1', 27.0, 11.7), ('loop k1', 'TEST_looprich_k1', 37.4, 12.1)]:
    a = summ(tag)
    check(f'{lab} validity', v, a['validity'] * 100, 0.06)
    check(f'{lab} exact', e, a['exact_recovery'] * 100, 0.06)
c = [json.loads(l) for l in open('data/recovery/cands_test.jsonl')]
n = len(c)
ceil = sum((1 for r in c if r.get('truth_in_candidates'))) / n
sizes = sorted((len(r['candidates']) for r in c))
unif = sum((1.0 / max(len(r['candidates']), 1) for r in c if r.get('truth_in_candidates'))) / n
check('ceiling', 99.79, ceil * 100, 0.006)
check('median cands', 50, sizes[n // 2], 0.5)
check('mean cands', 75.9, sum(sizes) / n, 0.06)
check('uniform expected', 12.7, unif * 100, 0.06)
pc = summ('TEST_enumrank_domainlm_prune')['per_category']
for cat, val in [('semantic_kekulize', 67.5), ('syntax_ring', 93.1), ('semantic_valence', 87.4)]:
    check(f'percat {cat}', val, pc[cat]['exact_recovery'] * 100, 0.06)
rr = [json.loads(l) for l in open(f'{R}/TEST_enumrank_domainlm_prune.jsonl')]
sc = sorted([(r['margin'], r['exact_recovery']) for r in rr if r.get('margin') is not None], key=lambda t: -t[0])
for frac, claimed in ((0.5, 96.4), (0.3, 99.2), (0.2, 99.7)):
    k = max(1, int(len(sc) * frac))
    check(f'abstain@{int(frac * 100)}', claimed, sum((1 for _, h in sc[:k] if h)) / k * 100, 0.06)
loo = json.load(open(f'{R}/CONTAMINATION_LOO.json'))
worst = max((abs(v['delta_pp']) for v in loo.values()))
check('contamination max delta', 0.02, worst, 0.005)
rf = json.load(open(f'{R}/REALFAIL_ours.summary.json'))
check('realfail coverage', 91.5, rf['coverage'] * 100, 0.06)
check('realfail yield', 91.5, rf['yield'] * 100, 0.06)
ss = json.load(open(f'{R}/REALFAIL_smiself.summary.json'))
check('smiself realfail yield', 90.9, ss['yield'] * 100, 0.06)
ed = json.load(open(f'{R}/REALFAIL_edits.json'))
check('ours repair median', 1, ed['ours_witness_median'], 0.001)
check('ours repair mean', 1.0, ed['ours_witness_mean'], 0.006)
check('smiself repair median', 21, ed['smiself_median'], 0.001)
check('smiself repair mean', 21.47, ed['smiself_mean'], 0.006)
gd = summ('GENDIST_ours')
check('gendist exact', 78.9, gd['exact_recovery'] * 100, 0.06)
check('gendist validity', 99.9, gd['validity'] * 100, 0.06)
gr = json.load(open(f'{R}/GENDIST_reference.json'))
check('gendist ceiling', 99.7, gr['ceiling'] * 100, 0.06)
check('gendist median cands', 47, gr['median_cands'], 0.5)
check('gendist uniform', 12.5, gr['uniform_expected'] * 100, 0.06)
import torch as _torch
_st = json.load(open('data/recovery/stats.json'))
_tm = _st['target_mix']
for _k, _v in [('semantic_kekulize', 45.2), ('syntax_ring', 31.3), ('semantic_valence', 11.3), ('syntax_other', 5.4), ('syntax_parens', 3.7), ('syntax_brackets', 3.1)]:
    check(f'target mix {_k}', _v, _tm[_k] * 100, 0.06)
_obs = _st['observed_category_distribution']
_tot = sum(_obs.values())
for _k, _v in [('semantic_kekulize', 45.8), ('syntax_ring', 32.7), ('semantic_valence', 11.9), ('syntax_other', 5.6), ('syntax_parens', 3.6), ('syntax_brackets', 0.5)]:
    check(f'realised mix {_k}', _v, _obs[_k] / _tot * 100, 0.06)
check('category agreement', 99.6, _st['operator_hit_intended_category_pct'], 0.06)
_ck = _torch.load('runs/lm/best.pt', map_location='cpu', weights_only=False)
_np = sum((v.numel() for v in _ck['model'].values()))
check('ranker params (M)', 12.2, _np / 1000000.0, 0.05)
assert _np / 14700000000.0 * 100 < 0.1, 'ranker param fraction must be under 0.1%'
sys.path.insert(0, 'src')
import edit_ops as _EO
_kek = [r for r in c if r.get('category') == 'semantic_kekulize']
_before = sorted((len(r['candidates']) for r in _kek))
_after = sorted((len(_EO.prune(r['corrupted'], r['candidates'], r['witness'], r.get('category'))[0]) for r in _kek))
check('kekulize median before prune', 117, _before[len(_before) // 2], 0.5)
check('kekulize median after prune', 112, _after[len(_after) // 2], 0.5)
_pcu = {}
for r in c:
    a = _pcu.setdefault(r.get('category'), [0, 0.0])
    a[0] += 1
    if r.get('truth_in_candidates'):
        a[1] += 1.0 / max(len(r['candidates']), 1)
for _k, _v in [('syntax_ring', 31.0), ('semantic_valence', 7.5), ('semantic_kekulize', 0.9)]:
    check(f'uniform {_k}', _v, _pcu[_k][1] / _pcu[_k][0] * 100, 0.06)
check('coverage residual', 0.21, 100 - ceil * 100, 0.006)
_brk = [r for r in c if r.get('category') == 'syntax_brackets']
check('bracket ceiling', 52.6, sum((1 for r in _brk if r.get('truth_in_candidates'))) / len(_brk) * 100, 0.06)
import re as _re
for _k, _cov, _empty in [(1, 99.67, 0), (2, 0.5, 324), (3, 0.0, 536)]:
    _c = [json.loads(l) for l in open(f'data/recovery_multi/cands_k{_k}.jsonl')]
    _n = len(_c)
    check(f'k={_k} coverage', _cov, sum((1 for r in _c if r.get('truth_in_candidates'))) / _n * 100, 0.006)
    check(f'k={_k} empty sets', _empty, sum((1 for r in _c if not r['candidates'])), 0.5)
_k1 = summ('MULTI_k1_ours')
check('k=1 replication validity', 100.0, _k1['validity'] * 100, 0.06)
check('k=1 replication exact', 80.0, _k1['exact_recovery'] * 100, 0.06)
_ex = summ('EXT_papyrus_ours')
check('external validity', 84.5, _ex['validity'] * 100, 0.06)
check('external exact', 60.42, _ex['exact_recovery'] * 100, 0.06)
check('external tanimoto', 0.888, _ex['tanimoto_given_valid'], 0.0006)
_exc = json.load(open(f'{R}/EXT_conditional.json'))
check('external answered', 84.5, _exc['answered_frac'] * 100, 0.06)
check('external recovery|answered', 71.5, _exc['recovery_given_answered'] * 100, 0.06)
check('external reachable', 69.08, _exc['reachable_frac'] * 100, 0.06)
check('external recovery|reachable', 87.45, _exc['recovery_given_reachable'] * 100, 0.06)
assert _exc['recovery_given_unreachable'] == 0.0, 'recovery on unreachable items must be exactly 0 (enumeration soundness)'
_exs = json.load(open('data/recovery_external/papyrus_ext.stats.json'))
check('external n', 1200, _exs['n'], 0.5)
check('external median true edit', 5, _exs['median_true_token_edit'], 0.5)
check('external fragment-graft frac', 11.08, _exs['fragment_grafted_frac'] * 100, 0.06)
_rung = summ('TEST_enumrank_tlm_prune')
check('transformer rung validity', 100.0, _rung['validity'] * 100, 0.06)
check('transformer rung exact', 75.43, _rung['exact_recovery'] * 100, 0.06)
for _tag, _lab, _v in [('GENDIST_ours', 'genA x lstm', 78.85), ('GENDIST_A_tlm', 'genA x tlm', 73.1), ('GENDIST_B_lstm', 'genB x lstm', 64.95), ('GENDIST_B_tlm', 'genB x tlm', 73.75)]:
    _a = summ(_tag)
    check(f'2x2 {_lab}', _v, _a['exact_recovery'] * 100, 0.06)
    assert _a['validity'] >= 0.998, f'{_lab}: enumeration must keep validity ~1'
_m = (summ('GENDIST_ours')['exact_recovery'] + summ('GENDIST_B_tlm')['exact_recovery']) / 2
_x = (summ('GENDIST_A_tlm')['exact_recovery'] + summ('GENDIST_B_lstm')['exact_recovery']) / 2
check('matched mean', 76.3, _m * 100, 0.06)
check('mismatched mean', 69.03, _x * 100, 0.06)
check('matched advantage (pp)', 7.27, (_m - _x) * 100, 0.06)
assert _m > _x, 'matched-prior advantage must be positive'
_gb = json.load(open('data/recovery_gendist_B/cands_gendistB.summary.json'))
check('genB coverage', 99.8, _gb['truth_in_candidates'] * 100, 0.06)
check('genB median cands', 44, _gb['median_candidates'], 0.5)
_ga = json.load(open('data/recovery/cands_gendist.summary.json'))
check('genA coverage', 99.7, _ga['truth_in_candidates'] * 100, 0.06)
_e2 = json.load(open('data/recovery_external/cands2_uncovered.summary.json'))
check('external 2-edit reach', 5.0, _e2['truth_in_candidates'] * 100, 0.06)
check('external 2-edit parses', 122545.9, _e2['mean_parses_per_item'], 1.0)
import re as _re2, os as _os2
for _f, _cov, _par, _sec in [('cands2_k2_probe', 5.0, 28062.5, 4.424), ('cands2_k2_mid', 30.0, 117818.9, 15.32), ('cands2_k2_generous', 58.3, 437774.2, 60.316)]:
    _d = json.load(open(f'{R}/twoedit/{_f}.summary.json'))
    check(f'2edit {_f} coverage', _cov, _d['truth_in_candidates'] * 100, 0.06)
    check(f'2edit {_f} parses', _par, _d['mean_parses_per_item'], 1.0)
    check(f'2edit {_f} seconds', _sec, _d['mean_seconds_per_item'], 0.01)
_ab = [json.loads(l) for l in open(f'{R}/TEST_enumrank_domainlm_prune.jsonl')]
_withm = [r for r in _ab if r.get('margin') is not None]
check('abstention denominator', 3881, len(_withm), 0.5)
check('abstention as frac of full split', 46.2, int(len(_withm) * 0.5) / len(_ab) * 100, 0.1)
_gt = json.load(open(f'{R}/generator_temperature.json'))
for _t, _v in [('1.0', 93.3), ('1.2', 85.3), ('1.5', 64.1)]:
    check(f'generator validity T={_t}', _v, _gt[_t]['validity'] * 100, 0.06)
_c2 = [json.loads(l) for l in open('data/recovery_multi/cands_k2.jsonl')]
_ne2 = [r for r in _c2 if r['candidates']]
check('k=2 non-empty candidate sets', 276, len(_ne2), 0.5)
check('k=2 non-empty sets containing the intended molecule', 3, sum((1 for r in _ne2 if r.get('truth_in_candidates'))), 0.5)
from decimal import Decimal as _D, ROUND_HALF_UP as _HU

def _wilson(k, n, z=1.96):
    import math
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f'{(c - h) * 100:.1f}--{(c + h) * 100:.1f}'
import os as _os3
_sd, _sn = (summ('smiself'), summ('smiself_nostrict'))
_rd = [json.loads(l) for l in open(f'{R}/smiself.jsonl')]
_rn = [json.loads(l) for l in open(f'{R}/smiself_nostrict.jsonl')]
check('smiself off: valid items', 4200, sum((bool(r['valid']) for r in _rn)), 0.5)
check('smiself default: valid items', 3635, sum((bool(r['valid']) for r in _rd)), 0.5)
check('smiself exact items', 49, sum((bool(r['exact_recovery']) for r in _rn)), 0.5)
assert all((a['exact_recovery'] == b['exact_recovery'] for a, b in zip(_rd, _rn))), 'both SmiSelf settings must recover the same items'
check('smiself default refusals, valence', 509, sum((1 for r in _rd if not r['valid'] and r['category'] == 'semantic_valence')), 0.5)
check('smiself default refusals, syntax', 56, sum((1 for r in _rd if not r['valid'] and r['category'].startswith('syntax'))), 0.5)
check('smiself V/R off', 85.7, 4200 / 49, 0.05)
check('smiself V/R default', 74.2, 3635 / 49, 0.05)
check('ours/smiself recovery ratio ~70', 69.1, sum((r['exact_recovery'] for r in rr)) / 49, 0.3)
_P = ['TEST_enumrank_domainlm_prune', 'TEST_seq2seq_supervised', 'TEST_enumrank_llm_prune', 'TEST_enum_shortest', 'TEST_looprich_k5_minedit_s0', 'TEST_enum_uniform', 'smiself_nostrict', 'rule', 'selfies_vanilla', 'identity']
import numpy as _np2
check('validity-recovery Pearson over ten systems', 0.57, float(_np2.corrcoef([[summ(t)['validity'] for t in _P], [summ(t)['exact_recovery'] for t in _P]])[0, 1]), 0.005)
for _t, _y, _m, _a, _mc, _ac in (('REALFAIL_smiself', 90.9, 21, 21.465, 23, 24.934), ('REALFAIL_smiself_nostrict', 99.5, 21, 21.837, 23, 24.679)):
    _d = summ(_t)
    check(f'{_t} yield', _y, _d['yield'] * 100, 0.06)
    check(f'{_t} median', _m, _d['median_edit'], 0.01)
    check(f'{_t} mean', _a, _d['mean_edit'], 0.001)
    check(f'{_t} canonical median', _mc, _d['median_edit_canonical'], 0.01)
    check(f'{_t} canonical mean', _ac, _d['mean_edit_canonical'], 0.001)
import statistics as _stt
_oe = [r['edit'] for r in (json.loads(l) for l in open(f'{R}/REALFAIL_ours.jsonl')) if r['edit'] is not None]
check('ours canonical median', 2, _stt.median(_oe), 0.01)
check('ours canonical mean', 9.83, _stt.mean(_oe), 0.006)
check('ours repairs returned', 3667, len(_oe), 0.5)
_ov = json.load(open(f'{R}/TRAIN_overlap.json'))
check('train split, unique canonical', 1272851, _ov['train_unique_canonical'], 0.5)
check('test molecules trained on', 0, _ov['main_test']['lstm_trained_on'], 0.1)
check('test molecules trained on, Transformer', 0, _ov['main_test']['transformer_trained_on'], 0.1)
check('test molecules in the split', 1, _ov['main_test']['in_split'], 0.1)
check('k=1 molecules trained on', 1, _ov['k1']['lstm_trained_on'], 0.1)
check('generator molecules trained on', 16, _ov['gendist_lstm']['lstm_trained_on'], 0.1)
for _k, _n, _re, _an, _ra, _exx, _tn, _sc2, _rr2 in (('all', 1200, 69.1, 84.5, 71.5, 60.4, 0.888, 77.4, 87.5), ('lstm_trained_on', 279, 72.0, 85.7, 77.8, 66.7, 0.913, 81.6, 92.5), ('in_split_not_trained_on', 412, 67.5, 83.5, 73.0, 60.9, 0.892, 78.5, 90.3), ('outside_split', 509, 68.8, 84.7, 66.8, 56.6, 0.872, 74.2, 82.3)):
    _v = _ov['external'][_k]
    check(f'ext {_k} n', _n, _v['n'], 0.1)
    check(f'ext {_k} reachable', _re, 100 * _v['reachable'] / _v['n'], 0.051)
    check(f'ext {_k} answered', _an, 100 * _v['answered'] / _v['n'], 0.051)
    check(f'ext {_k} rec|ans', _ra, 100 * _v['exact'] / _v['answered'], 0.051)
    check(f'ext {_k} exact', _exx, 100 * _v['exact'] / _v['n'], 0.051)
    check(f'ext {_k} tanimoto', _tn, _v['tanimoto_given_valid'], 0.0006)
    check(f'ext {_k} scaffold', _sc2, 100 * _v['scaffold_given_valid'], 0.051)
    check(f'ext {_k} rec|reach', _rr2, 100 * _v['exact_reachable'] / _v['reachable'], 0.051)
    assert _v['exact_unreachable'] == 0
check('ext outside: recovered of reachable', 288, _ov['external']['outside_split']['exact_reachable'], 0.1)
check('ext outside: reachable', 350, _ov['external']['outside_split']['reachable'], 0.1)
_c1 = json.load(open(f'{R}/twoedit/oneedit_k2_cost.json'))
check('one-edit parses', 4285, _c1['mean_parses_per_item'], 0.5)
check('one-edit seconds', 0.41, _c1['mean_seconds_per_item'], 0.006)
check('two-edit/one-edit parses ~100', 102, 437774.2 / _c1['mean_parses_per_item'], 1.0)
check('two-edit/one-edit seconds ~150', 147, 60.316 / _c1['mean_seconds_per_item'], 2.0)
check('complete two-edit parses (1e7)', 1.8, _c1['mean_parses_per_item'] ** 2 / 10000000.0, 0.05)
check('complete two-edit minutes ~30', 29.4, _c1['mean_parses_per_item'] * _c1['mean_seconds_per_item'] / 60, 1.0)
for _t, _k in (('GENDIST_ours', 1997), ('GENDIST_A_tlm', 1997), ('GENDIST_B_lstm', 1999), ('GENDIST_B_tlm', 1999)):
    check(f'{_t} valid items', _k, sum((bool(json.loads(l)['valid']) for l in open(f'{R}/{_t}.jsonl'))), 0.1)
import subprocess as _sp
assert 'S = rows("smiself_nostrict")' in open('src/figures_recovery.py').read()
print(f'checked {checks} reported numbers')
if fails:
    print('MISMATCHES:')
    for f in fails:
        print('  -', f)
    sys.exit(1)
print('all reported numbers match the result files')
