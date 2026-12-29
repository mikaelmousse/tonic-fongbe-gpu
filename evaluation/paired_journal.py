"""Paired speaker-cluster bootstrap for the journal version, computed from the hypothesis files alone.

Each run directory needs hyp_<split>.csv (columns id, speaker_id, ref, hyp), as written by training/finetune.py.
Per-utterance statistics are recomputed with evaluation.metrics.utt_stats, so stats_*.pkl files are not needed.
Run directories are searched in every root given on the command line (first match wins), so runs coming from
different Kaggle versions (e.g. a failed version recovered by hand) can be combined.

Usage: python evaluation/paired_journal.py ROOT [ROOT ...] [--B 1000] [--out results/paired_journal.json]
"""
import sys, os, json, argparse
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from evaluation.metrics import utt_stats, corpus_rates, cluster_bootstrap, RATES

B30 = 'B_inj30'
PAIRS = [
    # oracle channel vs no correction, same seed (seed also fixes the noise realisation)
    (f'{B30}_oracleT', f'{B30}_base'), (f'{B30}_oracleT_s1', f'{B30}_base_s1'), (f'{B30}_oracleT_s2', f'{B30}_base_s2'),
    ('B_inj20_oracleT', 'B_inj20_base'), ('B_inj10_oracleT', 'B_inj10_base'),
    # channels obtained without the true rate, against no correction and against the oracle
    (f'{B30}_estT', f'{B30}_base'), (f'{B30}_estT', f'{B30}_oracleT'),
    (f'{B30}_estT_s1', f'{B30}_base_s1'), (f'{B30}_estT_s1', f'{B30}_oracleT_s1'),
    ('B_inj20_estT', 'B_inj20_base'), ('B_inj20_estT', 'B_inj20_oracleT'),
    (f'{B30}_estTsym', f'{B30}_base'), (f'{B30}_estTsym', f'{B30}_estT'),
    (f'{B30}_learnHU', f'{B30}_base'), (f'{B30}_learnHU_nopen', f'{B30}_base'),
    (f'{B30}_learnHU_nopen', f'{B30}_oracleT'), (f'{B30}_learnHU_nopen', f'{B30}_learnHU'),
    (f'{B30}_learnHU_nopen_s1', f'{B30}_base_s1'), (f'{B30}_learnHU_nopen_s1', f'{B30}_oracleT_s1'),
    (f'{B30}_misT15', f'{B30}_base'), (f'{B30}_misT15', f'{B30}_oracleT'),
    (f'{B30}_misT45', f'{B30}_base'), (f'{B30}_misT45', f'{B30}_oracleT'),
    (f'{B30}_ls', f'{B30}_base'), (f'{B30}_tonic', f'{B30}_base'),
    # seed yardsticks
    (f'{B30}_base_s1', f'{B30}_base'), (f'{B30}_base_s2', f'{B30}_base'), (f'{B30}_oracleT_s1', f'{B30}_oracleT'),
    ('A_base_s1', 'A_base_s0'),
    # real labels and encoders
    ('A_tonic_s0', 'A_base_s0'), ('A_fixedT_s0', 'A_base_s0'), ('A_tonic_s1', 'A_base_s1'),
    ('C_xlsr_base', 'A_base_s0'),
    # Colab A100 runs: third seed on real labels, fixed channel seed 1, MMS encoder
    ('A_tonic_s2', 'A_base_s2'), ('A_base_s2', 'A_base_s0'), ('A_fixedT_s1', 'A_base_s1'),
    ('C_mms_base', 'A_base_s0'), ('C_mms_base', 'C_xlsr_base'),
    # 20 % injection, seed 1
    ('B_inj20_oracleT_s1', 'B_inj20_base_s1'), ('B_inj20_estT_s1', 'B_inj20_base_s1'),
    ('B_inj20_estT_s1', 'B_inj20_oracleT_s1'), ('B_inj20_base_s1', 'B_inj20_base'),
    # revised estimated channel (T-Revision style) and generalised cross-entropy, seeds 0 and 1
    (f'{B30}_estTrev', f'{B30}_base'), (f'{B30}_estTrev', f'{B30}_estT'), (f'{B30}_estTrev', f'{B30}_oracleT'),
    (f'{B30}_estTrev_s1', f'{B30}_base_s1'), (f'{B30}_estTrev_s1', f'{B30}_estT_s1'),
    (f'{B30}_estTrev_s1', f'{B30}_oracleT_s1'),
    (f'{B30}_gce', f'{B30}_base'), (f'{B30}_gce', f'{B30}_estT'),
    (f'{B30}_gce_s1', f'{B30}_base_s1'), (f'{B30}_gce_s1', f'{B30}_estT_s1'),
]
METRICS = ('SER', 'TER', 'CER', 'WER')


def find(run, roots, split):
    for r in roots:
        p = os.path.join(r, run, f'hyp_{split}.csv')
        if os.path.exists(p):
            return p
    return None


_cache = {}


def fast_paired_bootstrap(sa, sb, groups, B=1000, seed=0):
    """Same resamples as evaluation.metrics.cluster_bootstrap (same RNG calls), vectorised over speakers."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups); ug, inv = np.unique(g, return_inverse=True)
    W = np.stack([np.bincount(rng.choice(len(ug), len(ug)), minlength=len(ug)) for _ in range(B)])  # B x S
    out = {}
    for k, (e, n) in RATES.items():
        def per_spk(st, key):
            return np.bincount(inv, weights=np.array([x[key] for x in st], float), minlength=len(ug))
        ea, na, eb, nb = (per_spk(sa, e), per_spk(sa, n), per_spk(sb, e), per_spk(sb, n))
        d = 100 * (W @ ea) / np.maximum(W @ na, 1) - 100 * (W @ eb) / np.maximum(W @ nb, 1)
        out[k] = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    return out


def stats(run, roots, split):
    key = (run, split)
    if key not in _cache:
        h = pd.read_csv(find(run, roots, split), keep_default_na=False).sort_values('id').reset_index(drop=True)
        _cache[key] = ([utt_stats(r, y) for r, y in zip(h.ref, h.hyp)], h.speaker_id.values, h.id.values)
    return _cache[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('roots', nargs='+'); ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--out', default='results/paired_journal.json')
    a = ap.parse_args()
    out, single = {}, {}
    for x, y in PAIRS:
        if not all(find(r, a.roots, 'test_unseen') and find(r, a.roots, 'agree') for r in (x, y)):
            continue
        o = {}
        for split in ('test_unseen', 'agree'):
            sa, g, ia = stats(x, a.roots, split); sb, _, ib = stats(y, a.roots, split)
            assert (ia == ib).all(), f'{x} and {y} were not scored on the same utterances ({split})'
            d = fast_paired_bootstrap(sa, sb, g, B=a.B)
            ra, rb = corpus_rates(sa), corpus_rates(sb)
            single.setdefault(x, {})[split] = {k: round(ra[k], 2) for k in METRICS}
            single.setdefault(y, {})[split] = {k: round(rb[k], 2) for k in METRICS}
            o[split] = {k: [round(ra[k] - rb[k], 2), [round(c, 2) for c in d[k]]] for k in METRICS}
        out[f'{x} - {y}'] = o
        t = o['test_unseen']['TER']
        print(f'{x:28s} - {y:24s} dTER {t[0]:+.2f} [{t[1][0]:+.2f}, {t[1][1]:+.2f}]', flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'pairs': out, 'systems': single, 'B': a.B}, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
