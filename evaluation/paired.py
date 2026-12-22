"""Paired speaker-cluster bootstrap differences (system - reference) for the comparisons of the paper.

Both systems are scored on the same speaker resamples, so the CI is that of the paired difference.
Pairs whose runs are missing (not finished yet) are skipped. Writes results/paired.json.
Usage: python evaluation/paired.py [B]
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.metrics import corpus_rates, cluster_bootstrap
from evaluation.report import load

PAIRS = [('A_tonic_s0', 'A_base_s0'), ('A_fixedT_s0', 'A_base_s0'), ('A_tonic_s1', 'A_base_s1'),
         ('A_base_s1', 'A_base_s0')]
for r in (10, 20, 30):
    PAIRS += [(f'B_inj{r}_tonic', f'B_inj{r}_base'), (f'B_inj{r}_oracleT', f'B_inj{r}_base'),
              (f'B_inj{r}_oracleT', f'B_inj{r}_tonic')]
    for s in (1, 2):
        PAIRS += [(f'B_inj{r}_oracleT_s{s}', f'B_inj{r}_base_s{s}')]


def main(B=1000):
    out = {}
    for a, b in PAIRS:
        if not all(os.path.exists(f'experiments/{x}/stats_test_unseen.pkl') for x in (a, b)):
            continue
        o = {}
        for split in ['test_unseen', 'agree']:
            st, g = load(a, split); st0, _ = load(b, split)
            d = cluster_bootstrap(st, g, B=B, paired=st0)
            r, r0 = corpus_rates(st), corpus_rates(st0)
            o[split] = {k: [round(r[k] - r0[k], 2), [round(c, 2) for c in d[k]]] for k in ('SER', 'TER', 'CER', 'WER')}
        out[f'{a} - {b}'] = o
        print(f'{a} - {b}', json.dumps(o), flush=True)
    os.makedirs('results', exist_ok=True)
    json.dump(out, open('results/paired.json', 'w'), indent=1)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
