"""Aggregate experiments: corpus metrics with speaker-cluster bootstrap CIs, paired differences,
error breakdown, tone confusion, agreement-based tone scores. Writes results/summary.json + tables."""
import sys, os, json, glob, collections, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.metrics import corpus_rates, cluster_bootstrap
from evaluation.agree_eval import agree_eval

def load(name, split):
    st = pd.read_pickle(f'experiments/{name}/stats_{split}.pkl')
    h = pd.read_csv(f'experiments/{name}/hyp_{split}.csv')
    return st, h.speaker_id.values

def main(names, ref):
    out = {}
    for n in names:
        if not os.path.exists(f'experiments/{n}/results.json'): continue
        R = json.load(open(f'experiments/{n}/results.json')); o = {'params_M': R['params_M'], 'best_epoch': R['best_epoch']}
        for split in ['test_unseen', 'agree']:
            st, g = load(n, split)
            r = corpus_rates(st); ci = cluster_bootstrap(st, g, B=500)
            o[split] = {k: [round(r[k], 2), [round(c, 2) for c in ci[k]]] for k in r}
            s = collections.Counter()
            for x in st: s.update({k: x[k] for k in ('ser_s', 'ser_d', 'ser_i', 'ser_n', 'wer_s', 'wer_d', 'wer_i', 'wer_n')})
            o[split]['SER_SDI'] = [round(100 * s[k] / s['ser_n'], 2) for k in ('ser_s', 'ser_d', 'ser_i')]
            o[split]['WER_SDI'] = [round(100 * s[k] / s['wer_n'], 2) for k in ('wer_s', 'wer_d', 'wer_i')]
            conf = collections.Counter()
            for x in st: conf.update(x['conf'])
            o[split]['tone_conf'] = {f'{a}>{b}': v for (a, b), v in sorted(conf.items())}
            if n != ref and os.path.exists(f'experiments/{ref}/stats_{split}.pkl'):
                st0, _ = load(ref, split)
                d = cluster_bootstrap(st, g, B=500, paired=st0)
                o[split]['diff_vs_' + ref] = {k: [round(r[k] - corpus_rates(st0)[k], 2), [round(c, 2) for c in d[k]]] for k in d}
        a, _ = agree_eval(f'experiments/{n}/hyp_agree.csv', B=500)
        o['agree_tone'] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.items()}
        out[n] = o
        print(n, 'test SER', o['test_unseen']['SER'], 'TER', o['test_unseen']['TER'], 'TER_agreed', o['agree_tone']['TER_agreed'], flush=True)
    json.dump(out, open('results/summary.json', 'w'), indent=1, ensure_ascii=False)

if __name__ == '__main__':
    main(sys.argv[2].split(','), sys.argv[1])
