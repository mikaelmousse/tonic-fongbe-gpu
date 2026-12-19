"""Tone evaluation against inter-annotator agreement (agree split).

Every utterance of the `agree` split shares its toneless text with >= 1 other, independently
transcribed recording. For a TBU position k of a group, the position is *agreed* when all
references of the group carry the same tone, *contested* otherwise.
For each hypothesis, base syllables are aligned to the utterance's reference (Levenshtein);
on segmental hits we score:
  TER_agreed   = tone errors on agreed positions / agreed hits  (error against a consensus label)
  TER_contested_any = share of contested hits whose tone matches NONE of the group's variants
  maj_rate     = share of contested hits matching the majority variant (ties excluded)
"""
import sys, os, json, collections, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.text import syllabify, strip_tones
from evaluation.metrics import lev_ops


def tbus(text):
    return [x for w in syllabify(text) for x in w]


def agree_eval(hyp_csv, B=1000, seed=0):
    h = pd.read_csv(hyp_csv).fillna('')
    h['seg'] = h.ref.map(strip_tones)
    groups = {s: [tbus(r) for r in d.ref] for s, d in h.groupby('seg')}
    per = []
    for r in h.itertuples():
        refs = groups[r.seg]; ref = tbus(r.ref); hyp = tbus(r.hyp)
        if any(len(x) != len(ref) for x in refs):
            continue
        _, _, _, al = lev_ops([b for b, _ in ref], [b for b, _ in hyp])
        c = collections.Counter()
        for i, j in al:
            if i is None or j is None or ref[i][0] != hyp[j][0]:
                continue
            variants = collections.Counter(x[i][1] for x in refs)
            ht = hyp[j][1]
            if len(variants) == 1:
                c['ag_n'] += 1; c['ag_e'] += ht != ref[i][1]
            else:
                c['co_n'] += 1; c['co_none'] += ht not in variants
                top = variants.most_common(2)
                if top[0][1] > top[1][1]:
                    c['mj_n'] += 1; c['mj_hit'] += ht == top[0][0]
                c['own_hit'] += ht == ref[i][1]
        per.append((r.speaker_id, c))
    def agg(rows):
        s = collections.Counter()
        for _, c in rows: s.update(c)
        return dict(TER_agreed=100 * s['ag_e'] / max(1, s['ag_n']),
                    TER_contested_none=100 * s['co_none'] / max(1, s['co_n']),
                    contested_match_majority=100 * s['mj_hit'] / max(1, s['mj_n']),
                    contested_match_own_ref=100 * s['own_hit'] / max(1, s['co_n']),
                    n_agreed=s['ag_n'], n_contested=s['co_n'], contested_share=100 * s['co_n'] / max(1, s['co_n'] + s['ag_n']))
    res = agg(per)
    rng = np.random.default_rng(seed); spk = np.array([p[0] for p in per]); us = np.unique(spk)
    idx = {u: np.where(spk == u)[0] for u in us}; boots = []
    for _ in range(B):
        sel = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
        boots.append(agg([per[i] for i in sel])['TER_agreed'])
    res['TER_agreed_CI'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return res, per


if __name__ == '__main__':
    print(json.dumps(agree_eval(sys.argv[1])[0], indent=1))
