"""Metrics: CER, WER, SER (toned syllables), base SER, TER (tone error on aligned syllables),
tone confusion, and cluster (speaker) bootstrap confidence intervals.

TER definition. Let R and H be the reference and hypothesis sequences of tone-bearing units (TBU),
each unit a pair (base syllable b, tone tau). Align the BASE syllable sequences with Levenshtein
distance. Over the set M of aligned pairs whose base syllables are identical (segmental hits),
    TER = |{(r,h) in M : tau_r != tau_h}| / |M|.
TER thus measures tone errors conditionally on a correct segmental recognition and is not
confounded by segmental errors (which are counted by base SER). We also report
SER = edit distance over toned syllables / #reference syllables, which mixes both.
"""
import numpy as np
from preprocessing.text import syllabify, normalize, strip_tones

def lev_ops(r, h):
    """Return (S, D, I, alignment list of (i_r or None, j_h or None))."""
    n, m = len(r), len(h)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1); d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = r[i - 1]; row = d[i]; prev = d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ri != h[j - 1]))
    i, j, S, D, I, al = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            S += r[i - 1] != h[j - 1]; al.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D += 1; al.append((i - 1, None)); i -= 1
        else:
            I += 1; al.append((None, j - 1)); j -= 1
    return S, D, I, al[::-1]

def utt_stats(ref, hyp):
    """ref/hyp: normalised texts. Returns dict of counts for one utterance."""
    out = {}
    rc, hc = list(ref.replace(' ', '|')), list(hyp.replace(' ', '|'))
    S, D, I, _ = lev_ops(rc, hc); out.update(cer_e=S + D + I, cer_n=len(rc))
    S, D, I, _ = lev_ops(list(strip_tones(ref).replace(' ', '|')), list(strip_tones(hyp).replace(' ', '|')))
    out.update(cerb_e=S + D + I, cerb_n=len(strip_tones(ref).replace(' ', '|')))
    rw, hw = ref.split(), hyp.split()
    S, D, I, _ = lev_ops(rw, hw); out.update(wer_e=S + D + I, wer_n=len(rw), wer_s=S, wer_d=D, wer_i=I)
    S, D, I, _ = lev_ops([strip_tones(w) for w in rw], [strip_tones(w) for w in hw]); out.update(werb_e=S + D + I)
    rs = [x for w in syllabify(ref) for x in w]; hs = [x for w in syllabify(hyp) for x in w]
    S, D, I, _ = lev_ops([f'{b}|{t}' for b, t in rs], [f'{b}|{t}' for b, t in hs])
    out.update(ser_e=S + D + I, ser_n=len(rs), ser_s=S, ser_d=D, ser_i=I)
    S, D, I, al = lev_ops([b for b, _ in rs], [b for b, _ in hs])
    out.update(serb_e=S + D + I)
    conf = {}
    hit = terr = 0
    for i, j in al:
        if i is not None and j is not None and rs[i][0] == hs[j][0]:
            hit += 1; terr += rs[i][1] != hs[j][1]
            conf[(rs[i][1], hs[j][1])] = conf.get((rs[i][1], hs[j][1]), 0) + 1
    out.update(ter_e=terr, ter_n=hit, conf=conf)
    return out

RATES = {'CER': ('cer_e', 'cer_n'), 'CER_base': ('cerb_e', 'cerb_n'), 'WER': ('wer_e', 'wer_n'),
         'WER_base': ('werb_e', 'wer_n'), 'SER': ('ser_e', 'ser_n'), 'SER_base': ('serb_e', 'ser_n'),
         'TER': ('ter_e', 'ter_n')}

def corpus_rates(stats):
    return {k: 100 * sum(s[e] for s in stats) / max(1, sum(s[n] for s in stats)) for k, (e, n) in RATES.items()}

def cluster_bootstrap(stats, groups, B=1000, seed=0, paired=None):
    """95% CI by resampling speakers. If paired (stats of a second system, same order), CI of difference."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups); ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    res = {k: [] for k in RATES}
    for _ in range(B):
        sel = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        a = corpus_rates([stats[i] for i in sel])
        if paired is not None:
            b = corpus_rates([paired[i] for i in sel]); a = {k: a[k] - b[k] for k in a}
        for k in RATES: res[k].append(a[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}
