"""Empirical tone-confusion prior from training texts transcribed more than once.
For identical toneless texts (train_full only), count tone pairs at aligned TBU positions between
independent transcriptions. Returns the symmetric disagreement rate and a row-normalised off-diagonal Q."""
import sys, os, json, collections, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.text import tone_sequence, strip_tones
TONES = ["H", "L", "R", "F", "U"]
t = pd.read_csv('data/splits/train_full.csv')
t['seg'] = t.norm.map(strip_tones)
C = np.zeros((5, 5)); n_groups = 0
for s, d in t.groupby('seg'):
    if len(d) < 2: continue
    n_groups += 1
    seqs = [tone_sequence(x) for x in d.norm]
    for a, b in itertools.combinations(seqs, 2):
        if len(a) != len(b): continue
        for x, y in zip(a, b):
            C[TONES.index(x), TONES.index(y)] += 1; C[TONES.index(y), TONES.index(x)] += 1
dis = (C.sum() - np.trace(C)) / C.sum()
Q = C.copy(); np.fill_diagonal(Q, 0); Q = (Q + 1) ; np.fill_diagonal(Q, 0); Q = Q / Q.sum(1, keepdims=True)
out = dict(groups=n_groups, tbu_pairs=int(C.sum() / 2), disagreement=float(dis), eps_hat=float(dis / 2), Q=Q.tolist(), counts=C.tolist())
json.dump(out, open('results/tone_confusion_prior.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'counts'}, indent=1))
