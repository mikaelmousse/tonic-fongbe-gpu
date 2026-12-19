"""Speaker-disjoint, prompt-disjoint splits for JML-fon-speech-v1 (transcribed subset).

Outputs data/splits/{train_full,dev,test_unseen,agree}.csv
- test_unseen / dev : disjoint speakers, never seen in training.
- agree : utterances whose segmental (toneless) text was transcribed >=2 times
          (different recordings). All their utterances are removed from training; used to
          evaluate tones against inter-annotator agreement. Speakers may be seen in training.
- train_full : everything else, minus any utterance whose toneless text appears in dev/test/agree.
Utterances with digits or abnormal syllable rate (<1.1 or >6.2 syll/s) are excluded.
"""
import numpy as np, pandas as pd, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.text import strip_tones

SEED = 13
rng = np.random.default_rng(SEED)
t = pd.read_pickle('data/transcribed_norm.pkl')
t['seg'] = t.norm.map(strip_tones)
n0 = len(t)
t = t[~t.digit & (t.syl_rate >= 1.1) & (t.syl_rate <= 6.2) & (t.nsyl >= 3)].copy()
print('kept', len(t), 'of', n0)

# agreement groups
gsize = t.groupby('seg').id.transform('size')
grp_texts = np.array(sorted(t.loc[gsize >= 2, 'seg'].unique()), dtype=object)
rng.shuffle(grp_texts)
agree_texts = set(grp_texts[:700])

# speaker-level choice for dev/test among mid-size speakers
spk = t.groupby('speaker_id').agg(n=('id', 'size'), h=('duration', 'sum'))
cand = np.array(sorted(spk[(spk.n >= 15) & (spk.n <= 120)].index), dtype=object)
rng.shuffle(cand)
test_spk, dev_spk = set(cand[:60]), set(cand[60:90])

test = t[t.speaker_id.isin(test_spk) & ~t.seg.isin(agree_texts)]
dev = t[t.speaker_id.isin(dev_spk) & ~t.seg.isin(agree_texts)]
agree = t[t.seg.isin(agree_texts)]
held_texts = set(test.seg) | set(dev.seg) | agree_texts
train = t[~t.speaker_id.isin(test_spk | dev_spk) & ~t.seg.isin(held_texts)]
os.makedirs('data/splits', exist_ok=True)
for name, d in [('train_full', train), ('dev', dev), ('test_unseen', test), ('agree', agree)]:
    d.drop(columns=['norm']).assign(norm=d.norm).to_csv(f'data/splits/{name}.csv', index=False)
    print(f'{name:12s} utts={len(d):6d} hours={d.duration.sum()/3600:6.1f} spk={d.speaker_id.nunique()}')
assert not (set(train.speaker_id) & (test_spk | dev_spk))
assert not (set(train.seg) & held_texts)
print('agree groups', agree.seg.nunique(), 'agree spk seen in train', len(set(agree.speaker_id) & set(train.speaker_id)))
