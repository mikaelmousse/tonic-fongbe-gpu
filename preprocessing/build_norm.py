"""Normalise transcriptions and compute per-utterance text statistics -> data/transcribed_norm.pkl.
Also writes the text-side audit (tone inventory, tonal variants, inter-transcription disagreement,
per-speaker marking density) to results/audit/text_audit.json and speaker_tone_density.csv."""
import os, sys, json, collections, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.text import normalize, has_digit, base_syllables, tone_sequence, strip_tones
t = pd.read_csv('data/raw/transcribed.csv')
t['norm'] = t.transcription.map(normalize); t['digit'] = t.transcription.map(has_digit)
t['nsyl'] = t.norm.map(lambda s: len(base_syllables(s))); t['nw'] = t.norm.str.split().map(len)
t['syl_rate'] = t.nsyl / t.duration
t.to_pickle('data/transcribed_norm.pkl')
os.makedirs('results/audit', exist_ok=True)
tc = collections.Counter(x for s in t.norm for x in tone_sequence(s)); tot = sum(tc.values())
d = t[~t.digit].copy(); d['seg'] = d.norm.map(strip_tones)
groups = d.groupby('seg').filter(lambda g: len(g) >= 2).groupby('seg')
dis = n = 0; incons = 0
for _, g in groups:
    incons += g.norm.nunique() > 1
    for a, b in itertools.combinations([tone_sequence(x) for x in g.norm], 2):
        if len(a) == len(b): n += len(a); dis += sum(x != y for x, y in zip(a, b))
d['m'] = d.norm.map(lambda s: sum(x != 'U' for x in tone_sequence(s))); d['v'] = d.norm.map(lambda s: len(tone_sequence(s)))
sp = d.groupby('speaker_id')[['m', 'v']].sum(); sp = sp[sp.v >= 500]; sp['d'] = sp.m / sp.v
p = sp.m.sum() / sp.v.sum(); z = (sp.d - p) / np.sqrt(p * (1 - p) / sp.v)
sp.to_csv('results/audit/speaker_tone_density.csv')
json.dump(dict(utterances=len(t), hours=t.duration.sum() / 3600, speakers=t.speaker_id.nunique(),
               tones={k: v / tot for k, v in tc.items()}, groups=groups.ngroups, groups_inconsistent=int(incons),
               pair_tone_disagreement=dis / n, speakers_500=len(sp), frac_speakers_absz_gt3=float((z.abs() > 3).mean())),
          open('results/audit/text_audit.json', 'w'), indent=1)
print(open('results/audit/text_audit.json').read())
