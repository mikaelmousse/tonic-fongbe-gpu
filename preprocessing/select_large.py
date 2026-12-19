"""Nested larger training sets for the GPU phase: train20 (paper) subset train50 subset train100.
Extra utterances come from train_full minus train20, taken round-robin over speakers with at most
--cap utterances per speaker in total (train20 included), so that no speaker dominates.
Also writes data/needed_audio_gpu.txt (train100 + dev15 + test_unseen + agree)."""
import argparse, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--cap', type=int, default=500); ap.add_argument('--sizes', default='50,100')
a = ap.parse_args()
full = pd.read_csv('data/splits/train_full.csv'); t20 = pd.read_csv('data/splits/train20.csv')
rest = full[~full.id.isin(set(t20.id))].sample(frac=1, random_state=3)
already = t20.speaker_id.value_counts()
rest['r'] = rest.groupby('speaker_id').cumcount() + rest.speaker_id.map(already).fillna(0).astype(int)
rest = rest[rest.r < a.cap].sort_values('r', kind='stable').reset_index(drop=True)
rest['cum'] = t20.duration.sum() / 3600 + rest.duration.cumsum() / 3600
for h in [int(x) for x in a.sizes.split(',')]:
    sub = pd.concat([t20, rest[rest.cum <= h].drop(columns=['r', 'cum'])])
    sub.to_csv(f'data/splits/train{h}.csv', index=False)
    print(f'train{h}: {len(sub)} utts, {sub.duration.sum()/3600:.1f} h, {sub.speaker_id.nunique()} speakers, '
          f'max utts/speaker {sub.speaker_id.value_counts().max()}')
big = max(int(x) for x in a.sizes.split(','))
need = pd.concat([pd.read_csv(f'data/splits/{s}.csv') for s in [f'train{big}', 'dev15', 'test_unseen', 'agree']])
need[['audio_path']].drop_duplicates().to_csv('data/needed_audio_gpu.txt', index=False, header=False)
print('files to fetch', need.audio_path.nunique(), f'{need.drop_duplicates("id").duration.sum()/3600:.1f} h')
