"""Select the 20 h training subset, the 1.5 h dev subset and the list of audio files to fetch.
Reads data/splits/{train_full,dev,test_unseen,agree}.csv (from make_splits.py)."""
import pandas as pd

d = pd.read_csv('data/splits/train_full.csv').sample(frac=1, random_state=1)
d['r'] = d.groupby('speaker_id').cumcount()
d = d[d.r < 40].sort_values(['r']).reset_index(drop=True)   # round-robin across speakers, <= 40 utts each
d['cum'] = d.duration.cumsum() / 3600
tr = d[d.cum <= 20].drop(columns=['r', 'cum'])
tr.to_csv('data/splits/train20.csv', index=False)
dev = pd.read_csv('data/splits/dev.csv').sample(frac=1, random_state=2)
dev = dev[dev.duration.cumsum() <= 1.5 * 3600]
dev.to_csv('data/splits/dev15.csv', index=False)
need = pd.concat([tr, dev, pd.read_csv('data/splits/test_unseen.csv'), pd.read_csv('data/splits/agree.csv')])
need[['audio_path']].to_csv('data/needed_audio.txt', index=False, header=False)
print(f'train20 {len(tr)} utts {tr.duration.sum()/3600:.1f} h; dev15 {len(dev)}; files to fetch {len(need)}')
