"""Rebuild the layer-probe subsets (800 training utterances, dev utterances of archive 000)
from the published id lists in data/splits_ids/."""
import pandas as pd
for name, src in [('probe_train', 'train_full'), ('probe_dev', 'dev')]:
    ids = pd.read_csv(f'data/splits_ids/{name}.csv').id
    full = pd.read_csv(f'data/splits/{src}.csv').set_index('id')
    full.loc[ids].reset_index().to_csv(f'data/splits/{name}.csv', index=False)
    print(name, len(ids))
