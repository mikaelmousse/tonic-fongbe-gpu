"""Layer-wise linear CTC probe (toned composite vocabulary) on frozen mHuBERT-147 layers."""
import sys, os, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.train import FeatSet, batches, collate
from models.tonic import NC, greedy
from evaluation.metrics import utt_stats, corpus_rates
torch.set_num_threads(2); res = {}
for L in range(1, 13):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = FeatSet('data/feats/probe_train_mhubert', L, 768); dv = FeatSet('data/feats/probe_dev_mhubert', L, 768)
    sl = np.asarray(tr.X[::20], dtype=np.float32); mu, sd = sl.mean(0), sl.std(0) + 1e-5
    lin = nn.Linear(768 * 2, NC); opt = torch.optim.Adam(lin.parameters(), 2e-3)
    def fwd(X, lens):
        T2 = X.shape[1] // 2; X = X[:, :2 * T2].reshape(X.shape[0], T2, -1)
        return lin(X).log_softmax(-1), lens // 2
    for ep in range(12):
        for ids in batches(tr, 20000, True, rng):
            X, P, lens, ys, _ = collate(tr, ids, {}, mu, sd); lp, l2 = fwd(X, lens)
            loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(ys), l2, torch.tensor([len(y) for y in ys]), zero_infinity=True)
            opt.zero_grad(); loss.backward(); opt.step()
    st = []
    with torch.no_grad():
        for ids in batches(dv, 40000, False, None):
            X, P, lens, ys, _ = collate(dv, ids, {}, mu, sd); lp, l2 = fwd(X, lens)
            st += [utt_stats(dv.idx.norm.iloc[i], h) for i, h in zip(ids, greedy(lp, l2))]
    r = corpus_rates(st); res[L] = r
    print(L, {k: round(v, 2) for k, v in r.items()}, flush=True)
json.dump(res, open('results/layer_probe.json', 'w'), indent=1)
