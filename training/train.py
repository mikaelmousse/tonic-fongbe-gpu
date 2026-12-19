"""Train / evaluate ASR heads on precomputed features.

python training/train.py --name E1 --feat_layer 9 --head flat ...
Feature dirs: data/feats/{split}_{feat}/L{layer}.f16 (or .f32 for fbank), prosody.f32, index.csv
"""
import argparse, os, sys, json, time, math, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.tonic import ASR, encode, greedy
from evaluation.metrics import utt_stats, corpus_rates


class FeatSet:
    def __init__(self, d, layer, dim):
        self.idx = pd.read_csv(f'{d}/index.csv')
        f = f'{d}/L{layer}.f16'
        self.X = np.memmap(f, dtype=np.float16, mode='r').reshape(-1, dim)
        self.P = np.memmap(f'{d}/prosody.f32', dtype=np.float32, mode='r').reshape(-1, 4)
        self.y = [encode(t) for t in self.idx.norm]

    def get(self, i):
        r = self.idx.iloc[i]
        s, n = int(r.start), int(r.n)
        return np.asarray(self.X[s:s + n], dtype=np.float32), np.asarray(self.P[s:s + n]), self.y[i]


def batches(ds, max_frames, shuffle, rng):
    order = np.argsort(ds.idx.n.values)
    bs, cur, tot = [], [], 0
    for i in order:
        n = int(ds.idx.n.values[i])
        if cur and (len(cur) + 1) * max(n, tot) > max_frames:
            bs.append(cur); cur, tot = [], 0
        cur.append(i); tot = max(tot, n)
    if cur: bs.append(cur)
    if shuffle: rng.shuffle(bs)
    return bs


def collate(ds, ids, spk_map, mu, sd):
    items = [ds.get(i) for i in ids]
    T = max(len(x) for x, _, _ in items)
    X = torch.zeros(len(items), T, items[0][0].shape[1]); P = torch.zeros(len(items), T, 4)
    for k, (x, p, _) in enumerate(items):
        X[k, :len(x)] = torch.from_numpy(((x - mu) / sd).astype(np.float32)); P[k, :len(p)] = torch.from_numpy(p)
    lens = torch.tensor([len(x) for x, _, _ in items])
    ys = [torch.tensor(y) for _, _, y in items]
    spk = torch.tensor([spk_map.get(s, 0) for s in ds.idx.speaker_id.values[ids]])
    return X, P, lens, ys, spk


def evaluate(model, ds, mu, sd, max_frames=40000, limit=None):
    model.eval(); hyps = {}
    ids_all = list(range(len(ds.idx)))[:limit] if limit else None
    sub = ds if limit is None else None
    with torch.inference_mode():
        for ids in batches(ds, max_frames, False, None):
            if ids_all is not None: ids = [i for i in ids if i < limit]
            if not ids: continue
            X, P, lens, _, _ = collate(ds, ids, {}, mu, sd)
            lp, l2, _ = model(X, P, lens)
            for i, h in zip(ids, greedy(lp, l2)): hyps[i] = h
    order = sorted(hyps)
    stats = [utt_stats(ds.idx.norm.iloc[i], hyps[i]) for i in order]
    return corpus_rates(stats), stats, [hyps[i] for i in order], order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--feat', default='mhubert')
    ap.add_argument('--layer', type=int, default=9); ap.add_argument('--dim', type=int, default=768)
    ap.add_argument('--train', default='train20'); ap.add_argument('--dev', default='dev15')
    ap.add_argument('--tests', default='test_unseen,agree')
    ap.add_argument('--head', default='flat'); ap.add_argument('--prosody', default='none')
    ap.add_argument('--noise', default='none'); ap.add_argument('--noise_warmup', type=int, default=4)
    ap.add_argument('--lam_eps', type=float, default=0.05); ap.add_argument('--lam_b', type=float, default=1e-2)
    ap.add_argument('--eps_max', type=float, default=0.3)
    ap.add_argument('--noise_lr', type=float, default=0.0, help='>0: separate Adam (no decay, constant lr) for noise params')
    ap.add_argument('--freeze_noise', action='store_true', help='keep T at its empirical prior (plain forward correction)')
    ap.add_argument('--q_init', default='', help='JSON with empirical Q and eps_hat to initialise the noise model')
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--max_frames', type=int, default=24000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--d', type=int, default=256); ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    out = f'experiments/{a.name}'; os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f'{out}/config.json', 'w'), indent=1)
    tr = FeatSet(f'data/feats/{a.train}_{a.feat}', a.layer, a.dim)
    dv = FeatSet(f'data/feats/{a.dev}_{a.feat}', a.layer, a.dim)
    # feature standardisation from a training sample
    sl = np.asarray(tr.X[::50], dtype=np.float32); mu, sd = sl.mean(0), sl.std(0) + 1e-5
    spk_map = {s: i for i, s in enumerate(sorted(tr.idx.speaker_id.unique()))}
    model = ASR(a.dim, head=a.head, prosody_in=a.prosody, noise=a.noise, n_spk=len(spk_map), d=a.d,
                eps_max=a.eps_max)
    nparam = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(('a', 'b.', 'q_logit')))
    noise_names = ('a', 'b.weight', 'q_logit')
    if a.q_init and a.noise != 'none':
        pri = json.load(open(a.q_init)); Q = torch.tensor(pri['Q'])
        with torch.no_grad():
            model.q_logit.copy_(torch.log(Q + 1e-4))
            p0 = min(0.99, pri['eps_hat'] / a.eps_max); model.a.fill_(math.log(p0 / (1 - p0)))
    if a.freeze_noise:
        for n, p in model.named_parameters():
            if n in noise_names: p.requires_grad_(False)
    main_p = [p for n, p in model.named_parameters() if p.requires_grad and not (a.noise_lr > 0 and n in noise_names)]
    opt = torch.optim.AdamW(main_p, lr=a.lr, weight_decay=1e-2)
    opt_n = torch.optim.Adam([p for n, p in model.named_parameters() if n in noise_names], lr=a.noise_lr) \
        if (a.noise_lr > 0 and a.noise != 'none') else None
    nb = len(batches(tr, a.max_frames, False, None)); total = a.epochs * nb
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.15)
    log, best, start = [], (1e9, None), 0
    if os.path.exists(f'{out}/last.pt'):  # resume after an interruption
        ck = torch.load(f'{out}/last.pt', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        log, best, start = ck['log'], tuple(ck['best']), ck['epoch'] + 1
        if opt_n is not None and ck.get('opt_n'): opt_n.load_state_dict(ck['opt_n'])
        rng = ck['rng']; torch.set_rng_state(ck['torch_rng'])
        print('resumed at epoch', start, flush=True)
    for ep in range(start, a.epochs):
        model.train(); model.noise_on = a.noise != 'none' and ep >= a.noise_warmup
        t0, L, E = time.time(), 0.0, []
        for k, ids in enumerate(batches(tr, a.max_frames, True, rng)):
            X, P, lens, ys, spk = collate(tr, ids, spk_map, mu, sd)
            lp, l2, eps = model(X, P, lens, spk, train_noise=True)
            tgt = torch.cat(ys); tl = torch.tensor([len(y) for y in ys])
            loss = F.ctc_loss(lp.transpose(0, 1), tgt, l2, tl, blank=0, reduction='mean', zero_infinity=True)
            if eps is not None:
                loss = loss + a.lam_eps * eps.mean() + a.lam_b * model.b.weight.pow(2).mean()
                E.append(eps.mean().item())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(main_p, 5.0); opt.step(); sched.step()
            if opt_n is not None and model.noise_on: opt_n.step(); opt_n.zero_grad()
            L += loss.item()
        r, _, _, _ = evaluate(model, dv, mu, sd)
        rec = dict(epoch=ep, loss=L / nb, sec=time.time() - t0, eps=float(np.mean(E)) if E else None,
                   **{f'dev_{k}': v for k, v in r.items()})
        log.append(rec); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if r['SER'] < best[0]:
            best = (r['SER'], ep); torch.save(model.state_dict(), f'{out}/best.pt')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log=log,
                        opt_n=opt_n.state_dict() if opt_n else None,
                        best=list(best), epoch=ep, rng=rng, torch_rng=torch.get_rng_state()), f'{out}/last.pt.tmp')
        os.replace(f'{out}/last.pt.tmp', f'{out}/last.pt')
    pd.DataFrame(log).to_csv(f'{out}/log.csv', index=False)
    model.load_state_dict(torch.load(f'{out}/best.pt'))
    res = {'best_epoch': best[1], 'params_M': nparam / 1e6}
    np.save(f'{out}/norm.npy', np.stack([mu, sd]))
    for split in [a.dev] + a.tests.split(','):
        ds = FeatSet(f'data/feats/{split}_{a.feat}', a.layer, a.dim)
        t0 = time.time(); r, stats, hyps, order = evaluate(model, ds, mu, sd)
        el = time.time() - t0
        res[split] = r; res[split + '_head_RTF'] = el / ds.idx.duration.sum()
        pd.DataFrame({'id': ds.idx.id.values[order], 'speaker_id': ds.idx.speaker_id.values[order],
                      'ref': ds.idx.norm.values[order], 'hyp': hyps}).to_csv(f'{out}/hyp_{split}.csv', index=False)
        pd.to_pickle(stats, f'{out}/stats_{split}.pkl')
    if a.noise != 'none':
        Tm, eps = model.transition(torch.arange(len(spk_map)))
        res['eps_speakers'] = eps.detach().numpy().tolist(); res['T_mean'] = Tm.mean(0).detach().numpy().tolist()
        res['spk_map'] = spk_map
    json.dump(res, open(f'{out}/results.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('eps_speakers', 'spk_map')}, indent=1))


if __name__ == '__main__':
    main()
