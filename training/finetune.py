"""GPU phase: end-to-end fine-tuning of a pre-trained speech encoder with flat / factorised CTC and ToNiC.

Designed for Kaggle (2 x T4, 12 h sessions): fp16 AMP, optional DDP via torchrun, checkpoints every
--ckpt_minutes and on a time budget (--max_hours), exact mid-epoch resume, final evaluation that writes the
same files as training/train.py (hyp_*.csv, stats_*.pkl, results.json) so evaluation/report.py works unchanged.

Single GPU : python training/finetune.py --name X ...
Two GPUs   : torchrun --nproc_per_node=2 training/finetune.py --name X ...
"""
import argparse, io, os, sys, json, time, math, zlib, numpy as np, pandas as pd, soundfile as sf, torch
from concurrent.futures import ThreadPoolExecutor
import torch.nn.functional as F, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.tonic import encode, greedy, NT
from models.finetune_model import FineTuneASR
from training.noise_estimation import pair_counts, estimate_sym, estimate_cond, natural_channel
from evaluation.metrics import utt_stats, corpus_rates


# ---------------------------------------------------------------- data
def h01(*keys):
    """Deterministic uniform number in [0,1) from string keys (stable across runs and machines)."""
    return zlib.crc32('|'.join(map(str, keys)).encode()) / 2**32


def inject(ids, utt, spk, rate, mode, seed):
    """Synthetic tone-annotation noise: each vowel marked H becomes U with probability r.
    r = rate (uniform) or r_s = 2 * rate * u_s, u_s ~ U(0,1) fixed per speaker (speaker mode, mean = rate).
    Fixed per utterance (an annotation does not change between epochs)."""
    if rate <= 0: return ids
    r = rate if mode == 'uniform' else 2 * rate * h01('spk', spk, seed)
    out = []
    for k, x in enumerate(ids):
        if x >= 24 and (x - 24) % NT == 0 and h01('tok', utt, k, seed) < r:  # tone H -> U
            x = x + 4
        out.append(x)
    return out


class AudioStore:
    """Reads WAVs either from a directory tree or, when ROOT/shards_index.csv exists, by random access
    into uncompressed shard tars (see preprocessing/pack_shards.py)."""
    def __init__(self, root):
        self.root = root
        idx = os.path.join(root, 'shards_index.csv')
        self.index = pd.read_csv(idx).set_index('name') if os.path.exists(idx) else None

    def read(self, rel):
        if self.index is None:
            return sf.read(os.path.join(self.root, rel), dtype='float32')
        sh, off, size = self.index.loc[rel, ['shard', 'offset', 'size']]
        with open(os.path.join(self.root, sh), 'rb') as f:
            f.seek(int(off)); buf = f.read(int(size))
        return sf.read(io.BytesIO(buf), dtype='float32')


_STORES = {}


class Split:
    def __init__(self, csv, root, inj_rate=0.0, inj_mode='uniform', seed=0):
        self.df = pd.read_csv(csv).reset_index(drop=True)
        self.store = _STORES.setdefault(root, AudioStore(root))
        self.y = [inject(encode(t), u, s, inj_rate, inj_mode, seed)
                  for t, u, s in zip(self.df.norm, self.df.id, self.df.speaker_id)]
        self.n_inj = sum(a != b for t, y in zip(self.df.norm, self.y) for a, b in zip(encode(t), y))

    def wav(self, i):
        x, sr = self.store.read(self.df.audio_path.iat[i])
        if x.ndim > 1: x = x.mean(1)
        return (x - x.mean()) / (x.std() + 1e-7)


def make_batches(dur, max_seconds, seed, epoch, shuffle=True):
    """Length-sorted buckets capped by padded seconds; shuffled order of buckets is a function of (seed, epoch)."""
    order = np.argsort(dur, kind='stable')
    bs, cur, mx = [], [], 0.0
    for i in order:
        d = float(dur[i])
        if cur and (len(cur) + 1) * max(mx, d) > max_seconds:
            bs.append(cur); cur, mx = [], 0.0
        cur.append(int(i)); mx = max(mx, d)
    if cur: bs.append(cur)
    if shuffle: np.random.default_rng(seed * 1000 + epoch).shuffle(bs)
    return bs


_POOL = ThreadPoolExecutor(4)


def collate(split, ids, spk_map, device):
    xs = list(_POOL.map(split.wav, ids))  # parallel WAV reads
    S = max(len(x) for x in xs)
    W = torch.zeros(len(xs), S)
    for k, x in enumerate(xs): W[k, :len(x)] = torch.from_numpy(x)
    lens = torch.tensor([len(x) for x in xs])
    ys = [torch.tensor(split.y[i]) for i in ids]
    spk = torch.tensor([spk_map.get(s, 0) for s in split.df.speaker_id.values[ids]])
    return W.to(device), lens.to(device), ys, spk.to(device)


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, split, device, max_seconds, amp, limit=None):
    model.eval(); hyps = {}
    n = len(split.df) if limit is None else min(limit, len(split.df))
    dur = split.df.duration.values[:n]
    t0 = time.time()
    for ids in make_batches(dur, max_seconds, 0, 0, shuffle=False):
        W, lens, _, _ = collate(split, ids, {}, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            lp, l2, _ = model(W, lens)
        for i, h in zip(ids, greedy(lp.float().cpu(), l2.cpu())): hyps[i] = h
    el = time.time() - t0
    order = sorted(hyps)
    stats = [utt_stats(split.df.norm.iat[i], hyps[i]) for i in order]
    model.train()
    return corpus_rates(stats), stats, [hyps[i] for i in order], order, el / dur.sum()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    a_ = ap.add_argument
    a_('--name', required=True); a_('--out_root', default='experiments')
    a_('--encoder', default='utter-project/mHuBERT-147', help='local dir or Hugging Face id')
    a_('--data_root', default='data'); a_('--splits_dir', default='data/splits')
    a_('--train', default='train100'); a_('--dev', default='dev15'); a_('--tests', default='test_unseen,agree')
    a_('--head', default='flat', choices=['flat', 'fact'])
    a_('--noise', default='none', choices=['none', 'global', 'speaker', 'hu', 'hu_speaker'])
    a_('--noise_warmup_steps', type=int, default=2000); a_('--noise_lr', type=float, default=1e-2)
    a_('--q_init', default=''); a_('--freeze_noise', action='store_true')
    a_('--oracle_T', action='store_true', help='fixed T = natural noise of --q_init composed with the known injected H->U rate')
    a_('--oracle_rate', type=float, default=-1.0, help='with --oracle_T: use this H->U rate instead of --inject_rate (misspecified T)')
    a_('--est_T', default='none', choices=['none', 'cond', 'sym'], help='fixed T estimated from repeated transcriptions')
    a_('--est_from', default='train_full', help='split whose repeated texts are used by --est_T (falls back to --train)')
    a_('--label_smoothing', type=float, default=0.0, help='CTC + this weight x cross-entropy to the uniform distribution')
    a_('--revise_T', action='store_true', help='with --est_T: learn a slack on the estimated channel (T-Revision-style baseline); '
       'do not combine with --freeze_noise')
    a_('--gce_q', type=float, default=0.0, help='>0: generalised cross-entropy on the length-normalised CTC likelihood, '
       '(1 - p^q) / q with p = exp(-CTC / target length), after --noise_warmup_steps (plain CTC before)')
    a_('--lam_eps', type=float, default=0.02); a_('--lam_b', type=float, default=1e-3); a_('--eps_max', type=float, default=0.3)
    a_('--inject_rate', type=float, default=0.0, help='synthetic H->U annotation noise on TRAIN labels only')
    a_('--inject_mode', default='uniform', choices=['uniform', 'speaker'])
    a_('--epochs', type=int, default=10); a_('--max_seconds', type=float, default=200.0, help='padded audio seconds per batch per GPU')
    a_('--accum', type=int, default=1)
    a_('--lr_enc', type=float, default=5e-5); a_('--lr_head', type=float, default=1e-3)
    a_('--warmup_frac', type=float, default=0.1); a_('--freeze_enc_steps', type=int, default=1000)
    a_('--num_layers', type=int, default=0); a_('--grad_ckpt', action='store_true')
    a_('--mask_time_prob', type=float, default=0.05); a_('--layerdrop', type=float, default=0.05)
    a_('--seed', type=int, default=0); a_('--max_hours', type=float, default=11.3)
    a_('--ckpt_minutes', type=float, default=30); a_('--dev_limit', type=int, default=0)
    a_('--resume', default='', help='path to a last.pt from a previous session')
    a_('--max_steps', type=int, default=0, help='debug: stop after N optimiser steps')
    a = ap.parse_args()

    t_start = time.time()
    ddp = int(os.environ.get('WORLD_SIZE', '1')) > 1
    if ddp:
        dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    device = torch.device(f'cuda:{int(os.environ.get("LOCAL_RANK", 0))}' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda': torch.cuda.set_device(device)
    amp = device.type == 'cuda'
    torch.manual_seed(a.seed + rank)
    out = os.path.join(a.out_root, a.name)
    if rank == 0:
        os.makedirs(out, exist_ok=True); json.dump(vars(a), open(f'{out}/config.json', 'w'), indent=1)

    enc_dir = a.encoder
    if not os.path.isdir(enc_dir):
        from huggingface_hub import snapshot_download
        enc_dir = snapshot_download(enc_dir, allow_patterns=['*.json', '*.safetensors', '*.bin', '*.txt'])

    sp = lambda s: os.path.join(a.splits_dir, f'{s}.csv')
    tr = Split(sp(a.train), a.data_root, a.inject_rate, a.inject_mode, a.seed)
    dv = Split(sp(a.dev), a.data_root)
    if rank == 0:
        print(f'train {len(tr.df)} utts {tr.df.duration.sum()/3600:.1f} h ; injected tone flips {tr.n_inj}', flush=True)
    spk_map = {s: i for i, s in enumerate(sorted(tr.df.speaker_id.unique()))}
    prior = json.load(open(a.q_init)) if a.q_init else None
    if a.oracle_T:  # P(observed | clean) = natural annotation noise, then the synthetic H -> U flips (mean rate)
        Tn = (1 - prior['eps_hat']) * np.eye(5) + prior['eps_hat'] * np.array(prior['Q'])
        rr = a.inject_rate if a.oracle_rate < 0 else a.oracle_rate
        Ti = np.eye(5); Ti[0, 0], Ti[0, 4] = 1 - rr, rr
        prior['T'] = (Tn @ Ti).tolist()
        if rank == 0: print('oracle T (rate %.3f)' % rr, np.round(prior['T'], 4).tolist(), flush=True)
    if a.est_T != 'none':  # channel estimated from repeated transcriptions of training speakers (no clean reference)
        src = sp(a.est_from) if os.path.exists(sp(a.est_from)) else sp(a.train)
        df_est = pd.read_csv(src)
        lab = lambda r: inject(encode(r.norm), r.id, r.speaker_id, a.inject_rate, a.inject_mode, a.seed)
        C, n_txt = pair_counts(df_est, lab)
        if a.est_T == 'sym':
            Te, info = estimate_sym(C)
        else:
            C0, _ = pair_counts(df_est, lambda r: encode(r.norm))
            Te, info = estimate_cond(C, natural_channel(prior), C0)
        prior['T'] = Te.tolist()
        if a.revise_T:
            assert not a.freeze_noise, '--revise_T learns a slack on T: drop --freeze_noise'
            prior['revise'] = True
        if rank == 0: print(f'estimated T ({a.est_T}) from {n_txt} repeated texts of {os.path.basename(src)}:', info,
                            np.round(Te, 4).tolist(), flush=True)
    model = FineTuneASR(enc_dir, a.head, a.noise, len(spk_map), prior, a.eps_max, a.num_layers,
                        a.mask_time_prob, a.layerdrop, grad_ckpt=a.grad_ckpt).to(device)
    core = model
    if a.noise != 'none' and a.freeze_noise:
        for p in core.noise.parameters(): p.requires_grad_(False)

    groups = [{'params': core.encoder_params(), 'lr': a.lr_enc, 'weight_decay': 0.01, 'name': 'enc'},
              {'params': core.head_params(), 'lr': a.lr_head, 'weight_decay': 0.01, 'name': 'head'}]
    opt = torch.optim.AdamW(groups)
    opt_n = None
    if core.noise is not None and not a.freeze_noise:
        opt_n = torch.optim.Adam(core.noise.parameters(), lr=a.noise_lr)
    n_batches = len(make_batches(tr.df.duration.values, a.max_seconds, a.seed, 0)) // world
    total = max(1, a.epochs * n_batches // a.accum)
    warm = max(1, int(a.warmup_frac * total))
    def lr_lambda_enc(step):
        if step < a.freeze_enc_steps: return 0.0
        return min(1.0, (step - a.freeze_enc_steps + 1) / warm) * max(0.0, (total - step) / max(1, total - warm))
    def lr_lambda_head(step):
        return min(1.0, (step + 1) / warm) * max(0.0, (total - step) / max(1, total - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lr_lambda_enc, lr_lambda_head])
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(core, device_ids=[device.index] if amp else None,
                                                          find_unused_parameters=True)

    # ---- resume
    step, ep0, bi0, log, best = 0, 0, 0, [], (1e9, -1)
    ck_path = a.resume or f'{out}/last.pt'
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        core.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler'])
        if opt_n is not None and ck.get('opt_n'): opt_n.load_state_dict(ck['opt_n'])
        step, ep0, bi0, log, best = ck['step'], ck['epoch'], ck['batch'], ck['log'], tuple(ck['best'])
        if rank == 0: print(f'resumed: epoch {ep0} batch {bi0} step {step}', flush=True)

    def save(epoch, batch):
        if rank != 0: return
        d = dict(model=core.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                 opt_n=opt_n.state_dict() if opt_n else None, step=step, epoch=epoch, batch=batch, log=log, best=list(best))
        torch.save(d, f'{out}/last.pt.tmp'); os.replace(f'{out}/last.pt.tmp', f'{out}/last.pt')

    last_ck = time.time(); stopped = False
    model.train()
    for ep in range(ep0, a.epochs):
        bs = make_batches(tr.df.duration.values, a.max_seconds, a.seed, ep)
        bs = bs[: len(bs) // world * world][rank::world]
        t0, L, E, nb = time.time(), 0.0, [], 0
        for bi in range(bi0 if ep == ep0 else 0, len(bs)):
            core.noise_on = core.noise is not None and step >= a.noise_warmup_steps
            W, lens, ys, spk = collate(tr, bs[bi], spk_map, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                lp, l2, eps = model(W, lens, spk, train_noise=True)
            tgt = torch.cat(ys).to(device); tl = torch.tensor([len(y) for y in ys], device=device)
            if a.gce_q > 0 and step >= a.noise_warmup_steps:  # GCE on the per-token likelihood of each utterance
                per_tok = F.ctc_loss(lp.float().transpose(0, 1), tgt, l2, tl, blank=0, reduction='none',
                                     zero_infinity=True) / tl.clamp(min=1)
                loss = ((1 - torch.exp(-a.gce_q * per_tok)) / a.gce_q).mean()
            else:
                loss = F.ctc_loss(lp.float().transpose(0, 1), tgt, l2, tl, blank=0, reduction='mean', zero_infinity=True)
            if a.label_smoothing > 0:  # cross-entropy of every valid frame to the uniform distribution
                valid = (torch.arange(lp.shape[1], device=device)[None] < l2[:, None]).float()
                loss = loss + a.label_smoothing * (-(lp.float().mean(-1) * valid).sum() / valid.sum())
            if eps is not None and not a.freeze_noise:
                loss = loss + a.lam_eps * eps.mean()
                if core.noise.mode in ('speaker', 'hu_speaker') and a.lam_b > 0:  # b is used in forward only there (DDP)
                    loss = loss + a.lam_b * core.noise.b.weight.pow(2).mean()
                E.append(eps.mean().item())
            scaler.scale(loss / a.accum).backward()
            L += loss.item(); nb += 1
            if (bi + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 5.0)
                scaler.step(opt)
                if opt_n is not None and core.noise_on:
                    scaler.unscale_(opt_n); scaler.step(opt_n)
                scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
                if opt_n is not None: opt_n.zero_grad(set_to_none=True)
                step += 1
            if rank == 0 and nb % 50 == 0:
                print(f'ep {ep} batch {bi+1}/{len(bs)} step {step} loss {L/nb:.3f} '
                      f'{(time.time()-t0)/nb:.2f}s/batch eps {np.mean(E[-100:]) if E else 0:.4f}', flush=True)
            flags = torch.tensor([float((time.time() - t_start) / 3600 > a.max_hours),
                                  float(time.time() - last_ck > 60 * a.ckpt_minutes)], device=device)
            if ddp: dist.all_reduce(flags, op=dist.ReduceOp.MAX)  # all ranks take the same decision
            budget_hit, ck_due = bool(flags[0]), bool(flags[1])
            if ck_due or budget_hit or (a.max_steps and step >= a.max_steps):
                save(ep, bi + 1); last_ck = time.time()
                if budget_hit or (a.max_steps and step >= a.max_steps):
                    stopped = True; break
        if stopped: break
        # ---- end of epoch: dev evaluation on rank 0
        if rank == 0:
            r, _, _, _, _ = evaluate(core, dv, device, a.max_seconds, amp, a.dev_limit or None)
            rec = dict(epoch=ep, loss=L / max(1, nb), sec=time.time() - t0, step=step,
                       eps=float(np.mean(E)) if E else None, **{f'dev_{k}': v for k, v in r.items()})
            log.append(rec); print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            if r['SER'] < best[0]:
                best = (r['SER'], ep)
                torch.save(core.state_dict(), f'{out}/best_model.pt')
            pd.DataFrame(log).to_csv(f'{out}/log.csv', index=False)
        save(ep + 1, 0)
        if ddp: dist.barrier()

    if stopped:
        if rank == 0:
            spb = (time.time() - t0) / max(1, nb)
            est = dict(run=a.name, sec_per_batch=round(spb, 3), batches_per_epoch_per_gpu=len(bs),
                       est_hours_per_epoch=round(spb * len(bs) / 3600, 2), world_size=world, max_seconds=a.max_seconds,
                       peak_gpu_mem_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2) if amp else None)
            json.dump(est, open(f'{out}/speed.json', 'w'), indent=1); print('SPEED', json.dumps(est), flush=True)
            print(f'STOPPED at epoch {ep} step {step} (time budget or --max_steps). Re-run the same command in a new session '
                  f'with --resume pointing to {out}/last.pt (copied from this session\'s output).', flush=True)
        if ddp: dist.destroy_process_group()
        return

    # ---- final evaluation with the best checkpoint (rank 0)
    if rank == 0:
        sd = torch.load(f'{out}/best_model.pt', map_location=device)
        core.load_state_dict(sd)
        res = {'best_epoch': best[1], 'params_M': sum(p.numel() for n, p in core.named_parameters() if not n.startswith('noise')) / 1e6,
               'train_hours': tr.df.duration.sum() / 3600, 'injected_flips': tr.n_inj,
               'gpu': torch.cuda.get_device_name(0) if amp else 'cpu', 'world_size': world}
        for split in [a.dev] + [s for s in a.tests.split(',') if s]:
            ds = Split(sp(split), a.data_root)
            r, stats, hyps, order, rtf = evaluate(core, ds, device, a.max_seconds, amp)
            res[split] = r; res[split + '_RTF'] = rtf
            pd.DataFrame({'id': ds.df.id.values[order], 'speaker_id': ds.df.speaker_id.values[order],
                          'ref': ds.df.norm.values[order], 'hyp': hyps}).to_csv(f'{out}/hyp_{split}.csv', index=False)
            pd.to_pickle(stats, f'{out}/stats_{split}.pkl')
            print(split, {k: round(v, 2) for k, v in r.items()}, flush=True)
        if core.noise is not None:
            Tm, eps = core.noise(torch.arange(len(spk_map), device=device))
            res['eps_speakers'] = eps.detach().cpu().numpy().tolist(); res['T_mean'] = Tm.mean(0).detach().cpu().numpy().tolist()
            res['spk_map'] = spk_map
        json.dump(res, open(f'{out}/results.json', 'w'), indent=1)
        if os.path.exists(f'{out}/last.pt'): os.remove(f'{out}/last.pt')  # free the 20 GB Kaggle output space
        print('DONE', out, flush=True)
    if ddp: dist.destroy_process_group()


if __name__ == '__main__':
    main()
