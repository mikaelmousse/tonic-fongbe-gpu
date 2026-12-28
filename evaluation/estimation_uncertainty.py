"""Sampling uncertainty and assumption checks for the tone-channel estimators (journal version, Section 4.5).

Usage: python evaluation/estimation_uncertainty.py data/splits/train_full.csv [--B 1000] [--out results/estimation_uncertainty.json]
For the natural labels and for injected omissions (mean rates 0.1/0.2/0.3, seeds 0 and 1) it reports
  * the directional estimate r_hat and P0, the symmetric eps_hat, and the realised omission rate on the same texts;
  * 95% intervals from a bootstrap over repeated texts (a text and all its transcriptions are resampled together);
  * r_hat recomputed on pairs of transcriptions by different speakers only (independence check);
  * the share of pairs whose two transcriptions come from the same speaker.
"""
import sys, os, json, argparse, collections
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.text import strip_tones
from models.tonic import encode, NT
from training.finetune import inject

H, U = 0, 4


def text_groups(df):
    df = df.assign(_seg=df.norm.map(strip_tones))
    return [g for _, g in df.groupby('_seg') if len(g) >= 2]


def per_text(groups, lab):
    """Per text: pair counts C (ordered pairs), C restricted to different-speaker pairs, and pair counts."""
    out = []
    for g in groups:
        seqs = [lab(r) for r in g.itertuples()]
        base = [[x if x < 24 else 24 + (x - 24) // NT * NT for x in s] for s in seqs]
        if any(b != base[0] for b in base):
            continue
        spk = list(g.speaker_id)
        C = np.zeros((NT, NT)); Cd = np.zeros((NT, NT)); same = diff = 0
        for i in range(len(seqs)):
            for j in range(len(seqs)):
                if i == j: continue
                M = np.zeros((NT, NT))
                for x, y in zip(seqs[i], seqs[j]):
                    if x >= 24: M[(x - 24) % NT, (y - 24) % NT] += 1
                C += M
                if spk[i] != spk[j]: Cd += M; diff += 1
                else: same += 1
        out.append((C, Cd, same, diff))
    return out


def stats(C, C0):
    p = C[H, U] / max(C[H].sum(), 1); p0 = C0[H, U] / max(C0[H].sum(), 1)
    r = float(np.clip((p - p0) / (1 - p0), 0, 0.95))
    off = C.copy(); np.fill_diagonal(off, 0)
    return dict(r_hat=r, p_u_given_h=float(p), p0=float(p0), eps_sym=float(off.sum() / C.sum() / 2),
                sym_hu=float(off.sum() / C.sum() / 2 * off[H, U] / max(off[H].sum(), 1)),
                sym_uh=float(off.sum() / C.sum() / 2 * off[U, H] / max(off[U].sum(), 1)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--out', default='results/estimation_uncertainty.json'); a = ap.parse_args()
    df = pd.read_csv(a.csv); groups = text_groups(df)
    clean = per_text(groups, lambda r: encode(r.norm))
    C0 = sum(t[0] for t in clean); C0d = sum(t[1] for t in clean)
    n_txt = len(clean); same = sum(t[2] for t in clean); diff = sum(t[3] for t in clean)
    rng = np.random.default_rng(0); idx = rng.integers(0, n_txt, size=(a.B, n_txt))
    res = dict(n_texts=n_txt, n_transcriptions=int(sum(len(g) for g in groups)),
               ordered_pairs_same_speaker=same, ordered_pairs_diff_speaker=diff, B=a.B, settings={})
    A0 = np.stack([t[0] for t in clean])
    # natural labels
    nat = stats(C0, C0); bs = [stats(A0[i].sum(0), A0[i].sum(0)) for i in idx]
    res['natural'] = dict(eps_sym=nat['eps_sym'], p0=nat['p_u_given_h'],
                          eps_sym_ci=list(np.percentile([b['eps_sym'] for b in bs], [2.5, 97.5])),
                          p0_ci=list(np.percentile([b['p_u_given_h'] for b in bs], [2.5, 97.5])))
    for rate in (0.1, 0.2, 0.3):
        for seed in ((0, 1) if rate == 0.3 else (0,)):
            lab = lambda r: inject(encode(r.norm), r.id, r.speaker_id, rate, 'speaker', seed)
            noisy = per_text(groups, lab)
            assert len(noisy) == n_txt
            A = np.stack([t[0] for t in noisy]); Ad = np.stack([t[1] for t in noisy])
            s = stats(A.sum(0), C0); sd = stats(Ad.sum(0), C0d)
            bs = [stats(A[i].sum(0), A0[i].sum(0)) for i in idx]
            A0d = np.stack([t[1] for t in clean])
            bsd = [stats(Ad[i].sum(0), A0d[i].sum(0)) for i in idx]
            # realised extra omission rate on these texts: share of high tones (after the natural channel) flipped
            hi = fl = 0
            for g in groups:
                for r in g.itertuples():
                    x0 = encode(r.norm); x1 = lab(r)
                    for u, v in zip(x0, x1):
                        if u >= 24 and (u - 24) % NT == H: hi += 1; fl += (v != u)
            res['settings'][f'r{rate}_s{seed}'] = dict(
                r_hat=s['r_hat'], r_hat_ci=list(np.percentile([b['r_hat'] for b in bs], [2.5, 97.5])),
                realised=fl / hi, r_hat_diff_speaker_pairs=sd['r_hat'],
                r_hat_diff_speaker_pairs_ci=list(np.percentile([b['r_hat'] for b in bsd], [2.5, 97.5])),
                eps_sym=s['eps_sym'], sym_hu=s['sym_hu'], sym_uh=s['sym_uh'])
            print(rate, seed, json.dumps(res['settings'][f'r{rate}_s{seed}']), flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'settings'}))


if __name__ == '__main__':
    main()
