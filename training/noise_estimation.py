"""Estimating the tone channel T from repeated transcriptions, without any clean reference.

A text that was recorded and transcribed several times gives several independent noisy views of the same tones.
For every ordered pair (a, b) of aligned tone labels of two transcriptions of the same text we count C[a, b].

Two estimators are provided:
  * 'sym'  (Algorithm 1 of the paper): symmetric corruption, T = (1 - eps) I + eps Q, eps = disagreement / 2,
           Q = row-normalised off-diagonal counts. Exact for symmetric noise, misspecified for one-way omissions.
  * 'cond' (directional): omissions only remove high tones, so a written H stays a written H. For two independent
           transcriptions, P(b = U | a = H) = P0 + (1 - P0) r, where P0 is the same probability under the natural
           channel alone (measured on the uncorrupted labels) and r the mean extra omission rate. We solve for r and
           compose, T = T_nat T_r. This is the estimator used for the synthetic H -> U omissions.
Labels are those the model is trained on: when synthetic noise is injected, it is injected into every transcription
with the same deterministic rule (speaker rate, utterance id, seed), so the estimate sees the same channel.
"""
import collections, numpy as np, pandas as pd
from preprocessing.text import strip_tones
from models.tonic import encode, NT

H, U = 0, 4  # tone indices in models.tonic.TONES = [H, L, R, F, U]


def pair_counts(df, label_fn):
    """C[a, b] over ordered pairs of aligned vowel tones of transcriptions of the same tone-less text.
    label_fn(row) -> token ids (models.tonic.encode, possibly with injected noise)."""
    C = np.zeros((NT, NT)); n_texts = 0
    df = df.assign(_seg=df.norm.map(strip_tones))
    for _, g in df.groupby('_seg'):
        if len(g) < 2:
            continue
        seqs = [label_fn(r) for r in g.itertuples()]
        base = [[x if x < 24 else 24 + (x - 24) // NT * NT for x in s] for s in seqs]  # tone-less view
        if any(b != base[0] for b in base):
            continue  # segmental disagreement: skip the text (rare)
        n_texts += 1
        for i in range(len(seqs)):
            for j in range(len(seqs)):
                if i == j:
                    continue
                for x, y in zip(seqs[i], seqs[j]):
                    if x >= 24:
                        C[(x - 24) % NT, (y - 24) % NT] += 1
    return C, n_texts


def estimate_sym(C):
    off = C.copy(); np.fill_diagonal(off, 0)
    eps = off.sum() / C.sum() / 2  # pairwise disagreement ~ 2 eps
    Q = off / np.maximum(off.sum(1, keepdims=True), 1)
    for t in range(NT):  # rows never observed in disagreement: uniform drift
        if off[t].sum() == 0:
            Q[t] = 1.0 / (NT - 1); Q[t, t] = 0
    return (1 - eps) * np.eye(NT) + eps * Q, dict(eps=float(eps))


def estimate_cond(C, T_nat, C0):
    """C: pair counts on the training labels; C0: pair counts on the same texts without injected noise."""
    p_u_given_h = C[H, U] / max(C[H].sum(), 1)
    p0 = C0[H, U] / max(C0[H].sum(), 1)
    r = float(np.clip((p_u_given_h - p0) / (1 - p0), 0.0, 0.95))
    Tr = np.eye(NT); Tr[H, H], Tr[H, U] = 1 - r, r
    return T_nat @ Tr, dict(p_u_given_h=float(p_u_given_h), p0=float(p0), r=r)


def natural_channel(prior):
    return (1 - prior['eps_hat']) * np.eye(NT) + prior['eps_hat'] * np.array(prior['Q'])
