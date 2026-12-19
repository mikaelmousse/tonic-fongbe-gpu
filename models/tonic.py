"""ToNiC: Tone-Noise-Calibrated factorised CTC for tonal ASR, and the baselines it is compared with.

Output inventory (composite CTC vocabulary, 59 symbols):
  0 blank, 1 word boundary, 2..23 consonants, 24 + 5*v + tau  for vowel v (7) x tone tau (5: H L R F U).
Heads:
  flat       : one softmax over the 59 symbols (standard character CTC with toned vowels).
  factorised : base softmax over 31 symbols (blank, boundary, 22 consonants, 7 vowels) and a tone
               softmax over 5 tones; log p(v,tau|t) = log p_base(v|t) + log p_tone(tau|t).
               The tone head reads the shared encoder state and (optionally) a prosody branch.
ToNiC training emission for an observed (possibly mis-annotated) tone tau~ of speaker s:
  log p~(v,tau~|t,s) = log p_base(v|t) + log sum_tau p_tone(tau|t) T_s[tau, tau~],
  T_s = (1 - eps_s) I + eps_s Q,  eps_s = eps_max * sigmoid(a + b_s),  Q row-stochastic, zero diagonal.
At inference the clean tone posterior p_tone is used (no T).
"""
import torch, torch.nn as nn, torch.nn.functional as F

CONS = list("bcdfghjklmnpqrstvwxyzɖ")
VOW = list("aeiouɛɔ")
TONES = ["H", "L", "R", "F", "U"]
MARK = {"H": "́", "L": "̀", "R": "̌", "F": "̂", "U": ""}
MARK2T = {v: k for k, v in MARK.items() if v}
NB, NT = 2 + len(CONS) + len(VOW), len(TONES)
NC = 2 + len(CONS) + len(VOW) * NT


def encode(text):
    """Normalised NFD text -> composite ids, tone ids per vowel."""
    ids, i = [], 0
    while i < len(text):
        c = text[i]
        if c == " ":
            ids.append(1)
        elif c in CONS:
            ids.append(2 + CONS.index(c))
        elif c in VOW:
            t = "U"
            if i + 1 < len(text) and text[i + 1] in MARK2T:
                t = MARK2T[text[i + 1]]; i += 1
            ids.append(24 + 5 * VOW.index(c) + TONES.index(t))
        i += 1
    return ids


def decode(ids):
    out = []
    for k in ids:
        if k == 1: out.append(" ")
        elif 2 <= k < 24: out.append(CONS[k - 2])
        elif k >= 24:
            v, t = divmod(k - 24, 5); out.append(VOW[v] + MARK[TONES[t]])
    return " ".join("".join(out).split())


def greedy(lp, lens):
    best = lp.argmax(-1)
    res = []
    for b in range(best.shape[0]):
        seq, prev = [], -1
        for k in best[b, :lens[b]].tolist():
            if k != prev and k != 0: seq.append(k)
            prev = k
        res.append(decode(seq))
    return res


class Encoder(nn.Module):
    def __init__(self, din, d=256, layers=2, drop=0.15):
        super().__init__()
        self.norm = nn.LayerNorm(din)
        self.inp = nn.Linear(din * 2, d)  # frame stacking x2 -> 25 Hz
        self.drop = nn.Dropout(drop)
        self.rnn = nn.LSTM(d, d, num_layers=layers, bidirectional=True, batch_first=True, dropout=drop)
        self.dout = 2 * d

    def forward(self, x, lens):
        x = self.norm(x)
        B, T, D = x.shape
        T2 = T // 2
        x = x[:, :2 * T2].reshape(B, T2, 2 * D)
        lens = lens // 2
        x = self.drop(F.gelu(self.inp(x)))
        x = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        x, _ = self.rnn(x)
        x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)
        return self.drop(x), lens


class ConvBlock(nn.Module):
    def __init__(self, d, k=15, mult=2, drop=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.ff = nn.Sequential(nn.Linear(d, d * mult), nn.GELU(), nn.Dropout(drop), nn.Linear(d * mult, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        h = self.ln(x).masked_fill(~mask[..., None], 0)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(self.ff(F.gelu(h)))


class ConvEncoder(nn.Module):
    """Frame stacking x2 (25 Hz) + residual depthwise-separable conv blocks (CPU-friendly).
    Receptive field: blocks * (k-1) frames at 25 Hz (6 blocks, k=15 -> 84 frames = 3.4 s)."""
    def __init__(self, din, d=256, blocks=6, k=15, drop=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(din)
        self.inp = nn.Linear(din * 2, d)
        self.blocks = nn.ModuleList([ConvBlock(d, k, 2, drop) for _ in range(blocks)])
        self.out_ln = nn.LayerNorm(d)
        self.dout = d

    def forward(self, x, lens):
        x = self.norm(x)
        B, T, D = x.shape
        T2 = T // 2
        x = self.inp(x[:, :2 * T2].reshape(B, T2, 2 * D))
        lens = lens // 2
        mask = torch.arange(T2)[None] < lens[:, None]
        for b in self.blocks:
            x = b(x, mask)
        return self.out_ln(x), lens


class ProsodyBranch(nn.Module):
    """Local F0/energy contour encoder at 50 Hz, pooled to 25 Hz. Receptive field ~ 9 frames (180 ms)."""
    def __init__(self, cin=4, d=64):
        super().__init__()
        self.c1 = nn.Conv1d(cin, d, 5, padding=2)
        self.c2 = nn.Conv1d(d, d, 5, padding=2, stride=2)
        self.dout = d

    def forward(self, p):
        h = F.gelu(self.c1(p.transpose(1, 2)))
        return F.gelu(self.c2(h)).transpose(1, 2)


class ASR(nn.Module):
    def __init__(self, din, head="flat", prosody_in="none", noise="none", n_spk=1, d=256,
                 eps_max=0.3, drop=0.15, enc="conv"):
        """head: flat | fact ; prosody_in: none | encoder (concat at input) | tone (tone head only);
        noise: none | global | speaker"""
        super().__init__()
        self.head, self.prosody_in, self.noise = head, prosody_in, noise
        di = din + (4 if prosody_in == "encoder" else 0)
        self.enc = ConvEncoder(di, d) if enc == "conv" else Encoder(di, d, drop=drop)
        H = self.enc.dout
        if head == "flat":
            self.out = nn.Linear(H, NC)
        else:
            self.base = nn.Linear(H, NB)
            self.pros = ProsodyBranch() if prosody_in == "tone" else None
            th = H + (self.pros.dout if self.pros else 0)
            self.tone = nn.Sequential(nn.Linear(th, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, NT))
        if noise != "none":
            self.eps_max = eps_max
            self.a = nn.Parameter(torch.tensor(-2.0))
            self.b = nn.Embedding(n_spk, 1); nn.init.zeros_(self.b.weight)
            self.q_logit = nn.Parameter(torch.zeros(NT, NT))
        self.noise_on = False

    def transition(self, spk):
        """T_s: (B, NT, NT) row-stochastic, rows = true tone, cols = annotated tone."""
        eye = torch.eye(NT)
        q = self.q_logit.masked_fill(eye.bool(), -1e9).softmax(-1)
        z = self.a + (self.b(spk).squeeze(-1) if self.noise == "speaker" else 0 * spk.float())
        eps = self.eps_max * torch.sigmoid(z)  # (B,)
        return (1 - eps)[:, None, None] * eye + eps[:, None, None] * q, eps

    def forward(self, x, pros, lens, spk=None, train_noise=False):
        """Returns composite log-probs (B, T', NC) for inference, or noisy emissions when train_noise."""
        xin = torch.cat([x, pros], -1) if self.prosody_in == "encoder" else x
        h, lens = self.enc(xin, lens)
        if self.head == "flat":
            lp = self.out(h).log_softmax(-1)
            if train_noise and self.noise != "none" and self.noise_on:
                # ToNiC on a flat head: corrupt the tone of each vowel symbol, p~(v,t~) = sum_t p(v,t) T[t,t~]
                Tm, eps = self.transition(spk)
                B, T, _ = lp.shape
                vow = lp[..., 24:].reshape(B, T, len(VOW), NT)
                vow = torch.logsumexp(vow[..., :, None] + torch.log(Tm[:, None, None] + 1e-8), dim=-2)
                return torch.cat([lp[..., :24], vow.reshape(B, T, -1)], -1), lens, eps
            return lp, lens, None
        base = self.base(h).log_softmax(-1)
        th = h
        if self.pros is not None:
            ph = self.pros(pros)[:, :h.shape[1]]
            ph = F.pad(ph, (0, 0, 0, h.shape[1] - ph.shape[1]))
            th = torch.cat([h, ph], -1)
        tone = self.tone(th).log_softmax(-1)  # (B,T,5)
        eps = None
        if train_noise and self.noise != "none" and self.noise_on:
            Tm, eps = self.transition(spk)
            tone = torch.logsumexp(tone[..., :, None] + torch.log(Tm[:, None] + 1e-8), dim=-2)
        B, T, _ = base.shape
        vow = (base[..., 24:, None] + tone[..., None, :]).reshape(B, T, len(VOW) * NT)
        return torch.cat([base[..., :24], vow], -1), lens, eps
