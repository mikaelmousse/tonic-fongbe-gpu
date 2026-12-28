"""End-to-end fine-tuning model for the GPU phase: a pre-trained speech encoder (wav2vec2 / HuBERT
family, e.g. mHuBERT-147, MMS-300M, XLS-R) + CTC head, with the ToNiC tone-noise model.

Heads (same 59-symbol composite inventory as models/tonic.py):
  flat : one softmax over 59 symbols
  fact : base softmax (31) x tone softmax (5)
Noise (training only): T_s = (1 - eps_s) I + eps_s Q, applied to the tone of every vowel symbol.
"""
import math
import torch, torch.nn as nn
from transformers import AutoModel
from models.tonic import NB, NT, NC, VOW


class ToneNoise(nn.Module):
    """Tone channel used in the training loss only.
    mode 'global' / 'speaker': T_s = (1 - eps_s) I + eps_s Q ; eps_s = eps_max * sigmoid(a + b_s) ; Q row-stochastic,
        zero diagonal (ToNiC).
    mode 'hu' / 'hu_speaker': T_s = T_nat T_{r_s}, where T_nat is the natural channel of the prior (fixed) and T_r moves
        mass r_s = eps_max * sigmoid(a + b_s) from H to U: the learned family restricted to the form of the oracle.
    prior['T'] (oracle or estimated channel) overrides everything: T is then fixed, unless prior['revise'] is set,
    in which case a slack delta, initialised at 0, is learned on top of it (revision of an estimated channel)."""
    def __init__(self, mode, n_spk, eps_max=0.3, prior=None):
        super().__init__()
        self.mode, self.eps_max = mode, eps_max
        self.a = nn.Parameter(torch.tensor(-2.0))
        self.b = nn.Embedding(max(1, n_spk), 1); nn.init.zeros_(self.b.weight)
        self.q_logit = nn.Parameter(torch.zeros(NT, NT))
        if prior is not None:  # empirical prior: {'Q': 5x5, 'eps_hat': float}
            with torch.no_grad():
                self.q_logit.copy_(torch.log(torch.tensor(prior['Q']) + 1e-4))
                p0 = min(0.99, prior['eps_hat'] / eps_max); self.a.fill_(math.log(p0 / (1 - p0)))
        # oracle / externally estimated transition matrix: used as is, never learned ...
        self.register_buffer('T_fixed', torch.tensor(prior['T'], dtype=torch.float) if prior and 'T' in prior else None)
        # ... unless revise=True: T = row-normalised (T_fixed + delta), delta learned from 0 (T-Revision-style baseline)
        self.revise = bool(prior and prior.get('revise')) and self.T_fixed is not None
        self.delta = nn.Parameter(torch.zeros(NT, NT)) if self.revise else None
        if self.revise:  # only delta is trained; the other parameters are unused in forward
            for p_ in (self.a, self.b.weight, self.q_logit): p_.requires_grad_(False)
        if mode.startswith('hu'):
            assert prior is not None, '--noise hu* needs --q_init (natural channel)'
            Tn = (1 - prior['eps_hat']) * torch.eye(NT) + prior['eps_hat'] * torch.tensor(prior['Q'], dtype=torch.float)
            self.register_buffer('T_nat', Tn / Tn.sum(1, keepdim=True))

    def forward(self, spk):
        eye = torch.eye(NT, device=spk.device)
        if self.T_fixed is not None:
            T = self.T_fixed
            if self.revise:
                T = (T + self.delta).clamp(min=1e-6); T = T / T.sum(1, keepdim=True)
            eps = (1 - T.diagonal().mean()).expand(spk.shape[0])
            return T.expand(spk.shape[0], NT, NT), eps
        z = self.a + (self.b(spk).squeeze(-1) if self.mode in ('speaker', 'hu_speaker') else 0.0 * spk.float())
        eps = self.eps_max * torch.sigmoid(z)
        if self.mode.startswith('hu'):  # T_nat T_r, T_r = I + r (e_H e_U^T - e_H e_H^T)
            move = torch.zeros(NT, NT, device=spk.device); move[0, 0], move[0, NT - 1] = -1.0, 1.0
            Tr = eye + eps[:, None, None] * move
            return self.T_nat @ Tr, eps
        q = self.q_logit.masked_fill(eye.bool(), -1e4).softmax(-1)
        return (1 - eps)[:, None, None] * eye + eps[:, None, None] * q, eps


class FineTuneASR(nn.Module):
    def __init__(self, encoder_dir, head='flat', noise='none', n_spk=1, prior=None, eps_max=0.3,
                 num_layers=0, mask_time_prob=0.05, layerdrop=0.05, dropout=0.1, grad_ckpt=False):
        super().__init__()
        kw = dict(mask_time_prob=mask_time_prob, layerdrop=layerdrop, apply_spec_augment=mask_time_prob > 0)
        self.enc = AutoModel.from_pretrained(encoder_dir, **kw)
        if num_layers:  # keep only the first num_layers transformer layers
            self.enc.encoder.layers = self.enc.encoder.layers[:num_layers]
        if hasattr(self.enc, 'feature_extractor'):
            for p in self.enc.feature_extractor.parameters():
                p.requires_grad_(False)  # CNN front-end stays frozen (standard practice)
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        H = self.enc.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = head
        if head == 'flat':
            self.out = nn.Linear(H, NC)
        else:
            self.base = nn.Linear(H, NB)
            self.tone = nn.Sequential(nn.Linear(H, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, NT))
        self.noise = ToneNoise(noise, n_spk, eps_max, prior) if noise != 'none' else None
        self.noise_on = False

    def encoder_params(self):
        return [p for p in self.enc.parameters() if p.requires_grad]

    def head_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith(('enc.', 'noise.'))]

    def out_lengths(self, n_samples):
        return self.enc._get_feat_extract_output_lengths(n_samples).long()

    def forward(self, wav, wav_lens, spk=None, train_noise=False):
        """wav: (B, S) float, zero-padded; wav_lens: (B,) samples. Returns (log-probs (B,T,59), lens, eps)."""
        if self.enc.config.feat_extract_norm == 'layer':  # attention mask only for layer-norm front-ends
            mask = (torch.arange(wav.shape[1], device=wav.device)[None] < wav_lens[:, None]).long()
            h = self.enc(wav, attention_mask=mask).last_hidden_state
        else:  # group-norm front-ends (HuBERT/wav2vec2-base): zero padding, no mask (HF recommendation)
            h = self.enc(wav).last_hidden_state
        h = self.drop(h)
        lens = self.out_lengths(wav_lens).clamp(max=h.shape[1])
        h = h.float()  # heads and CTC in fp32
        use_noise = train_noise and self.noise is not None and self.noise_on
        Tm = eps = None
        if use_noise:
            Tm, eps = self.noise(spk)
        B, T, _ = h.shape
        if self.head == 'flat':
            lp = self.out(h).log_softmax(-1)
            if use_noise:
                vow = lp[..., 24:].reshape(B, T, len(VOW), NT)
                vow = torch.logsumexp(vow[..., :, None] + torch.log(Tm[:, None, None] + 1e-8), dim=-2)
                lp = torch.cat([lp[..., :24], vow.reshape(B, T, -1)], -1)
            return lp, lens, eps
        base = self.base(h).log_softmax(-1)
        tone = self.tone(h).log_softmax(-1)
        if use_noise:
            tone = torch.logsumexp(tone[..., :, None] + torch.log(Tm[:, None] + 1e-8), dim=-2)
        vow = (base[..., 24:, None] + tone[..., None, :]).reshape(B, T, len(VOW) * NT)
        return torch.cat([base[..., :24], vow], -1), lens, eps
