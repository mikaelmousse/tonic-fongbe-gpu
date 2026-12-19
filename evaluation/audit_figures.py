"""Audit figures for JML-fon-speech-v1 (static PNG, light mode, palette slots 1-3)."""
import pandas as pd, numpy as np, matplotlib, collections, os, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.text import tone_sequence
C1, C2, C3, INK, INK2 = '#257de0', '#f47230', '#00b894', '#1f1f1f', '#6b6b6b'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True})
os.makedirs('results/audit', exist_ok=True)
t = pd.read_pickle('data/transcribed_norm.pkl'); u = pd.read_csv('data/raw/untranscribed.csv')

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
b = np.arange(2, 26, 0.5)
ax[0].hist(t.duration, b, color=C1, histtype='step', lw=2, label='transcribed')
ax[0].hist(u.duration, b, color=C2, histtype='step', lw=2, label='untranscribed')
ax[0].set_xlabel('duration (s)'); ax[0].set_ylabel('utterances'); ax[0].legend(frameon=False)
ax[0].set_title('a. Utterance durations', loc='left', fontsize=10)
h = np.sort(t.groupby('speaker_id').duration.sum().values)[::-1] / 3600
ax[1].plot(np.arange(1, len(h) + 1) / len(h) * 100, np.cumsum(h) / h.sum() * 100, color=C1, lw=2)
ax[1].set_xlabel('% of speakers (sorted by hours)'); ax[1].set_ylabel('% of transcribed hours')
ax[1].set_title('b. Speaker concentration (745 speakers)', loc='left', fontsize=10)
ax[1].annotate('top 50 speakers = 61% of hours', (50 / 745 * 100, 61.1), (20, 35), color=INK,
               arrowprops=dict(arrowstyle='-', color=INK2))
ax[2].hist(t.syl_rate, np.arange(0.5, 8, 0.1), color=C1, edgecolor='white', linewidth=.3)
for q in (1.1, 6.2): ax[2].axvline(q, color=C2, lw=1.5, ls='--')
ax[2].set_xlabel('syllables / second'); ax[2].set_title('c. Speaking rate (dashed: exclusion bounds)', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig('results/audit/fig_durations_speakers.png', dpi=150)

# tones
tc = collections.Counter(x for s in t.norm for x in tone_sequence(s)); tot = sum(tc.values())
lab = ['U', 'H', 'R', 'L', 'F']; names = ['unmarked', 'high (´)', 'rising (ˇ)', 'low (`)', 'falling (^)']
sp = pd.read_csv('results/audit/speaker_tone_density.csv'); p = sp.m.sum() / sp.v.sum()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
vals = [100 * tc[k] / tot for k in lab]
ax[0].barh(names[::-1], vals[::-1], color=C1, height=.6)
for y, v in enumerate(vals[::-1]): ax[0].text(v + 1, y, f'{v:.2f}%', va='center', color=INK, fontsize=9)
ax[0].set_xlim(0, 65); ax[0].set_xlabel('% of tone-bearing units (3.24 M)')
ax[0].set_title('a. Tone marks per vowel', loc='left', fontsize=10)
n = np.linspace(sp.v.min(), sp.v.max(), 200); se = np.sqrt(p * (1 - p) / n)
ax[1].fill_between(n, p - 3 * se, p + 3 * se, color='#d9d9d9', label='±3 s.e. under one common rate')
ax[1].scatter(sp.v, sp.d, s=10, color=C1, label='speaker (≥500 vowels)', zorder=3)
ax[1].axhline(p, color=INK2, lw=1); ax[1].set_xscale('log')
ax[1].set_xlabel('vowels transcribed for the speaker (log)'); ax[1].set_ylabel('share of vowels with a tone mark')
ax[1].legend(frameon=False, fontsize=8, loc='lower right')
ax[1].set_title('b. Tone-marking density by speaker (funnel)', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig('results/audit/fig_tones.png', dpi=150)

if os.path.exists('results/audit/acoustic_tr0.csv'):
    r = pd.read_csv('results/audit/acoustic_tr0.csv')
    s = r.groupby('speaker_id').agg(n=('id', 'size'), f0=('f0_med', 'median'))
    s = s[s.n >= 20]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    ax[0].hist(s.f0, np.arange(80, 270, 7), color=C1, edgecolor='white')
    ax[0].set_xlabel('median F0 of speaker (Hz)'); ax[0].set_ylabel('speakers')
    ax[0].set_title('a. Speaker median F0 (115 speakers, ≥20 utts)', loc='left', fontsize=10)
    ax[1].hist(r.rms_db, np.arange(-42, -10, .5), color=C1, edgecolor='white', linewidth=.3)
    ax[1].set_xlabel('utterance RMS level (dBFS)'); ax[1].set_title('b. Level is tightly normalised', loc='left', fontsize=10)
    fig.tight_layout(); fig.savefig('results/audit/fig_acoustic.png', dpi=150)
print('ok')
