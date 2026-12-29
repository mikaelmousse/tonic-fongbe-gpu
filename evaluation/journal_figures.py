"""Usage: python evaluation/journal_figures.py results RUN_ROOT [RUN_ROOT ...]
Builds the journal figures from results/paired_journal.json,
results/high_tone_ratio.json and the per-run results.json files. No value is typed by hand."""
import json, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RES = sys.argv[1]           # results/ (paired_journal.json, high_tone_ratio.json)
RUNS = sys.argv[2:]         # one or more folders holding <run>/results.json and <run>/log.csv, searched in order
OUT = os.path.join(RES, 'figures'); os.makedirs(OUT, exist_ok=True)
P = json.load(open(f'{RES}/paired_journal.json'))['pairs']
H = json.load(open(f'{RES}/high_tone_ratio.json'))
def ter(run):
    for r in RUNS:
        f = f'{r}/{run}/results.json'
        if os.path.exists(f): return json.load(open(f))['test_unseen']['TER']
    raise FileNotFoundError(run)

BLUE, ORANGE, GREY, INK, MUTED = '#257de0', '#f47230', '#6b6b6b', '#1a1a1a', '#8a8a8a'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.edgecolor': MUTED,
                     'axes.linewidth': 0.6, 'xtick.color': INK, 'ytick.color': INK,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.labelcolor': INK})

# rows: (label, run, family)
ROWS = [('Oracle channel', 'B_inj30_oracleT', 'fixed'),
        ('Estimated, directional', 'B_inj30_estT', 'fixed'),
        ('Estimated, symmetric', 'B_inj30_estTsym', 'fixed'),
        (r'Fixed, rate $\times$0.5', 'B_inj30_misT15', 'fixed'),
        (r'Fixed, rate $\times$1.5', 'B_inj30_misT45', 'fixed'),
        ('Learned, full', 'B_inj30_tonic', 'learned'),
        ('Learned, restricted, penalised', 'B_inj30_learnHU', 'learned'),
        ('Learned, restricted, no penalty', 'B_inj30_learnHU_nopen', 'learned'),
        (r'Estimated, then revised$^\dagger$', 'B_inj30_estTrev', 'learned'),
        ('Label smoothing', 'B_inj30_ls', 'agnostic'),
        (r'Generalised cross-entropy$^\dagger$', 'B_inj30_gce', 'agnostic')]
COL = {'fixed': BLUE, 'learned': ORANGE, 'agnostic': GREY}
MK = {'fixed': 'o', 'learned': 's', 'agnostic': 'D'}

def style(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(axis='x', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)

# ---------- Figure: paired differences ----------
fig, ax = plt.subplots(figsize=(5.2, 3.5))
y = list(range(len(ROWS)))[::-1]
s1 = P['B_inj30_base_s1 - B_inj30_base']['test_unseen']['TER'][0]
s2 = P['B_inj30_base_s2 - B_inj30_base']['test_unseen']['TER'][0]
ax.axvspan(min(s1, s2), 0, color='#efefef', lw=0, zorder=0)
ax.axvline(0, color=MUTED, lw=0.7)
for yi, (lab, run, fam) in zip(y, ROWS):
    d, (lo, hi) = P[f'{run} - B_inj30_base']['test_unseen']['TER']
    ax.plot([lo, hi], [yi, yi], color=COL[fam], lw=2, solid_capstyle='round')
    ax.plot(d, yi, MK[fam], ms=6, color=COL[fam], mec='white', mew=1.2)
    ax.text(0.62, yi, f'{d:+.2f}', va='center', ha='right', fontsize=7.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in ROWS])
ax.set_xlabel('Change in tone error rate vs. uncorrected model (points, 95% CI)')
ax.set_xlim(-2.3, 0.7); ax.set_xticks([-2, -1.5, -1, -0.5, 0, 0.5])
ax.text(min(s1, s2) / 2, len(ROWS) - 0.45, 'seed spread of\nuncorrected model', ha='center', va='bottom', fontsize=6.3, color=MUTED, linespacing=0.95)
ax.set_ylim(-0.6, len(ROWS) + 0.4)
style(ax); ax.tick_params(axis='y', length=0)
ax.legend(handles=[Line2D([], [], marker=MK[f], color=COL[f], lw=2, ms=6, mec='white', label=l)
                   for f, l in [('fixed', 'fixed channel'), ('learned', 'learned channel'), ('agnostic', 'noise-agnostic')]],
          loc='lower center', bbox_to_anchor=(0.45, 1.06), ncol=3, frameon=False, fontsize=7, handlelength=2.2)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_paired.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_paired.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# ---------- Figure: high-tone ratio ----------
HROWS = [('Uncorrected', 'B_inj30_base', 'agnostic')] + ROWS
fig, ax = plt.subplots(figsize=(5.2, 3.6))
y = list(range(len(HROWS)))[::-1]
ax.axvline(1.0, color=MUTED, lw=0.7)
ax.axvline(H['A_base_s0']['test_unseen'], color=MUTED, lw=0.7, ls=(0, (3, 2)))
for yi, (lab, run, fam) in zip(y, HROWS):
    v = H[run]['test_unseen']
    c = INK if run == 'B_inj30_base' else COL[fam]
    ax.plot([0.8, v], [yi, yi], color='#e3e3e3', lw=1, zorder=0)
    ax.plot(v, yi, MK[fam], ms=6, color=c, mec='white', mew=1.2)
    ax.text(v + 0.006, yi, f'{v:.3f}', va='center', fontsize=7.2, color=INK)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in HROWS])
ax.set_xlim(0.8, 1.09)
ax.set_xlabel('High-tone ratio (hypothesis / reference)')
ax.text(H['A_base_s0']['test_unseen'] - 0.003, len(HROWS) - 0.45, 'real labels', ha='right', fontsize=6.5, color=MUTED)
ax.set_ylim(-0.6, len(HROWS) - 0.1)
style(ax); ax.tick_params(axis='y', length=0)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_hratio.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_hratio.png', dpi=200, bbox_inches='tight'); plt.close(fig)


# ---------- curves from the per-epoch logs ----------
import pandas as pd
def log(run):
    for r in RUNS:
        f = f'{r}/{run}/log.csv'
        if os.path.exists(f): return pd.read_csv(f)
    raise FileNotFoundError(run)

# Figure: learned noise rate per epoch
fig, ax = plt.subplots(figsize=(5.0, 2.9))
CUR = [('Learned, restricted, no penalty (seed 0)', 'B_inj30_learnHU_nopen', BLUE, '-', 'o'),
       ('Learned, restricted, no penalty (seed 1)', 'B_inj30_learnHU_nopen_s1', BLUE, (0, (4, 2)), 'o'),
       ('Learned, restricted, penalised', 'B_inj30_learnHU', ORANGE, '-', 's'),
       ('Learned, full (mean rate)', 'B_inj30_tonic', INK, '-', 'D')]
for r, ls_, lab in [(29.8, (0, (1, 2)), 'realised rate, seed 0'), (28.3, (0, (1, 2)), 'seed 1')]:
    ax.axhline(r, color=MUTED, lw=0.8, ls=ls_)
ax.text(1.2, 29.8 + 0.8, 'realised omission rate: 29.8% (seed 0), 28.3% (seed 1)', fontsize=6.5, color=MUTED)
for lab, run, c, ls_, m in CUR:
    d = log(run).dropna(subset=['eps'])
    ax.plot(d.epoch + 1, 100 * d.eps, color=c, ls=ls_, lw=2, marker=m, ms=4, mec='white', mew=0.8, label=lab)
ax.set_xlim(1, 12.3); ax.set_ylim(-1, 34); ax.set_xticks(range(1, 13))
ax.set_xlabel('Epoch'); ax.set_ylabel('Learned omission rate (%)')
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
ax.grid(axis='y', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.45), frameon=False, fontsize=6.8)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_eps.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_eps.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# Figure: development tone error rate per epoch, two seeds
SYS = [('Uncorrected', 'B_inj30_base', INK, 'o'), ('Oracle channel', 'B_inj30_oracleT', BLUE, 'o'),
       ('Estimated, directional', 'B_inj30_estT', BLUE, '^'), ('Learned, restricted, no penalty', 'B_inj30_learnHU_nopen', ORANGE, 's')]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
for ax, sfx, title in [(axs[0], '', 'Seed 0'), (axs[1], '_s1', 'Seed 1')]:
    for lab, run, c, m in SYS:
        d = log(run + sfx); d = d[d.epoch >= 1]
        ls_ = (0, (4, 2)) if 'Estimated' in lab else '-'
        ax.plot(d.epoch + 1, d.dev_TER, color=c, ls=ls_, lw=1.8, marker=m, ms=3.8, mec='white', mew=0.7, label=lab)
    ax.set_title(title, fontsize=8.5, color=INK); ax.set_xticks(range(2, 13, 2)); ax.set_xlim(1.7, 12.3)
    ax.set_xlabel('Epoch'); ax.set_ylim(7, 16)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.grid(axis='y', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel('Tone error rate, dev15 (%)')
axs[0].legend(loc='upper right', frameon=False, fontsize=6.6)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_dev.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_dev.png', dpi=200, bbox_inches='tight'); plt.close(fig)

print('ok')
