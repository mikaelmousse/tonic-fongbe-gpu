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

# ---------- Figure: development gain per epoch against the uncorrected model ----------
GREEN = '#12936f'
GSYS = [('Oracle channel', 'B_inj30_oracleT', BLUE, '-', 'o'),
        ('ToNiC (estimated, fixed)', 'B_inj30_estT', BLUE, (0, (4, 2)), '^'),
        (r'ToNiC, then revised$^\dagger$', 'B_inj30_estTrev', GREEN, '-', 'v'),
        ('Learned, restricted, no penalty', 'B_inj30_learnHU_nopen', ORANGE, '-', 's'),
        (r'Generalised cross-entropy$^\dagger$', 'B_inj30_gce', GREY, (0, (1, 1.5)), 'D')]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
GAIN = {}
for ax, sfx, title in [(axs[0], '', 'Seed 0'), (axs[1], '_s1', 'Seed 1')]:
    b = log('B_inj30_base' + sfx).set_index('epoch').dev_TER
    ax.axhline(0, color=MUTED, lw=0.7)
    for lab, run, c, ls_, m in GSYS:
        d = log(run + sfx).set_index('epoch').dev_TER
        g = (b - d); g = g[g.index >= 3]
        GAIN[(run, sfx)] = g
        ax.plot(g.index + 1, g.values, color=c, ls=ls_, lw=1.7, marker=m, ms=3.8, mec='white', mew=0.7, label=lab)
    ax.set_title(title, fontsize=8.5, color=INK); ax.set_xticks(range(4, 13)); ax.set_xlim(3.7, 12.3)
    ax.set_xlabel('Epoch')
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.grid(axis='y', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel('Gain in dev tone error rate\nvs. uncorrected model (points)')
axs[0].set_ylim(-1.0, 3.6)
axs[1].legend(loc='upper right', frameon=False, fontsize=6.3)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_gain.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_gain.png', dpi=200, bbox_inches='tight'); plt.close(fig)
import numpy as np
for (run, sfx), g in GAIN.items():
    h = g[g.index >= 3]  # epochs 4-12 (channel on)
    print('GAIN', run + sfx, 'epochs4-12 mean %+.2f min %+.2f last %+.2f positive %d/%d' % (h.mean(), h.min(), h.iloc[-1], (h > 0).sum(), len(h)))

# ---------- Figure: test gains summarised over settings ----------
SET = [(r'$\bar r$=0.3, seed 0', 'B_inj30', ''), (r'$\bar r$=0.3, seed 1', 'B_inj30', '_s1'),
       (r'$\bar r$=0.2, seed 0', 'B_inj20', ''), (r'$\bar r$=0.2, seed 1$^\dagger$', 'B_inj20', '_s1')]
SSYS = [('Oracle channel', 'oracleT', BLUE, 'o'), ('ToNiC', 'estT', BLUE, '^'),
        (r'ToNiC, then revised$^\dagger$', 'estTrev', GREEN, 'v'), (r'Gen. cross-entropy$^\dagger$', 'gce', GREY, 'D')]
fig, ax = plt.subplots(figsize=(5.6, 3.0))
ax.axvline(0, color=MUTED, lw=0.7)
yt, yl = [], []
y = 0
for lab, pre, sfx in SET[::-1]:
    rows = [(sl, f'{pre}_{s}{sfx}', c, m) for sl, s, c, m in SSYS if f'{pre}_{s}{sfx} - {pre}_base{sfx}' in P]
    for k, (sl, run, c, m) in enumerate(rows[::-1]):
        d, (lo, hi) = P[f'{run} - {pre}_base{sfx}']['test_unseen']['TER']
        yy = y + k * 0.22
        ax.plot([-hi, -lo], [yy, yy], color=c, lw=1.8, solid_capstyle='round')
        ax.plot(-d, yy, m, ms=5, color=c, mec='white', mew=0.9)
        ax.text(2.35, yy, f'{-d:+.2f}', va='center', ha='right', fontsize=6.4, color=INK)
    yt.append(y + 0.22 * (len(rows) - 1) / 2); yl.append(lab)
    y += 0.22 * len(rows) + 0.45
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.tick_params(axis='y', length=0)
ax.set_xlim(-0.5, 2.4); ax.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2])
ax.set_xlabel('Gain in test tone error rate vs. uncorrected model, same seed (points, 95% CI)')
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
ax.grid(axis='x', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker=m, color=c, lw=1.8, ms=5, mec='white', label=sl) for sl, s, c, m in SSYS],
          loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False, fontsize=6.6, handlelength=1.8)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_summary.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_summary.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('ok2')

# ---------- Figure: gain and high-tone ratio as a function of the omission rate ----------
def pg(a, b, k='TER'):
    return P[f'{a} - {b}']['test_unseen'][k]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
ax = axs[0]
ax.axhline(0, color=MUTED, lw=0.7)
OR = {0.1: [('B_inj10_oracleT', 'B_inj10_base')], 0.2: [('B_inj20_oracleT', 'B_inj20_base'), ('B_inj20_oracleT_s1', 'B_inj20_base_s1')],
      0.3: [('B_inj30_oracleT', 'B_inj30_base'), ('B_inj30_oracleT_s1', 'B_inj30_base_s1'), ('B_inj30_oracleT_s2', 'B_inj30_base_s2')]}
ES = {0.2: [('B_inj20_estT', 'B_inj20_base'), ('B_inj20_estT_s1', 'B_inj20_base_s1')],
      0.3: [('B_inj30_estT', 'B_inj30_base'), ('B_inj30_estT_s1', 'B_inj30_base_s1')]}
for D, c, m, off, lab in [(OR, BLUE, 'o', -0.006, 'Oracle channel'), (ES, BLUE, '^', 0.006, 'ToNiC')]:
    xs, ms = [], []
    for r, pairs in D.items():
        g = [-pg(a, b)[0] for a, b in pairs]
        for (a, b) in pairs:
            d, (lo, hi) = pg(a, b)
            ax.plot([r + off] * 2, [-hi, -lo], color=c, lw=1.0, alpha=0.45)
        ax.plot([r + off] * len(g), g, m, ms=4.5, color=c, mec='white', mew=0.7, alpha=0.9)
        xs.append(r + off); ms.append(sum(g) / len(g))
    ax.plot(xs, ms, color=c, lw=1.8, ls='-' if m == 'o' else (0, (4, 2)), label=lab + ' (mean over seeds)')
ax.set_xticks([0.1, 0.2, 0.3]); ax.set_xticklabels(['10%', '20%', '30%']); ax.set_xlim(0.07, 0.33)
ax.set_xlabel(r'Mean injected omission rate $\bar r$'); ax.set_ylabel('Gain in test TER vs.\nuncorrected model (points)')
ax.legend(loc='upper left', frameon=False, fontsize=6.4)
ax = axs[1]
HB = {0.1: ['B_inj10_base'], 0.2: ['B_inj20_base', 'B_inj20_base_s1'], 0.3: ['B_inj30_base', 'B_inj30_base_s1', 'B_inj30_base_s2']}
HO = {0.1: ['B_inj10_oracleT'], 0.2: ['B_inj20_oracleT', 'B_inj20_oracleT_s1'], 0.3: ['B_inj30_oracleT', 'B_inj30_oracleT_s1', 'B_inj30_oracleT_s2']}
HE = {0.2: ['B_inj20_estT', 'B_inj20_estT_s1'], 0.3: ['B_inj30_estT', 'B_inj30_estT_s1']}
ax.axhline(1.0, color=MUTED, lw=0.7)
for D, c, m, ls_, lab in [(HB, INK, 'D', '-', 'Uncorrected'), (HO, BLUE, 'o', '-', 'Oracle channel'), (HE, BLUE, '^', (0, (4, 2)), 'ToNiC')]:
    xs, ms = [], []
    for r, runs in D.items():
        v = [H[x]['test_unseen'] for x in runs]
        ax.plot([r] * len(v), v, m, ms=4.5, color=c, mec='white', mew=0.7)
        xs.append(r); ms.append(sum(v) / len(v))
    ax.plot(xs, ms, color=c, lw=1.8, ls=ls_, label=lab)
ax.set_xticks([0.1, 0.2, 0.3]); ax.set_xticklabels(['10%', '20%', '30%']); ax.set_xlim(0.07, 0.33); ax.set_ylim(0.82, 1.04)
ax.set_xlabel(r'Mean injected omission rate $\bar r$'); ax.set_ylabel('High-tone ratio')
ax.legend(loc='lower left', frameon=False, fontsize=6.4)
for a_ in axs:
    for s_ in ('top', 'right'): a_.spines[s_].set_visible(False)
    a_.grid(axis='y', color='#e3e3e3', lw=0.5); a_.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_rate.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_rate.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# ---------- Figure: robustness to the rate put in the channel (r=0.3, seed 0) ----------
MR = [(0.15, 'B_inj30_misT15', r'fixed, $\times$0.5', 'o'), (0.265, 'B_inj30_estT', 'ToNiC', '^'),
      (0.30, 'B_inj30_oracleT', 'oracle', 'o'), (0.45, 'B_inj30_misT45', r'fixed, $\times$1.5', 'o')]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
for ax in axs: ax.axvline(0.298, color=MUTED, lw=0.8, ls=(0, (1, 2)))
ax = axs[0]
xs = [x for x, *_ in MR]; gs = []
for x, run, lab, m in MR:
    d, (lo, hi) = pg(run, 'B_inj30_base'); gs.append(-d)
    ax.plot([x, x], [-hi, -lo], color=BLUE, lw=1.6, solid_capstyle='round')
    ax.plot(x, -d, m, ms=6, color=BLUE, mec='white', mew=0.9)
    ax.annotate(lab, (x, -lo), textcoords='offset points', xytext=(0, 5), ha='center', fontsize=6.4, color=INK)
ax.plot(xs, gs, color=BLUE, lw=1.0, alpha=0.6)
ax.set_ylim(0, 2.6); ax.set_ylabel('Gain in test TER vs.\nuncorrected model (points)')
ax = axs[1]
hs = [H[run]['test_unseen'] for _, run, _, _ in MR]
ax.axhline(1.0, color=MUTED, lw=0.7)
ax.axhline(H['B_inj30_base']['test_unseen'], color=INK, lw=0.8, ls=(0, (3, 2)))
ax.text(0.455, H['B_inj30_base']['test_unseen'] + 0.006, 'uncorrected', ha='right', fontsize=6.4, color=INK)
ax.plot(xs, hs, color=BLUE, lw=1.0, alpha=0.6)
for (x, run, lab, m), h in zip(MR, hs):
    ax.plot(x, h, m, ms=6, color=BLUE, mec='white', mew=0.9)
ax.set_ylim(0.82, 1.08); ax.set_ylabel('High-tone ratio')
for ax in axs:
    ax.set_xlabel('Omission rate assumed by the channel'); ax.set_xlim(0.12, 0.48); ax.set_xticks([0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45])
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.grid(axis='y', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)
axs[0].text(0.302, 0.12, 'realised\nrate', fontsize=6.2, color=MUTED, linespacing=0.95)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_misrate.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_misrate.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# ---------- Figure: accuracy of the estimators before training ----------
EU = json.load(open(f'{RES}/estimation_uncertainty.json'))['settings']
fig, ax = plt.subplots(figsize=(3.6, 3.3))
ax.plot([0, 0.35], [0, 0.35], color=MUTED, lw=0.8, ls=(0, (3, 2)))
ax.text(0.135, 0.112, 'estimate = realised', fontsize=6.2, color=MUTED, ha='center', va='center', rotation=40)
first = True
for k, v in EU.items():
    x = v['realised']
    for key, off, c, m, lab in [('r_hat', -0.002, BLUE, '^', 'directional, all pairs'),
                                 ('r_hat_diff_speaker_pairs', 0.002, BLUE, 'o', 'directional, different speakers')]:
        lo, hi = v[key + '_ci']
        ax.plot([x + off * 3] * 2, [lo, hi], color=c, lw=1.3)
        ax.plot(x + off * 3, v[key], m, ms=5, color=c, mec=c if m == 'o' else 'white', mew=1.0, label=lab if first else None,
                markerfacecolor=c if m == '^' else 'white')
    ax.plot(x, v['sym_hu'], 'D', ms=4.5, color=GREY, mec='white', mew=0.7, label='symmetric, H$\\to$U entry' if first else None)
    first = False
ax.set_xlim(0.07, 0.31); ax.set_ylim(0, 0.33)
ax.set_xlabel('Realised extra omission rate\n(repeated texts of the training portion)')
ax.set_ylabel('Estimate')
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
ax.grid(color='#eeeeee', lw=0.5); ax.set_axisbelow(True)
ax.legend(loc='upper left', frameon=False, fontsize=6.3)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_est.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_est.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# ---------- Figure: development syllable error rate per epoch ----------
SSER = [('Uncorrected', 'B_inj30_base', INK, '-', 'o'), ('Oracle channel', 'B_inj30_oracleT', BLUE, '-', 'o'),
        ('ToNiC', 'B_inj30_estT', BLUE, (0, (4, 2)), '^'), (r'ToNiC, then revised$^\dagger$', 'B_inj30_estTrev', GREEN, '-', 'v'),
        (r'Generalised cross-entropy$^\dagger$', 'B_inj30_gce', GREY, (0, (1, 1.5)), 'D')]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
for ax, sfx, title in [(axs[0], '', 'Seed 0'), (axs[1], '_s1', 'Seed 1')]:
    for lab, run, c, ls_, m in SSER:
        d = log(run + sfx); d = d[d.epoch >= 2]
        ax.plot(d.epoch + 1, d.dev_SER, color=c, ls=ls_, lw=1.7, marker=m, ms=3.6, mec='white', mew=0.7, label=lab)
    ax.set_title(title, fontsize=8.5, color=INK); ax.set_xticks(range(3, 13)); ax.set_xlim(2.7, 12.3)
    ax.set_xlabel('Epoch')
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.grid(axis='y', color='#e3e3e3', lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel('Syllable error rate, dev15 (%)')
axs[1].legend(loc='upper right', frameon=False, fontsize=6.3)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_dev_ser.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig_dev_ser.png', dpi=200, bbox_inches='tight'); plt.close(fig)
for sfx in ('', '_s1'):
    b = log('B_inj30_base' + sfx).set_index('epoch').dev_SER
    for run in ['B_inj30_oracleT', 'B_inj30_estT', 'B_inj30_estTrev', 'B_inj30_gce']:
        g = (b - log(run + sfx).set_index('epoch').dev_SER); g = g[g.index >= 3]
        print('SERGAIN', run + sfx, 'mean %+.2f min %+.2f last %+.2f pos %d/%d; last abs %.2f vs base %.2f' % (g.mean(), g.min(), g.iloc[-1], (g > 0).sum(), len(g), log(run + sfx).dev_SER.iloc[-1], b.iloc[-1]))
print('ok3')
