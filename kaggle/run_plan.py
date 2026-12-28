"""GPU run plan for the journal version (Kaggle, 2 x T4).

Each entry: run id -> arguments of training/finetune.py. Estimated hours are placeholders until the pilot
notebook (01_pilot) has measured the real speed; recompute them with `python kaggle/run_plan.py SPEED.json`.

Blocks
  A  real annotation noise, memorisation regime: full fine-tuning of mHuBERT-147 on 100 h, 3 seeds
  B  controlled synthetic noise (H -> U omissions, speaker-dependent rates), 50 h: does ToNiC recover clean tones?
  C  second encoder (MMS-300M), 100 h
  D  data scaling (20 h, 50 h), complements A
  E  factorised head with ToNiC (optional)
"""
import json, sys

ENC = {'mhubert': 'utter-project/mHuBERT-147', 'mms': 'facebook/mms-300m', 'xlsr': 'facebook/wav2vec2-xls-r-300m'}
PRIOR = '--q_init results/tone_confusion_prior.json'
TONIC = f'--noise speaker --noise_lr 1e-2 --lam_eps 0.02 --lam_b 1e-3 {PRIOR}'
FIXED = f'--noise global --freeze_noise --lam_eps 0 --lam_b 0 {PRIOR}'
EPOCHS = {'train20': 20, 'train50': 12, 'train100': 8}


def run(enc, train, extra='', seed=0, head='flat'):
    return (f'--encoder {ENC[enc]} --train {train} --head {head} --epochs {EPOCHS[train]} --seed {seed} '
            f'--max_seconds {160 if enc == "mhubert" else 100} {"" if enc == "mhubert" else "--grad_ckpt"} {extra}').split()


PLAN = {}
for s in (0, 1, 2):
    PLAN[f'A_base_s{s}'] = run('mhubert', 'train100', '', s)
    PLAN[f'A_tonic_s{s}'] = run('mhubert', 'train100', TONIC, s)
    PLAN[f'A_fixedT_s{s}'] = run('mhubert', 'train100', FIXED, s)
for r in (10, 20, 30):
    inj = f'--inject_rate 0.{r // 10} --inject_mode speaker --eps_max 0.7'  # speaker rates reach 2 x mean
    PLAN[f'B_inj{r}_base'] = run('mhubert', 'train50', inj)
    PLAN[f'B_inj{r}_tonic'] = run('mhubert', 'train50', f'{inj} {TONIC}')
    PLAN[f'B_inj{r}_oracleT'] = run('mhubert', 'train50', f'{inj} {FIXED} --oracle_T')  # T known, not learned
    for s in (1, 2):  # extra seeds (the seed also changes the injected-noise realisation, same for both systems)
        PLAN[f'B_inj{r}_base_s{s}'] = run('mhubert', 'train50', inj, s)
        PLAN[f'B_inj{r}_oracleT_s{s}'] = run('mhubert', 'train50', f'{inj} {FIXED} --oracle_T', s)
# journal version: channel estimated from repeated transcriptions, learned channel restricted to the oracle family
# (with and without the least-noise penalty), misspecified known channel, label smoothing, more encoders
for r in (30, 20):
    inj = f'--inject_rate 0.{r // 10} --inject_mode speaker --eps_max 0.7'
    PLAN[f'B_inj{r}_estT'] = run('mhubert', 'train50', f'{inj} {FIXED} --est_T cond')
inj30 = '--inject_rate 0.3 --inject_mode speaker --eps_max 0.7'
PLAN['B_inj30_estTsym'] = run('mhubert', 'train50', f'{inj30} {FIXED} --est_T sym')
PLAN['B_inj30_learnHU'] = run('mhubert', 'train50', f'{inj30} --noise hu --noise_lr 1e-2 --lam_eps 0.02 --lam_b 1e-3 {PRIOR}')
PLAN['B_inj30_learnHU_nopen'] = run('mhubert', 'train50', f'{inj30} --noise hu --noise_lr 1e-2 --lam_eps 0 --lam_b 0 {PRIOR}')
for m in (15, 45):
    PLAN[f'B_inj30_misT{m}'] = run('mhubert', 'train50', f'{inj30} {FIXED} --oracle_T --oracle_rate 0.{m:02d}')
PLAN['B_inj30_ls'] = run('mhubert', 'train50', f'{inj30} --label_smoothing 0.1')
# second seed (seed 1, same noise realisation as B_inj30_base_s1 / B_inj30_oracleT_s1) for the two channels without the true rate
PLAN['B_inj30_estT_s1'] = run('mhubert', 'train50', f'{inj30} {FIXED} --est_T cond', 1)
PLAN['B_inj30_learnHU_nopen_s1'] = run('mhubert', 'train50', f'{inj30} --noise hu --noise_lr 1e-2 --lam_eps 0 --lam_b 0 {PRIOR}', 1)
# second seed at 20 % (seed 1): estimated channel next to B_inj20_base_s1 / B_inj20_oracleT_s1
PLAN['B_inj20_estT_s1'] = run('mhubert', 'train50', '--inject_rate 0.2 --inject_mode speaker --eps_max 0.7 ' + FIXED + ' --est_T cond', 1)
# published-method baselines at 30 % (seeds 0 and 1): revision of the estimated channel (T-Revision-style: slack learned
# on top of the estimate, no penalty) and a noise-robust loss (generalised cross-entropy on the per-token CTC likelihood)
for s in (0, 1):
    sfx = '' if s == 0 else f'_s{s}'
    PLAN[f'B_inj30_estTrev{sfx}'] = run('mhubert', 'train50', f'{inj30} --noise global --lam_eps 0 --lam_b 0 {PRIOR} '
                                        '--est_T cond --revise_T --noise_lr 1e-4', s)
    PLAN[f'B_inj30_gce{sfx}'] = run('mhubert', 'train50', f'{inj30} --gce_q 0.7', s)
PLAN['C_xlsr_base'] = run('xlsr', 'train100')
PLAN['C_mms_base'] = run('mms', 'train100')
PLAN['C_mms_tonic'] = run('mms', 'train100', TONIC)
for t in ('train20', 'train50'):
    PLAN[f'D_{t}_base'] = run('mhubert', t)
    PLAN[f'D_{t}_tonic'] = run('mhubert', t, TONIC)
PLAN['E_fact_tonic'] = run('mhubert', 'train100', TONIC, head='fact')

PRIORITY = (['A_base_s0', 'A_tonic_s0', 'B_inj20_base', 'B_inj20_tonic', 'A_fixedT_s0']
            + ['B_inj10_base', 'B_inj10_tonic', 'B_inj30_base', 'B_inj30_tonic']
            + ['B_inj20_oracleT', 'B_inj30_oracleT', 'B_inj10_oracleT']
            + [f'B_inj{r}_{m}_s{s}' for s in (1, 2) for r in (30, 20, 10) for m in ('base', 'oracleT')]
            + ['B_inj30_estT', 'B_inj20_estT', 'B_inj30_estTsym', 'B_inj30_learnHU', 'B_inj30_learnHU_nopen',
               'B_inj30_misT15', 'B_inj30_misT45', 'B_inj30_ls', 'C_xlsr_base', 'B_inj30_estT_s1', 'B_inj30_learnHU_nopen_s1', 'B_inj20_estT_s1',
               'B_inj30_estTrev', 'B_inj30_estTrev_s1', 'B_inj30_gce', 'B_inj30_gce_s1']
            + ['A_base_s1', 'A_tonic_s1', 'A_base_s2', 'A_tonic_s2', 'A_fixedT_s1', 'A_fixedT_s2']
            + ['C_mms_base', 'C_mms_tonic', 'D_train20_base', 'D_train20_tonic', 'D_train50_base', 'D_train50_tonic',
               'E_fact_tonic'])
assert sorted(PRIORITY) == sorted(PLAN)

if __name__ == '__main__':
    # optional: estimate GPU hours from pilot speed files {encoder: hours per epoch on train100}
    speed = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {'mhubert': 0.5, 'mms': 1.5}
    tot = 0
    for k in PRIORITY:
        a = PLAN[k]; enc = 'mms' if 'mms-300m' in ' '.join(a) else 'mhubert'
        tr = a[a.index('--train') + 1]; h = speed[enc] * int(tr[5:]) / 100 * EPOCHS[tr] + 0.2
        tot += h
        print(f'{k:18s} {h:5.1f} h   cumulative {tot:6.1f} h  ({tot / 30:.1f} Kaggle weeks)')
