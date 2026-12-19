#!/bin/sh
# All experiments of the paper, in two single-thread lanes (fits a 2-core CPU, ~5-6 h in total).
# Restartable: finished runs (results.json) are skipped, interrupted ones resume from last.pt.
cd "$(dirname "$0")/.."
python3 experiments/layer_probe.py > results/layer_probe.log 2>&1
python3 preprocessing/tone_confusion_prior.py
run() { n=$1; shift; [ -f experiments/$n/results.json ] || python3 training/train.py --name $n "$@" --threads 1 >> experiments/$n.log 2>&1; }
V1="--noise_warmup 3"
V2="--noise speaker --noise_warmup 3 --noise_lr 1e-2 --q_init results/tone_confusion_prior.json --lam_eps 0.02 --lam_b 1e-3"
FIXED="--noise global --noise_warmup 3 --q_init results/tone_confusion_prior.json --freeze_noise --lam_eps 0 --lam_b 0"
lane1() {
  run E1_flat         --head flat --layer 7
  run E5_tonic        --head fact --prosody tone --noise speaker $V1 --layer 7
  run E2_pitchfusion  --head flat --prosody encoder --layer 7
  run E7_tonic_flat   --head flat $V2 --layer 7
  run E0_fbank        --head flat --feat fbank --layer 0 --dim 80
}
lane2() {
  run E4_fact_pros    --head fact --prosody tone --layer 7
  run E6_tonic_global --head fact --prosody tone --noise global $V1 --layer 7
  run E3_fact         --head fact --layer 7
  run E8_tonic_fact   --head fact --prosody tone $V2 --layer 7
  run E9_fixedT_flat  --head flat $FIXED --layer 7
}
lane1 & lane2 & wait
