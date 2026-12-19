#!/bin/sh
# Tables with speaker-bootstrap CIs, paired differences vs E1, agreement-based tone scores, CPU cost.
set -e
cd "$(dirname "$0")/.."
python3 evaluation/report.py E1_flat E0_fbank,E1_flat,E2_pitchfusion,E3_fact,E4_fact_pros,E5_tonic,E6_tonic_global,E7_tonic_flat,E8_tonic_fact,E9_fixedT_flat
python3 evaluation/measure_cost.py E1_flat
python3 evaluation/audit_figures.py
