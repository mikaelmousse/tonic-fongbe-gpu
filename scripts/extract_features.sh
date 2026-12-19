#!/bin/sh
# Frozen mHuBERT-147 (layer 7) + prosody for every split, all 12 layers for the probe sets, log-Mel for E0.
set -e
cd "$(dirname "$0")/.."
python3 -c "from huggingface_hub import snapshot_download as s; s('utter-project/mHuBERT-147', local_dir='checkpoints/pretrained/mHuBERT-147', allow_patterns=['*.json','*.safetensors','*.txt','*.md'])"
M=checkpoints/pretrained/mHuBERT-147
for s in dev15 test_unseen agree train20; do
  python3 preprocessing/features.py data/splits/$s.csv data data/feats/${s}_mhubert $M 7
  python3 preprocessing/features.py data/splits/$s.csv data data/feats/${s}_fbank fbank 0
done
for s in probe_train probe_dev; do
  python3 preprocessing/features.py data/splits/$s.csv data data/feats/${s}_mhubert $M 1,2,3,4,5,6,7,8,9,10,11,12
done
