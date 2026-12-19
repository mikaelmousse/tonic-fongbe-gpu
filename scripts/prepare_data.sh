#!/bin/sh
# 1) metadata, normalisation and text audit, 2) splits, 3) verified audio download.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/raw results/audit
python3 -c "from huggingface_hub import hf_hub_download as d; [d('JaimeMaLangue/JML-fon-speech-v1', f, repo_type='dataset', local_dir='data/raw') for f in ['README.md','SHA256SUMS','transcribed.csv','untranscribed.csv']]"
python3 preprocessing/build_norm.py
python3 preprocessing/make_splits.py
python3 preprocessing/select_subsets.py
(cd data/splits && sha256sum -c ../splits_ids/SHA256SUMS_full_splits)
python3 preprocessing/make_probe_sets.py
cat data/splits/probe_train.csv data/splits/probe_dev.csv | cut -d, -f2 | grep '^audio/' >> data/needed_audio.txt || true
# Downloads each archive (~2 GB, 27 in total), checks SHA256, keeps only the needed WAVs, deletes the archive.
python3 preprocessing/fetch_audio.py data/needed_audio.txt
