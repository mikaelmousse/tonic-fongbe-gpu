"""Kaggle notebook 05_check_hf (CPU): reload the published model from the Hugging Face Hub with the standard
Transformers classes and check that it reproduces the test_unseen hypotheses of run C_xlsr_base.
Inputs: outputs of 00_prepare_data (audio shards) and 02_train (hyp_test_unseen.csv of C_xlsr_base); Internet on.
Result of the public run: identical to the training-time hypotheses: 40/40."""
import glob, os, io, subprocess, sys, unicodedata
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import AutoProcessor, AutoModelForCTC
from huggingface_hub import hf_hub_download
REPO = "mikaelmousse/fongbe-asr-xlsr300m-tones"
idx = glob.glob("/kaggle/input/**/jml_gpu/shards/shards_index.csv", recursive=True)[0]
root = os.path.dirname(idx); ix = pd.read_csv(idx).set_index("name")
hyp = pd.read_csv(glob.glob("/kaggle/input/**/C_xlsr_base/hyp_test_unseen.csv", recursive=True)[0])
tr = pd.read_csv(hf_hub_download("JaimeMaLangue/JML-fon-speech-v1", "transcribed.csv", repo_type="dataset")).set_index("id")
proc = AutoProcessor.from_pretrained(REPO); model = AutoModelForCTC.from_pretrained(REPO).eval()
print("loaded", REPO, "params", sum(p.numel() for p in model.parameters()) / 1e6, "M")
def read(rel):
    sh, off, size = ix.loc[rel, ["shard", "offset", "size"]]
    with open(os.path.join(root, sh), "rb") as f:
        f.seek(int(off)); buf = f.read(int(size))
    x, sr = sf.read(io.BytesIO(buf), dtype="float32")
    return (x.mean(1) if x.ndim > 1 else x), sr
N = lambda s: " ".join(unicodedata.normalize("NFC", str(s)).split())
sample = hyp.sample(n=40, random_state=0)
same = 0
for r in sample.itertuples():
    x, sr = read(tr.loc[r.id, "audio_path"]); assert sr == 16000
    inp = proc(x, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad(): out = proc.batch_decode(model(**inp).logits.argmax(-1))[0]
    ok = N(out) == N(r.hyp); same += ok
    if not ok: print("DIFF", r.id, "| hub:", N(out)[:80], "| train:", N(r.hyp)[:80])
print(f"identical to the training-time hypotheses: {same}/{len(sample)}")
r = sample.iloc[0]; print("example ref :", r.ref); print("example hub :", N(proc.batch_decode(model(**proc(read(tr.loc[r.id, 'audio_path'])[0], sampling_rate=16000, return_tensors='pt')).logits.argmax(-1))[0]))
