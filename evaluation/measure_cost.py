"""End-to-end CPU cost on ONE thread: mHuBERT-147 layers 1-7 + prosody + downstream head, greedy CTC.
Reports RTF, peak RSS, parameter counts and on-disk size (fp32)."""
import sys, os, time, json, resource, numpy as np, pandas as pd, soundfile as sf, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoModel
from preprocessing.features import prosody
from models.tonic import ASR, greedy
torch.set_num_threads(1)
name = sys.argv[1]; cfg = json.load(open(f'experiments/{name}/config.json'))
enc = AutoModel.from_pretrained('checkpoints/pretrained/mHuBERT-147').eval(); enc.encoder.layers = enc.encoder.layers[:7]
head = ASR(768, head=cfg['head'], prosody_in=cfg['prosody'], noise='none', d=cfg['d'])
sd = {k: v for k, v in torch.load(f'experiments/{name}/best.pt').items() if k not in ('a', 'b.weight', 'q_logit')}
head.load_state_dict(sd); head.eval()
mu, sdv = np.load(f'experiments/{name}/norm.npy')
df = pd.read_csv('data/splits/test_unseen.csv').sample(40, random_state=0)
tot = dur = 0
for r in df.itertuples():
    x, _ = sf.read('data/' + r.audio_path, dtype='float32'); dur += len(x) / 16000
    t0 = time.time()
    with torch.inference_mode():
        h = enc(torch.from_numpy((x - x.mean()) / (x.std() + 1e-7))[None], output_hidden_states=True).hidden_states[7][0].numpy()
        p = prosody(x, len(h))
        X = torch.from_numpy(((h - mu) / sdv).astype(np.float32))[None]
        lp, l2, _ = head(X, torch.from_numpy(p)[None], torch.tensor([len(h)]))
        greedy(lp, l2)
    tot += time.time() - t0
pe = sum(p.numel() for p in enc.parameters()); ph = sum(p.numel() for p in head.parameters())
out = dict(system=name, RTF_1core=tot / dur, audio_s=dur, peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
           params_encoder_M=pe / 1e6, params_head_M=ph / 1e6, size_fp32_MB=4 * (pe + ph) / 2**20)
print(json.dumps(out, indent=1)); json.dump(out, open(f'results/cost_{name}.json', 'w'), indent=1)
