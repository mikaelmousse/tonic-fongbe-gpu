"""Extract frozen SSL hidden states (selected layers, fp16) + prosodic features at 50 Hz.

Usage: python preprocessing/features.py SPLIT_CSV AUDIO_ROOT OUT_DIR MODEL_DIR LAYERS(comma) [--max N]
Writes OUT_DIR/L{k}.f16 (concatenated frames x D), prosody.f32 (frames x 4), index.csv (id, start, n).
Prosody per frame: [speaker-utterance-normalised log-F0 (0 when unvoiced), voiced flag,
                     delta log-F0, normalised log-energy].
"""
import sys, os, argparse, numpy as np, pandas as pd, soundfile as sf, torch, pyworld as pw
from transformers import AutoModel

def prosody(x, n_frames, sr=16000):
    xd = x.astype(np.float64)
    f0, t = pw.dio(xd, sr, frame_period=20, f0_floor=60, f0_ceil=500)
    f0 = pw.stonemask(xd, f0, t, sr)
    f0 = np.pad(f0, (0, max(0, n_frames - len(f0))))[:n_frames]
    v = (f0 > 0).astype(np.float32)
    lf = np.zeros_like(f0, dtype=np.float32)
    if v.sum() > 5:
        l = np.log(f0[v > 0]); lf[v > 0] = (l - l.mean()) / (l.std() + 1e-5)
    d = np.zeros_like(lf); d[1:] = (lf[1:] - lf[:-1]) * v[1:] * v[:-1]
    hop = 320
    e = np.array([np.log(np.mean(x[i*hop:i*hop+400] ** 2) + 1e-8) for i in range(n_frames)], dtype=np.float32)
    e = (e - e.mean()) / (e.std() + 1e-5)
    return np.stack([lf, v, d, e], 1).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv'); ap.add_argument('root'); ap.add_argument('out'); ap.add_argument('model')
    ap.add_argument('layers'); ap.add_argument('--max', type=int, default=0); ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    layers = [int(k) for k in a.layers.split(',')]
    df = pd.read_csv(a.csv)
    df = df[df.audio_path.map(lambda p: os.path.exists(os.path.join(a.root, p)))]
    if a.max: df = df.iloc[:a.max]
    os.makedirs(a.out, exist_ok=True)
    fbank = a.model == 'fbank'
    if fbank:
        import torchaudio.compliance.kaldi as K
    else:
        m = AutoModel.from_pretrained(a.model).eval()
    if not fbank and hasattr(m, 'encoder') and hasattr(m.encoder, 'layers'):
        m.encoder.layers = m.encoder.layers[:max(layers)]  # drop unused top layers
    fh = {k: open(f'{a.out}/L{k}.f16', 'wb') for k in layers}
    fp = open(f'{a.out}/prosody.f32', 'wb')
    idx, start = [], 0
    for i, r in enumerate(df.itertuples()):
        x, sr = sf.read(os.path.join(a.root, r.audio_path), dtype='float32')
        xt = torch.from_numpy((x - x.mean()) / (x.std() + 1e-7))[None]
        with torch.inference_mode():
            if fbank:
                hs = [K.fbank(torch.from_numpy(x)[None] * 32768, num_mel_bins=80, frame_length=25,
                              frame_shift=20, dither=0.0)[None]]
            else:
                hs = m(xt, output_hidden_states=True).hidden_states
        n = hs[0].shape[1]
        for k in layers:
            fh[k].write(hs[k][0].numpy().astype(np.float16).tobytes())
        fp.write(prosody(x, n).tobytes())
        idx.append((r.id, start, n)); start += n
        if i % 200 == 0: print(i, len(df), flush=True)
    for f in list(fh.values()) + [fp]: f.close()
    pd.DataFrame(idx, columns=['id', 'start', 'n']).merge(df, on='id').to_csv(f'{a.out}/index.csv', index=False)
    print('done', len(idx), 'frames', start)

if __name__ == '__main__':
    main()
