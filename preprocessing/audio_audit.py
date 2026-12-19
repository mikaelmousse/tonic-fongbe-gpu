"""Acoustic audit of extracted WAV files: format, duration check, level, clipping, silence, SNR proxy, F0."""
import sys, os, numpy as np, pandas as pd, soundfile as sf, pyworld as pw
from multiprocessing import Pool

def analyse(args):
    uid, path, dur_csv = args
    try:
        info = sf.info(path)
        x, sr = sf.read(path, dtype='float64')
    except Exception as e:
        return dict(id=uid, error=str(e))
    if x.ndim > 1: x = x.mean(1)
    dur = len(x) / sr
    fl = int(0.025 * sr); hop = int(0.010 * sr)
    nfr = max(1, 1 + (len(x) - fl) // hop)
    fr = np.lib.stride_tricks.sliding_window_view(x, fl)[::hop][:nfr]
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    p10, p90 = np.percentile(e, [10, 90])
    lead = np.argmax(e > p10 + 10) * 0.01 if (e > p10 + 10).any() else dur
    trail = (len(e) - len(e) + np.argmax(e[::-1] > p10 + 10)) * 0.01 if (e > p10 + 10).any() else dur
    f0, tt = pw.dio(x, sr, frame_period=10, f0_floor=60, f0_ceil=500)
    f0 = pw.stonemask(x, f0, tt, sr)
    v = f0[f0 > 0]
    return dict(id=uid, sr=sr, ch=info.channels, subtype=info.subtype, dur=dur, dur_csv=dur_csv,
                peak=np.abs(x).max(), clip_frac=(np.abs(x) > 0.999).mean(), rms_db=10*np.log10((x**2).mean()+1e-12),
                snr_proxy=p90 - p10, lead_sil=lead, trail_sil=trail, voiced_frac=(f0 > 0).mean(),
                f0_med=np.median(v) if len(v) else np.nan, f0_p10=np.percentile(v,10) if len(v) else np.nan,
                f0_p90=np.percentile(v,90) if len(v) else np.nan)

if __name__ == '__main__':
    csv, root, out = sys.argv[1:4]
    df = pd.read_csv(csv)
    df = df[df.audio_path.map(lambda p: os.path.exists(os.path.join(root, p)))]
    args = [(r.id, os.path.join(root, r.audio_path), r.duration) for r in df.itertuples()]
    with Pool(2) as p:
        res = p.map(analyse, args, chunksize=50)
    r = pd.DataFrame(res).merge(df.drop(columns=['audio_path']), on='id')
    r.to_csv(out, index=False); print(len(r), 'rows ->', out)
