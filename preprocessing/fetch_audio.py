"""Download each archive, verify SHA256, extract only the needed WAVs, delete the archive."""
import sys, os, tarfile, hashlib
from huggingface_hub import hf_hub_download
need = set(open(sys.argv[1]).read().split())
sums = dict(reversed(l.split()) for l in open('data/raw/SHA256SUMS'))
tars = sorted(k for k in sums if k.startswith('audio_'))
for tname in tars:
    p = f'data/raw/{tname}'
    if not os.path.exists(p):
        p = hf_hub_download('JaimeMaLangue/JML-fon-speech-v1', tname, repo_type='dataset', local_dir='data/raw')
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    ok = h.hexdigest() == sums[tname]
    n = 0
    with tarfile.open(p) as tf:
        for m in tf:
            if m.name in need and not os.path.exists('data/' + m.name):
                tf.extract(m, 'data', filter='data'); n += 1
    os.remove(p)
    print(tname, 'sha_ok', ok, 'extracted', n, flush=True)
