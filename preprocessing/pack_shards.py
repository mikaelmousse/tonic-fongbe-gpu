"""Kaggle data preparation without ever holding the full corpus on disk.
For each JML-fon-speech-v1 archive: download (~2 GB), verify SHA-256, copy the needed WAVs straight into
uncompressed ~1 GB shard tars, delete the archive. Then write shards_index.csv (member -> shard, byte offset,
size) so that training reads each WAV by random access, with no extraction step.

python preprocessing/pack_shards.py NEEDED_LIST OUT_DIR [--tmp DIR]
"""
import sys, os, io, tarfile, hashlib, argparse, pandas as pd
from huggingface_hub import hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument('needed'); ap.add_argument('out'); ap.add_argument('--tmp', default='/tmp/jml')
ap.add_argument('--shard_gb', type=float, default=1.0); ap.add_argument('--sums', default='data/raw/SHA256SUMS')
a = ap.parse_args()
need = set(open(a.needed).read().split())
sums = dict(reversed(l.split()) for l in open(a.sums))
os.makedirs(a.out, exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
shard_id, cur, cur_bytes, done = 0, None, 0, set()

def new_shard():
    global shard_id, cur, cur_bytes
    if cur: cur.close()
    cur = tarfile.open(f'{a.out}/shard_{shard_id:03d}.tar', 'w'); shard_id += 1; cur_bytes = 0

new_shard()
for tname in sorted(k for k in sums if k.startswith('audio_')):
    p = hf_hub_download('JaimeMaLangue/JML-fon-speech-v1', tname, repo_type='dataset', local_dir=a.tmp)
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    assert h.hexdigest() == sums[tname], f'checksum mismatch for {tname}'
    n = 0
    with tarfile.open(p) as src:
        for m in src:
            if m.isfile() and m.name in need and m.name not in done:
                data = src.extractfile(m).read()
                ti = tarfile.TarInfo(m.name); ti.size = len(data)
                cur.addfile(ti, io.BytesIO(data)); cur_bytes += len(data); done.add(m.name); n += 1
                if cur_bytes > a.shard_gb * 2**30: new_shard()
    os.remove(p)
    print(f'{tname}: sha ok, {n} files packed, {len(done)}/{len(need)} total', flush=True)
cur.close()
rows = []
for f in sorted(os.listdir(a.out)):
    if f.endswith('.tar'):
        with tarfile.open(f'{a.out}/{f}') as t:
            rows += [(m.name, f, m.offset_data, m.size) for m in t if m.isfile()]
pd.DataFrame(rows, columns=['name', 'shard', 'offset', 'size']).to_csv(f'{a.out}/shards_index.csv', index=False)
missing = need - done
print(f'index: {len(rows)} files; missing: {len(missing)}')
assert not missing, list(missing)[:5]
