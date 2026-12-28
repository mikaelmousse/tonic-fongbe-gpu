"""High-tone marking ratio: number of high tones (acute accent, U+0301 after NFD) written by the system divided by
the number in the reference, on a split. Below 1: the system under-marks high tones (the bias that omissions teach).
Usage: python evaluation/high_tone_ratio.py ROOT [ROOT ...]"""
import sys, os, glob, unicodedata, json
import pandas as pd
ACUTE = '\u0301'


def n_high(s):
    return unicodedata.normalize('NFD', str(s)).count(ACUTE)


def main(roots):
    out = {}
    for r in roots:
        for d in sorted(glob.glob(os.path.join(r, '*'))):
            run = os.path.basename(d)
            if run in out: continue
            o = {}
            for split in ('test_unseen', 'agree'):
                p = os.path.join(d, f'hyp_{split}.csv')
                if not os.path.exists(p): continue
                h = pd.read_csv(p, keep_default_na=False)
                hr, rr = sum(map(n_high, h.hyp)), sum(map(n_high, h.ref))
                o[split] = round(hr / rr, 3)
            if o: out[run] = o
    for k, v in out.items(): print(f'{k:28s} {v}')
    os.makedirs('results', exist_ok=True); json.dump(out, open('results/high_tone_ratio.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
