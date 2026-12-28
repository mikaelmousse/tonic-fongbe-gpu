"""Export a fine-tuned checkpoint (training/finetune.py, flat head) to a standard Hugging Face CTC repository
(model + feature extractor + CTC tokenizer), loadable with trust_remote_code=False, e.g. for FonBench.

The 59 output symbols become the tokenizer vocabulary: id 0 = blank (pad token), id 1 = word delimiter "|",
then the 22 consonants and the 35 toned vowels written in NFD (vowel + combining tone mark, nothing for unmarked).
The tone-noise channel is a training-time device only and is not exported: inference uses the clean emission.

Usage:
  python tools/export_hf.py --ckpt experiments/C_xlsr_base/best_model.pt --encoder facebook/wav2vec2-xls-r-300m --out hf_export
  python tools/export_hf.py --check   # self-test with a randomly initialised head (no checkpoint needed)
"""
import argparse, json, os, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import (AutoConfig, AutoModelForCTC, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor,
                          Wav2Vec2Processor)
from models.tonic import CONS, VOW, TONES, MARK, NC, greedy
from models.finetune_model import FineTuneASR


def vocab():
    toks = ['<pad>', '|'] + CONS + [v + MARK[t] for v in VOW for t in TONES]
    assert len(toks) == NC and len(set(toks)) == NC
    return {t: i for i, t in enumerate(toks)}


def export(model, enc_dir, out):
    cfg = AutoConfig.from_pretrained(enc_dir)
    cfg.update(dict(vocab_size=NC, pad_token_id=0, ctc_loss_reduction='mean', layerdrop=0.0,
                    mask_time_prob=0.0, apply_spec_augment=False))
    hf = AutoModelForCTC.from_config(cfg)
    base = getattr(hf, hf.base_model_prefix)
    missing, unexpected = base.load_state_dict(model.enc.state_dict(), strict=False)
    assert not unexpected and all('masked_spec_embed' in k for k in missing), (missing, unexpected)
    hf.lm_head.load_state_dict(model.out.state_dict())
    hf.eval()
    os.makedirs(out, exist_ok=True)
    json.dump(vocab(), open(os.path.join(out, 'vocab.json'), 'w'), ensure_ascii=False, indent=1)
    tok = Wav2Vec2CTCTokenizer(os.path.join(out, 'vocab.json'), unk_token='<pad>', pad_token='<pad>',
                               word_delimiter_token='|')
    layer_norm = cfg.feat_extract_norm == 'layer'
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True,
                                  return_attention_mask=layer_norm)
    Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok).save_pretrained(out)
    hf.save_pretrained(out)
    return hf


def load_finetuned(ckpt, enc_dir):
    m = FineTuneASR(enc_dir, 'flat', 'none', 1, None, mask_time_prob=0.0, layerdrop=0.0)
    if ckpt:
        sd = torch.load(ckpt, map_location='cpu')
        sd = {k: v for k, v in sd.items() if not k.startswith('noise.')}
        m.load_state_dict(sd, strict=False)
    return m.eval()


@torch.no_grad()
def check(m, out, n=3):
    """Same audio through the training model and the exported repository: logits and decoded text must match."""
    proc = Wav2Vec2Processor.from_pretrained(out); hf = AutoModelForCTC.from_pretrained(out).eval()
    rng = np.random.default_rng(0)
    for k in range(n):
        x = rng.standard_normal(16000 + 4000 * k).astype('float32') * 0.1
        xn = (x - x.mean()) / (x.std() + 1e-7)
        lp, lens, _ = m(torch.from_numpy(xn)[None], torch.tensor([len(xn)]))
        ours = greedy(lp, lens)[0]
        inp = proc(x, sampling_rate=16000, return_tensors='pt')
        logits = hf(**inp).logits
        theirs = proc.batch_decode(logits.argmax(-1))[0]
        d = (logits.log_softmax(-1) - lp).abs().max().item()
        print(f'utt {k}: max |log p diff| {d:.2e} | ours "{ours[:40]}" | hf "{theirs[:40]}" | equal {ours == theirs}')
        assert d < 1e-3 and ours == theirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=''); ap.add_argument('--encoder', default='utter-project/mHuBERT-147')
    ap.add_argument('--out', default='hf_export'); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    m = load_finetuned(a.ckpt, a.encoder)
    if a.check and not a.ckpt:
        torch.manual_seed(0); torch.nn.init.normal_(m.out.weight, std=0.5)  # random head: non-trivial outputs
        a.out = tempfile.mkdtemp()
    export(m, a.encoder, a.out)
    check(m, a.out)
    print('exported to', a.out)


if __name__ == '__main__':
    main()
