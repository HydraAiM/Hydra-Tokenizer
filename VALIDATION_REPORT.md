# Hydra Tokenizer Validation

tokenizer: `dictionary_out/dictionary_v11_120k.json`  vocab=122880

[PASS] lossless roundtrip (all eval) — 1690/1690 exact
[PASS] zero UNK across eval — 0 UNK tokens
[PASS] adversarial roundtrip — 9/9
[PASS] byte coverage 256/256 — 256/256
[PASS] all special tokens present — missing []
[PASS] structural tokens atomic
[PASS] structural counts correct — ind=2 ded=2 nl=4
[PASS] deterministic encoding
[PASS] no empty tokens
[PASS] no duplicate ids
[PASS] glitch-token audit — pathological={'control': 0, 'long_alnum': 0, 'alnum_repeat': 25} (examples control=[] long_alnum=[] alnum_repeat=['9999999', '88888888', '000000000000'])

## Result: ALL CRITICAL CHECKS PASSED
