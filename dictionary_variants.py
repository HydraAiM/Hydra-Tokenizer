#!/usr/bin/env python3
"""Shared: tokenizer-design variants (byte-efficiency techniques) + evaluator.
Used by train_variants.py (bake-off) and train_dictionary.py (train winner on full)."""
import glob, os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, Regex
from dictionary_config import CFG
from structural_preprocess import inject, strip_structural

SPECIALS = list(CFG.SPECIAL_TOKENS)
ALPHA = pre_tokenizers.ByteLevel.alphabet()

# data_raw is structurally injected at gather time, so '<|newline|>' etc. sit in the shards
# as LITERAL text (392k occurrences in one 21MB shard). Without this Split the trainer treats
# them as ordinary characters and merges ACROSS them -- but AddedVocabulary matches special
# tokens before the pre-tokenizer at encode time, so those merges can never fire. Measured on
# v2: 1244 such tokens (1.27% of vocab, 8% of the dead tail) were unreachable.
# Isolating them gives the trainer the boundary the encode path already enforces.
# Measured (dev, vocab 32k): dead tail 10.9->9.7%, tok/1k -0.18%, whole-word +0.0009,
# training 2x faster. See exp_rust_native.py.
SPECIAL_PAT = Regex(r"<\|[a-z_]+\|>")


def _bl():
    return pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)


def _bl_split():
    """ByteLevel, but merges may not cross a reserved/structural token."""
    return pre_tokenizers.Sequence(
        [pre_tokenizers.Split(SPECIAL_PAT, behavior="isolated"), _bl()])


def _bpe_trainer(vocab):
    return trainers.BpeTrainer(vocab_size=vocab, min_frequency=CFG.MIN_FREQUENCY,
                               special_tokens=SPECIALS, initial_alphabet=ALPHA, show_progress=False)


def bpe_bytelevel(vocab):
    """Production design. Byte-level BPE + no-merge-across-special-tokens (measured win)."""
    t = Tokenizer(models.BPE(unk_token=None)); t.pre_tokenizer = _bl_split()
    t.decoder = decoders.ByteLevel()
    return t, _bpe_trainer(vocab)


def bpe_bytelevel_nosplit(vocab):
    """Pre-2026-07-16 behaviour, kept so the special-split win stays reproducible."""
    t = Tokenizer(models.BPE(unk_token=None)); t.pre_tokenizer = _bl(); t.decoder = decoders.ByteLevel()
    return t, _bpe_trainer(vocab)


def bpe_digits(vocab):
    t = Tokenizer(models.BPE(unk_token=None))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=False), _bl()])
    t.decoder = decoders.ByteLevel()
    return t, _bpe_trainer(vocab)


def bpe_wsplit(vocab):
    # cl100k/GPT-4-style pre-split: contractions, letters, <=3-digit numbers, punct, whitespace.
    pat = Regex(r"""'(?:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""")
    t = Tokenizer(models.BPE(unk_token=None))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(pat, behavior="isolated"), _bl()])
    t.decoder = decoders.ByteLevel()
    return t, _bpe_trainer(vocab)


def unigram(vocab):
    t = Tokenizer(models.Unigram()); t.pre_tokenizer = _bl(); t.decoder = decoders.ByteLevel()
    tr = trainers.UnigramTrainer(vocab_size=vocab, special_tokens=SPECIALS, unk_token="<|unk|>",
                                 initial_alphabet=ALPHA, show_progress=False)
    return t, tr


VARIANTS = {"bpe_bytelevel": bpe_bytelevel, "bpe_bytelevel_nosplit": bpe_bytelevel_nosplit,
            "bpe_digits": bpe_digits, "bpe_wsplit": bpe_wsplit, "unigram": unigram}


def evaluate(tok, eval_glob="data_eval/*", cap=None):
    """Returns (overall_content_tok_per_1k, lossless_bool, per_domain_dict, 'rt_ok/rt_n').
    cap = max docs/domain (None = all; use a small cap for fast bake-off ranking)."""
    v = tok.get_vocab()
    struct = {v.get("<|indent|>"), v.get("<|dedent|>")}
    tot_tok = tot_chars = rt_ok = rt_n = 0
    per = {}
    for d in sorted(glob.glob(eval_glob)):
        if not os.path.isdir(d):
            continue
        dt = dc = 0
        efiles = sorted(glob.glob(f"{d}/*.txt"))
        if cap:
            efiles = efiles[:cap]
        for f in efiles:
            text = open(f, encoding="utf-8").read()
            if not text.strip():
                continue
            ids = tok.encode(inject(text)).ids
            content = sum(1 for i in ids if i not in struct)
            dt += content; dc += len(text); tot_tok += content; tot_chars += len(text)
            rt_n += 1
            rt_ok += int(strip_structural(tok.decode(ids, skip_special_tokens=False)) == text)
        if dc:
            per[os.path.basename(d)] = round(dt / dc * 1000, 1)
    return tot_tok / max(tot_chars, 1) * 1000, rt_ok == rt_n, per, f"{rt_ok}/{rt_n}"
