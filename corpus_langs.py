#!/usr/bin/env python3
"""Corpus language lists — importable constants ONLY, with no side effects.

Exists because gather_corpus_big.py executes its whole gather at module level (no __main__
guard). Anything that did `from gather_corpus_big import WIKI_LANGS` — e.g. the benchmark's
per-language parity table — would silently RE-RUN THE GATHER and overwrite data_raw/data_eval
mid-benchmark. That actually happened on 2026-07-16 and clobbered 69 shards of the v4 corpus.
Import language lists from HERE, never from the gather script.
"""

# the-stack-dedup is laid out as data/<lang>/
CODE_LANGS = ["python", "javascript", "typescript", "java", "c", "cpp", "c-sharp",
              "go", "rust", "php", "ruby", "shell"]

# Natural-language selection (v4, revised — owner directive 2026-07-16). Priority is now the
# world's most widely spoken languages that ALSO have strong tech/digital infrastructure (large,
# high-quality online corpora + developer presence), NOT a one-language-per-script survey.
# English is the base NL corpus, so these are the top 10 NON-English languages on that combined
# "speakers x tech infra" axis. All verified streamable from wikimedia/wikipedia as
# config "20231101.<lang>".
#
# DROPPED as low-speaker and/or thin digital footprint: he (Hebrew), el (Greek), th (Thai),
# ta (Tamil), bn (Bengali), uk (Ukrainian), fa (Persian), it (Italian), nl (Dutch), sv (Swedish),
# pl (Polish), tr (Turkish), vi (Vietnamese), id (Indonesian).
# DISCLOSED TRADEOFF: this narrows script coverage from 13 scripts to 7 (Han, Latin, Devanagari,
# Arabic, Cyrillic, Kana, Hangul). Per-language parity for dropped scripts will no longer improve.
WIKI_LANGS = [
    "zh",   # Mandarin Chinese — #1 by speakers; Han
    "es",   # Spanish          — ~600M speakers; Latin
    "hi",   # Hindi            — top-3 speakers, India tech hub; Devanagari
    "ar",   # Arabic           — 400M+, Gulf digital infrastructure; Arabic
    "fr",   # French           — 300M+ speakers; Latin
    "pt",   # Portuguese       — Brazil digital economy; Latin
    "ru",   # Russian          — strong CS/tech base; Cyrillic
    "de",   # German           — elite tech infra, large online corpus; Latin
    "ja",   # Japanese         — top-tier tech infrastructure; Kana + Han
    "ko",   # Korean           — top-tier tech infrastructure; Hangul
]

# FineWeb-2 config per language (ISO 639-3 + script). Added 2026-07-16 because the multilingual
# corpus was 100% Wikipedia — ONE register — while English got four (fineweb-edu web, wikipedia,
# cosmopedia textbooks, plus code). That asymmetry is baked into every multilingual number this
# project has published: English learned web and conversational text, the other ten never saw any.
#
# It also fixes a hard shortage. MEASURED: hi is the ONLY language that under-delivered its gather
# budget — 273M of 457M chars (60%) — because Hindi's Wikipedia is simply exhausted; every other
# language hit 109-135%. FineWeb-2 holds 34.3GB of Hindi against a ~1.4GB need, i.e. 24x headroom,
# so the shortage is a WIKIPEDIA limit, not a Hindi limit. (For scale: ru 1988GB, zh 1622GB,
# de 772GB, ja 717GB, es 638GB, fr 540GB, pt 276GB, ar 106GB, ko 106GB, hi 34GB.)
#
# WHY NOT epfml/FineWeb2-HQ (top-10% by a knowledge-rich classifier): it covers 8 of our 10 —
# hi and ko are MISSING, and hi is precisely the language that needs it. Giving 8 languages
# classifier-filtered text while hi/ko get plain web text would make their data systematically
# worse for a reason that has nothing to do with the tokenizer, and per-language parity is the
# metric we compete on. That is BUG B's failure mode re-sourced from the corpus. Uniform first;
# HQ is worth TESTING later, on all ten or not at all.
FINEWEB2_CFG = {
    "zh": "cmn_Hani", "es": "spa_Latn", "hi": "hin_Deva", "ar": "arb_Arab", "fr": "fra_Latn",
    "pt": "por_Latn", "ru": "rus_Cyrl", "de": "deu_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang",
}

# Per-language TRAINING-budget weights for the multiling domain (eval stays even so each
# language is estimated on a comparable sample). Even bytes across scripts under-serves dense
# scripts (CJK/Devanagari/Hangul) whose per-char cost is highest; reallocating the SAME total
# budget toward them improves per-language PARITY (Gini / worst-best ratio -- ranked metrics and
# a stated v4 goal), NOT overall compression, which stays flat.
#
# Weights are EMPIRICALLY derived, not hand-picked: w_i proportional to sqrt(even-split cost_i)
# from a dev-slice sweep (40k vocab, 10 langs + English background; exp_lang_weight.py +
# _sweep.py). The sqrt (exp=0.5) tempering was the sweep's Pareto knee -- it beat even split on
# ALL axes at once:  mean 443.0->442.7 tok/1k, worst/best 2.53->2.41, Gini 0.2004->0.1918.
# Full cost-proportional (exp=1.0) buys more parity but costs the mean, so we stop at sqrt.
# CAVEAT: dev-slice magnitudes will NOT match the 96k production build (code+English dominate
# there); the DIRECTION transfers. Re-derive on the production multiling eval when it exists.
# RE-DERIVED 2026-07-16 for v5 (derive_weights_v5.py): w = cost^0.5, mean-1 normalized, where
# cost = per-language tok/1k of the PRODUCTION tokenizer (dictionary_v4_120k) measured on
# train-side dev slices carved BEYOND the v4 gather's per-language range (eval untouched;
# hi's stream is exhausted by the gather, so its cost used a disclosed in-train sample).
# Previous (dev-slice 40k-tokenizer) values, kept for provenance:
#   zh 1.27, es 0.82, hi 1.25, ar 0.90, fr 0.84, pt 0.80, ru 0.89, de 0.87, ja 1.21, ko 1.16
WIKI_LANG_WEIGHTS = {
    "zh": 1.32, "es": 0.72, "hi": 1.21, "ar": 1.04, "fr": 0.72,
    "pt": 0.73, "ru": 0.88, "de": 0.73, "ja": 1.29, "ko": 1.36,
}

# Per-domain TRAINING budgets, in MB of characters. SINGLE SOURCE OF TRUTH: gather_corpus_big.py
# imports these for its SPECS, and corpus_sample.py normalizes them into DOMAIN_WEIGHTS to decide
# how the training BYTE budget is split across domains.
#
# WHY THIS MOVED HERE (bug, 2026-07-16, v7) — the sampler used to round-robin one SHARD per domain
# per turn, so a domain's share of the trainer's diet was decided by how big its shards happened to
# be, not by any stated intent. multiling's shards are ~3x the bytes of a Latin shard at equal
# CHARS (CJK is ~3 B/char), so multiling silently drew 19.4% of the v6 budget -- a number nobody
# chose and that would have moved again the moment HYDRA_SHARD_MB changed. Same failure class as
# BUG 0: the intended balance never actually reached the trainer. The mix is now a declared
# parameter, enforced against byte targets and independent of shard size.
DOMAIN_BUDGET_MB = {
    "code": 600, "code_reasoning": 300, "web": 400, "wiki": 250,
    "multiling": 900, "textbooks": 300, "math_reasoning": 300, "tool": 200,
}

# UNIT WARNING, read before tuning: DOMAIN_BUDGET_MB is CHARS (that is what the gather counts and
# what the owner's mix was written in), but the trainer's budget, its RAM, and BPE itself are all
# in BYTES. Applying this mix to bytes gives multiling 900/3250 = 27.7% of training BYTES, which
# is only ~11% of training CHARACTERS -- CJK pays ~3 bytes per char. The reverse (27.7% of chars)
# would hand multiling ~55% of bytes and OOM the trainer at the 15G cap (see BUG C). Bytes are the
# control unit because bytes are what costs; this is a deliberate choice, not an oversight.
# Tuning these shares is a SEPARATE lever from the v7 language-balance fix -- do not conflate them.
DOMAIN_WEIGHTS = {d: mb / sum(DOMAIN_BUDGET_MB.values()) for d, mb in DOMAIN_BUDGET_MB.items()}
