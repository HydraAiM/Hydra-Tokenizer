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
# CHANGED 2026-07-20 (maintainer directive): drop `multiling` entirely and reallocate its 900MB
# budget toward the domains that actually matter for the target model (English-only; code,
# math/science reasoning, and tool-calling at the highest quality tier available, not breadth of
# language coverage). Two effects, not one:
#   1. Vocab capacity that was competing against 10 other languages' merges now competes only
#      against the 6 domains below -- directly more slots available for code/math/tool patterns.
#   2. This ALSO retires BUG C (the CJK trainer-memory bottleneck, this project's largest
#      unresolved open item, see README/HANDOVER) as a non-issue for this build: every remaining
#      domain is Latin-script/low-symbol-diversity, so the per-MB trainer RAM cost that made zh/ja
#      12x more expensive than Python source no longer applies to anything in the mix.
# Old multiling-inclusive budget kept below for provenance -- do not silently lose the history of
# what this build used to optimize for:
#   code 600, code_reasoning 300, web 400, wiki 250, multiling 900, textbooks 300,
#   math_reasoning 300, tool 200  (total 3250)
#   -> reallocated 2026-07-20 (multiling dropped, still opt-in above) to:
#   code 900, code_reasoning 500, web 300, wiki 200, textbooks 500, math_reasoning 600,
#   tool 350  (total 3350)
# CHANGED 2026-07-20 (owner directive, same day, second reallocation): explicit top-level
# ratios -- 40% general (web+wiki+textbooks), 25% math+reasoning, 25% code+reasoning, 5%
# tool-calling+reasoning, 5% law (NEW domain). Total budget held at 3350MB (same scale already
# calibrated: ~6G trainer peak at a 3.3GB train budget, comfortably under the 30G cap) --
# only the SPLIT changed, not the total. Sub-splits within each bucket keep the previous
# relative proportions (e.g. textbooks:wiki:web stayed ~55:18:27 of the "general" bucket) since
# the owner specified the top-level ratios, not the internal split.
#   general   1340MB (40.0%): web 370, wiki 240, textbooks 730
#   code+reasoning 838MB (25.0%): code 540, code_reasoning 298
#   math_reasoning 838MB (25.0%)
#   tool      168MB (5.0%)
#   law       166MB (5.0%) -- NEW. common-pile/caselaw_access_project (US federal case law,
#             modern parquet format, verified loadable 2026-07-20 -- pile-of-law/pile-of-law and
#             several other legal-corpus candidates are script-based and no longer loadable
#             under this datasets library version; free-law/Caselaw_Access_Project is gated).
DOMAIN_BUDGET_MB = {
    "code": 540, "code_reasoning": 298, "web": 370, "wiki": 240,
    "textbooks": 730, "math_reasoning": 838, "tool": 168, "law": 166,
}

# Multilingual is now opt-in (HYDRA_MULTILING=1), ADDITIVE on top of the budgets above, not a
# reallocation away from them -- kept buildable for when the target model actually scales to
# needing it (maintainer: "not to take out the architecture... but we should still build it for
# when we do scale"), same reasoning applied here as to the model's MoE/MLA. Deliberately a
# separate constant, not folded back into DOMAIN_BUDGET_MB/DOMAIN_WEIGHTS -- those are now the
# single source of truth for the default English-focused mix, and multiling opting back in
# should never silently change what "default" means.
MULTILING_BUDGET_MB = 900

# UNIT WARNING, read before tuning: DOMAIN_BUDGET_MB is CHARS (that is what the gather counts and
# what the owner's mix was written in), but the trainer's budget, its RAM, and BPE itself are all
# in BYTES. Applying this mix to bytes gives multiling 900/3250 = 27.7% of training BYTES, which
# is only ~11% of training CHARACTERS -- CJK pays ~3 bytes per char. The reverse (27.7% of chars)
# would hand multiling ~55% of bytes and OOM the trainer at the 15G cap (see BUG C). Bytes are the
# control unit because bytes are what costs; this is a deliberate choice, not an oversight.
# Tuning these shares is a SEPARATE lever from the v7 language-balance fix -- do not conflate them.
DOMAIN_WEIGHTS = {d: mb / sum(DOMAIN_BUDGET_MB.values()) for d, mb in DOMAIN_BUDGET_MB.items()}
