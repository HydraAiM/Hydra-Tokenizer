# Hydra Tokenizer Factory

Builds Hydra's own **ByteLevel-BPE tokenizer** with lossless structural tokens
(`<|indent|> <|dedent|> <|newline|>`) for a **Mamba-hybrid SSM + MLP + MTP-head model**.

> **Read this file cold, no prior context.** Deep historical detail (every build v2–v11, the
> old multilingual field-standing numbers, RAM calibration sessions, SuperBPE/parity dev
> experiments) lived in `HANDOVER.md`/`HYDRA_WORDQUALITY_STATUS.md` through 2026-07-20 — both
> were retired the same day this file was rewritten to keep the project lean; their content is
> not gone, it's in `git log`/`git show` (see §7). This file states the **current** understanding.

## Current state (2026-07-20)

**Default mix changed: English-only by default, multilingual now opt-in.** The target model's
data mixture has no multilingual component, so multilingual vocab capacity was competing for
slots against domains the model actually uses. `corpus_langs.py`/`gather_corpus_big.py` now
default to 7 domains — `code, code_reasoning, web, wiki, textbooks, math_reasoning, tool` — with
`HYDRA_MULTILING=1` as an explicit, additive opt-in for whenever the target model scales to
needing it. This also retires **BUG C** (CJK trainer-memory bottleneck, formerly the project's
largest open item) as a non-issue for the default build: every domain in the new mix is
Latin-script/low-symbol-diversity.

**`CFG.VOCAB_SIZE = 92,160` (90k)** — reset the same day, from a 50k–90k sweep run against the
new mix (`run_vocab_sweep.sh`, `dictionary_out/quality_sweep_*k.json`). Every metric (tok/1k,
whole-word%, fertility, vocab_used) was **monotonic favoring 90k** across all 5 points tested, on
both the primary and web-register evals independently; the 50k-vs-90k gap sits outside bootstrap
noise (non-overlapping 90% CIs). **Honest caveat: the trend never plateaued — 90k is the best
*tested* point, not a confirmed peak.** The sweep was capped at 90k by direction; extending it is
the natural next experiment if a larger vocab is ever wanted. The old 120k (122,880) ceiling was
an OLD-mix decision (2026-07-16, under the now-opt-in multilingual mix) and remains reproducible
via `--vocab 122880`, but is no longer the default and isn't directly comparable — different eval
baseline (`_eval_baseline_v11` vs `_eval_baseline_english_v1`), see §3's ruler discipline.

## 1. The goal (never violate)

**Vocab is dense and rich, mapping to real word/morpheme units** — not raw compression — so the
downstream Mamba-hybrid model learns word relationships efficiently with as few recurrent-state
hops per concept as possible (§2).

### HONESTY RULES
- No benchmark-cheating. Every gain must come from data or algorithm, never measurement tricks.
- Eval is strictly held out (`data_eval/<domain>/`, disjoint from `data_raw/`). Never train on
  eval, never tune to eval — tune on a TRAIN-carved dev slice.
- Any exclusion must be disclosed, never silent.
- **Never compare across rulers.** `data_eval` = primary (English/code/math mix by default,
  Wikipedia-heavy under the old multilingual mix), `data_eval_web` = web register. A NEW corpus
  needs its OWN baseline snapshot (see §3) — never diff `quality_*.json` across two different
  mixes' rulers, the same discipline that already separates the primary/web rulers.
- Report tok/1k (script-agnostic, character-normalised) as the honest cross-comparison metric.
  Rényi density is a disclosed dead end (§4) — arithmetic artifact of `sum(p^2.5)`'s top-10-token
  dominance, not a real lever; don't re-litigate it.
- A delta smaller than its bootstrap CI is not a claim. `benchmark_rigorous.py` computes a
  stratified 1000-resample 90% CI (`_bootstrap_tok1k`) — check it's actually populated in the
  specific `quality_*.json` you're citing before treating a small delta as decided.
- Do not claim compression parity with a 2-4x larger vocab at a fixed budget — not honestly
  achievable by BPE alone (SuperBPE is the one lever that can move past that ceiling, §4).

### THE PROVABILITY STANDARD
**Every benchmark claim must survive hostile, technically literate scrutiny** — "would this
survive a skeptical frontier-lab reviewer," not "did our own script print a bigger number." Before
a number goes in this file or is said out loud, it needs:
1. An exact reproduction command (`python report.py ...`, `python benchmark_rigorous.py ...`).
2. A stated sample size (doc count, char count).
3. Either a confidence interval, or an explicit "single point estimate, no CI" hedge.
4. A pointer to the raw artifact (`dictionary_out/quality_*.json`) the number was read from.
5. Field-wide comparison, never a cherry-picked competitor subset.
6. Every disclosed confound stays disclosed — compacting prose must never drop a caveat.

**When an existing claim doesn't hold up, correct it in place with a dated note — don't quietly
delete the inconvenient part.** A doc that only ever gets more confident, never corrected, is
itself a red flag.

## 2. Why the target architecture changes what the vocab should optimize for

**Reasoned analysis, not a measurement** — the consumer is a Mamba-hybrid SSM, not a dense-
attention transformer, and that changes the vocab-size argument the field's 100k–256k vocabs were
largely sized for:
1. **"Bigger vocab → shorter sequence → quadratic savings" is weak here, not absent.** Full
   attention is O(n²), so shrinking n pays off quadratically. An SSM layer is O(n) — the same
   shortening only pays off linearly per SSM layer. A hybrid's few attention layers still get the
   quadratic benefit.
2. **Fixed-capacity recurrent state is the stronger argument.** An SSM compresses everything
   before position t into a fixed-size hidden state — it can't look back and re-read a token the
   way attention's KV cache can. A word fragmented across tokens costs multiple recurrent hops to
   represent what a whole-word token represents in one. Fewer, semantically-complete tokens per
   concept ⇒ fewer hops ⇒ less state pressure ⇒ better long-range retention.
3. **MTP heads want low-redundancy targets.** A head predicting a word's tail fragment (already
   mostly determined by the preceding tokens) wastes capacity on a near-deterministic completion.

**Net implication:** SuperBPE (bridges whitespace at a *fixed* vocab) is the first lever to reach
for, not "raise the ceiling" — it directly targets points 2–3. If the ceiling is ever raised, the
extra budget should target whole-word/morpheme coverage, not raw tok/1k rank.

## 3. Architecture

**preprocess-inject.** Structural markers are injected into raw text
(`structural_preprocess.inject`) at gather time, then a standard, serializable ByteLevel BPE is
trained — no custom Python pre-tokenizer.

```
train:  raw_text -> inject() -> tokenizer.encode()
decode: tokenizer.decode() -> strip_structural() -> raw_text     # lossless by construction
```

**Vocab layout** (`dictionary_config.CFG`; load-bearing — `model_init_hooks.py` derives
`ghost_start = VOCAB_SIZE - GHOST_RESERVE` from it):
```
[0, 10)             specials
[10, 266)           byte alphabet
[266, VOCAB-500)     learned merges
[VOCAB-500, VOCAB)   reserved  <|reserved_special_token_0..499|>
```
`reserved_vocab.py`'s `merge_vocab_target()` computes this from `CFG`, so a vocab change never
needs hand-editing more than one constant.

**The two-ruler system.** Every mix change needs its OWN eval baseline snapshot — `data_eval`
under the current default mix scores against `_eval_baseline_english_v1` (English/code/math);
`_eval_baseline_v11` is the OLD multilingual-mix baseline, kept for anyone reproducing a pre-2026-
07-20 build. `data_eval_web/` is a separate held-out web register, addressed via `HYDRA_EVAL_DIR`,
never a subdirectory under `data_eval/`. `run_build.sh` Guard 3 refuses to run if `data_eval`'s
fingerprint doesn't match its configured baseline — that's a feature (it means the ruler moved and
needs a fresh baseline), not a bug to work around.

## 4. Settled findings (do not re-litigate — each cost real compute)

- **Rényi-efficiency is a dead end.** It's a statistic of the top-10 tokens (98.25% of the
  statistic); merge-policy changes only edit the dead tail. `corr(Rényi, whole-word%) = -0.987` —
  raising it *requires fragmenting words*. Also divides by `log2(vocab)`, so smaller vocabs win by
  construction. Report it honestly, don't chase it.
- **Data volume is not a lever at a fixed vocab.** Confirmed at 15x range (1.75GB≈27GB English,
  1.75GB≈4GB multilingual). The corpus MIX, not volume, is the lever with evidence behind it.
- **`integrity` is a tied constant for whitespace-pretokenized BPE**, not a differentiator —
  scoring 1.0 by construction unless the tokenizer carries cross-word "superword" merges.
- **SuperBPE is implemented and validated** (`bpe_core.train_superbpe`) but has no production-
  scale (current-vocab) measurement yet — the single most consequential open experiment.
- **Parity-aware BPE** (`bpe_core.train_bpe_parity`) wins on language parity at dev scale (−47%
  Gini for +2.9% cost) but has never been run at production vocab (pure Python, ~14x slower).
- PMI/entropy merge-policy objectives, digit-grouping rules, unigram, and script-aware CJK
  pre-splitting all lose the bakeoff — measured, not assumed, don't re-run these.
- **CJK trainer RAM (BUG C)** costs ~12x English per corpus byte under the multilingual mix
  (root cause: GPT-2 regex never splits CJK, so a whole clause is one near-unique pretoken). A
  30G memory cap + preflight predictor is the safety net, not a structural fix. **Not applicable
  to the current default mix** (§0) — only relevant if `HYDRA_MULTILING=1`.

## 5. How to run

```bash
cd ~/PycharmProjects/Hydra_Dictionary

# Gather (default: English-only mix; HYDRA_MULTILING=1 for the old multilingual mix)
bash launch_gather.sh

# Build (guards: no concurrent heavy job, gather completed, eval matches baseline,
# every domain present, predicted trainer memory vs cap, build differs from its parents)
./run_build.sh --tag v12 --train-gb 3.3 --dry-run     # every guard, skip the train
./run_build.sh --tag v12 --train-gb 3.3               # real build (default vocab: 92160)
./run_build.sh --tag v12 --train-gb 3.3 --vocab 61440  # override vocab

# Vocab sweep (auto-detected by the dashboard as any '<prefix>_<N>k' family)
bash run_vocab_sweep.sh

# Read a build
python report.py v12_92k --scorecard --field
python report.py v12_92k --vs sweep_90k --field

# View-only localhost dashboard (hero tiles, live build state, vocab-sweep charts,
# field standing, build-history trend, tokenizer playground) — never launches a build
.venv/bin/python dashboard.py            # http://127.0.0.1:8765
```

**Memory**: one heavy job (gather/train/benchmark) at a time — `run_build.sh` Guard 1 enforces
this. Default `--mem-cap-gb 30` on a 45G box. Budget-vs-peak is roughly linear in corpus bytes
under the CJK-heavy multilingual mix; the current English/code/math mix (all Latin-script) is
much cheaper — the 50k-90k sweep's 3.3GB budget peaked at ~6G, comfortably under cap.

`HF_TOKEN` needed in `~/.bashrc` (`the-stack-dedup` is gated).

## 6. Files

**Core pipeline** — `dictionary_config.py` (vocab/specials/GHOST_RESERVE, single source of truth)
· `corpus_langs.py` (`DOMAIN_BUDGET_MB`/`MULTILING_BUDGET_MB`/`WIKI_LANGS`/`CODE_LANGS` — import
from HERE, never from the gather script) · `gather_corpus_big.py` (the gather — **never `import`
this directly**, see §8) · `structural_preprocess.py` (inject/strip) · `dictionary_variants.py`
(designs + evaluator; `dictionary_out/winner.txt` selects which — `bpe_bytelevel` is the
production design) · `train_dictionary.py` (final train + reserve + per-tag HF export + BUG C
memory preflight) · `reserved_vocab.py` (reserved tail, derives target from `CFG`) ·
`benchmark_rigorous.py` (12+ tokenizer field, per-language parity, `integrity_ctx`, bootstrap CIs)
· `validate_dictionary.py` (lossless/UNK/byte/glitch gates) · `run_build.sh` (the build pipeline,
6 guards) · `run_vocab_sweep.sh` (sequential multi-vocab sweep) · `report.py` (scorecard/field
comparison) · `dashboard.py` (view-only localhost UI).

**Corpus mechanics** — `corpus_sample.py` (shard selection AND the trainer-memory predictor — read
its docstring before touching shard naming or the mix) · `test_corpus_sample.py`.

**Algorithm core** — `bpe_core.py` (custom BPE trainer, verified to reproduce the Rust trainer
exactly; `train_bpe_parity`, `train_superbpe`). `python bpe_core.py` runs the self-test suite.

**Integration** — `model_init_hooks.py` (embedding init, assumes §3's vocab layout) ·
`dictionary_wrapper.py`.

**Env** — project-local `./.venv`, Python 3.14.4, `tokenizers` 0.22.2, `transformers` 5.14.0.

## 7. Where the detail lives

- **`git log`** — every build's full history (v2 through the current sweep), the old
  multilingual-mix field standings, RAM calibration sessions, SuperBPE/parity dev experiments,
  all previously in `HANDOVER.md`/`HYDRA_WORDQUALITY_STATUS.md`. Both files were retired
  2026-07-20 to keep the project lean; nothing in them was deleted from history, only from the
  working tree — `git show <commit>:HANDOVER.md` recovers the exact prior text.
- `dictionary_out/quality_*.json` — every benchmark result, field standings, bootstrap CIs.
- `logs/` — every build's orchestrator/train/validate logs (regenerable, gitignored).

## 8. GOTCHAS (each cost real time — read before debugging)

- **Never `import gather_corpus_big`** to get a constant — it used to execute the entire gather at
  module level, overwriting `data_raw`/`data_eval`. Guarded by `main()`/`__main__` now; import
  language/budget constants from side-effect-free `corpus_langs.py`.
- **`chmod +x` the `run_*.sh` scripts** — a non-executable script backgrounded silently produces
  no log at all, indistinguishable from "never launched."
- **Use the harness's background-job mechanism (`run_in_background`/`systemd-run`/`setsid`), not a
  bare `&`** — a plain backgrounded job can be reaped when the launching shell/tool call exits.
- **`python -u`** for any long-running background job, or the log stays empty until it exits.
- **Never `pkill -f <pattern>`** when the pattern appears in your own command line — it self-kills.
  Use `pgrep -f` and check `/proc/<pid>/comm` for what the process actually **is**
  (`heavy_running()` in `run_build.sh`/`dashboard.py`), not just what the matched line says.
- **`md5sum` output contains the path** — fingerprint content only (strip the path prefix, hash
  the per-file hashes), or two differently-named eval trees always "differ" even when identical
  (`evfp()` in `run_build.sh`).
- **`data_eval/<domain>/` subdirectory layout is load-bearing.** Flat files there are silently
  ignored → `0/0 roundtrip`, no error. Never add a new dir under `data_eval/` for a variant ruler —
  use a separate top-level tree + `HYDRA_EVAL_DIR`, the way `data_eval_web/` does.
  Re-baseline (`_eval_baseline_*`) whenever the mix genuinely changes what `data_eval` contains.
- **NFC belongs on the data, never as a tokenizer normalizer** — a `Tokenizer.normalizer` breaks
  the lossless-roundtrip gate. Normalize the corpus text at gather time instead.
- **If a build's vocab changes, edit `CFG.VOCAB_SIZE` and nothing else** — `reserved_vocab.py` and
  `model_init_hooks.py` both derive the reserve/ghost boundary from `CFG`.
- **A shared output path across a multi-build loop (sweep) will silently overwrite itself** —
  this bit `train_dictionary.py`'s HF export once (fixed 2026-07-20: now derives the export dir
  from the build tag). If you add a new per-build output path anywhere, derive it from the tag,
  never hardcode a shared name.
- **`bpe_core` must match the Rust trainer's tie-break**: equal count → smaller token-ID pair
  wins. Tie-breaking on symbol strings instead gives only 54.6% merge-order agreement.

## 9. License & data provenance

Code in this repository is licensed under **Apache License 2.0** (see `LICENSE`/`NOTICE`).

**No third-party training/eval text is redistributed here.** `data_raw/`, `data_eval/`,
`data_eval_web/`, and the `_eval_baseline_*/` snapshots are all gitignored — they're fetched
fresh by `gather_corpus_big.py` from their original sources, each under its own license/terms:

- `wikimedia/wikipedia`, `HuggingFaceFW/fineweb-edu`, `HuggingFaceFW/fineweb-2`
- `bigcode/the-stack-dedup` (gated — requires `HF_TOKEN` + accepted access)
- `nvidia/OpenCodeReasoning`, `HuggingFaceTB/cosmopedia`, `open-r1/OpenR1-Math-220k`
- `glaiveai/glaive-function-calling-v2`, `common-pile/caselaw_access_project`

`dictionary_out/` (tracked) contains only the **derived** artifacts — learned vocab/merges and
benchmark metrics — never raw corpus text.
