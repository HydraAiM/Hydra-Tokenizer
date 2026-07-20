# Hydra Dictionary — word-relationship quality workstream (handoff)

_Last updated: 2026-07-16 19:00 (v5 found to be a NO-OP; shard-sampler bug fixed; v6 built =
first multilingual-trained build, diagnostic only)._

## >>> STOP: every multilingual result BELOW this line was measured on a tokenizer that had never seen a multilingual shard <<<

**Found 2026-07-16 ~17:50.** `corpus_sample.select_shards`' domain round-robin was inert:
`gather_corpus_big.py` writes shards as `f{N}.txt` while `domain_of()` recovered a domain by
stripping `_\d+\.txt$`, which never matches. Every shard became its own domain (677 files →
677 "domains") and selection silently degraded to lexicographic-filename truncation at the
byte budget. code+code_reasoning+web+wiki byte-fill 6GB alone, so **7.4GB of multilingual text
never reached the trainer and only 4 of 8 domains trained.** Proof: `dictionary_v5_120k.json`
is **byte-identical** to `dictionary_v4_120k.json` (md5 `1e566e1f82be66bd8e2324ed0685a0b7`).

Consequences for this document:
- **v5 measured nothing.** `report_v5.py` prints "flat" on every metric because it is
  benchmarking the same tokenizer twice. The weight re-derivation is **untested, not refuted**.
- **v4's "multilingual gain" is real but misattributed** — it cannot come from multilingual
  data, since there was none. It must come from the other corpus changes.
- **Hydra's poor zh/ja/ko/hi parity was never a weighting problem.** v6 (below) confirms it:
  give those languages data and they move −39% to −62%.
- The Rényi dead-end (§ below) and the two vocab bugs are **unaffected** — they were measured
  on English/code behaviour that the bug did not touch.

**v6 (2026-07-16 18:47, `dictionary_v6_120k.json`, 11/0) — first build ever trained on
multilingual data. A DIAGNOSTIC, not a ship candidate.** vs v4_120k, same multilingual eval:
ko −61.6%, ja −42.4%, zh −38.9%, pt −27.1%, es −7.6% — but **ar +45.0%, ru +43.7%, hi +25.9%**
and aggregates worse (tok/1k +4.3%, whole-word −3.8%, worst/best 3.79→4.75; vocab_used
0.641→0.771 is the one real aggregate gain). Cause is measured, not guessed: `multiling` is
ONE domain of 204 single-language shards, so the round-robin takes a random subset — at 1.75GB
that is 10 shards covering only zh/ja/ko/Latin, with **zero hi, zero ar, zero ru**. Confound:
v6 trained on 1.75GB vs v4's 6GB (6GB and 3GB both OOM at the 15G cap once CJK is really in
the mix — CJK costs ~3.7x the trainer RAM per byte). See README §7 BUG A/B/C for all three,
with fixes. **Next: per-language sub-domains for `multiling`, then re-run. Do not touch
`WIKI_LANG_WEIGHTS` until every language actually contributes shards.**

## >>> v4 BUILT + v5 IN FLIGHT (2026-07-16 late) — SUPERSEDED, see the STOP block above <<<

- **v4 built** (96k + 120k, 11/0 validation each). Gain (v3→v4_96k, same multiling eval):
  tok/1k −3.3%, Gini 0.297→0.290, worst/best 4.41→4.06; cost on English eval only +0.39%.
  **120k beat 96k on every winnable metric on BOTH evals** (multiling tok/1k −3.6%,
  whole-word +0.023, English also better) — first measured case where >96k pays; the owner
  chose 120k. `CFG.VOCAB_SIZE` = 122,880 now (ghost_start moves with it — that's BUG 2's
  README §7 gotcha, handled).
- **First v4 train attempt OOM'd the box at >46GB RSS** (full 16GB multilingual corpus; CJK
  unique-"word" explosion in the Rust trainer — 27GB *English* was fine). Fix now standard:
  `train_dictionary.py --max-gb` (byte-budgeted shards via `corpus_sample`, HYDRA_TRAIN_GB,
  v4/v5 use 6) + `systemd-run --user --scope -p MemoryMax=15G` around every train, in
  run_v4.sh/run_v5.sh. Calibration (this corpus): 2GB→5.7GB RSS, 4GB→7.1GB — the slope is
  NOT linear to the full corpus; never train unbudgeted on multilingual data.
- **v5 = weight re-derivation, the one open honest lever.** `derive_weights_v5.py` measured
  per-language cost with the PRODUCTION v4_120k tokenizer on train-side dev slices carved
  beyond v4's per-language stream range (eval never read; hi's wiki is fully consumed by the
  gather → disclosed in-train sample; hi's weight fell, so no over-allocation). New weights
  in `corpus_langs.py` (ko 1.36 zh 1.32 ja 1.29 ar 1.04 / Latin ~0.72), old kept in comment.
  Corpus re-gathered (weights act at gather time), `run_v5.sh` detached ~17:30: train 120k →
  bench v5+v4 on the NEW eval + v5 on v3's English eval → validate. **Verdict:
  `python report_v5.py`.** Target: worst/best 3.79→toward 2.57 (DeepSeekV3), Gini <0.28 —
  redistribution only, mean cannot drop (§ Rényi/weights, settled); full DeepSeek parity by
  mix alone is a hypothesis under test, not a promise.

## >>> v4 MULTILINGUAL REFINEMENT (2026-07-16) — measured, config-only, rebuild pending <<<

**Language set 24 → 10** (owner directive): reselected from "one language per script" to
**most-spoken × strong tech-infrastructure** — `zh es hi ar fr pt ru de ja ko` (7 scripts;
English is the base NL). At fixed 96k vocab, breadth costs per-language quality, so concentrating
10 beats spreading 24. Dropped: he el th ta bn uk fa it nl sv pl tr vi id.

**Three refinements implemented (`corpus_langs.py`, `gather_corpus_big.py`,
`benchmark_rigorous.py`) — verified correct, NOT yet run at production scale:**

1. **NFC normalization** on corpus text at gather time. On DATA, not as a tokenizer normalizer
   (a normalizer would break the lossless round-trip gate). **Measured benefit ≈ 0 here:** eval
   0/1690 non-NFC docs; training 0.009% of docs / 114 of 253M chars change. Cheap insurance only.

2. **Density-weighted multiling budget** (`WIKI_LANG_WEIGHTS`, w ∝ √(even-split cost); eval stays
   even). **It is a PARITY lever, not compression.** Dev-slice sweep (40k vocab, 10 langs + 300MB
   English background, cost-proportional weights derived from data, not hand-picked):

   | weighting (w ∝ cost^exp) | mean tok/1k | worst/best | Gini |
   |---|---|---|---|
   | 0.0 even | 443.0 | 2.53 | 0.2004 |
   | **0.5 √-tempered (chosen)** | **442.7** | 2.41 | 0.1918 |
   | 0.75 | 443.3 | 2.35 | 0.1871 |
   | 1.0 cost-proportional | 444.0 | 2.32 | 0.1830 |

   exp=0.5 is the Pareto knee — beats even split on ALL axes. Higher exp buys more parity but
   costs the mean. Even-split per-lang cost showed the real gap: CJK/Devanagari ~576–693 tok/1k
   vs Latin ~274–336 (2.5× worst/best). Weighting moves cost off dense scripts onto Latin; it
   CANNOT lower the aggregate. **Weights are dev-slice-provisional; re-derive on the 96k eval.**

3. **Eval-count manifest** `data_eval/multiling/_lang_eval_counts.json` — benchmark slices the
   per-language table by real counts + warns on starved/mislabeled langs (was: uniform assumption,
   silently mislabels everything after a short stream).

**REJECTED by measurement (do not re-litigate):**
- **Script-aware CJK isolation split** (`Split(behavior="isolated")` on CJK ranges): **35% WORSE**
  Chinese fertility (0.85→1.15 tok/char), 0 multi-char word tokens — it forbids cross-char merges.
- **128k vocab**: over the 120k owner ceiling; expansion measured to buy <1%.

Full production rebuild (re-gather 10 langs at `BUDGET_SCALE=4` → 96k train → benchmark) is the
next step; the 96k train is the RAM-heavy stage — cap it (`systemd-run --scope -p MemoryMax=15G`)
after the earlier OOM. See README §4/§2/§7.


## >>> THE HEADLINE: WHY RÉNYI CANNOT BE FIXED BY MERGE POLICY <<<
**Rényi-2.5 efficiency is a statistic of the TOP TEN TOKENS. Measured on v2, 28M-token
train sample (`sum(p^2.5)` is what Rényi is a function of):**

| tokens | share of the Rényi statistic |
|---|---|
| top 1 (`,`) | **31.76%** |
| top 3 (`,` `<\|newline\|>` `.`) | **68.48%** |
| **top 10** | **98.25%** |
| top 30 | 99.72% |
| everything below rank 1000 | **0.01%** |
| the entire dead tail (20,499 tokens, 20.9% of vocab) | **0.00%** |

The top 10 are `,` `<|newline|>` `.` `Ġthe` `Ġand` `Ġof` `Ġto` `Ġin` `Ġa` `-`. Two of them
(`,` `.`) are byte-alphabet entries, not merges at all; the rest are found by any BPE in its
first ~100 merges. **Merge policy only edits the tail, and the tail is 0.01% of Rényi.**
Because α=2.5 > 1, `sum(p^α)` is dominated by the largest p — this is arithmetic, not an
artifact of our corpus.

**Confirmed empirically at scale:** v3 has 8x the data of v2 (3.3GB → 27GB) and moved Rényi
by **+0.0003** (0.3639 → 0.3641 against v2 on the *identical* eval) — noise. Still rank
11/12. Eight times the data, zero Rényi movement, exactly as the head-domination arithmetic
predicts.

_(Apples-to-apples matters: v3's raw `vocab_used` of 0.798 looks like a huge gain over the
0.670 in v2's old report, but v2 re-measured on the SAME new eval also scores 0.7947 — the
jump was the eval growing from 200 to 400 docs/domain, not the data. Real delta: +0.003.
This is precisely why `run_v3.sh` re-benchmarks v2 on the new eval; never compare across
evals.)_

**Gap decomposition vs cl100k (the size-fair comparator, 100,277 vs our 98,304):**
total gap 0.0380 = **64% structural injection** (`<|newline|>` alone is 21.47% of the
statistic — merges can never touch it) + **36% (0.0135) everything else**, itself almost all
tail. Also note Rényi-eff divides by log2(V), so the 32k tokenizers (Phi3 0.419, Mistral
0.417) top the table partly by being small — a 96k vocab cannot win this metric by
construction.

**=> RÉNYI HAS NO REMAINING LEVER. ALL THREE ARE NOW CLOSED BY MEASUREMENT:**
1. **Merge policy** — edits the tail = 0.01% of the statistic. Measured across 6 policies:
   no gain, and pushing it costs whole-word% at r=−0.987 (below).
2. **More data** — v3 carried 8x v2's data: Rényi +0.0003. Flat.
3. **Structural injection** — `exp_structural.py` RETRAINED without it (not merely excluded
   it from the measurement). Rényi went **DOWN**: A_inject_all 0.4099 → B_newline_raw 0.4097
   → C_no_struct 0.4085, while `<|newline|>`'s share of the statistic fell 31.9% → 0%. The
   mass simply redistributes to `,` `.` `Ġthe`; **the head is peaked because of Zipf's law,
   not because of `<|newline|>`.**

**CORRECTION (this supersedes an earlier claim in this doc that structural injection was
"64% of the gap" and the main lever).** That inference came from comparing total vs *content*
Rényi (0.3641 vs 0.3914) on an already-trained tokenizer. **Excluding a token from the
measurement is not the same as training without it** — the first shows a gain, the second
delivers none. The "content Rényi" secondary metric is misleading in exactly this way; treat
it as a diagnostic of what the head contains, never as achievable headroom.

**BONUS FINDING — the structural injection is FREE, which vindicates the owner's design.**
Retrained without it, compression moves −0.04% (noise): Hydra pays 1 token per `<|newline|>`,
but a raw `\n` costs about a token too. So the SSM gets explicit indent/dedent/newline
structure at **zero tokenizer cost**. Do not rip it out to chase density; there is no density
to win.

**What is left:** Rényi-eff also divides by log2(V), so 32k vocabs (Phi3 0.419, Mistral 0.417)
top the table by being small, and **120k scores WORSE than 96k for the same distribution**.
Rényi-eff is not a winnable or even meaningful cross-vocab-size target. Report it honestly,
rank 11/12, and compete on the metrics that reflect the actual goal.

## >>> NEXT SESSION START HERE <<<
**v4 (MULTILINGUAL) is the current direction — `run_v4.sh`.** Watch
`logs/run_v4_orchestrator.log`. Items 1-2 below are now DONE and folded into v4.

**THE v4 THESIS — the one honest lever left.** Every Hydra corpus through v3 was
**English-only** for natural language; "multi-lang" meant 12 *programming* languages. That is
the real gap vs the field we benchmark against: Qwen2.5/GLM4/o200k/Llama3 are all heavily
multilingual, which is *why* they carry 128k-200k vocabs. Three levers are now closed by
evidence (Rényi = a top-10-token statistic; merge policy = tail-only; more data = flat), and
language coverage is the one the evidence still supports. v4:
- adds **24 languages / 13 scripts** (Han, Kana, Hangul, Cyrillic, Arabic, Devanagari, Thai,
  Hebrew, Greek, Tamil, Bengali, Latin variants) — all verified streamable;
- **REALLOCATES rather than grows** the budget — since more data is proven not to be a lever,
  redundant English volume is spent on diversity instead. BUDGET_SCALE=4 (~13GB, not 27GB);
- carries `specialsplit` (BUG 1) + the reserved tail (BUG 2);
- trains **both 96k and 120k** (owner ceiling 122,880) and lets evidence choose.

**Honest risks, stated up front:** (a) Hydra's rank-1 whole-word% was measured on an
English+code-only eval, where multilingual rivals are handicapped — they spend vocab on ~100
languages the eval never credits. On a fair multilingual eval Hydra **may lose that #1**.
(b) Adding languages at fixed vocab necessarily costs English/code compression. `run_v4.sh`
measures BOTH sides: v4 on the multilingual eval (**the gain**) and v4 on v3's English eval
(**the cost**), each apples-to-apples. (c) Rényi will get *worse* at 120k — it divides by
log2(V). It is not winnable; do not treat it as a v4 target.

**Also fixed for v4: the benchmark was not script-aware.** `whole-word%`, `subtok/word` and
`fertility` divide by `WORD_RE` letter runs, which assumes space-delimited words. In
Chinese/Japanese/Thai a whole clause is ONE run, so those metrics would be meaningless — not
merely unflattering. They are now computed over space-delimited scripts only, with the
exclusion **printed** (honesty rule: any exclusion must be disclosed). **tok/1k divides by
CHARACTERS and is script-agnostic — it is the honest cross-language number** and drives the
new per-language cost + Gini parity table in `benchmark_rigorous.py`.

DONE this session: (1) `specialsplit` adopted into `dictionary_variants.bpe_bytelevel`
(old behaviour kept as `bpe_bytelevel_nosplit` for reproducibility); (2) reserved tail wired
into `train_dictionary.py`. Modules 1/2/3: built, measured, REFUTED — see MODULE VERDICTS.

## v3 RESULTS (BUILT 2026-07-16) — honest verdict: **8x the data bought nothing; v2 ≈ v3**
Corpus 1363 shards / 28,633MB (24,275MB raw content), train 1567s, vocab 98,304.
Validation ALL PASS: lossless **2580/2580**, 0 UNK, byte 256/256, adversarial 9/9,
deterministic, structural atomic. Artifacts: `dictionary_out/dictionary_v3.json`,
`quality_v3.json`, `quality_v2_on_v3eval.json`.

**v2 vs v3 on the IDENTICAL new eval (the only valid comparison):**

| metric | v2 | v3 | delta |
|---|---|---|---|
| Rényi total (PRIMARY) | 0.3639 | 0.3641 | +0.0003 noise |
| Rényi content (2nd) | 0.3911 | 0.3914 | +0.0003 noise |
| whole-word% | 0.9469 | 0.9457 | **−0.0012 worse** |
| integrity | 1.0000 | 1.0000 | flat |
| fertility | 1.6401 | 1.6431 | **worse** |
| subtok/word | 2.4593 | 2.4763 | **worse** |
| tok/1k | 252.12 | 252.59 | **+0.47 worse** |
| vocab_used% | 0.7947 | 0.7976 | +0.003 |

Per-domain tok/1k all flat-or-worse: code +0.55%, math +0.77%, tool +0.24%, wiki +0.20%,
web/textbooks/code_reasoning ~0.00%. v3 still **rank 1/12 whole-word% and 1/12 integrity**;
still rank 11/12 Rényi.

**This is the third independent confirmation that the tokenizer has plateaued**: (1) 98k→131k
vocab gained <1%, (2) 210MB→1258MB code data moved code compression 282.2→280.9, (3) now 8x
total data = flat-to-slightly-worse. **At a fixed 96k vocab, more data is not a lever.**
Plausible mechanism: more data pushes more rare types past `min_frequency=2`, so a fixed
merge budget spreads across more competing candidates. Keeping v2 or v3 is close to a coin
flip; v2 is marginally better on the metrics that matter.

## TWO REAL BUGS FOUND (2026-07-16)

### BUG 1 — trainer merges across special tokens; 1244 vocab slots provably dead. FIX MEASURED.
`gather` injects `<|newline|>`/`<|indent|>`/`<|dedent|>` into `data_raw` as **literal text**
(392,024 occurrences in a single 21MB shard). The Rust trainer sees ordinary characters and
merges across them, producing tokens like `'|>####...####<|'`. But at encode time
`AddedVocabulary` matches special tokens *before* the pre-tokenizer runs — so **those merges
can never fire**. Measured on v2: of 1253 vocab tokens containing `<|`/`|>`, only **9 ever
fire** (the 3 real specials + 6 genuine Elixir/F# pipe operators). **1244 tokens = 1.27% of
vocab = 8% of the whole dead tail, spent on unreachable strings.**

**Fix is Rust-native** — a `Split` pre-tokenizer on `<\|[a-z_]+\|>` gives the trainer the same
boundary the encode path already enforces. No custom trainer needed. Measured (dev slice,
vocab 32768, `exp_rust_native.py`), vs baseline:

| design | train_s | Rényi | ww% | tok/1k | dead% | fusion_dead |
|---|---|---|---|---|---|---|
| baseline | 90.8 | 0.4344 | 0.8114 | 233.5 | 10.9 | 594 |
| **specialsplit** | **44.0** | 0.4343 | **+0.0009** | **−0.18%** | **9.7** | **1** |

Strictly better on every axis that matters **and 2x faster to train**. Rényi flat (of course
— see headline). **Recommend adopting into `dictionary_variants.bpe_bytelevel`.**

### BUG 2 — GHOST_RESERVE is declared, depended on downstream, and never applied. FIXED.
`dictionary_config` declares `GHOST_RESERVE=500` and `MERGE_TARGET=97538`, and
`model_init_hooks.py:17` computes `ghost_start = VOCAB_SIZE - GHOST_RESERVE = 97804`, then
**overwrites every embedding from 97804 up with a mean vector**, believing those ids are
unused. But `train_dictionary.py` passed `--vocab 98304` straight to `BpeTrainer` and never
consulted `MERGE_TARGET`: v2 learned **98,038 merges — exactly 500 too many**.

Measured on v2: ids 97804..98303 hold ordinary words — `Ġcheerleading`, `Ġketamine`,
`Ġpecans`, `quantile`, `DXVECTOR` — and **337 of the 500 "ghost" ids actually FIRE** on train
text (1,864 hits in a 2-shard sample). `harden_hydra_embeddings()` would collapse 337 real
word embeddings onto one identical mean vector, and the owner has **zero** free slots for
future special tokens. The tokenizer and the model-side code disagreed about the layout.

**FIXED** in `train_dictionary.py` (+ new `reserved_vocab.py`): train merges to
`VOCAB_SIZE - GHOST_RESERVE`, then append 500 `<|reserved_special_token_N|>` (Llama-3
convention, matching the existing specials). Final layout — exactly what `model_init_hooks`
already assumes, vocab still exactly 98,304:

    [0,10) specials | [10,266) bytes | [266,97804) merges | [97804,98304) reserved

Verified end-to-end at scaled-down size (4096/64): tail contiguous and complete, **0 reserved
ids fire on real text**, losslessness preserved. Names are deliberately generic — a slot's
whole point is that a role (FIM, tool-call, think) can be assigned later by renaming a fixed
id with **no retrain**.
**`dictionary_v3.json` was trained BEFORE this fix and does NOT have the reserve** — needs a
v4 retrain to gain it. `--no-reserve` restores the old behaviour.

## MODULE VERDICTS (owner's 3 merge-policy cards — built, measured, REFUTED)

### THE KILLER RESULT: Rényi and whole-word% are in direct opposition
Six merge policies, same dev slice (8 TRAIN shards, 2 held-out TRAIN shards, vocab 16,384):

| variant | Rényi | Δ | ww% | Δ | fert | tok/1k | dead% | RT |
|---|---|---|---|---|---|---|---|---|
| pmi_hybrid_k2 | 0.4818 | −0.0009 | 0.7987 | +0.0018 | 1.482 | 222.3 | 8.8 | OK |
| **specialfix** | 0.4822 | −0.0005 | **0.7992** | **+0.0023** | **1.481** | **222.2** | **8.5** | OK |
| v2_repro (baseline) | 0.4827 | — | 0.7969 | — | 1.488 | 223.3 | 9.7 | OK |
| entropy (**#1**) | 0.4830 | +0.0003 | 0.7772 | **−0.0197** | 1.510 | 226.5 | 9.0 | OK |
| pmi_hybrid (**#2**) | 0.4858 | +0.0031 | 0.7660 | **−0.0309** | 1.562 | 234.5 | 16.7 | OK |
| entropy_pmi (**#1+#2**) | 0.4916 | **+0.0089** | 0.7025 | **−0.0944** | 1.605 | 240.8 | 21.3 | OK |

    corr(Rényi, whole-word%) = -0.987      corr(Rényi, tok/1k) = +0.963
    corr(Rényi, fertility)   = +0.963

**Every policy that raised Rényi did so by fragmenting words.** Rényi-2.5 rewards a FLATTER
token distribution; whole words ARE the concentration that makes it peaked. The two are
mathematically opposed. The card predicted "Rényi ↑, whole-word% holds at #1, fertility
flat-or-better" — the measurement is the exact inverse, and the biggest Rényi win
(entropy_pmi, +0.0089) costs **9.4 points of whole-word%**, +7.8% tokens and doubles the dead
tail. **Chasing Rényi via merge policy actively destroys the owner's stated goal.**

Per the headline, the addressable Rényi range is ~0.01% of the statistic anyway — so these
policies pay catastrophic word-quality costs for noise-level metric movement.

- **#1 Entropy-driven pre-tokenization (PMI + boundary entropy)** — BUILT
  (`entropy_boundaries.py`, Harris/Jin & Tanaka-Ishii branching entropy + PMI, thresholds
  calibrated as percentiles, not hardcoded). **REJECT.** Costs −0.0197 whole-word% and +1.4%
  tokens for +0.0003 Rényi (noise). Also barely fires: with the specified rule (PMI in bottom
  25% AND entropy in top 25%) it split only 1 of 5 probe words
  (`Ġunbelievable`→`Ġunbeliev|able`; `Ġtokenization`, `Ġreinforcement`, `ĠgetElementById`,
  `Ġunhappiness` all left whole) and shrank the type table just 10% (517k→467k) for **413s**
  of segmentation. Caveat on the cited +8 F1: that is **Chinese word-segmentation F1 on PKU**,
  a different objective from Rényi density on an English+code corpus — it should not be
  expected to transfer.
- **#2 PMI-weighted merge scoring** — BUILT (`bpe_core.score_pmi` / `make_hybrid`). The
  lineage claim is **correct**: WordPiece's `count(ab)/(count(a)count(b))` is exactly PMI up
  to a log, same ranking. **REJECT.** The owner's own predicted risk ("PMI over-merges rare
  proper nouns — the hybrid mitigates this") **was right, and the hybrid did NOT mitigate it**:
  dead tail 9.7% → **16.7%**, whole-word% **−0.0309**, compression **+5.0%**. The PMI^k=2
  damped arm (`pmi_hybrid_k2`) is safe only because damping makes PMI behave like frequency —
  it matches `specialfix` almost exactly, i.e. it "works" by ceasing to be PMI.
- **#3 Parity-aware BPE** — GATE ANSWERED, **premise does not hold** (`exp_parity.py`).
  "Multi-lang" in this corpus means **12 PROGRAMMING languages**; every natural-language
  source is **English-only** (wikipedia `20231101.en`, fineweb-edu, cosmopedia, OpenR1-Math,
  glaive). The tokenization-inequality literature is about *natural* languages (non-Latin
  scripts paying 5–15x English) — **that phenomenon cannot exist in v3.** Measured skew across
  the 12 programming languages: **Gini 0.0614, worst/best 1.40x** (go 364.5 vs python 260.0
  tok/1k chars). Real but modest, and unlike natural-language unfairness it has no user-facing
  cost story. **If genuine language parity is wanted, the first step is non-English DATA, not
  merge selection** — Hydra is benchmarked against Qwen/GLM4/o200k, which are heavily
  multilingual, on an English-only corpus.

## "No long merges unless syntactic" (owner directive) — MEASURED, and the obvious fix backfires
v2 length/stream distribution: tokens **≤16 chars carry 99.97%** of the stream; **>16 chars =
568 tokens (0.58% of vocab), 0.026% of stream, 80% never fire**. The longest are junk
(128-char `Ġ` indent runs, `0000…`, `****…`, `|>####…`). **But** `max_token_length=16` would
destroy **326 legitimate identifier-like tokens** — `Ġresponsibilities` (17ch, fires 361x),
`Ġtelecommunications` (19), `Ġinterconnectedness` (19) — to remove 138 junk ones.
**Length is the wrong axis; character diversity is the right one.** `bpe_core.is_junk_merge`
rejects a merge whose result has ≤2 distinct chars beyond length 8 — kills `####`, `----`,
`0000`, indent runs at any length; keeps real words at any length. (Unit-tested; the
`lstrip('Ġ')` version silently passed the worst token in the vocab.)
Measured price of the blunt Rust lever: `maxlen24` **+0.12%** tok/1k, `maxlen16` **+0.39%** —
i.e. it costs compression. Given the owner rejected `digits3` at ~2%, this is a marginal call;
`specialsplit` alone already improves hygiene at negative cost.

## IDEA TRIAGE (owner's 5 next-gen ideas, evidence-based — 2026-07-16)
- **#5 Multi-digit tokenization — TESTED at full scale on v2 corpus.** Trained `digits3`
  (<=3-digit isolated groups, Llama3-style) and `digits1` (every digit separate). Results
  vs v2: tok/1k 246.3 → **251.8 (digits3) / 257.2 (digits1)** = WORSE compression; math
  domain 362.3 → 372.7 / 388.2 = worse; Rényi total FLAT (0.3664/0.3673 vs 0.3656);
  whole-word ~unchanged (digit rules don't touch letter runs). BUT the hygiene win is real:
  v2 vocab has **1367 arbitrary >3-length digit-run tokens** (`9999999`, `111111111111` —
  the exact glitch-audit flags); digits3 replaces them with a clean 10/100/1000 grid and
  **zero** arbitrary runs; digits1 → just 10 single-digit tokens. **Honest verdict:** pure
  compression says keep v2 (no digit rule). The claimed *downstream math-reasoning* benefit
  of strict number geometry is plausible but **only measurable by training the SSM** — NOT
  provable from tokenizer metrics, so we do not claim it. Recommendation: keep v2/v3 as the
  compression baseline; if the model owner prioritizes math/financial reasoning, `digits3`
  is a defensible ~2%-token-cost choice — decide when the SSM can A/B it. Artifacts:
  `dictionary_out/exp_digits3.json`, `exp_digits1.json`, `quality_digits{3,1}.json`,
  `exp_digits.py`.
- **#1 Entropy-gated pruning — DIAGNOSED (`exp_entropy_audit.py`, 28M-token train sample).**
  Dead tail on TRAIN is only 8.7% (vs 35% on eval — so most "dead" tokens are rare-but-real,
  not junk). Low-info candidates (top-2% freq, H(next)<1.0 bits) = just **73 tokens = 1.46%
  of stream** (`frac`,`$$`,`sqrt`,`Ġ*/`,`References`,`ĠTherefore`...) — these are genuine
  domain tokens, not garbage; deleting them would HURT, not help. Stream share by class:
  word-like 65.7%, punct/space-run 22.0%, structural 6.2%, digit-run 6.2%. **Verdict:** the
  premise ("many high-freq low-info tokens to prune") is NOT true for this vocab — headroom
  is tiny and the honest lever remains data diversity, not entropy pruning. Not worth a
  pruning loop.
- **#2 Compute-aware cost weighting — already answered:** 98k→131k vocab bought <1%
  compression (past the knee); owner-fixed 96k is on the right side. No loop needed.
- **#3 RegEx evolution (GA) — partially done + honesty caveat:** the bounded sweep
  (bytelevel vs wsplit vs digits3 vs digits1) IS the useful part and is done; a full GA
  risks tuning-to-eval (forbidden) and needs a separate dev slice if ever pursued.
- **#4 Cross-lingual anchor mapping / semantic merging / WordPiece-Unigram — NO at
  tokenizer level:** forcing distinct surface strings into one ID breaks the lossless
  bijection (our core guarantee, 1290/1290); unigram already lost the bakeoff (385 vs 335
  tok/1k) and fragments words (would drop our #1 whole-word%); native byte fallback already
  exists (256/256, 0 UNK). Semantic/anchor relationships belong in model embeddings, not the
  flat dictionary — same answer as the token-linking question.

## v2 UPDATE (2026-07-16, after machine restart) — CURRENT BEST: `dictionary_out/dictionary_v2.json`
Step 0/1 below are DONE. Re-gathered balanced multi-language corpus (189 shards, 3.31GB raw:
code 630MB across 12 langs, code_reasoning 419, web 682, wiki 629, textbooks 629, math 114
(source-capped), tool 210) → retrained bytelevel 98,304 → re-benchmarked BOTH v2 and big on
the SAME new multi-lang held-out eval (apples-to-apples; old quality_big.json used a
python-only code eval and is not comparable).

**v2 vs big, identical new eval (12-tokenizer field):**
- whole-word%: 0.9490 → **0.9525, still rank 1/12** (best in field)
- fertility: 1.6022 → 1.5955 (better); subtok/word 2.446 → 2.438 (rank 8→6)
- tok/1k: better in every real domain (code −1.20%, wiki −0.62%, web −0.41%); overall 247.4 → 246.3
- vocab_used: 64.4% → **67.0%** (dead tail shrunk ~2.6pts — data diversity, the honest route)
- Rényi eff TOTAL (primary): 0.3661 → 0.3656 — **flat (−0.0006, noise)**, still rank 11/12.
  Content (disclosed secondary): 0.3907 → 0.3901, rank 7/12. The density gap remains
  dominated by structural injection (~7% of stream), not fixable by corpus mix.
- Validation: ALL PASS — lossless 1290/1290 (+ independent 400/400 random held-out +
  200/200 unicode fuzz), 0 UNK, byte 256/256, deterministic, glitch audit passes
  (60 borderline: ctrl-char/digit-run merges from code corpus — cosmetic, under threshold).

**Verdict (honest):** v2 kept — equal-or-better across the board + honors the multi-language
directive. Rebalancing did NOT move total Rényi; remaining density levers would be
structural-token changes (model-side question) or merge-algorithm work, not more data mixing.
Old corpus backed up at `_backup_codeweighted/`. Results: `dictionary_out/quality_v2.json`
vs `dictionary_out/quality_big_neweval.json`. Reproduce: `bash run_v2.sh`.

## Goal (owner directive, restated)
Keep vocab at **96k (98,304) — do NOT change it.** The point of Hydra is an open-source,
frontier-level tokenizer whose vocab is **dense and rich** so tokens map to real
word/morpheme units and the downstream Mamba-2 SSM learns **word relationships**
efficiently. Raw compression is **not** the primary goal. Benchmark honestly against the
full field up to ~200k vocab (there is no widely-available 400k tokenizer; 256k ones —
Gemma/Command-R/Aya — are gated and unavailable to acct SmaterAi).

## HONESTY RULES (owner-mandated — never violate)
- No benchmark-cheating. Every genuine improvement must come from data/algorithm, never
  from measurement tricks.
- Eval is strictly held-out (`data_eval/<domain>/e*.txt`, disjoint from `data_raw`). Never
  train on eval, never tune to eval.
- Report **total** Rényi density (structural tokens included) as the primary number.
  Content-density (structural excluded) is a DISCLOSED secondary diagnostic only, never
  presented as "the" density. Same for any exclusion.
- Do not claim compression parity with 128k–200k vocabs; at 96k that is not honestly
  achievable and we say so.

## What's DONE
1. **Pipeline verified at scale.** 1GB smoke (`dictionary_1gb_run.json`) and a 3.5GB
   code-weighted run (`dictionary_big.json`, the current best). Both vocab=98,304,
   lossless 1250/1250, 0 UNK, byte-coverage 256/256. Independently re-verified (400/400
   random roundtrip, own adversarial set).
2. **Label/error fixes (honest):** `benchmark_dictionary.py` + `quality_suite.py` now show
   dynamic `Hydra-{vocab//1024}k` (was hardcoded "Hydra-64k"/"0.42x"). `validate_dictionary.py`
   glitch audit rewritten to flag only genuinely pathological tokens (control chars, long
   alphanumeric runs) — now PASSES honestly (74 borderline digit-runs, < threshold).
3. **New tools:**
   - `gather_corpus_big.py` — batches docs into ~20MB shards (was 1-doc-per-file → 265k
     inodes at 1GB; now ~200 shards at 3.5GB). Env: HYDRA_BUDGET_SCALE/EVAL_SCALE/SHARD_MB.
   - `benchmark_rigorous.py` — the real deliverable. Multi-tokenizer (Hydra + 11 others,
     32k–200k) on compression AND word-relationship quality (fertility, whole-word%,
     subtok/word, integrity, Rényi eff total+content, vocab-used%). Writes JSON.
   - `exp_design.py` — pretokenizer×vocab sweep (already run, see findings).

## KEY FINDINGS (all measured, in `dictionary_out/quality_big.json`)
- **`bytelevel` pretokenizer beats `wsplit` (cl100k regex) on every domain.** No
  pretokenizer redesign needed — tested, not assumed.
- **Compression has plateaued:** 98k→131k vocab gained <1%; 210MB→1258MB code data moved
  code compression only 282.2→280.9. So neither more vocab nor more data meaningfully helps
  compression. (This is why compression is not the lever.)
- **Hydra is FRONTIER-BEST on word alignment — the metrics that matter for word
  relationships:**
  - whole-word %: **0.955 — rank 1/12** (beats o200k, Qwen, everyone)
  - word-integrity: **1.0000 — rank 1/12** (tokens never fuse two words)
- **Weak spot = Rényi density (richness):** total 0.364 → **rank 11/12**. Diagnosis:
  structural injection makes `<|newline|>` the #1 token (5.73%); structural = 7.3% of
  stream. Excluding it → 0.385 (closes ~57% of gap to cl100k's 0.401). Remaining ~0.015
  gap vs same-size cl100k is genuine merge-quality/data-diversity. 35% of vocab never fires
  on eval (dead tail).

## NEXT STEPS (planned, not yet done)
0. **MULTI-LANGUAGE CODE (owner directive, now wired but NOT yet run).**
   `gather_corpus_big.py` was updated: the `code` domain now streams 12 languages from
   the-stack-dedup round-robin (python, javascript, typescript, java, c, cpp, c-sharp, go,
   rust, php, ruby, shell), splitting budget+eval evenly. Verified: script parses, and
   js/rust/go stream OK. The current `data_raw`/`dictionary_big.json` are still
   **python-only** (built before this change) — must re-gather + retrain to honor it, and
   the code eval will then be multi-language too (more representative benchmark).
1. **Re-gather (multi-lang) + rebalance** (honest improvement): current mix is 36% Python
   only; code-weighting didn't help compression. Move toward even/diverse domains AND
   multi-language code → richer, denser general vocab; expect Rényi + fertility to improve
   while whole-word stays #1. Run: `HF_TOKEN=... ./.venv/bin/python gather_corpus_big.py`
   (adjust per-domain budgets toward balance first). Then retrain bytelevel 98k
   (`train_dictionary.py --vocab 98304 --out dictionary_out/dictionary_v2.json`), re-run
   `benchmark_rigorous.py dictionary_out/dictionary_v2.json --json quality_v2.json`,
   compare to `quality_big.json`. KEEP only if metrics genuinely improve (no cheating).
2. Optionally test reducing the dead-token tail (data diversity is the honest route; do NOT
   just raise min_frequency in a way that drops to byte fallback).
3. **Do NOT** pursue: unigram (bakeoff shows it fragments more → would LOWER whole-word%,
   our best metric); bigger vocab (owner-fixed at 96k); chasing raw-compression wins.
4. Produce the final honest report/artifact: Hydra leads the field on word-alignment
   (whole-word%, integrity), is competitive on content-density, and is compression-bound
   only by its (deliberately small) 96k vocab.

## The owner's "token linking" question — answered
Tokenizers must be a flat, deterministic text↔ID bijection; optional inter-token links
would break determinism and don't fit a flat-sequence LM. The relationship the owner wants
lives in (a) the learned **embedding vectors** (king−man+woman≈queen is the link, as
geometry) and (b) the **model's state/attention** (Mamba-2 carries relevant context, drops
the rest = "link if needed"). The tokenizer's job is to make those easy by giving each word
a **stable, whole-word token** (one clean embedding hub) — exactly the whole-word%/integrity
we already lead on. Explicit links, if ever wanted, are a MODEL-side feature, not a
dictionary change.

## NEW FILES (2026-07-16 merge-policy workstream)
- `bpe_core.py` — custom BPE trainer with pluggable merge scoring. **Verified to reproduce the
  Rust BpeTrainer exactly: 2734/2734 merges in identical order.** (Required matching Rust's
  tie-break: equal count → smaller token-id pair wins, per `Ord for Merge`. String tie-breaks
  gave only 54.6% order agreement even at 99.5% merge-set overlap.) ~14x slower than Rust
  (13.0s vs 0.9s @ vocab 3000/1 shard) — fine for dev slices, not for production 98k.
  Contains `score_freq` / `score_pmi` / `make_hybrid` / `is_junk_merge`.
- `entropy_boundaries.py` — Module 1 boundary model. Guards the leading `Ġ`: `Ġword` IS the
  whole-word form, so a boundary there would gut whole-word%.
- `exp_merge_policy.py` — dev-slice bake-off (TRAIN-carved dev; eval never touched).
  `--verify-rust` runs the parity proof.
- `exp_rust_native.py` — Rust-native designs (specialsplit / maxlen / codesafe), full speed.
- `exp_parity.py` — Module 3 gate; per-programming-language cost + Gini.
- `reserved_vocab.py` — BUG 2 fix; `train_dictionary.py` now reserves the tail by default.
- Results: `dictionary_out/exp_merge_policy.json`, `exp_rust_native.json`.

## Files map
- **v3 (newest, 27GB corpus): `dictionary_out/dictionary_v3.json`** + `quality_v3.json`
- **v2 (marginally better on ww%/fert/tok1k): `dictionary_out/dictionary_v2.json`**
- Apples-to-apples baseline: `dictionary_out/quality_v2_on_v3eval.json`
- v2 corpus backup: `_backup_v2corpus/data_raw` + `data_eval` (v3 corpus is live in `data_raw/`)
- Best tokenizer (older): `dictionary_out/dictionary_big.json` (3.5GB corpus, 98k)
- Comparison baseline: `dictionary_out/dictionary_1gb_run.json`
- Quality results: `dictionary_out/quality_big.json`
- Corpus (code-weighted 3.5GB): `data_raw/` (209 shards) + `data_eval/<domain>/`
- Backups of prior corpora: `_smoke_backup/`
