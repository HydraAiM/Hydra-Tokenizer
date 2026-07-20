# Hydra Tokenizer Factory

Builds Hydra's own **ByteLevel-BPE tokenizer** (**120k = 122,880 — owner decision 2026-07-16,
hard ceiling, never exceed without a new owner decision**) with lossless structural tokens
(`<|indent|> <|dedent|> <|newline|>`), for a **Mamba-hybrid SSM + MLP + MTP-head model** (not a
dense-attention transformer — see §3.1 for why that changes what the vocab should optimize for).

> **This README is the project's source of truth, written to be read cold with no prior
> context — if this repo were the only thing that survived, this file should be enough to
> rebuild the reasoning, not just the code.** The full chronological experiment log (every build,
> every number, in the order it happened) lives in `HANDOVER.md` (most recent) and
> `HYDRA_WORDQUALITY_STATUS.md` (deep historical record through v4). This file states the
> **current, corrected understanding** — where the two disagree, this file wins; if you need to
> know how a conclusion changed over time, read the handover.
> _Last accurate: 2026-07-20._

> **If you are reading this skeptically (the intended way to read it): the honest headline is
> "genuinely competitive, top-2 to top-5 on most metrics against an 18-tokenizer field, at ~1000x
> less training data than several competitors" — not "beats everyone."** Three things a hostile
> read would check first, answered directly:
> 1. **Is any claim just asserted?** No number in this file should be trusted without its
>    reproduction command; every §2/§4 claim has one (`python report.py <tag> --scorecard
>    --field`). Point them at `dictionary_out/quality_*.json` for the raw artifact, not this prose.
> 2. **Is the comparison fair?** No — and that's disclosed, not hidden: Hydra trains on 1.75-4GB;
>    several competitors it's compared against trained on 2.5TB-scale or trillion-token corpora
>    (100-1000x more). See `HANDOVER.md` §-2 for the specific competitors and sources. This is the
>    single most important caveat in the project — read it before trusting any field-standing
>    number.
> 3. **Has anything here ever been wrong and silently fixed?** Yes, on purpose left visible: the
>    flagship "#1/12 whole-word%" claim was overturned by a field expansion (§2 below), a bootstrap
>    CI/`integrity_ctx` claim was found unverified against its own artifacts and corrected in place
>    (`HANDOVER.md` §0), and a real measurement bug (`Phi3` scoring an impossible exact 0.0) was
>    found and fixed 2026-07-20 (`HANDOVER.md` §-6). None of these were caught by an outside
>    reviewer — they were caught by this project checking its own claims against disk artifacts,
>    which is the standard the whole repo is held to (§1's PROVABILITY STANDARD).

## Cold start, in one paragraph

`CFG.VOCAB_SIZE = 122,880` (`dictionary_config.py`) is the hard ceiling for every build. The
**ship candidate is still open between two builds**, and it is genuinely a judgement call, not a
bug: `dictionary_v7_120k.json` wins on **encyclopedic (Wikipedia) text**, `dictionary_v9_120k.json`
wins on **web text** by a larger margin, and English is a wash either way (§4 has the numbers).
`dictionary_v10_120k.json` (CJK-pretoken bounding on top of v9's mix) does **not** resolve that —
it is a sub-1%-either-direction wash against v9 on all three rulers. `report.py`'s hardcoded
default is `v7_120k`; treat that as "last explicit decision," not "current best," until the owner
picks. Every build is trained with `./run_build.sh --tag vN --train-gb G` and read with
`python report.py vN_120k --scorecard --field` (§5). A localhost dashboard
(`.venv/bin/python dashboard.py` → `:8765`) gives the same information visually (§5).

**CORRECTED 2026-07-20 — the current artifact is `v11`, not `v10_120k_expanded`; see
`HANDOVER.md` §-6 for the reconciliation.** `dictionary_v11_120k.json` is the latest real build
(adopts the special-token-merge fix, BUG 1, previously unadopted) and is scored in
`dictionary_out/quality_v11_120k.json` against the full 18-tokenizer field (6 real ≥250k-vocab
competitors: Gemma2 256k, NLLB-200 256k, XLM-RoBERTa 250k, mT5 250k, BLOOM 250k, Aya-101 250k —
exactly what the 750k-field goal needed and didn't have). **Against that field, Hydra is #2/18 on
whole-word% (Gemma2 leads, 0.8312 vs 0.8242) and #4/18 on compression** (XLM-RoBERTa and Gemma2
both beat-or-tie Hydra). **Hydra does not currently lead the field outright on any single
metric.** It remains genuinely competitive — top-2 to top-5 on every metric except the
already-dead Renyi-eff — and integrity's tied-constant pattern is now visibly explained (8 of 18
score below 1.0000, not 2 of 12: bigger/newer tokenizers increasingly carry cross-word merges).
Reproduce with `python report.py v11_120k --scorecard --field`. The paragraph below is the OLD
12-tokenizer standing, kept for its own historical accuracy, not the current honest answer to
"does Hydra beat the field":

**What was proven and winnable at 120k, against the OLD 12-tokenizer field (re-verified
2026-07-18, superseded by the correction above):** Hydra was #1/12 in whole-word% (0.8243), #2/12
on raw compression (beaten only by `o200k` at 63% more vocab), #2/12 on worst/best-language ratio
and #3/12 on language Gini (DeepSeekV3 led both; Llama3 also beat Gini). `integrity` is a **tied
constant**, not a distinguishing win (§2). The owner's stated goal (widened 2026-07-18, then
2026-07-19) is **"beat every tokenizer under 750k vocab on real metrics"** — §3.1/§4 explain why
that needed a wider field to even test, which is now built; the honest answer with that field is
above, not a win, but a real, current, competitive standing.

---

## 1. The goal (owner directive — read this first)

**Vocab: 120k (122,880), the stated MAXIMUM, never exceed without a new owner decision.** The
point is **not** raw compression — it is a **dense, rich vocab whose tokens map to real
word/morpheme units**, so the downstream Mamba-hybrid model learns word relationships efficiently
with as few recurrent-state hops per concept as possible (§3.1). Benchmark honestly against the
full loadable field.

**2026-07-18 update:** the goal was restated as *"beat all tokenizers under 750k vocab on real,
proven metrics — deep, multi-level tests that prove it, not fake it."* This does not relax the
120k ceiling; it is a target for the **field the tokenizer is judged against**, and it is not yet
a testable claim — see §3.1 and §4's "what's still open" for the two concrete blockers and what
closes them.

### HONESTY RULES (mandated — never violate)
- **No benchmark-cheating.** Every gain must come from data or algorithm, never measurement tricks.
- **Eval is strictly held out** (`data_eval/<domain>/`, disjoint from `data_raw/`). Never train on
  eval, never tune to eval — tune on a TRAIN-carved dev slice.
- **Any exclusion must be disclosed**, never silent.
- **Never compare across evals** (`data_eval` = Wikipedia register, `data_eval_web` = web
  register — §4a). `report.py` refuses and prints `!!! CROSS-RULER` if you try.
- **Report tok/1k (script-agnostic, character-normalised) as the honest cross-language
  comparison.** Rényi density is a disclosed, honestly-labelled dead end (§2), not a headline.
- **A delta smaller than its bootstrap CI is not a claim** — bootstrap CI code exists
  (`benchmark_rigorous.py`'s `bootstrap_ci`/`_bootstrap_tok1k`, stratified 1000-resample, 90%
  interval) **but as of 2026-07-19 no `quality_*.json` on disk has ever actually contained a
  `_bootstrap_tok1k` key — checked directly across 4 files, not assumed.** Treat every existing
  headline delta as a single-point estimate with no CI until one run's output is confirmed to
  carry it. This is a live example of the rule below, not just a rule.
- Do not claim compression parity with a 2-4x larger vocab. It is not honestly achievable by BPE
  alone at a fixed vocab (§3.1's SuperBPE point is the one lever that can move it), and we say so.

### THE PROVABILITY STANDARD (added 2026-07-19, owner directive)
**Every benchmark claim about Hydra must survive hostile, technically literate scrutiny — the
standard is "would this survive a skeptical frontier-lab reviewer or a critical Reddit thread,"
not "did our own script print a bigger number."** A claim that cannot be checked against an
artifact on disk right now is not a claim, it is a hope. Concretely, before a number is written
into this file, `HANDOVER.md`, or said out loud, it must have:
1. **An exact reproduction command** (`python report.py ... `, `python benchmark_rigorous.py ...`,
   or equivalent) that a skeptic can run themselves against this repo, with no hidden state.
2. **A stated sample size** (doc count, char count, language count) — "we beat X" without an N is
   not falsifiable.
3. **Either a confidence interval, or an explicit "single point estimate, no CI yet" hedge.**
   Never state a sub-2% delta as decided fact without one or the other — see the bootstrap-CI
   example above for what happens when this rule is skipped: a *claimed* CI was cited in this
   file before anyone actually confirmed one had ever been written to disk.
4. **A pointer to the raw artifact** (`dictionary_out/quality_*.json`, `dictionary_out/exp_*.json`)
   the number was read from — not "trust the summary," "here is the file, go look."
5. **Field-wide comparison, never a cherry-picked competitor subset.** If Hydra loses on a metric
   for part of the field, that must be stated in the same breath as any metric it wins (§2 already
   does this for whole-word%/integrity/Gini — that is the model to copy, not the exception).
6. **Every disclosed confound stays disclosed** — a rewrite that compacts prose must never quietly
   drop a caveat to make a section shorter or a claim cleaner.
**When auditing an existing claim against this standard and it doesn't hold up, the fix is to
correct the claim in place (with a dated note saying what was found), not to quietly delete the
inconvenient part.** A README that only ever gets more confident over time, never corrected, is
itself a symptom of not applying this standard.

---

## 2. What is settled (do not re-litigate — each cost real compute)

### Rényi-efficiency is a DEAD END — all three levers are closed by measurement
Rényi-2.5 "density" is **a statistic of the top ten tokens**: top-1 (`,`) is 31.8% of
`sum(p^2.5)`, top-10 is 98.25%, everything below rank 1000 is 0.01%. Since α=2.5>1 the statistic
is dominated by the largest probabilities — arithmetic, not corpus-specific. Three independent
attempts to move it all failed for the same reason:
1. **Merge policy** (PMI/entropy/hybrid, 6 policies tested) only edits the dead tail (0.01% of the
   statistic) — and `corr(Rényi, whole-word%) = −0.987`: raising Rényi *requires fragmenting
   words*, because Rényi rewards a flat distribution and whole words are the concentration. It is
   mathematically opposed to this project's actual goal.
2. **More data**: 8x the corpus (v2→v3) moved it +0.0003. Flat.
3. **Structural injection**: retraining *without* the structural tokens (not just excluding them
   from the measurement) made Rényi go *down*, not up — the mass just redistributes to `,` `.`
   `Ġthe`. The head is peaked by Zipf's law, not by the structural tokens. (The injection is
   otherwise free — −0.04% compression, noise — so keep it; it buys the model explicit structure
   at zero cost, it just isn't a density lever.)

Also `Rényi-eff = H / log2(V)` divides by vocab size, so **32k vocabs top the table by being
small** and 120k scores worse than 96k for the *same* distribution — not a winnable or meaningful
cross-vocab target. Report it honestly (bottom of the field) and compete elsewhere.

### Whole-word% and integrity — corrected framing (read this before quoting either as a headline)
[SuperBPE, arXiv:2503.13423](https://arxiv.org/abs/2503.13423) (COLM 2025) proves BPE with
whitespace pretokenization has a **hard upper bound**: bytes-per-token can never exceed the mean
word length, even at infinite vocab, because the best case is "one token per whitespace-delimited
word." SuperBPE passes that bound with a ~12k vocab by letting merges bridge whitespace after a
subword warm-up.

Hydra's whole-word%/integrity numbers measure how completely we fill that box, not how far ahead
we are of a field that has partly stepped out of it:
- **`integrity` is a CONSTANT, not a win.** 10 of 12 field tokenizers score exactly 1.0000 — it is
  1.0 for any whitespace-pretokenized BPE *by construction* (`build_word_table` makes a
  cross-word merge structurally impossible). Only `DeepSeekV3` (0.9980) and `GPT4o-o200k`
  (0.9903) score below, because they are the only two carrying multi-word "superword" tokens —
  and they are also the two that beat Hydra on its worst languages (`o200k` #1 on `hi` at half our
  cost; `DeepSeekV3` #1 on `zh`). The metric's only discriminating power is penalising the
  technique that beats us where we're worst.
- **`whole-word%` is a 0.6% lead over `o200k` (0.8243 vs 0.8199), not a moat** — and `o200k`
  reaches that number *while also* carrying superwords and halving Hydra's `hi` cost, at 200k
  vocab (~1.6x ours). "Superwords must cost whole-word%" is therefore not a law.
- Independently corroborated by [arXiv:2510.21909](https://arxiv.org/html/2510.21909): whitespace
  pretokenization is the single largest driver of cross-lingual token-cost inequity, SuperBPE is a
  substantial mitigation, and more/parallel data buys ≤1% (matches this project's own "volume is
  not a lever" finding below).

**Net (12-tokenizer field, 2026-07-18): Hydra was #1/12 whole-word%, #2/12 compression, #2/12
worst/best-lang, #3/12 language Gini (DeepSeekV3 and Llama3 ahead) — a strong #2–3 on parity, not
the outright leader. SUPERSEDED 2026-07-19: on the honest 18-tokenizer field (real ≥250k-vocab
competitors added — see Cold Start summary above and `HANDOVER.md` §-1), Hydra is #2/18
whole-word% (Gemma2 leads), #4/18 compression, #7/18 Gini, #5/18 worst/best — competitive
everywhere, outright leader nowhere.** Don't repeat "#1 in whole-word%" without this correction;
that claim was true of a field that stopped at 200k vocab and is not true of the field the
project's own 750k-vocab goal requires testing against.

**UNDISCLOSED CONFOUND, caught 2026-07-19 (the owner asked directly whether this comparison was
fair — it wasn't fully disclosed, and it should have been): none of the numbers above control for
TRAINING CORPUS SIZE, and the gap to several competitors is enormous, not incidental.** Hydra
trains on 1.75–4GB. `XLM-RoBERTa` (now the worst/best-lang leader) trained on CC-100, **2.5TB**
(~1,400x Hydra's corpus). `mT5` (now the Gini leader) trained on mC4, all 71 monthly CommonCrawl
scrapes, TB-scale. `Gemma2` (now the whole-word% leader)'s parent model trained on 2–13 *trillion*
tokens. `Llama3` didn't train a tokenizer at all — it extends GPT-3.5's merge list, inheriting an
undisclosed but almost certainly far larger corpus. Hydra's own "data volume is not a lever"
finding (§2, "Other settled results") is real but only tested across a 1.75–27GB range — it has
never been tested at this 100–1000x gap, and currently *can't be*: a bigger multilingual run is
blocked by BUG C (§4, CJK RAM explosion, still open). **A concrete, specific number that makes
this more than an abstract worry: Hydra's `hi` allocation is 59MB of actual training text** (its
Wikipedia source was exhausted before the gather could fill its budget — §4). It is not a
coincidence that the metrics competitors just overtook Hydra on (whole-word%, Gini, worst/best-
lang) are exactly the ones most sensitive to tail/rare-word/cross-lingual coverage, while
compression — dominated by fast-saturating high-frequency merges — barely moved. This is a
plausible story, not a proven one, and it is **disclosed, not resolved** — see `HANDOVER.md` §-2
for the full writeup and what closing it would actually require. Every field-comparison claim in
this document should be read with this attached, the same way vocab-size differences already are.

### SuperBPE — implemented, validated, one lever that can move past the whitespace ceiling
`bpe_core.train_superbpe` (self-tests: `python bpe_core.py`). Stage 1 trains plain BPE to a
`transition_point` t; stage 2 regroups pretokens `chunk_words` at a time and continues the same
merge loop (`train_bpe(init_vocab=, init_merges=)`). Pinned invariants: `t >= vocab_size`
reproduces plain BPE exactly (strict superset — the knob cannot lose what we have);
`chunk_words=1` reproduces plain BPE for any t (proves the stage-2 continuation is exact); `t=0`
measurably fuses word *fragments* while a sufficient t yields only complete-word superwords
(stage 1 — reaching the whole-word plateau, ~50k vocab per the paper's Fig. 1 — is load-bearing,
not decoration).

**The dead-slot bug (found + fixed 2026-07-17) — the recurring shape of every bug in this
project.** The default pre-tokenizer regex splits on whitespace *before* any merge runs, so a
learned cross-whitespace token could never be emitted — it sat in the vocab as a dead slot,
costing an id and never firing, making the tokenizer strictly worse than plain BPE. Fix:
`build_tokenizer(..., superword=True)`. **The rule this project keeps re-learning: the training
constraint and the encode constraint must be the same constraint — assert behaviour at the encode
path, never the presence of a token in a dict.** How it was caught: the first sweep measured
"+1.3% worse than BPE" at *both* 8.4MB and 100.7MB of data with an unchanged superword count under
12x the data — a real effect moves with data, a dead slot does not. **Every superword number from
before 2026-07-17 is void.**

`integrity_ctx` (README-flagged blocker, **implemented 2026-07-18**): the old `integrity` metric's
regex flagged any cross-word token, unable to tell a genuine complete-word superword from a
fragment-fusion defect. `benchmark_rigorous.py` now has an additive `is_valid_superword()` key
that checks source-text alignment, so a correct SuperBPE run is no longer scored as broken.

**Status: implemented and instrumented; production-scale evidence is still being gathered.** The
one sweep that ran pre-dates the dead-slot fix and is void. A vocab-16384 sweep (post-fix) is
*below* the ~50k whole-word plateau, so a negative there is weak evidence (may measure the vocab
budget, not the method) while a positive would be strong. **A ≥50k-vocab production sweep is the
single most consequential open experiment in this project** — it is the one mechanism that can
plausibly move raw compression past a fixed-vocab BPE tokenizer's structural ceiling (§3.1), which
is exactly what the 750k-field goal needs. Check `dictionary_out/exp_superbpe.json` for the
latest result before citing a number.

**The trade, stated honestly:** superwords consume slots that would otherwise hold whole words, so
whole-word%/integrity go down by construction in exchange for compression and parity. The
SuperBPE paper's own downstream 8B-LM result was +4.0% average over 30 tasks, +8.2% MMLU, at 27%
less inference compute — but that is their result, not a Hydra measurement, and is cited only as
motivation, never as evidence for this tokenizer.

### Parity-aware BPE — the first algorithmic (not corpus) win
Implements Foroutan et al. [arXiv:2508.04796](https://arxiv.org/abs/2508.04796) (ACL 2026) in
`bpe_core.train_bpe_parity`: at each step, elect the worst-compressed language and take the best
pair from *that* language's corpus only, apply the merge to all languages. Dev scale (vocab 8192,
10 languages, held-out FLORES half — parity **must** be measured on N-way parallel data, or
`argmin CR` just elects the widest script, not the worst tokenizer):

| | freq (baseline) | parity | hybrid (50% global, then parity) |
|---|---|---|---|
| Gini | 0.1005 | **0.0533 (−47%)** | 0.0598 (−40%) |
| worst/best | 2.04 | **1.59 (−22%)** | 1.65 (−19%) |
| mean-cost price | — | +2.9% | **+1.1%** |

Hybrid is the better trade (85% of the parity gain for 38% of the cost). Not yet run at production
(120k) vocab — `bpe_core` is pure Python, ~14x slower than the Rust trainer, so a timed
production-scale run is the prerequisite before any parity-aware ship decision. `hi` stays worst
under every objective tested — an objective cannot fix a data-supply shortage (its Wikipedia
source is exhausted).

### Other settled results (do not re-run these experiments)
- **Data volume is not a lever at fixed vocab** — confirmed independently on English (v2 3.3GB ≈
  v3 27GB) and on multilingual (v7 1.75GB ≈ v8 4GB, ±0.46%). The corpus **mix**, not volume, is
  the lever with evidence behind it.
- **PMI/entropy merge-policy objectives lose** (`exp_merge_policy.json`) — an "information gain
  per slot" objective fragments words, which is the −0.987 Rényi/whole-word correlation
  demonstrating itself, not an artifact.
- **`bytelevel` beats the cl100k-style `wsplit` regex** on every domain (tested, not assumed).
- **Digit-grouping rules (`digits3`/`digits1`) lose** on compression (+2%).
- **Unigram loses** the bakeoff and fragments words.
- **"No long merges unless syntactic" is the wrong axis.** Length correlates weakly with junk;
  character-diversity (`bpe_core.is_junk_merge`, ≤2 distinct chars beyond length 8) kills
  `####`/`0000`-style junk at any length while keeping real long identifiers
  (`Ġresponsibilities`, 17 chars, fires 361x). The blunt length cap costs compression for no
  quality gain.
- **Script-aware CJK/Thai pre-splitting is a dead end.** Isolating each CJK character forbids
  cross-character merges and measured **35% worse** Chinese fertility. Byte-level BPE's
  statistical merging (what GPT-4/Llama/cl100k do) is correct; SentencePiece exists to avoid
  pre-segmentation, not require it.
- **NFC normalization is free but near-useless on this corpus** — already ~100% NFC. Applied to
  the data at gather time (not as a tokenizer normalizer, which would break byte-losslessness).
- **Per-language budget weighting is a PARITY lever, not a compression lever** — reallocating
  bytes toward dense scripts leaves mean tok/1k flat while improving Gini/worst-best. It
  redistributes cost, it does not lower it.

---

## 3. Architecture

**preprocess-inject.** Structural markers are injected into raw text
(`structural_preprocess.inject`) *at gather time*, then a standard, serializable ByteLevel BPE is
trained — no custom Python pre-tokenizer (can't serialize, and is slow).

```
train:  raw_text -> inject() -> tokenizer.encode()
decode: tokenizer.decode() -> strip_structural() -> raw_text     # lossless by construction
```

**Vocab layout at the current 122,880 ceiling** (`dictionary_config.CFG`; load-bearing —
`model_init_hooks.py` derives `ghost_start = VOCAB_SIZE - GHOST_RESERVE` from it):
```
[0, 10)            specials       <|begin_of_text|> ... <|newline|>
[10, 266)          byte alphabet
[266, 122380)      learned merges
[122380, 122880)   reserved       <|reserved_special_token_0..499|>
```
(The 96k config, `--vocab 98304`, remains reproducible and uses the same layout scaled to
`[266, 97804)` merges / `[97804, 98304)` reserved — `reserved_vocab.py`'s `merge_vocab_target()`
computes this from `CFG` either way, so it never needs hand-editing.)

### 3.1 Why the target model (Mamba-hybrid SSM + MLP + MTP heads) changes what the vocab should optimize for

**Added 2026-07-18. This is REASONED ANALYSIS, not a measurement — flag it as such if quoted.**
No experiment in this repo tests it; it exists to sharpen *which* lever gets priority (SuperBPE
vs. raising the vocab ceiling), not to unilaterally decide the ceiling question, which stays the
owner's call.

The consumer is not a dense-attention transformer, and that changes two things about the
vocab-size argument that the field's 100k–256k vocabs (Qwen/o200k/DeepSeekV3/...) were largely
sized for:

1. **The classic "bigger vocab → shorter sequence → quadratic compute savings" argument is weak
   here, not absent.** Full self-attention costs O(n²) in sequence length, so shrinking n by
   growing vocab pays off quadratically — a real reason dense transformers keep pushing vocab up.
   A Mamba/SSM layer is O(n) (linear recurrent scan), so the same shortening only pays off
   *linearly* per SSM layer. If the model is a hybrid (a few full/windowed attention layers
   interleaved with many SSM layers), those sparse attention layers still get the quadratic
   benefit — so the argument survives, just diluted to however few layers are attention.
2. **A different, stronger argument replaces it as primary: fixed-capacity recurrent state.** An
   SSM layer compresses everything before position *t* into a fixed-size hidden state, updated
   recurrently — it cannot look back and re-read a raw token the way attention's KV cache can.
   Every token step is one lossy state update. A semantic unit fragmented across multiple tokens
   costs multiple recurrent hops to represent what a whole-word token would represent in one —
   each hop is a chance for interference/decay in a capacity-bounded state (the same failure
   family classic RNNs had; Mamba's selective/gated update mitigates it but does not remove the
   bound). **Fewer, semantically-complete tokens per concept ⇒ fewer recurrent hops ⇒ less state
   pressure ⇒ better long-range retention for a fixed state size.** This values whole-word%/token
   density *more* for this architecture than for pure attention, where a fragmented word costs
   extra sequence length but nothing is lost — attention can always re-attend the pieces exactly.
3. **MTP heads want low-redundancy targets.** An MTP head predicting token *t+k* gets a
   near-trivial target when *t+k* is the tail fragment of a word already mostly determined by
   `t..t+k-1` — that head's capacity is wasted on a near-deterministic completion instead of a
   genuinely new unit. Whole-word/morpheme tokens make each head's target more independent and
   information-dense.

**Net implication for prioritization:**
- **SuperBPE is the first lever, not "raise the ceiling."** It reduces recurrent-hop count at a
  *fixed* vocab by letting merges bridge whitespace for common multi-word units — exactly what
  points (2) and (3) reward, and it needs no owner sign-off on the ceiling to test.
- **If the ceiling is ever raised, the extra budget should target whole-word/morpheme/superword
  coverage, not raw tok/1k rank against o200k-class competitors** — raw compression is the metric
  that matters most for a dense-attention model's compute budget, and a weaker proxy for what this
  architecture needs (fewer state-decaying hops per unit of meaning). A vocab-normalized
  whole-word%/parity framing (`report.py --scorecard`) is the more architecture-honest way to
  state "beat the field."
- This does not make raw compression irrelevant — a hybrid's attention layers and the
  embedding/softmax compute at every layer still benefit from it — only not the primary lens.

---

## 4. Build history

**Every "multilingual" number before v6 measured a tokenizer that had never seen a non-English
shard** — a shard-domain bug (below) silently dropped the entire multilingual block for three
builds, and every metric stayed plausible throughout. Read the bug list before trusting any
pre-v6 multilingual claim anywhere (including old commit messages or exported notes).

| build | corpus | vocab | what changed | headline result |
|---|---|---|---|---|
| v2 | 3.3GB, EN + 12 code langs | 96k | balanced re-gather | best English-only build |
| v3 | 27GB, same mix | 96k | 8x the data | **flat** — first confirmation data volume isn't a lever |
| v4 | 16GB gathered / 6GB trained | 96k & 120k | 10 real languages added | looked multilingual; **BUG 0 meant 0 bytes of it reached the trainer** (undiscovered until v6) |
| v5 | re-gathered w/ derived language weights | 120k | weight re-derivation | **NO-OP** — byte-identical to v4 (same bug) |
| v6 | 17GB gathered / 1.75GB trained, 19.4% multiling | 120k | BUG 0 fixed | first real multilingual data — but **BUG B**: random 10/204 shards, **zero hi/ar/ru**. Diagnostic only |
| v7 | same corpus re-sharded, 1.75GB / 27.5% multiling, **all 10 languages** | 120k | BUG B fixed (deficit round-robin per language) | **largest measured win in the project**: tok/1k −25.0%, worst/best 4.75→2.66, field rank #7/12→#2/12 |
| v8 | v7's selection at 4GB | 120k | data-volume test | **flat vs v7** (−0.46%) — volume isn't a lever on multiling either; v7 preferred (13.3G peak vs 29.3G) |
| v9 | 1.75GB, 50% FineWeb-2 web register + quality filter | 120k | register mix | Wikipedia eval: +0.61% ("regression" — **mismeasured**, see below). Web eval (built after): **−3.92% win**, biggest in ja (−11.3%) and zh (−6.6%) |
| v10 | v9's mix + gather-time CJK-pretoken bounding | 120k | Option B CJK bounding | **wash vs v9**: Wikipedia −0.63% better, web +0.68% *worse*, English flat. Does not resolve the v7-vs-v9 call |

### The three bugs that explain almost everything above
1. **BUG 0 (fixed 2026-07-16) — the shard sampler silently dropped every multilingual shard for
   three builds.** Shards were written `f{N}.txt` (no domain in the name); the domain-recovery
   regex never matched, so every shard became its own "domain" and the round-robin degenerated to
   "take shards in lexicographic filename order until the budget is hit" — which byte-filled the
   budget from code/web/wiki before ever reaching the multilingual block. Nothing failed; every
   downstream metric just quietly measured an English-only tokenizer. Proof it was real:
   `dictionary_v5_120k.json` came out byte-identical to `v4_120k.json`. **Fix:** the gather now
   writes `data_raw/_shard_domains.json` (shard→domain); `select_shards` **raises** rather than
   sample blind if a domain can't be resolved. **The lesson: a silent mis-sample is far worse than
   a crash — prefer loud failure over a clever fallback**, everywhere in this pipeline.
2. **BUG B (fixed 2026-07-16, in v7) — fixing BUG 0 balanced *domains*, not *languages*.**
   `multiling` was one domain of 204 single-language shards, so the round-robin took a random
   subset — at a 1.75GB budget, 10 shards covering only zh/ja/ko/Latin, **zero hi/ar/ru**, exactly
   the languages that regressed in v6. **Fix (three parts):** shards are now single-language
   (gather records `[domain, sub_source]` and flushes per sub-source); `select_shards` runs a
   **deficit round-robin over (domain, language) against explicit byte targets** (a queue at zero
   is always served first, so starvation is structurally impossible); shard size no longer decides
   the mix (byte targets, not shard counts). Result: ar −68.6%, ru −56.3%, hi −40.6%, aggregate
   tok/1k −25.0% — the largest win this project has measured. Covered by `test_corpus_sample.py`.
3. **BUG C — CJK trainer RAM (root cause measured, PARTIALLY fixed; the top open lever).** The
   Rust `ByteLevel` pre-tokenizer's GPT-2 regex matches `\p{L}+`, and CJK has no spaces, so a
   whole clause becomes ONE near-unique pre-token (up to 321 bytes for zh vs ~30 for English wiki).
   The trainer holds a `Vec<Symbol>` per unique word during counting, so long+unique is never
   amortized — measured symbol cost per corpus MB: zh 22.3, ja 21.2, ko 10.4, ru 9.3, es 5.4,
   en-wiki 4.3, python 1.8 (zh costs ~12x python per byte). Demand is linear in corpus bytes, not
   sublinear — halving the budget really does roughly halve the memory. **Fixed:** a stage-2
   chunk-size bound (`chunk_max_chars`) cut one dev slice's RSS 8.6G→0.7G; a preflight memory
   predictor in `train_dictionary.py` refuses a doomed run in ~10s instead of OOMing after 8
   minutes, naming the worst languages and the `--max-gb` that fits. **Still open:** v10's
   gather-time CJK-pretoken-length bounding (Option B, 321→207 bytes) left *unique pretoken count*
   — the actual RAM driver — essentially unchanged (+0.2%). A real fix needs to *reduce* unique
   CJK pretoken count (e.g. a segmentation that increases collision rate), not just cap length.
   Current mitigation is a safety net (30G cap + preflight refusal), not a structural fix.
   **Attempted 2026-07-19 (`cjk_segment.py`, real jieba/fugashi word segmentation, NOT adopted):**
   confirms the RAM diagnosis exactly — real segmentation cuts the unique-pretoken-byte RAM driver
   −93.5%/−91.2% (zh/ja), a genuine structural fix, verified lossless (`test_cjk_segment.py`, 24
   checks). But it requires the SAME segmentation at encode time (jieba/fugashi become required
   runtime deps, not just a gather-time step) or a tokenizer trained on segmented text scores +34%
   *worse* on raw text — and even done consistently, the compression cost is real and got WORSE
   at larger scale (+23% at 16k vocab/20MB → +31% at 32k vocab/100MB), trending toward the
   already-rejected full-isolation split's 35% penalty rather than away from it. Full writeup,
   hypothesis for why, and two candidate next steps: `HANDOVER.md` §-3. Not wired into the
   pipeline; this remains the top open lever, now with much better data on what a fix costs.

Two smaller, same-family bugs, both fixed: the **dead-slot bug** (§2, SuperBPE/special-token vocab
slots that were trained but structurally unreachable at encode time) and the **GHOST_RESERVE bug**
(the trainer wasn't stopping short of the reserved tail, so 337 of 500 "reserved" ids held real,
firing word embeddings — fixed via `reserved_vocab.py`, which now derives the training target
from `CFG` so it can never drift from the shipped layout again).

### v9's mismeasurement — the most transferable lesson in this project
v9 was scored *only* against a 100% Wikipedia eval while training on 50% web text, and read as a
−0.61% regression. Three conclusions were drawn from that single number: v9 is worse; the register
mix is unproven; ship v7. **Building the missing web-register ruler reversed it**: v9 beats v7 by
−3.92% tok/1k on the web ruler (contamination-controlled), a win ~6x the size of its Wikipedia
loss, concentrated in the exact languages that looked worst (ja, zh). Nothing about the build had
changed — only the instrument. **Before attributing a result to the thing you changed, ask
whether the ruler can see it.**

**`hi` is settled, and this is why it matters:** v9 completely fixed hi's data-supply shortage
(the only language to under-deliver its gather budget, at 60%) and hi did not move — 666.375 →
666.356 tok/1k. hi was never a data-supply problem, and no merge objective fixes it either (§2).
The owner's call to write it off as the field's one accepted loss is measurement-backed.

### 4a. The two-ruler system (`data_eval` = Wikipedia, `data_eval_web` = web register)
Built 2026-07-17 because v9 proved a single-register eval can silently hide a real result.
`data_eval_web/` is 1500 docs (150/lang × 10) from FineWeb-2's upstream `test` split, **not
quality-filtered** (deliberately — filtering the ruler the way `corpus_filters` filters training
data would make the ruler an artifact of our own filter, and this project's filter has already
been catastrophically wrong once). It is a separate tree, addressed via `HYDRA_EVAL_DIR`, never a
subdirectory under `data_eval/` (that would silently join every stored baseline's aggregates).
Every `quality_*.json` records an `_eval` fingerprint; `report.py` refuses cross-ruler comparisons.

**Contamination is measured, not assumed.** FineWeb-2's `test` split is not cleanly disjoint from
`train`: 1.9% of gathered web-eval docs were document-level present in the v9 training corpus
(the Wikipedia eval, measured identically as a control, was 0.0%). `purge_web_eval.py` drops any
doc present in *either* arm's corpus, then re-trims to a balanced 150/lang — the eval is
over-gathered specifically so this doesn't leave one language on a shorter count than the rest.
Because the purge could only ever *flatter* the arm that trained on FineWeb-2 (v9: 1.9% doc-level
/ 7.3% passage-level overlap vs v7's 0.3% / 1.0%), the reported win is the one re-derived on the
1420 docs with zero passage overlap: **−3.92% (clean) vs −4.09% (unpurged)** — contamination was
worth 0.17pp, small enough that the win is quotable. **Passage-level overlap is deliberately not
purged**: for a tokenizer, learning that a frequent web passage's subwords deserve merges *is* the
job, and the Wikipedia eval carries even more passage overlap (16.1%) than the web eval (10.4%) —
that is this corpus's normal, not a defect to clean up. **The purge's own log ends "re-run
verify_web_eval_disjoint.py to confirm the purge held" — that confirmation was never actually run
until 2026-07-19, two days after the purge shipped.** Run then, against the current corpus:
**PASS — 0/113 sampled docs document-level present, 3.5% passage-level overlap**
(`logs/verify_web_eval_disjoint_POSTPURGE_2026-07-19.log`; the two 2026-07-17 `verify_web_eval_*`
logs in `logs/` predate the purge and show a stale 6.1%/FAIL — don't read those as current state).
**A new corpus must be re-purged before any web number from it is trusted** — the current purge
only certifies against the corpora it has
scanned (v7's, v9's).

**v7 / v9 / v10 on all three rulers** (tok/1k, lower is better; re-verified 2026-07-18):

| build | Wikipedia (multiling) | web | English |
|---|---|---|---|
| v7  | 294.26 | 368.94 | 260.20 |
| v9  | 296.04 | **353.86** | 260.62 |
| v10 | **294.17** | 356.28 | **259.98** |

Every v10 delta is under 1%, and this pipeline computes no confidence interval on cross-build
deltas of this size (bootstrap CI exists per-metric within one build's own field comparison, not
yet for build-vs-build; see §1). Read v10 as "does not resolve the register question," not "wins."

---

## 5. How to run

```bash
cd ~/PycharmProjects/Hydra_Dictionary

# Build (one script, all guards)
./run_build.sh --tag v11 --train-gb 1.75 --dry-run     # run every guard, skip the actual train
setsid nohup ./run_build.sh --tag v11 --train-gb 1.75 >/dev/null 2>&1 &   # setsid REQUIRED, §7
tail -f logs/run_v11_orchestrator.log

# Read a build
python report.py v11_120k --vs v7_120k --field          # explicit baseline + field standing
python report.py v11_120k --scorecard --field           # honest-standing scorecard w/ verdicts
python report.py v11_120k --scorecard --eval web --field
python report.py --list                                  # what's on disk

# View-only localhost dashboard (hero tiles, live build state, field standing, build-history
# trend, tokenizer playground) — never launches a build itself
.venv/bin/python dashboard.py            # http://127.0.0.1:8765
```

`run_build.sh` = 6 guards → train → bench multilingual (the gain) → bench English (the cost) →
validate → assert the build isn't byte-identical to a parent. Every guard exists because its
absence already cost a build: (1) no concurrent memory-heavy job, (2) gather completed, (3) eval
fingerprint identical to baseline (v5 was a no-op nobody caught for three builds), (4) every
language present in the selection (BUG B), (5) predicted trainer memory vs the cap (BUG C — refuses
in ~10s instead of OOMing after 8 minutes), (6) build differs from every earlier build.

**Budget vs. memory** (measured, §4 BUG C; recalibrated 2026-07-19, see §8):

| budget | measured peak | fit | notes |
|--------|--------------|-----|-------|
| 1.75GB (v7) | 13.3G | — | original calibration point |
| 4.0GB  (v8) | 29.3G | — | second calibration point, 0.7G under the then-30G cap |
| **4.5GB** (ramtest) | **~34G** | 33.6G preflight | **new**, validated 36G cap with ~2G headroom |
| 5.0GB  | extrap. ~37G | — | would OOM under a 36G cap; borderline under 40G |
| 6.0GB  | OOM at 30G cap | 43.5G predicted | confirmed kill, do not attempt without raising the cap |

**Empirical ceiling on this system (45G total, 36G available):** ~4.5GB training budget,
~34G peak RSS. The memory predictor (`corpus_sample.estimate_trainer_peak_gb`) estimates
the peak before launch via `run_build.sh` guard 5; the authoritative peak source is
`journalctl --user | grep "memory peak"`. Run one memory-heavy job at a time — two concurrent
trains still take the box down at the 4GB+ budget.

Gather separately (~30 min): `HYDRA_BUDGET_SCALE=4 HYDRA_MULTILING=1 ./.venv/bin/python -u
gather_corpus_big.py`. Needs `HF_TOKEN` (in `~/.bashrc`; `the-stack-dedup` is gated).

SuperBPE production sweep (§2's top open experiment):
```bash
HYDRA_SUPER_LANGS=en HYDRA_SUPER_EVAL=holdout HYDRA_PARITY_MB=100 HYDRA_PARITY_VOCAB=50000 \
  .venv/bin/python -u exp_parity.py --superbpe        # ~15-20 min, ~6-7G peak at vocab 50k/100MB
```

---

## 6. Files

**Core pipeline** — `dictionary_config.py` (vocab/specials/GHOST_RESERVE, single source of truth
for the vocab layout) · `corpus_langs.py` (import `WIKI_LANGS`/`WIKI_LANG_WEIGHTS`/`CODE_LANGS`
from HERE, never from the gather script) · `gather_corpus_big.py` (the gather; NFC-normalizes,
weights the multiling budget, writes the eval-count manifest — **never `import` this directly**,
see §7) · `structural_preprocess.py` (inject/strip) · `dictionary_variants.py` (designs +
evaluator) · `train_dictionary.py` (final train + reserve + HF export + the BUG C memory
preflight) · `reserved_vocab.py` (reserved tail, derives its target from `CFG` so it can't drift)
· `benchmark_rigorous.py` (the real benchmark: 12 tokenizers, per-language parity,
`integrity_ctx`, bootstrap CIs; eval root = `HYDRA_EVAL_DIR`) · `validate_dictionary.py`
(lossless/UNK/byte/glitch gates) · `run_build.sh` (the build pipeline) · `report.py` (the report,
including `--scorecard`) · `dashboard.py` (view-only localhost UI, §5).

**Web-register ruler (§4a) — CONFIRMED MISSING FROM DISK, 2026-07-20.** `build_web_eval.py`,
`purge_web_eval.py`, `verify_web_eval_disjoint.py`, `exp_web_contamination_control.py` are all
referenced throughout this README and `HANDOVER.md` as if live, but **none of the four exist on
disk** (checked directly, not inferred) — only stale `.pyc` bytecode for them survives in
`__pycache__` (itself deleted 2026-07-20 as a cleanup pass; the `.pyc` filenames were recorded
first, see git history / HANDOVER.md). `data_eval_web/` (the web ruler's data) still exists and
is presumably still valid, but the tooling that built/purges/verifies it is gone — treat any
future claim about the web ruler's contamination status as unverifiable until these are
reconstructed or replaced.

**Corpus mechanics** — `corpus_sample.py` (shard selection AND the trainer-memory predictor —
read its docstring before touching shard naming or the mix) · `test_corpus_sample.py` (the one
unit-tested module here; this selector has silently lied three times).
`reconstruct_shard_manifest.py` and `derive_weights_v5.py` — **also confirmed missing from disk**,
same status as the web-eval tools above. `reconstruct_shard_manifest.py` specifically means: if
`data_raw/_shard_domains.json` (which `select_shards` refuses to run without) is ever lost, there
is currently no surviving tool to rebuild it without a full re-gather.

**Algorithm core** — `bpe_core.py` (custom BPE trainer, verified to reproduce the Rust trainer
exactly — 2734/2734 merges in order; `train_bpe_parity`, §2's parity win; `train_superbpe`, §2's
SuperBPE curriculum. `python bpe_core.py` runs the self-test suite, hermetic, no `data_raw` reads.
~14x slower than Rust, but tokenizer training is one-time, so this is a real research tool, not
just a prototype).

**Merge-policy research (built, measured, refuted — §2) — ALL CONFIRMED MISSING FROM DISK,
2026-07-20**: `entropy_boundaries.py`, `exp_merge_policy.py`, `exp_rust_native.py`,
`exp_structural.py`, `exp_entropy_audit.py`, `exp_digits.py`, `exp_design.py` — none exist on
disk (only stale `.pyc` remnants did, now also cleaned up). `exp_parity.py` (SuperBPE sweep) is
the one survivor of this group and still works. The research conclusions these modules produced
are still real and cited throughout §2 — the *tooling* to re-run or extend that research is what's
gone, not the findings. This is a materially bigger loss than the "4 research modules" figure
tracked elsewhere (memory, older HANDOVER entries): **13 modules total are confirmed missing**
across the web-eval, corpus-mechanics, and merge-policy-research groups above — re-counted
2026-07-20, correcting the earlier "4" figure.

**Integration** — `model_init_hooks.py` (embedding init; assumes the §3 vocab layout) ·
`dictionary_wrapper.py`.

**`_superseded/`** — also confirmed missing from disk (2026-07-20); previously described here as
"26 archived files," now gone along with the rest. If it's needed again, it was never more than a
provenance archive of pre-2026-07-16 pipeline generations — its loss doesn't affect the current
build.

**Env** — project-local `./.venv`, Python 3.14.4, `tokenizers` 0.22.2 (compiled wheel only, no
Rust source on disk — measure its behaviour through the API), `transformers` 5.14.0. **A git repo
now exists** (initialized 2026-07-20, first commit covers the current v11 state — previously this
project had a `.gitignore` staged but zero actual commits, meaning the "not a git repo" note that
used to live here was really "a git repo that was never actually used," which is functionally the
same gap). Corpus backups: `_backup_v2/v3/v4/v6/v7corpus/`, `_backup_codeweighted/` (v7's is not
reproducible — its gather code no longer exists; do not delete).

---

## 7. GOTCHAS (each of these cost real time — read before debugging)

- **Never `import gather_corpus_big`** to get a constant — it used to execute the entire gather at
  module level, silently overwriting `data_raw`/`data_eval` (cost a 69-shard corpus once). Now
  guarded by `main()`/`__main__`; import language lists from side-effect-free `corpus_langs.py`.
- **`chmod +x` the `run_*.sh` scripts.** A non-executable script backgrounded with
  `setsid nohup ... &` dies instantly on permission-denied and leaves **no log at all** —
  indistinguishable from "never launched."
- **Background jobs need `setsid`**, not just `nohup ... &` (a plain backgrounded job is reaped
  with the tool call's process group). Verify with `ps -o pid,pgid` — PGID should equal PID.
- **`python -u`** for any long-running background job, or the log stays empty until it exits.
- **Never `pkill -f <pattern>`** when the pattern appears in your own command line — it self-kills
  (exit 144). Use `pgrep -f "exp[_]merge"` (bracket trick).
- **The bracket trick alone isn't enough for "is a job running?" checks** — `pgrep -f` also
  matches any process whose command line merely *quotes* the pattern (e.g. a shell whose `-c`
  string contains it). Ask what a process **is**: iterate hits and check `/proc/<pid>/comm` for
  `python*`, don't trust the matched command line (see `heavy_running()` in `run_build.sh`).
- **`md5sum` output contains the path.** `find dir | xargs md5sum | md5sum` fingerprints directory
  names along with content, so comparing two differently-named eval trees always "differs" even
  when the content is identical. Strip the prefix and hash only the per-file hashes (`evfp()` in
  `run_build.sh`).
- **`data_eval/<domain>/` subdirectory layout is load-bearing.** Flat files there are silently
  ignored → `0/0 roundtrip`, `0.0 tok/1k`, no error.
- **NFC belongs on the data, never as a tokenizer normalizer** — a `normalizer` on the `Tokenizer`
  makes `decode(encode(x)) = NFC(x) != x` and turns the lossless-roundtrip gate red. Normalize the
  corpus text at gather time instead.
- **Per-language parity reads `data_eval/multiling/_lang_eval_counts.json`.** Without this
  gather-written manifest, the benchmark falls back to assuming uniform per-language counts, and
  one short language stream silently mislabels every language after it in the table.
- **The benchmark is script-aware, and it has to be.** `whole-word%`/`subtok/word`/`fertility`
  divide by whitespace-delimited "word" counts, which is meaningless for Han/Kana/Thai/Hangul (a
  whole clause is one letter-run). Those metrics are computed over space-delimited scripts only,
  and the exclusion is printed. `tok/1k` divides by characters and is the honest, script-agnostic,
  cross-language comparison — it is what the per-language parity table is built on.
- **`content_len()` excludes `<|indent|>`/`<|dedent|>` for Hydra but counts every token for
  rivals** — a small (~1.6%) discount. Doesn't flatter the rank either way; `tok1k_total` (all
  tokens counted) is the fairer number to quote if in doubt.
- **CJK RAM: never trust a sampled RSS mid-run — the spike is late.** One run sat at a reassuring
  3.6G six minutes in and peaked at 29.3G at minute eight; another looked fine at four minutes and
  died from an OOM at 15G shortly after. Authority is `journalctl --user | grep "memory peak"`
  (it counts swap; a sampled RSS reading does not catch the swap-backed tail).
- **If a build's vocab ever changes, update `CFG.VOCAB_SIZE` and nothing else** —
  `reserved_vocab.py` and `model_init_hooks.py` both derive the reserve/ghost boundary from `CFG`,
  so a single edit keeps the whole layout consistent (this used to require hand-editing three
  places and silently desynced once — the GHOST_RESERVE bug, §4).
- **Custom BPE work must match the Rust trainer's tie-break**: equal count → smaller token-ID pair
  wins. Tie-breaking on symbol strings instead gives only 54.6% merge-order agreement despite
  99.5% merge-*set* overlap.

---

## 8. Where the detail lives

- **`HANDOVER.md`** — the most recent session-by-session handover; read this for "what changed
  since this README was last touched" and for any in-flight experiment this README references but
  doesn't yet have a result for.
- **`HYDRA_WORDQUALITY_STATUS.md`** — the deep historical experimental record through v4 (Rényi
  decomposition, the early bug hunts, module-by-module verdicts). Superseded by this README and
  `HANDOVER.md` wherever they disagree.
- **`VALIDATION_REPORT.md`** — the most recent `validate_dictionary.py` run, human-readable.
- `dictionary_out/quality_*.json` — every benchmark result, including field standings and (as of
  2026-07-18) bootstrap CIs and `integrity_ctx`.
- `logs/` — every build's orchestrator/train/validate logs.

---

## 9. How to rebuild if code is lost again

This already happened, more than once, to this exact project: builds v2–v10's artifacts and
logs are gone, and **13 modules are confirmed missing from disk** (§6) — web-eval tooling,
corpus-mechanics helpers, and nearly the entire merge-policy-research group, discovered via
`__pycache__` bytecode remnants for `.py` files that no longer exist. None of this was
reconstructed; it was disclosed and worked around (`v11` doesn't depend on the missing modules).

**Prevention (do this, don't just read it):**
- **Commit to git.** A real git repo now exists at this project's root (initialized 2026-07-20,
  first commit covers the current, fully-verified `v11` state) — it did not meaningfully exist
  before (a repo was `git init`'d and files were staged at some point, but **zero commits had
  ever actually landed**, which is functionally the same as no history at all). Commit after
  every build that changes `quality_*.json`'s verdict, not just at the end of a session.
- `.gitignore` already correctly excludes `data_raw/`, `data_eval/`, `data_eval_web/` (large,
  regenerable — reproduce via §5's gather commands) and backup/superseded snapshot dirs, while
  deliberately **tracking `dictionary_out/`** — the actual trained artifacts and their
  `quality_*.json` scores are the provable evidence this project's claims rest on; don't let a
  future `.gitignore` edit accidentally exclude them.
- If a module goes missing, the forensic trick that worked here: `__pycache__/*.pyc` filenames
  survive even after their `.py` source is deleted (Python doesn't clean up orphaned bytecode).
  `ls __pycache__/ | sed 's/\.cpython-.*\.pyc$//'` against what actually exists as `.py` on disk
  is a fast way to discover exactly what's missing, before it's needed under pressure.

**If it happens again — recovery order:**
1. **Search before rewriting.** `git log`/`git show` (now that real history exists), this
   machine's stray transcript-shaped files, `~/.claude/history.jsonl`, `~/.claude/sessions/`.
   A surviving fragment is worth more than a clean rewrite of the same bug.
2. **Check whether the missing piece is actually load-bearing for the current build first.**
   Every one of the 13 modules found missing 2026-07-20 turned out to be either (a) superseded
   research whose *conclusions* survive in §2/`HYDRA_WORDQUALITY_STATUS.md` even though the code
   that produced them doesn't, or (b) tooling for a ruler (`data_eval_web/`) that the current
   `v11` build doesn't depend on to run. Don't spend a session reconstructing something the
   active pipeline doesn't actually need — `run_build.sh --dry-run` (§5) tells you fast whether
   the core path is intact.
3. **`HANDOVER.md`** is this project's disclosure log — read it for the most recent
   session-by-session account of what changed, including any reconciliation between what a doc
   claims and what's actually on disk (it already has one real precedent: a prior HANDOVER
   falsely claimed "bootstrap CI/`integrity_ctx` verified" when no artifact ever had those keys;
   that entry now shows the correction inline with a strikethrough rather than being silently
   rewritten — follow that convention, don't erase a wrong claim, correct it visibly).
4. **Validate before trusting anything reconstructed**: `./run_build.sh --tag <tag> --dry-run`
   first (every guard, no real train), then `python bpe_core.py`'s self-test suite if
   `bpe_core.py` itself was touched, then a real (small `--train-gb`) build before trusting any
   `quality_*.json` number it produces. A reconstruction that imports cleanly is not the same as
   a reconstruction that's correct — this project's own BUG C (memory predictor) and the GHOST_
   RESERVE bug (§7) both would have imported and run without any error while being silently wrong.
5. **Write the correction down where the next reader will actually see it** — a `CORRECTED
   <date>` note at the point of the original wrong claim (this README's own §"Cold start"
   paragraph is the template: it doesn't delete the superseded 12-tokenizer standing, it marks
   it superseded and explains why), not a separate changelog nobody will cross-reference.
