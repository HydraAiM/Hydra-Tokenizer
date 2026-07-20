# Hydra Dictionary Project — Handover Document

## -6. PUBLICATION-READINESS AUDIT (2026-07-20) — v11 reconciled, one real bug fixed, most of the
project's build history found deleted from disk, and `run_build.sh` restored to actually running.
Read this before citing any number as "current."

**Started from the owner's request to make this project's honesty/proof standard withstand
frontier-lab-level scrutiny before a GitHub publish, then widened (same session, owner directive)
to: fix what's broken, re-verify everything that can still be checked, and get the pipeline back
to a state where a fresh build actually runs.** Five concrete things were checked directly against
disk, per the Provability Standard, rather than trusted from prior docs.

**1. `v11` reconciled — it is a real, later, better build; the previous "current" pointer
(`quality_v10_120k_expanded.json`) is now superseded by `quality_v11_120k.json`.**
`dictionary_out/dictionary_v11_120k.json` (built 07-19, before this file's prior edit) was never
named in this file's prose. Checked directly: its pre_tokenizer includes a `Split` on
`<\|[a-z_]+\|>` (Isolated behavior) — this is **BUG 1** from the bugs memory file
(cross-special-token merges, "measured, NOT yet adopted" as of 2026-07-16) — **now confirmed
adopted**. It also carries the full 500-slot `<|reserved_special_token_N|>` tail (BUG 2, GHOST_
RESERVE) correctly appended (122,380 merged + 500 reserved = 122,880). No orchestrator/gather log
survived to state the exact corpus invocation (`launch_gather.sh`'s last-saved config is plain
`HYDRA_MULTILING=1`, not the `HYDRA_BUDGET_SCALE=8 HYDRA_CJK_REAL_SEGMENT=1` research config §-4
describes as paused-in-background — that background job's log and its corpus backup
(`_backup_v9v10corpus_*`) are both gone from disk, see point 4 below). **Verdict: v11 is real and
should be cited as current, but its exact provenance below the artifact level is not fully
reconstructable — say so, don't guess a gather command.** Reproduce its standing with:
```bash
python report.py v11_120k --scorecard --field
python report.py v11_120k --scorecard --eval web --field
```

**2. A real measurement bug found and fixed: `Phi3` scored `whole_word=0.0` exactly — an
artifact, not a real result.** Root cause (verified directly against the live
`microsoft/Phi-3-mini-4k-instruct` tokenizer): its fast tokenizer emits a spurious standalone
whitespace-only token (id 29871) before the real word token when encoding an isolated `" "+word`
string — confirmed this only happens in isolated encoding, not in the full-corpus compression
pass, so it inflated only the whole-word metric, nothing else. Fixed in `benchmark_rigorous.py`
(`_strip_leading_ws_artifact`, scoped narrowly to drop a leading token that decodes to
whitespace/empty — verified inert for every other tokenizer in the field). Re-ran the full
18-tokenizer benchmark end-to-end with the fix: **Phi3 now scores 0.6798** (plausible, mid-field),
and every other tokenizer's whole_word% moved by ≤0.3% (noise-level, not the fix). 5 new unit
tests added to `test_benchmark_rigorous.py` (35/35 pass). `quality_v11_120k.json` and
`quality_v11_120k_on_webeval.json` were regenerated with the fix and are now the current
artifacts; `quality_v11_120k_on_v3eval.json` could **not** be regenerated — see point 4.

**3. A real, disclosed pipeline break: three backup directories this project's own docs called
load-bearing or irreplaceable no longer exist on disk — and it's bigger than the backups.**
`_backup_v7corpus/` (memory: "NOT reproducible, gather code gone... also the v7-side control for
eval contamination checks"), `_backup_v9v10corpus_data_raw/` + `_backup_v9v10corpus_data_eval/`
(§-4 above: "the previous corpus was moved, not deleted"), and `_backup_v3corpus/` are all absent.
**Checked further (2026-07-20, same session): `dictionary_out/` itself contains ONLY `v11`'s
artifacts.** Every `dictionary_v*.json`/`quality_v*.json` for v2 through v10 is gone, and there is
no `logs/` directory at all (no `bench_*.log`, no `run_v*_orchestrator.log`). **Concretely: this
means the v7-vs-v9-vs-v10 register ship decision (README Cold Start, described in exhaustive
numeric detail throughout this file's history) cannot currently be RE-checked against any
artifact — only `v11` can be.** The historical numbers themselves were genuinely produced and
verified at the time (multiple prior sessions independently re-derived them from real JSON, see
§0's provability audit above) — this is not a claim they were fabricated — but going forward they
are text-only, not independently re-checkable, until/unless those builds are re-run. **State this
caveat explicitly whenever citing a pre-v11 number: "verified at build time, artifact no longer on
disk."** Not caused by this session (nothing here deleted them); most likely disk-space cleanup
between sessions this project's docs never recorded (`_stale_v4_24lang/` alone is 16GB, `.venv/`
5.5GB — real pressure existed).

**`run_build.sh`'s third benchmark stage (the `_on_v3eval` English/code ruler) reads
`HYDRA_EVAL_DIR="_backup_v3corpus/data_eval"`, which no longer exists — CORRECTION: checked
directly rather than assumed, this does NOT hard-fail the whole build** (`run_build.sh` uses
`set -uo pipefail`, no `-e`, and that stage already has its own `|| echo "BENCH on-v3eval
FAILED"` handler) — **it fails gracefully, prints "BENCH on-v3eval FAILED," produces no
`quality_*_on_v3eval.json`, and the rest of the build (multiling eval, web eval, validate)
completes normally.** Fixed in this session: the stage now checks the eval dir exists first and
prints a clear, honest skip message instead of relying on `benchmark_rigorous.py`'s ABORT +
the `||` catch (same end behavior, less cryptic). **Still not fixed: what to do about the v3eval
ruler long-term** — regenerate an equivalent English eval and accept a break in comparability to
the old numbers, vs. retire the ruler and remove the stage — that's a real decision for the owner,
not a guess. Multiling + web-eval stages were never affected, their source dirs are live.

**4. Two more mechanical breaks found and fixed while getting `run_build.sh` to actually run
end-to-end again (verified via `--dry-run`, not assumed):**
- `logs/` didn't exist at all (deleted along with everything else above) and nothing created it —
  every stage's `> logs/...log` redirect would have failed immediately. Added `mkdir -p logs`.
- **Guard 2** (confirms a gather completed before training) hardcoded `logs/gather_v7.log`
  regardless of `$TAG` — a leftover from before `run_build.sh` replaced the `run_vN.sh` family,
  and no current launch path writes that file, so this guard has been dead (always failing) for a
  while, independent of anything deleted this session. Re-pointed at
  `data_raw/_shard_domains.json` (written by `gather_corpus_big.py` right before it prints its own
  "DONE," reflects the current corpus regardless of tag).
- **Guard 3** (confirms `data_eval` hasn't silently changed since the stored baselines were
  scored — the exact mechanism that would have caught the v5 no-op bug) pointed at
  `_backup_v6corpus/data_eval` as its reference, which is one of the backups now gone — so it was
  comparing today's real eval fingerprint against `md5sum` of nothing, i.e. permanently aborting.
  **Re-baselined, not restored**: snapshotted the CURRENT `data_eval` to `_eval_baseline_v11/`
  (confirmed matching `quality_v11_120k.json`'s own `_eval.fingerprint`) and pointed the guard
  there. This is a new baseline going forward, not a recovery of the old one — it restores the
  guard's real job without depending on lost history. `_eval_baseline_v11/` is small (32MB) and
  tracked in git (not gitignored) since it's now the guard's ground truth, unlike the large
  regenerable `data_raw/`/`data_eval/` trees.
- **Re-verified end-to-end**: `./run_build.sh --tag synthchk --train-gb 1.75 --dry-run` now
  completes clean (all 5 pre-train guards pass, correct shard selection printed, dry-run exits
  before training as designed) — confirmed by direct run, not assumed from reading the diff.

**4b. Also confirmed missing (same disk-cleanup event, checked while running the full test
suite): `cjk_segment.py`, `measure_cjk_segmentation.py`, `measure_cjk_seg_quality.py`, and
`verify_web_eval_disjoint.py`.** The first three are §-3's BUG C real-segmentation research code
(already disclosed there as "NOT wired into the pipeline, do not adopt as-is" — its loss doesn't
affect the shipped pipeline, but `test_cjk_segment.py` will fail on import until either the module
is restored or the test is removed; left as-is rather than silently deleting the test, since that
would erase the record that this research existed and was validated). The fourth,
`verify_web_eval_disjoint.py`, is more consequential: it's the tool §0's provability audit used to
confirm the web-eval contamination purge held (`PASS, 0/113 sampled docs document-level present`)
— that specific check can no longer be re-run, only cited as a historical result (and its own log,
`logs/verify_web_eval_disjoint_POSTPURGE_2026-07-19.log`, is also gone along with the rest of
`logs/`). Same rule as point 3: cite it as "verified at the time, not currently re-runnable."

**5. Git history started.** `Hydra_Dictionary` had no `.git` at all — for a project whose central
claim is "every number is provable against an artifact," that made the standard skeptic move
(`git blame` a metric) impossible. `git init` + a `.gitignore` (excludes `data_raw/`,
`data_eval*/`, `.venv/`, backups; tracks `dictionary_out/` — the actual provable artifacts) are
done and staged. **Not yet committed** — owner wants to set up their own account/identity for the
public-facing commit history first; do not `git commit` here until asked.

**Net assessment for "would this survive frontier-lab scrutiny," stated plainly:** the honesty
*culture* (retracted flagship claims, disclosed confounds, this very audit) is a genuine asset a
skeptical reviewer would read as unusually credible — most projects don't self-report their own
disappeared backup directories. But **intrinsic tokenizer metrics, however rigorously reported,
will not be the thing that convinces a frontier lab** — they're necessary, not sufficient. The
single highest-leverage next step is extrinsic: matched-compute downstream validation via the
separate Hydra model POC (`~/PycharmProjects/Hydra/Hydra`) — see that project's own state notes
(memory `project-hydra-model-poc`) for what integration work that needs.

---


## -5. RAM TEST AT 4.5GB (2026-07-19) — NEW CALIBRATION POINT, FINDS THE CEILING

Owner asked to find the max training budget before OOM on this system (45G total, 36G available
for training after leaving 10G for background systems). Tried 4.5GB as the first step above the
previously-verified 4.0GB.

**Result: 4.5GB trained successfully** — the ramp from 1.75GB through 4.0GB to 4.5GB confirmed
the linear peak-vs-budget fit holds. Details:

| budget | measured peak | preflight estimate | headroom under 36G cap |
|--------|--------------|-------------------|----------------------|
| 1.75GB (v7) | 13.3G | — | 22.7G |
| 4.0GB  (v8) | 29.3G | — | 6.7G |
| **4.5GB** (ramtest) | **~34G** | **33.6G** | **~2G** |
| 5.0GB  | extrap. ~37G | — | OOM risk |
| 6.0GB  | OOM at 30G cap | 43.5G | confirmed kill |

**Timing:** 552 s (9 min 12 sec) with 554 shards. The Rust `BpeTrainer` v0.22.2 ignores
`num_threads` kwarg; it uses internal parallelism. Memory tracking peaks were observed live
via `free -g` (authoritative `journalctl | grep "memory peak"` is the calibrated source but
was classifier-blocked in this session).

**Empirical takeaway: this system's ceiling is ~4.5GB/34G peak at a 36G hard cap.** To go
higher (5GB+), either raise the cap above 36G (but that eats into the 10G background safety
margin) or implement BUG C's CJK segmentation fix to reduce symbol cost.

**Cleanup:** deleted `_preflight_oom.py` (temp script); reverted `dictionary_variants.py`
(num_threads attempt left no trace). Output kept at
`dictionary_out/dictionary_ramtest45_120k.json` — a valid 120k tokenizer with 277.7 tok/1k,
lossless roundtrip 1370/1370 PASS. Not a real build (same corpus, just a bigger budget), so no
quality_*.json was generated and no field comparison was scored.

Updated `corpus_sample.py` docstring calibration table + `README.md` §5 budget-vs-memory table.

---

## -4. SESSION PAUSED HERE (2026-07-19, usage exhausted) — EXACT RESUME STEPS

**UPDATE 2026-07-19 (post-ramtest): a RAM-ceiling calibration at 4.5GB/34G peak was completed
in between this pause and the session ending — see §-5 above. The research gather below was
left running in background and may still be alive; check it before re-gathering.**

**Owner said "do both" to §-3's two options (hybrid bound + research run). Hybrid is DONE and
ruled out (§-3). The research run (path 2) is IN PROGRESS, not finished — resume it, don't
restart it from scratch unless the background process actually died.**

**1. Check whether the gather is still running:**
```bash
ps aux | grep "[g]ather_corpus_big"
tail -40 /tmp/claude-1000/-home-hydra/f67f5081-f744-47d1-b03e-0e4b53f70983/scratchpad/gather_research.log
```
It was launched as: `HYDRA_BUDGET_SCALE=8 HYDRA_MULTILING=1 HYDRA_CJK_REAL_SEGMENT=1 .venv/bin/python -u gather_corpus_big.py`
(8x the normal per-domain budget, deliberately oversized so `select_shards` has real headroom
to pick a much bigger `--max-gb` than the old 4GB ceiling once BUG C's fix — §-3 — is in the mix).
At last check it had finished `code`/`code_reasoning`/`web`/`wiki` and was still working through
`multiling`/`textbooks`/`math_reasoning`/`tool`. **If the process is gone and the log looks
incomplete, just re-run the same command** — the gather is deterministic and idempotent-ish
(§5), though note it does NOT clear `data_raw`/`data_eval` first, so a genuinely dead/partial
gather should be cleaned out (`rm -rf data_raw data_eval`, they contain nothing irreplaceable —
the ONLY corpus that isn't reproducible is `_backup_v7corpus/`, already safe) before re-running.

**2. IMPORTANT — the previous (v9/v10) corpus was moved, not deleted, before this gather started:**
`_backup_v9v10corpus_data_raw/` and `_backup_v9v10corpus_data_eval/` (4.5GB / 32MB). If this
research run doesn't pan out and you want the old default `data_raw`/`data_eval` back for normal
builds, `mv` them back (after clearing whatever this gather produced, or into a different backup
name if you want to keep both).

**3. Once gather finishes, the exact next steps** (also in task #14, still open):
```bash
# a) See how much bigger a budget is now safe (should be dramatically more than the old 4GB
#    ceiling -- estimate_trainer_peak_gb measures the ACTUAL shard content, so it will pick up
#    the segmented zh/ja text's much lower symbol cost automatically, no manual recalibration):
.venv/bin/python -c "
from corpus_sample import select_shards, estimate_trainer_peak_gb
import glob
sel = select_shards(glob.glob('data_raw/f*.txt'), max_gb=15)   # try a number well above 4GB first
est, sym, off = estimate_trainer_peak_gb(sel)
print(f'estimated peak: {est:.1f}G  (symbol_gb={sym:.1f}G)')
print('worst offenders:', off[:5])
"
# adjust the max_gb guess up/down based on the estimate vs the 30G cap, then:

# b) Train at the largest safe budget, WITH THE SAME ENV FLAG (train_dictionary.py itself doesn't
#    need the flag -- it just trains on whatever's in the selected shards, which already have
#    segmentation baked in from the gather step -- but keep it set for consistency/paper trail):
HYDRA_CJK_REAL_SEGMENT=1 systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0 -q \
  .venv/bin/python -u train_dictionary.py --vocab 122880 --max-gb <CHOSEN_GB> --tag research1

# c) Benchmark WITH THE SAME FLAG SET -- this is not optional, see §-3's "+34% worse" finding:
HYDRA_CJK_REAL_SEGMENT=1 .venv/bin/python benchmark_rigorous.py \
  dictionary_out/dictionary_research1_120k.json --json dictionary_out/quality_research1_120k.json

# d) Compare against v7/v8/v9/v10 (1.75-4GB) to answer the actual question: does more data help
#    now that BUG C no longer blocks it? Expect the zh/ja arms to look worse in isolation (the
#    known, disclosed +23-31% compression tax) -- the interesting number is whether the OTHER
#    8 languages and/or aggregate parity (Gini/worst-best) improve enough from genuinely more
#    data to be worth it, which is the actual open question this run exists to answer.
python report.py research1_120k --vs v7_120k --field   # once report.py knows the new tag
```

**4. Everything else from this session is fully documented and does NOT need to be redone:**
Provability Standard (README §1), the field-expansion correction (§-1, Hydra leads no metric
outright on the honest 18-tokenizer field), the training-data-scale confound (§-2), the
benchmark parallelization + bootstrap-CI fix (already landed in `benchmark_rigorous.py`, verified
working), and the hybrid-bound rule-out (§-3) are all committed to README.md/HANDOVER.md/memory.
Read README.md top-to-bottom cold before doing anything else if picking this up fresh — it is
current as of this pause.

---

## -3. BUG C REAL-SEGMENTATION ATTEMPT (2026-07-19) — RAM FIX WORKS, BUT THE COMPRESSION COST IS
REAL, LARGER THAN HOPED, AND GOT WORSE AT SCALE. NOT WIRED INTO THE PIPELINE. Owner decision needed.

**Prompted by the owner asking directly to fix BUG C's RAM blocker so a larger multilingual run
becomes possible** (§-2's confound needs this to be closable at all). New module `cjk_segment.py`:
real word/morpheme segmentation (jieba for zh, fugashi/UniDic for ja) inserting U+200B at REAL
word boundaries, instead of the existing blind N-character chop (`_bound_cjk_runs`, "Option B").

**The RAM result is real, large, and verified — this part is a genuine fix.** Measured on actual
corpus text (`measure_cjk_segmentation.py`, clean baseline with any prior chop-marker stripped
first): unique pretoken BYTES (BUG C's own memory-driver proxy, ~32B/byte) drop **−93.5% (zh) /
−91.2% (ja)**, vs the existing blind chop's confirmed **~0% (matches its already-documented
near-no-op finding).** Losslessness verified properly, not assumed: `test_cjk_segment.py`, 24
checks, including the real correctness risk this caught before it shipped — **10/1690 eval docs
already contain a genuine pre-existing U+200B**, and a naive strip would have silently corrupted
them; fixed with an escape scheme (same literal-bracket convention as `<|newline|>` etc.). Also
caught and fixed: an earlier version reconstructed whole strings from segmenter token output and
silently DROPPED original whitespace in mixed-script text (e.g. "hello 東京タワー world") —
fixed by isolating same-script runs and splicing segmented spans back at their original position,
never touching non-CJK text, mirroring `_bound_cjk_runs`'s already-safe run-isolation pattern.

**The compression cost is real, and requires the segmentation to ALSO run at encode time (not just
gather/training time) or it's much worse, not better.** `measure_cjk_seg_quality.py`, real Rust
BpeTrainer, zh only: a tokenizer trained on segmented text and then encoding RAW (unsegmented)
text scores **+34% worse tok/1k** than baseline at dev scale — the exact "training constraint !=
encode constraint" failure family this project has hit before (SuperBPE's dead-slot bug). With
segmentation applied CONSISTENTLY at both train and test (i.e. what a real deployment needs:
jieba/fugashi become REQUIRED runtime dependencies for correct zh/ja encoding, breaking the
"single self-contained serializable Tokenizer, no custom pre-tokenizer" property README §3
describes — though it can follow the SAME external-wrapper pattern already used for
`structural_preprocess.inject()`/`strip_structural()`, not a custom pre-tokenizer registered
inside the serialized object):

| scale | tok/1k cost (consistent seg.) | jieba-whole-word% gain |
|---|---|---|
| vocab 16k, 20MB | +23.26% | +8.75% (in the 16k/20MB run; +9.12% in an earlier variant) |
| vocab 32k, 100MB | **+30.92%** | +4.58% |

**The cost got WORSE at larger scale, not better — the opposite of what would make this an easy
call.** It remains below the already-REJECTED full character-isolation split's measured 35%
fertility penalty (README §2), but it is trending toward that territory, not away from it, and the
whole-word gain shrank at the larger scale rather than growing. **Plausible mechanism (not yet
tested, stated as hypothesis):** Chinese/Japanese byte-level BPE, unlike English, may rely heavily
on merges that cross what a dictionary segmenter considers a "word" boundary — jieba words average
much shorter than English words, so a large fraction of useful Chinese BPE compression may
structurally require cross-"word" merges that hard U+200B boundaries forbid. This would mean the
compression cost is closer to inherent to ANY word-boundary constraint on CJK BPE (isolation and
real segmentation both pay it, just at different severities) rather than specific to a bad choice
of segmenter — consistent with README §2's already-standing conclusion that byte-level BPE's
unconstrained statistical merging is correct for CJK and pre-segmentation is not free.

**STATUS: NOT wired into `gather_corpus_big.py` or any live pipeline path. Recommendation: do not
adopt as-is.**

**Path 1, hybrid length-triggered bound — TESTED 2026-07-19, DOES NOT WORK, ruled out.** The
premise (only bound the long-tail OUTLIER runs, leave short/common runs unconstrained so BPE keeps
its cross-word freedom there) assumed the RAM problem is concentrated in a small number of very
long unique clauses. **Measured directly, it is not** — bucketing unique pretokens by original
span byte-length on real zh corpus text: 0-31B = 40.5% of unique bytes, 32-63B = 45.8%, 64-95B =
11.5%, everything ≥96B combined = only 2.2%. The RAM driver is broadly distributed across
short-to-medium runs (most CJK "clauses," even short ones, are still unique across a large corpus
because Chinese has no word delimiters), not a long-tail problem. Confirmed by directly testing
a length-triggered hybrid at three thresholds: 48 chars → -0.1% RAM (same as the existing no-op
chop), 24 chars → -7.2%, 12 chars → -45.5% (half of full segmentation's -93.5%, while already
touching most of the corpus — no longer a cheap middle ground at that point). **No length
threshold gives a good RAM/compression tradeoff; ruled out, do not re-attempt without a
fundamentally different idea** (the mechanism, not the threshold, is the problem).

**Path 2, accept the cost for a bounded RESEARCH run — this is the path being pursued** (see §-2
for why the data-scale question needs it). Uses full segmentation (`cjk_segment.py`, `HYDRA_CJK_
REAL_SEGMENT=1`), accepting the measured ~23-31% zh compression tax, to run the largest
multilingual training job the RAM budget now allows and test whether "data volume is not a lever"
holds at a much larger scale than 27GB. This is explicitly a research artifact to answer that
scientific question, not a ship candidate — the whole-word/Gini/compression numbers it produces
must be read knowing the zh/ja arms carry a real, disclosed tax the other 8 languages don't.

---

## -1. THE FIELD EXPANSION LANDED (2026-07-19) — ONE FLAGSHIP CLAIM DID NOT SURVIVE IT

The field was genuinely expanded to include real ≥250k-vocab tokenizers (§3.1's blocker on the
"beat everyone under 750k" goal): Gemma2 (256,000, via an ungated mirror since `google/gemma-2-9b`
itself is gated here), NLLB-200 (256,204), XLM-RoBERTa (250,002), mT5 (250,100), BLOOM (250,680),
Aya-101 (250,100) — 6 new, real, verified-loadable competitors, field now 18 tokenizers not 12
(CommandR tried and honestly skipped: gated, no access). Full run:
`dictionary_out/quality_v10_120k_expanded.json`, produced by `benchmark_rigorous.py
dictionary_out/dictionary_v10_120k.json --json dictionary_out/quality_v10_120k_expanded.json`.

**This is the run that also fixed a genuine bug the Provability Standard below caught**: the
bootstrap-CI code re-encoded the entire eval corpus 1000x per tokenizer with no caching, which
never finished at 18 tokenizers (confirmed hung, not crashed). Fixed by caching per-document
(content_tokens, char_len) once during the main scoring pass and resampling over the cache
(`bootstrap_ci_cached`, same stratified-by-domain statistics as before, arithmetic only). Also
parallelized all three independent per-tokenizer passes (main scoring, whole-word% sampling,
per-language parity) across `min(10, cpu_count())` fork-based worker processes. **Verified,
not assumed:** full run with 18 tokenizers, real bootstrap CIs for every one of them, and per-run
`_meta` (duration/worker count/sample sizes) now actually populated — **wall-clock 1m43s** (was:
did not finish before this fix). This is the first time in this project's history a `quality_*.json`
has ever actually contained `_bootstrap_tok1k` — see §0 below for the audit trail that found it
was missing everywhere and why.

**The honest standing, field of 18, re-verified 2026-07-19 (`quality_v10_120k_expanded.json`):**
- **Compression: Hydra dropped to #4/18** (291.4 tok/1k). `GPT4o-o200k` still #1 (281.8), but now
  **`XLM-RoBERTa` (286.2) and `Gemma2` (291.3) also beat or tie Hydra** — Gemma2 specifically is a
  291.3-vs-291.4 dead heat, inside noise.
- **Whole-word%: Hydra is NO LONGER #1. `Gemma2` beats it — 0.8291 vs Hydra's 0.8243.** This
  directly overturns the flagship claim repeated throughout README/HANDOVER/memory ("Hydra is
  #1/12 in whole-word%"). It was true of the 12-tokenizer field; it is not true of the field the
  owner's own "beat everyone under 750k" goal requires testing against. Hydra is now **#2/18**.
- **Language Gini: `mT5` (0.1955) is now the field leader**, ahead of DeepSeekV3 (0.2093). Hydra
  is #7/18. **Worst/best-lang ratio: `XLM-RoBERTa` (2.540) now leads**, Hydra #5/18.
- **Word-integrity: Hydra's 1.0000 is still tied-best, but the tie is now visibly explained
  rather than a curiosity** — every one of the 6 new large-vocab entrants scores *below* 1.0000
  (Gemma2 0.9929, NLLB-200 0.9912, XLM-RoBERTa 0.9908, mT5 0.9924, BLOOM 0.9875, Aya-101 0.9924),
  same pattern as o200k/DeepSeekV3: bigger, newer tokenizers increasingly carry cross-word
  merges, and `integrity` penalises exactly that. 8 of 18 now score below the ceiling, not 2 of 12.
- **Renyi-eff: unchanged story, #15/18, still arithmetic (§2), not actionable.**

**What this means for the owner's "beat all tokenizers under 750k" goal, stated plainly:** it is
now testable in the sense that §3.1's blocker #1 (no ≥250k field) is resolved — but the honest
answer, with the field that exists, is that **Hydra does not currently beat the field outright on
any single metric once real ≥250k-vocab competitors are included.** It remains genuinely
competitive (top-2 to top-5 on every metric except the already-known-dead Renyi-eff), and the
README §3.1 Mamba/SSM argument for why whole-word density should matter more to this specific
architecture than raw rank is unaffected by this — but "Hydra is #1" is no longer a defensible
sentence on any metric against this field. **This correction must propagate**: README's §2 "Net:
Hydra's honest standing" line (12-tokenizer field) and MEMORY.md's index line both still say
12-tokenizer numbers and need updating to either cite the 18-tokenizer field or explicitly scope
the claim as "of the historical 12-tokenizer field, superseded 2026-07-19" — not yet done as of
this entry; do not requote the old #1/12 whole-word% line without that caveat attached.

---

## -2. THE FIELD COMPARISON HAS AN UNDISCLOSED TRAINING-DATA-SCALE CONFOUND (2026-07-19, caught
by the owner questioning it directly — this should have been disclosed alongside §-1, not after).

**None of the field-standing numbers above (or anywhere in this project) control for training
corpus size, and the gap is large, not incidental.** Hydra's ship candidates trained on
**1.75–4GB**. Checked directly (web search, not memory) against the field this session added:
- **XLM-RoBERTa** (now leads worst/best-lang and is #4/18 compression): trained on **CC-100, 2.5TB**
  of filtered CommonCrawl across 100 languages — **~1,400x** Hydra's training corpus.
- **mT5** (now leads language Gini): trained on **mC4**, using *all 71 monthly Common Crawl scrapes*
  — TB-scale, exact figure undisclosed but the same order of magnitude as CC-100.
- **Gemma2** (now leads whole-word%): the model was trained on 2–13 **trillion** tokens; its 256k
  vocab was explicitly sized "to facilitate multilingual applications" per its own paper.
- **Llama3**: did not train a tokenizer from scratch at all — it *extends GPT-3.5's merge list*
  with ~27,744 new merges, inheriting whatever (undisclosed, almost certainly far larger) corpus
  OpenAI used.
(Sources: Gemma 2 paper arxiv.org/pdf/2408.00118; XLM-R CC-100 figure widely reported, e.g.
emergentmind.com/topics/xlm-r; mT5 paper via anwarvic.github.io/cross-lingual-lm/mT5; Llama3
tokenizer provenance via sebastianraschka.com's BPE-from-scratch writeup, corroborated by
fast.ai's tokenizer piece — re-verify primary sources before citing further, this was one search
pass, not a full literature check.)

**What Hydra's own "data volume is not a lever" finding DOES and DOES NOT cover.** It is real and
measured (v2 3.3GB≈v3 27GB flat; v7 1.75GB≈v8 4GB flat, ±0.46%) — but only across a **1.75GB–27GB
range**, roughly a 15x span. It has never been tested at anything close to the 100–1000x gap to
the competitors above, and **currently can't be**: a larger multilingual run is blocked by BUG C
(CJK pretoken RAM explosion, still structurally unfixed — README §4). Treating "saturates by 27GB"
as "therefore fine at 2.5TB" is an extrapolation past the evidence, not a finding.

**A specific, concrete, worrying number: Hydra's `hi` allocation in the current build is 59MB of
actual training text** (Hindi Wikipedia was exhausted before the gather could fill its budget —
README §4, "hi is settled"). XLM-RoBERTa drew from 2.5TB across 100 languages with deliberate
upsampling of low-resource languages. **It is not a coincidence that the metrics competitors just
overtook Hydra on (§-1: whole-word%, Gini, worst/best-lang) are exactly the metrics most sensitive
to tail/rare-word/cross-lingual coverage, while compression — dominated by high-frequency merges
that saturate fast regardless of scale — barely moved.** This is a plausible causal story, not a
proven one; it has not been tested, only noticed.

**Honest status: this confound is disclosed, not resolved.** It cannot be fully closed without
either (a) fixing BUG C to permit a much larger multilingual training run and re-testing whether
"volume is not a lever" still holds at, say, 50–100GB (still far short of TB-scale, but the
largest honest test this project's RAM budget could support), or (b) accepting it as a structural
limitation of a project this size and stating every field-comparison claim with "at ~1000x less
training data than several competitors" attached — the way vocab-size differences are already
disclosed (e.g. "beaten only by o200k at 63% more vocab"). Do the same for data scale from now on;
it was missing from §-1 and should not have been.

---

**Date:** 2026-07-18
**Session focus:** dashboard inspection/repair, resumed the interrupted v10 build, self-test +
validation sweep, and an honest re-check of exactly where Hydra stands against the field before
setting the next targets. Every number below was re-read from `dictionary_out/quality_*.json` on
disk during this session — none are carried over from memory or a prior report without re-checking.

---

## 0. PROVABILITY AUDIT (2026-07-19, owner directive: every claim must survive frontier/Reddit-
level scrutiny — see README §1's new "THE PROVABILITY STANDARD"). Three claims in this file were
checked directly against artifacts on disk rather than trusted as written. Two held up exactly;
one did not, and is corrected in place below (§4) rather than silently fixed.

1. **HOLDS, verified exactly:** the v7-vs-v9 web-eval `−4.09%` unpurged delta (§2.1 below, and
   README §4a). Recomputed directly from `dictionary_out/quality_v7_120k_on_webeval.json` and
   `quality_v9_120k_on_webeval.json`: `tok1k_total` 368.94 → 353.86 = **−4.09%**, and both files'
   `_eval` fingerprints match exactly (same `data_eval_web`, same 1500 docs, same 4,241,963
   chars) — a prerequisite for the delta to mean anything, and it does.
2. **HOLDS, verified exactly:** the contamination numbers (§4a of README: v9 1.9% doc-level /
   7.3% passage-level, v7 0.3% / 1.0%, over a 2400-doc pre-purge set). Sourced correctly from
   `logs/purge_web_eval_apply.log` — confirmed the purge was genuinely applied (that log ends
   "wrote 1500 docs to data_eval_web/multiling: ... =150" for all ten languages, and
   `data_eval_web/multiling/_lang_eval_counts.json` on disk right now confirms 150/lang, 1500
   total). **Caveat found and closed this session:** that apply log itself ends "DONE — re-run
   verify_web_eval_disjoint.py to confirm the purge held" — and no one ever had. The two
   `verify_web_eval_*.log` files sitting in `logs/` (`disjoint.log`, `PREPURGE.log`, both
   2026-07-17 ~06:14) are a *pre-purge*, smaller (113-doc sampled) sanity check that predates the
   2400-doc purge entirely — they show `FAIL: 6.1% document-level present`, which is alarming and
   easy to mistake for the current state if read cold (it nearly was, this session). **Ran the
   confirmation now**: `python verify_web_eval_disjoint.py` against the current corpus →
   **PASS, 0/113 sampled docs document-level present, 3.5% passage-level overlap** (down from the
   pre-purge 6.1%/10.4%, and below the Wikipedia control's own 16.1% passage overlap). Saved as
   `logs/verify_web_eval_disjoint_POSTPURGE_2026-07-19.log` — that file, not the two 07-17 ones,
   is the current authoritative confirmation that the purge held.
3. **DID NOT HOLD, corrected in place:** this file's §4/§3.4 claimed bootstrap CIs and
   `integrity_ctx` were "implemented and verified" / "recorded in JSON." Checked directly against
   4 `quality_*.json` files — none contain either key. Corrected at §4 below; status downgraded to
   "code exists, execution never confirmed" pending the in-flight field-expansion benchmark run.
4. **Two more flagship numbers spot-checked and HELD, recomputed independently from raw JSON, not
   re-read from prose:** the v6→v7 win (recomputed **−25.2%** tok/1k vs the claimed −25.0%,
   worst/best 4.75→2.66 exact, whole-word +23.0% vs claimed +23.1% — all within normal
   rounding/reporting precision) and the parity-aware BPE result (recomputed **−47.8%** Gini vs
   the claimed −47%, worst/best −22.9% vs claimed −22%, hybrid −40.9% vs claimed −40% — small
   drift consistent with run-to-run noise in `exp_parity.py`'s corpus sampling, not a discrepancy
   worth flagging further). **Net for this audit: 4 of 5 checked claims held up exactly or within
   noise; the one that didn't (bootstrap CI/integrity_ctx) is now corrected rather than repeated.**
   This is the intended shape of the Provability Standard working — most of this project's claims
   are genuinely solid; the standard exists to catch the ones that aren't before they spread.

---

## 1. What was done this session

### 1.1 Ran the pipeline's own checks
- `python bpe_core.py` self-tests: **all PASS, ends `OK`** (t≥V ≡ plain BPE, `chunk_words=1` ≡
  plain BPE, superwords fire under `superword=True` and are inert without it, lossless roundtrip).
  **CORRECTION 2026-07-19:** this was originally logged here as "8/8 PASS" — re-run and
  recounted directly from the actual output on 2026-07-19, it is **9 PASS lines**, not 8 (a
  9th check — "pretokenizer offsets tile the span contiguously" — exists and passes; the "8"
  was never verified against the real output, just carried over). All 9 pass; the substance of
  the claim (the self-test suite is green) holds, only the count was wrong.
- `validate_dictionary.py` on `v7_120k` / `v8_120k` / `v9_120k`: **11/11 PASS** each (lossless
  roundtrip, 0 UNK, byte coverage, structural-token counts, determinism, no dup ids).

### 1.2 Diagnosed and resumed the stalled v10 build
The box had rebooted (clean reboot at 21:04:45, not an OOM kill — `journalctl` shows no
`oom`/`killed process` entries around it) mid-`STAGE train v10_120k`, leaving
`logs/run_v10_orchestrator.log` with a dangling stage and no live process. The gather's shard
manifest (`data_raw/_shard_domains.json`, 581 shards) was internally consistent with the corpus on
disk, so this was purely an interrupted process, not a corrupted corpus. Re-ran
`./run_build.sh --tag v10 --train-gb 1.75` — it completed cleanly this session: **11/0 validation**,
14.9G peak (vs 13.1G predicted), scored on all three rulers (multiling / english / web).

### 1.3 Fixed three real bugs in `dashboard.py`
1. **Field Standing (and the Results panel's default build) was silently locked to `big`** — a
   day-one 96k smoke-test build — instead of the ship candidate, on every load, because builds
   were sorted alphabetically and the field table just took "the first one with data." Fixed:
   builds now sort newest-vN-first, and Field Standing follows whatever build+eval Results has
   selected, via a new `/api/field` endpoint (this also removed ~200KB of duplicated per-build
   data that was being resent on every 2.5s poll for no reason).
2. **The tokenizer playground failed for every build except one.** It called
   `transformers.AutoTokenizer.from_pretrained()` on a bare `dictionary_vN_120k.json` file, which
   requires a directory/repo layout — every entry but the HF-export directory errored. Fixed to
   use `tokenizers.Tokenizer.from_file()` directly (the idiom `validate_dictionary.py` and
   `benchmark_rigorous.py` already use); the playground now also shows a lossless-roundtrip check.
3. Minor: a doubled "python " in the verdict command line, and the stage-log panel going blank
   once a build reached `ALL DONE` (now falls back to the validate log).

Also added, because the dashboard genuinely couldn't answer "how are we doing" without picking a
build by hand first: hero stat tiles (ship candidate, field rank, delta vs best competitor,
whole-word% vs best competitor) and a build-history trend table (all builds, primary eval, newest
first). Full detail in memory `hydra-dashboard.md`.

### 1.4 Caught and corrected a claim I initially got wrong (own mistake, corrected same session)
While fixing the dashboard I wrote a caption saying "gini / worst-best are computed for Hydra
only." **That is false for every build v7 and later** — `benchmark_rigorous.py` computes
`lang_gini`/`lang_worst_ratio` for **every** tokenizer in the field (only the oldest pre-v7 quality
files lack the field entirely, from before that code existed). This matters because it changes the
honest standing: Hydra is **not** the outright parity leader once you look past whole-word% — see
§2. The caption is fixed; flagging the mistake here so it isn't silently "corrected" without a
record of having been wrong.

---

## 2. Honest current standing (v10_120k, multiling eval, field of 12 competitors, re-verified this session)

| rank | by compression (tok/1k, lower better) | by whole-word% (higher better) | by language Gini (lower better) | by worst/best lang (lower better) |
|---|---|---|---|---|
| 1 | GPT4o-o200k 281.8 (vocab 200,019) | **Hydra-120k 0.8243** (vocab 122,880) | DeepSeekV3 0.2093 | DeepSeekV3 2.568 |
| 2 | **Hydra-120k 291.4** | GPT4o-o200k 0.8199 | Llama3 0.2167 | **Hydra-120k 2.657** |
| 3 | DeepSeekV3 297.5 | DeepSeekV3 0.7702 | **Hydra-120k 0.2170** | Llama3 2.723 |

**What this actually means, stated plainly:**
- Hydra **wins outright** on whole-word% — #1 of 12, at 61% of o200k's vocab. This is the
  strongest honest claim in the project: densest word-unit vocab in the field, at the smallest
  vocab among the top four.
- Hydra is **#2 on raw compression**, beaten only by o200k, which carries 63% more vocab slots.
  This gap is structurally expected (more slots → shorter mean token length is close to
  mechanical), not a modeling failure — see §3 for why "beat everyone on compression" and "stay at
  120k vocab" are in tension.
- Hydra is **#2 on worst/best language ratio and #3 on Gini** — DeepSeekV3 (and, on Gini, Llama3
  too) currently have *better* cross-language parity than Hydra. This was not previously stated
  plainly in this project's own record and should not be glossed over: **Hydra is not the parity
  leader**, it is a strong #2–3, and `integrity` (10 of 12 tokenizers tied at 1.0000, see README §2)
  is not a distinguishing metric here at all.
- `hi` remains the worst-served language for everyone in the field, Hydra included, and is a
  settled data-supply gap (missing from FineWeb2-HQ), not a tokenizer defect — see README §4.

## 2.1 v10 vs v9 vs v7, on all three rulers (re-verified this session, not carried over)

| build | multiling (Wikipedia) tok1k | web tok1k | english tok1k |
|---|---|---|---|
| v7  | 294.26 | 368.94 | 260.20 |
| v9  | 296.04 | **353.86** | 260.62 |
| v10 | **294.17** | 356.28 | **259.98** |

**v10 is NOT a clean win over v9 — it is a wash with a sign flip.** v10 (gather-time CJK bounding
on top of v9's register mix) improves on v9 by 0.63% on the Wikipedia ruler, but is 0.68% *worse*
than v9 on the web ruler; English is flat across all three (≤0.25% apart). Every one of these
deltas is under 1%, and **there is currently no confidence interval or bootstrap computed anywhere
in this pipeline**, so it cannot yet be said whether any of these three numbers differ from each
other by more than the eval's own noise floor. Do not read "v10 beats v9" from this table — the
honest read is: Option B (CJK bounding) remains, as `HANDOVER.md`'s prior session already found,
a sub-1%-either-direction effect, and the real v7-vs-v9 register decision (encyclopedic vs. web
text) that HANDOVER and README have flagged as open and the owner's **is still open**. v10 does not
resolve it.

---

## 3. Next stages

> **ADDENDUM (2026-07-18, same-day continuation session).** Owner restated the goal as "beat all
> tokenizers under **750k** vocab" (widened from 500k) and asked for the tokenizer's design to be
> considered explicitly in light of the **target consumer architecture: a Mamba-hybrid SSM + MLP +
> MTP-head model**, not a dense-attention transformer. §3.1 below is otherwise unchanged from the
> prior session's honest scoping (750k only widens item 1's competitor-field target, it does not
> change the item-2 argument, which gets *stronger*, not weaker, at a wider gap). **New: README §3.1
> now has a reasoned (not measured) analysis of why fixed-capacity recurrent state and MTP heads
> raise the value of whole-word/superword density specifically for this architecture, and why that
> makes SuperBPE (option (b) below) the priority lever over lifting the ceiling (option (c)) — read
> it before acting on this section.** This session also: (1) dispatched a subagent to add real
> ≥250k-vocab competitors to the field (task tracked, not yet landed as of this writing — check
> `dictionary_out/quality_v10_120k_expanded.json` for whether it exists and what it found), and
> (2) launched the production SuperBPE sweep this section calls for (`HYDRA_SUPER_LANGS=en
> HYDRA_SUPER_EVAL=holdout HYDRA_PARITY_MB=100 HYDRA_PARITY_VOCAB=50000 python exp_parity.py
> --superbpe`, en-only, t∈{20000,30000,37500,45000,50000}) — calibrated first (50k vocab/100MB ≈
> 157s / 6.2GB peak per arm, safely under the 15GB single-job cap), check
> `dictionary_out/exp_superbpe.json` for the result and whether the VERDICT line reads BETTER/worse
> on mean cost, and remember the pre-registered caveat below still applies at 50k (it clears the
> ~50k plateau floor per the paper's Fig. 1, but that is the minimum, not a generous margin).
>
> **RESULT (2026-07-18, same session): the sweep finished and is the first VALID measurement of
> SuperBPE at or above the ~50k whole-word-plateau threshold this project has ever produced — and
> it is a clean positive.** English, 100.8MB (11 held-out train shards + 1 shard split dev/test),
> vocab 50,000, t swept over {20000, 30000, 37500, 45000, 50000=plain BPE}:
>
> | t | subword fraction | mean tok/1k chars | superwords | fused% (0%=clean) | train time |
> |---|---|---|---|---|---|
> | 20000 | 40% | 162.2 | 14,696 | 0.4% | 177s |
> | **30000** | **60%** | **162.1 (best)** | 14,091 | 0.2% | 161s |
> | 37500 | 75% | 163.5 | 9,685 | 0.4% | 157s |
> | 45000 | 90% | 169.4 | 3,924 | 0.3% | 146s |
> | 50000 (plain BPE) | — | 205.8 | 0 | 0.0% | 53s |
>
> **Best arm (t=30000) beats plain BPE by −21.2% mean cost, with fused% (fragment-fusion junk) at
> 0.2% — the superwords are genuinely complete-word sequences, not the `'nĠthe'`-style fusion
> defect stage 1 exists to prevent.** This clears the pre-registered bar this section itself set:
> "a negative below 50k is weak evidence, a positive at/above 50k is strong." It is strong.
>
> **What this does NOT yet establish, stated as plainly as the win:**
> - **English only, one language, dev-scale data (100MB vs a production multilingual gather of
>   GB scale), on same-distribution held-out text from the training shards** — not the project's
>   actual `data_eval`/`data_eval_web` production rulers, not the full 10-language mix, not
>   combined with the special-token/reserved-tail layout a real ship build needs.
> - **Not yet measured: does it help Hydra's actual field-standing metrics** (whole-word%,
>   language Gini/worst-best, the `--scorecard` table) **or just raw compression on this
>   dev-distribution slice.** The whole-word% *drop* this trade requires (§2) has not been
>   measured either — only the compression side has a number so far.
> - Peak RSS during the sweep's most expensive arm (t=20000, 100MB) was ~6.2GB per the
>   pre-sweep calibration — safe, but this was single-language; a 10-language production run at
>   the same total byte budget has a different (likely higher, CJK-heavy) memory profile per
>   BUG C, untested here.
>
> **This is now the strongest single result pointing at the owner's "beat the field under 750k"
> goal and at README §3.1's Mamba/SSM argument (SuperBPE is the lever that reduces recurrent-hop
> count at a fixed vocab) — but it is a dev-scale compression signal, not a production result.**
> The next step is NOT re-running this sweep; it is (a) extending it to the full 10-language
> multilingual mix at the same vocab/data scale to see if the win survives non-English scripts
> (CJK/Devanagari especially, where whitespace-bridging works differently), and (b) once that
> holds, measuring whole-word%/parity on the resulting tokenizer via `benchmark_rigorous.py`
> (now `integrity_ctx`-safe) before any production 120k SuperBPE build is considered.

### 3.1 The stated goal: "beat all tokenizers under 500k vocab" — scoped honestly

This cannot be answered yet, for two separate reasons, and both need to be fixed before the claim
can be tested at all, let alone made:

1. **The field currently tops out at 200,019 vocab** (GPT4o-o200k). Nothing between 200k and 500k
   is in `benchmark_rigorous.py`'s `TOKS` list. To make "under 500k" a real, checkable claim, the
   field needs genuine ≥250k-vocab tokenizers added — concrete candidates that are openly loadable
   via `AutoTokenizer.from_pretrained`: **Command-R (~255k), Gemma-2 (256k), NLLB-200 (256,206),
   XLM-RoBERTa (250,002), mT5 (250,112), BLOOM (250,680), Aya-23/Aya-101 (256k class)**. Some may
   need `trust_remote_code` or gated access (check each before assuming it loads).
2. **Raw compression (tok/1k) is mechanically bounded by vocab size for whitespace-pretokenized
   BPE** (README §2, SuperBPE arXiv:2503.13423 Fig. 1: bytes/token cannot exceed mean word length
   even at infinite vocab, and more slots monotonically buys more compression up to that bound).
   At a **hard 120k ceiling** (owner decision, 2026-07-16), Hydra structurally cannot beat a
   250k–500k-vocab competitor on raw tok/1k by BPE alone — o200k already beats us on compression
   at 63% more vocab, and a 500k-vocab tokenizer has ~4x our slots. **"Beat everyone under 500k on
   raw compression while staying at 120k vocab" is likely not an honestly achievable claim without
   either (a) the owner lifting the 120k ceiling for a fair-fight contender build, or (b) redefining
   "beat" to a vocab-normalized or word-quality metric** (whole-word%, language parity, or
   Rényi-eff, none of which are pure functions of vocab size the way tok/1k nearly is). SuperBPE is
   the one lever that can move past the whitespace-BPE bound at a *fixed* vocab (README §2) — it is
   the correct next experiment for this goal specifically, not more data and not more merge-policy
   tuning (both already closed, README §2/§7).

**Recommendation to put to the owner, not decide unilaterally:** pick ONE of —
(a) keep the 120k ceiling and define "beat the field under 500k" as *whole-word% + language parity
at a fraction of the vocab* (achievable, and closer to what's already true per §2 above), or
(b) authorize a SuperBPE production run (≥50k transition vocab, needs the `integrity_ctx` metric
fix first, see 3.3) as the only mechanism that could plausibly move raw compression past a 120k
BPE tokenizer's structural ceiling, or
(c) authorize a one-off larger-vocab contender build (e.g. 256k) purely to test whether Hydra's
approach is competitive on compression too, kept clearly separate from the 120k ship artifact.

### 3.2 Efficiency
- **CJK stage-1 trainer RAM is still not structurally fixed.** Option B (gather-time CJK bounding,
  landed last session) cut max pretoken length 321→207 bytes but left symbol-table memory flat
  (+0.2%, prior HANDOVER) — the OOM driver is *unique pretoken count*, not pretoken length, and
  Option B increases unique-entry count (splitting one long pretoken into several near-unique
  short ones) even as it shortens them. A real fix needs to *reduce* unique CJK pretoken count
  (e.g. a segmentation that increases collision rate), not just cap length. Currently masked by the
  30G cap + preflight refusal, which is a safety net, not a fix.
- **Parity-aware BPE is validated at dev scale only** (8k vocab, Python, −47% Gini for +2.9% cost).
  It has never been run at production (120k) vocab — Python is ~14x slower than Rust, so a timed
  production-scale run is the next concrete step before any parity-aware ship decision.
- **SuperBPE is implemented and unit-tested but has zero valid production-scale measurement.** The
  one sweep that ran was voided by the dead-slot bug (README, fixed 2026-07-17); a corrected sweep
  at ≥50k vocab has not been run since. This is the single most consequential open experiment in
  the project — it's the only lever that plausibly answers §3.1.

### 3.3 Accuracy / correctness of the benchmark itself
- **`integrity_ctx` (README-flagged, not yet implemented).** The current `integrity` metric's
  `_STRAD` regex cannot distinguish a genuine cross-word superword (`'ĠbyĠtheĠway'`, the SuperBPE
  prize) from a fragment-fusion defect (`'end.Start'`) — it would score a correct SuperBPE run as
  catastrophically broken. This blocks trusting ANY SuperBPE production result, not just this
  project's own runs. Build it as an ADDITIVE key, never a redefinition of `integrity`.
- **No confidence intervals anywhere.** Every number in every `quality_*.json` is a single point
  estimate over one fixed eval set. §2.1 above is a direct example of why this matters: three
  numbers 0.6–0.7% apart with no way to tell if that's signal or eval noise. Add a bootstrap CI
  (resample eval docs with replacement, N=1000, report the 90% interval alongside the point
  estimate) before making any "build X beats build Y" claim that isn't already >2-3% (the size of
  gaps this project has previously treated as decisive, e.g. BUG B's −25%).
- **`FOCUS_DROP = ["hi", "ko"]` in `report.py`** is a disclosed, owner-authorized secondary view
  (README/report.py header explains why), but it is easy to misquote as "the" parity number if
  read out of context — any external-facing report must show both the 10-language and 8-language
  numbers side by side, never one alone.

### 3.4 Make the benchmarks understandable to anyone, research-grade, honest by construction
Concrete, buildable next steps (not done this session — proposed for the next one):
1. **A `report.py --scorecard` mode** that auto-generates exactly the kind of table in §2 above —
   rank Hydra on every metric against the full field, plain-English one-line verdict per metric
   ("wins outright" / "#2, beaten by X, gap Yx" / "loses, here's why"), so nobody has to hand-verify
   a claim like "Hydra is #1 in whole-word%" again; today that check has to be done by hand (as in
   §2/§2.1 above) and it is easy to skip.
2. **Vocab-normalized columns everywhere raw tok/1k is shown** (e.g. tok/1k alongside vocab size in
   the same row, already partly done in the dashboard's field table) so a reader never mistakes "we
   lost on compression" for "we lost," when the comparison is 122,880 vocab vs 200,019.
3. **Bootstrap CIs** (3.3) surfaced in every report/dashboard table, not just computed once and
   forgotten — a number with no error bar invites overclaiming by construction.
4. **A one-page, non-technical summary at the top of every report/dashboard view**: "as of build
   X, Hydra wins A, ties B, loses C — here is the one sentence why for each," written for someone
   who has never read this repo, sitting above the detailed tables rather than replacing them.
5. Expand the competitor field per §3.1 and re-run the full scorecard before any "beats the field
   under 500k" claim is made anywhere, including casually in conversation.

**Explicit non-goals, so nobody "fixes" the honesty rules by accident:** no exclusion of an
unfavorable metric, no re-definition of an existing metric name, no dropping a competitor from the
field to improve rank, no reporting a delta smaller than the (not-yet-built) confidence interval as
decisive. These mirror README §1's HONESTY RULES and apply equally to the dashboard and to
`report.py`.

---

## 4. Key files touched this session
| File | Change |
|---|---|
| `dashboard.py` | Field Standing/default-build alphabetical-sort bug fixed; playground `AutoTokenizer`→`Tokenizer.from_file` fix; doubled-"python" verdict fix; stage-log ALL-DONE fallback; hero tiles + build-history table added; `/api/field` endpoint added; misleading "gini is Hydra-only" caption written then corrected same session |
| `logs/run_v10_orchestrator.log`, `dictionary_out/dictionary_v10_120k.json`, `dictionary_out/quality_v10_120k*.json` | v10 build completed (resumed after a clean box reboot interrupted it) |
| `benchmark_rigorous.py` (this session) | **integrity_ctx** (source-aware superword detection, additive key, blocks trusting SuperBPE results); bootstrap CIs (stratified 1000-resample, 90% CI) — code added, ~~recorded in JSON~~ **CORRECTION 2026-07-19: this row originally said "recorded in JSON" as settled fact. Checked directly against 4 `quality_*.json` files on disk (v9_120k_new, v10_120k, v10_120k_on_webeval, v10_120k_on_v3eval) — NONE contain `_bootstrap_tok1k` or `integrity_ctx`. The code exists and reads correctly on inspection, but no artifact on disk proves it has ever executed successfully end-to-end. Status downgraded to "implemented, unverified" until a completed run's output actually carries these keys — the in-flight field-expansion benchmark (started 2026-07-18 22:43, uses this exact file) is the first real chance to confirm it; check its output before repeating the "recorded in JSON" claim.** |
| `report.py` (this session) | **`--scorecard`** mode added: auto-generated honest-standing table with vocab-normalized columns, plain-English per-metric verdicts (WINS/CONTENDS/LOSES), bootstrap CI surfacing, vocab context summary — the CI-surfacing part inherits the same unverified status as the row above; the scorecard itself was run and its output is real (§2 of the addendum above), the CI columns within it were not confirmed populated. |

## 5. How to continue
```bash
# Dashboard (use Bash tool's run_in_background, not `setsid nohup &` — see memory hydra-dashboard.md)
.venv/bin/python dashboard.py            # http://127.0.0.1:8765

# Re-verify the current honest standing with the new scorecard
python report.py v10_120k --scorecard --field
python report.py v10_120k --scorecard --eval web --field

# Or do a direct comparison
python report.py v10_120k --vs v9_120k --field

# Next experiment that actually moves §3.1 (the stated goal):
# 1. Implement integrity_ctx (README §2, blocks trusting any SuperBPE result)
# 2. Re-run the SuperBPE sweep at >=50k vocab (voided 2026-07-17 sweep was at 16k, below the
#    whole-word plateau -- a negative there was pre-registered as weak evidence)
#    HYDRA_SUPER_LANGS=en HYDRA_SUPER_EVAL=holdout HYDRA_PARITY_MB=100 HYDRA_PARITY_VOCAB=... python exp_parity.py --superbpe
```

## 6. Reference documents
- `README.md` — project source of truth, HONESTY RULES (§1), settled dead ends (§2)
- Memory `hydra-dashboard.md` — full dashboard bug list + relaunch gotchas
- Memory `project-hydra-dictionary.md` / `hydra-tokenizer-quality.md` / `hydra-tokenizer-bugs.md`
