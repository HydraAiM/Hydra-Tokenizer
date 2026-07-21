#!/usr/bin/env python3
"""Train the WINNING design (from train_variants.py) at full vocab on the FULL
corpus, then export the HuggingFace tokenizer. Usage:
  python train_dictionary.py [--vocab N] [--winner-file PATH] [--out PATH]"""
import argparse, glob, os, sys, time
from dictionary_variants import VARIANTS, evaluate
from dictionary_config import CFG
from corpus_sample import select_shards, resolve_budget, estimate_trainer_peak_gb
import reserved_vocab as RV
from transformers import PreTrainedTokenizerFast

ap = argparse.ArgumentParser()
ap.add_argument("--vocab", type=int, default=CFG.VOCAB_SIZE)
ap.add_argument("--winner-file", default="dictionary_out/winner.txt")
ap.add_argument("--out", default="dictionary_out/dictionary_96k.json")
ap.add_argument("--no-reserve", action="store_true",
                help="fill the whole vocab with merges (pre-2026-07-16 behaviour)")
ap.add_argument("--max-gb", type=float, default=None,
                help="byte-budget the training shards (CLI > HYDRA_MAX_GB > 8.0; <=0 = all). "
                     "The Rust trainer's unique-word map scales with corpus bytes and OOM'd the "
                     "box at 46GB RSS on the 16GB multilingual corpus — the preflight below "
                     "now predicts the peak before training, so read what it says.")
ap.add_argument("--mem-cap-gb", type=float,
                default=float(os.environ.get("HYDRA_MEM_CAP_GB", "30")),
                help="owner's memory cap (default 30G, HYDRA_MEM_CAP_GB). The run is REFUSED up "
                     "front if the predicted peak exceeds it — see --force-mem.")
ap.add_argument("--force-mem", action="store_true",
                help="train even if the memory preflight predicts an OOM (it is an estimate, "
                     "not an oracle; use when you are deliberately calibrating it)")
args = ap.parse_args()

win = open(args.winner_file).read().strip()
build = VARIANTS.get(win, VARIANTS["bpe_bytelevel"])
budget = resolve_budget(args.max_gb)
files, sel_bytes = select_shards(sorted(glob.glob("data_raw/*.txt")), budget)
print(f"shard budget: {budget}GB -> {len(files)} shards / {sel_bytes/1e9:.2f}GB actual", flush=True)

# MEMORY PREFLIGHT (BUG C). Predict the peak from what the corpus actually contains, and refuse
# BEFORE spending the run. Without this, an over-budget train is discovered only when the kernel
# kills it minutes later, which reports THAT it died and nothing about why -- v8 at 6GB burned six
# minutes to reach 30G and die, and v6 at 6GB thrashed 7GB of swap first. Both were predictable
# from the corpus composition before a single merge was learned.
est_gb, sym_gb, offenders = estimate_trainer_peak_gb(files)
print(f"memory preflight: predicted peak ~{est_gb:.1f}G (symbol table ~{sym_gb:.1f}G) "
      f"vs cap {args.mem_cap_gb:.0f}G", flush=True)
print("   cost drivers (symbol GB, worst first): "
      + ", ".join(f"{n}={g:.2f}" for n, g in offenders[:5]), flush=True)
if est_gb > args.mem_cap_gb and not args.force_mem:
    top = ", ".join(f"{n} ({g:.1f}G)" for n, g in offenders[:3])
    scale = args.mem_cap_gb / est_gb
    sys.exit(
        f"\nREFUSING TO TRAIN: predicted peak ~{est_gb:.1f}G exceeds the {args.mem_cap_gb:.0f}G cap.\n"
        f"  WHY: the Rust ByteLevel pre-tokenizer's GPT-2 regex never splits CJK (no spaces), so a\n"
        f"       whole clause becomes ONE near-unique pre-token (up to 321 bytes for zh vs 30 for\n"
        f"       English). The BpeTrainer holds a ~32B Symbol per byte of every UNIQUE word while\n"
        f"       counting, so cost/byte is ~12x higher for Chinese than for Python code.\n"
        f"  BIGGEST CONTRIBUTORS: {top}\n"
        f"  FIX (pick one):\n"
        f"    * lower the budget:  --max-gb {budget * scale:.2f}   (~{args.mem_cap_gb:.0f}G)\n"
        f"    * raise the cap:     --mem-cap-gb N / HYDRA_MEM_CAP_GB=N (box has "
        f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9:.0f}G total; leave headroom)\n"
        f"    * override:          --force-mem  (this is an estimate, not an oracle)\n"
        f"  Calibrated on MEASURED peaks: v7 @1.75GB -> 13.3G, v8 @4.0GB -> 29.3G (both fit),\n"
        f"  v8 @6.0GB -> OOM-killed at 30G. Peak is ~LINEAR in corpus bytes here, so the\n"
        f"  --max-gb suggestion above is trustworthy. If a real run lands outside this fit,\n"
        f"  RECALIBRATE the constants in corpus_sample.estimate_trainer_peak_gb from the\n"
        f"  measurement -- do not widen the margin until the check stops firing.")

# Hold back CFG.GHOST_RESERVE ids so the reserve model_init_hooks.py already assumes
# (ghost_start = VOCAB_SIZE - GHOST_RESERVE) actually exists. Without this the trainer
# fills every slot and those ids hold real firing words, which harden_hydra_embeddings()
# then overwrites with a mean vector. Total vocab is unchanged.
merge_vocab = args.vocab - (0 if args.no_reserve else CFG.GHOST_RESERVE)
print(f"final train: design={win} vocab={args.vocab} "
      f"(merges<={merge_vocab}, reserve={0 if args.no_reserve else CFG.GHOST_RESERVE}) "
      f"on {len(files)} shards", flush=True)

tok, tr = build(merge_vocab); t0 = time.time(); tok.train(files, tr)
if not args.no_reserve:
    RV.add_reserved(tok)
    print(f"reserved tail added -> vocab={tok.get_vocab_size()}", flush=True)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
tok.save(args.out)
o1k, lossless, per, rt = evaluate(tok, cap=200)   # sanity; full validation is a separate stage
print(f"done in {time.time()-t0:.0f}s | vocab={tok.get_vocab_size()} | {o1k:.1f} tok/1k | "
      f"lossless {rt} {'OK' if lossless else 'FAIL'}", flush=True)
print("per-domain:", per, flush=True)

# HuggingFace wrapper (structural injection is applied by the data pipeline, not here)
hf = PreTrainedTokenizerFast(
    tokenizer_file=args.out,
    bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>",
    pad_token="<|pad|>", unk_token="<|unk|>",
    additional_special_tokens=["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
                               "<|indent|>", "<|dedent|>", "<|newline|>"],
    model_max_length=131072, padding_side="right")
hf.clean_up_tokenization_spaces = False
# CHANGED 2026-07-20: this used to hardcode "hf_hydra_dictionary" regardless of --out/tag --
# every build via train_dictionary.py exported to the SAME directory, so the 50k-90k vocab sweep
# (5 builds through this same code path) silently overwrote v11's HF export 5 times over, ending
# with the 90k sweep build sitting where v11's export used to be. Caught because the file was
# git-tracked (`git diff` showed a 122380-vocab export replaced by a 91660-vocab one) and restored
# via `git checkout` -- on an untracked path this would have been a silent, permanent loss, the
# same shape as this project's other "shared path two builds can collide on" bugs. Derived from
# --out's basename so distinct tags/vocabs can never collide again.
# NOTE: dashboard.py's playground still points at the fixed "hf_hydra_dictionary" name for its
# "current ship build" pointer -- that is now a separate, unfixed staleness risk (a build under a
# new tag no longer updates what the dashboard shows) -- flagged, not fixed here.
_hf_name = os.path.splitext(os.path.basename(args.out))[0]
if _hf_name.startswith("dictionary_"):
    _hf_name = _hf_name[len("dictionary_"):]
hf_dir = os.path.join(os.path.dirname(args.out), f"hf_{_hf_name}")
hf.save_pretrained(hf_dir)
print(f"exported HF tokenizer -> {hf_dir}/", flush=True)

if not args.no_reserve and args.vocab == CFG.VOCAB_SIZE:
    print("verifying vocab layout against model_init_hooks assumptions:", flush=True)
    RV.verify(tok)
