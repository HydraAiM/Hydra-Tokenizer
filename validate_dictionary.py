#!/usr/bin/env python3
"""EXHAUSTIVE tokenizer correctness validation. Runs autonomously as the final
pipeline stage and writes VALIDATION_REPORT.md. Exits non-zero on any CRITICAL
failure so STATUS.txt shows it. Tests:
  1. Lossless roundtrip on ALL held-out eval docs (not sampled)
  2. Adversarial / edge-case roundtrip (unicode, emoji, control, whitespace, code, json)
  3. Byte coverage 256/256, zero UNK across all eval
  4. Special tokens present + atomic + structural counts correct
  5. Determinism (encode x2 -> identical ids)
  6. Vocab sanity (no empty/dup tokens, size in range)
  7. Glitch-token audit (control-char / pathologically-long / single-char-repeat tokens)
Usage: python validate_dictionary.py [tokenizer.json]"""
import glob, os, sys, unicodedata
from collections import Counter
from tokenizers import Tokenizer, pre_tokenizers
from structural_preprocess import inject, strip_structural, INDENT, DEDENT, NEWLINE

PATH = sys.argv[1] if len(sys.argv) > 1 else "dictionary_out/dictionary_96k.json"
tok = Tokenizer.from_file(PATH)
V = tok.get_vocab()
UNK = V.get("<|unk|>")
out = []
crit = 0
def line(s): out.append(s); print(s, flush=True)
def check(name, ok, detail="", critical=True):
    global crit
    line(f"[{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok and critical:
        crit += 1

line(f"# Hydra Tokenizer Validation\n\ntokenizer: `{PATH}`  vocab={tok.get_vocab_size()}\n")

# 1. lossless roundtrip on ALL eval docs
rt_ok = rt_n = unk_total = 0
fails = []
for d in sorted(glob.glob("data_eval/*")):
    if not os.path.isdir(d): continue
    for f in glob.glob(f"{d}/*.txt"):
        t = open(f, encoding="utf-8").read()
        if not t.strip(): continue
        ids = tok.encode(inject(t)).ids
        unk_total += sum(1 for i in ids if i == UNK)
        recon = strip_structural(tok.decode(ids, skip_special_tokens=False))
        rt_n += 1
        if recon == t: rt_ok += 1
        elif len(fails) < 5: fails.append(os.path.basename(f))
check(f"lossless roundtrip (all eval)", rt_ok == rt_n, f"{rt_ok}/{rt_n} exact" + (f", e.g. {fails}" if fails else ""))
check("zero UNK across eval", unk_total == 0, f"{unk_total} UNK tokens")

# 2. adversarial
adv = ["Deploy 🚀✅😀🔥", "café Ω≈∑ 日本語 Привет ⟨x|y⟩", "a\t\t\tb\n\n\n   c\n",
       "x\x00\x07\x1b[0m y", "def f():\n\tif x:\n\t\treturn [i for i in range(9)]\n",
       '{"name":"get","args":{"u":"°C","n":3.14}}', "z"*300, "\n\n\n", "∫₀^∞ e^{-x²}dx=√π/2"]
aok = sum(1 for t in adv if strip_structural(tok.decode(tok.encode(inject(t)).ids, skip_special_tokens=False)) == t)
check("adversarial roundtrip", aok == len(adv), f"{aok}/{len(adv)}")

# 3. byte coverage
alpha = pre_tokenizers.ByteLevel.alphabet()
missing = [c for c in alpha if c not in V]
check("byte coverage 256/256", not missing, f"{256-len(missing)}/256")

# 4. specials + atomic + structural counts
specials = ["<|begin_of_text|>","<|end_of_text|>","<|pad|>","<|unk|>","<|start_header_id|>",
            "<|end_header_id|>","<|eot_id|>",INDENT,DEDENT,NEWLINE]
check("all special tokens present", all(s in V for s in specials),
      f"missing {[s for s in specials if s not in V]}")
atomic = all(len(tok.encode(s, add_special_tokens=False).ids) == 1 for s in (INDENT,DEDENT,NEWLINE))
check("structural tokens atomic", atomic)
s = "def a():\n    def b():\n        pass\n    return\n"
dec = tok.decode(tok.encode(inject(s)).ids, skip_special_tokens=False)
sc = dec.count(INDENT)==2 and dec.count(DEDENT)==2 and dec.count(NEWLINE)==4
check("structural counts correct", sc, f"ind={dec.count(INDENT)} ded={dec.count(DEDENT)} nl={dec.count(NEWLINE)}")

# 5. determinism
det = all(tok.encode(inject(t)).ids == tok.encode(inject(t)).ids for t in adv)
check("deterministic encoding", det)

# 6. vocab sanity
toks = list(V.keys())
check("no empty tokens", "" not in toks)
check("no duplicate ids", len(set(V.values())) == len(V.values()))

# 7. glitch-token audit (non-critical: report + flag)
# Skip the 256 base ByteLevel bytes — control-byte tokens there are REQUIRED for
# losslessness, not glitches. Only learned merges are audited.
# Genuinely pathological tokens are: (a) learned merges containing control chars,
# and (b) long, unbroken ALPHANUMERIC runs (the "SolidGoldMagikarp" failure mode —
# rare strings that the model never learns to use). Repeated FORMATTING runs
# (----, ====, spaces, tabs) and long tokens that contain whitespace/punctuation
# are legitimate structure in code/markdown, NOT glitches, so they are excluded.
base_bytes = set(alpha)
glitch = {"control": [], "long_alnum": [], "alnum_repeat": []}
for tstr, tid in V.items():
    if tstr.startswith("<|") and tstr.endswith("|>"): continue
    if tstr in base_bytes: continue
    dec = tok.decode([tid], skip_special_tokens=False)
    if any(ord(ch) < 9 or (13 < ord(ch) < 32) for ch in dec):
        glitch["control"].append(repr(dec[:20]))
    # long unbroken run of a single kind of char with no whitespace/punct boundary
    core = dec.strip()
    if len(core) > 40 and core.isalnum():
        glitch["long_alnum"].append(dec[:20])
    # >=6 identical chars AND that char is alphanumeric (repeated letters/digits are odd;
    # repeated punctuation/whitespace like ---- or spaces is normal formatting)
    if len(core) >= 6 and len(set(core)) == 1 and core[0].isalnum():
        glitch["alnum_repeat"].append(dec[:12])
gl = {k: len(v) for k, v in glitch.items()}
check("glitch-token audit", sum(gl.values()) < tok.get_vocab_size()*0.002,
      f"pathological={gl} (examples control={glitch['control'][:3]} "
      f"long_alnum={glitch['long_alnum'][:3]} alnum_repeat={glitch['alnum_repeat'][:3]})",
      critical=False)

line(f"\n## Result: {'ALL CRITICAL CHECKS PASSED' if crit==0 else f'{crit} CRITICAL FAILURE(S)'}")
open("VALIDATION_REPORT.md", "w").write("\n".join(out) + "\n")
sys.exit(1 if crit else 0)
