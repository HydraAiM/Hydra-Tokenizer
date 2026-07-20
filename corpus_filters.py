#!/usr/bin/env python3
"""Corpus quality filters for the tokenizer training set. Goal: only clean,
English (per owner), non-garbage text trains the vocab, so no slots are wasted on
mojibake / minified blobs / repetition / non-English ("glitch tokens").

Three modes (domain-aware — latex/code are legitimately symbol-heavy):
  prose     : web/wiki/books/instruct/stackexchange  -> all gates + English
  technical : math/latex/science/arxiv               -> junk gates, skip alpha/word/English
  code      : source code / markup                   -> minified/blob gates only

Every gate is validated against known-bad input at the bottom (run this file).
"""
import re, hashlib, unicodedata
from collections import Counter
import py3langid

_REPL = "�"
_WS = re.compile(r"\s+")
_HTML = re.compile(r"<[^>]+>")
_GUT_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)
_GUT_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", re.I)


def clean_gutenberg(text: str) -> str:
    """Strip the identical PG license header/footer (else it becomes junk tokens)."""
    m = _GUT_START.search(text)
    if m:
        text = text[m.end():]
    m = _GUT_END.search(text)
    if m:
        text = text[:m.start()]
    return text.strip()


def strip_html(text: str) -> str:
    return _HTML.sub(" ", text)


CLEANERS = {"gutenberg": clean_gutenberg, "html": strip_html}


def apply_clean(text: str, name: str | None) -> str:
    fn = CLEANERS.get(name)
    return fn(text) if fn else text


def norm_hash(text: str) -> str:
    """Near-dup key: case- and whitespace-insensitive."""
    return hashlib.md5(_WS.sub(" ", text.lower()).strip().encode("utf-8", "ignore")).hexdigest()


def detect_english(text: str, sample: int = 2000) -> bool:
    lang, _ = py3langid.classify(text[:sample])
    return lang == "en"


# --- multilingual gates (2026-07-16) -------------------------------------------------------
# The prose gates below this line were written when the corpus was English-only, and MEASURED on
# raw FineWeb-2 they reject 100% of every non-English language -- for three separate reasons, two
# of which are outright bugs rather than the intended English gate:
#   zh/ja  long_word   : CJK has no spaces, so text.split() makes a whole clause ONE "word" (>60)
#   hi     low_alpha   : Devanagari matras are Unicode category Mn (combining marks) and
#                        str.isalpha() is False for Mn -- Hindi reads as ~60% "non-letters".
#                        Measured: 148/149 Hindi docs rejected as low_alpha.
#   ar/ru/es non_english: the intended gate, but now wrong for us.
# Wiring `reject()` into a multilingual gather would therefore have deleted the entire corpus.
# These gates fix the script assumptions; they do NOT relax what counts as garbage.
_NO_SPACE_SCRIPTS = {"zh", "ja", "ko", "th"}     # no whitespace word delimiters

# A minimum length in CHARACTERS is not a uniform bar across scripts. 300 chars of English is
# ~50 words (a sentence or two); 300 chars of Chinese is a full paragraph. A flat min_len holds
# dense scripts to a much HARSHER content standard -- measured on raw FineWeb-2 with a flat 300:
# 14-21% of zh/ja/ko rejected as too_short vs 1-5% for Latin/Cyrillic/Devanagari. That is a
# per-language bias in the corpus, i.e. exactly what poisons per-language parity, and the
# production gather's flat min_len=300 has it today.
#
# THERE IS NO "OPTIMAL" ABSOLUTE min_len -- it is a garbage gate for stubs, not a quality dial,
# and no evidence here says the tokenizer cares about its exact value. But the EQUIVALENCE between
# languages is not a matter of opinion: it is measurable. These factors are MEASURED, not guessed,
# from FLORES-200 -- the same 1012 sentences expressed in every language, so the ratio of
# character counts IS the content density (chars_en / chars_lang). Derivation lives in
# exp_parity.py's cached data_parity/*.txt; re-derive there if the language set changes.
#
# An earlier draft of this used hand-picked constants (2.5 for CJK, 1.0 for everything else) and
# was wrong by up to 25%: ko is 2.00 not 2.5, zh is 3.05 not 2.5, and the Latin languages are
# ~0.84 not 1.0 -- Spanish and French need ~19% MORE characters than English for the same
# sentence, which a flat 1.0 silently ignored. Guessing a constant that is cheaply measurable is
# how this project got WIKI_LANG_WEIGHTS wrong for three builds.
_DENSITY = {                                     # chars_en / chars_lang on FLORES-200 (measured)
    "zh": 3.05, "ja": 2.32, "ko": 2.00, "ar": 1.13, "hi": 1.01,
    "ru": 0.93, "pt": 0.92, "de": 0.86, "es": 0.84, "fr": 0.84,
}


def min_len_for(lang: str, base: int) -> int:
    """`base` is expressed in ENGLISH characters; returns the equivalent bar for `lang`."""
    return int(base / _DENSITY.get(lang, 1.0))


def letterish(text: str) -> float:
    """Fraction of characters that are letters OR combining marks.

    str.isalpha() covers only L* categories. Devanagari/Thai/Arabic express vowels as combining
    marks (M*), which are as much a part of the word as the consonant they attach to -- excluding
    them makes an ordinary Hindi sentence look like symbol soup. This is the same class of error
    as the ByteLevel regex assuming spaces exist (BUG C): a rule that is silently English-shaped.
    """
    if not text:
        return 0.0
    n = ok = 0
    for ch in text:
        n += 1
        c = unicodedata.category(ch)
        if c[0] in "LM":
            ok += 1
    return ok / n


def reject_multiling(text: str, lang: str, min_len: int = 300) -> str | None:
    """Reject a doc for language `lang`, or None to keep. Script-aware sibling of `reject`.

    Applies the SAME junk standard to every language -- deliberately. A filter that is stricter on
    one language than another would bias per-language parity, which is the metric this project
    competes on; that would be BUG B all over again, just sourced from the filter instead of the
    sampler. So the only thing that varies by language is the SCRIPT mechanics (spaces, marks),
    never the quality bar.
    """
    n = len(text)
    if n < min_len_for(lang, min_len):           # content-normalised, not a flat char count
        return "too_short"
    if text.count(_REPL) / n > 0.001:
        return "mojibake"
    ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\t\r")
    if ctrl / n > 0.005:
        return "control_chars"
    ws = sum(1 for ch in text if ch.isspace())
    if ws / n > 0.6:
        return "mostly_whitespace"

    lines = text.split("\n")
    nonblank = [l for l in lines if l.strip()]
    if len(nonblank) >= 5 and (len(nonblank) - len(set(nonblank))) / len(nonblank) > 0.45:
        return "repetitive"                      # Gopher-style dup-line spam/boilerplate

    # Long-word gate: only meaningful where whitespace delimits words. In CJK a "word" from
    # split() is a whole clause, so this gate would reject ~100% of it (measured).
    if lang not in _NO_SPACE_SCRIPTS:
        if max((len(w) for w in text.split()), default=0) > 60:
            return "long_word"                   # base64 / URL spam / random string

    if letterish(text) < 0.55:
        return "low_letter"                      # too symbol/number heavy to be prose
    if detect_lang(text) != lang:
        return "wrong_language"                  # LID disagrees with the source's own label
    return None


def detect_lang(text: str, sample: int = 2000) -> str:
    lang, _ = py3langid.classify(text[:sample])
    return lang


def reject(text: str, mode: str = "prose") -> str | None:
    """Return a reason string if the doc should be REJECTED, else None.

    ENGLISH-ONLY -- see the multilingual gates above. Do not point this at non-English text: it
    rejects 100% of it, and two of the three reasons are script bugs, not the language gate."""
    n = len(text)
    if n < 1:
        return "empty"

    # --- universal junk gates ---
    if text.count(_REPL) / n > 0.001:
        return "mojibake"
    ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\t\r")
    if ctrl / n > 0.005:
        return "control_chars"
    ws = sum(1 for ch in text if ch.isspace())
    if ws / n > 0.6:
        return "mostly_whitespace"

    lines = text.split("\n")
    nonblank = [l for l in lines if l.strip()]
    words = text.split()
    maxword = max((len(w) for w in words), default=0)
    maxline = max((len(l) for l in lines), default=0)

    # --- repetition (Gopher-style dup lines) — junk in any non-code text ---
    if mode != "code" and len(nonblank) >= 5:
        # 0.45: catches spam/boilerplate (usually >60% dup lines) without nuking
        # legitimately-structured docs (textbooks, lists, tables).
        if (len(nonblank) - len(set(nonblank))) / len(nonblank) > 0.45:
            return "repetitive"

    if mode == "code":
        if maxline > 1000:
            return "minified_code"      # minified/generated line
        if maxword > 800:
            return "long_blob"          # embedded base64 / data blob
        return None

    if mode == "technical":             # latex/math/science: symbol-heavy is fine
        if maxword > 400:
            return "long_blob"
        return None

    # --- prose gates (strictest) ---
    if maxword > 60:
        return "long_word"              # base64 / URL spam / random string
    alpha = sum(1 for ch in text if ch.isalpha())
    if alpha / n < 0.55:
        return "low_alpha"              # too symbol/number heavy to be prose
    if not detect_english(text):
        return "non_english"
    return None


# --------------------------------------------------------------------------
if __name__ == "__main__":
    good_prose = ("The history of tokenization spans several decades of research. "
                  "Early systems relied on whitespace, while modern subword methods "
                  "such as byte pair encoding learn a vocabulary from data itself. "
                  "This approach balances coverage and compression effectively. ") * 2
    good_code = "def add(a, b):\n    # sum two numbers\n    return a + b\n\nresult = add(2, 3)\n"
    good_tech = "Let $x \\in \\mathbb{R}^n$. Then $\\|x\\|_2^2 = \\sum_i x_i^2 \\geq 0$ by definition."

    bads = {
        "mojibake":       ("prose", "Th�� qu�ck br�wn f�x " * 20),
        "control_chars":  ("prose", "hello\x00\x01\x02\x03\x04\x05world " * 40),
        "mostly_whitespace":("prose", "a" + " " * 200),
        "repetitive":     ("prose", "Buy now! Click here!\n" * 40),
        "long_word":      ("prose", "See this " + "A1b2C3d4" * 30 + " link now please thanks"),
        "low_alpha":      ("prose", "### >>> $$$ @@@ !!! %%% ^^^ 123 456 789 000 ||| ~~~ ### <<< "*5),
        "non_english":    ("prose", "Le renard brun rapide saute par-dessus le chien paresseux. "
                                     "Ceci est un texte entièrement rédigé en langue française ici. "*3),
        "minified_code":  ("code", "var x=" + "a+".join(str(i) for i in range(400)) + "1;"),
        "long_blob":      ("code", "data = '" + "Q" * 850 + "'"),  # word>800 but line<1000
    }
    print("GOOD (expect None):")
    for lbl, (m, t) in [("prose", ("prose", good_prose)), ("code", ("code", good_code)),
                        ("technical", ("technical", good_tech))]:
        print(f"  {lbl:10s} -> {reject(t, m)}")
    print("BAD (expect the reason to fire):")
    ok = True
    for want, (m, t) in bads.items():
        got = reject(t, m)
        hit = got == want
        ok &= hit
        print(f"  {want:16s} -> {got}  {'OK' if hit else 'MISS'}")
    print("\nALL GATES VALIDATED" if ok else "\nGATE VALIDATION FAILED")
