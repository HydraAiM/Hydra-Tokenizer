#!/usr/bin/env python3
"""Unit tests for benchmark_rigorous.py key functions.

benchmark_rigorous.py has no __main__ guard and runs the full benchmark at import,
so we CANNOT import from it. Instead we copy the pure functions under test here,
with their exact implementations, verified against the source at 2026-07-19.

The copy rule: if you update one, update the other. A drift between these tests
and the real functions defeats their purpose.
"""

import math
import random
import unittest

# ── content_len (exact copy from benchmark_rigorous.py lines 164-165) ──────────
# Stub tokenizer with is_ours flag so we can test both paths
class _StubTok:
    def __init__(self, is_ours):
        self.is_ours = is_ours

_ID_IND, _ID_DED = 2, 3  # same as benchmark_rigorous's ID_IND/ID_DED from structural_preprocess

def content_len(tk, ids):
    """exact copy of benchmark_rigorous.py's content_len (lines 164-165)"""
    return sum(1 for x in ids if x not in (_ID_IND, _ID_DED)) if tk.is_ours else len(ids)


# ── gini (exact copy from benchmark_rigorous.py lines 395-397) ─────────────────
def gini(xs):
    """exact copy of the per-language gini in benchmark_rigorous.py"""
    xs = sorted(xs)
    n = len(xs)
    return sum((2 * i - n + 1) * x for i, x in enumerate(xs)) / (n * sum(xs)) if n and sum(xs) else 0.0


# ── _renyi (exact copy from benchmark_rigorous.py lines 202-206) ──────────────
def _renyi(counts, vsize, alpha=2.5):
    """exact copy of benchmark_rigorous.py's _renyi"""
    tot = sum(counts.values())
    if not tot:
        return 0.0, 0.0
    Hh = 1.0 / (1 - alpha) * math.log2(sum((c / tot) ** alpha for c in counts.values()))
    return Hh, (Hh / math.log2(vsize) if vsize > 1 else 0.0)


# ── _strip_leading_ws_artifact (exact copy, added 2026-07-20 to fix the Phi3
#    whole_word=0.0 bug -- see benchmark_rigorous.py's own docstring for the mechanism) ──
class _StubDecTok:
    def __init__(self, decoded_by_id):
        self._d = decoded_by_id
    def dec_fn(self, i):
        return self._d[i]

def _strip_leading_ws_artifact(tk, ids):
    """exact copy of benchmark_rigorous.py's _strip_leading_ws_artifact"""
    if len(ids) < 2:
        return ids
    try:
        first = tk.dec_fn(ids[0])
    except Exception:
        return ids
    return ids[1:] if first.strip() == "" else ids


# ── space_delimited (exact copy from benchmark_rigorous.py lines 81-88) ────────
import re
_NO_SPACE_RE = re.compile(
    r"[一-鿿㐀-䶿"      # Han
    r"぀-ゟ゠-ヿ"       # Hiragana / Katakana
    r"฀-๿"                    # Thai
    r"가-힯]"                   # Hangul syllables
)
def space_delimited(w):
    """exact copy of benchmark_rigorous.py's space_delimited"""
    return not _NO_SPACE_RE.search(w)


# ── paired_bootstrap_delta (exact copy from benchmark_rigorous.py) ────────────
def paired_bootstrap_delta(doc_cache_a, doc_cache_b, n=10000, alpha=0.05):
    if not doc_cache_a or not doc_cache_b:
        return None
    if doc_cache_a.keys() != doc_cache_b.keys():
        return None
    for dom in doc_cache_a:
        if len(doc_cache_a[dom]) != len(doc_cache_b[dom]):
            return None
    rng = random.Random(1)
    vals = []
    for _ in range(n):
        tot_a = tot_b = tot_ch = 0
        for dom in doc_cache_a:
            if not doc_cache_a[dom]:
                continue
            n_docs = len(doc_cache_a[dom])
            for idx in rng.choices(range(n_docs), k=n_docs):
                c_a, ch = doc_cache_a[dom][idx]
                c_b, _ = doc_cache_b[dom][idx]
                tot_a += c_a
                tot_b += c_b
                tot_ch += ch
        if tot_ch:
            vals.append((tot_a - tot_b) / tot_ch * 1000)
    if not vals:
        return None
    vals.sort()
    return {
        "delta_lo": vals[int(n * alpha)],
        "delta_hi": vals[int(n * (1 - alpha))],
        "delta_point": sum(vals) / len(vals),
        "n": n,
    }


class TestContentLen(unittest.TestCase):
    """Golden-vector test for content_len"""

    def test_ours_filters_structural(self):
        tok = _StubTok(is_ours=True)
        # ids: [1, 2(INDENT), 3(DEDENT), 4, 5(INDENT), 6, 7(DEDENT)]
        # INDENT=2, DEDENT=3 — content ids are 1, 4, 6 = 3
        ids = [1, _ID_IND, _ID_DED, 4, _ID_IND, 6, _ID_DED]
        self.assertEqual(content_len(tok, ids), 3,
                         "Hydra content_len must exclude indent/dedent")

    def test_ours_all_structural(self):
        tok = _StubTok(is_ours=True)
        ids = [_ID_IND, _ID_DED, _ID_IND]
        self.assertEqual(content_len(tok, ids), 0,
                         "only structural tokens → 0 content tokens")

    def test_ours_empty_ids(self):
        tok = _StubTok(is_ours=True)
        self.assertEqual(content_len(tok, []), 0, "empty ids → 0")

    def test_not_ours_counts_all(self):
        tok = _StubTok(is_ours=False)
        ids = [1, 2, 3, 4, 5]
        self.assertEqual(content_len(tok, ids), 5,
                         "non-Hydra tokenizer counts ALL ids")

    def test_not_ours_empty(self):
        tok = _StubTok(is_ours=False)
        self.assertEqual(content_len(tok, []), 0)

    def test_not_ours_any_id(self):
        """non-ours doesn't know about structural tokens, counts them as content"""
        tok = _StubTok(is_ours=False)
        ids = [1, _ID_IND, _ID_DED, 5]
        self.assertEqual(content_len(tok, ids), 4,
                         "non-Hydra has no concept of structural tokens")


class TestGini(unittest.TestCase):
    """Golden-vector test for gini — also tests invariance (order independence)"""

    def setUp(self):
        # Hand-computed for [10, 20, 30]:
        # xs sorted = [10, 20, 30], n=3
        # i=0: (2*0-3+1)*10 = (-2)*10 = -20
        # i=1: (2*1-3+1)*20 = 0*20 = 0
        # i=2: (2*2-3+1)*30 = 2*30 = 60
        # sum = 40, n*sum(xs) = 3*60 = 180
        # gini = 40/180 ≈ 0.2222
        self.expected_10_20_30 = 40 / 180

    def test_golden_vector_three_values(self):
        self.assertAlmostEqual(gini([10, 20, 30]),
                               self.expected_10_20_30, places=12)

    def test_invariance_different_order(self):
        """gini must be order-independent"""
        vals = [10, 20, 30]
        v1 = gini(vals)
        v2 = gini([30, 10, 20])
        v3 = gini([20, 30, 10])
        self.assertAlmostEqual(v1, v2, places=12)
        self.assertAlmostEqual(v1, v3, places=12)

    def test_perfect_equality(self):
        """all equal → Gini = 0"""
        self.assertEqual(gini([5, 5, 5, 5]), 0.0)

    def test_two_values_unequal(self):
        """two values [0, 100] → Gini = 0.5"""
        self.assertAlmostEqual(gini([0, 100]), 0.5, places=12)

    def test_single_value(self):
        self.assertEqual(gini([42]), 0.0)

    def test_empty(self):
        self.assertEqual(gini([]), 0.0)

    def test_zero_sum(self):
        self.assertEqual(gini([0, 0, 0]), 0.0)

    def test_negative_values(self):
        """Negative values are not realistic (tok/1k is always positive), but gini
        should not crash. Sum=0 -> denominator 0 -> returns 0.0."""
        self.assertEqual(gini([-10, 0, 10]), 0.0,
                         "zero-sum input returns 0.0 (no valid gini)")


class TestRenyi(unittest.TestCase):
    """Golden-vector test for _renyi"""

    def test_two_equal_tokens(self):
        """Two tokens with equal counts: H ≈ 1.0, eff depends on vsize"""
        H, eff = _renyi({0: 1, 1: 1}, vsize=2, alpha=2.5)
        # Both have p=0.5, sum(p^2.5) = 2 * 0.5^2.5 = 2 * 0.17677 = 0.35355
        # H = 1/(1-2.5) * log2(0.35355) = -1/1.5 * (-1.5) = 1.0
        self.assertAlmostEqual(H, 1.0, places=5)
        self.assertAlmostEqual(eff, 1.0, places=5)

    def test_skewed(self):
        """One dominant token: H < 1.0"""
        H, eff = _renyi({0: 99, 1: 1}, vsize=128, alpha=2.5)
        self.assertLess(H, 1.0, "skewed → lower entropy")

    def test_large_vsize_penalty(self):
        """Large vocab size with few active tokens → low efficiency"""
        _, eff = _renyi({0: 50, 1: 50}, vsize=100000, alpha=2.5)
        self.assertLess(eff, 0.5)

    def test_tiny_vsize(self):
        """vsize=1 -> eff=0; single token with all mass -> H=0 (Renyi-alpha=2.5)"""
        H, eff = _renyi({0: 100}, vsize=1, alpha=2.5)
        self.assertEqual(H, 0.0,
                         "single token carries all probability mass -> H=0")
        self.assertEqual(eff, 0.0)

    def test_zero_counts(self):
        H, eff = _renyi({}, vsize=100)
        self.assertEqual(H, 0.0)
        self.assertEqual(eff, 0.0)


class TestSpaceDelimited(unittest.TestCase):
    """Script-awareness test — word-based metrics exclude non-space-delimited scripts"""

    def test_english(self):
        self.assertTrue(space_delimited("hello"))
        self.assertTrue(space_delimited("world"))

    def test_chinese(self):
        self.assertFalse(space_delimited("你好"))
        self.assertFalse(space_delimited("中国"))

    def test_japanese(self):
        self.assertFalse(space_delimited("東京"))
        self.assertFalse(space_delimited("こんにちは"))
        self.assertFalse(space_delimited("カタカナ"))

    def test_korean(self):
        self.assertFalse(space_delimited("한글"))
        self.assertFalse(space_delimited("서울"))

    def test_thai(self):
        self.assertFalse(space_delimited("สวัสดี"))

    def test_mixed_scripts(self):
        self.assertFalse(space_delimited("hello你好"))
        self.assertFalse(space_delimited("東京tower"))


class TestPairedBootstrapDelta(unittest.TestCase):
    """Invariance test + fallback test for paired_bootstrap_delta"""

    def setUp(self):
        # Two builds on the same 3-domain eval, 2 docs each
        self.cache_a = {
            "wiki": [(50, 200), (60, 220)],     # tok=50,60 chars=200,220
            "code": [(30, 150), (40, 180)],
            "web": [(70, 300), (80, 320)],
        }
        # Build b: slightly worse compression (more tokens for same chars)
        self.cache_b = {
            "wiki": [(55, 200), (65, 220)],
            "code": [(35, 150), (45, 180)],
            "web": [(75, 300), (85, 320)],
        }

    def test_returns_dict(self):
        result = paired_bootstrap_delta(self.cache_a, self.cache_b)
        self.assertIsNotNone(result)
        self.assertIn("delta_lo", result)
        self.assertIn("delta_hi", result)
        self.assertIn("delta_point", result)
        self.assertIn("n", result)

    def test_delta_is_negative(self):
        """Build a compresses better (fewer tokens) → a-b is negative"""
        result = paired_bootstrap_delta(self.cache_a, self.cache_b)
        self.assertIsNotNone(result)
        self.assertGreater(result["n"], 0, "n must be positive")
        self.assertLess(result["delta_hi"], 0, "a-b should be negative when a is better")

    def test_fallbacks_on_empty_cache(self):
        self.assertIsNone(paired_bootstrap_delta({}, self.cache_a))
        self.assertIsNone(paired_bootstrap_delta(None, self.cache_a))

    def test_fallbacks_on_mismatched_domains(self):
        bad = {"wiki": [(50, 200)], "other": [(30, 100)]}
        self.assertIsNone(paired_bootstrap_delta(self.cache_a, bad))

    def test_fallbacks_on_mismatched_doc_count(self):
        bad = {"wiki": [(50, 200)], "code": [(30, 150)], "web": [(70, 300), (80, 320), (90, 400)]}
        # We need all domains with mismatched counts — the third domain has 3 vs 2
        full_a = {"wiki": [(50, 200)], "code": [(30, 150)], "web": [(70, 300), (80, 320)]}
        full_b = {"wiki": [(55, 200)], "code": [(35, 150)], "web": [(75, 300), (85, 320), (95, 400)]}
        self.assertIsNone(paired_bootstrap_delta(full_a, full_b),
                          "mismatched doc counts → None")


class TestStripLeadingWsArtifact(unittest.TestCase):
    def test_phi3_style_artifact_stripped(self):
        """Regression test for the found-2026-07-20 bug: Phi-3's fast tokenizer emits a
        standalone artifact token (real id 29871) before the word token when encoding an
        isolated ' '+word -- dec_fn (which calls tokenizer.decode(), verified against the real
        Phi-3-mini-4k-instruct tokenizer) renders it as '' (empty string), not literal '▁".
        Uninverted, this made whole_word score 0.0 for every single sampled word."""
        tk = _StubDecTok({29871: "", 22172: "hello"})
        self.assertEqual(_strip_leading_ws_artifact(tk, [29871, 22172]), [22172])

    def test_normal_tokenizer_unaffected(self):
        """A tokenizer whose first token already carries the word (the common case) must be
        left alone -- this fix must not change behavior for tokenizers that don't have the bug."""
        tk = _StubDecTok({100: "▁hello"})
        self.assertEqual(_strip_leading_ws_artifact(tk, [100]), [100])

    def test_genuine_multi_token_word_unaffected(self):
        """A word that genuinely fragments into multiple REAL subword tokens (none of them
        whitespace-only) must not lose its first token."""
        tk = _StubDecTok({1: "un", 2: "believ", 3: "able"})
        self.assertEqual(_strip_leading_ws_artifact(tk, [1, 2, 3]), [1, 2, 3])

    def test_single_token_never_stripped(self):
        tk = _StubDecTok({1: "▁"})  # even if it decodes whitespace-only, len<2 → no-op
        self.assertEqual(_strip_leading_ws_artifact(tk, [1]), [1])

    def test_dec_fn_exception_is_safe(self):
        class _Boom:
            def dec_fn(self, i):
                raise ValueError("boom")
        self.assertEqual(_strip_leading_ws_artifact(_Boom(), [1, 2]), [1, 2])


if __name__ == "__main__":
    unittest.main()