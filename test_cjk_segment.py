#!/usr/bin/env python3
"""Self-test for cjk_segment.py -- losslessness is the hard requirement (see module docstring's
"CRITICAL, MEASURED REQUIREMENT" section). Every check here must pass before this is wired into
the real pipeline. Run: python test_cjk_segment.py"""
import glob
from cjk_segment import segment_text, segment_zh, segment_ja, segment_cjk, strip_segmentation, _ZWSP

def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    return cond

ok = True

# 1. Basic round-trip on synthetic zh/ja/mixed/plain text
for label, t in [
    ("zh", "我们将于本周五在北京举行一次重要的国际会议讨论人工智能的未来发展方向"),
    ("ja", "私たちは今週金曜日に東京で人工知能の未来について話し合う重要な国際会議を開催します"),
    ("mixed zh+latin", "hello 你好世界 world 123"),
    ("mixed ja+latin", "hello 東京タワー world"),
    ("plain ascii", "the quick brown fox jumps over the lazy dog"),
    ("empty", ""),
    ("punctuation-heavy zh", "你好，世界！这是一个测试。"),
]:
    seg = segment_text(t)
    back = strip_segmentation(seg)
    ok &= check(f"round-trip exact: {label!r}", back == t)

# 2. THE hard case: text that ALREADY contains a real U+200B (measured: 10/1690 eval docs have
# this). A naive strip would silently delete it -- must round-trip exactly.
already_has_zwsp = f"hello{_ZWSP}world 你好{_ZWSP}世界"
seg = segment_text(already_has_zwsp)
back = strip_segmentation(seg)
ok &= check(f"round-trip with PRE-EXISTING U+200B: {already_has_zwsp!r}", back == already_has_zwsp)
ok &= check("escape marker present in segmented text", "<|zwsp|>" in seg)

# 3. Real eval corpus: round-trip EVERY doc that contains a real U+200B (the actual live-risk set)
hit = 0
for f in glob.glob("data_eval/*/*.txt") + glob.glob("data_eval_web/*/*.txt"):
    t = open(f, encoding="utf-8").read()
    if _ZWSP in t:
        hit += 1
        back = strip_segmentation(segment_text(t))
        ok &= check(f"real corpus doc round-trip: {f}", back == t)
print(f"  ({hit} real docs with pre-existing U+200B checked)")

# 4. segment_cjk with explicit (possibly wrong-for-the-text) language tag still round-trips --
# it must never LOSE information even if the tag is imprecise, only maybe segment sub-optimally
for lang, t in [("zh", "你好世界"), ("ja", "こんにちは世界"), ("ko", "안녕하세요"), ("en", "hello")]:
    back = strip_segmentation(segment_cjk(t, lang))
    ok &= check(f"segment_cjk round-trip lang={lang}", back == t)

# 5. Determinism -- gather-time reproducibility depends on this (README §5: re-gathering with the
# same env must reproduce the corpus byte-for-byte)
t = "我们将于本周五在北京举行一次重要的国际会议"
ok &= check("segment_zh deterministic across calls", segment_zh(t) == segment_zh(t))
t2 = "私たちは今週金曜日に東京で会議を開催します"
ok &= check("segment_ja deterministic across calls", segment_ja(t2) == segment_ja(t2))

print("\n" + ("ALL PASS" if ok else "SOME FAILED -- DO NOT WIRE THIS IN"))
import sys
sys.exit(0 if ok else 1)
