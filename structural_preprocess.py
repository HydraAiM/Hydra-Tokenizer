"""
Structural pre-processing (preprocess-inject architecture)
==========================================================
Replaces the un-serializable custom PreTokenizer. Structural signals are
injected as LITERAL special-token strings into the raw text BEFORE tokenization,
so the trained tokenizer is a STANDARD, fully-serializable ByteLevel BPE.

Losslessness: indentation whitespace is kept verbatim in the line content;
<|indent|>/<|dedent|> are redundant zero-content signals, and <|newline|>
stands in for '\n'. `strip_structural(decode(...))` reconstructs the original.

Pipeline contract:
  train/prep:  raw_text -> inject() -> tokenizer.encode()
  decode:      tokenizer.decode() -> strip_structural() -> original raw_text
"""
INDENT = "<|indent|>"
DEDENT = "<|dedent|>"
NEWLINE = "<|newline|>"


def indent_depth(line: str) -> int:
    depth = 0
    for ch in line:
        if ch == ' ':
            depth += 1
        elif ch == '\t':
            depth += 4
        else:
            break
    return depth


def inject(text: str) -> str:
    """Insert structural markers. Whitespace is preserved (lossless)."""
    lines = text.split('\n')
    out = []
    stack = [0]
    for i, line in enumerate(lines):
        depth = indent_depth(line)
        while stack and depth < stack[-1]:
            stack.pop()
            out.append(DEDENT)
        if depth > stack[-1]:
            stack.append(depth)
            out.append(INDENT)
        out.append(line)                      # keep original bytes verbatim
        if i != len(lines) - 1:
            out.append(NEWLINE)               # stands in for '\n'
    return "".join(out)


def strip_structural(decoded: str) -> str:
    """Inverse of inject(): reconstruct original text from a decoded string."""
    return decoded.replace(NEWLINE, "\n").replace(INDENT, "").replace(DEDENT, "")
