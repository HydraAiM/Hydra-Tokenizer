"""
Unified Structural + ByteLevel PreTokenizer v1.11
=================================================
Architecture: Lossless. Structural tokens are zero-width signals.
Content (including ALL whitespace) is preserved via ByteLevel encoding.
"""
from tokenizers import PreTokenizer
from tokenizers.pre_tokenizers import PreTokenizedString
from typing import List, Tuple


def _bytes_to_unicode() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    chars = [chr(c) for c in cs]
    return dict(zip(bs, chars))


BYTE_TO_UNICODE = _bytes_to_unicode()


class UnifiedStructuralPreTokenizer(PreTokenizer):
    # Flaw #55 Fixed: Removed unused add_prefix_space parameter
    def __init__(self):
        pass

    def _encode_bytes_to_unicode(self, byte_seq: bytes) -> str:
        return "".join(BYTE_TO_UNICODE[b] for b in byte_seq)

    def _compute_indent_depth(self, line: str) -> int:
        depth = 0
        for char in line:
            if char == ' ':
                depth += 1
            elif char == '\t':
                depth += 4
            else:
                break
        return depth

    def pre_tokenize(self, pretok: PreTokenizedString) -> None:
        original = pretok.get_original_string()
        splits = self._compute_splits(original)
        pretok.split(lambda _idx, _normalized: splits)

    def _compute_splits(self, text: str) -> List[Tuple[str, Tuple[int, int]]]:
        lines = text.split('\n')
        out: List[Tuple[str, Tuple[int, int]]] = []
        indent_stack: List[int] = [0]
        byte_offset: int = 0

        for line_idx, line in enumerate(lines):
            is_last_line = (line_idx == len(lines) - 1)
            indent_depth = self._compute_indent_depth(line)

            # --- DEDENT: Zero-width signal ---
            while indent_stack and indent_depth < indent_stack[-1]:
                indent_stack.pop()
                out.append(("<|dedent|>", (byte_offset, byte_offset)))

            # --- INDENT: Zero-width signal ---
            if indent_depth > (indent_stack[-1] if indent_stack else 0):
                indent_stack.append(indent_depth)
                out.append(("<|indent|>", (byte_offset, byte_offset)))

            # --- CONTENT: Lossless emission of ENTIRE line (including whitespace) ---
            line_bytes = line.encode('utf-8')
            if line_bytes:
                mapped_line = self._encode_bytes_to_unicode(line_bytes)
                out.append((mapped_line, (byte_offset, byte_offset + len(line_bytes))))
                byte_offset += len(line_bytes)

            # --- NEWLINE: Consumes 1 byte ---
            if not is_last_line:
                out.append(("<|newline|>", (byte_offset, byte_offset + 1)))
                byte_offset += 1

        return out


def get_structural_pretokenizer():
    return UnifiedStructuralPreTokenizer()