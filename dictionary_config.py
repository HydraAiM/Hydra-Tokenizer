from dataclasses import dataclass


@dataclass(frozen=True)
class HydraConfig:
    VOCAB_SIZE: int = 122_880  # 120k (120*1024): owner chose the 120k arm 2026-07-16 after
                               # v4 measured it better on every winnable metric on BOTH evals
                               # (this is the owner's stated ceiling — never exceed it).
                               # model_init_hooks derives ghost_start from this; a stale
                               # value points the embedding reserve at real merges (BUG 2).
                               # Was 98_304 (96k) through v4; 96k builds remain reproducible
                               # via train_dictionary.py --vocab 98304.
    BYTE_VOCAB: int = 256
    SPECIAL_TOKENS: tuple = (
        "<|begin_of_text|>", "<|end_of_text|>", "<|pad|>", "<|unk|>",
        "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
        "<|indent|>", "<|dedent|>", "<|newline|>",
    )
    GHOST_RESERVE: int = 500

    @property
    def NUM_SPECIALS(self) -> int: return len(self.SPECIAL_TOKENS)

    @property
    def MERGE_TARGET(self) -> int:
        return self.VOCAB_SIZE - self.BYTE_VOCAB - self.NUM_SPECIALS - self.GHOST_RESERVE

    MIN_FREQUENCY: int = 2
    # Pruning (marginal-compression vocab reduction) is DISABLED: the json
    # vocab-surgery in prune_dictionary.py leaves added_tokens inconsistent and
    # corrupts the tokenizer (fails-closed to raw). The raw ByteLevel BPE is
    # already strong; re-enable only after prune is reimplemented via the
    # tokenizers API (not json surgery) and re-validated. See memory.
    ENABLE_PRUNE: bool = False
    PRUNE_TARGET_RATIO: float = 0.95
    MAX_DECODE_BUFFER_BYTES: int = 1024


CFG = HydraConfig()
