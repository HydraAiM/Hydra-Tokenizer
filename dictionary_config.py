from dataclasses import dataclass


@dataclass(frozen=True)
class HydraConfig:
    VOCAB_SIZE: int = 92_160   # 90k (90*1024): reset 2026-07-20 after the multiling-dropped
                               # scope change (corpus_langs.py/gather_corpus_big.py) made the
                               # 120k ceiling's original justification (multilingual coverage at
                               # a fixed vocab) no longer apply -- the 120k arm was never compared
                               # against a vocab sweep under the NEW English/code/math mix. Owner
                               # directed a 50k-90k sweep (dictionary_out/quality_sweep_*k.json,
                               # run_vocab_sweep.sh) to find the right budget for this mix instead
                               # of carrying the old number over. Result: tok1k, whole_word, fert,
                               # and vocab_used were ALL monotonic favoring 90k across every point
                               # tested (50/60/70/80/90k), on both the primary eval and the
                               # web-register eval independently -- 50k-vs-90k tok1k gap confirmed
                               # outside bootstrap noise (CIs [251.7,257.1] vs [245.2,250.8], no
                               # overlap). HONEST CAVEAT: the trend never plateaued in-range, so
                               # 90k is the best of the TESTED points, not a confirmed peak --the
                               # owner capped the search at 90k, so it was not extended further.
                               # model_init_hooks derives ghost_start from this; a stale
                               # value points the embedding reserve at real merges (BUG 2).
                               # 120k (122_880) remains reproducible via --vocab 122880 for the
                               # OLD multilingual mix (data_raw_v11_multiling_backup_20260720);
                               # comparing it against this value would be cross-ruler nonsense
                               # (different data_eval, see run_build.sh BASE_EVAL history).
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
