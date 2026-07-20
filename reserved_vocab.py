#!/usr/bin/env python3
"""Native reserved special tokens -- make CFG.GHOST_RESERVE real.

THE BUG THIS FIXES. dictionary_config declares GHOST_RESERVE=500 and MERGE_TARGET
(= VOCAB_SIZE - BYTE_VOCAB - NUM_SPECIALS - GHOST_RESERVE), and model_init_hooks.py:17
computes `ghost_start = VOCAB_SIZE - GHOST_RESERVE` = 97804 and overwrites every embedding
from there up, believing those ids are unused. But train_dictionary.py passes --vocab 98304
straight to BpeTrainer and never consults MERGE_TARGET, so nothing is reserved:

  CFG.MERGE_TARGET  97538          v2 actual merges  98038   (exactly 500 too many)

Measured on v2: ids 97804..98303 hold ordinary merge tokens -- 'Ġcheerleading', 'Ġketamine',
'Ġpecans', 'quantile', 'DXVECTOR' -- and 337 of those 500 ids FIRE on real train text
(1,864 hits in a 2-shard sample). harden_hydra_embeddings() would initialise all 337 real
word embeddings to one identical mean vector, and the owner has zero free slots for future
special tokens. The tokenizer and the model-side code disagree about the vocab layout.

THE FIX. Train merges only up to VOCAB_SIZE - GHOST_RESERVE, then append the reserve, so
the final layout is exactly what model_init_hooks already assumes:

  [0, 10)          specials
  [10, 266)        byte alphabet
  [266, 97804)     learned merges
  [97804, 98304)   reserved  <- genuinely unused, safe to overwrite/rename

NAMING. Llama-3 convention, matching the repo's existing specials (<|begin_of_text|>,
<|eot_id|>, ...). Deliberately generic: a reserved slot's whole point is that a role (FIM,
tool-call, think-start) can be assigned LATER by renaming the slot at a fixed id with no
retrain. Committing to names now would buy nothing and give up that option.

Vocab stays at exactly 98,304 -- the owner-fixed size is not changed.
"""
from dictionary_config import CFG

RESERVED = tuple(f"<|reserved_special_token_{i}|>" for i in range(CFG.GHOST_RESERVE))

# NOTE if the 120k arm ever ships: CFG.VOCAB_SIZE must be updated to 122880 alongside it.
# model_init_hooks.py derives ghost_start = CFG.VOCAB_SIZE - CFG.GHOST_RESERVE, so a 122880
# tokenizer with CFG still saying 98304 would put ghost_start at 97804 -- back inside the
# learned merges, which is exactly BUG 2 all over again. verify() below catches it.


def merge_vocab_target():
    """vocab_size to hand the TRAINER, so specials+bytes+merges stop short of the reserve."""
    return CFG.VOCAB_SIZE - CFG.GHOST_RESERVE


def add_reserved(tok):
    """Append the reserve to a trained tokenizer -> final size is exactly CFG.VOCAB_SIZE."""
    added = tok.add_special_tokens(list(RESERVED))
    return added


def verify(tok, log=print):
    """Assert the shipped layout matches what model_init_hooks.py assumes. Returns bool."""
    v = tok.get_vocab()
    inv = {i: s for s, i in v.items()}
    size = tok.get_vocab_size()
    ghost_start = CFG.VOCAB_SIZE - CFG.GHOST_RESERVE
    ok = True

    if size != CFG.VOCAB_SIZE:
        log(f"  FAIL vocab size {size} != {CFG.VOCAB_SIZE}"); ok = False
    for i, s in enumerate(CFG.SPECIAL_TOKENS):
        if inv.get(i) != s:
            log(f"  FAIL id {i} = {inv.get(i)!r}, expected special {s!r}"); ok = False
    n_res = sum(1 for i in range(ghost_start, CFG.VOCAB_SIZE)
                if str(inv.get(i, "")).startswith("<|reserved_special_token_"))
    if n_res != CFG.GHOST_RESERVE:
        log(f"  FAIL reserved tail: {n_res}/{CFG.GHOST_RESERVE} ids in "
            f"[{ghost_start},{CFG.VOCAB_SIZE}) are reserved tokens"); ok = False
    else:
        log(f"  OK  reserved tail [{ghost_start},{CFG.VOCAB_SIZE}) = {n_res} reserved tokens")
        log(f"  OK  model_init_hooks ghost_start={ghost_start} now points at real reserve")
    return ok
