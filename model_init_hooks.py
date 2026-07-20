import torch
import torch.nn as nn
from dictionary_config import CFG


@torch.no_grad()
def harden_hydra_embeddings(model: nn.Module, tokenizer_vocab_size: int):
    """
    Initialize ghost tokens with the mean of all ACTUALLY TRAINED embeddings.
    """
    emb = model.get_input_embeddings()
    vocab_size_in_model = emb.weight.shape[0]

    special_count = CFG.NUM_SPECIALS
    byte_start = special_count
    byte_end = special_count + 256
    ghost_start = CFG.VOCAB_SIZE - CFG.GHOST_RESERVE
    actual_vocab_end = min(tokenizer_vocab_size, ghost_start)

    byte_embeds = emb.weight[byte_start:byte_end]
    byte_mean = byte_embeds.mean(dim=0)

    emb.weight[3] = byte_mean.clone()
    emb.weight[3].requires_grad = False

    trained_merge_start = byte_end
    trained_merge_end = actual_vocab_end

    if trained_merge_end > trained_merge_start:
        trained_embeds = emb.weight[trained_merge_start:trained_merge_end]
        semantic_mean = trained_embeds.mean(dim=0)
    else:
        semantic_mean = byte_mean.clone()

    for i in range(actual_vocab_end, vocab_size_in_model):
        emb.weight[i] = semantic_mean.clone()

    print(f"[HARDEN] Byte tokens: [{byte_start}, {byte_end})")
    print(f"[HARDEN] Trained merges: [{byte_end}, {actual_vocab_end})")
    print(f"[HARDEN] Ghost/unused: [{actual_vocab_end}, {vocab_size_in_model})")