"""Step 03 — Token embedding + sinusoidal positional encoding, Ch2.

Why positional encoding matters: a transformer is permutation-equivariant by
default. Without position info, "dog bites man" and "man bites dog" look
identical to the model. Position encoding fixes this by adding a fixed
pattern that's a function of the index.

Run:
    python embed.py
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
from pathlib import Path

CORPUS_PATH = Path(__file__).parent.parent / "assets" / "the_verdict.txt"
D_MODEL = 64
MAX_LEN = 128


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Standard Vaswani-style encoding. Shape: (max_len, d_model)."""
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


if __name__ == "__main__":
    corpus = CORPUS_PATH.read_text()
    words = corpus.split()[:200]  # first 200 words
    vocab = {w: i for i, w in enumerate(sorted(set(words)))}
    token_ids = torch.tensor([vocab[w] for w in words], dtype=torch.long).unsqueeze(0)  # (1, T)

    T = token_ids.size(1)
    tok_emb = nn.Embedding(len(vocab), D_MODEL)
    pos_enc = sinusoidal_positional_encoding(max(MAX_LEN, T), D_MODEL)

    # Combine: token embedding + positional encoding
    x = tok_emb(token_ids) + pos_enc[:T].unsqueeze(0)

    print(f"[step_03] vocab size: {len(vocab)}")
    print(f"[step_03] token_ids shape: {tuple(token_ids.shape)}")
    print(f"[step_03] token_emb shape: {tuple(tok_emb.weight.shape)}")
    print(f"[step_03] positional_enc shape: {tuple(pos_enc.shape)}")
    print(f"[step_03] combined (token + pos) shape: {tuple(x.shape)}")
    print(f"\n[step_03] sample first 5 token ids: {token_ids[0, :5].tolist()}")
    print(f"[step_03] sample first 5 embeddings (token-only) shape: {tuple(tok_emb(token_ids[0, :5]).shape)}")
    print(f"[step_03] sample positional enc for position 0 (first 8 dims): {pos_enc[0, :8].tolist()}")
    print(f"[step_03] sample positional enc for position 10 (first 8 dims): {pos_enc[10, :8].tolist()}")
    print(f"\n[step_03] KEY: without positional encoding, every position would get the same 'location' signal.")
    print(f"[step_03] This is the original 2017 Transformer paper design. Modern LLMs use RoPE / ALiBi.")

    # A small visual sanity check: PE[0] vs PE[50] should look very different
    cos_sim = torch.nn.functional.cosine_similarity(pos_enc[0:1], pos_enc[50:51])
    print(f"\n[step_03] cosine_sim(PE[0], PE[50]) = {cos_sim.item():.4f}  (low = good, very different positions)")
