"""Step 07 — Full transformer block, Ch4.

Pre-norm architecture:
    x = x + MultiHeadAttention(LayerNorm(x))
    x = x + MLP(LayerNorm(x))

Where MLP is two linear layers with GELU in between, expansion ratio 4x.

Run:
    python block.py
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int = 256):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_model // n_heads
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(0)
        qkv = self.W_qkv(x).view(T, 3, self.n_heads, self.d_head).permute(1, 2, 0, 3)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # each (H, T, d_head)
        scores = (Q @ K.transpose(-1, -2)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = (weights @ V).transpose(0, 1).contiguous().view(T, self.d_model)
        return self.W_o(out)


class MLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


if __name__ == "__main__":
    torch.manual_seed(0)
    BATCH, T, D_MODEL, N_HEADS = 2, 8, 64, 4
    x = torch.randn(T, D_MODEL)
    block = TransformerBlock(D_MODEL, N_HEADS)
    out = block(x)
    n_params = sum(p.numel() for p in block.parameters())
    print(f"[step_07] input shape:    {tuple(x.shape)}")
    print(f"[step_07] output shape:   {tuple(out.shape)}")
    print(f"[step_07] params/block:   {n_params:,}")
    print(f"[step_07] LayerNorm:      {sum(p.numel() for p in block.ln1.parameters()) + sum(p.numel() for p in block.ln2.parameters()):,}")
    print(f"[step_07] MultiHeadAttn:  {sum(p.numel() for p in block.attn.parameters()):,}")
    print(f"[step_07] MLP:            {sum(p.numel() for p in block.mlp.parameters()):,}")
    print(f"\n[step_07] forward pass successful: out.std()={out.std().item():.4f} (should be ~1.0)")
    print(f"[step_07] KEY: residual connections (the two '+ self.x') are what let deep stacks train.")
    print(f"[step_07] Without them, deep transformers are untrainable (vanishing gradients).")
