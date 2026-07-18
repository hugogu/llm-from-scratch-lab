"""Shared model components for the experiment zoo.

Each experiment script imports MiniGPT / make_data_loader from step 08,
then modifies exactly ONE component (no scaling, no causal mask, RMSNorm
swap, head-count ablation, etc.) and trains a short comparison run.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma, self.beta, self.eps = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d)), eps
    def forward(self, x):
        return self.gamma * (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + self.eps) + self.beta


class RMSNorm(nn.Module):
    """RMSNorm — used by LLaMA-2/3, Mistral, etc. No mean-centering."""
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps
    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class CausalMHA(nn.Module):
    """Standard scaled multi-head causal attention. Pass use_scaling=False to ablate."""
    def __init__(self, d, h, max_len, use_mask=True, use_scaling=True):
        super().__init__()
        self.h, self.d_head, self.use_mask, self.use_scaling = h, d // h, use_mask, use_scaling
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1))

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.h, self.d_head).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv.unbind(0)
        scores = Q @ K.transpose(-1, -2)
        if self.use_scaling:
            scores = scores / math.sqrt(self.d_head)
        if self.use_mask:
            scores = scores.masked_fill(self.mask[:T, :T].unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return self.o((attn @ V).transpose(1, 2).contiguous().view(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d, h, max_len, attn_kwargs=None, norm_cls=LayerNorm):
        super().__init__()
        self.ln1, self.ln2 = norm_cls(d), norm_cls(d)
        self.attn = CausalMHA(d, h, max_len, **(attn_kwargs or {}))
        self.mlp = MLP(d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab, d=128, h=4, n_layers=4, max_len=64, attn_kwargs=None, norm_cls=LayerNorm):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, h, max_len, attn_kwargs, norm_cls) for _ in range(n_layers)])
        self.ln_f = LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len

    def forward(self, idx):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def char_tokenizer(text: str) -> tuple[list[int], dict[int, str]]:
    """Cheap char-level encoding for fast CPU experiments."""
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    return [stoi[c] for c in text if c in stoi], {i: c for i, c in enumerate(chars)}


def make_data_loader(data: torch.Tensor, batch: int):
    def loader():
        ix = torch.randint(len(data) - 64 - 1, (batch,))
        x = torch.stack([data[i:i + 64] for i in ix])
        y = torch.stack([data[i + 1:i + 65] for i in ix])
        return x, y
    return loader


def train_compare(
    build_model_fn,
    text: str,
    steps: int = 60,
    batch: int = 16,
    lr: float = 3e-4,
    label: str = "exp",
    max_len: int = 64,
    log_every: int = 10,
) -> tuple[list[float], str]:
    """Train one model. Returns (losses, generated_sample)."""
    torch.manual_seed(0)  # reproducible across experiments
    ids, itos = char_tokenizer(text)
    data = torch.tensor(ids, dtype=torch.long)
    model = build_model_fn(len(itos))
    loader = make_data_loader(data, batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    losses = []
    for step in range(steps):
        x, y = loader()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, len(itos)), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    # Generate sample
    model.eval()
    with torch.no_grad():
        prompt = "She "
        ctx = torch.tensor([[itos.get(c, 0) for c in prompt]])
        out = []
        for _ in range(80):
            logits = model(ctx[:, -max_len:])[0, -1] / 0.9
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1).item()
            out.append(nxt)
            ctx = torch.cat([ctx, torch.tensor([[nxt]])], dim=1)
    sample = prompt + "".join(itos[i] for i in out)
    return losses, sample
