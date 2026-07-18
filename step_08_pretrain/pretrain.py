"""Step 08 — Pre-train a mini-GPT on The Verdict, Ch5.

Full pipeline in one file:
- Load corpus + char-level tokenize (cheap, simple — for speed on CPU)
- Build a 4-layer / 4-head / d_model=128 GPT (~1.2M params)
- Train ~50 steps with AdamW
- Print loss curve + generate text

Run:
    python pretrain.py
"""
from __future__ import annotations
import math
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORPUS_PATH = Path(__file__).parent.parent / "assets" / "the_verdict.txt"

D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
MAX_LEN = 64
BATCH = 16
LR = 3e-4
STEPS = 60
LOG_EVERY = 5


# ===== components (similar to step_07) =====
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        return self.gamma * (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + self.eps) + self.beta


class CausalMHA(nn.Module):
    def __init__(self, d, h, max_len):
        super().__init__()
        self.h, self.d_head = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.register_buffer("mask", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1))

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.h, self.d_head).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv.unbind(0)
        scores = (Q @ K.transpose(-1, -2)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(self.mask[:T, :T].unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return self.o((attn @ V).transpose(1, 2).contiguous().view(B, T, -1))


class Block(nn.Module):
    def __init__(self, d, h, max_len):
        super().__init__()
        self.ln1, self.ln2 = LayerNorm(d), LayerNorm(d)
        self.attn = CausalMHA(d, h, max_len)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab, d, h, n_layers, max_len):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, h, max_len) for _ in range(n_layers)])
        self.ln_f = LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len

    def forward(self, idx):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        return self.head(x)


def encode(s: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in s if c in stoi]


def decode(ids: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[i] for i in ids)


def generate(model: MiniGPT, prompt_ids: list[int], max_new: int = 200, temperature: float = 0.9) -> list[int]:
    model.eval()
    out = list(prompt_ids)
    for _ in range(max_new):
        ctx = out[-model.max_len:]
        logits = model(torch.tensor([ctx]))[0, -1] / temperature
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).item()
        out.append(nxt)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    text = CORPUS_PATH.read_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    print(f"[step_08] corpus chars: {len(text)}, vocab: {len(chars)}")

    # sliding window dataset: input = tokens[i:i+T], target = tokens[i+1:i+T+1]
    def make_data_loader(data: torch.Tensor, batch: int = BATCH):
        """Returns a function that yields (x, y) random batches for training.

        x: tokens[i:i+MAX_LEN]
        y: tokens[i+1:i+MAX_LEN+1]   (shifted by 1 — next-token prediction)
        """
        def loader():
            ix = torch.randint(len(data) - MAX_LEN - 1, (batch,))
            x = torch.stack([data[i:i + MAX_LEN] for i in ix])
            y = torch.stack([data[i + 1:i + MAX_LEN + 1] for i in ix])
            return x, y
        return loader

    model = MiniGPT(len(chars), D_MODEL, N_HEADS, N_LAYERS, MAX_LEN)
    print(f"[step_08] model params: {sum(p.numel() for p in model.parameters()):,}")

    data_loader = make_data_loader(data)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    losses = []
    t0 = time.time()
    for step in range(STEPS):
        x, y = data_loader()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, len(chars)), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if step % LOG_EVERY == 0 or step == STEPS - 1:
            elapsed = time.time() - t0
            print(f"[step_08] step {step:3d}/{STEPS}  loss={loss.item():.4f}  elapsed={elapsed:.1f}s")

    # Plot loss curve
    out = Path(__file__).parent / "loss_curve.png"
    plt.figure(figsize=(7, 4))
    plt.plot(losses, marker='o', markersize=3)
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss")
    plt.title(f"MiniGPT pretrain on The Verdict ({sum(p.numel() for p in model.parameters()):,} params)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print(f"\n[step_08] loss curve saved to {out}")

    # Generate sample
    prompt = "She "
    prompt_ids = encode(prompt, stoi)
    sample = decode(generate(model, prompt_ids, max_new=120), itos)
    print(f"\n[step_08] sample (prompt={prompt!r}):")
    print(f"  {sample[:200]}")
    print(f"\n[step_08] full pretrain loop ran in {time.time() - t0:.1f}s on CPU")
    print(f"[step_08] next: step_09_experiment_zoo runs ablations on top of THIS baseline")
