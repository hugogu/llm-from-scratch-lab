"""Step 04 — Simplified self-attention (no scaling, no mask), Ch3.1.

This is the "look how attention is just weighted average" version.
No trainable params — weights are random, then we visualize what they
happen to highlight.

Run:
    python attention.py
"""
from __future__ import annotations
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

D_MODEL = 4  # tiny so we can print and reason about the matrix
WORDS = ["The", "cat", "sat", "on", "the", "mat"]


class SimpleAttention:
    """No scaling, no softmax, no masking. Just (Q @ K.T)."""
    def __init__(self, d_model: int):
        torch.manual_seed(0)
        self.W_q = torch.randn(d_model, d_model)
        self.W_k = torch.randn(d_model, d_model)
        self.W_v = torch.randn(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (T, d_model)
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v
        scores = Q @ K.T          # (T, T) raw scores (no scaling, no softmax)
        weights = scores           # "weights" without softmax are not a probability dist
        out = weights @ V         # weighted sum of values
        return out, weights


def plot_attention(weights: torch.Tensor, words: list[str], out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(weights.detach().numpy(), cmap="viridis")
    ax.set_xticks(range(len(words)))
    ax.set_yticks(range(len(words)))
    ax.set_xticklabels(words)
    ax.set_yticklabels(words)
    ax.set_xlabel("Key (attended-to)")
    ax.set_ylabel("Query (from)")
    for i in range(len(words)):
        for j in range(len(words)):
            ax.text(j, i, f"{weights[i, j].item():.1f}", ha="center", va="center",
                    color="white" if weights[i, j].item() < weights.max().item() * 0.7 else "black", fontsize=8)
    plt.colorbar(im)
    plt.title("simplified attention (raw scores, no softmax)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"[step_04] saved heatmap to {out_path}")


if __name__ == "__main__":
    # Build embeddings: (T, d_model). Use random but reproducible.
    torch.manual_seed(42)
    x = torch.randn(len(WORDS), D_MODEL)

    attn = SimpleAttention(D_MODEL)
    out, weights = attn.forward(x)
    print(f"[step_04] input shape: {tuple(x.shape)}")
    print(f"[step_04] scores shape: {tuple(weights.shape)}  (T x T)")
    print(f"[step_04] output shape: {tuple(out.shape)}")
    print(f"\n[step_04] score matrix (raw, before softmax):")
    print(weights.detach().numpy().round(2))

    out_path = Path(__file__).parent / "attention_v1.png"
    plot_attention(weights, WORDS, out_path)
    print("\n[step_04] KEY INSIGHT: scores are NOT a probability distribution (no softmax).")
    print("[step_04] Without softmax, weights can be negative, unbounded.")
    print("[step_04] Without 1/sqrt(d) scaling, scores blow up with bigger d_model.")
    print("[step_04] Both fixes land in step 05.")
