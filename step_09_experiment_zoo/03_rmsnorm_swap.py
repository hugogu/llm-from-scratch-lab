"""03 — Swap LayerNorm for RMSNorm (LLaMA-2/3/Mistral style).

Hypothesis: RMSNorm trains slightly faster (no mean-centering, one less op)
and reaches similar final loss. Modern LLMs converge on RMSNorm for this reason.

Run: python 03_rmsnorm_swap.py
"""
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(__file__).parent))
from _model import MiniGPT, train_compare, RMSNorm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORPUS = Path(__file__).parent.parent / "assets" / "the_verdict.txt"


def build(vocab):
    return MiniGPT(vocab=vocab, norm_cls=RMSNorm)


if __name__ == "__main__":
    losses, sample = train_compare(build, CORPUS.read_text(), steps=60, label="rmsnorm")
    print(f"[03_rmsnorm] final loss: {losses[-1]:.4f}")
    print(f"[03_rmsnorm] sample: {sample[:120]!r}")

    base = json.loads(Path(__file__).parent.joinpath("_baseline_losses.json").read_text())["baseline"]
    plt.figure(figsize=(7, 4))
    plt.plot(base, label="baseline (LayerNorm)", marker='o', markersize=3)
    plt.plot(losses, label="RMSNorm", marker='o', markersize=3)
    plt.xlabel("step"); plt.ylabel("loss")
    plt.title("Ablation: LayerNorm -> RMSNorm")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    out = Path(__file__).parent / "ablation_03_rmsnorm.png"
    plt.savefig(out, dpi=120)
    print(f"[03_rmsnorm] saved overlay to {out}")
