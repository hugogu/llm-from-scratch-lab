"""01 — Ablate scaling: remove the 1/sqrt(d_k) divisor from attention scores.

Hypothesis: without scaling, scores grow linearly with d_k, softmax saturates
near one-hot, gradients vanish. Loss should converge slower or diverge.

Run: python 01_no_scaling.py
"""
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(__file__).parent))
from _model import MiniGPT, train_compare
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORPUS = Path(__file__).parent.parent / "assets" / "the_verdict.txt"


def build(vocab):
    return MiniGPT(vocab=vocab, attn_kwargs={"use_scaling": False})


if __name__ == "__main__":
    losses, sample = train_compare(build, CORPUS.read_text(), steps=60, label="no_scaling")
    print(f"[01_no_scaling] final loss: {losses[-1]:.4f}")
    print(f"[01_no_scaling] sample: {sample[:120]!r}")

    base = json.loads(Path(__file__).parent.joinpath("_baseline_losses.json").read_text())["baseline"]
    plt.figure(figsize=(7, 4))
    plt.plot(base, label="baseline (with scaling)", marker='o', markersize=3)
    plt.plot(losses, label="no scaling", marker='o', markersize=3)
    plt.xlabel("step"); plt.ylabel("loss")
    plt.title("Ablation: remove 1/sqrt(d_k) scaling")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    out = Path(__file__).parent / "ablation_01_no_scaling.png"
    plt.savefig(out, dpi=120)
    print(f"[01_no_scaling] saved overlay to {out}")
    print(f"[01_no_scaling] expect: higher loss throughout (softmax saturates)")
