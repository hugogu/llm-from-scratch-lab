"""02 — Ablate causal mask: each position can attend to ALL positions.

Hypothesis: training loss drops fast (model learns to peek), but generation
quality is terrible because the model is trained for a different task than
inference requires (teacher forcing during training, no peeking at inference).

Run: python 02_no_causal_mask.py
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
    return MiniGPT(vocab=vocab, attn_kwargs={"use_mask": False})


if __name__ == "__main__":
    losses, sample = train_compare(build, CORPUS.read_text(), steps=60, label="no_mask")
    print(f"[02_no_causal_mask] final loss: {losses[-1]:.4f}")
    print(f"[02_no_causal_mask] sample: {sample[:120]!r}")
    print(f"[02_no_causal_mask] INSPECT THE SAMPLE: it's likely gibberish — model trained to peek")

    base = json.loads(Path(__file__).parent.joinpath("_baseline_losses.json").read_text())["baseline"]
    plt.figure(figsize=(7, 4))
    plt.plot(base, label="baseline (causal)", marker='o', markersize=3)
    plt.plot(losses, label="no causal mask", marker='o', markersize=3)
    plt.xlabel("step"); plt.ylabel("loss")
    plt.title("Ablation: remove causal mask")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    out = Path(__file__).parent / "ablation_02_no_mask.png"
    plt.savefig(out, dpi=120)
    print(f"[02_no_causal_mask] saved overlay to {out}")
