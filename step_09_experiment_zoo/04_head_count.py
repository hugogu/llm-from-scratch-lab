"""04 — Head-count ablation: 1, 2, 4, 8 heads at fixed d_model.

Hypothesis: more heads = more parallel "lenses" = faster convergence (up to
a saturation point). With d_model=128 and 8 heads, d_head=16 — still viable.
At 16 heads, d_head=8 which is the typical floor for stable attention.

Run: python 04_head_count.py
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from _model import MiniGPT, train_compare
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORPUS = Path(__file__).parent.parent / "assets" / "the_verdict.txt"


if __name__ == "__main__":
    results = {}
    for n_heads in [1, 2, 4, 8]:
        # Skip configs where d_model (128) doesn't divide evenly
        if 128 % n_heads != 0:
            print(f"[04_heads] skipping n_heads={n_heads} (d_model=128 not divisible)")
            continue
        def build(vocab, h=n_heads):
            return MiniGPT(vocab=vocab, h=h)
        losses, sample = train_compare(build, CORPUS.read_text(), steps=60, label=f"h={n_heads}")
        results[n_heads] = losses
        print(f"[04_heads] n_heads={n_heads} final_loss={losses[-1]:.4f} sample={sample[:60]!r}")

    plt.figure(figsize=(8, 4))
    for n_heads, losses in results.items():
        plt.plot(losses, label=f"heads={n_heads} (d_head={128 // n_heads})", marker='o', markersize=3)
    plt.xlabel("step"); plt.ylabel("loss")
    plt.title("Head-count ablation at d_model=128")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    out = Path(__file__).parent / "ablation_04_heads.png"
    plt.savefig(out, dpi=120)
    print(f"[04_heads] saved overlay to {out}")
