"""00 — Baseline (no modification). Reference run for all ablations."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from _model import MiniGPT, train_compare

CORPUS = Path(__file__).parent.parent / "assets" / "the_verdict.txt"


def build(vocab):
    return MiniGPT(vocab=vocab)


if __name__ == "__main__":
    losses, sample = train_compare(build, CORPUS.read_text(), steps=60, label="baseline")
    print(f"[00_baseline] final loss: {losses[-1]:.4f}")
    print(f"[00_baseline] sample: {sample[:120]!r}")
    # Save to a shared file so other ablations can overlay
    import json
    Path(__file__).parent.joinpath("_baseline_losses.json").write_text(json.dumps({"baseline": losses}))
