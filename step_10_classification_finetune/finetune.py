"""Step 10 — Classification fine-tuning (Ch6).

Concepts:
- Replace the LM head (vocab_size outputs) with a classification head (num_classes outputs)
- Two strategies: freeze backbone + train head only, vs full fine-tune
- Compare loss curves

Run:
    python finetune.py                  # runs both strategies + plots
"""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "step_09_experiment_zoo"))
from _model import MiniGPT, char_tokenizer, make_data_loader
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Tiny toy sentiment dataset (5 pos, 5 neg)
SENTIMENT_DATA = [
    ("this movie was wonderful and heartwarming", 1),
    ("absolutely loved the acting and the plot", 1),
    ("the best film i have seen this year", 1),
    ("a delightful experience from start to finish", 1),
    ("brilliant direction and gorgeous cinematography", 1),
    ("the worst movie i have ever seen", 0),
    ("boring plot and terrible acting throughout", 0),
    ("a complete waste of time and money", 0),
    ("i could not wait for it to end", 0),
    ("dull characters and a predictable story", 0),
]
NUM_CLASSES = 2
MAX_LEN = 64


class Classifier(nn.Module):
    """Wrap MiniGPT backbone + replace LM head with classification head."""
    def __init__(self, backbone: MiniGPT, num_classes: int, freeze_backbone: bool = False):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.tok.embedding_dim, num_classes)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def _forward_one(self, idx_one: torch.Tensor) -> torch.Tensor:
        """Forward one sample through the backbone and return class logits."""
        T = idx_one.size(1)
        x = self.backbone.tok(idx_one) + self.backbone.pos(torch.arange(T, device=idx_one.device))
        for b in self.backbone.blocks:
            x = b(x)
        x = self.backbone.ln_f(x)
        return self.head(x[:, -1, :]).squeeze(0)

    def forward(self, idx):
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
        # Backbone attention in this lab stack operates on one sample at a time.
        logits = [self._forward_one(row.unsqueeze(0)) for row in idx]
        return torch.stack(logits, dim=0)


def train_classifier(strategy: str, epochs: int = 40) -> tuple[list[float], float]:
    """Train classifier with given strategy ('full' or 'frozen')."""
    torch.manual_seed(42)
    # Build text+label tensors from the toy dataset
    text = " ".join(t for t, _ in SENTIMENT_DATA)
    ids, itos = char_tokenizer(text)
    stoi = {c: i for i, c in itos.items()}

    # Char-level encode each sample with the SAME vocabulary, then pad/truncate.
    encoded = []
    for t, _ in SENTIMENT_DATA:
        row = [stoi[ch] for ch in t if ch in stoi][:MAX_LEN]
        row += [0] * (MAX_LEN - len(row))
        encoded.append(row)
    X = torch.tensor(encoded, dtype=torch.long)
    y = torch.tensor([lbl for _, lbl in SENTIMENT_DATA], dtype=torch.long)

    # Init backbone from scratch (we don't have a pretrained checkpoint for this lab)
    backbone = MiniGPT(len(itos), d=64, h=4, n_layers=2, max_len=MAX_LEN)
    model = Classifier(backbone, NUM_CLASSES, freeze_backbone=(strategy == "frozen"))

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    losses = []
    for ep in range(epochs):
        logits = model(X)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())

    # Accuracy on training set
    with torch.no_grad():
        preds = model(X).argmax(dim=-1)
        acc = (preds == y).float().mean().item()
    return losses, acc


if __name__ == "__main__":
    print(f"[step_10] toy dataset: {len(SENTIMENT_DATA)} samples, {NUM_CLASSES} classes")

    losses_full, acc_full = train_classifier("full")
    print(f"[step_10] FULL FT:        final_loss={losses_full[-1]:.4f}  train_acc={acc_full:.0%}")

    losses_frozen, acc_frozen = train_classifier("frozen")
    print(f"[step_10] FROZEN backbone: final_loss={losses_frozen[-1]:.4f}  train_acc={acc_frozen:.0%}")

    plt.figure(figsize=(8, 4))
    plt.plot(losses_full, label=f"full FT (acc {acc_full:.0%})", marker='o', markersize=3)
    plt.plot(losses_frozen, label=f"frozen backbone + train head only (acc {acc_frozen:.0%})", marker='o', markersize=3)
    plt.xlabel("epoch"); plt.ylabel("CE loss")
    plt.title("Step 10 — Classification fine-tuning strategies")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    out = Path(__file__).parent / "loss_curves.png"
    plt.savefig(out, dpi=120)
    print(f"\n[step_10] saved overlay to {out}")
    print(f"\n[step_10] KEY INSIGHT:")
    print(f"  Frozen backbone: only ~{sum(p.numel() for p in Classifier(MiniGPT(40, d=64, h=4, n_layers=2, max_len=64), 2, freeze_backbone=True).head.parameters()):,} params trainable (just the head)")
    print(f"  Full FT:        ~{sum(p.numel() for p in MiniGPT(40, d=64, h=4, n_layers=2, max_len=64).parameters()):,} + head")
    print(f"  On tiny dataset: full FT overfits fast; frozen is safer.")
