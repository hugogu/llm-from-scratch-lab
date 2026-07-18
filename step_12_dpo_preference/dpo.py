"""Step 12 — DPO (Direct Preference Optimization), Ch8.

Concept: instead of RLHF (reward model + PPO), use a single loss on preference
pairs. The reference model is frozen; the policy model is trained.

Loss (per Rafailov et al. 2023):
    L = -log_sigmoid( beta * ( log_pi_theta(chosen|x) - log_pi_ref(chosen|x)
                             - log_pi_theta(rejected|x) + log_pi_ref(rejected|x) ) )

Run:
    python dpo.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "step_09_experiment_zoo"))
from _model import MiniGPT, char_tokenizer, make_data_loader
import torch, torch.nn.functional as F

# Toy preference data: (prompt, chosen_completion, rejected_completion)
PREFERENCE_DATA = [
    ("Describe the weather.", "It is sunny and warm today.", "It is cold and dark."),
    ("Give a recipe.", "Mix flour, eggs, sugar; bake at 180 degrees for 30 minutes.", "Go away."),
    ("Explain gravity.", "Gravity attracts masses; described by Newton and refined by Einstein.", "I don't know."),
    ("Recommend a book.", "Try 'The Three-Body Problem' by Liu Cixin — it's brilliant.", "Read nothing."),
    ("Translate to French.", "The cat is on the table.", "Le chat est sur la table.")  # actually good
]
BETA = 0.1
MAX_LEN = 96


def build_pref_corpus(model, prompts, completions, stoi, track_grad: bool = True):
    """For each (prompt, completion), compute log_prob of completion tokens
    under the given model. Returns (T,) tensor of log-probs summed over completion tokens."""
    # Concatenate prompt + completion
    full_ids = torch.tensor([stoi.get(c, 0) for c in prompts + completions], dtype=torch.long).unsqueeze(0)
    if full_ids.size(1) > MAX_LEN:
        full_ids = full_ids[:, -MAX_LEN:]
    prompt_ids = torch.tensor([stoi.get(c, 0) for c in prompts], dtype=torch.long)
    n_prompt = min(prompt_ids.size(0), full_ids.size(1) - 1)

    with torch.set_grad_enabled(track_grad):
        logits = model(full_ids)[0]  # (T, vocab)
        log_probs = F.log_softmax(logits, dim=-1)
        # Log-prob of each target token (shifted by 1: predict next token)
        target_ids = full_ids[0, 1:]
        pred_log_probs = log_probs[:-1]
        # Only the completion part contributes to the loss
        start = max(n_prompt - 1, 0)
        pos = torch.arange(start, pred_log_probs.size(0))
        tok = target_ids[start:]
        completion_log_probs = pred_log_probs[pos, tok]
        return completion_log_probs.sum()


def dpo_loss(policy, ref, batch, stoi, beta=BETA) -> torch.Tensor:
    """One DPO loss over a batch of preference triples."""
    losses = []
    for prompt, chosen, rejected in batch:
        lp_chosen_pol = build_pref_corpus(policy, prompt, chosen, stoi, track_grad=True)
        lp_rejected_pol = build_pref_corpus(policy, prompt, rejected, stoi, track_grad=True)
        lp_chosen_ref = build_pref_corpus(ref, prompt, chosen, stoi, track_grad=False)
        lp_rejected_ref = build_pref_corpus(ref, prompt, rejected, stoi, track_grad=False)
        delta_pol = lp_chosen_pol - lp_rejected_pol
        delta_ref = lp_chosen_ref - lp_rejected_ref
        losses.append(-F.logsigmoid(beta * (delta_pol - delta_ref)))
    return torch.stack(losses).mean()


def train_dpo(steps: int = 60) -> tuple[list[float], list[float]]:
    """Train policy with DPO. Returns (losses, reward_margins_per_step)."""
    torch.manual_seed(0)
    # Build char vocab from preference data
    text = "".join(p + c + r for p, c, r in PREFERENCE_DATA)
    ids, itos = char_tokenizer(text)
    stoi = {c: i for i, c in itos.items()}

    # Policy and reference start identical (random init is fine for this demo)
    policy = MiniGPT(len(itos), d=64, h=4, n_layers=2, max_len=MAX_LEN)
    ref = MiniGPT(len(itos), d=64, h=4, n_layers=2, max_len=MAX_LEN)
    ref.load_state_dict(policy.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    losses, margins = [], []
    for step in range(steps):
        loss = dpo_loss(policy, ref, PREFERENCE_DATA, stoi)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        # Compute "reward margin" on a sample (chosen_logp - rejected_logp)
        with torch.no_grad():
              m = (build_pref_corpus(policy, "Describe the weather.", "It is sunny and warm today.", stoi, track_grad=False)
                  - build_pref_corpus(policy, "Describe the weather.", "It is cold and dark.", stoi, track_grad=False)).item()
        margins.append(m)
    return losses, margins


if __name__ == "__main__":
    losses, margins = train_dpo(steps=60)
    print(f"[step_12] final DPO loss: {losses[-1]:.4f}  (from {losses[0]:.4f})")
    print(f"[step_12] reward margin (chosen - rejected): {margins[-1]:.4f}  (from {margins[0]:.4f})")
    print(f"\n[step_12] KEY: as loss drops, the policy learns to score 'chosen' higher than 'rejected'.")
    print(f"[step_12] This is DPO's goal — no reward model, no PPO, just one binary-preference loss.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(losses, marker='o', markersize=3); ax1.set_title("DPO loss"); ax1.set_xlabel("step"); ax1.grid(alpha=0.3)
    ax2.plot(margins, marker='o', markersize=3, color='green'); ax2.set_title("reward margin (chosen - rejected)"); ax2.set_xlabel("step"); ax2.grid(alpha=0.3)
    plt.tight_layout()
    out = Path(__file__).parent / "dpo_curves.png"
    plt.savefig(out, dpi=120)
    print(f"\n[step_12] saved {out}")
