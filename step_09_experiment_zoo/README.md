# Step 09 — Experiment zoo (Goal B heart)

**Goal**: modify **one** component of the baseline at a time, observe the
effect on loss curve and generated text. This is what "fork for experiments"
means.

## Run

Always run `00_baseline.py` first — it produces `_baseline_losses.json`
which the ablations overlay against.

```bash
python 00_baseline.py                  # ~30s on CPU
python 01_no_scaling.py                # ~30s
python 02_no_causal_mask.py            # ~30s
python 03_rmsnorm_swap.py              # ~30s
python 04_head_count.py                # ~2 minutes (4 configs)
```

Each ablation writes a PNG to this directory (e.g. `ablation_01_no_scaling.png`).

## Experiments at a glance

| # | Ablation | Hypothesis | What to look for |
|---|---|---|---|
| 01 | Remove `1/sqrt(d_k)` scaling | Softmax saturates → slower / divergent loss | Loss curve is higher than baseline |
| 02 | Remove causal mask | Training loss drops fast (peeking), generation is gibberish | Loss curve lower but **sample text is garbage** — the killer insight |
| 03 | LayerNorm → RMSNorm | Slightly faster convergence, similar final loss | Loss curve similar or slightly better |
| 04 | Heads ∈ {1, 2, 4, 8} | More heads → better until d_head < ~8 | Find the sweet spot |

## Why this step is the heart of Goal B

Reading the book tells you **what each component does**. Modifying one
component at a time and observing the result tells you **why each component
matters**. The four experiments above map onto the most-asked interview
questions about transformers:

- "Why does attention use `1/sqrt(d_k)`?" → 01
- "Why is the causal mask important?" → 02 (most counter-intuitive result)
- "Why do modern LLMs use RMSNorm?" → 03
- "Why multi-head attention instead of single-head?" → 04

## Adding your own ablation

Pattern (see `_model.py` for shared components):

```python
from _model import MiniGPT, train_compare

def build(vocab):
    return MiniGPT(vocab=vocab, YOUR_MODIFICATION_HERE)

losses, sample = train_compare(build, CORPUS.read_text(), steps=60)
```

Other knobs to try (all passable to MiniGPT or attn_kwargs):

- `d=64` / `d=256` — model width
- `n_layers=2 / 8` — depth
- `attn_kwargs={"use_scaling": False, "use_mask": False}` — combine ablations
- Different `norm_cls` — try a no-op norm, group norm, etc.

## What's the same / different from the book

- Same: model architecture, training loop
- Different: each ablation is a *single file* runnable in isolation (book
  has you edit the main script; this lab encourages parallel comparison)
- Different: visualization is overlaid loss curves, not just numbers
