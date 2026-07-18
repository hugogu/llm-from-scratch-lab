# Step 06 — Multi-head + causal mask (Ch3.3 + Ch3.4)

**Goal**: two upgrades over step 05 — multi-head attention and causal mask.
Together they make the attention block ready for autoregressive LM training.

## Run

```bash
python attention.py
# → attention_v3.png  (4 heatmaps, one per head, all lower-triangular)
```

## What's new

1. **Multi-head**: Q/K/V each split into `H` parallel streams, attention
   computed per-stream, results concatenated. Different heads learn to track
   different relationships (one might track subject-verb, another tracks
   nearby context).
2. **Causal mask**: positions can only attend to **earlier or current** positions.
   Enforced via `torch.triu(ones, diagonal=1)` + `masked_fill(-inf)`. Without
   this, the model would peek at future tokens during training — a leak that
   breaks autoregressive inference.

## What's the same as step 05

Scaling (`/ sqrt(d_k)`), softmax, weighted sum of V. Multi-head is purely
about giving the model more parallel "lenses" through which to view the
sequence.

## Experiments to try

1. **Remove causal mask**: comment out the `masked_fill` line. Train a tiny GPT
   (step 08) and observe that training loss drops much faster — but
   generated text is garbage because the model learned to cheat by peeking.
2. **Head ablation**: try `N_HEADS = 1` then `= 8`. How does training loss /
   generation quality change?
3. **Head dim invariant**: with `N_HEADS=4` and `D_MODEL=64`, `d_head=16`. Try
   `D_MODEL=128, N_HEADS=8` (same d_head). Loss curve should be similar — heads
   are independent subspaces.
4. **Grouped-query attention (GQA)**: LLaMA-2/3 use this — share K/V across
   multiple heads. Cuts memory + latency. Try implementing a 2-group variant.

## Book reference

Ch3 (*Coding attention mechanisms*) — sections 3.5 (multi-head) and 3.6
(causal masking). Step 06 combines both for the final pre-block attention.
