# Step 05 — Scaled dot-product attention (Ch3.2)

**Goal**: add the two missing pieces from step 04 — scaling and softmax —
and see why both are non-negotiable.

## Run

```bash
python attention.py
# → attention_v2.png
```

## The two fixes

```python
# Step 04: broken
scores = Q @ K.T
weights = scores        # negative, unbounded

# Step 05: fixed
scores = (Q @ K.T) / sqrt(d_k)
weights = softmax(scores)
```

- **`/ sqrt(d_k)`**: prevents softmax saturation. Without it, scores scale
  linearly with d_k; for d_k=128 they're often huge → softmax becomes near
  one-hot → no useful gradient.
- **`softmax`**: forces weights into [0, 1] summing to 1 per row → proper
  probability distribution. Now `weights @ V` is a true weighted average.

## Experiments to try

1. **Remove scaling** (set `scores = Q @ K.T`, no division). With d_k=64, weights
   collapse to one-hot. With d_k=4, weights are still soft. Threshold is around
   d_k ≈ 32 in practice.
2. **Remove softmax**: try `weights = scores / scores.abs().max()` (manual
   normalization). What breaks?
3. **Temperature**: divide scores by a temperature `tau` (default tau=1). Try
   tau=0.5 (sharper) and tau=2 (softer). Useful for sampling later.
4. **Dropout**: add `F.dropout(weights, p=0.1)` — modern transformers do this on
   attention weights. Why? It's regularization.

## What's the same / different from step 04

| | Step 04 (simplified) | Step 05 (scaled) |
|---|---|---|
| weights are probabilities? | ❌ no | ✅ yes (sum=1, ≥0) |
| Sensitive to d_model? | ❌ linear | ✅ independent (with scaling) |
| Negative weights possible? | ✅ yes | ❌ no |
| Backprop-friendly? | ❌ usually not | ✅ yes |

This is the version Vaswani et al. shipped in 2017 ("Attention Is All You Need").
