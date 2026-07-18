# Step 04 — Simplified self-attention (Ch3.1)

**Goal**: see what attention *is* before any of the "tricks" (scaling, softmax,
mask). It's just `Q @ K.T` followed by `weights @ V`.

## Run

```bash
pip install torch matplotlib
python attention.py
# → attention_v1.png  (heatmap of raw scores)
```

## What's shown

`attention_v1.png` is a 6×6 heatmap of raw attention scores (no softmax,
no scaling). Numbers can be negative, magnitudes depend on random init.

## Key insight

Without softmax + scaling, attention is mathematically broken:
- Negative weights allowed (doesn't sum to 1)
- Magnitudes grow with √d → explode for big models

Both fixes come in step 05.

## Experiments to try

1. **Change d_model**: try `D_MODEL = 64`. Score magnitudes grow. Try `D_MODEL = 1`.
2. **Random seed**: change `torch.manual_seed(0)` to `torch.manual_seed(7)`. Heatmap
   looks totally different — random init dominates at this scale.
3. **Negative values**: see how `weights @ V` produces negative output even when V
   is all-positive. This breaks the "weighted average" intuition.
4. **Manual softmax**: try `torch.softmax(weights, dim=-1)`. Now `weights @ V` is a
   proper convex combination of V rows.
