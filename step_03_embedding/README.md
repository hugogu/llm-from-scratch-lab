# Step 03 — Token embedding + sinusoidal positional encoding

**Goal**: See what token embeddings and positional encodings actually look like,
and why both are needed.

**Book ref**: Ch2.

## Run

```bash
pip install torch
python embed.py
```

## What's happening

1. **Token embedding**: each word maps to a 64-dim vector. Random init (we
   haven't trained).
2. **Positional encoding**: each position (0, 1, 2, ...) maps to a fixed
   64-dim vector using sin/cos at different frequencies.
3. **Combined**: the model sees `token_vector + position_vector` for each
   position.

The output shape `(1, T, 64)` is what a real transformer sees as input.

## Expected output

```
[step_03] vocab size: ~150
[step_03] combined (token + pos) shape: (1, 200, 64)
[step_03] cosine_sim(PE[0], PE[50]) = 0.0123   (low = different positions look different)
```

## Experiments to try

1. **Remove positional encoding**: comment out `+ pos_enc[:T].unsqueeze(0)`.
   Train a tiny GPT on The Verdict (use step 08's train loop) and see how
   much worse the model gets.
2. **Try ALiBi**: replace sinusoidal with linear attention biases (ALiBi, Press et al. 2022).
   Modern Mistral/LLaMA-3 use this or RoPE.
3. **Try RoPE**: Rotary Position Embedding (Su et al. 2021). Used in LLaMA-2/3.
   Implement: rotate Q and K by position-dependent angles inside attention
   instead of adding to embeddings.
4. **Visualize PE**: `python -c "import matplotlib.pyplot as plt; import numpy as np; from embed import sinusoidal_positional_encoding; pe = sinusoidal_positional_encoding(128, 64).numpy(); plt.imshow(pe, aspect='auto'); plt.savefig('pe.png')"`.

## Book reference

Ch2 (*Working with text data*) — covers tokenization + embedding as a pair.
The sinusoidal PE was the original 2017 Transformer. Modern alternatives
(RoPE, ALiBi) address scaling to longer sequences better.
