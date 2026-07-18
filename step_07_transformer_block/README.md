# Step 07 — Full transformer block (Ch4)

**Goal**: combine everything from steps 04–06 into a single trainable block,
plus add the MLP and residual connections that turn a stack of attention
layers into a deep transformer.

## Run

```bash
python block.py
```

## Architecture (pre-norm, GPT-2 style)

```
x = x + MultiHeadCausalAttention(LayerNorm(x))    # attention sub-block
x = x + MLP(LayerNorm(x))                          # feed-forward sub-block
```

Three sub-components:
- **LayerNorm**: normalize activations within a layer
- **MultiHeadAttention**: from step 06
- **MLP**: 2 linear layers with GELU, 4× expansion in the middle (`d_model → 4·d_model → d_model`)

The **residual connections** (the two `+ x` lines) are why deep transformers
are trainable. Without them, gradients vanish through 24+ layers.

## Params distribution (typical 124M GPT-2 block)

| Component | Params | % |
|---|---|---|
| LayerNorm (×2) | 2 × 2·d = 256 | ~0.1% |
| MultiHeadAttn (Q+K+V+O) | 4 · d² = 16,384 | ~6.7% |
| MLP (2· d²) | 2 · 8 · d² = 32,768 | ~13% |

Total ~25k params/block. The MLP is 2× bigger than attention. This ratio
matches GPT-2/LLaMA-style architectures.

## Experiments to try

1. **No residual**: comment out the two `+ x` lines. Output still has the right
   shape but training will collapse within a few steps.
2. **GELU vs ReLU**: replace `F.gelu` with `F.relu` in MLP. Loss curve will
   differ subtly; modern models almost always use GELU/SiLU/SwiGLU.
3. **MLP expansion ratio**: change `4 * d_model` to `2 *` or `8 *`. Smaller
   ratio = smaller model, slower convergence; larger = better quality per param
   until training instability kicks in.
4. **Post-norm vs pre-norm**: swap the LayerNorm placement (apply after residual
   instead of before attention). Post-norm was original 2017, pre-norm is
   modern (GPT-2/LLaMA) — easier to train deep stacks.

## Book reference

Ch4 (*Coding a GPT model from scratch*). This block is what you stack N
times (N=12 for GPT-2 small, N=80 for LLaMA-7B) to get a full model.
Step 08 stacks it and trains.
