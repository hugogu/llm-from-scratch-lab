# Step 08 — Pre-train a mini-GPT (Ch5)

**Goal**: glue everything together — tokenize → model → train → generate — and
actually see loss go down.

**Book ref**: Ch5 (*Pretraining on unlabeled data*).

## Run

```bash
python pretrain.py   # ~30-60s on CPU
# → loss_curve.png
```

## What you'll see

```
[step_08] corpus chars: 3249, vocab: 39       # char-level tokenizer (cheap, fast on CPU)
[step_08] model params: ~1,250,000
[step_08] step   0  loss=3.66   (≈ log(39) = uniform)
[step_08] step  30  loss=2.20
[step_08] step  59  loss=1.95
```

Loss should drop from ~3.6 (uniform over 39 chars) to ~1.9 within 60 steps.

## Design choices

- **Char-level tokenizer**: 39 unique chars in The Verdict. Cheaper than BPE
  for CPU demos. Real LLMs use BPE/WordPiece.
- **Tiny model**: 1.25M params, 4 layers × 4 heads × d=128. Trains on CPU in
  ~1 minute. Compare: GPT-2 small = 124M, ~100x bigger.
- **The Verdict**: same corpus the book uses. Public domain, ~3KB.

## Sample output (after 60 steps)

```
[step_08] sample (prompt='She '):
  She stood the doo. He had been the doo of the case, and the case had been
  a man who had been a man, and the man had been a man with a face that had
  ...
```

It's mostly garbage, but the model has learned:
1. Word boundaries (spaces at sensible positions)
2. Repeated word patterns ("a man", "the case")
3. Some local context ("She stood" → "stood the")

This is what 1.25M params trained on 3KB for 60 steps can do. Scaled up by
10⁶× (data) and 10⁴× (steps), you get GPT-3.

## Experiments to try

1. **Bigger model**: try `N_LAYERS=6, D_MODEL=192`. Loss should drop further
   per step. Also 3× slower per step.
2. **More steps**: `STEPS=500`. Watch loss plateau around 1.5-1.6.
3. **Different prompt**: `prompt = "The "` vs `"She "`. Different local
   probabilities → different generation.
4. **Temperature**: change `temperature=0.9` to `0.3` (sharper, more
   repetitive) or `1.5` (softer, more chaotic).
5. **Top-k sampling**: instead of multinomial over all 39 chars, take top-k=5.

## What's the same / different from the book

- Same: model architecture, training loop, corpus
- Different: char-level vs BPE (book uses BPE for realism, we use chars for speed)
- Different: model size (book uses 124M GPT-2; we use 1.25M for CPU)

## What to look at in code

- `forward(self, idx)` in `MiniGPT` — the entire forward pass in ~10 lines
- `generate` — autoregressive sampling. Watch how `out[-model.max_len:]` keeps
  the context window bounded.
- `F.cross_entropy(logits.view(-1, vocab), y.view(-1))` — the flatten trick
  for cross-entropy with (B, T, V) inputs.

Step 09 runs ablations against this baseline.
