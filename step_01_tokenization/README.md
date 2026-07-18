# Step 01 — Regex word tokenizer

**Goal**: Build the simplest possible tokenizer (word-level, regex-split) and
verify encode/decode round-trip.

**Why start here**: This is the *minimum viable* tokenizer. BPE / WordPiece /
Unigram are all variations on the same idea. Get this working and you'll
understand what BPE adds (subword granularity + learned merges).

## Run

```bash
pip install -r ../requirements.txt   # only numpy is needed for this step
python tokenize.py
```

## Expected output

```
[step_01] vocab size: ~450 unique tokens
[step_01] corpus tokens: ~750

[step_01] sample: 'She stood against the window of the shop.'
[step_01] encoded (7 tokens): [...]
[step_01] decoded: "She stood against the window of the shop ."
[step_01] round-trip ok: True

[step_01] top-15 frequent tokens: [('the', 27), ('and', 18), ('.', 14), ...]
```

Note the vocab size is small (~450) but **out-of-vocabulary** is the main
weakness — any new word like "kubernetes" becomes `<unk>`. Step 02 (BPE)
fixes this.

## Experiments to try

1. **OOV behavior**: encode `"kubernetes cluster"`. Both words are `<unk>`.
   Compare with step 02's BPE.
2. **Punctuation handling**: change the decode glue logic. Currently `.` glues
   to the previous word; what happens with `'` (apostrophe)?
3. **Numbers**: encode `"Year 2026"`. Numbers get split per-digit (`2`, `0`, `2`, `6`).
   Why might this be bad for a real model? (Hint: arithmetic generalization.)
4. **Case sensitivity**: `"The"` vs `"the"` are different tokens. Add
   `.lower()` somewhere — what's the vocab size change?

## Book reference

Chapter 1 (*Understanding Large Language Models*) — the concept of tokenization
as "splitting text into atomic units". Chapter 2 starts with the BPE algorithm
proper; step 02 in this lab is where that lives.

## What to look at in code

- `TOKEN_RE` — the regex that decides what's a token. Single character class
  changes break or fix edge cases (e.g., what about hyphens? `She's`?).
- `Tokenizer.decode` — naive glue-back logic; real tokenizers (BPE, GPT-2's
  encoder) have carefully-tuned byte-level decoding to handle edge cases.