# Step 02 — BPE subword tokenizer

**Goal**: Implement the core Byte-Pair Encoding loop and show how learned
subword units solve the OOV problem of step 01.

**Book ref**: Ch1 (tokenization section), Ch2 (text preparation deep dive).

## Run

```bash
python bpe.py
```

## Expected output (truncated)

```
[step_02] corpus: 3249 chars, 542 words
[step_02] merge   1: t + h -> 'th'  freq=...
[step_02] merge   2: h + e -> 'he'  freq=...
...
[step_02] merge  50: e + r -> 'er'  freq=...
[step_02] BPE trained: 300 merges, ~420 final vocab symbols

[step_02] encode('the shop') -> ['the', 'shop', '</w>']
[step_02] encode('kubernetes cluster') -> ['kubern', 'etes', ' clus', 'ter', '</w>']
[step_02] encode('She stood') -> ['She', ' stood', '</w>']
```

## What's interesting here

1. **BPE solves OOV**: `kubernetes` (totally unseen) splits into `kubern` + `etes`.
   Step 01 would have output `<unk><unk>`.
2. **Common subwords emerge**: After 300 merges you'll see `th`, `he`, `in`, `er`,
   `an`, `re`, `on` etc. — common English digraphs/trigrams.
3. **Trade-off**: more merges → smaller sequence length, larger vocab. GPT-2 used
   ~50,000 merges over a multi-GB corpus.

## Experiments to try

1. **Vocab/seq trade-off**: change `NUM_MERGES` to 50 vs 1000. Encode a long
   sample and observe (a) vocab size grows, (b) token count per sentence drops.
   Where's the sweet spot?
2. **Rare word behavior**: encode "antidisestablishmentarianism". With 300 merges
   it'll split aggressively; with 5000 it'd probably stay whole.
3. **Order matters**: in `merge_pair`, what happens if you reverse the loop direction?
4. **Compare with `tiktoken`**: run
   `python -c "import tiktoken; e = tiktoken.get_encoding('gpt2'); print(e.encode('kubernetes cluster'))"`
   and compare — tiktoken is GPT-2's BPE; you'll see different subword splits
   (e.g., `kubernetes` might be `kube`+`rnet`+`es`).

## Book reference

This is the heart of Ch1/Ch2 of *Build a LLM from Scratch*. The book uses
`tiktoken` (GPT-2's BPE) for the rest of the lab. Our implementation here is
**intentionally minimal** (~50 LOC) to expose the merge loop. Don't use it for
production — use `tiktoken` or `tokenizers` (HuggingFace).

## What to look at in code

- `merge_pair` — the inner loop. Easy to write, easy to write **incorrectly**
  (off-by-one on the merge boundary). Compare with your own attempt.
- `encode` — applies merges in **the order they were learned**. Reversing the
  order gives wrong tokenization.
