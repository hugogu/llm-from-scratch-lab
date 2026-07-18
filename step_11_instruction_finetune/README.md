# Step 11 — Instruction fine-tuning (Ch7)

**Goal**: keep the LM objective, change the data to `(instruction, response)`
pairs. Show that the **same architecture** from step 08 becomes an instruction
follower after SFT on this data.

## Run

```bash
python finetune.py    # ~30s on CPU
```

## What's the same / different from step 08

| | step_08 pretrain | step_11 instruction FT |
|---|---|---|
| Model | MiniGPT | MiniGPT (identical) |
| Objective | next-token prediction | next-token prediction |
| Data format | raw text | Alpaca-style `(instruction, input, output)` triples |
| Templating | none | "Instruction: ...\nInput: ...\nResponse: ..." |
| Sampling | free continuation | continues after "Response:" prompt |

The KEY insight: instruction following is **not** a new architecture — it's
the same LM objective on differently-formatted data. The model learns to
condition its continuations on the "Instruction:" prefix.

## Expected output

```
[step_11] final loss: 1.85 (from 3.66)

[step_11] generations on similar instructions:
  prompt='please'             →  'pleasei'  ← garbage (only saw 'hello','goodbye','thank you','yes' in training)
  prompt='machine learning'   →  'machine '  ← garbage
  prompt='test'              →  'testabc'  ← copying the 'abc' → 'cba' pattern but wrong

[step_11] KEY: same architecture as step 08 — only data format changed.
```

With only 8 toy examples, generalization is poor. With real Alpaca-style
data (52k examples) you'd see real instruction following. The point is to
see the **mechanism**, not the magic.

## Experiments to try

1. **More data**: add 20-50 more examples. Watch how loss drops and
   generalization improves.
2. **Mask the prompt**: in `F.cross_entropy`, mask out positions where the
   target is prompt text. Currently we compute loss over the entire sequence
   including the prompt — wasteful and biases the model. Real SFT trainers
   (`SFTTrainer`) mask the prompt.
3. **Multi-turn**: extend the format with `{"instruction": "...", "output": "...",
   "follow_up": [...]}`. The model should learn to handle conversation.
4. **Different templates**: instead of "Instruction: ... Input: ... Response: ..."
   try ChatML ("<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...")
   or Alpaca-variants. Same data, different prompt format → very different model behavior.

## Book reference

Ch7 (*Fine-tuning to follow instructions*). The book's dataset is "instruction-
al" reviews of a bras, kitchen appliances, etc. — toy but instructive.

## Connection to production

- Real SFT uses `transformers.TRL`'s `SFTTrainer` (see step 13) with proper
  prompt masking, packing, and large datasets.
- LLaMA-2-Chat, Mistral-Instruct, etc. are all SFT models — same architecture,
  different data.
