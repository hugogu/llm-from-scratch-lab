# Step 13 — HuggingFace framework equivalent (LoRA + SFT)

**Goal**: do steps 10/11 (classification + instruction FT) using the
production tooling — HuggingFace `transformers` + `peft` (LoRA) + `datasets`.
Show that the same principles you learned from scratch map cleanly onto the
real-world framework.

## Run

```bash
pip install transformers peft datasets accelerate
python hf_lora_sft.py
# ~30-60s on CPU; ~5s on GPU
```

## What's LoRA

Standard fine-tuning updates all `W` in attention/MLP blocks:
`W_new = W + ΔW`, where ΔW is a full d×d matrix. LoRA replaces this with:
`W_new = W + (A @ B)`, where A is d×r and B is r×d, with `r << d`. Trainable
params drop by ~99%.

The pre-trained `W` is **frozen**. Only `A` and `B` are trainable. After training,
`A @ B` is the LoRA "delta" you ship (a few MB), not the full model.

## Code line count comparison

| Task | From scratch (this lab) | HuggingFace |
|---|---|---|
| Classification FT (step 10) | ~80 LOC | ~10 LOC with `AutoModelForSequenceClassification` |
| Instruction FT (step 11) | ~80 LOC | ~30 LOC (this script) |
| DPO (step 12) | ~70 LOC | ~30 LOC with `DPOTrainer` |
| Training loop | manual | `Trainer` handles mixed precision, checkpointing, logging, distributed |

The HuggingFace stack trades **abstraction** for **productivity**. You lose
visibility into what's happening (no more "watch the loss curve from a
forward pass you wrote"), but you gain production-readiness.

## Expected output (truncated)

```
[step_13] trainable params: 128 / 102,842  (0.12%)
[step_13] starting training...
{'loss': '10.17', 'epoch': '0.7692'}
{'loss': '10.17', 'epoch': '1.538'}
{'loss': '10.18', 'epoch': '2.308'}
{'train_loss': '10.17', 'epoch': '3'}

[step_13] generations after SFT:
   → '...gibberish text...'
   → '...mostly unrelated text...'
   → '...noise...'
```

Notes:
- Exact numbers are environment/model-version dependent; treat the block above as representative, not deterministic.
- This script uses `sshleifer/tiny-gpt2` and only 100 toy examples, so outputs are usually noisy and do not generalize.
- If you switch to `gpt2`/`distilgpt2`, use more data, or increase LoRA capacity, the behavior will look closer to meaningful instruction following.

## Experiments to try

1. **Larger LoRA rank**: change `r=8` to `r=64`. Trainable params grow but so
   does capacity. Trade-off curve.
2. **Different target modules**: change `target_modules=["c_attn"]` to
   `["c_attn", "c_proj"]` (also wrap the output projection). More capacity.
3. **Real dataset**: replace `SFT_DATA` with `load_dataset("tatsu-lab/alpaca", split="train[:1000]")`.
4. **DPO with TRL**: replace `Trainer` with `DPOTrainer` and pass preference pairs.
   Same loss as step 12, just packaged.
5. **Quantized base**: load model in 4-bit (`BitsAndBytesConfig`) for fitting
   7B models on a 24GB GPU. LoRA on quantized base is the modern default.

## Book reference

Not covered in *Build a LLM from Scratch* — book teaches the fundamentals. This
step is the bridge to "now use the production stack". For deep dives:
- HuggingFace NLP course: https://huggingface.co/learn/nlp-course
- TRL docs: https://trl.readthedocs.io/

## Connection to production

The standard production recipe for fine-tuning an LLM in 2024+:
1. Load 4-bit quantized base (bnb)
2. Wrap with LoRA (peft)
3. Train on instruction data with `SFTTrainer` (trl)
4. Merge adapter back to base for inference (or serve adapter separately)
5. (Optional) DPO/IPO/KTO on preference data

Steps 10-12 in this lab teach you **what's happening under the hood** so
you can debug step 13 (and beyond) when it doesn't work.
