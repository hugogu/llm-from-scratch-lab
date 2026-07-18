# llm-from-scratch-lab

> **Goal B lab** — Hands-on experiments for Sebastian Raschka's
> *Build a Large Language Model from Scratch* (Manning, 2024).

The repo is structured as **9 progressive, independently runnable steps**.
Each step has its own directory with a self-contained `.py` file and a
per-step README. Fork, modify, run.

## Why this structure

Goal B from the book review = *"able to fork code for experiments"*.
You can't get there by reading the book end-to-end — you need to:

1. **Run** something working yourself
2. **Break** one component at a time
3. **Measure** the consequence (loss curve, generated text, attention pattern)

This lab gives you a runnable baseline at every layer of the stack, plus
a "zoo" of pre-built ablations you can fork, parameterize, and run.

## Lab map

| Step | Topic | Book ref | Run command |
|------|-------|----------|-------------|
| [01](./step_01_tokenization/) | Regex word tokenizer | Ch1 | `python tokenize.py` |
| [02](./step_02_bpe/) | BPE subword tokenizer | Ch1 (advanced) | `python bpe.py` |
| [03](./step_03_embedding/) | Token + positional embedding | Ch2 | `python embed.py` |
| [04](./step_04_attention_v1/) | Simplified self-attention | Ch3.1 | `python attention.py` |
| [05](./step_05_attention_v2/) | Scaled dot-product attention | Ch3.2 | `python attention.py` |
| [06](./step_06_attention_v3/) | Multi-head + causal mask | Ch3.3-4 | `python attention.py` |
| [07](./step_07_transformer_block/) | Full transformer block | Ch4 | `python block.py` |
| [08](./step_08_pretrain/) | Pre-train mini-GPT | Ch5 | `python pretrain.py` |
| [09](./step_09_experiment_zoo/) | Ablations (Goal B heart) | All | per-experiment scripts |
| | | | |
| **Fine-tuning track** | | | |
| [10](./step_10_classification_finetune/) | Classification FT (freeze vs full) | Ch6 | `python finetune.py` |
| [11](./step_11_instruction_finetune/) | Instruction FT (Alpaca format) | Ch7 | `python finetune.py` |
| [12](./step_12_dpo_preference/) | DPO preference tuning | Ch8 | `python dpo.py` |
| [13](./step_13_huggingface_framework/) | HuggingFace + LoRA + SFT (framework) | beyond book | `python hf_lora_sft.py` |

## Setup

```bash
cd llm-from-scratch-lab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Hardware: a CPU works for steps 1–7 and most of step 9. Step 08 trains
a small GPT on CPU in ~3–5 minutes; a single GPU makes it ~30s.

## Usage pattern

```bash
cd step_01_tokenization
python tokenize.py              # baseline run — prints token IDs + vocab stats
# then edit tokenize.py to try your own modifications
```

Each step's README ends with a **"Experiments to try"** section —
suggested modifications that take 5–15 minutes each and reveal a real
property of the algorithm.

## Fine-tuning track (steps 10-13)

Steps 10-13 extend Goal B into fine-tuning territory:
- **10** Classification FT (Ch6) — replace LM head, freeze vs full FT
- **11** Instruction FT (Ch7) — same arch, Alpaca-style data
- **12** DPO (Ch8) — preference pairs, one-line loss vs full RLHF
- **13** HuggingFace framework — LoRA + `Trainer` doing steps 10-12 in ~30 LOC

Step 13 shows the production stack. Steps 10-12 teach you what the framework
is abstracting away so you can debug it.

## License

Apache-2.0. The Verdict excerpt in `assets/` is public domain.