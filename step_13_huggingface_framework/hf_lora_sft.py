"""Step 13 — HuggingFace framework equivalent.

What steps 10/11/12 did from scratch, HuggingFace does in ~30 LOC:
- transformers.AutoModelForCausalLM (load pretrained)
- peft.LoraConfig (wrap Linear layers with LoRA adapter)
- transformers.Trainer (training loop, mixed precision, logging)

LoRA = Low-Rank Adaptation. Only train a tiny fraction of params (~0.1%),
keep the rest frozen. Modern default for fine-tuning.

Run:
    pip install transformers peft datasets accelerate
    python hf_lora_sft.py
"""
from __future__ import annotations
from pathlib import Path
import torch
import random
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType


# Tiny toy SFT dataset (Alpaca-style, same as step_11)
SFT_DATA = [
    {"instruction": "Translate to French", "input": "hello", "output": "bonjour"},
    {"instruction": "Translate to French", "input": "goodbye", "output": "au revoir"},
    {"instruction": "Translate to French", "input": "thank you", "output": "merci"},
    {"instruction": "Capitalize", "input": "hello world", "output": "HELLO WORLD"},
    {"instruction": "Reverse the string", "input": "hello", "output": "olleh"},
] * 20  # repeat to make it not too tiny

PROMPT_TPL = "Instruction: {instruction}\nInput: {input}\nResponse: {output}"


def main():
    random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    # Tiny model — runs on CPU in a minute. Swap to "gpt2" or "sshleifer/tiny-gpt2" for variety.
    model_name = "sshleifer/tiny-gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # --- LoRA: only train a tiny fraction of params ---
    lora_config = LoraConfig(
        r=8,                        # rank of the low-rank matrices
        lora_alpha=32,              # scaling
        target_modules=["c_attn"],  # which Linear layers to wrap (model-specific!)
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    trainable, total = 0, 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"[step_13] trainable params: {trainable:,} / {total:,}  ({100*trainable/total:.2f}%)")

    # --- Tokenize dataset ---
    def format_and_tok(ex):
        text = PROMPT_TPL.format(instruction=ex["instruction"], input=ex["input"], output=ex["output"])
        tokens = tokenizer(text, truncation=True, max_length=128, padding="max_length")
        tokens["labels"] = tokens["input_ids"].copy()  # causal LM: predict every token
        return tokens

    ds = Dataset.from_list(SFT_DATA).map(format_and_tok, remove_columns=["instruction", "input", "output"])

    # --- Trainer ---
    args = TrainingArguments(
        output_dir=str(Path(__file__).parent / "out"),
        num_train_epochs=3,
        per_device_train_batch_size=8,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        fp16=False,  # set True if you have GPU
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    print("[step_13] starting training...")
    trainer.train()

    # --- Inference: try a few prompts ---
    print("\n[step_13] generations after SFT:")
    model.eval()
    model_device = next(model.parameters()).device
    for prompt in ["Instruction: Translate to French\nInput: please\nResponse: ",
                   "Instruction: Capitalize\nInput: deep learning\nResponse: ",
                   "Instruction: Reverse the string\nInput: hello world\nResponse: "]:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model_device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7)
        gen = tokenizer.decode(out[0], skip_special_tokens=True)
        body = gen.split("Response: ", 1)[-1].split("\n")[0]
        print(f"  → {body!r}")

    # --- Save LoRA adapter (small, ~few MB) ---
    adapter_dir = Path(__file__).parent / "lora_adapter"
    model.save_pretrained(adapter_dir)
    print(f"\n[step_13] LoRA adapter saved to {adapter_dir} (only {trainable:,} params)")
    print(f"[step_13] Reload with: PeftModel.from_pretrained(base, '{adapter_dir}')")


if __name__ == "__main__":
    main()
