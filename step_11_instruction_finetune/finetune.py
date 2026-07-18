"""Step 11 — Instruction fine-tuning (Ch7).

Concept: keep the LM objective, change the data format from raw text to
(instruction, response) pairs. Same architecture as step 08; the model
learns to "follow instructions" rather than just predict the next token.

Alpaca-style data format:
    {"instruction": "...", "input": "...", "output": "..."}

Run:
    python finetune.py
"""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "step_09_experiment_zoo"))
from _model import MiniGPT, char_tokenizer, make_data_loader
import torch, torch.nn.functional as F

# Toy Alpaca-style instruction dataset (8 examples)
INSTRUCTION_DATA = [
    {"instruction": "Translate to French", "input": "hello", "output": "bonjour"},
    {"instruction": "Translate to French", "input": "goodbye", "output": "au revoir"},
    {"instruction": "Translate to French", "input": "thank you", "output": "merci"},
    {"instruction": "Translate to French", "input": "yes", "output": "oui"},
    {"instruction": "Capitalize", "input": "hello world", "output": "HELLO WORLD"},
    {"instruction": "Capitalize", "input": "openai", "output": "OPENAI"},
    {"instruction": "Reverse the string", "input": "hello", "output": "olleh"},
    {"instruction": "Reverse the string", "input": "abc", "output": "cba"},
]

PROMPT_TPL = "Instruction: {instruction}\nInput: {input}\nResponse: "
FULL_TPL = PROMPT_TPL + "{output}"


def build_training_corpus():
    """Build concatenated (prompt, completion) pairs as plain text."""
    out = []
    for ex in INSTRUCTION_DATA:
        prompt = PROMPT_TPL.format(instruction=ex["instruction"], input=ex["input"])
        full = FULL_TPL.format(instruction=ex["instruction"], input=ex["input"], output=ex["output"])
        out.append(full)
    return "\n\n".join(out)


def train_inst_ft(steps: int = 200, lr: float = 5e-4) -> tuple[list[float], callable]:
    """SFT on the Alpaca-style corpus. Returns (losses, gen_fn)."""
    torch.manual_seed(0)
    text = build_training_corpus()
    ids, itos = char_tokenizer(text)
    stoi = {c: i for c, i in itos.items()}
    data = torch.tensor(ids, dtype=torch.long)

    model = MiniGPT(len(itos), d=128, h=4, n_layers=4, max_len=128)
    loader = make_data_loader(data, batch=8)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    losses = []
    for step in range(steps):
        x, y = loader()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, len(itos)), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())

    def generate(prompt: str, max_new: int = 30) -> str:
        model.eval()
        with torch.no_grad():
            ctx = torch.tensor([[stoi.get(c, 0) for c in prompt]])
            out = []
            for _ in range(max_new):
                logits = model(ctx[:, -model.max_len:])[0, -1] / 0.7
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1).item()
                out.append(nxt)
                ctx = torch.cat([ctx, torch.tensor([[nxt]])], dim=1)
        return prompt + "".join(itos[i] for i in out)
    return losses, generate


if __name__ == "__main__":
    losses, gen = train_inst_ft(steps=200)
    print(f"[step_11] final loss: {losses[-1]:.4f} (from {losses[0]:.4f})")

    # Test on held-out instructions (not in training set, same template)
    print("\n[step_11] generations on similar instructions:")
    for prompt in [
        "Instruction: Translate to French\nInput: please\nResponse: ",
        "Instruction: Capitalize\nInput: machine learning\nResponse: ",
        "Instruction: Reverse the string\nInput: test\nResponse: ",
    ]:
        out = gen(prompt)
        # only show what comes after "Response:"
        body = out.split("Response: ", 1)[-1].split("\n")[0]
        print(f"  prompt={prompt.splitlines()[-2].split(': ',1)[1]!r:25s}  →  {body!r}")

    print(f"\n[step_11] KEY: same architecture as step 08 — only data format changed.")
    print(f"[step_11] Next: step 13 shows HuggingFace TRL's SFTTrainer doing this in ~30 LOC.")
