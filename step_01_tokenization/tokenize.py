"""Step 01 — Regex-based word tokenizer (educational, Ch1).

Demonstrates the simplest possible tokenization: split text on word boundaries
and punctuation, build a vocabulary, encode/decode round-trip.

Why start here: this is the *minimum viable* tokenizer. BPE / WordPiece / Unigram
are all variations on the same idea. Get this working and you'll understand
what BPE adds (subword granularity + learned merges).

Run:
    python tokenize.py
"""
from __future__ import annotations
import re
from pathlib import Path

CORPUS_PATH = Path(__file__).parent.parent / "assets" / "the_verdict.txt"

# Match word (letters), number (digits), or single punctuation/whitespace char.
TOKEN_RE = re.compile(r"""[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]""")


def tokenize(text: str) -> list[str]:
    """Split text into a list of token strings."""
    return TOKEN_RE.findall(text)


def build_vocab(tokens: list[str]) -> dict[str, int]:
    """Sorted-unique mapping: token -> integer id."""
    return {tok: i for i, tok in enumerate(sorted(set(tokens)))}


class Tokenizer:
    """Minimal word-level tokenizer with encode/decode + vocab.

    encode: list[str] -> list[int]
    decode: list[int] -> str
    """

    def __init__(self, text: str):
        self.tokens = tokenize(text)
        self.vocab = build_vocab(self.tokens)
        self.inv_vocab = {i: t for t, i in self.vocab.items()}
        print(f"[step_01] vocab size: {len(self.vocab):,} unique tokens")
        print(f"[step_01] corpus tokens: {len(self.tokens):,}")

    def encode(self, text: str) -> list[int]:
        return [self.vocab[t] for t in tokenize(text) if t in self.vocab]

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            tok = self.inv_vocab.get(i, "<unk>")
            # Glue back punctuation tightly; spaces go between words
            if tok in ".,!?;:'\"":
                if out:
                    out[-1] = out[-1] + tok
                else:
                    out.append(tok)
            else:
                out.append(tok)
        return " ".join(out)


if __name__ == "__main__":
    corpus = CORPUS_PATH.read_text()
    tok = Tokenizer(corpus)

    sample = "She stood against the window of the shop."
    ids = tok.encode(sample)
    print(f"\n[step_01] sample: {sample!r}")
    print(f"[step_01] encoded ({len(ids)} tokens): {ids[:20]}{'...' if len(ids) > 20 else ''}")
    print(f"[step_01] decoded: {tok.decode(ids)!r}")
    print(f"[step_01] round-trip ok: {tok.decode(ids).lower() == sample.lower()}")

    # Show top 15 most frequent tokens (sanity check)
    from collections import Counter
    c = Counter(tok.tokens)
    print(f"\n[step_01] top-15 frequent tokens: {c.most_common(15)}")