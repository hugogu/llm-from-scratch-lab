"""Step 02 — Minimal BPE (Byte-Pair Encoding) tokenizer, Ch1 advanced.

Implements the core BPE loop: find the most-frequent adjacent pair, merge
it into a new symbol, repeat. Demonstrates the trade-off between vocab
size and sequence length.

Run:
    python bpe.py
"""
from __future__ import annotations
import re
from collections import Counter
from pathlib import Path

CORPUS_PATH = Path(__file__).parent.parent / "assets" / "the_verdict.txt"
NUM_MERGES = 300

# Whitespace-split into words (keep punctuation as separate tokens via pre-split)
PRE_SPLIT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


def get_word_counts(text: str) -> Counter:
    """Tokenize text into words, return Counter of word -> frequency."""
    words = PRE_SPLIT.findall(text)
    return Counter(words)


def get_pair_stats(vocab: dict[tuple[str, ...], int]) -> Counter:
    """For each adjacent pair in each word, sum frequency across vocab."""
    pairs = Counter()
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs


def merge_pair(vocab: dict[tuple[str, ...], int], pair: tuple[str, str]) -> dict[tuple[str, ...], int]:
    """Replace every occurrence of `pair` in each word with the merged symbol."""
    new_vocab: dict[tuple[str, ...], int] = {}
    bigram = pair
    for word, freq in vocab.items():
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == bigram[0] and word[i + 1] == bigram[1]:
                new_word.append(word[i] + word[i + 1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_vocab[tuple(new_word)] = freq
    return new_vocab


def train_bpe(text: str, num_merges: int = NUM_MERGES) -> tuple[list[tuple[str, str]], dict[tuple[str, ...], int]]:
    """Returns (merges, final_vocab). Each merge is (a, b) -> 'ab'."""
    word_counts = get_word_counts(text)
    vocab = {tuple(word) + ("</w>",): freq for word, freq in word_counts.items()}
    merges = []
    for i in range(num_merges):
        pairs = get_pair_stats(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        vocab = merge_pair(vocab, best)
        merges.append(best)
        if i < 10 or i % 50 == 0:
            print(f"[step_02] merge {i + 1:3d}: {best[0]} + {best[1]} -> {best[0] + best[1]!r}  freq={pairs[best]}")
    return merges, vocab


def encode(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Apply merges in order to a single word. Returns list of subword strings."""
    tokens = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        out = []
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        tokens = out
    return tokens


if __name__ == "__main__":
    corpus = CORPUS_PATH.read_text()
    print(f"[step_02] corpus: {len(corpus)} chars, {len(corpus.split()):,} words")

    merges, vocab = train_bpe(corpus, num_merges=NUM_MERGES)
    final_vocab = sorted({sym for word in vocab for sym in word})
    print(f"\n[step_02] BPE trained: {len(merges)} merges, {len(final_vocab)} final vocab symbols")

    # Encode two test strings: one in-vocab, one with OOV
    for sample in ["the shop", "kubernetes cluster", "She stood"]:
        toks = encode(sample, merges)
        print(f"\n[step_02] encode({sample!r}) -> {toks}")

    # Compare OOV with step 01 word-level tokenizer (which would output <unk>)
    print("\n[step_02] BPE handles OOV gracefully: 'kubernetes' splits into subwords, not <unk>")
