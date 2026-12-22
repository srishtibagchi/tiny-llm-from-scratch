"""Byte-level BPE with deterministic, frequency-weighted merges."""

import json
from collections import Counter
from pathlib import Path

import regex

_PRETOKEN = regex.compile(r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
_BYTES = tuple(bytes([i]) for i in range(256))


def _special_pattern(tokens):
    if not tokens:
        return None
    alternatives = "|".join(regex.escape(token) for token in sorted(tokens, key=len, reverse=True))
    return regex.compile(f"({alternatives})")


def _knit(ids, pair, replacement):
    result = []
    i = 0
    while i < len(ids):
        if ids[i:i + 2] == pair:
            result.append(replacement)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return tuple(result)


class BPETokenizer:
    def __init__(self, special_tokens=(), merges=()):
        self.special_tokens = tuple(special_tokens)
        if any(not token for token in self.special_tokens) or len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("Special tokens must be nonempty and unique")
        self._special_ids = {token: 256 + i for i, token in enumerate(self.special_tokens)}
        self._specials = _special_pattern(self.special_tokens)
        self.merges = tuple(tuple(pair) for pair in merges)
        vocabulary = [*_BYTES, *(token.encode("utf-8") for token in self.special_tokens)]
        self._merge_ids = {}
        for pair in self.merges:
            left, right = pair
            if pair in self._merge_ids or any(idx < 0 or idx >= len(vocabulary) or 256 <= idx < 256 + len(self.special_tokens) for idx in pair):
                raise ValueError(f"Invalid BPE merge: {pair}")
            self._merge_ids[pair] = len(vocabulary)
            vocabulary.append(vocabulary[left] + vocabulary[right])
        self.vocab = tuple(vocabulary)

    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens=()):
        base = cls(special_tokens)
        vocabulary = list(base.vocab)
        if vocab_size < len(vocabulary):
            raise ValueError("Vocabulary must fit all 256 bytes and the special tokens")
        pieces = base._specials.split(text) if base._specials else [text]
        words = Counter(
            tuple(match.group().encode("utf-8"))
            for piece in pieces if piece not in base._special_ids
            for match in _PRETOKEN.finditer(piece)
        )
        merges = []
        while len(vocabulary) < vocab_size:
            counts = Counter()
            for word, frequency in words.items():
                for pair in zip(word, word[1:]):
                    counts[pair] += frequency
            if not counts:
                break
            pair = max(counts, key=lambda p: (counts[p], vocabulary[p[0]], vocabulary[p[1]], p))
            new_words = Counter()
            for word, frequency in words.items():
                new_words[_knit(word, pair, len(vocabulary))] += frequency
            words = new_words
            merges.append(pair)
            vocabulary.append(vocabulary[pair[0]] + vocabulary[pair[1]])
        return cls(base.special_tokens, merges)

    def encode(self, text: str) -> list[int]:
        result = []
        pieces = self._specials.split(text) if self._specials else [text]
        for piece in pieces:
            if piece in self._special_ids:
                result.append(self._special_ids[piece])
                continue
            for match in _PRETOKEN.finditer(piece):
                word = tuple(match.group().encode("utf-8"))
                while True:
                    candidates = (pair for pair in zip(word, word[1:]) if pair in self._merge_ids)
                    best = min(candidates, key=self._merge_ids.__getitem__, default=None)
                    if best is None:
                        break
                    word = _knit(word, best, self._merge_ids[best])
                result.extend(word)
        return result

    def decode(self, ids) -> str:
        pieces = []
        for idx in ids:
            if not 0 <= idx < len(self.vocab):
                raise ValueError(f"Unknown token ID: {idx}")
            pieces.append(self.vocab[idx])
        # A generated sequence can contain an incomplete UTF-8 code point.
        return b"".join(pieces).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"special_tokens": self.special_tokens, "merges": self.merges}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
