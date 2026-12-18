"""Minimal CLIP BPE tokenizer (pure Python), read from tokenizer.json.

The same algorithm as OpenAI's simple_tokenizer. It replaces the `tokenizers` package,
which would pull in huggingface_hub and an HTTP stack this project does not need.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

SOT, EOT = "<|startoftext|>", "<|endoftext|>"
# re has no \p{L}; [^\W\d_] = letters, \d = digits, the rest = punctuation runs
_PAT = re.compile(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+",
                  re.IGNORECASE)


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class ClipTokenizer:
    def __init__(self, path: Path):
        model = json.loads(Path(path).read_text(encoding="utf-8"))["model"]
        self.vocab: dict[str, int] = model["vocab"]
        merges = [tuple(m.split()) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.byte_enc = _bytes_to_unicode()
        self.sot, self.eot = self.vocab[SOT], self.vocab[EOT]
        self._bpe = lru_cache(maxsize=4096)(self._bpe_uncached)

    def _bpe_uncached(self, token: str) -> tuple[str, ...]:
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    out.append(word[i] + word[i + 1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            word = tuple(out)
        return word

    def encode(self, text: str, max_len: int = 77) -> list[int]:
        text = re.sub(r"\s+", " ", text).strip().lower()
        ids = [self.sot]
        for tok in _PAT.findall(text):
            tok = "".join(self.byte_enc[b] for b in tok.encode("utf-8"))
            ids += [self.vocab[p] for p in self._bpe(tok)]
        return ids[: max_len - 1] + [self.eot]
