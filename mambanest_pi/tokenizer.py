"""The tokenizer: tiktoken ``o200k_base`` plus the control tokens of the chat format.

o200k_base has 200,019 ids (0..199,998 are text, ``<|endoftext|>`` = 199,999). The eight control tokens below are added
above that range. Text is always encoded with ``encode_ordinary``: a message that holds the literal string
``<|im_start|>`` is read as text, never as the control token.

tiktoken downloads the o200k_base vocabulary once (about 3.6 MB) and keeps it in its own cache.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import tiktoken

BASE_ENCODING = "o200k_base"

# The order is fixed: ids are given in this order from the base vocabulary size up.
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|tool_call|>",
    "<|end_tool_call|>",
    "<|tool_result|>",
    "<|end_tool_result|>",
    "<|segment|>",
    "<|memory_write|>",
)
VOCAB_PAD_MULTIPLE = 64   # the output layer has a multiple of 64 rows


class Tokenizer:
    def __init__(self) -> None:
        base = tiktoken.get_encoding(BASE_ENCODING)
        specials = dict(base._special_tokens)
        n_base = base.n_vocab
        for i, tok in enumerate(SPECIAL_TOKENS):
            assert tok not in specials, f"{tok} already exists in {BASE_ENCODING}"
            specials[tok] = n_base + i
        self.enc = tiktoken.Encoding(name="o200k_mambanest", pat_str=base._pat_str, mergeable_ranks=base._mergeable_ranks, special_tokens=specials)
        self.n_base = n_base                      # 200,019
        self.n_vocab = self.enc.n_vocab           # 200,027
        self.vocab_size = -(-self.n_vocab // VOCAB_PAD_MULTIPLE) * VOCAB_PAD_MULTIPLE   # 200,064
        self.specials = specials
        self.eot = specials["<|endoftext|>"]
        self.segment = specials["<|segment|>"]
        self.memory_write = specials["<|memory_write|>"]
        self.im_start = specials["<|im_start|>"]
        self.im_end = specials["<|im_end|>"]
        self.tool_call = specials["<|tool_call|>"]
        self.end_tool_call = specials["<|end_tool_call|>"]
        self.tool_result = specials["<|tool_result|>"]
        self.end_tool_result = specials["<|end_tool_result|>"]

    def encode(self, text: str) -> list[int]:
        """Plain text -> ids. Control tokens are never parsed out of the text."""
        return self.enc.encode_ordinary(text)

    def decode(self, ids: Iterable[int]) -> str:
        return self.enc.decode([int(i) for i in ids])


@lru_cache(maxsize=1)
def get_tokenizer() -> Tokenizer:
    return Tokenizer()
