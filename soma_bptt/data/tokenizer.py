"""The ONLY tokenizer in SOMA-BPTT: tiktoken ``o200k_base`` plus the SOMA special tokens.

o200k_base has 200,019 ids (0..199,998 BPE ranks, ``<|endoftext|>`` = 199,999,
``<|endofprompt|>`` = 200,018). The SOMA special tokens are appended ABOVE that range so no
existing id is ever reused (spec section 3). Text is always encoded with ``encode_ordinary``:
a document that happens to contain the literal string ``<|segment|>`` is tokenized as text,
never as the control token. Control tokens are inserted explicitly by the packing code.

Token ids exceed uint16, so every on-disk token is uint32 (spec section 3).
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
import tiktoken

BASE_ENCODING = "o200k_base"
TOKEN_DTYPE = np.uint32

# Order matters: ids are assigned in this order starting at the base vocab size.
# Section 3 lists the first six (im_start/im_end/tool_call/tool_result/segment/memory_write);
# the two ``end_*`` tokens are required by the call format of section 9.2.
SOMA_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|tool_call|>",
    "<|end_tool_call|>",
    "<|tool_result|>",
    "<|end_tool_result|>",
    "<|segment|>",
    "<|memory_write|>",
)
VOCAB_PAD_MULTIPLE = 64   # embedding/head rows are padded to a multiple of 64 (matmul friendly)


class SomaTokenizer:
    """tiktoken o200k_base + SOMA control tokens. Thread-safe (tiktoken is)."""

    def __init__(self) -> None:
        base = tiktoken.get_encoding(BASE_ENCODING)
        specials = dict(base._special_tokens)
        n_base = base.n_vocab
        for i, tok in enumerate(SOMA_SPECIAL_TOKENS):
            assert tok not in specials, f"{tok} already exists in {BASE_ENCODING}"
            specials[tok] = n_base + i
        self.enc = tiktoken.Encoding(
            name="o200k_soma",
            pat_str=base._pat_str,
            mergeable_ranks=base._mergeable_ranks,
            special_tokens=specials,
        )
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

    # ── text <-> ids ───────────────────────────────────────────────────────────────────
    def encode(self, text: str) -> list[int]:
        """Plain text -> ids. Never parses control tokens out of the text."""
        return self.enc.encode_ordinary(text)

    def encode_batch(self, texts: Sequence[str], num_threads: int = 8) -> list[list[int]]:
        return self.enc.encode_ordinary_batch(list(texts), num_threads=num_threads)

    def decode(self, ids: Iterable[int]) -> str:
        return self.enc.decode([int(i) for i in ids])

    def special_id(self, name: str) -> int:
        return self.specials[name]

    def is_special(self, token_id: int) -> bool:
        return token_id >= self.n_base - 1 and token_id in self.specials.values()

    # ── document framing (the markers the packer relies on) ───────────────────────────
    def encode_document(self, text: str) -> np.ndarray:
        """``<|segment|> text <|endoftext|>`` as uint32."""
        ids = self.encode(text)
        out = np.empty(len(ids) + 2, dtype=TOKEN_DTYPE)
        out[0] = self.segment
        out[1:-1] = ids
        out[-1] = self.eot
        return out

    def encode_files(self, files: Sequence[str]) -> np.ndarray:
        """Repo-level document: ``<|segment|> file_1 <|segment|> file_2 ... <|endoftext|>``.
        Every file boundary is a segment boundary (router decision point, memory write)."""
        parts = []
        for ids in self.encode_batch(files):
            parts.append(np.array([self.segment], dtype=TOKEN_DTYPE))
            parts.append(np.asarray(ids, dtype=TOKEN_DTYPE))
        parts.append(np.array([self.eot], dtype=TOKEN_DTYPE))
        return np.concatenate(parts)

    # ── identity ───────────────────────────────────────────────────────────────────────
    def hash(self) -> str:
        """Short content hash of (base encoding, special token table); stored in shard indexes
        and checkpoints so mismatched data/model vocabularies are caught at load time."""
        payload = json.dumps({"base": BASE_ENCODING, "specials": sorted(self.specials.items())}).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_json(self) -> dict:
        return {"base_encoding": BASE_ENCODING, "n_base": self.n_base, "n_vocab": self.n_vocab,
                "vocab_size_padded": self.vocab_size, "specials": self.specials, "hash": self.hash()}


@lru_cache(maxsize=1)
def get_tokenizer() -> SomaTokenizer:
    return SomaTokenizer()
