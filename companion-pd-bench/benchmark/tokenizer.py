"""Tokenizer adapters.

The benchmark sends *token ids* to the server (``/v1/completions`` accepts a list of ints),
so the prompt length and the token sequence are fully controlled and identical between the
prefill and decode instances in PD mode.

``get_tokenizer("mock")`` returns a whitespace tokenizer used for CPU dry runs.
"""
from __future__ import annotations

from functools import lru_cache


class MockTokenizer:
    """1 whitespace-separated word == 1 token. Only for dry runs without a GPU/HF access."""

    name = "mock"

    def __init__(self) -> None:
        self.w2i: dict[str, int] = {}
        self.i2w: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        out = []
        for w in text.split():
            i = self.w2i.get(w)
            if i is None:
                i = 1000 + len(self.w2i)
                self.w2i[w] = i
                self.i2w[i] = w
            out.append(i)
        return out

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.i2w.get(i, "?") for i in ids)

    def render_chat(self, messages: list[dict]) -> list[int]:
        text = "".join(f"<|im_start|>{m['role']} {m['content']} <|im_end|> " for m in messages)
        return self.encode(text + "<|im_start|>assistant")


class HFTokenizer:
    def __init__(self, name: str) -> None:
        from transformers import AutoTokenizer

        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def render_chat(self, messages: list[dict]) -> list[int]:
        # Render to text first, then encode: apply_chat_template(tokenize=True) changed its
        # return type across transformers versions.
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)


@lru_cache(maxsize=4)
def get_tokenizer(name: str):
    if name == "mock":
        return MockTokenizer()
    return HFTokenizer(name)
