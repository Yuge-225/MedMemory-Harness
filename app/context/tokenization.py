from __future__ import annotations

import importlib.metadata
import re
from abc import ABC, abstractmethod
from typing import Any


class TokenCounter(ABC):
    name: str
    version: str
    exact: bool

    @abstractmethod
    def encode(self, text: str) -> list[Any]:
        raise NotImplementedError

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "exact": self.exact,
        }


class RegexTokenCounter(TokenCounter):
    """Dependency-free approximation for tests, not backend-accurate accounting."""

    name = "regex-approximation"
    version = "1"
    exact = False
    _pattern = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

    def encode(self, text: str) -> list[str]:
        return self._pattern.findall(text)


class TiktokenTokenCounter(TokenCounter):
    exact = False

    def __init__(self, *, model: str | None = None, encoding: str = "cl100k_base"):
        try:
            import tiktoken
        except ImportError as exc:
            raise RuntimeError(
                "The tiktoken tokenizer requires the optional tiktoken package"
            ) from exc
        self.model = model
        self.encoding_name = encoding
        self.exact = False
        if model:
            try:
                self._encoding = tiktoken.encoding_for_model(model)
                self.exact = True
            except KeyError:
                self._encoding = tiktoken.get_encoding(encoding)
        else:
            self._encoding = tiktoken.get_encoding(encoding)
        self.name = f"tiktoken:{self._encoding.name}"
        try:
            self.version = importlib.metadata.version("tiktoken")
        except importlib.metadata.PackageNotFoundError:
            self.version = "unknown"

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text)

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "model": self.model,
            "encoding": self._encoding.name,
        }


class HuggingFaceTokenCounter(TokenCounter):
    exact = True

    def __init__(
        self,
        *,
        model: str,
        revision: str | None = None,
        trust_remote_code: bool = False,
    ):
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The Hugging Face tokenizer requires the optional transformers package"
            ) from exc
        self.model = model
        self.revision = revision
        self._tokenizer = AutoTokenizer.from_pretrained(
            model,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        self.name = f"huggingface:{model}"
        try:
            self.version = importlib.metadata.version("transformers")
        except importlib.metadata.PackageNotFoundError:
            self.version = "unknown"

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "model": self.model,
            "revision": self.revision,
        }


def build_token_counter(config: dict[str, Any] | None) -> TokenCounter:
    value = dict(config or {})
    kind = str(value.get("kind", "regex")).lower()
    if kind == "regex":
        return RegexTokenCounter()
    if kind == "tiktoken":
        return TiktokenTokenCounter(
            model=str(value["model"]) if value.get("model") else None,
            encoding=str(value.get("encoding", "cl100k_base")),
        )
    if kind == "huggingface":
        if not value.get("model"):
            raise ValueError("The huggingface tokenizer requires a model")
        return HuggingFaceTokenCounter(
            model=str(value["model"]),
            revision=str(value["revision"]) if value.get("revision") else None,
            trust_remote_code=bool(value.get("trust_remote_code", False)),
        )
    raise ValueError(
        f"Unknown tokenizer kind '{kind}'. Use regex, tiktoken, or huggingface."
    )
