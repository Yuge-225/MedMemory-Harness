from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Generic, Sequence, TypeVar

from .tokenization import TokenCounter


T = TypeVar("T")


class ContextBudgetExceeded(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ContextBudget:
    max_input_tokens: int
    max_output_tokens: int
    reserved_instruction_tokens: int = 0
    overflow_policy: str = "error"

    def __post_init__(self) -> None:
        if self.max_input_tokens < 1:
            raise ValueError("max_input_tokens must be at least 1")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        if self.reserved_instruction_tokens < 0:
            raise ValueError("reserved_instruction_tokens cannot be negative")
        if self.reserved_instruction_tokens >= self.max_input_tokens:
            raise ValueError("reserved_instruction_tokens must be smaller than max_input_tokens")
        if self.overflow_policy not in {"error", "drop_oldest", "drop_newest"}:
            raise ValueError(
                "overflow_policy must be error, drop_oldest, or drop_newest"
            )

    @property
    def available_context_tokens(self) -> int:
        return self.max_input_tokens - self.reserved_instruction_tokens

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ContextBudget":
        return cls(
            max_input_tokens=int(value["max_input_tokens"]),
            max_output_tokens=int(value["max_output_tokens"]),
            reserved_instruction_tokens=int(value.get("reserved_instruction_tokens", 0)),
            overflow_policy=str(value.get("overflow_policy", "error")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ContextSelection(Generic[T]):
    items: tuple[T, ...]
    text: str
    token_accounting: dict[str, Any]


def select_context_items(
    items: Sequence[T],
    render: Callable[[T], str],
    *,
    token_counter: TokenCounter | None = None,
    budget: ContextBudget | None = None,
) -> ContextSelection[T]:
    if budget is not None and token_counter is None:
        raise ValueError("A token counter is required when a context budget is provided")

    selected = list(items)

    def render_selected() -> str:
        return "\n".join(render(item) for item in selected)

    text = render_selected()
    original_count = len(selected)
    original_tokens = token_counter.count(text) if token_counter else None

    if budget and original_tokens is not None and original_tokens > budget.available_context_tokens:
        if budget.overflow_policy == "error":
            raise ContextBudgetExceeded(
                f"Context requires {original_tokens} tokens but only "
                f"{budget.available_context_tokens} are available"
            )
        while selected:
            if budget.overflow_policy == "drop_oldest":
                selected.pop(0)
            else:
                selected.pop()
            text = render_selected()
            if token_counter.count(text) <= budget.available_context_tokens:
                break

    used_tokens = token_counter.count(text) if token_counter else None
    dropped_items = original_count - len(selected)
    accounting: dict[str, Any] = {
        "tokenizer": token_counter.metadata() if token_counter else None,
        "max_input_tokens": budget.max_input_tokens if budget else None,
        "max_output_tokens": budget.max_output_tokens if budget else None,
        "reserved_instruction_tokens": budget.reserved_instruction_tokens if budget else 0,
        "available_context_tokens": budget.available_context_tokens if budget else None,
        "original_context_tokens": original_tokens,
        "used_context_tokens": used_tokens,
        "remaining_context_tokens": (
            budget.available_context_tokens - used_tokens
            if budget and used_tokens is not None
            else None
        ),
        "original_items": original_count,
        "included_items": len(selected),
        "dropped_items": dropped_items,
        "truncated": dropped_items > 0,
        "overflow_policy": budget.overflow_policy if budget else None,
    }
    return ContextSelection(items=tuple(selected), text=text, token_accounting=accounting)
