from .base import ScribeStrategy, StrategyError, TickInput, TickOutput
from .s0_full import S0FullRegenerate, S0PostVisit

STRATEGIES: dict[str, type[ScribeStrategy]] = {
    S0PostVisit.name: S0PostVisit,
    S0FullRegenerate.name: S0FullRegenerate,
}


def build_strategy(name: str, **options) -> ScribeStrategy:
    try:
        return STRATEGIES[name](**options)
    except KeyError as exc:
        raise ValueError(
            f"Unknown strategy '{name}'. Available: {', '.join(sorted(STRATEGIES))}"
        ) from exc


__all__ = [
    "STRATEGIES",
    "ScribeStrategy",
    "StrategyError",
    "TickInput",
    "TickOutput",
    "build_strategy",
]
