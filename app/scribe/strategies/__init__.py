from .base import ScribeStrategy, StrategyError, TickInput, TickOutput
from .s0_full import S0FullRegenerate, S0PostVisit
from .s1_rolling_draft import S1RollingDraft
from .s2_fact_pipeline import S2FactPipeline
from .s3_agent import S3SelfEditingAgent

STRATEGIES: dict[str, type[ScribeStrategy]] = {
    S0PostVisit.name: S0PostVisit,
    S0FullRegenerate.name: S0FullRegenerate,
    S1RollingDraft.name: S1RollingDraft,
    S2FactPipeline.name: S2FactPipeline,
    S3SelfEditingAgent.name: S3SelfEditingAgent,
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
