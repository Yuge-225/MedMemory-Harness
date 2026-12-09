"""Real-time scribe engine with pluggable memory strategies (see docs/REDESIGN_PLAN.md)."""

from .engine import ScribeEngine
from .trigger import TriggerConfig

__all__ = ["ScribeEngine", "TriggerConfig"]
