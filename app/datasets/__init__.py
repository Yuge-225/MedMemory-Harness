"""Dataset adapters that turn public corpora into replayable evaluation cases."""

from .cases import EvalCase, load_references, load_transcript, save_case_set

__all__ = ["EvalCase", "load_references", "load_transcript", "save_case_set"]
