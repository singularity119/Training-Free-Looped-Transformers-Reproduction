"""Training-free looped transformer reproduction helpers."""

from tflt.config import LoopConfig

__all__ = ["LoopConfig", "apply_loop_wrapper", "looped_model"]

__version__ = "0.1.0"


def __getattr__(name):
    """Keep offline parsers independent of the optional model runtime."""
    if name in {"apply_loop_wrapper", "looped_model"}:
        from tflt import wrapper
        value = getattr(wrapper, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
