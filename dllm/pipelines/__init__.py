"""Load model pipelines. Try with python -c 'import dllm.pipelines'."""

from importlib import import_module as _import_module

from . import a2d, bert, dream, editflow, fastdllm, llada, llada2, llada21, tse

__all__ = ["a2d", "bert", "dream", "editflow", "fastdllm", "llada", "llada2", "llada21", "rl", "tse"]


def __getattr__(name: str):
    if name == "rl":
        # The RL trainer has dependencies outside the standard evaluation environment.
        return _import_module(".rl", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
