"""Small append-only trace for an isolated H3 diagnostic process.

A host return is not device completion. A flushed enter/return event survives a
supervisor timeout; only a successful fence emits ready. Nothing recorded here
is a model input or used to choose an inference path.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import wraps
import json
from pathlib import Path
import time


class BoundaryTrace:
    def __init__(self, stream, rank, synchronize):
        self.stream = stream
        self.rank = rank
        self.synchronize = synchronize
        self.case = None

    def emit(self, boundary, state, **facts):
        row = {"rank": self.rank, "case": self.case, "boundary": boundary,
               "state": state, "monotonic_s": time.monotonic(), **facts}
        self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.stream.flush()

    @contextmanager
    def span(self, boundary, *, fence=False):
        self.emit(boundary, "enter")
        try:
            yield
            self.emit(boundary, "returned")
            if fence:
                self.synchronize()
                self.emit(boundary, "ready")
        except BaseException as exc:
            self.emit(boundary, "error", error_type=type(exc).__name__)
            raise

    def watch(self, stack: ExitStack, owner, name, boundary, *, fence=False, observe=None):
        """Call the exact original with its own arguments, then return its result."""
        original = getattr(owner, name)
        had_local = name in vars(owner)
        local = vars(owner).get(name)

        @wraps(original)
        def observed(*args, **kwargs):
            with self.span(boundary, fence=fence):
                result = original(*args, **kwargs)
            if observe is not None:
                with self.span(f"{boundary}.observation"):
                    observe(result)
            return result

        setattr(owner, name, observed)

        def restore():
            if had_local:
                setattr(owner, name, local)
            else:
                delattr(owner, name)

        stack.callback(restore)


@contextmanager
def open_trace(path: Path, rank, synchronize):
    with path.open("x", encoding="utf-8", buffering=1) as stream:
        yield BoundaryTrace(stream, rank, synchronize)
