"""C166 candidate mount point: source-only runtime substitution for ``_once``.

This is deliberately **not** a launcher and does not import torch, torch_npu or
any e2e worker at module import time.  A future registered C166 worker should
install the candidate after the existing store/attention setup, e.g.::

    import c166_once
    previous = c166_once.install(p.core.lb, phase=...)
    try:
        ...
    finally:
        c166_once.restore(p.core.lb, previous)

``phase`` is an optional ``phase(name, seconds)`` callback matching the C165
attribution keys.  When omitted, the driver samples no timers.

No pinned/inherited file is modified: only ``long_block._once`` is rebound in
the running process, exactly like the C165 worker's ``_wrap_once``.
"""

from __future__ import annotations

try:
    from elem_fusion.driver import make_once, install, restore
except ImportError:  # pragma: no cover - only when cwd is not the e2e dir
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from elem_fusion.driver import make_once, install, restore

__all__ = ['make_once', 'install', 'restore']
