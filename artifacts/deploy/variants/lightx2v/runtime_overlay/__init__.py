"""Private runtime overlay for mixed-rank LightX2V Turbo LoRA (v1.0 4-step / v1.2 8-step).

Public surface:

* ``mapping``  -- pinned semantics transcribed from public commit 8656334235
* ``convert``  -- artifact validation and manager-ready tensor preparation
* ``overlay``  -- install()/uninstall() of the loader into an already-imported module
* ``probe``    -- on-host capability matrix (read-only, fail-closed)
* ``manifest`` -- literal identity pins; reports prefix-only source pins honestly
* ``proof``    -- CPU-only executable proof (no torch, no vLLM, no weights)

This is a **candidate overlay**, not an accepted deployment: activation requires
the on-host probe to pass and the staging owner to run the device path.
"""

from . import convert, manifest, mapping, overlay

__all__ = ["convert", "manifest", "mapping", "overlay"]
__version__ = "0.1.0"
