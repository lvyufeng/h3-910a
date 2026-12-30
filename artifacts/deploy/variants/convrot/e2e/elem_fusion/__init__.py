"""C166 elementwise candidate for the MiniMax-H3 DiT block driver.

See ``ops.py`` for the bit-exact primitives and ``driver.py`` for the drop-in
``long_block._once`` replacement.  Importing this package has no side effects.
"""
from __future__ import annotations

try:
    from .ops import (bf16_rne_expanded, bf16_rne_expanded_nozero,
                      bf16_rne_expanded_nocast, bf16_rne_expanded_remainder,
                      bf16_rne_expanded_integer, bf16_rne_expanded_cast,
                      BF16_VARIANTS, make_one_plus, rms, shifted, gated,
                      rotate, swiglu_act, attention_local, bank_copy)
    from .driver import make_once, install, restore
except ImportError:  # pragma: no cover - flat import used by the e2e workers
    from ops import (bf16_rne_expanded, bf16_rne_expanded_nozero,
                     bf16_rne_expanded_nocast, bf16_rne_expanded_remainder,
                     bf16_rne_expanded_integer, bf16_rne_expanded_cast,
                     BF16_VARIANTS, make_one_plus, rms, shifted, gated,
                     rotate, swiglu_act, attention_local, bank_copy)
    from driver import make_once, install, restore

__all__ = [
    'bf16_rne_expanded', 'bf16_rne_expanded_nozero',
    'bf16_rne_expanded_nocast', 'bf16_rne_expanded_remainder',
    'bf16_rne_expanded_integer', 'bf16_rne_expanded_cast', 'BF16_VARIANTS',
    'make_one_plus', 'rms', 'shifted', 'gated', 'rotate', 'swiglu_act',
    'attention_local', 'bank_copy', 'make_once', 'install', 'restore',
]
