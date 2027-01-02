"""C170 two-transient-slot runtime substitution (see ``two_slot.py``)."""
from . import two_slot
from .two_slot import (
    TRANSIENT_SLOTS, SLOT_COUNT, DEVICE_SLOT_BYTES, BASELINE_PAYLOAD_BYTES,
    STORE_PAYLOAD_BYTES, EXTRA_SLOT_BYTES, slot_for, TwoSlotPlan, TwoSlotStore,
    NoCopyCache, TwoSlotCandidate, open_store, ls_module, cache_module,
)

__all__ = [
    'two_slot', 'TRANSIENT_SLOTS', 'SLOT_COUNT', 'DEVICE_SLOT_BYTES',
    'BASELINE_PAYLOAD_BYTES', 'STORE_PAYLOAD_BYTES', 'EXTRA_SLOT_BYTES',
    'slot_for', 'TwoSlotPlan', 'TwoSlotStore', 'NoCopyCache',
    'TwoSlotCandidate', 'open_store', 'ls_module', 'cache_module',
]
