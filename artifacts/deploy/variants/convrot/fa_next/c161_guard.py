"""C161 local guard shim. The capture probe uses a local always-true auth."""
CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'


def verified(root, key):
    raise RuntimeError('c161 capture does not use the historical guard')
