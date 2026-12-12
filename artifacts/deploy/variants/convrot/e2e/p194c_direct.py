"""Synchronous host-to-device transfer of an exact immutable CPython byte string.

The caller owns device identity, proof of destination capacity, and fences before
reuse and after copy. Never make a writable view of bytes, return a host pointer,
or let an asynchronous DMA outlive its owner. No implicit fallback or async API.
"""
import ctypes as C
import sys

# Use a private prototype: changing ctypes.pythonapi.PyBytes_AsString.restype
# would affect unrelated users of that shared ctypes function object.
_address = C.PYFUNCTYPE(C.c_void_p, C.py_object)(('PyBytes_AsString', C.pythonapi))
MAX_BYTES = 28672 * 5376


def copy_immutable(memcpy, dst_address, capacity, payload):
    """One synchronous aclrtMemcpy(..., ACL_MEMCPY_HOST_TO_DEVICE), no alignment cast."""
    if (sys.implementation.name != 'cpython' or C.sizeof(C.c_void_p) != 8 or
            type(dst_address) is not int or dst_address <= 0 or dst_address % 32 or
            type(capacity) is not int or not 0 < capacity <= MAX_BYTES or
            dst_address + capacity > 1 << 64 or type(payload) is not bytes or len(payload) != capacity):
        raise ValueError('bad immutable host span or device destination')
    pointer = _address(payload)
    if not pointer:
        raise ValueError('null source')
    # payload is a strong reference through the entire synchronous call. Its
    # explicit length, not a C string terminator, includes all embedded zeros.
    status = memcpy(dst_address, capacity, pointer, len(payload), 1)
    if type(status) is not int or status != 0:
        raise RuntimeError('aclrtMemcpy H2D failed: ' + str(status))
