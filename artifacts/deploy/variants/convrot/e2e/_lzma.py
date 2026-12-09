"""Minimal _lzma placeholder for the stripped CPython build on ts-58.

The workflow interpreter (/home/h3-variants-21-cpython-20261130/venv) was built
without the lzma extension. `import lzma` then fails and, through
diffusers/transformers lazy loaders, surfaces as the misleading
"Could not import module 'BloomPreTrainedModel'". Local H3 weights are
safetensors, so no LZMA path is exercised; every real entry point raises instead
of returning wrong data. Copy this file into a private site directory that is
first on PYTHONPATH.
"""
CHECK_NONE = 0
CHECK_CRC32 = 1
CHECK_CRC64 = 4
CHECK_SHA256 = 10
FORMAT_AUTO = 0
FORMAT_XZ = 1
FORMAT_ALONE = 2
FORMAT_RAW = 3
FILTER_LZMA1 = 0x4000000000000001
FILTER_LZMA2 = 0x21
FILTER_X86 = 0x04
FILTER_IA64 = 0x06
FILTER_ARM = 0x07
FILTER_ARMTHUMB = 0x08
FILTER_POWERPC = 0x05
FILTER_SPARC = 0x09
FILTER_DELTA = 0x03
FILTER_CRYPTO = 0x4000000000000000


class LZMAError(Exception):
    pass


def _unsupported(*args, **kwargs):
    raise LZMAError('lzma is not available in this interpreter build')


compress = _unsupported
decompress = _unsupported
is_check_supported = _unsupported


def _encode_filter_properties(*args, **kwargs):
    _unsupported()


def _decode_filter_properties(*args, **kwargs):
    _unsupported()


class LZMACompressor:
    def compress(self, data):
        _unsupported()

    def flush(self):
        _unsupported()


class LZMADecompressor:
    def decompress(self, data, max_length=-1):
        _unsupported()


class LZMAFile:
    def __init__(self, *args, **kwargs):
        _unsupported()
