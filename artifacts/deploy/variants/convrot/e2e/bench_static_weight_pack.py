"""C32 host preparation subtest (no NPU work). Weights never leave this host."""
import hashlib
import json
import os
from pathlib import Path
import socket
from statistics import median
from time import perf_counter

import real_qkv as rq
import real_qkv_inputs as pins
from production_packer import pack_weight
from static_weight_pack import pack_static_weight

ROOT = Path('/home/h3-convrot-i8-e2e20261210c32-prep')
PACK_SHA = 'bab768a5fe3837e1230b4e3c36292f016ed3ef0bbbc4c4241ae916b53d643571'


def run():
    assert socket.gethostname() == 'ascend58' and Path.cwd() == Path(__file__).resolve().parent == ROOT
    assert ROOT.stat().st_mode & 0o777 == 0o700 and ROOT.stat().st_uid == os.geteuid()
    with (ROOT/'started').open('x') as f:
        f.write('c32-prep\n')
    with rq.checked_file(pins.WEIGHTS_PATH, pins._check_file) as (fd, st):
        header, offset, _ = rq.read_header(fd, st.st_size, expected_length=pins.HEADER_SIZE, expected_sha=pins.HEADER_SHA)
        (name, w), (scale, sc) = rq.locate_qkv(rq.tensor_table(header, offset, st.st_size))
        assert (name, scale) == (pins.WEIGHT_NAME, pins.SCALE_NAME)
        src = rq.read_range(fd, w)
        assert hashlib.sha256(src).hexdigest() == pins.WEIGHT_SHA
        assert hashlib.sha256(rq.read_range(fd, sc)).hexdigest() == pins.SCALE_SHA
    import numpy as np
    samples = {}
    for label, fn in [('baseline', pack_weight), ('candidate', pack_static_weight), ('restored', pack_weight)]:
        cold_warm = []
        for _ in range(4):
            start = perf_counter()
            result = fn(src, *pins.WEIGHT_SHAPE)
            cold_warm.append(perf_counter()-start)
            assert len(result) == len(src) and hashlib.sha256(result).hexdigest() == PACK_SHA
            del result
        samples[label] = {'first_s':cold_warm[0], 'samples_s':cold_warm[1:], 'median_s':median(cold_warm[1:])}
    return {'run_id':'e2e20261210c32-prep', 'host':socket.gethostname(), 'component':name, 'scope':'CPU RAM layout only; no H2D or model forward; only allocation and reorder timed, disk read, verification and imports excluded', 'weight_bytes':len(src), 'source_sha256':pins.WEIGHT_SHA, 'packed_sha256':PACK_SHA, 'numpy':np.__version__, 'samples':samples,'all_12_hashes_match':True}


if __name__ == '__main__':
    os.umask(0o077)
    report = run()
    with (ROOT/'receipt.json').open('x') as f:
        json.dump(report, f, allow_nan=False, sort_keys=True, indent=2)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
