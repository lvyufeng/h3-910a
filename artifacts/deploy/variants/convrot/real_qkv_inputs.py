"""Target-local C01 operands and I32 oracle. No SDK, device I/O or raw-data export.

prepare() is only for a separately admitted run *on ascend58*. It accepts no
path, host override or external manifest. Pins below come from the committed
2026-12-08 block-0 audit (Git blob 034fdf764bfc71c1e97ed531a5e140b2e34daf24).
The old full-file transfer SHA is not a measurement by this bounded reader.
"""
from hashlib import sha256
import socket
import stat

if __package__:
    from . import real_qkv as rq, qkv_i8_slab as slab
else:
    import real_qkv as rq
    import qkv_i8_slab as slab

HOST = "ascend58"
WEIGHTS_PATH = "/home/h3-weights/transformer.safetensors"
FILE_SIZE = 20970379616
INODE = 74973186
# 2026-12-08 06:36:16.756 +0800, as recorded (no invented sub-ms digits).
MTIME_MS = 1796682976756
HEADER_SIZE = 95416
HEADER_SHA = "c1a65ff59085cbed8a6ea7c935ae7e58b1d2f870239df54c58a68fb7989e1cd8"
WEIGHT_NAME = "blocks.0.attn.qkv_proj.weight"
WEIGHT_SHAPE = (21504, 5376)
WEIGHT_BYTES = 115605504
WEIGHT_SHA = "dd89453b4fafaac7aa6b3431b08b9dc3c2a65880396da10a21d445f89f64ff83"
SCALE_NAME = "blocks.0.attn.qkv_proj.weight_scale"
SCALE_SHAPE = (21504, 1)
SCALE_BYTES = 86016
SCALE_SHA = "2ce37d1796e822f7ee809aa21f04bd075c1ac6943caebbc86a61d63baac4e90e"
ACTIVATION_SHA = "0ecd9f86d72e561048f2967a829919f27b5c224875fd6d22d2a349c9cc8712fd"
ORACLE_SHA = "897ca992d6c425498bb32b75cc252d62afca2f93d3226585a5dc980521b16412"
OUTPUT_BYTES = 1376256
WITNESSES = (138414, 180631)  # [0,0] and [0,N-1], not [0,0] and [1,0]
WORST_ABS = 1141776


def _check_file(st):
    rq.ensure(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o400 and
              st.st_uid == 0 and st.st_nlink == 1 and st.st_size == FILE_SIZE and
              st.st_ino == INODE and st.st_mtime_ns // 1_000_000 == MTIME_MS,
              "weights_identity_changed")


def _check_tensor(meta, dtype, shape, size):
    rq.ensure(meta["dtype"] == dtype and tuple(meta["shape"]) == shape and
              meta["end"] - meta["begin"] == size, "block0_tensor_changed")


def prepare():
    """Return four GM bytearrays, independent logical int32[M,N], and hashes only."""
    rq.ensure(socket.gethostname() == HOST, "wrong_weights_host")
    with rq.checked_file(WEIGHTS_PATH, _check_file) as (fd, st):
        header, offset, header_sha = rq.read_header(fd, st.st_size, expected_length=HEADER_SIZE,
                                                    expected_sha=HEADER_SHA)
        table = rq.tensor_table(header, offset, st.st_size)
        (wname, wm), (sname, sm) = rq.locate_qkv(table, block=0)
        rq.ensure((wname, sname) == (WEIGHT_NAME, SCALE_NAME), "block0_tensor_name_changed")
        _check_tensor(wm, "I8", WEIGHT_SHAPE, WEIGHT_BYTES)
        _check_tensor(sm, "F32", SCALE_SHAPE, SCALE_BYTES)
        w = rq.read_range(fd, wm)
        weight_sha = sha256(w).hexdigest()
        rq.ensure(weight_sha == WEIGHT_SHA, "weight_hash_changed")
        scale_sha = sha256(rq.read_range(fd, sm)).hexdigest()
        rq.ensure(scale_sha == SCALE_SHA, "weight_scale_hash_changed")

    x = rq.build_activation()
    activation_sha = sha256(x).hexdigest()
    rq.ensure(len(x) == rq.M * rq.K and activation_sha == ACTIVATION_SHA, "activation_changed")
    # Reference uses the original *logical* bytes, never operands unpacked from GM.
    mn = rq.reference_i32(x, w)
    rq.ensure(mn.shape == (rq.M, rq.N) and mn.dtype.name == "int32" and
              mn.nbytes == OUTPUT_BYTES, "oracle_shape_changed")
    measured = sha256(mn.astype("<i4", copy=False).tobytes(order="C")).hexdigest()
    rq.ensure(measured == ORACLE_SHA and (int(mn[0, 0]), int(mn[0, -1])) == WITNESSES and
              max(abs(int(mn.min())), abs(int(mn.max()))) == WORST_ABS, "oracle_changed")
    mn.setflags(write=False)

    packed_x = slab.pack_activation_i8(x)
    packed_w = bytearray(WEIGHT_BYTES)
    dst = memoryview(packed_w)  # fixed-size slices cannot grow or truncate
    end = 0
    for start, panel in slab.iter_weight_panels(w):
        rq.ensure(start == end and len(panel) == slab.PANEL_BYTES, "weight_panel_extent")
        end += len(panel)
        dst[start:end] = panel
    rq.ensure(end == WEIGHT_BYTES and type(packed_x) is bytearray and len(packed_x) == len(x),
              "packed_operand_extent")
    facts = {"weight_sha256": weight_sha, "weight_scale_sha256": scale_sha,
             "activation_sha256": activation_sha, "header_sha256": header_sha,
             "packed_weight_sha256": sha256(packed_w).hexdigest(),
             "packed_activation_sha256": sha256(packed_x).hexdigest(),
             "measured_oracle_sha256": measured}
    return (packed_x, packed_w, bytearray([17]) * 32, bytearray([237]) * 32), mn, facts


def compare_output(raw, expected_mn):
    """Compare the complete blocked device buffer to the frozen logical reference."""
    row = rq.compare(raw, expected_mn)
    rq.ensure(row["expected_i32_mn_sha256"] == ORACLE_SHA, "oracle_changed")
    first, last = row.pop("witness_first"), row.pop("witness_last")
    row.update(witness_first_i32=first, witness_last_i32=last,
               witness_match=(first, last) == WITNESSES)
    return row
