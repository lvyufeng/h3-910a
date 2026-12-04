"""Larry-only complete audio decoder comparison; not a launcher or service hook.

The caller must separately authorize the device, verify and load the exact FP32
native wrapper, and own synchronization, precision flags and allocator metrics.
Importing this module has no device, environment or checkpoint side effects.
"""
from __future__ import annotations

import hashlib
import math
import struct
import sys
from time import perf_counter

if __package__:
    from . import larry_audio_probe_contract as projection
else:
    import larry_audio_probe_contract as projection

SCOPE = "larry_isolated_full_audio_vae_early_fp32"
LATENT_SHAPE = projection.LATENT_SHAPE
SAMPLE_RATE = 32_000
# DAC's 32 kHz branch, not the six-stage 16 kHz model. The two latent
# channels-as-batch rows become stereo in the native wrapper (not two clips).
UPSAMPLE_STRIDES = (5, 5, 2, 2, 2, 2, 2)
SAMPLES_PER_CHANNEL = LATENT_SHAPE[-1] * math.prod(UPSAMPLE_STRIDES)
WAVEFORM_SHAPE = (1, 2, SAMPLES_PER_CHANNEL)
HALF_SHA = "1fdadf032c9c6d09e814bd667fedab86a369c57f2936d8db0f1d4d0e8a9dbcdf"
LANES = (
    ("native_first", "native_fp32"),
    ("candidate_first", "early_fp32"),
    ("candidate_repeat", "early_fp32"),
    ("native_repeat", "native_fp32"),
)


def fixtures() -> tuple[bytes, bytes]:
    """An exact IEEE widening independently constructed on the host for the reference."""
    half = projection.fixture_half_bytes()
    if hashlib.sha256(half).hexdigest() != HALF_SHA or len(half) != 2 * math.prod(LATENT_SHAPE):
        raise ValueError("AB03 synthetic Half fixture differs")
    # Decode each binary16 word exactly. Independent of Tensor.float() and the
    # device cast: even the negative zero in the first pair must survive.
    wide = struct.pack(f"<{math.prod(LATENT_SHAPE)}f", *(x for x, in struct.iter_unpack("<e", half)))
    return half, wide


def describe() -> dict:
    _, wide = fixtures()
    return {
        "scope": SCOPE,
        "latent_shape": LATENT_SHAPE,
        "source_half_sha256": HALF_SHA,
        "reference_prewidened_fp32_sha256": hashlib.sha256(wide).hexdigest(),
        "synthetic_not_a_real_terminal_latent": True,
        "native_reference_is_publisher_decoder": False,
        "native_reference": "same_pinned_native_audio_vae_with_independently_prepared_fp32_input",
        "candidate": "device_half_to_float32_before_unmodified_decode_latent",
        "ordered_trials": LANES,
        "waveform_shape": WAVEFORM_SHAPE,
        "sample_rate": SAMPLE_RATE,
        "samples_per_channel": SAMPLES_PER_CHANNEL,
        "waveform_dtype": "float32",
        "dit_forwards": 0,
        "video_decode": False,
        "waveform_or_weights_exported": False,
        "precision_accepted": False,
    }


def _tensor_words(torch, value, *, device, dtype, shape, label):
    if (not isinstance(value, torch.Tensor) or value.device != device or value.dtype != dtype
            or tuple(value.shape) != shape or value.layout != torch.strided or not value.is_contiguous()):
        raise ValueError(f"unexpected {label} device, dtype or layout/shape")
    # No cast, reshape, sample trim or type erasure to make a comparison pass.
    return value.detach().cpu().numpy().tobytes(order="C")


def _peak(read_peak):
    allocated, reserved = read_peak()
    if type(allocated) is not int or type(reserved) is not int or not 0 < allocated <= reserved:
        raise ValueError("expected actual bounded process allocator peaks")
    return {"allocated_bytes": allocated, "reserved_bytes": reserved}


def run_comparison(vae, *, torch, device, require_math, input_format, synchronize, reset_peak, read_peak, report):
    """Call one verified native decoder four times, never materializing media files.

    Mutates only the supplied fresh receipt so a caller can retain completed rows
    on error. Callbacks must be supplied by the isolated runner. `require_math`
    must verify the fixed process math flags, returning the actual AMP state
    (only False allowed). `input_format` supplies the device's storage-format
    ID; shape and contiguity alone do not constrain 910A physical layout.
    A CPU test double exercises the contract, not the native decoder or NPU.
    """
    if type(report) is not dict or "trials" in report:
        raise ValueError("need a fresh comparison receipt")
    report.update(describe(), phase="fixed_fixture_preflight", trials=[], structure_passed=False,
                  strict_repeat_passed=None, exact_against_native_reference=None,
                  comparison_complete=False)
    if sys.byteorder != "little":
        raise ValueError("only little-endian logical word proofs are defined")
    if type(vae.sample_rate) is not int or vae.sample_rate != SAMPLE_RATE:
        raise ValueError("native decoder sample rate does not match the 32 kHz contract")
    decode = vae.decode_latent
    half_words, wide_words = fixtures()
    f16, f32 = torch.float16, torch.float32

    def input_words(value, dtype):
        return _tensor_words(torch, value, device=device, dtype=dtype, shape=LATENT_SHAPE, label="latent")

    def math_gate():
        if require_math() is not False:
            raise ValueError("actual device AMP must be explicitly off")
        return False

    def layout(value):
        fmt = input_format(value)
        if type(fmt) is not int or fmt not in (0, 2):
            raise ValueError("expected a dense NCHW/ND input format")
        return {"stride": tuple(value.stride()), "storage_format": fmt}

    waveforms = {}
    with torch.inference_mode():
        math_gate()
        synchronize()
        start = perf_counter()
        half = torch.frombuffer(bytearray(half_words), dtype=f16).view(LATENT_SHAPE).to(device=device)
        fp32_reference = torch.frombuffer(bytearray(wide_words), dtype=f32).view(LATENT_SHAPE).to(device=device)
        synchronize()
        report["fixture_upload_and_sync_wall_s"] = perf_counter() - start
        if input_words(half, f16) != half_words or input_words(fp32_reference, f32) != wide_words:
            raise ValueError("fixture upload did not preserve logical words")
        reference_layout = layout(fp32_reference)
        half_layout = layout(half)
        report.update(half_fixture_layout=half_layout, reference_layout=reference_layout,
                      independent_cold_warm_runs=False)
        report["phase"] = "complete_native_audio_decoder_trials"
        for i, (name, route) in enumerate(LANES):
            row = {"name": name, "route": route, "status": "input_gate", "first_decode_in_process": i == 0}
            report["trials"].append(row)
            math_gate()
            if vae.decode_latent != decode or type(vae.sample_rate) is not int or vae.sample_rate != SAMPLE_RATE:
                raise ValueError("native decoder binding or sample rate changed")
            if route == "early_fp32":
                synchronize()
                start = perf_counter()
                decoder_input = half.to(dtype=f32)  # The ONLY candidate precision boundary.
                synchronize()
                row["widen_and_sync_wall_s"] = perf_counter() - start
            else:
                decoder_input = fp32_reference
                row["widen_and_sync_wall_s"] = None
            actual_layout = layout(decoder_input)
            if actual_layout != reference_layout or input_words(decoder_input, f32) != wide_words:
                raise ValueError("pre-denormalization FP32 words or layout differ from exact reference")
            row.update(input_matches_exact_reference=True, input_layout=actual_layout,
                       input_fp32_sha256=report["reference_prewidened_fp32_sha256"], status="decoding")
            row["actual_npu_amp_before_decode"] = math_gate()
            synchronize()
            reset_peak()
            start = perf_counter()
            output = decode(decoder_input)
            synchronize()
            row["decode_and_sync_wall_s"] = perf_counter() - start
            row["process_allocator_peak"] = _peak(read_peak)
            row["status"] = "output_gate"
            row["actual_npu_amp_after_decode"] = math_gate()
            start = perf_counter()
            wave = _tensor_words(torch, output, device=device, dtype=f32, shape=WAVEFORM_SHAPE, label="waveform")
            row["waveform_readback_wall_s"] = perf_counter() - start
            wave_summary = projection.compare_words(wave, wave, dtype="float32")  # Checks every scalar for finiteness.
            if vae.decode_latent != decode or type(vae.sample_rate) is not int or vae.sample_rate != SAMPLE_RATE:
                raise ValueError("native decoder binding or sample rate changed")
            if (input_words(decoder_input, f32) != wide_words or input_words(half, f16) != half_words
                    or layout(decoder_input) != reference_layout or layout(half) != half_layout):
                raise ValueError("decoder call mutated its input or the Half fixture")
            row.update(status="completed_and_synchronized", shape=WAVEFORM_SHAPE, dtype="float32",
                       sample_rate=vae.sample_rate, samples_per_channel=SAMPLES_PER_CHANNEL,
                       finite=True, output_sha256=wave_summary["left_sha256"], input_unchanged=True)
            waveforms[name] = wave  # At most four bounded buffers, in this process only.
            del output, decoder_input
    report["structure_passed"] = True
    report["phase"] = "strict_same_route_and_cross_route_comparisons"
    repeat_pairs = (("native_first", "native_repeat"), ("candidate_first", "candidate_repeat"))
    cross_pairs = tuple((a, b) for a in repeat_pairs[0] for b in repeat_pairs[1])

    def summarize(pairs):
        return [{"left": a, "right": b, **projection.compare_words(waveforms[a], waveforms[b], dtype="float32")}
                for a, b in pairs]

    repeats, cross = summarize(repeat_pairs), summarize(cross_pairs)
    repeat_ok = all(row["word_mismatches"] == 0 for row in repeats)
    cross_exact = all(row["word_mismatches"] == 0 for row in cross)
    disposition = ("not_repeatable_no_attribution" if not repeat_ok else
                   "strict_match_on_synthetic_fixture" if cross_exact else
                   "cross_route_difference_no_precision_acceptance")
    report.update(phase="completed_awaiting_review", comparison_complete=True,
                  strict_repeat_passed=repeat_ok, exact_against_native_reference=cross_exact,
                  same_route=repeats, cross_route=cross, disposition=disposition)
    return report
