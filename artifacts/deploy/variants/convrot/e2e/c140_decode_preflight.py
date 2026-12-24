"""Synthetic decode_av preflight for C140: exercise the complete native AV decode
path on synthetic terminal rows without running the 50-step generator.

Attempt 3: same as attempt 2, but initializes TBE and calls
plat.set_current_compile_soc_info('Ascend910A') plus imports tik before the
decode, mirroring the C140 worker's with_checked_runtime.  Attempt 2 succeeded
(232.5 s) without TBE setup, while the real C140 run failed in the audio
decoder on an FP32 Conv2D (dec_in_proj, input [2,32,1,178], weight
[2048,32,1,1]) with Unsupported_Operator.  This attempt isolates whether that
TBE platform setup changes the native Conv2D engine selection.

Private diagnostic only; not a generated clip, not a numerical-quality
acceptance, and never replaces a real end-to-end run.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/home/h3-convrot-i8-e2e20261210c140decodepreflight')
REPORT = ROOT / 'preflight-report.json'
FULL_CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
REQUEST = '868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
FA_OBJ = '13969fa67d3738217478e1ef12e3e33871ef555b0decb3295a6fe5fa4ceb335f'
FA_META = '22f70fe265fcadf7a72860442e2ec4bcdfdfaf414dcef21e83de1998d3d0cfcd'
t0 = time.monotonic()


def log(msg):
    print(f'[{time.monotonic() - t0:8.1f}s] {msg}', flush=True)


def write_report(value):
    raw = (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()
    fd = os.open(REPORT, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(raw)


def main():
    os.chdir(ROOT)
    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    log(f'torch={torch.__version__} torch_npu={torch_npu.__version__}')
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    assert torch.npu.get_device_name(0) == 'Ascend910A'
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.npu.set_compile_mode(jit_compile=False)
    assert (torch.npu.is_jit_compile_false(), torch.npu.matmul.allow_hf32,
            torch.npu.conv.allow_hf32) == (True, False, False)
    # Mirror the C139 real worker: conditioning leaves this exact-FP32 option
    # set for the entire process, including native decode.
    torch.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})
    log('ACL_PRECISION_MODE=must_keep_origin_dtype set (C139 generation state)')
    import decode_av_c140 as dec
    assert Path(dec.__file__).resolve() == ROOT / 'decode_av_c140.py'
    import fa910a as fa
    assert Path(fa.__file__).resolve() == ROOT / 'fa910a.py'
    fa._LIB_PATH = str(dec.BRIDGE)
    fa._KERNEL_DIR = str(ROOT / 'fa_cache')
    assert len(dec.CANN_SHA) == 62
    dec.CANN_SHA = FULL_CANN
    import tbe
    import tbe.common.platform as plat
    from tbe import tik
    plat.set_current_compile_soc_info('Ascend910A')
    log('tbe full_soc=' + str(plat.get_soc_spec('FULL_SOC_VERSION'))
        + ' arch=' + str(plat.get_soc_spec('Compiler_arch')))
    log('imports ready; building frozen synthetic terminal rows')
    # The inverse of decode_av._unpack_terminal_rows video packing.
    rng = np.random.Generator(np.random.PCG64(20261224))
    z = (rng.standard_normal((1, 24, 32, 28, 50)) * 0.8).astype('<f4')
    latent = torch.from_numpy(z)
    vrows = (latent.reshape(1, 24, 32, 14, 2, 25, 2)
             .permute(0, 2, 3, 5, 1, 4, 6)
             .reshape(1, 32, 14, 25, 24, 2, 2)
             .reshape(11200, 96).contiguous())
    back = vrows.reshape(1, 32, 14, 25, 24, 2, 2).permute(0, 4, 1, 2, 5, 3, 6).reshape(1, 24, 32, 28, 50)
    assert torch.equal(back.contiguous(), latent)
    b = torch.arange(32, dtype=torch.float32)[:, None]
    i = torch.arange(178, dtype=torch.float32)[None, :]
    left = (((19 * i + 13 * b) % 251) - 125) * 2 ** -9
    right = (((7 * i + 39 * b + 53) % 223) - 111) * 2 ** -8
    alat = torch.stack((left, right)).contiguous()
    arows = alat.transpose(1, 2).reshape(2, 178, 32).reshape(356, 32).contiguous()
    assert torch.equal(arows.reshape(2, 178, 32).transpose(1, 2).contiguous(), alat)
    vrows = vrows.to('npu:0')
    arows = arows.to('npu:0')
    vsha = hashlib.sha256(vrows.detach().cpu().contiguous().numpy()).hexdigest()
    asha = hashlib.sha256(arows.detach().cpu().contiguous().numpy()).hexdigest()
    log(f'rows ready video={tuple(vrows.shape)} {vsha[:16]} audio={tuple(arows.shape)} {asha[:16]}')
    steps = [dict(index=k, block_calls=50, fa_calls=50,
                  video_target_sha256=vsha, audio_target_sha256=asha) for k in range(50)]
    sampler = dict(request_sha256=REQUEST, phase='complete_latents', mode='diagnostic_full',
                   terminal_denoise=True, completed=True, nfe=50, updates=50,
                   attempted_steps=50, schedule_intervals=50, planned_evaluations=50,
                   requested_steps=50, next_sigma_video=0.0, next_sigma_audio=0.0,
                   tables_sha256=hashlib.sha256(b'c140-preflight-tables-not-a-real-schedule').hexdigest(),
                   steps=steps, final_video_rows_sha256=vsha, final_audio_rows_sha256=asha)
    log('calling decode_av_c140.decode_and_write (synthetic rows; full native decode + mux)')
    start = time.monotonic()
    decoded = dec.decode_and_write(
        vrows, arows, private_root=ROOT,
        role_manifest=ROOT / 'component-identities-323.json',
        authorize=lambda: True,
        fa_kernel_pins=dict(object_sha256=FA_OBJ, metadata_sha256=FA_META),
        request_sha256=REQUEST, dit_sha256=dec.DIT_SHA, sampler_receipt=sampler)
    routing = decoded['audio_conv_routing']
    assert routing['mode'] == 'c111_c115_exact_fp32_convolution_routing'
    assert routing['operations'] == 390 and routing['trained_sites'] == 136
    assert routing['deterministic_restored'] is True
    assert routing['ledger'] == {'conv': 256, 'transpose': 134, 'depthwise': 254,
                                 'cube_calls': 83397, 'oracle_words': 0, 'model_ops': 3287}
    log(f'decode_and_write returned in {time.monotonic() - start:.1f}s: '
        f'bytes={decoded["media"]["bytes"]} sha={decoded["media"]["bytes_sha256"][:16]} '
        f'routing_ops={routing["operations"]} sites={routing["trained_sites"]} '
        f'wall={routing["wall_s"]:.1f}s')
    write_report(dict(completed=True, wall_s=time.monotonic() - t0,
                      synthetic=True, not_a_generated_clip=True,
                      note='Synthetic terminal rows; exercises decode_av_c140 with exact-FP32 audio routing. Not C140 and not a deliverable.',
                      request_sha256=REQUEST, decoded=decoded))
    log('PREFLIGHT_OK')


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        log('PREFLIGHT_FAILED: ' + repr(exc))
        traceback.print_exc()
        try:
            write_report(dict(completed=False, wall_s=time.monotonic() - t0,
                              error_type=type(exc).__name__, error=str(exc)[:700],
                              traceback=traceback.format_exc()[-6000:]))
        except Exception:
            pass
        raise
