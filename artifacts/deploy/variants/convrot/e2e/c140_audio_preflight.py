"""Audio-only private preflight for C140.

Fresh process per mode, exact decode_av_c139.py and original R124 wrapper,
same shared original FL2VA release. Synthetic normalized latent only; this is
NOT terminal sampler output, NOT a clip, and NOT a numerical acceptance.
Modes:
  default             : no ACL_PRECISION_MODE set (fresh decode default).
  must-keep-native    : reproduce C139's inherited must_keep_origin_dtype with
                        the original native Conv1d/ConvTranspose1d path.
  must-keep-routed    : must_keep_origin_dtype plus C111/C115 audited exact
                        FP32 convolution routing (no native FP32 Conv2D).
"""
import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

ROOT = Path('/home/h3-convrot-i8-e2e20261210c140preflight')
FULL_CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'


def log(msg):
    print(f'[audio-preflight] {msg}', flush=True)


def write_report(r, mode):
    b = (json.dumps(r, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()
    with (ROOT / f'audio-preflight-{mode}-report.json').open('wb') as f:
        f.write(b)


def acl_mode(torch):
    try:
        m = torch.npu.get_option('ACL_PRECISION_MODE')
    except (AttributeError, RuntimeError, TypeError, ValueError) as e:
        return None, type(e).__name__
    if isinstance(m, bytes):
        m = m.decode('ascii', errors='replace')
    return (str(m)[:128] if m is not None else None), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('default', 'must-keep-native', 'must-keep-routed'))
    a = ap.parse_args()
    os.chdir(ROOT)
    assert (ROOT.stat().st_mode & 0o777) == 0o700
    t0 = time.monotonic()
    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0) == 'Ascend910A'
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.npu.set_compile_mode(jit_compile=False)
    before_acl = acl_mode(torch)
    if a.mode != 'default':
        torch.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})
    r = dict(mode=a.mode, synthetic=True, not_a_generated_clip=True,
             acl_before=before_acl[0], acl_set=acl_mode(torch)[0])
    log(f"torch ready; mode={a.mode} acl_before={before_acl} acl_set={acl_mode(torch)}")
    import decode_av_c139 as dec
    assert Path(dec.__file__).resolve() == ROOT / 'decode_av_c139.py'
    assert len(dec.CANN_SHA) == 62
    dec.CANN_SHA = FULL_CANN
    log('verifying components')
    roles, stamps = dec._verify_components(dec.MODEL, ROOT / 'component-identities-323.json', lambda: True)
    log(f'components verified: {len(roles)} roles')
    import c106_audio_decoder as base
    wrapper = dec._private_wrapper(ROOT)
    dev = torch.device('npu:0')
    latent = base.fixture(torch, dev)
    assert base.digest(torch, latent) == base.LATENT
    r['latent_sha256'] = base.LATENT
    model = None
    try:
        with torch.inference_mode(), torch.no_grad():
            model = wrapper.MiniMaxH3AudioVAE(str(dec.MODEL / 'audio_vae'), device=dev,
                                              load_device=torch.device('cpu'), encode_only=False,
                                              decode_only=True, trust_remote_code=True).eval()
            params_cpu = dec._fp32_modules(torch, model, torch.device('cpu'))
            dec._loaded_bundle(model, 'audio_vae', roles, ROOT)
            dec._verify_stamps(stamps)
            model.load_to_device()
            torch.npu.synchronize()
            params_npu = dec._fp32_modules(torch, model, dev)
            r.update(params_cpu=params_cpu, params_npu=params_npu, acl_during=acl_mode(torch)[0])
            log(f'audio model loaded cpu={params_cpu} npu={params_npu} acl={r["acl_during"]}')
            if a.mode == 'default':
                start = time.monotonic()
                pcm = model.decode_latent(latent)
                torch.npu.synchronize()
                wall = time.monotonic() - start
                arr = pcm.detach().contiguous().cpu().numpy()
                r.update(completed=True, wall_s=wall, pcm_shape=list(arr.shape), pcm_dtype=str(arr.dtype),
                         pcm_sha256=hashlib.sha256(arr).hexdigest(), finite=bool(np.isfinite(arr).all()),
                         min=float(arr.min()), max=float(arr.max()))
                log(f'DEFAULT_OK wall={wall:.1f}s pcm={r["pcm_sha256"][:16]} range=[{r["min"]},{r["max"]}]')
            elif a.mode == 'must-keep-native':
                start = time.monotonic()
                pcm = model.decode_latent(latent)
                torch.npu.synchronize()
                wall = time.monotonic() - start
                r.update(completed=True, wall_s=wall, pcm_shape=list(pcm.shape))
                log(f'NATIVE_OK?! wall={wall:.1f}s')
            else:
                import c111_audio_wide as route
                import c115_audio_repeat as c115
                r['route_source'] = dict(
                    c111=hashlib.sha256(Path(route.__file__).read_bytes()).hexdigest(),
                    c115=hashlib.sha256(Path(c115.__file__).read_bytes()).hexdigest(),
                    c106=hashlib.sha256(Path(route.base.__file__).read_bytes()).hexdigest(),
                    c102=hashlib.sha256(Path(route.fixed.__file__).read_bytes()).hexdigest(),
                    c96=hashlib.sha256(Path(route.limb.__file__).read_bytes()).hexdigest())
                cube = lambda tt, aa, bb: c115.panels(tt, aa, bb, route.limb._mm)
                det = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
                r['deterministic_before'] = list(det)
                torch.use_deterministic_algorithms(True, warn_only=False)
                passes = []
                try:
                    for tag in ('route_1', 'route_2'):
                        row = {}
                        start = time.monotonic()
                        with route.routing(torch, model, dev, cube, lambda: True, row, tag, lambda *x: None, False):
                            pcm = model.decode_latent(latent)
                            torch.npu.synchronize()
                        wall = time.monotonic() - start
                        arr = pcm.detach().contiguous().cpu().numpy()
                        proof = dict(tag=tag, wall_s=wall, pcm_shape=list(arr.shape), pcm_dtype=str(arr.dtype),
                                     pcm_sha256=hashlib.sha256(arr).hexdigest(), finite=bool(np.isfinite(arr).all()),
                                     min=float(arr.min()), max=float(arr.max()),
                                     operations=row.get('operations'), trained_sites=row.get('trained_sites'),
                                     ledger=row.get('ledger'), conv_trace_sha256=row.get('conv_trace_sha256'))
                        passes.append(proof)
                        log(f'{tag} wall={wall:.1f}s pcm={proof["pcm_sha256"][:16]} ops={proof["operations"]} sites={proof["trained_sites"]} ledger={proof["ledger"]}')
                        assert proof['finite'] and proof['operations'] == 390 and proof['trained_sites'] == 136
                        assert proof['ledger']['depthwise'] == 254 and proof['ledger']['cube_calls'] > 0
                finally:
                    torch.use_deterministic_algorithms(det[0], warn_only=det[1])
                r.update(completed=True, passes=passes, identical=passes[0]['pcm_sha256'] == passes[1]['pcm_sha256'],
                         deterministic_restored=(torch.are_deterministic_algorithms_enabled(),
                                                 torch.is_deterministic_algorithms_warn_only_enabled()))
                log('ROUTED_OK identical=' + str(r['identical']))
                assert r['identical']
        r['acl_after'] = acl_mode(torch)[0]
        r['wall_s'] = time.monotonic() - t0
    except BaseException as exc:
        r.update(error_type=type(exc).__name__, error=str(exc)[:900],
                 traceback=traceback.format_exc()[-7000:], wall_s=time.monotonic() - t0)
        log('FAILED ' + repr(exc))
        write_report(r, a.mode)
        raise
    finally:
        if model is not None:
            try:
                model.offload_to_cpu()
                torch.npu.synchronize()
            except Exception as e:
                log('offload cleanup: ' + repr(e))
    write_report(r, a.mode)
    log('DONE')


if __name__ == '__main__':
    main()
