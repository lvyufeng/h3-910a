"""C140 registration constants for the long-lease single-card full generation retry.

The frozen C124/C135 registry in round43_cases.py is not edited.  C140 adds
its own guard, cases, worker, decode_av_c140.py, the audited C111/C115 exact
FP32 audio convolution routing closure and the original R124 VAE wrapper to the
inherited 98-file C135 closure.  The single long lease is on dormant ts-58;
no TP, no service, no shared SDK change.  C140 keeps the generation's
must_keep_origin_dtype precision and replaces only the unsupported native audio
Conv1d/ConvTranspose1d dispatch during decode; allow_fp32_to_fp16 is not used.
"""
if __package__:
    from . import c135_cases as registry
else:
    import c135_cases as registry

KEY = 'c140'
RUN = 'e2e20261210c140'
SCOPE = 'convrot_ts58_card0_c140'
SECONDS, MARGIN = 23400, 23550
LEASE_MINUTES = 480
ENTRY = 'c140_worker'
COMMENT = '8014124982'
NEW_FILES = ('c140_guard.py', 'c140_cases.py', 'c140_worker.py',
             'decode_av_c140.py', 'audio_fp32_route_c140.py',
             'c111_audio_wide.py', 'c106_audio_decoder.py', 'decode_av.py',
             'vae_decode_r124.py', 'c140-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(registry.manifest()) + NEW_FILES))
    if len(names) != 108 or len(set(names)) != 108:
        raise ValueError('C140 manifest changed')
    return names


def parent():
    return RUN


def comment():
    return COMMENT
