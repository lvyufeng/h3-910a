#!/usr/bin/env python3
"""Install only the reviewed request/sampler hooks into a copied Omni runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket

HELPER = 'entrypoints/openai/video/generation/helpers.py'
PIPE = 'diffusion/models/minimax_h3/pipeline_minimax_h3.py'
PINNED = {
    HELPER: 'd8a16ed63e424d01ae1ed61f5f648588325e5278d0fd1be86bda1281dfc43ba5',
    PIPE: 'b4e071b73484419bb4fb3e4e8a226b114803d6f95f1106c6d0fe7477d5e14099',
}
FORM_TARGET = '    input_references = input_references or []\n    input_reference_bytes: bytes | None = None\n'
FORM_PATCH = '''    # Independent resident Turbo candidates may not use the default native
    # model, trajectory or request LoRA on top of an already composed trunk.
    import os as _variant_os
    _variant_id = _variant_os.environ.get("H3_VARIANT_ID")
    if _variant_id:
        _variant_extra = _parse_form_json(extra_params, expected_type=dict) or {}
        _is_uploaded = bool(input_reference is not None or input_references)
        _expected = int(_variant_os.environ["H3_VARIANT_FIXED_STEPS"])
        _shift = float(_variant_os.environ["H3_VARIANT_VIDEO_SHIFT"])
        _audio_shift = float(_variant_os.environ["H3_VARIANT_AUDIO_SHIFT"])
        _task = _variant_extra.get("task")
        _reference_n = len(input_references or []) + int(input_reference is not None)
        _invalid = (
            model != _variant_id or num_inference_steps != _expected or flow_shift != _shift
            or _variant_extra.get("audio_flow_shift") != _audio_shift
            or guidance_scale != 1 or generate_sound is not True or lora is not None
            or set(_variant_extra) - {"task", "audio_flow_shift"}
            or _task not in ("t2va", "fl2va") or (_task == "fl2va") != _is_uploaded
            or not 0 <= _reference_n <= 2 or num_outputs_per_prompt != 1
            or any(x is not None for x in (control_reference, image_reference, video_reference,
                                          audio_reference, source_video, source_audio,
                                          video_noise_mask, audio_noise_mask))
        )
        if _invalid:
            raise HTTPException(status_code=422, detail=(
                "This resident candidate requires its exact model ID, steps, dual shifts, "
                "guidance=1, generate_sound=true, explicit task and inline image inputs. "
                "Runtime LoRA, external reference URLs and alternate sampling are disabled."
            ))
    input_references = input_references or []
    input_reference_bytes: bytes | None = None
'''
PIPE_TARGET = '        base_schedule, num_steps = self._resolve_sigma_positions(task, sampling)\n'
PIPE_PATCH = PIPE_TARGET + '''        import os as _variant_os
        if _variant_os.environ.get("H3_VARIANT_ID"):
            _variant_steps = int(_variant_os.environ["H3_VARIANT_FIXED_STEPS"])
            _variant_v = float(_variant_os.environ["H3_VARIANT_VIDEO_SHIFT"])
            _variant_a = float(_variant_os.environ["H3_VARIANT_AUDIO_SHIFT"])
            if (base_schedule is not None or num_steps != _variant_steps
                    or sampling.num_inference_steps != _variant_steps
                    or task not in ("fl2va", "t2va")
                    or float(extra.get("flow_shift", self.default_video_shift)) != _variant_v
                    or float(extra.get("audio_flow_shift", self.default_audio_shift)) != _variant_a):
                raise OmniClientError("Private candidate refused changed/default model trajectory")
            logger.info("h3_candidate_schedule variant=%s task=%s nfe=%s shifts=%s/%s",
                        _variant_os.environ["H3_VARIANT_ID"], task, num_steps, _variant_v, _variant_a)
'''


def replace_exact(raw: bytes, which: str):
    if hashlib.sha256(raw).hexdigest() != PINNED[which]:
        raise ValueError(f'{which}: not the reviewed private Omni source')
    old, new = (FORM_TARGET, FORM_PATCH) if which == HELPER else (PIPE_TARGET, PIPE_PATCH)
    source = raw.decode()
    if source.count(old) != 1:
        raise ValueError(f'{which}: expected one exact patch anchor')
    patched = source.replace(old, new)
    compile(patched, which, 'exec')
    return patched.encode()


def install(root: Path):
    if not root.is_absolute() or root.resolve() != root or not root.name.startswith('h3-variants-'):
        raise ValueError('not a canonical private runtime copy')
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError('private runtime copy must belong to caller')
    receipt = root / 'variant-overlay.json'
    if receipt.exists() or receipt.is_symlink():
        raise FileExistsError(receipt)
    pkg = root / 'omni' / 'vllm_omni'
    pending = {}
    for name in PINNED:
        p = pkg / name
        if not p.is_file() or p.resolve() != p:
            raise ValueError(f'unexpected source path: {p}')
        target = p.with_suffix('.h3-variant-pending')
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        pending[name] = (p, target, replace_exact(p.read_bytes(), name))
    for _, q, value in pending.values():
        with q.open('xb') as f:
            f.write(value)
    digests = {}
    for name, (p, q, value) in pending.items():
        os.replace(q, p)  # Never mutate hardlinks from another stored copy.
        digests[name] = hashlib.sha256(value).hexdigest()
    with receipt.open('x') as f:
        json.dump({'scope': 'isolated_candidate_only', 'input': PINNED, 'output': digests}, f, sort_keys=True)
    return digests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--expect-host', required=True, choices=('ascend58', 'ascend88'))
    a = p.parse_args()
    if socket.gethostname() != a.expect_host:
        p.error('not the exact test host')
    print(json.dumps(install(a.runtime), sort_keys=True))


if __name__ == '__main__':
    main()
