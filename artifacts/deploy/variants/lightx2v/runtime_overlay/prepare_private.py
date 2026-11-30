#!/usr/bin/env python3
"""Enable the dynamic Turbo guards only in an exact verified private Omni copy.

Source controls are literal, over already-private revision 437, not target
process memory. Spawned workers install the existing mixed-rank loader before
initializing the real manager. HTTP and direct invocation fail closed if the
variant identity, artifact, steps, scale, or either modality shift differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket

ROUTE='entrypoints/openai/video/generation/helpers.py'
PIPE='diffusion/models/minimax_h3/pipeline_minimax_h3.py'
WORKER='diffusion/worker/diffusion_worker.py'
EXPECTED = {
    ROUTE:'d5bc5cb997b83a7295231b72977ce1e0db45e1874df154b7f4b3264091958829',
    PIPE:'f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473',
    WORKER:'ba93ac7c418325e67f4a8a73732dc7f3727a738066759f131bc64d66195f9302',
}

ROUTE_CHECK = '''        _variant_dynamic = _variant_os.environ.get("H3_VARIANT_ADAPTER")
        _lora_matches = lora is None
        if _variant_dynamic is not None:
            _lora_body = _parse_form_json(lora, expected_type=dict)
            _lora_matches = (
                isinstance(_lora_body, dict) and set(_lora_body) == {"name", "path", "scale"}
                and _lora_body["name"] == _variant_id and _lora_body["path"] == _variant_dynamic
                and type(_lora_body["scale"]) in (int, float) and _lora_body["scale"] == 1.0
            )
'''
PIPE_CHECK = '''            _variant_adapter = _variant_os.environ.get("H3_VARIANT_ADAPTER")
            if _variant_adapter is not None:
                _variant_request = sampling.lora_request
                _variant_active = self._active_turbo_spec(sampling)
                if (_variant_request is None or _variant_request.lora_path != _variant_adapter
                        or float(sampling.lora_scale) != 1.0 or _variant_active is None
                        or _variant_active.filename != _variant_os.path.basename(_variant_adapter)
                        or _variant_active.denoise_steps != _variant_steps
                        or (_variant_active.video_shift, _variant_active.audio_shift) != (_variant_v, _variant_a)):
                    raise OmniClientError("the pinned private Turbo adapter is not active")
'''
WORKER_CHECK = '''        import os as _h3_variant_os
        _h3_adapter = _h3_variant_os.environ.get("H3_VARIANT_ADAPTER")
        if _h3_adapter is not None:
            if lora_path != _h3_adapter or self.od_config.lora_backend != LoRABackend.PEFT:
                raise RuntimeError("wrong resident adapter or non-PEFT backend")
            from runtime_overlay import manifest as _h3_manifest, overlay as _h3_overlay
            from vllm_omni.diffusion.models.minimax_h3 import lora as _h3_lora
            from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as _h3_pipeline
            if _h3_manifest.digest(_h3_lora.__file__) != _h3_manifest.AUDIT_DIGESTS["lora_old.py"]:
                raise RuntimeError("runtime LoRA loader is not the reviewed source")
            _h3_expected = _h3_manifest.ARTIFACT_SHA256.get(_h3_variant_os.path.basename(_h3_adapter))
            if not _h3_expected or _h3_manifest.digest(_h3_adapter) != _h3_expected:
                raise RuntimeError("runtime adapter does not match the locked source bytes")
            _h3_overlay.install(_h3_lora, pipeline=_h3_pipeline)
            logger.info("h3_dynamic_adapter_verified rank=%s model=%s", self.rank,
                        _h3_variant_os.environ.get("H3_VARIANT_ID"))
'''

PATCHES = {
    ROUTE: (
        ('        _invalid = (\n', ROUTE_CHECK+'        _invalid = (\n'),
        ('or guidance_scale != 1 or generate_sound is not True or lora is not None',
         'or guidance_scale != 1 or generate_sound is not True or not _lora_matches'),
        ('Runtime LoRA, external reference URLs and alternate sampling are disabled.',
         'Unpinned adapters, external reference URLs and alternate sampling are disabled.'),
    ),
    PIPE: (
        ('            logger.info("h3_candidate_schedule variant=%s',
         PIPE_CHECK+'            logger.info("h3_candidate_schedule variant=%s'),
    ),
    WORKER: (
        ('        lora_backend = self.od_config.lora_backend\n',
         WORKER_CHECK+'        lora_backend = self.od_config.lora_backend\n'),
    ),
}


def patch_source(name, source):
    if hashlib.sha256(source).hexdigest()!=EXPECTED[name]:
        raise ValueError(f'{name}: not the pinned private stage source')
    s=source.decode()
    for a,b in PATCHES[name]:
        if s.count(a)!=1:
            raise ValueError(f'{name}: exact integration anchor changed')
        s=s.replace(a,b)
    compile(s,name,'exec')
    return s.encode()


def install(root):
    if not root.is_absolute() or root.resolve()!=root or not root.name.startswith('h3-variants-') or root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
        raise ValueError('not an owner-only private Omni stage')
    if not (root/'variant-overlay.json').is_file() or not (root/'models-source-applied.json').is_file():
        raise ValueError('private source/audit overlay missing')
    receipt=root/'variant-dynamic-overlay.json'
    if receipt.exists() or receipt.is_symlink():raise FileExistsError(receipt)
    staged={}
    for rel in EXPECTED:
        p=root/'omni/vllm_omni'/rel
        if p.resolve()!=p or not p.is_file():raise ValueError(f'invalid exact private module: {rel}')
        pending=p.with_suffix('.dyn-pending')
        if pending.exists() or pending.is_symlink():raise FileExistsError(pending)
        staged[rel]=(p,pending,patch_source(rel,p.read_bytes()))
    for _, pending, data in staged.values():
        with pending.open('xb') as f:f.write(data)
    digests={}
    for rel,(p,pending,data) in staged.items():
        os.replace(pending,p); digests[rel]=hashlib.sha256(data).hexdigest()
    result={'scope':'isolated_dynamic_turbo_private_only','input':EXPECTED,'output':digests}
    with receipt.open('x') as f:json.dump(result,f,sort_keys=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',required=True,type=Path); p.add_argument('--expect-host',choices=('ascend88','ascend58'),required=True)
    a=p.parse_args()
    if socket.gethostname()!=a.expect_host:p.error('not the exact leased test host')
    os.umask(0o077)
    print(json.dumps(install(a.runtime),sort_keys=True),flush=True)


if __name__=='__main__':main()
