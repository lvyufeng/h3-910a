#!/usr/bin/env python3
"""Local-only exact native V2 VAE resolver and non-dense dispatch patch recipes.

This prepares source snippets for independent testing; it never registers a model
or authorizes a service. The V2 modular checkpoint loader and explicit 910A
FP16 weight path still need their own real test and precision gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from v2_stage_contract import META, MODEL_ID, RESOLVER_SHA, REVISION, VAE_COMPAT_REVISION

NATIVE_PATH='vllm_omni/diffusion/models/minimax_h3/fasth3_checkpoint.py'


def hash_bytes(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_local_vae_handoff(model_root, vae_handoff, *, proof_sha):
    if model_root.resolve()!=model_root or vae_handoff.resolve()!=vae_handoff or not model_root.is_dir():
        raise ValueError('only explicit canonical paths after exact local assembly')
    if vae_handoff!=model_root/'v2-local-assets.json' or hash_bytes(vae_handoff)!=proof_sha:
        raise ValueError('supply this exact separately audited materializer receipt')
    d=json.loads(vae_handoff.read_bytes())
    if (d.get('scope'),d.get('materialized'),d.get('source_receipt_sha256'),d.get('native_vae_compatibility_revision'),d.get('role_objects'),d.get('service_enabled'))!=(
        'official_v2_assets_materialized_no_runtime_no_serve',True,'42be0ee6f0ac7ce5cfacf8bf6291e149eadbb9e2a0387f0cce84bb8f881afb6c',VAE_COMPAT_REVISION,65,False):
        raise ValueError('wrong exact local V2 asset identity or incompatible VAE')
    for name,pin in META.items():
        p=model_root/name
        if p.resolve()!=p or hash_bytes(p)!=pin:raise ValueError('release metadata did not remain byte-identical')
    objects={}
    for name,count in (('video_vae',18),('audio_vae',13)):
        p=model_root/name
        if p.resolve()!=p or str(p)!=d.get('local_role_paths',{}).get(name) or not p.is_dir():
            raise ValueError('materialized VAE role path differs')
        items=[f for f in p.rglob('*') if f.is_file()]
        if len(items)!=count or any(not f.is_symlink() or not f.resolve().is_file() for f in items):raise ValueError('materialized VAE role census differs')
        objects[name]=[f.relative_to(p).as_posix() for f in sorted(items)]
    return {'scope':'verified_local_native_vaes_resolver_handoff_not_loader_or_service','release':MODEL_ID,'revision':REVISION,
            'model_root':str(model_root),'vae_revision':VAE_COMPAT_REVISION,'resolver_source_sha':RESOLVER_SHA,'objects':objects,
            'metadata_modified':False,'service_enabled':False,'fp16_conversion_verified':False,
            'note':'actual upstream resolver must be source-pinned and patched elsewhere; no altered HF provenance.json'}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model-root',type=Path,required=True); p.add_argument('--handoff-sha256',required=True)
    a=p.parse_args(); print(json.dumps(verify_local_vae_handoff(a.model_root,a.model_root/'v2-local-assets.json',proof_sha=a.handoff_sha256),sort_keys=True,indent=2))


if __name__=='__main__':main()
