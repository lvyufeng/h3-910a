#!/usr/bin/env python3
"""FastH3 V2 only: audited local VAE path verification and source overlay.

The renderer returns candidate bytes from an exact public vLLM-Omni snapshot;
this module does not write a runtime file, install an override, load a model, or
authorize serving. The private worker would need these helper/stage sources and
the immutable role manifest on its trusted import path, and must pass the exact
canonical enrolled root as its model path. No runtime is imported here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import v2_stage_contract as stage

NATIVE_PATH = "vllm_omni/diffusion/models/minimax_h3/fasth3_checkpoint.py"
VLLM_OMNI_COMMIT = "8656334235dcd1c034dc61443fbcf6e3c4550ce3"
VENDORED_RESOLVER = stage.HERE / "upstream_vllm_omni" / NATIVE_PATH
ROLE_IDENTITIES = stage.HERE / "release_metadata/component-identities-323.json"
# R324's independently audited assembly. A different assembly needs a new audit
# and source pin, not a caller-supplied hash of arbitrary receipt bytes.
ASSEMBLY_RECEIPT_SHA = "f6fa36c5f80eb9283b30b9fbbb795c03c1ee17ace923141bc7ddbb31f3673069"
ASSEMBLY_RECEIPT = "v2-local-assets.json"
VAE_ROLES = ("video_vae", "audio_vae")
_REVISION_LINE = b"        revision = FASTH3_V2_NATIVE_VAE_REVISION\n"


def _verify_assembly(model_root: Path, receipt_path: Path, proof_sha: str) -> None:
    if proof_sha != ASSEMBLY_RECEIPT_SHA or receipt_path != model_root / ASSEMBLY_RECEIPT:
        raise ValueError("Require the independently pinned R324 assembly receipt at the enrolled root")
    receipt = stage.load(receipt_path, ASSEMBLY_RECEIPT_SHA)
    expected = {
        "scope": "official_v2_assets_materialized_no_runtime_no_serve",
        "materialized": True,
        "root": str(model_root),
        "alias": stage.ALIAS,
        "source_receipt_sha256": stage.SOURCE_RECEIPT_SHA,
        "base_revision": stage.BASE_REVISION,
        "native_vae_compatibility_revision": stage.VAE_COMPAT_REVISION,
        "component_identity_receipt_sha256": stage.ROLE_IDENTITY_SHA,
        "base_receipt_sha256": stage.APPROVED_BASE_RECEIPT_SHA,
        "role_objects": sum(stage.ROLE_COUNTS.values()),
        "role_counts": stage.ROLE_COUNTS,
        "local_role_paths": {role: str(model_root / role) for role in stage.ROLE_COUNTS},
        "metadata_modified": False,
        "precision_conversion_run": False,
        "service_enabled": False,
    }
    if not isinstance(receipt, dict):
        raise ValueError("Invalid R324 assembly receipt")
    for key, value in expected.items():
        if type(receipt.get(key)) is not type(value) or receipt[key] != value:
            raise ValueError(f"R324 assembly field differs: {key}")
    resolution = receipt.get("native_vae_resolution")
    if (not isinstance(resolution, dict) or resolution.get("resolver_source_sha256") != stage.RESOLVER_SHA
            or resolution.get("absolute_local_provenance_supported") is not False
            or resolution.get("local_links_automatically_consumed") is not False):
        raise ValueError("Assembly is not for the pinned native VAE resolver ABI")
    provenance = model_root / "provenance.json"
    if provenance.exists() or provenance.is_symlink():
        raise ValueError("Audited public V2 assembly must not add or override provenance.json")
    for name, digest in stage.META.items():
        stage.load(model_root / name, digest)


def _exact_vae_targets(model_root: Path, names: list[str]) -> dict[str, Path]:
    """Check the exact tree shape, canonical absolute leaf links, and one base."""
    children = defaultdict(set)
    for name in names:
        leaf = model_root / stage.relative(name)
        while leaf.parent != model_root:
            children[leaf.parent].add(leaf.name)
            leaf = leaf.parent
    for directory, expected in sorted(children.items()):
        stage.canonical(directory, directory=True)
        remaining = expected.copy()
        for entry in directory.iterdir():
            if entry.name not in remaining:
                raise ValueError(f"Extra entry in materialized VAE tree: {entry}")
            remaining.remove(entry.name)
        if remaining:
            raise ValueError(f"Missing entries in materialized VAE tree: {directory}: {sorted(remaining)}")

    targets = {}
    base_roots = set()
    for name in names:
        parts = stage.relative(name).parts
        link = model_root / name
        if not link.is_symlink():
            raise ValueError(f"Expected a materializer leaf symlink: {name}")
        target = stage.canonical(link.readlink())
        tail = ("FL2VA", *parts)
        if target.parts[-len(tail):] != tail:
            raise ValueError(f"VAE link must keep its exact FL2VA component path: {name}")
        base = target.parents[len(parts)]
        if base == model_root or base in model_root.parents or model_root in base.parents:
            raise ValueError(f"VAE base and assembly must be disjoint: {name}")
        base_roots.add(base)
        targets[name] = target
    if len(base_roots) != 1:
        raise ValueError("Both VAE components must reference one canonical base tree")
    return targets


def verify_local_vae_handoff(model_root: Path, vae_handoff: Path, *, proof_sha: str) -> dict[str, object]:
    """Verify the R324 assembly and rehash only its two VAE components.

    The approved base and transformer receipts identify the *historical*
    assembly; this function does not re-verify either complete checkpoint. It
    streams the canonical VAE targets through the existing per-file verifier,
    without importing Torch or deserializing tensors. Run only against an
    owner-controlled, staged tree; this isn't a lock across subsequent loads.
    """
    root = stage.canonical(model_root, directory=True)
    _verify_assembly(root, Path(vae_handoff), proof_sha)
    roles = stage.verified_role_identities(ROLE_IDENTITIES)
    specs = {name: spec for name, spec in roles.items() if name.split("/", 1)[0] in VAE_ROLES}
    names = sorted(specs)
    targets = _exact_vae_targets(root, names)
    verified = {name: stage.verify_file(path, specs[name]) for name, path in targets.items()}
    _verify_assembly(root, Path(vae_handoff), proof_sha)
    if _exact_vae_targets(root, names) != targets:
        raise ValueError("Materialized VAE links changed during verification")
    for name, path in targets.items():
        if stage.identity(path) != verified[name]:
            raise ValueError(f"Materialized VAE bytes changed during verification: {name}")
    return {
        "scope": "verified_local_native_vaes_resolver_handoff_not_loader_or_service",
        "release": stage.MODEL_ID,
        "revision": stage.REVISION,
        "model_root": str(root),
        "vae_revision": stage.VAE_COMPAT_REVISION,
        "resolver_revision": VLLM_OMNI_COMMIT,
        "resolver_source_sha": stage.RESOLVER_SHA,
        "resolver_source_scope": "pinned_public_snapshot_not_installed_runtime",
        "assembly_receipt_sha256": ASSEMBLY_RECEIPT_SHA,
        "component_identity_receipt_sha256": stage.ROLE_IDENTITY_SHA,
        "objects": {
            role: [name.split("/", 1)[1] for name in targets if name.startswith(role + "/")]
            for role in VAE_ROLES
        },
        "metadata_modified": False,
        "service_enabled": False,
        "fp16_conversion_verified": False,
    }


def resolve_verified_local_vaes(model_root: Path) -> Path:
    """Return the parent of video_vae and audio_vae, not an HF/cache root."""
    receipt = verify_local_vae_handoff(model_root, model_root / ASSEMBLY_RECEIPT, proof_sha=ASSEMBLY_RECEIPT_SHA)
    return Path(receipt["model_root"])


def render_local_vae_resolver_source(source: bytes, *, model_root: Path) -> bytes:
    """Render one branch in the exact public V2 method; do not apply it.

    Only the exact V2 class takes the local branch. Aliases of the enrolled
    root fail the canonical path check instead of silently downloading.
    Validation errors from that branch propagate without trying a download.
    Unenrolled V2 paths and FastH3 Omni/PDD keep their original methods, revision
    rules, and return paths. The runtime's actual source must be verified before
    composing or installing any private overlay.
    """
    if not isinstance(source, bytes) or hashlib.sha256(source).hexdigest() != stage.RESOLVER_SHA:
        raise ValueError("Expected exact public vLLM-Omni V2 resolver source (RESOLVER_SHA)")
    if source.count(_REVISION_LINE) != 1:
        raise ValueError("Expected one pinned V2 resolve_native_vaes revision anchor")
    root = stage.canonical(model_root, directory=True)
    enrolled = str(root)
    guard = (
        "        if type(self) is FastH3CheckpointSpec:\n"
        "            from os.path import realpath\n"
        "\n"
        f"            if model_root == Path({enrolled!r}) or realpath(model_root) == {enrolled!r}:\n"
        "                from v2_local_vae_handoff import resolve_verified_local_vaes\n"
        "\n"
        "                return resolve_verified_local_vaes(model_root)\n"
    ).encode("utf-8")
    return source.replace(_REVISION_LINE, guard + _REVISION_LINE, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--handoff-sha256", required=True)
    args = parser.parse_args()
    report = verify_local_vae_handoff(args.model_root, args.model_root / ASSEMBLY_RECEIPT,
                                      proof_sha=args.handoff_sha256)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
