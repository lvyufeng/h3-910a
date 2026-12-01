#!/usr/bin/env python3
"""FastH3 V2 local assets ONLY: exact official files, no serve/runtime patch.

Operator supplies pinned metadata manifests from lead. All large payloads stay on
that Linux machine; this module verifies local bytes and links a NEW private
modular tree. It preserves release metadata verbatim and does not convert BF16,
substitute dense attention, fake a VSA backend, disable TP or claim lane readiness.

IMPORTANT native ABI: resolve_native_vaes(model_root) parses provenance.base_model
as hf://MiniMaxAI/MiniMax-H3@REV, calls download_weights_from_hf_specific with that
REV and FL2VA/{video,audio}_vae patterns, and appends /FL2VA. It does NOT consume
absolute local role paths simply because links exist here. This tool writes a
SEPARATE handoff only; never forges provenance to redirect that resolver.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import socket
import struct

MODEL_ID = "FastVideo/FastVideo-FastH3-8-Step-V2"
REVISION = "3da2ddfe1954d9cda4c05b643dc0f26007a655c5"
SOURCE_RECEIPT_SHA = "42be0ee6f0ac7ce5cfacf8bf6291e149eadbb9e2a0387f0cce84bb8f881afb6c"
SOURCE_OBJECTS, SOURCE_BYTES = 16, 70099653385
BASE_REPO, BASE_REVISION = "MiniMaxAI/MiniMax-H3", "42ed227ee7df40d41602854ae760620d6eb651fe"
APPROVED_BASE_RECEIPT_SHA = "27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9"
ROLE_IDENTITY_SHA = "12056b003d5c8960faa869ba6f7cacecaa3ff02e3f68b3bc12b51c43b6f5a221"
ROLE_IDENTITY_BYTES = 11593
VAE_COMPAT_REVISION = "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
ROLE_COUNTS = {"text_encoder": 23, "tokenizer": 4, "processor": 7, "video_vae": 18, "audio_vae": 13}
ALIAS = "minimax-h3-fasth3-v2-8-t2va"
RESOLVER_SHA = "3c879821f8dc0c4d3f3df8c607fd0ba13cc042c9409b4007eb0b9e68af2707e9"
META = {"fastvideo_inference.json": "6e7d92661c607c30f36743579e84baddffe50b8306668d670307208a24f65335",
        "modular_model_index.json": "8b4dd4222fa63565537f2f0286d25e0de07c96c6a58980d9ffe7cf7d51422b7c"}
HERE = Path(__file__).resolve().parent
HEX = re.compile(r"[0-9a-f]{64}\Z")


def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out: raise ValueError("Duplicate JSON key")
        out[key] = value
    return out


def canonical(path, directory=False):
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path or (not path.is_dir() if directory else not path.is_file()):
        raise ValueError(f"Canonical physical local {'directory' if directory else 'file'} required: {path}")
    return path


def load(path, pin=None):
    canonical(path)
    if path.stat().st_size > 4 * 1024**2: raise ValueError("Bounded metadata only")
    raw = path.read_bytes()
    if pin is not None and hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Pinned metadata SHA differs")
    return json.loads(raw, object_pairs_hook=unique)


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def verify_file(path, spec):
    canonical(path)
    if not isinstance(spec, (list, tuple)) or len(spec) != 3:
        raise ValueError("Expected stage_releases [size,algorithm,digest]")
    size, algo, digest = spec
    if type(size) is not int or size < 0 or algo not in ("sha256", "git_blob_sha1") or not re.fullmatch(r"[0-9a-f]{64}" if algo == "sha256" else r"[0-9a-f]{40}", digest):
        raise ValueError("Invalid object identity")
    before = identity(path)
    if before[2] != size: raise ValueError("Local object size differs")
    hasher = hashlib.new("sha256" if algo == "sha256" else "sha1")
    if algo == "git_blob_sha1": hasher.update(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""): hasher.update(block)
    if hasher.hexdigest() != digest or identity(path) != before:
        raise ValueError("Local object digest/identity changed")
    return before


def relative(name):
    p = PurePosixPath(name)
    if str(p) != name or p.is_absolute() or not p.parts or not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", x) for x in p.parts):
        raise ValueError("Unexpected relative asset path")
    return p


def read_header(path):
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8: raise ValueError("Truncated safetensors")
        n = struct.unpack("<Q", prefix)[0]
        if not 0 < n < 2 * 1024**2: raise ValueError("Unbounded safetensors header")
        raw = handle.read(n)
    if len(raw) != n: raise ValueError("Truncated header")
    header = json.loads(raw, object_pairs_hook=unique)
    tensors, cursor = {}, 0
    rows = [(k, v) for k, v in header.items() if k != "__metadata__"]
    for name, value in sorted(rows, key=lambda item: item[1]["data_offsets"][0]):
        shape, offsets = value["shape"], value["data_offsets"]
        if value["dtype"] != "BF16" or any(type(x) is not int or x <= 0 for x in shape) or offsets != [cursor, cursor + 2 * math.prod(shape)]:
            raise ValueError("Actual V2 tensors must be complete contiguous BF16 entries")
        cursor = offsets[1]; tensors[name] = tuple(shape)
    if 8 + n + cursor != path.stat().st_size: raise ValueError("Declared payload length differs")
    return tensors


def verify_transformer(root, receipt_path):
    canonical(root, True)
    if receipt_path != root / "staged-tree.json": raise ValueError("Receipt does not belong to source tree")
    receipt = load(receipt_path, SOURCE_RECEIPT_SHA)
    if receipt.get("repository", receipt.get("repo")) != MODEL_ID or receipt.get("revision") != REVISION:
        raise ValueError("Wrong V2 repository/revision")
    objects = receipt.get("objects")
    if not isinstance(objects, dict): raise ValueError("Missing exact stage_releases objects map")
    files = {name: [entry["bytes"], entry["algorithm"], entry["digest"]] for name, entry in objects.items()}
    if len(files) != SOURCE_OBJECTS or sum(x[0] for x in files.values()) != SOURCE_BYTES or receipt.get("total_bytes") != SOURCE_BYTES:
        raise ValueError("Expected exact official V2 16-object/70GB source receipt")
    expected_shards = {f"transformer/diffusion_pytorch_model-{i:05d}-of-00014.safetensors" for i in range(1, 15)}
    observed_shards = {name for name in files if name.endswith(".safetensors")}
    if observed_shards != expected_shards:
        # Some exports use model-* names: accept only if their pinned exact
        # index names them, not by a guessed alternate loader convention.
        if len(observed_shards) != 14 or any(len(relative(n).parts) != 2 or not n.startswith("transformer/") for n in observed_shards):
            raise ValueError("Exactly 14 transformer shards in pinned tree required")
    identities, tensors, tensor_shards = {}, {}, {}
    for name, spec in files.items():
        relative(name); path = root / name
        identities[path] = verify_file(path, spec)
        if name in observed_shards:
            entries = read_header(path)
            if set(entries) & set(tensors): raise ValueError("Duplicate V2 tensor across shards")
            tensors.update(entries)
            tensor_shards.update({key: PurePosixPath(name).name for key in entries})
    transformer = root / "transformer"
    actual = set()
    for path in transformer.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and not path.is_file()):
            raise ValueError("No symlink/special/extra contents in linked transformer tree")
        if path.is_file(): actual.add(str(path.relative_to(root)))
    if actual != set(files):
        raise ValueError("Linked transformer tree contains extra or missing unverified files")
    indexes = [name for name in files if name.endswith(".safetensors.index.json")]
    if len(indexes) != 1: raise ValueError("One exact official transformer index required")
    index = load(root / indexes[0]); weight_map = index.get("weight_map", {})
    if weight_map != tensor_shards or {"transformer/" + n for n in weight_map.values()} != observed_shards:
        raise ValueError("Index does not cover the complete actual V2 tensors/shards")
    gates = {k: s for k, s in tensors.items() if "gate" in k and "compress" in k}
    expected_gates = {f"transformer_blocks.{i}.attn.to_gate_compress.weight" for i in range(50)}
    if len(tensors) != 688 or set(gates) != expected_gates or any(s != (7168, 5376) for s in gates.values()):
        raise ValueError("Expected actual 688 BF16 tensors and 50 learned 7168x5376 gates")
    return files, identities, {"objects": len(files), "bytes": SOURCE_BYTES, "tensors": len(tensors), "dtype": "BF16",
                              "learned_vsa_gates": len(gates), "gate_shape": [7168, 5376], "source_receipt_sha256": SOURCE_RECEIPT_SHA}


def role_paths(v2_manifest, vae_manifest):
    """Exact independent tree specs; size/digest equality is not a loader guess."""
    if v2_manifest.get("repository") != MODEL_ID or v2_manifest.get("revision") != REVISION:
        raise ValueError("V2 role manifest must identify the same fixed release")
    if vae_manifest.get("repository") != BASE_REPO or vae_manifest.get("revision") != VAE_COMPAT_REVISION:
        raise ValueError("Native VAE compatibility identity differs; do not use a training-provenance claim")
    roles = {}
    for source, allowed in ((v2_manifest, {"text_encoder", "tokenizer", "processor"}),
                            (vae_manifest, {"video_vae", "audio_vae"})):
        for name, spec in source.get("files", {}).items():
            p = relative(name)
            parts = p.parts[1:] if p.parts[0] == "FL2VA" else p.parts
            if not parts or parts[0] not in allowed: continue
            target = str(PurePosixPath(*parts))
            if target in roles: raise ValueError("Duplicate role file")
            roles[target] = spec
    counts = {role: sum(name.startswith(role + "/") for name in roles) for role in ROLE_COUNTS}
    if counts != ROLE_COUNTS: raise ValueError("Exact V2 23/4/7 encoder roles and 18/13 compatibility VAEs required")
    return roles


def verified_role_identities(path):
    if canonical(path).stat().st_size != ROLE_IDENTITY_BYTES:
        raise ValueError("Wrong exact independently generated component identity receipt length")
    row = load(path, ROLE_IDENTITY_SHA)
    revisions = {"v2": [MODEL_ID, REVISION], "compat_vae": [BASE_REPO, VAE_COMPAT_REVISION],
                 "verified_original": [BASE_REPO, BASE_REVISION]}
    if row.get("schema") != 1 or row.get("scope") != "immutable_release_object_identity_comparison_not_weights_or_production" or row.get("revisions") != revisions or row.get("kinds") != ROLE_COUNTS:
        raise ValueError("Component identities belong to another source/revision/scope")
    objects = row.get("objects")
    if not isinstance(objects, dict) or len(objects) != 65:
        raise ValueError("All 65 exact independent object identities required")
    roles = {}
    for name, spec in objects.items():
        p = relative(name)
        if p.parts[0] not in ROLE_COUNTS or len(p.parts) < 2 or not isinstance(spec, dict) or set(spec) != {"bytes", "algorithm", "digest"}:
            raise ValueError("Malformed exact role identity row")
        triple = [spec["bytes"], spec["algorithm"], spec["digest"]]
        if type(triple[0]) is not int or triple[0] < 0 or triple[1] not in ("sha256", "git_blob_sha1") or not re.fullmatch(r"[0-9a-f]{64}" if triple[1] == "sha256" else r"[0-9a-f]{40}", triple[2]):
            raise ValueError("Invalid exact role object digest")
        roles[name] = triple
    if {role: sum(n.startswith(role + "/") for n in roles) for role in ROLE_COUNTS} != ROLE_COUNTS:
        raise ValueError("Exact independent role census differs")
    return roles


@dataclass
class StagePlan:
    transformer_root: Path
    metadata_root: Path
    base_root: Path
    files: dict
    identities: dict
    report: dict
    seal: str = field(init=False)

    def __post_init__(self):
        self.seal = self.current_seal()

    def current_seal(self):
        payload = {"transformer_root": str(self.transformer_root), "metadata_root": str(self.metadata_root),
                   "base_root": str(self.base_root), "files": self.files, "report": self.report,
                   "identities": {str(path): value for path, value in self.identities.items()}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def preflight(*, transformer_root, source_receipt, metadata_root, base_root, base_receipt,
              base_receipt_sha=APPROVED_BASE_RECEIPT_SHA, role_identities):
    if base_receipt_sha != APPROVED_BASE_RECEIPT_SHA:
        raise ValueError("Existing FL2VA must use the exact independently verified peer manifest authority")
    roles = verified_role_identities(role_identities)
    files, identities, report = verify_transformer(transformer_root, source_receipt)
    identities.update({source_receipt: identity(source_receipt), role_identities: identity(role_identities)})
    canonical(metadata_root, True); canonical(base_root, True)
    for name, digest in META.items():
        path = metadata_root / name; load(path, digest); identities[path] = identity(path)
    base = load(base_receipt, base_receipt_sha)
    identities[base_receipt] = identity(base_receipt)
    # The approved 910A peer manifest is an immutable rNNN -> per-file identity
    # map, not a second HF download receipt. Its exact SHA is the authority.
    if (not isinstance(base, dict) or len(base) != 81
            or not all(isinstance(value, dict) and set(value) == {"path", "bytes", "sha256"} for value in base.values())):
        raise ValueError("Exact approved 81-object original FL2VA peer manifest required")
    base_files = {value["path"]: [value["bytes"], "sha256", value["sha256"]] for value in base.values()}
    if len(base_files) != 81:
        raise ValueError("Original peer manifest repeats a path")
    for name, spec in roles.items():
        existing = base_files.get("FL2VA/" + name)
        path = base_root / "FL2VA" / name
        if existing is None:
            raise ValueError("Approved original manifest does not contain exact role")
        # Source can be Git-blob pinned while peer transport uses SHA256; check
        # BOTH against the same physical bytes instead of comparing hex strings.
        if existing != spec:
            verify_file(path, existing)
        identities[path] = verify_file(path, spec)
    report.update({"scope": "official_v2_asset_preflight_no_runtime_no_serve", "materialized": False, "alias": ALIAS,
        "role_objects": len(roles), "role_counts": ROLE_COUNTS,
        "role_bytes": sum(x[0] for x in roles.values()), "base_revision": BASE_REVISION,
        "native_vae_compatibility_revision": VAE_COMPAT_REVISION, "component_identity_receipt_sha256": ROLE_IDENTITY_SHA,
        "base_receipt_sha256": base_receipt_sha,
        "precision_conversion_run": False, "runtime_cpu_offload": False, "metadata_modified": False,
        "tp_ready": False, "trained_vsa_backend_available": False, "service_enabled": False,
        "native_vae_resolution": {"abi": "hf://MiniMaxAI/MiniMax-H3@revision -> download_weights_from_hf_specific(cache_dir=None, FL2VA/video_vae/** + audio_vae/**) / FL2VA",
            "resolver_source_sha256": RESOLVER_SHA, "absolute_local_provenance_supported": False,
            "local_links_automatically_consumed": False,
            "next": "Operator must verify local HF compatibility cache or separately source-pin a local VAE resolver; do not forge official provenance"},
        "next_gates": ["Verify native modular loader maps every BF16 tensor including all 50 learned gates",
            "Explicit 910A FP16 precision conversion/range candidate; no silent BF16 cast or clipping",
            "Prove true TP2+USP4/encoderTP8 shards, HBM and supported physical groups",
            "Train-contract tile64 VSA selection/compression-gate backend golden parity; dense is forbidden",
            "Only then pin eight evaluations, 10/3 shifts, text-only task and measure actual audio/video quality"]})
    return StagePlan(transformer_root, metadata_root, base_root, roles, identities, report)


def materialize(plan, destination):
    if not isinstance(plan, StagePlan) or plan.seal != plan.current_seal():
        raise ValueError("Need this process's unchanged verified local StagePlan")
    dest = Path(destination)
    if not dest.is_absolute() or dest.resolve() != dest or dest.exists() or dest.is_symlink() or not dest.parent.is_dir() or dest.parent.stat().st_uid != os.getuid() or dest.parent.stat().st_mode & 0o077:
        raise ValueError("New destination under an owner-private canonical parent required")
    for src in (plan.transformer_root, plan.metadata_root, plan.base_root):
        if dest == src or src in dest.parents or dest in src.parents: raise ValueError("Output must be disjoint from every source")
    for path, original in plan.identities.items():
        canonical(path)
        if identity(path) != original: raise ValueError("Verified bytes changed since preflight")
    trunk = plan.transformer_root / "transformer"
    actual = {path for path in trunk.rglob("*") if path.is_file()}
    expected = {path for path in plan.identities if trunk in path.parents}
    if actual != expected or any(path.is_symlink() for path in trunk.rglob("*")):
        raise ValueError("Linked transformer census changed since full byte verification")
    claim = dest.with_name(dest.name + ".stage.claim")
    with claim.open("x") as handle: json.dump({"alias": ALIAS, "pid": os.getpid()}, handle)
    dest.mkdir(mode=0o700)
    (dest / "transformer").symlink_to(plan.transformer_root / "transformer")
    for name in META:
        # Preserve exact official metadata bytes, not an invented native index.
        with (dest / name).open("xb") as handle: handle.write((plan.metadata_root / name).read_bytes())
    for name in plan.files:
        out = dest / name; out.parent.mkdir(parents=True, exist_ok=True)
        out.symlink_to(plan.base_root / "FL2VA" / name)
    # Explicit local resolver handoff is NOT provenance.json, which has a real
    # upstream semantic and must never be used as a fake absolute-path hook.
    report = dict(plan.report, scope="official_v2_assets_materialized_no_runtime_no_serve", materialized=True,
                  root=str(dest), local_role_paths={role: str(dest / role) for role in ROLE_COUNTS})
    with (dest / "v2-local-assets.json").open("x") as handle: json.dump(report, handle, indent=2)
    return report


def refuse_serve(report):
    raise RuntimeError("Assets are not lane readiness: trained tile64 VSA/backend golden parity, native VAE cache routing and true TP remain unverified; no dense/no-TP fallback")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("transformer-root", "source-receipt", "metadata-root", "base-root", "base-receipt", "role-identities"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--expect-host", required=True)
    p.add_argument("--materialize", type=Path)
    a = p.parse_args()
    if os.uname().sysname != "Linux" or socket.gethostname() != a.expect_host:
        p.error("Only the explicitly selected local Linux preparation machine")
    os.umask(0o077)
    plan = preflight(transformer_root=a.transformer_root, source_receipt=a.source_receipt, metadata_root=a.metadata_root,
        base_root=a.base_root, base_receipt=a.base_receipt, role_identities=a.role_identities)
    print(json.dumps(materialize(plan, a.materialize) if a.materialize else plan.report, indent=2))


if __name__ == "__main__":
    main()
