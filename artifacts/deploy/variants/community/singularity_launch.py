#!/usr/bin/env python3
"""Private Singularity V2 Ref2VA preflight/materializer; NEVER starts inference.

Run only on an operator-selected server holding the converted trunk and exact
official asset stage. All inputs are explicit paths/receipts; no shared service
state, PID scan, environment inference, sockets, Hub or remote calls. Preflight
reads every selected converted shard/official asset to verify actual bytes.
Only --materialize writes, exclusively into a NEW operator-owned private root.

Operator invocation (does not execute the printed native runtime configuration)::

    python singularity_launch.py --host ascend88 --port 9216 \
      --converted /PRIVATE/STAGED/SINGULARITY_NATIVE \
      --prepare-receipt /PRIVATE/STAGED/SINGULARITY_NATIVE/prepare_receipt.json \
      --audit-receipt /PRIVATE/RECEIPTS/full_cpu_byte_audit.json \
      --base-root /data2/h3-variants-322-ref2va \
      --base-receipt /data2/h3-variants-322-ref2va/verified-tree.json \
      --base-manifest /PRIVATE/RECEIPTS/receiver.json \
      --pipeline-source /PRIVATE/RUNTIME/pipeline_minimax_h3.py \
      --time-source /PRIVATE/RUNTIME/time_request.py \
      --request /PRIVATE/REQUESTS/single_reference.json \
      --acknowledge-fp16-candidate --materialize /PRIVATE/NEW/singularity-ref2va

The request JSON uses an internal explicit references=[{kind:image,path,sha256}]
contract, NOT an asserted OpenAI multipart schema. The separate runtime binder
must verify API translation and the 910A NanToNum streaming compatibility fix.

Native default 50 evaluations is proven by the pinned pipeline source; it is NOT
a claim the Singularity publisher mandates 50, nor original 49-step acceptance.
This lane is genuine Ref2VA-only: no combined/FL2VA/T2VA fallback, LoRA, Turbo,
PDD, sparse model, runtime CPU offload or premature registry/service entry.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import socket

from community_contract import BASE_REPO, BASE_REVISION, SINGULARITY, native_specs
from prepare_community import INDEX, container, pinned_json, sha256, unique_object

PREPARE_RECEIPT_SHA = "be68cdf109f22665d8c9b618bc8967c9e5f718b11282c0b9dc33fa7240d6325d"
BASE_SOURCE_RECEIPT_SHA = "6f4d5fd4c76039feaf1a98e4d048769565cc2cf176c0ff1416d1d8f22f0571e4"
BASE_MANIFEST_SHA = "aba44b5d9cb52e0f6ee56fd9789eddd86dd2a3ae599612fb6e938dacd8b0a393"
BASE_OBJECTS, BASE_BYTES, CONVERTED_BYTES = 81, 144051182613, 66280485392
BASE_ROOTS = {"ascend58": "/home/h3-variants-322-ref2va", "ascend88": "/data2/h3-variants-322-ref2va"}
ROLES = {"text_encoder", "processor", "tokenizer", "video_vae", "audio_vae"}
HEX = re.compile(r"[0-9a-f]{64}\Z")
PIPELINE_SHA = "f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473"
TIME_REQUEST_SHA = "c20569799afd74c984e6a323a12c0a587dc6c70d84d375770c81cdccb503de9e"


def read_json(path, *, digest=None, max_bytes=2 * 1024**2):
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f"Canonical bounded input required: {path}")
    data = path.read_bytes()
    if digest is not None and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Pinned JSON SHA mismatch: {path.name}")
    return json.loads(data, object_pairs_hook=unique_object)


def regular(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path or not path.is_file():
        raise ValueError(f"Only canonical physical regular files are admitted: {path}")
    return path


def identity(path):
    st = Path(path).stat()
    # Rehash can update atime legitimately. Track immutable identity/content
    # metadata, not stat_result equality including last-access timestamps.
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def check_bytes(path, size, digest):
    regular(path)
    before = identity(path)
    if type(size) is not int or size <= 0 or not isinstance(digest, str) or not HEX.fullmatch(digest):
        raise ValueError("Malformed independently pinned size/digest")
    if before[2] != size or sha256(path) != digest or identity(path) != before:
        raise ValueError(f"Actual file differs from verified receipt: {path.name}")


def validate_base_manifest(rows):
    if not isinstance(rows, dict) or set(rows) != {f"r{i:03d}" for i in range(BASE_OBJECTS)}:
        raise ValueError("Wrong exact official Ref2VA object identifiers")
    seen, total, roles = set(), 0, set()
    for row in rows.values():
        if not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError("Official manifest object schema differs")
        p = PurePosixPath(row["path"])
        if str(p) != row["path"] or p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != "Ref2VA":
            raise ValueError("Official role must stay inside Ref2VA")
        if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", x) for x in p.parts) or p in seen:
            raise ValueError("Invalid/duplicate official manifest path")
        if (len(p.parts) == 2 and p.name == "model_index.json"):
            pass
        elif len(p.parts) == 3 and p.parts[1] in ROLES | {"transformer"}:
            roles.add(p.parts[1])
        elif str(p) not in {"Ref2VA/video_vae/source/config.json", "Ref2VA/video_vae/source/model.safetensors"}:
            raise ValueError("Unexpected nested official asset path")
        if type(row["bytes"]) is not int or not 0 < row["bytes"] <= 24 * 2**30 or not HEX.fullmatch(row["sha256"]):
            raise ValueError("Invalid official object size/SHA")
        seen.add(p); total += row["bytes"]
    if roles != ROLES | {"transformer"} or total != BASE_BYTES or PurePosixPath("Ref2VA/model_index.json") not in seen:
        raise ValueError("Official role/object/byte census differs")
    return rows


def verify_official_assets(root, receipt_path, manifest_path, *, host):
    root = Path(root)
    if host not in BASE_ROOTS or str(root) != BASE_ROOTS[host] or root.resolve() != root:
        raise ValueError("Use the exact independently verified host-specific Ref2VA root")
    receipt = read_json(receipt_path)
    expected = {"scope": "direct_ref2va_stage_no_inference", "repo": BASE_REPO, "revision": BASE_REVISION,
                "partition": "Ref2VA", "host": host, "source_receipt_sha256": BASE_SOURCE_RECEIPT_SHA,
                "manifest_sha256": BASE_MANIFEST_SHA, "objects": BASE_OBJECTS, "bytes": BASE_BYTES, "verified": True}
    if any(receipt.get(k) != v for k, v in expected.items()) or Path(receipt_path) != root / "verified-tree.json":
        raise ValueError("Official Ref2VA stage receipt is not the exact verified release/host")
    rows = validate_base_manifest(read_json(manifest_path, digest=BASE_MANIFEST_SHA))
    selected = []
    for name, row in rows.items():
        rel = PurePosixPath(row["path"])
        if len(rel.parts) >= 3 and rel.parts[1] in ROLES:
            path = root / row["path"]
            check_bytes(path, row["bytes"], row["sha256"])
            selected.append(row)
    if not selected or {PurePosixPath(x["path"]).parts[1] for x in selected} != ROLES:
        raise ValueError("Required verified official encoder/processor/tokenizer/VAEs missing")
    model_index = read_json(root / "Ref2VA/model_index.json")
    if model_index != pinned_json("Ref2VA_model_index.json"):
        raise ValueError("Official root has incorrect partition/tasks/shifts")
    # Refuse an unmanifested extra file inside a linked role, including LoRA or
    # scale/config additions that might redirect a component loader.
    expected_paths = {root / row["path"] for row in selected}
    actual = set()
    for role in ROLES:
        for path in (root / "Ref2VA" / role).rglob("*"):
            if path.is_symlink():
                raise ValueError("Official role contains a symlink")
            if path.is_file(): actual.add(path)
    if actual != expected_paths:
        raise ValueError("Official role tree contains extra/missing unverified objects")
    return {"base_repository": BASE_REPO, "base_revision": BASE_REVISION,
            "manifest_sha256": BASE_MANIFEST_SHA, "stage_receipt_sha256": sha256(Path(receipt_path)),
            "objects_verified_now": len(selected), "asset_bytes_verified_now": sum(x["bytes"] for x in selected),
            "roles": sorted(ROLES), "host": host, "root": str(root)}


def verify_converted(root, prepare_receipt, audit_receipt):
    root = Path(root)
    if root.resolve() != root or not root.is_dir():
        raise ValueError("Canonical converted root required")
    prepare = read_json(prepare_receipt, digest=PREPARE_RECEIPT_SHA)
    if Path(prepare_receipt) != root / "prepare_receipt.json":
        raise ValueError("Prepare receipt must belong to the selected converted root")
    release = prepare.get("release", {})
    if (prepare.get("applied"), prepare.get("completed"), prepare.get("artifact_full_sha_verified"),
        release.get("alias"), release.get("sha256"), release.get("revision")) != (
        True, True, True, SINGULARITY.alias, SINGULARITY.sha256, SINGULARITY.revision):
        raise ValueError("Converted trunk is not this exact complete Singularity V2")
    if prepare.get("source_modified") is not False or prepare.get("runtime_cpu_weight_offload") is not False:
        raise ValueError("Wrong source mutation or runtime offload conversion scope")
    audit = read_json(audit_receipt)
    if (audit.get("scope"), audit.get("passed"), audit.get("profile"), audit.get("source_sha256"),
        audit.get("tensors"), audit.get("qkv_complete_scan"), audit.get("dtype_counts")) != (
        "full_cpu_singularity_native_conversion_audit_not_npu_deployment", True, SINGULARITY.alias,
        SINGULARITY.sha256, 535, 52, {"F32": 13, "F16": 522}):
        raise ValueError("Full independent source-to-output byte audit must pass first")
    spec = native_specs()
    islands = {k for k, (dtype, _) in spec.items() if dtype == "F32"}
    if set(audit.get("fp32_byte_exact_sha256", {})) != islands or any(not HEX.fullmatch(d) for d in audit["fp32_byte_exact_sha256"].values()):
        raise ValueError("All 13 FP32 islands must have exact independent byte audit")
    part, trunk = root / "Ref2VA", root / "Ref2VA/transformer"
    if trunk.resolve() != trunk or not trunk.is_dir():
        raise ValueError("Converted transformer must be physical, not an original-base symlink")
    if read_json(part / "model_index.json") != pinned_json("Ref2VA_model_index.json") or read_json(trunk / "config.json") != pinned_json("Ref2VA_transformer_config.json"):
        raise ValueError("Wrong Ref2VA partition architecture/task/shift metadata")
    index = read_json(trunk / INDEX)
    expected = pinned_json("Ref2VA_transformer_model.safetensors.index.json")["weight_map"]
    shards = sorted(set(expected.values()))
    if index.get("weight_map") != expected or len(shards) != 13 or set(prepare.get("shards", {})) != set(shards) or set(audit.get("shards_readback_sha256", {})) != set(shards):
        raise ValueError("Complete 13-shard exact native key map required")
    total_file, payload, seen, counts = 0, 0, set(), {"F32": 0, "F16": 0}
    for shard in shards:
        path = trunk / shard
        entry = prepare["shards"][shard]
        if audit["shards_readback_sha256"][shard] != entry["sha256"]:
            raise ValueError("Audit and conversion output SHA differ")
        check_bytes(path, entry["bytes"], entry["sha256"])
        _, tensors = container(path)
        if set(tensors) != {k for k, v in expected.items() if v == shard}:
            raise ValueError("Output shard has omitted/unindexed/extra tensor")
        for name, value in tensors.items():
            dtype, shape = spec[name]
            if value.dtype != ("F32" if dtype == "F32" else "F16") or value.shape != shape or name in seen:
                raise ValueError("Converted output dtype/shape differs from release")
            seen.add(name); counts[value.dtype] += 1; payload += value.end - value.begin
        total_file += entry["bytes"]
    if total_file != CONVERTED_BYTES or payload != index["metadata"]["total_size"] or payload != audit["payload_bytes_verified"] or counts != {"F32": 13, "F16": 522}:
        raise ValueError("Converted full file/payload/dtype census differs")
    return {"alias": SINGULARITY.alias, "source_sha256": SINGULARITY.sha256,
            "prepare_receipt_sha256": PREPARE_RECEIPT_SHA, "audit_receipt_sha256": sha256(Path(audit_receipt)),
            "shards": prepare["shards"], "files_bytes": total_file, "payload_bytes": payload,
            "root": str(root), "full_readback_reverified_now": True}


def native_default_schedule(pipeline_source, time_source):
    regular(pipeline_source); regular(time_source)
    if sha256(pipeline_source) != PIPELINE_SHA or sha256(time_source) != TIME_REQUEST_SHA:
        raise ValueError("Native pipeline/time source differs from reviewed defaults")
    # Both are pins from inspected code, not a guessed model-card recommendation.
    return {"evaluations": 50, "sigma_boundaries": 51, "video_shift": 12.0, "audio_shift": 3.0,
            "base_schedule": None, "sampler": "native x0/Euler-eta0 separate video/audio clocks",
            "precision_of_grid": "torch.float32 CPU linspace and shift (native implementation)",
            "reason": "pipeline _resolve_sigma_positions uses sampling.num_inference_steps or 50; no base_schedule in fixed Ref2VA index",
            "publisher_mandates_steps": False, "original_49_step_reference_claimed": False,
            "pipeline_source_sha256": PIPELINE_SHA, "time_source_sha256": TIME_REQUEST_SHA}


@dataclass(frozen=True)
class Policy:
    alias: str = SINGULARITY.alias
    task: str = "ref2va"
    steps: int = 50
    host: str = "127.0.0.1"
    port: int = 0
    world_size: int = 8
    dit_tp: int = 2
    ulysses: int = 4
    encoder_tp: int = 8
    cpu_offload: bool = False
    layerwise_offload: bool = False
    hsdp: bool = False
    lora: str | None = None
    precision: str = "fp16-candidate"
    acknowledge_fp16_candidate: bool = False

    def validate(self):
        if (self.alias, self.task, self.steps) != (SINGULARITY.alias, "ref2va", 50):
            raise ValueError("Genuine independent Singularity Ref2VA native-50 lane only; no Turbo/49/FL2VA fallback")
        if self.host != "127.0.0.1" or type(self.port) is not int or not 1024 <= self.port <= 65535 or self.port in (8000, 9198):
            raise ValueError("Dedicated nonnative loopback port required")
        if (self.world_size, self.dit_tp, self.ulysses, self.encoder_tp) != (8, 2, 4, 8):
            raise ValueError("Initial lane fixes 8-card DiT TP2+USP4 / encoder TP8; prove actual physical groups separately")
        if self.cpu_offload or self.layerwise_offload or self.hsdp or self.lora is not None:
            raise ValueError("No runtime CPU/layerwise offload, HSDP replacement or LoRA/Turbo")
        if self.precision != "fp16-candidate" or not self.acknowledge_fp16_candidate:
            raise ValueError("Explicit acknowledgement of BF16 source -> FP16 numerical candidate required")


def guard_request(request, policy):
    policy.validate()
    allowed = {"model", "task", "prompt", "seed", "num_inference_steps", "flow_shift", "audio_flow_shift",
               "guidance_scale", "width", "height", "num_frames", "references"}
    if not isinstance(request, dict) or set(request) != allowed:
        raise ValueError("Use an explicit request schema; unknown/missing fields cannot trigger another sampler")
    if (request["model"], request["task"], request["num_inference_steps"], request["flow_shift"], request["audio_flow_shift"], request["guidance_scale"]) != (policy.alias, "ref2va", 50, 12., 3., 1.):
        raise ValueError("Request must repeat Ref2VA alias/native-50/12/3/CFG1 exactly")
    if not isinstance(request["prompt"], str) or not request["prompt"].strip() or type(request["seed"]) is not int or request["seed"] < 0:
        raise ValueError("Concrete prompt and nonnegative seed required")
    if any(type(request[k]) is not int or request[k] <= 0 or request[k] % 32 for k in ("width", "height")) or request["num_frames"] not in (124, 243):
        raise ValueError("Initial acceptance scope uses 32-aligned canvas and explicit 124/243 frames")
    refs = request["references"]
    if not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], dict) or set(refs[0]) != {"kind", "path", "sha256"} or refs[0]["kind"] != "image":
        raise ValueError("Initial genuine Ref2VA scope requires exactly one explicit image reference, not FL2VA keyframe API")
    ref = regular(Path(refs[0]["path"]))
    if len(refs) != 1 or ref.stat().st_size > 32 * 1024**2:
        raise ValueError("Reference must be a bounded local image")
    with ref.open("rb") as handle:
        prefix = handle.read(16)
    if not (prefix.startswith(b"\x89PNG\r\n\x1a\n") or prefix.startswith(b"\xff\xd8\xff") or (prefix.startswith(b"RIFF") and prefix[8:12] == b"WEBP")):
        raise ValueError("Initial reference must have PNG/JPEG/WebP magic, not an arbitrary path relabeled image")
    if not HEX.fullmatch(refs[0]["sha256"]) or sha256(ref) != refs[0]["sha256"]:
        raise ValueError("Concrete reference image SHA does not match")
    return {"request": request, "reference_verified": True,
            "role": "single image reference through Ref2VA, not FL2VA first-frame anchoring",
            "public_api_payload_schema_verified": False}


class ValidatedPlan(dict):
    """In-memory preflight result, never deserialized JSON authorization."""
    def __init__(self, payload, checked_files, role_files=None):
        super().__init__(payload)
        self.seal = hashlib.sha256(json.dumps(self, sort_keys=True).encode()).hexdigest()
        self.identities = {Path(path): identity(path) for path in checked_files}
        self.role_files = {} if role_files is None else role_files

    def revalidate_for_materialize(self):
        if self.seal != hashlib.sha256(json.dumps(self, sort_keys=True).encode()).hexdigest():
            raise ValueError("Preflight plan changed after full receipt/byte verification")
        for path, original_identity in self.identities.items():
            regular(path)
            if identity(path) != original_identity:
                raise ValueError("Verified source changed after preflight; repeat the full preflight")
        for root, files in self.role_files.items():
            if root.resolve() != root or not root.is_dir() or any(p.is_symlink() for p in root.rglob("*")):
                raise ValueError("Verified official role directory changed after preflight")
            current = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
            if current != files:
                raise ValueError("Verified official role file census changed after preflight")


def build_plan(*, converted, prepare_receipt, audit_receipt, base_root, base_receipt, base_manifest,
               host, pipeline_source, time_source, request, policy):
    policy.validate()
    checked_request = guard_request(request, policy)
    weights = verify_converted(converted, prepare_receipt, audit_receipt)
    assets = verify_official_assets(base_root, base_receipt, base_manifest, host=host)
    schedule = native_default_schedule(pipeline_source, time_source)
    plan = {"schema": 1, "scope": "private_singularity_ref2va_preflight_not_service_or_inference", "alias": policy.alias,
            "converted": weights, "official_assets": assets, "request": checked_request, "schedule": schedule,
            "runtime_config": {"model_class_name": "MiniMaxH3Pipeline", "task_type": "ref2va", "dtype": "float16",
                "num_gpus": 8, "enforce_eager": True, "diffusion_load_format": "default",
                "parallel_config": {"tensor_parallel_size": 2, "ulysses_degree": 4, "ring_degree": 1,
                    "allgather_degree": 1, "text_encoder_tp_size": 8, "cfg_parallel_size": 1,
                    "vae_patch_parallel_size": 8, "use_hsdp": False},
                "enable_cpu_offload": False, "enable_layerwise_offload": False,
                "enable_distributed_layerwise_offload": False, "diffusion_offload_config": None,
                "lora_path": None, "cache_backend": None},
            "explicit_environment": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "H3_VARIANT_ID": "",
                "H3_SINGULARITY_PROFILE": policy.alias},
            "must_not_inherit_environment": ["H3_VARIANT_ID", "H3_VARIANT_STEPS", "H3_VARIANT_VIDEO_SHIFT", "H3_VARIANT_AUDIO_SHIFT", "H3_VARIANT_LORA"],
            "network": {"host": policy.host, "port": policy.port, "launch_executed": False},
            "remaining_runtime_gates": ["Pin private native CLI/config and separate 910A streaming NanToNum compatibility overlay",
                "Verify model class/task route and all 535 tensors on actual NPU ranks",
                "Verify resident FP16 encoder TP8 and DiT TP2+USP4 physical shards/groups, not only config",
                "Count actual 50 native evaluations and reference/target packing; quality/complete audio-video acceptance",
                "Measure rank-max cold/warm/HBM with no runtime CPU offload before publishing service"],
            "full_rehash_duration_measured": False,
            "rehash_scope": "all 13 converted shards plus selected official encoder/tokenizer/processor/VAEs; duration unknown until operator run",
            "nan_to_num_compatibility_overlay_verified": False, "physical_parallel_groups_verified": False,
            "npu_inference_verified": False, "service_enabled": False,
            "no_fl2va_or_shared_runtime_state_used": True}
    checked_files = [prepare_receipt, audit_receipt, base_receipt, base_manifest, pipeline_source, time_source,
                     Path(request["references"][0]["path"]), Path(converted) / "Ref2VA/model_index.json",
                     Path(converted) / "Ref2VA/transformer/config.json", Path(converted) / "Ref2VA/transformer" / INDEX]
    checked_files += [Path(converted) / "Ref2VA/transformer" / name for name in weights["shards"]]
    checked_files += [p for role in ROLES for p in (Path(base_root) / "Ref2VA" / role).rglob("*") if p.is_file()]
    role_files = {Path(base_root) / role: sorted(str(p.relative_to(Path(base_root) / role)) for p in (Path(base_root) / role).rglob("*") if p.is_file())
                  for role in ("Ref2VA/" + r for r in ROLES)}
    return ValidatedPlan(plan, checked_files, role_files)


def materialize(plan, destination):
    """Create only a new indexed Ref2VA root and JSON contracts; never spawn."""
    if not isinstance(plan, ValidatedPlan):
        raise ValueError("Materialization requires this process's completed preflight, not an unverified JSON plan")
    plan.revalidate_for_materialize()
    dest = Path(destination)
    if not dest.is_absolute() or dest.resolve() != dest or not dest.parent.is_dir() or dest.exists() or dest.is_symlink():
        raise ValueError("New canonical output root under an existing private parent required")
    if dest.parent.stat().st_uid != os.getuid() or dest.parent.stat().st_mode & 0o077:
        raise ValueError("Output parent must be operator-owned and private")
    if plan.get("service_enabled") is not False or plan.get("scope") != "private_singularity_ref2va_preflight_not_service_or_inference":
        raise ValueError("Only complete offline preflight plans may be materialized")
    converted = Path(plan["converted"]["root"])
    official = Path(plan["official_assets"]["root"])
    if any(dest == src or src in dest.parents or dest in src.parents for src in (converted, official)):
        raise ValueError("Materialization must be disjoint from all source trees")
    claim = dest.with_name(dest.name + ".materialize.claim")
    with claim.open("x") as handle:
        json.dump({"alias": SINGULARITY.alias, "pid": os.getpid(), "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()}, handle)
    dest.mkdir(mode=0o700)
    # Never copy the converter's unselected root links: expose Ref2VA ONLY.
    part = dest / "Ref2VA"; part.mkdir(mode=0o700)
    (part / "transformer").symlink_to(converted / "Ref2VA/transformer")
    (part / "model_index.json").write_text(json.dumps(pinned_json("Ref2VA_model_index.json"), indent=2) + "\n")
    for role in sorted(ROLES):
        (part / role).symlink_to(official / "Ref2VA" / role)
    runtime = dict(plan["runtime_config"], model=str(part))
    for name, value in (("preflight.json", plan), ("runtime_config.json", runtime), ("request.json", plan["request"]["request"])):
        with (dest / name).open("x") as handle:
            json.dump(value, handle, indent=2); handle.write("\n")
    return {"materialized": str(dest), "indexed_model_path": str(part),
            "model_class_name": "MiniMaxH3Pipeline", "task_type": "ref2va",
            "launch_executed": False, "service_enabled": False,
            "next": "Operator must bind source-pinned private CLI and separate NanToNum compatibility overlay; no generic serve fallback is emitted"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=BASE_ROOTS, required=True)
    for name in ("converted", "prepare-receipt", "audit-receipt", "base-root", "base-receipt", "base-manifest", "pipeline-source", "time-source", "request"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--acknowledge-fp16-candidate", action="store_true")
    p.add_argument("--materialize", type=Path)
    args = p.parse_args()
    if os.uname().sysname != "Linux" or socket.gethostname() != args.host:
        p.error("Only the exact operator-selected NPU host may read/preflight its local staged bytes")
    policy = Policy(port=args.port, acknowledge_fp16_candidate=args.acknowledge_fp16_candidate)
    plan = build_plan(converted=args.converted, prepare_receipt=args.prepare_receipt, audit_receipt=args.audit_receipt,
        base_root=args.base_root, base_receipt=args.base_receipt, base_manifest=args.base_manifest, host=args.host,
        pipeline_source=args.pipeline_source, time_source=args.time_source, request=read_json(args.request), policy=policy)
    print(json.dumps(materialize(plan, args.materialize) if args.materialize else plan, indent=2))


if __name__ == "__main__":
    main()
