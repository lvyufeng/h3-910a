#!/usr/bin/env python3
"""R323 one normal multipart Singularity Ref2VA request, submit-once semantics.

Run only on the leased ascend88 serving host. References/media stay on that
server. --wait-id resumes by GET only, requiring the linked attempt and saved
POST response from this client. Omit request flags on resume to use the saved
original; explicit --prompt/--image/--seed/--size/--seconds assert a match. An
uncertain POST or a legacy (unlinked) record is not authority to replay or to
create a new receipt; keep it for read-only operator reconciliation. The image
and request digests describe client wire bytes, not server-side use of the
reference or seed. Compare saved fields and the reference digest/length across
jobs, not multipart body digests (which include a random boundary). The
complete video/stereo census is a smoke, not quality or service approval.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import time
from typing import NamedTuple
from urllib import parse, request

# Also support the source-file import used by the offline Community checks.
if __package__:
    from .smoke_audio_extent import audio_extent
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from smoke_audio_extent import audio_extent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_job import JobError, NoRedirect, TERMINAL, fetch_video, json_request, multipart, wait_for_job

ALIAS = "minimax-h3-singularity-v2-ref2va"
HOST = "ascend88"
BASE = "http://127.0.0.1:28476/v1"
DATA_ROOT = Path("/data2")
OUT = Path("/data2/h3-variants-323-singularity-run")
TP8_OUT=Path('/data2/h3-variants-323-singularity-tp8-run')
REFPAD_OUT=Path('/data2/h3-variants-323-singularity-refpad-live-run')
SEEDED_OUT=Path('/data2/h3-variants-324-singularity-cache-run')
FAILED_JOB='video_gen_7fc2fea3f5924dddb3130537874d2556'
FRAMES = {5: 124, 10: 243}
SIZES = ("832x480", "864x480", "1344x768")
IMAGE_LIMIT = 32 * 1024**2
RECORD_LIMIT = 1024**2
REF_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
REF_FIELD = "input_references"
REF_ROLE = "Ref2VA image reference, not FL2VA first-frame keyframe"
ATTEMPT_FILE = "singularity-submission-attempted.json"
SUBMITTED_FILE = "singularity-submitted.json"
RECORD_SCHEMA = "singularity_ref2va_wire_v1"


class ImageSnapshot(NamedTuple):
    suffix: str
    data: bytes

    def read_bytes(self):
        # The shared multipart encoder reads a file-like source. Here it can
        # only read these already-validated bytes, never reopen the path.
        return self.data


def select_endpoint(after_tp2_oom=False, after_reflection_failure=False, r324_fa_seeded=False):
    if r324_fa_seeded:
        from seed_singularity_r324 import prior_closed

        prior_closed()
        proof=json.loads((SEEDED_OUT/'fa-seed-r324.json').read_bytes())
        if (proof.get('host'),proof.get('scope'),proof.get('cann_cache_copied'),proof.get('model_inputs_unchanged'))!=('ascend88','same_host_two_fa_objects_only_not_warm_e2e',False,True):
            raise ValueError('wrong fresh R324 exact FA seed scope')
        return SEEDED_OUT,'http://127.0.0.1:28481/v1'
    if after_reflection_failure:
        failure=json.loads((TP8_OUT/'singularity-smoke-receipt.json').read_bytes())
        if (failure.get('job_id')!=FAILED_JOB or failure.get('ended',{}).get('status')!='failed'
            or 'reflection_pad3d' not in (failure['ended'].get('error') or {}).get('message','')):
            raise ValueError('expected the previously reconciled terminal packed reflection failure')
        return REFPAD_OUT,'http://127.0.0.1:28479/v1'
    if after_tp2_oom:
        if not OUT.is_dir() or (OUT/'singularity-submission-attempted.json').exists():
            raise ValueError('no reconciled pre-submission TP2 failure')
        return TP8_OUT,'http://127.0.0.1:28478/v1'
    return OUT,BASE


def fields(prompt, seconds=5, size="832x480", seed=323):
    if (type(seconds) is not int or seconds not in FRAMES or size not in SIZES or type(seed) is not int or seed < 0
            or not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode("utf-8")) > RECORD_LIMIT // 4):
        raise ValueError("Explicit bounded reference smoke geometry/prompt/seed required")
    return {"model": ALIAS, "prompt": prompt, "seconds": seconds, "size": size,
            "num_frames": FRAMES[seconds], "fps": 24, "num_outputs_per_prompt": 1,
            "guidance_scale": 1, "flow_shift": 12, "num_inference_steps": 50,
            "seed": seed, "generate_sound": "true", "quality": "lossless",
            "extra_params": json.dumps({"task": "ref2va", "audio_flow_shift": 3})}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_bounded_file(path, limit, *, private=False):
    # Check the opened descriptor, not a preceding stat of a mutable pathname.
    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", opener=opener) as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f"Expected a bounded regular file: {path.name}")
        if private and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError(f"Expected an owner-private record: {path.name}")
        data = handle.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError(f"File snapshot exceeds the byte bound or is empty: {path.name}")
    return data


def reference_path(value):
    path = Path(value)
    if not path.is_absolute() or DATA_ROOT not in path.parents or ".." in path.parts or path.suffix.lower() not in REF_EXTENSIONS:
        raise ValueError("Only a bounded canonical image already on this server")
    return path


def reference_metadata(path, length, digest):
    return {"path": str(path), "sha256": digest, "bytes": length, "wire_field": REF_FIELD, "role": REF_ROLE}


def reference_file(path):
    path = reference_path(path)
    if path.resolve() != path:
        raise ValueError("Only a bounded canonical image already on this server")
    data = read_bounded_file(path, IMAGE_LIMIT)
    ext = path.suffix.lower()
    valid = ((ext == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
             or (ext in (".jpg", ".jpeg") and data.startswith(b"\xff\xd8\xff"))
             or (ext == ".webp" and data.startswith(b"RIFF") and data[8:12] == b"WEBP"))
    if not valid:
        raise ValueError("Reference extension and actual image signature differ")
    return ImageSnapshot(ext, data), reference_metadata(path, len(data), sha256(data))


def submission(prompt, image, *, seconds=5, size="832x480", seed=323):
    form = fields(prompt, seconds, size, seed)
    snapshot, ref = reference_file(image)
    # Exact native list[UploadFile] ABI. Upload only the immutable bytes that
    # passed the signature/size checks and supplied the recorded digest.
    body, content_type = multipart(form, [(REF_FIELD, snapshot)])
    boundary = content_type.split("boundary=", 1)[1].encode("ascii")
    if boundary in snapshot.data or boundary in prompt.encode("utf-8"):
        raise ValueError("Multipart boundary collides with request data; no POST attempted")
    return form, body, content_type, ref


def record_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def write_new_record(path, value):
    raw = record_bytes(value)
    if len(raw) > RECORD_LIMIT:
        raise ValueError(f"Record too large: {path.name}")
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return sha256(raw)


def read_record(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate key in original record: {path.name}")
            value[key] = item
        return value

    raw = read_bounded_file(path, RECORD_LIMIT, private=True)
    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"Expected original record object: {path.name}")
    return value, sha256(raw)


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def checked_reference(ref):
    if (not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not is_sha256(ref.get("sha256"))
            or type(ref.get("bytes")) is not int or not 0 < ref["bytes"] <= IMAGE_LIMIT):
        raise ValueError("Invalid saved reference metadata")
    if ref != reference_metadata(reference_path(ref["path"]), ref["bytes"], ref["sha256"]):
        raise ValueError("Invalid saved reference metadata")


def check_response(response, form, ref, *, job=None, terminal=False, created_at=None):
    ident = response.get("id") if isinstance(response, dict) else None
    if (not isinstance(ident, str) or re.fullmatch(r"video_gen_[0-9a-f]{32}", ident) is None
            or (job is not None and ident != job)):
        raise ValueError("Response ID differs from the original job or is missing/invalid")
    for key in ("model", "prompt", "size"):
        if response.get(key) != form[key]:
            raise ValueError(f"Response {key} differs from the original request or is missing")
    seconds = response.get("seconds")
    if type(seconds) not in (int, str) or str(seconds) != str(form["seconds"]):
        raise ValueError("Response seconds differs from the original request or is missing")
    # Some states don't expose resolved geometry and the public schema does
    # not require an echo of the reference or seed. Do not claim they do.
    for key, types, expected in (
        ("num_frames", (int,), form["num_frames"]), ("fps", (int, float), form["fps"]),
        ("seed", (int,), form["seed"]), ("reference", (dict,), ref),
        ("quality", (str,), form["quality"]), ("object", (str,), "video"),
    ):
        reported = response.get(key)
        if reported is not None and (type(reported) not in types or reported != expected):
            raise ValueError(f"Response {key} differs from the original request")
    response_created = response.get("created_at")
    if response_created is not None and (type(response_created) is not int or response_created < 0):
        raise ValueError("Invalid response creation timestamp")
    if created_at is not None and response_created != created_at:
        raise ValueError("Response creation timestamp differs from the original job")
    allowed = TERMINAL if terminal else TERMINAL | {"queued", "in_progress"}
    if not isinstance(response.get("status"), str) or response["status"] not in allowed:
        raise ValueError("Expected a terminal original job response" if terminal else "Unexpected POST response status")
    return ident


def original_request(out, base, args):
    attempt, attempt_sha = read_record(out / ATTEMPT_FILE)
    saved, _ = read_record(out / SUBMITTED_FILE)
    if attempt.get("schema") != RECORD_SCHEMA or saved.get("_singularity_attempt_sha256") != attempt_sha:
        raise ValueError("GET-only resume needs the linked original attempt and POST response; legacy/unlinked records cannot attest it")
    if (attempt.get("host"), attempt.get("endpoint"), attempt.get("model")) != (HOST, base, ALIAS):
        raise ValueError("Original attempt host, endpoint or model differs")
    if (not is_sha256(attempt.get("request_sha256")) or not isinstance(attempt.get("content_type"), str)
            or re.fullmatch(r"multipart/form-data; boundary=h3-job-[0-9a-f]{32}", attempt["content_type"]) is None):
        raise ValueError("Original attempt is missing its wire digest or content type")
    form = attempt.get("fields")
    if not isinstance(form, dict):
        raise ValueError("Original attempt is missing its request fields")
    expected = fields(form.get("prompt"), form.get("seconds"), form.get("size"), form.get("seed"))
    if record_bytes(form) != record_bytes(expected):
        raise ValueError("Original attempt fields differ from the exact Singularity form")
    ref = attempt.get("reference")
    checked_reference(ref)
    job = check_response(saved, form, ref, job=args.wait_id)
    for key in ("prompt", "seconds", "size", "seed"):
        asserted = getattr(args, key)
        if asserted is not None and asserted != form[key]:
            raise ValueError(f"Resume {key} differs from the original request")
    if args.image is not None:
        _, asserted_ref = reference_file(args.image)
        if asserted_ref != ref:
            raise ValueError("Resume reference metadata differs from the original request")
    return attempt, attempt_sha, saved, job


def media_census(path, size, seconds):
    import av
    width, height = map(int, size.split("x"))
    with av.open(str(path)) as c:
        vs, aas = list(c.streams.video), list(c.streams.audio)
        if len(vs) != 1 or len(aas) != 1:
            raise ValueError("Expected one complete video and generated stereo stream")
        v, a = vs[0], aas[0]
        if (v.width, v.height, float(v.average_rate or 0)) != (width, height, 24.) or a.channels != 2 or a.rate <= 0 or a.duration is None:
            raise ValueError("Wrong video geometry/fps or audio stereo metadata")
        n = sum(1 for _ in c.decode(v))
        if n != FRAMES[seconds]: raise ValueError("Wrong actual aligned frame count")
        result = {"frames": n, "width": width, "height": height, "fps": 24,
                  "audio_channels": a.channels, "audio_rate": a.rate, "audio_duration_s": float(a.duration * a.time_base),
                  "video_codec": v.codec_context.name, "audio_codec": a.codec_context.name}
    with av.open(str(path)) as c:
        result["audio_samples_per_channel"] = sum(x.samples for x in c.decode(audio=0))
    result["decoded_audio_duration_s"] = audio_extent(
        frames=n, fps=result["fps"], sample_rate=result["audio_rate"],
        metadata_seconds=result["audio_duration_s"], decoded_samples=result["audio_samples_per_channel"],
    )
    with Path(path).open("rb") as handle: result["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    result["bytes"] = Path(path).stat().st_size
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", help="required for a fresh attempt; optional original-value check on resume")
    p.add_argument("--image", type=Path, help="required for a fresh attempt; optional original snapshot check on resume")
    p.add_argument("--seconds", choices=tuple(FRAMES), type=int, help="fresh default: 5; original value on resume")
    p.add_argument("--size", choices=SIZES, help="fresh default: 832x480; original value on resume")
    p.add_argument("--seed", type=int, help="fresh default: 323; original value on resume")
    p.add_argument("--timeout", type=int, default=5400)
    p.add_argument("--wait-id", help="original saved job ID; GET only, never submit")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--after-tp2-oom", action="store_true", help="select the separately reconciled resident TP8 endpoint")
    modes.add_argument("--after-reflection-failure", action="store_true", help="select the bit-checked image-padding recovery")
    modes.add_argument("--r324-fa-seeded", action="store_true", help="select the independently bound same-host two-FA-object recovery")
    a = p.parse_args(argv)
    if sys.platform != "linux" or socket.gethostname() != HOST or not 60 <= a.timeout <= 7200:
        p.error("Only exact private R323 run on authorized ascend88 with a bounded timeout")
    resume = a.wait_id is not None
    try:
        out, base = select_endpoint(a.after_tp2_oom, a.after_reflection_failure, a.r324_fa_seeded)
        if out.resolve() != out or not out.is_dir() or out.stat().st_uid != os.getuid() or out.stat().st_mode & 0o077:
            raise ValueError("Only exact owner-private R323 run on authorized ascend88")
        media, receipt = out / "singularity-smoke.mp4", out / "singularity-smoke-receipt.json"
        if any(f.exists() or f.is_symlink() for f in (media, receipt)):
            raise ValueError("Existing smoke outputs are never overwritten")
        if resume:
            attempt, attempt_sha, submit, job = original_request(out, base, a)
        else:
            if any(f.exists() or f.is_symlink() for f in (out / ATTEMPT_FILE, out / SUBMITTED_FILE)):
                raise ValueError("Original submission evidence exists; do not replay POST")
            if a.prompt is None or a.image is None:
                raise ValueError("A fresh attempt requires --prompt and --image")
            form, body, kind, ref = submission(a.prompt, a.image, seconds=5 if a.seconds is None else a.seconds,
                                               size="832x480" if a.size is None else a.size,
                                               seed=323 if a.seed is None else a.seed)
            attempt = {"schema": RECORD_SCHEMA, "host": HOST, "endpoint": base, "model": ALIAS,
                       "fields": form, "reference": ref, "content_type": kind, "request_sha256": sha256(body)}
    except (OSError, ValueError) as exc:
        p.error(str(exc))

    old_mask = os.umask(0o077)
    try:
        return run_original(a, out, base, media, receipt, attempt,
                            recovered=(attempt_sha, submit, job) if resume else None,
                            payload=None if resume else body)
    except (OSError, ValueError, JobError) as exc:
        p.error(str(exc))
    finally:
        os.umask(old_mask)


def run_original(args, out, base, media, receipt, attempt, *, recovered, payload):
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    models = json_request(client, base + "/models", timeout=10).get("data")
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict) or models[0].get("id") != ALIAS:
        raise ValueError("Live served-model identity differs; no POST submitted")
    form, ref = attempt["fields"], attempt["reference"]
    started = time.monotonic()
    if recovered is not None:
        attempt_sha, submit, job = recovered
    else:
        # Exclusive durable claim first. A timeout, invalid response or failed
        # acknowledgement write leaves the attempt in place; never replay POST.
        if payload is None:
            raise ValueError("Missing original POST body")
        attempt_sha = write_new_record(out / ATTEMPT_FILE, attempt)
        try:
            submit = json_request(client, base + "/videos", timeout=60, data=payload, content_type=attempt["content_type"])
            job = check_response(submit, form, ref)
            # Keep the POST response at top level for existing audit consumers of id.
            write_new_record(out / SUBMITTED_FILE, {**submit, "_singularity_attempt_sha256": attempt_sha})
        except (OSError, ValueError, JobError) as exc:
            raise ValueError(f"Original POST not durably acknowledged; retain the attempt and never replay: {exc}") from exc
    print(json.dumps({"job_id": job, "model": ALIAS, "task": "ref2va"}), flush=True)
    url = base + "/videos/" + parse.quote(job, safe="")
    final = wait_for_job(client, url, args.timeout, 5)
    check_response(final, form, ref, job=job, terminal=True, created_at=submit.get("created_at"))
    result = {"scope": "normal_multipart_ref2va_av_smoke_not_quality_approval", "model": ALIAS, "task": "ref2va",
        "job_id": job, "reference": ref, "fields": form, "client_wall_s": time.monotonic() - started,
        "attempt_sha256": attempt_sha, "request_sha256": attempt["request_sha256"],
        "client_wall_scope": "resume_wait_only" if recovered is not None else "post_and_wait",
        "ended": {key: final.get(key) for key in ("id", "model", "status", "num_frames", "fps", "inference_time_s", "error")},
        "mode": "get_only_resume" if recovered is not None else "single_post", "visual_reference_fidelity_verified": False}
    if final["status"] == "completed":
        try:
            fetch_video(client, url, media)
            result["probe"] = media_census(media, form["size"], form["seconds"])
        except Exception as exc:
            result["media_validation_error"] = str(exc)
    with receipt.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if "probe" in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
