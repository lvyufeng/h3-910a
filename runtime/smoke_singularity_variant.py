#!/usr/bin/env python3
"""R323 one normal multipart Singularity Ref2VA request, submit-once semantics.

Run only on the leased ascend88 serving host. References/media stay on that
server. A missing POST response must be reconciled by original job ID, never
replayed; --wait-id issues only GETs. Complete video/stereo census is a smoke,
not visual reference fidelity, quality approval or a published service claim.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from urllib import parse, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_job import NoRedirect, fetch_video, json_request, multipart, wait_for_job

ALIAS = "minimax-h3-singularity-v2-ref2va"
BASE = "http://127.0.0.1:28476/v1"
OUT = Path("/data2/h3-variants-323-singularity-run")
TP8_OUT=Path('/data2/h3-variants-323-singularity-tp8-run')
REFPAD_OUT=Path('/data2/h3-variants-323-singularity-refpad-live-run')
SEEDED_OUT=Path('/data2/h3-variants-324-singularity-cache-run')
FAILED_JOB='video_gen_7fc2fea3f5924dddb3130537874d2556'
FRAMES = {5: 124, 10: 243}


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
    if seconds not in FRAMES or size not in ("832x480", "864x480", "1344x768") or type(seed) is not int or seed < 0 or not prompt.strip():
        raise ValueError("Explicit bounded reference smoke geometry/prompt/seed required")
    return {"model": ALIAS, "prompt": prompt, "seconds": seconds, "size": size,
            "num_frames": FRAMES[seconds], "fps": 24, "num_outputs_per_prompt": 1,
            "guidance_scale": 1, "flow_shift": 12, "num_inference_steps": 50,
            "seed": seed, "generate_sound": "true", "quality": "lossless",
            "extra_params": json.dumps({"task": "ref2va", "audio_flow_shift": 3})}


def reference_file(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path or Path("/data2") not in path.parents or not path.is_file() or not 0 < path.stat().st_size <= 32 * 1024**2:
        raise ValueError("Only a bounded canonical image already on this server")
    data = path.read_bytes()
    ext = path.suffix.lower()
    valid = ((ext == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
             or (ext in (".jpg", ".jpeg") and data.startswith(b"\xff\xd8\xff"))
             or (ext == ".webp" and data.startswith(b"RIFF") and data[8:12] == b"WEBP"))
    if not valid: raise ValueError("Reference extension and actual image signature differ")
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "wire_field": "input_references", "role": "Ref2VA image reference, not FL2VA first-frame keyframe"}


def submission(prompt, image, *, seconds=5, size="832x480", seed=323):
    ref = reference_file(image)
    form = fields(prompt, seconds, size, seed)
    # Exact native list[UploadFile] ABI; do not use JSON image_reference URLs,
    # input_reference single-keyframe path, or hand-built private inference API.
    body, content_type = multipart(form, [("input_references", Path(image))])
    return form, body, content_type, ref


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
    if result["audio_samples_per_channel"] <= 0 or abs(result["audio_duration_s"] - FRAMES[seconds] / 24) > .25:
        raise ValueError("Missing/truncated stereo audio")
    with Path(path).open("rb") as handle: result["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    result["bytes"] = Path(path).stat().st_size
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--seconds", choices=(5, 10), type=int, default=5)
    p.add_argument("--size", choices=("832x480", "864x480", "1344x768"), default="832x480")
    p.add_argument("--seed", type=int, default=323)
    p.add_argument("--timeout", type=int, default=5400)
    p.add_argument("--wait-id")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--after-tp2-oom", action="store_true", help="select the separately reconciled resident TP8 endpoint")
    modes.add_argument("--after-reflection-failure", action="store_true", help="select the bit-checked image-padding recovery")
    modes.add_argument("--r324-fa-seeded", action="store_true", help="select the independently bound same-host two-FA-object recovery")
    a = p.parse_args()
    if sys.platform != "linux" or socket.gethostname() != "ascend88":
        p.error("Only exact private R323 run on authorized ascend88")
    try:
        out, base = select_endpoint(a.after_tp2_oom, a.after_reflection_failure, a.r324_fa_seeded)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if out.resolve() != out or not out.is_dir() or out.stat().st_uid != os.getuid() or out.stat().st_mode & 0o077 or not 60 <= a.timeout <= 7200:
        p.error("Only exact private R323 run on authorized ascend88")
    os.umask(0o077)
    media, receipt = out / "singularity-smoke.mp4", out / "singularity-smoke-receipt.json"
    if media.exists() or receipt.exists(): p.error("Use a new run; existing smoke outputs are never overwritten")
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    models = json_request(client, base + "/models", timeout=10)
    if [m["id"] for m in models["data"]] != [ALIAS]:
        p.error("Live served-model identity differs; no POST submitted")
    form, body, kind, ref = submission(a.prompt, a.image, seconds=a.seconds, size=a.size, seed=a.seed)
    submitted_file = out / "singularity-submitted.json"
    started = time.monotonic()
    if a.wait_id:
        job = a.wait_id
        if not submitted_file.is_file() or json.loads(submitted_file.read_text()).get("id") != job:
            p.error("GET-only resume requires original saved job ID")
    else:
        # Persist request hash before the single POST. Do not catch and retry an
        # uncertain submission. Operators reconcile saved original server jobs.
        with (out / "singularity-submission-attempted.json").open("x") as handle:
            json.dump({"model": ALIAS, "fields": form, "reference": ref, "request_sha256": hashlib.sha256(body).hexdigest()}, handle)
        submit = json_request(client, base + "/videos", timeout=60, data=body, content_type=kind)
        with submitted_file.open("x") as handle: json.dump(submit, handle)
        job = submit["id"]
    print(json.dumps({"job_id": job, "model": ALIAS, "task": "ref2va"}), flush=True)
    url = base + "/videos/" + parse.quote(job, safe="")
    final = wait_for_job(client, url, a.timeout, 5)
    result = {"scope": "normal_multipart_ref2va_av_smoke_not_quality_approval", "model": ALIAS, "task": "ref2va",
        "job_id": job, "reference": ref, "fields": form, "client_wall_s": time.monotonic() - started,
        "ended": {key: final.get(key) for key in ("status", "num_frames", "fps", "inference_time_s", "error")},
        "mode": "get_only_resume" if a.wait_id else "single_post", "visual_reference_fidelity_verified": False}
    if final.get("status") == "completed":
        try:
            fetch_video(client, url, media)
            result["probe"] = media_census(media, a.size, a.seconds)
        except Exception as exc:
            result["media_validation_error"] = str(exc)
    with receipt.open("x") as handle: json.dump(result, handle, indent=2)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if "probe" in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
