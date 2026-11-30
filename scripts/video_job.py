#!/usr/bin/env python3
"""Submit one H3-family job or query an existing one without resubmitting.

BASE is a native backend or OpenDirector gateway URL ending in /v1. Run on
an authorized server that can reach the selected backend; use --out only
when the artifact should be saved on that server. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from urllib import error, parse, request
import uuid

# OpenDirector uses 24 fps; the service aligns the result to its frame grid.
FPS = 24
TERMINAL = {"completed", "failed", "cancelled", "expired"}
RETRYABLE_GET = {429, 500, 502, 503, 504}


class JobError(Exception):
    pass


class NoRedirect(request.HTTPRedirectHandler):
    """Do not replay uploads or fetch a different host via a redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def base_url(value):
    parts = parse.urlsplit(value)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or not parts.path.rstrip("/").endswith("/v1")):
        raise argparse.ArgumentTypeError("use an http(s) URL ending in /v1 without credentials")
    return value.rstrip("/")


def output_size(value):
    found = re.fullmatch(r"([1-9][0-9]{0,4})x([1-9][0-9]{0,4})", value)
    if not found or any(int(x) % 32 for x in found.groups()):
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT with both dimensions divisible by 32")
    return value


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive, finite number of seconds")
    return number


def multipart(fields, refs):
    token = uuid.uuid4().hex
    boundary = f"h3-job-{token}"
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for index, (name, ref) in enumerate(refs, start=1):
        fmt = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ref.suffix.lower())
        if fmt is None:
            raise JobError("image references must be PNG, JPEG or WebP")
        # Use a safe wire name; the caller's filename may contain quotes/CRLF.
        filename = f"ref-{index}{ref.suffix.lower()}"
        header = (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                  f"Content-Type: {fmt}\r\n\r\n").encode()
        parts.extend((header, ref.read_bytes(), b"\r\n"))
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def submission(args):
    task = args.task or ("ref2va" if args.tier == "fasth3" else ("fl2va" if args.image else "t2va"))
    if args.tier == "fasth3" and (task != "ref2va" or not args.image or len(args.image) > 9):
        raise JobError("FastH3 PDD-8 needs ref2va and one to nine reference images in this client")
    if args.tier == "h3" and (task == "ref2va" or (task == "fl2va" and not 1 <= len(args.image) <= 2)
                              or (task == "t2va" and args.image)):
        raise JobError("Native H3 needs no images for t2va, or one/two for fl2va")
    size = args.size or ("832x480" if args.tier == "fasth3" else "864x480")
    # Do not send a guessed model alias to a native backend; it selects its
    # loaded checkpoint when model is omitted.
    extra = {"task": task}
    fields = {"prompt": args.prompt, "seconds": args.seconds, "num_frames": args.seconds * FPS,
              "size": size, "fps": FPS, "seed": args.seed,
              "num_inference_steps": 8 if args.tier == "fasth3" else 49}
    if task == "t2va":
        w, h = map(int, size.split("x"))
        ratios = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1, "4:3": 4 / 3, "3:4": 3 / 4}
        fields["aspect_ratio"] = args.aspect_ratio or min(ratios, key=lambda key: abs(math.log(w / h / ratios[key])))
    if args.tier == "fasth3":
        fields.update(guidance_scale=1, flow_shift=12)
        extra["audio_flow_shift"] = 3
    fields["extra_params"] = json.dumps(extra)
    refs = [("input_reference" if task == "fl2va" and len(args.image) == 1 else "input_references", path)
            for path in args.image]
    return fields, refs


def json_request(opener, url, *, timeout, data=None, content_type=None):
    headers = {"Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    with opener.open(request.Request(url, data=data, headers=headers), timeout=timeout) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise JobError("The service did not return a job object")
    return result


def wait_for_job(opener, url, timeout, interval):
    deadline = time.monotonic() + timeout
    last_status = None
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            state = json_request(opener, url, timeout=min(30, remaining))
        except error.HTTPError as exc:
            # Some vLLM-Omni versions return a terminal job snapshot in the
            # 500 body of the job GET. Only retry if no terminal state is known.
            try:
                state = json.load(exc)
            except (ValueError, OSError):
                state = {}
            finally:
                exc.close()
            if not isinstance(state, dict) or state.get("status") not in TERMINAL:
                if exc.code not in RETRYABLE_GET:
                    raise JobError(f"Status query returned HTTP {exc.code}; check the original job ID") from exc
                state = {}
        except (error.URLError, TimeoutError):
            state = {}
        status = state.get("status")
        if status in TERMINAL:
            return state
        if status not in (None, "queued", "in_progress"):
            raise JobError(f"Unrecognized job state: {status!r}")
        label = status or "temporary status-query error; retrying GET only"
        if label != last_status:
            print(label, file=sys.stderr, flush=True)
            last_status = label
        time.sleep(max(0, min(interval, deadline - time.monotonic())))
    raise JobError("Timed out waiting for the original job; use the wait command with its ID")


def fetch_video(opener, url, path):
    # Validate the media before creating a file and refuse to overwrite output.
    # A failed stream never removes a pre-existing file.
    with opener.open(url + "/content", timeout=60) as response:
        if response.headers.get_content_type() != "video/mp4":
            raise JobError("The service did not return an MP4")
        header = response.read(12)
        if len(header) != 12 or header[4:8] != b"ftyp":
            raise JobError("Invalid MP4 header")
        expected = response.headers.get("Content-Length")
        with path.open("xb") as output:
            output.write(header)
            shutil.copyfileobj(response, output, 256 * 1024)
            if expected is not None and output.tell() != int(expected):
                raise JobError(f"Incomplete download at {path}; keep the job ID and retry wait with a new path")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="submit once, then query the job")
    wait = commands.add_parser("wait", help="query an existing ID; never submits")
    for command in (generate, wait):
        command.add_argument("--base", required=True, type=base_url)
        command.add_argument("--timeout", type=positive_seconds, default=7200, help="maximum wait time, in seconds")
        command.add_argument("--poll", type=positive_seconds, default=5, help="status query interval, in seconds")
        command.add_argument("--out", type=Path, help="optional new MP4 file on this host; omit for timing only")
    generate.add_argument("--tier", choices=("h3", "fasth3"), required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--task", choices=("t2va", "fl2va", "ref2va"))
    generate.add_argument("--size", type=output_size, help="defaults to H3 864x480 / FastH3 832x480")
    generate.add_argument("--seconds", type=int, choices=range(4, 16), default=5)
    generate.add_argument("--aspect-ratio", choices=("16:9", "9:16", "1:1", "4:3", "3:4"), help="T2VA only; inferred from size by default")
    generate.add_argument("--image", type=Path, action="append", default=[], help="reference image; repeat for ordered images")
    generate.add_argument("--seed", type=int, default=1234)
    wait.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    job_id = getattr(args, "job_id", None)
    started = time.monotonic()
    try:
        if args.out is not None and args.out.exists():
            raise JobError(f"Output already exists: {args.out}")
        if args.command == "generate":
            fields, refs = submission(args)
            body, content_type = multipart(fields, refs)
            try:
                submitted = json_request(opener, args.base + "/videos", timeout=60, data=body, content_type=content_type)
                job_id = submitted.get("id")
            except error.HTTPError as exc:
                exc.close()
                raise JobError(f"Submit returned HTTP {exc.code}; check server logs before retrying") from exc
            except (error.URLError, TimeoutError, ValueError) as exc:
                raise JobError("Submit response was lost or invalid; check server jobs before retrying. POST was not repeated") from exc
            if not isinstance(job_id, str) or not job_id:
                raise JobError("Submit did not return a job ID; check server before retrying")
            print(f"submitted: {job_id}", file=sys.stderr, flush=True)
        url = args.base + "/videos/" + parse.quote(job_id, safe="")
        state = wait_for_job(opener, url, args.timeout, args.poll)
        keys = ("status", "num_frames", "duration_s", "fps", "inference_time_s", "error")
        result = {"job_id": job_id, "client_wait_s": round(time.monotonic() - started, 3),
                  **{key: state.get(key) for key in keys}}
        if state["status"] == "completed" and args.out is not None:
            fetch_video(opener, url, args.out)
            result["output"] = str(args.out)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if state["status"] == "completed" else 1
    except (JobError, OSError, ValueError) as exc:
        print(f"{exc}" + (f" (job: {job_id})" if job_id else ""), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
