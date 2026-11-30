#!/usr/bin/env python3
"""Dedicated-process launch contract for a composed trunk (candidate, not defaults).

The composed trunk is a *plain checkpoint*, so it runs on the existing serving
profile -- but never with that profile's inherited defaults.  This module builds
and validates an explicit command instead of launching anything:

* loopback bind only (``127.0.0.1``), never ``0.0.0.0``;
* a **dedicated** port, and ``9198`` (the native profile's) is refused;
* an explicit variant ID that the request must repeat;
* DLO **off** and no CPU/layerwise weight offload -- the trunk must stay resident;
* a request JSON that passes ``request_guard`` (8 steps / shift 12 / ``lora``
  entry or an explicitly schedule-pinned trunk), never a bare fallback.

``--serve`` is intentionally absent and **no inherited launcher is printed**:
the staging owner supplies ``runtime/serve_h3_variant.sh``.  This tool emits the
settings that launcher must honour, performs the checks, and exits non-zero while
any prerequisite is unmet.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import request_guard  # noqa: E402
import schedule as sched  # noqa: E402
import variant_contract  # noqa: E402

#: Native profile port; a variant must not reuse it.
NATIVE_PORT = 9198
FORBIDDEN_HOSTS = ("0.0.0.0", "", "::")


@dataclass
class LaunchContract:
    alias: str
    model_dir: str
    host: str = "127.0.0.1"
    port: int = 0
    env: dict = field(default_factory=dict)
    command: str = ""
    violations: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.violations

    def refuse(self, message: str) -> None:
        self.violations.append(message)

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "model_dir": self.model_dir,
            "host": self.host,
            "port": self.port,
            "env": self.env,
            "command": self.command,
            "checks": self.checks,
            "accepted": self.ok,
            "violations": self.violations,
            "candidate_not_accepted_deployment": True,
        }


def build(
    alias: str,
    model_dir: Path,
    *,
    port: int,
    request: dict | None = None,
    extra_params: dict | None = None,
) -> LaunchContract:
    spec = variant_contract.get(alias)
    contract = LaunchContract(alias=alias, model_dir=str(model_dir), port=port)

    # 1. Host and port discipline.
    if contract.host in FORBIDDEN_HOSTS:  # pragma: no cover - default is loopback
        contract.refuse(f"host must be loopback, got {contract.host!r}")
    if port == NATIVE_PORT:
        contract.refuse(f"port {NATIVE_PORT} belongs to the native profile; pick a dedicated port")
    if not 1024 <= port <= 65535:
        contract.refuse(f"port {port} is not a usable dedicated port (1024-65535)")

    # 2. The composed trunk must exist and be the flavor it claims.
    partition = model_dir / "FL2VA"
    index = partition / "model_index.json"
    contract.checks["partition_index"] = str(index)
    if not index.is_file():
        contract.refuse(f"missing {index}; compose the trunk first")
    else:
        payload = json.loads(index.read_text())
        release = payload.get("_minimax_h3") or {}
        expected = sched.flavor_schedule(alias)
        shifts = release.get("sigma_shift_scales") or {}
        contract.checks["sigma_shift_scales"] = shifts
        if shifts.get("video") != expected.video_shift or shifts.get("audio") != expected.audio_shift:
            contract.refuse(
                f"trunk shift scales {shifts} do not match {expected.video_shift}/{expected.audio_shift}; "
                "the wrong schedule would be sampled"
            )
        if release.get("base_schedule") is not None:
            contract.refuse(
                "trunk pins _minimax_h3.base_schedule; this flavor uses the uniform+shift grid, "
                "and a pinned array would override it"
            )
        contract.checks["schedule"] = expected.as_dict()

    # 3. Request must be explicit; no bare fallback anywhere.
    if request is not None:
        verdict = request_guard.enforce(alias, request, extra_params=extra_params)
        contract.checks["request_guard"] = verdict.as_dict()
        if not verdict.ok:
            contract.refuse("request guard rejected the request: " + "; ".join(verdict.violations[:4]))
    else:
        contract.refuse("no request given; the launch must validate one concrete request")

    # 4. Explicit environment: resident weights, no DLO, no offload, dedicated port.
    contract.env = {
        "MODEL": str(model_dir),
        "HOST": contract.host,
        "PORT": str(port),
        "DTYPE": "half",
        "TASK_TYPE": "fl2va",
        "DLO": "0",
        "HSDP": "1",
        "HSDP_SHARD": "8",
        "OFFLOAD_CONFIG": "",
        "LORA": "",
        "VARIANT_ID": alias,
    }
    contract.checks["resident_no_offload"] = {
        "dlo": contract.env["DLO"],
        "offload_config_empty": contract.env["OFFLOAD_CONFIG"] == "",
        "lora_disabled_because_weights_are_premerged": contract.env["LORA"] == "",
    }
    if contract.env["DLO"] != "0":
        contract.refuse("DLO must be 0 for a resident trunk")
    if contract.env["OFFLOAD_CONFIG"]:
        contract.refuse("OFFLOAD_CONFIG must be empty: no CPU/layerwise weight offload")
    # Settings only.  The serving entrypoint belongs to the staging owner
    # (`runtime/serve_h3_variant.sh`); the legacy profile is never printed here
    # because it inherits DLO/HSDP/offload defaults this variant must not have.
    contract.env["SERVING_ENTRYPOINT"] = "runtime/serve_h3_variant.sh (staging owner)"
    contract.command = " ".join(f"{key}={value}" for key, value in contract.env.items())
    return contract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", required=True, choices=sorted(variant_contract.VARIANTS))
    parser.add_argument("--model-dir", type=Path, required=True, help="composed trunk directory")
    parser.add_argument("--port", type=int, required=True, help="dedicated port (never 9198)")
    parser.add_argument("--request", type=Path, help="concrete request JSON to validate")
    parser.add_argument("--json", type=Path, help="write the contract report here")
    args = parser.parse_args(argv)

    request = json.loads(args.request.read_text()) if args.request else None
    extra = None
    if isinstance(request, dict):
        extra = request.pop("extra_params", None)
        if isinstance(extra, str):
            extra = json.loads(extra)
    contract = build(args.alias, args.model_dir, port=args.port, request=request, extra_params=extra)
    text = json.dumps(contract.as_dict(), indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    return 0 if contract.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())