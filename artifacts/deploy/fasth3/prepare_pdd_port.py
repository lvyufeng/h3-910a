#!/usr/bin/env python3
"""Prepare the published PDD port as an isolated source overlay.

Both upstream and generated file bytes are pinned. Never write to the existing
runtime in place. This is a source overlay, not a dependency or weight installer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PDD_MODULE = Path("vllm_omni/diffusion/models/minimax_h3/pdd.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(base: Path, files: dict, key: str) -> None:
    for name, pins in files.items():
        path = base / name
        if not path.is_file() or path.is_symlink() or base not in path.resolve().parents:
            raise ValueError(f"missing or linked source file: {name}")
        if sha256(path) != pins[key]:
            raise ValueError(f"{key} mismatch: {name}; this is not the compatible 910A source baseline")


def prepare(source: Path, destination: Path) -> None:
    source = source.resolve(strict=True)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    destination = destination.resolve()
    if not source.is_dir() or destination == source or source in destination.parents:
        raise ValueError("use an unused destination outside the source tree")
    if not (source / "pyproject.toml").is_file():
        raise ValueError("expected a vLLM-Omni source checkout with pyproject.toml")
    manifest = json.loads((ROOT / "pdd_port_manifest.json").read_text())
    files = manifest["files"]
    verify(source, files, "before_sha256")
    if (source / PDD_MODULE).exists() or (source / PDD_MODULE).is_symlink():
        raise ValueError("base already contains a PDD module")
    if sha256(ROOT / "pdd.py") != manifest["pdd.py_sha256"]:
        raise ValueError("PDD module fingerprint mismatch")

    # Test on just the seven pinned source files before copying the runtime.
    diff = str(ROOT / "pdd_port.patch")
    with tempfile.TemporaryDirectory(prefix="fasth3-source-check-") as tmp:
        stage = Path(tmp).resolve(strict=True)
        for name in files:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, stage / name)
        subprocess.run(["git", "apply", "--check", diff], cwd=stage, check=True)
        subprocess.run(["git", "apply", diff], cwd=stage, check=True)
        verify(stage, files, "after_sha256")
        for name in files:
            compile((stage / name).read_bytes(), name, "exec", dont_inherit=True)
        # Emit only the patched modules. Copy the rest of an independently
        # authorized source tree yourself, then overlay these files in that
        # private checkout. This tool never copies a whole installation.
        destination.mkdir(mode=0o700)
        for name in files:
            out = destination / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as handle:
                handle.write((stage / name).read_bytes())
        with (destination / PDD_MODULE).open("xb") as handle:
            handle.write((ROOT / "pdd.py").read_bytes())
    verify(destination, files, "after_sha256")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="existing compatible source-only 910A checkout")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the generated source overlay")
    args = parser.parse_args()
    try:
        prepare(args.base, args.out)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\nBase left unchanged. Do not reuse a partially written destination.\n")
    print(f"Prepared {args.out}; no service, weights or dependency installation was started.")


if __name__ == "__main__":
    main()
