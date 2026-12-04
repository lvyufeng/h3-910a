"""Read-only identity check for the original FL2VA audio VAE, not a loader.

No receipt or asset is read at import. The caller must supply an enrolled,
owner-controlled local directory and keep it unchanged for any later use.
Verification is a point-in-time check, not a lock across a subsequent load.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
from types import MappingProxyType

__all__ = ["verify_audio_assets"]

REPO_ID = "MiniMaxAI/MiniMax-H3"
REVISION = "0919fb684102ef115126612f3fbb84d1027e7317"

# R122 checkpoint_verified122 and FastVideo component-identities-323 agree on
# every basename, byte count and digest. The public receipts are cross-checked
# by the tests; production never reads them or accepts caller-supplied pins.
_SMALL_BLOBS = MappingProxyType({
    "config.json": (1973, "bc2a8dc3bfe9037e1f0e82e97f309019b6a398e6"),
    "config.yaml": (91, "4ad8704ca5bf410fb2f471978fe9537c98ca4aa0"),
    "dac_activations.py": (2189, "234a4223d1fc7340f0dc450b7c7e286555c5065d"),
    "dac_alias_free_act.py": (835, "d39ca2802eec1bd98e31cb2065c088ac6b57c2b0"),
    "dac_alias_free_filter.py": (3300, "ad025952f5ada1c57be051f8e6dc999267b58d36"),
    "dac_alias_free_resample.py": (1740, "af4b2b44891ac10d5f4a544a73a0d1a5d3342637"),
    "dac_attn_proj.py": (3317, "d3b9b1fcba4e8e2ab4ce323577a1f7321a9f7ab1"),
    "dac_audio_vae.py": (7266, "b8b8c8b3ce0f2144b46663ea560bd1904b654925"),
    "dac_bigvgan.py": (7102, "00d639800dbe91e91f1cef39f2642848622e47ff"),
    "dac_utils.py": (362, "b1d30c34fa506c62c338a9bb7e10816e3bbc32cb"),
    "metadata.json": (440, "db6aa0b9d2022da4b04f1f80fa2a5260231c5c83"),
    "minimax_h3_audio_vae.py": (3532, "b03f1e5027888da226701e20c097053068e3e310"),
})
_MODEL = "model.safetensors"
MODEL_BYTES = 605_429_308
MODEL_SHA = "37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2"
# AB03 projection probe pins; header size and hash exclude the 8-byte prefix.
HEADER_BYTES = 122_960
HEADER_SHA = "c1a7c0a5c9f1905ba1f1659df4180f94ccf8ba614a07f526edb31bef2b37f3e2"
_CHUNK_BYTES = 1 << 20
_SAMPLE_RATE = 32_000
_AUTO_MODEL = "minimax_h3_audio_vae.MiniMaxH3AudioVAE"
_CONFIG_PATHS = MappingProxyType({
    "source_config_path": "config.yaml",
    "source_metadata_path": "metadata.json",
    "source_safetensors_path": _MODEL,
})
_DECODER_FAMILIES = (
    "decoder.conv_pre", "decoder.ups", "decoder.resblocks",
    "decoder.activation_post", "decoder.conv_post",
)


@contextmanager
def _directory(path: Path):
    # Anchor all opens to directory FDs: resolving a path then opening by name
    # would let a swapped parent symlink redirect the second operation.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _fingerprint(st: os.stat_result) -> tuple[int, ...]:
    # Ignore atime: verification itself can advance it.
    return (st.st_dev, st.st_ino, st.st_mode, st.st_uid, st.st_gid, st.st_nlink,
            st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _owner_controlled(st: os.stat_result) -> bool:
    return st.st_uid == os.geteuid() and not (st.st_mode & 0o022)


def _snapshot(dir_fd: int, sizes: dict[str, int]) -> dict[str, tuple[int, ...]]:
    remaining = set(sizes)
    with os.scandir(dir_fd) as entries:
        for entry in entries:
            if entry.name not in remaining:
                raise ValueError("audio_dir must contain exactly the pinned 13 basenames")
            remaining.remove(entry.name)
    if remaining:
        raise ValueError("audio_dir must contain exactly the pinned 13 basenames")

    stamps = {}
    inodes = set()
    for name, size in sizes.items():
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        if not stat.S_ISREG(st.st_mode) or not _owner_controlled(st):
            raise ValueError(f"{name}: expected an owner-controlled regular file")
        # The Ref2VA stage hard-links these same files outside this directory.
        # Require a distinct inode per pinned basename, not a single global link.
        inode = st.st_dev, st.st_ino
        if inode in inodes:
            raise ValueError(f"{name}: duplicate file identity")
        inodes.add(inode)
        if st.st_size != size:
            raise ValueError(f"{name}: byte length mismatch")
        stamps[name] = _fingerprint(st)
    return stamps


@contextmanager
def _asset(dir_fd: int, name: str, stamp: tuple[int, ...]):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    fd = os.open(name, flags, dir_fd=dir_fd)
    try:
        if _fingerprint(os.fstat(fd)) != stamp:
            raise ValueError(f"{name}: identity changed before reading")
        yield fd
        if _fingerprint(os.fstat(fd)) != stamp or _fingerprint(
            os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        ) != stamp:
            raise ValueError(f"{name}: identity changed while reading")
    finally:
        os.close(fd)


def _read_exact(fd: int, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        part = os.read(fd, size - len(data))
        if not part:
            raise ValueError("short read from pinned audio asset")
        data.extend(part)
    return bytes(data)


def _read_checkpoint(fd: int) -> tuple[bytes, str, str]:
    prefix = _read_exact(fd, 8)
    if struct.unpack("<Q", prefix)[0] != HEADER_BYTES:
        raise ValueError("model.safetensors: header length mismatch")
    header = _read_exact(fd, HEADER_BYTES)
    header_sha = hashlib.sha256(header).hexdigest()
    if header_sha != HEADER_SHA:
        raise ValueError("model.safetensors: header SHA256 mismatch")

    full = hashlib.sha256(prefix)
    full.update(header)
    remaining = MODEL_BYTES - len(prefix) - len(header)
    while remaining:
        chunk = os.read(fd, min(remaining, _CHUNK_BYTES))
        if not chunk:
            raise ValueError("model.safetensors: short payload read")
        full.update(chunk)
        remaining -= len(chunk)
    digest = full.hexdigest()
    if os.read(fd, 1) or digest != MODEL_SHA:
        raise ValueError("model.safetensors: full SHA256 mismatch")
    return header, header_sha, digest


def _config_summary(doc: dict, normalization_channels: int) -> dict:
    if type(doc.get("output_channel")) is not int or doc["output_channel"] != 2:
        raise ValueError("audio config has unexpected output_channel")
    if doc.get("auto_map") != {"AutoModel": _AUTO_MODEL}:
        raise ValueError("audio config must map only the exact local AutoModel")
    for key, basename in _CONFIG_PATHS.items():
        if doc.get(key) != basename:
            raise ValueError(f"audio config requires a pinned local basename for {key}")
    return {
        "sample_rate": doc["sample_rate"], "latent_channels": doc["latent_channels"],
        "output_channel": doc["output_channel"], "auto_map": {"AutoModel": _AUTO_MODEL},
        **_CONFIG_PATHS, "normalization_channels": normalization_channels,
    }


def _metadata_summary(doc: dict) -> dict:
    # Only validate the kwargs read by the pinned from_pretrained source. YAML
    # is pinned by bytes; it is not a second handwritten config parser here.
    metadata = doc.get("metadata")
    kwargs = metadata.get("kwargs") if type(metadata) is dict else None
    if type(kwargs) is not dict:
        raise ValueError("audio metadata requires a metadata.kwargs object")
    if type(kwargs.get("sample_rate")) is not int or kwargs["sample_rate"] != _SAMPLE_RATE:
        raise ValueError("audio metadata requires integer sample_rate=32000")
    if kwargs.get("decoder_type") != "bigvgan" or type(kwargs.get("attn_proj")) is not bool:
        raise ValueError("audio metadata requires bigvgan and a boolean attn_proj")
    summary = {k: kwargs[k] for k in ("sample_rate", "decoder_type", "attn_proj")}
    for name in ("encoder_rates", "decoder_rates"):
        rates = kwargs.get(name)
        if type(rates) is not list or not rates or any(type(i) is not int or i <= 0 for i in rates):
            raise ValueError(f"audio metadata {name} must be a nonempty array of positive integers")
        summary[f"{name}_count"] = len(rates)
    return summary


def _header_summary(table: dict, projection_names, header_sha: str) -> dict:
    # Fixed reporting vocabulary, without dumping the key list, offsets or
    # __metadata__. Counts are observations, not guessed topology/dtype pins.
    counts = dict.fromkeys((*_DECODER_FAMILIES, "other_decoder", "other"), 0)
    for name in table:
        if name == "__metadata__" or name in projection_names:
            continue
        family = next((p for p in _DECODER_FAMILIES if name.startswith(p + ".")), None)
        counts[family or ("other_decoder" if name.startswith("decoder.") else "other")] += 1
    return {
        "bytes": HEADER_BYTES, "sha256": header_sha,
        "tensor_count": len(projection_names) + sum(counts.values()),
        "projection": {k: {"dtype": table[k]["dtype"], "shape": table[k]["shape"]}
                       for k in projection_names},
        "family_counts": counts,
    }


def verify_audio_assets(audio_dir: Path) -> dict:
    """Return a JSON-safe summary of the exact FL2VA audio bundle or raise ValueError.

    Requires a canonical absolute POSIX directory owned by the effective user,
    with no group/other write access or symlink ancestors. Rejects extra or
    missing entries, symlinks, duplicate inodes within the bundle, and identity
    changes during reads. External hard links are allowed if stable. Only the
    checkpoint header is parsed; payload is streamed into SHA256 and no weights
    or source/config/metadata text is returned.
    """
    if (os.name != "posix" or not isinstance(audio_dir, Path)
            or audio_dir.anchor != "/" or ".." in audio_dir.parts):
        raise ValueError("audio_dir must be a canonical absolute POSIX Path")

    # Share the existing pure byte/JSON checks, not the AB03 probe runner.
    if __package__:
        from . import larry_audio_probe_contract as contract
    else:
        import larry_audio_probe_contract as contract

    sizes = {name: size for name, (size, _) in _SMALL_BLOBS.items()} | {_MODEL: MODEL_BYTES}
    files = {}
    docs = {}
    try:
        with _directory(audio_dir) as dir_fd:
            st = os.fstat(dir_fd)
            if not _owner_controlled(st):
                raise ValueError("audio_dir must be controlled by the effective user")
            dir_stamp = _fingerprint(st)
            before = _snapshot(dir_fd, sizes)
            for name, (size, pin) in _SMALL_BLOBS.items():
                with _asset(dir_fd, name, before[name]) as fd:
                    raw = _read_exact(fd, size)
                    if os.read(fd, 1):
                        raise ValueError(f"{name}: byte length changed while reading")
                blob = hashlib.sha1(f"blob {size}\0".encode("ascii") + raw).hexdigest()
                if blob != pin:
                    raise ValueError(f"{name}: Git blob SHA1 mismatch")
                files[name] = {"bytes": size, "algorithm": "git_blob_sha1", "digest": blob,
                               "sha256": hashlib.sha256(raw).hexdigest()}
                if name in ("config.json", "metadata.json"):
                    docs[name] = raw

            means, _ = contract.audio_config(docs["config.json"])
            config = _config_summary(json.loads(docs["config.json"]), len(means))
            metadata = _metadata_summary(contract._json_object(docs["metadata.json"], label="audio metadata"))
            with _asset(dir_fd, _MODEL, before[_MODEL]) as fd:
                raw_header, header_sha, model_sha = _read_checkpoint(fd)
            files[_MODEL] = {"bytes": MODEL_BYTES, "algorithm": "sha256", "digest": model_sha,
                             "sha256": model_sha}
            projection = contract.projection_offsets(raw_header, MODEL_BYTES - 8 - HEADER_BYTES)
            header = _header_summary(json.loads(raw_header), projection, header_sha)

            if _snapshot(dir_fd, sizes) != before or _fingerprint(os.fstat(dir_fd)) != dir_stamp:
                raise ValueError("audio assets changed during verification")
            with _directory(audio_dir) as current_fd:
                if _fingerprint(os.fstat(current_fd)) != dir_stamp:
                    raise ValueError("audio_dir identity changed during verification")
    except OSError:
        raise ValueError("audio asset path is not a stable canonical local path") from None

    return {"repo_id": REPO_ID, "revision": REVISION, "files": files,
            "config": config, "metadata": metadata, "header": header}
