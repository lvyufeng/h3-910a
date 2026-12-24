"""C140 private copy of the frozen C136/C137/C138 decode_av.py (source SHA-256
347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053).

Relative to decode_av.py this copy appends `.eval()` to the two wrapper
constructions in _decode_video and _decode_audio (the wrapper's __init__ calls
self.remote.eval() but leaves the outer nn.Module training flag True, so
decode_av.py's own _fp32_modules precondition refused both wrappers before any
decode), and routes only the audio decoder's original Conv1d/ConvTranspose1d
dispatch through audio_fp32_route_c140.  C139's real generation inherited
ACL_PRECISION_MODE=must_keep_origin_dtype from conditioning; under that exact
FP32 mode the native dec_in_proj Conv1d is lowered to a Conv2D with ACL_FLOAT
operands and has no AIcoreEngine kernel on the selected 910A/CANN stack
(EZ3002).  The routing keeps FP32 math and replaces only that unsupported
dispatch with the audited C111/C115 exact FP32 limb/cube-tree implementation.
No weight, topology, weight-norm, Snake, padding, clamp, tolerance, MP4, pin or
container behaviour is changed; allow_fp32_to_fp16 is not enabled.
Private single-card FL2VA terminal decode, not a sampler or production route.

Consume only normalized FP32 *terminal target* rows (not DiT velocities, not
packed anchors/pad). No model data is downloaded, no video/audio fallback is
selected, and no payload other than the verified final MP4 is written. Caller
owns the named lease, exclusive fresh worker, runtime and outer wall watchdog.
All Torch/PyAV/vendor imports are deferred; importing this file has no effects.

Sources: round122 packed_tokens.py and original R124 VAE wrapper + R126 support;
MiniMax-H3 FL2VA component tree at 42ed227ee7df40d41602854ae760620d6eb651fe.
The C49 staged b890... wrapper narrows decoder parameter storage and is NOT
admitted (its encoder-only source proof never ran that branch). C19 used a
single direct tiled decode, without the native temporal plan or real-key mask;
its 128 frames, 8197-row attention and timings are not this path.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import os
import re
import socket
import stat
import sys
import tempfile
import threading
import time
import warnings
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

if __package__:
    from . import audio_fp32_route_c140 as audio_route
else:
    import audio_fp32_route_c140 as audio_route

W, H, FRAMES, FPS = 800, 448, 107, 24
RATE, CHANNELS, AUDIO_HOP = 32000, 2, 800
VIDEO_ROWS, AUDIO_ROWS = (11200, 96), (356, 32)
VIDEO_LATENT, AUDIO_LATENT = (1, 24, 32, 28, 50), (2, 32, 178)
SAMPLES = AUDIO_LATENT[-1] * AUDIO_HOP  # measured by the future decoder, not resampled to 142667
AUDIO_PACKET = 1024
FA_ROWS, FA_ALLOC, FA_HEADS, FA_DIM = 1797, 1920, 32, 64
FA_CALLS = 6 * 8 * 36  # six 7-token temporal inputs, 8 spatial tiles, 36 decoder blocks
MAX_MP4_BYTES = 32 << 20
OUTPUT = 'clip.mp4'
BASE_REV = '42ed227ee7df40d41602854ae760620d6eb651fe'
MODEL = Path('/home/h3-variants-437-fl2va-source/FL2VA')
DIT_SHA = 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
ROLE_MANIFEST_SHA = '12056b003d5c8960faa869ba6f7cacecaa3ff02e3f68b3bc12b51c43b6f5a221'
WRAPPER_SHA = '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827'
C49_ENCODE_ONLY_SHA = 'b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9'
WEIGHTS = {
    'video_vae/source/model.safetensors': (10415548320, '5f0c2e161d895a9fee7645ca32d4a7e3a22b90cacfcbeba62ec999cdbbefe0d3'),
    'audio_vae/model.safetensors': (605429308, '37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2'),
}
OMNI_PACKAGE = 'vllm_omni.diffusion.models.minimax_h3'
WRAPPER_SUPPORT = {
    OMNI_PACKAGE + '.ops.vae': 'fca400f152118cbd890ac5a8d4c2fbc8db1fcc8840bb6b004f1ead48ecd1db44',
    OMNI_PACKAGE + '.ops.vae.dispatch': '7c7df96a99d6e3bb63fdfe902c142bd78c9dbcb614d4b9b05601ce296a535f83',
    OMNI_PACKAGE + '.vae_temporal': 'dcb7efe06564277da83450f106848179dd7a3ce07ba1644282cd7f8f3bbca518',
    'vllm_omni.diffusion.offloader.module_residency': 'a14078b882321b1bac6299a80a8eec2b2511c766b8b84bc0f1a994ceb2f134e4',
}
FA_SHA = '937671efa50e20ce57c94477946d89e69b6c5e82d905ba41e5d5a203508853f1'
BRIDGE = Path('/home/h3-variants-437-copied-runtime/fa/libfa910a.so')
BRIDGE_SHA = 'bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043'
CANN_ENV = Path('/usr/local/Ascend/cann-9.2.0/set_env.sh')
CANN_SHA = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3b12'
HEX = re.compile('[0-9a-f]{64}')


class DecodeRefused(ValueError):
    pass


def _need(ok, reason):
    if not ok:
        raise DecodeRefused(reason)


def _permit(authorize):
    _need(callable(authorize) and authorize() is True, 'fresh named single-card lease required')


def _is_sha(s):
    return isinstance(s, str) and HEX.fullmatch(s) is not None and len(set(s)) != 1


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _stamp(s):
    return s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _json(raw):
    def pairs(items):
        out = {}
        for k, v in items:
            _need(k not in out, 'duplicate JSON field')
            out[k] = v
        return out
    return json.loads(raw, object_pairs_hook=pairs)


def _canonical(path, *, directory=False):
    p = Path(path)
    _need(p.is_absolute() and p == p.resolve(strict=True)
          and (p.is_dir() if directory else p.is_file()), 'noncanonical local path')
    return p


def _private_root(path):
    root = _canonical(path, directory=True)
    s = root.stat()
    _need(s.st_uid == os.geteuid() and not s.st_mode & 0o077, 'output root must be owner-private')
    return root


def _digest_file(path, *, maximum, exact=None, git_blob=False, keep=False, authorize=None):
    p = _canonical(path)
    fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, 'rb') as f:
        s = os.fstat(f.fileno())
        _need(stat.S_ISREG(s.st_mode) and 0 < s.st_size <= maximum
              and (exact is None or s.st_size == exact), 'unexpected file extent: ' + p.name)
        h = hashlib.sha1() if git_blob else hashlib.sha256()
        if git_blob:
            h.update(f'blob {s.st_size}\0'.encode('ascii'))
        left = s.st_size
        raw = bytearray() if keep else None
        while left:
            if authorize is not None and (s.st_size - left) % (256 << 20) == 0:
                _permit(authorize)
            b = f.read(min(left, 8 << 20))
            _need(bool(b), 'truncated local file: ' + p.name)
            h.update(b)
            if keep:
                raw.extend(b)
            left -= len(b)
        stamp = _stamp(s)
        _need(stamp == _stamp(os.fstat(f.fileno())) == _stamp(p.stat()), 'local file changed: ' + p.name)
        return h.hexdigest(), stamp, bytes(raw) if keep else None


def _small(path, limit, pin):
    h, _, b = _digest_file(path, maximum=limit, keep=True)
    _need(h == pin, 'unexpected source SHA: ' + Path(path).name)
    return b


def _role_objects(path):
    doc = _json(_small(path, 1 << 20, ROLE_MANIFEST_SHA))
    _need(doc.get('schema') == 1 and doc.get('revisions', {}).get('verified_original') == ['MiniMaxAI/MiniMax-H3', BASE_REV],
          'not the independent original FL2VA object receipt')
    roles = {k: v for k, v in doc['objects'].items() if k.split('/', 1)[0] in ('video_vae', 'audio_vae')}
    _need(Counter(k.split('/', 1)[0] for k in roles) == {'video_vae': 18, 'audio_vae': 13}, 'wrong exact component census')
    for k, (n, h) in WEIGHTS.items():
        _need(roles[k] == dict(bytes=n, algorithm='sha256', digest=h), 'model SHA identity: ' + k)
    return roles


def _check_role_names(root, roles):
    expected = {}
    for name in roles:
        bits = name.split('/')
        _need(len(bits) >= 2 and all(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*', part) for part in bits), 'bad role path')
        for i in range(1, len(bits)):
            expected.setdefault(root.joinpath(*bits[:i]), set()).add(bits[i])
    for path, names in expected.items():
        _canonical(path, directory=True)
        actual = set()
        for child in path.iterdir():
            # Remote Python from these directories is imported later. Extra
            # source, pycache or symlink is not a member of the pinned release.
            _need(child.name in names and not child.is_symlink(), 'unexpected VAE tree entry: ' + child.name)
            actual.add(child.name)
        _need(actual == names, 'missing VAE component files: ' + path.name)


def _verify_components(root, role_manifest, authorize):
    root = _canonical(root, directory=True)
    roles = _role_objects(role_manifest)
    _check_role_names(root, roles)
    stamps = {}
    for name, row in sorted(roles.items()):
        _permit(authorize)
        n, alg, expected = row['bytes'], row['algorithm'], row['digest']
        _need(alg in ('git_blob_sha1', 'sha256') and (name in WEIGHTS or 0 < n <= 1 << 20), 'unbounded component identity')
        digest, stamp, _ = _digest_file(root / name, maximum=n, exact=n, git_blob=alg == 'git_blob_sha1', authorize=authorize)
        _need(digest == expected, 'changed VAE component: ' + name)
        stamps[root / name] = stamp
    _verify_stamps(stamps)
    return roles, stamps


def _verify_stamps(stamps):
    for p, s in stamps.items():
        _need(_stamp(_canonical(p).stat()) == s, 'verified component changed: ' + p.name)


def _unpack_terminal_rows(torch, video_rows, audio_rows, *, device, bound=None):
    for value, shape in ((video_rows, VIDEO_ROWS), (audio_rows, AUDIO_ROWS)):
        _need(isinstance(value, torch.Tensor) and tuple(value.shape) == shape
              and value.device == device and value.dtype == torch.float32 and value.is_contiguous()
              and not value.requires_grad, 'expected contiguous FP32 terminal target rows on one device')
        _need(bool(torch.isfinite(value).all()), 'nonfinite terminal target rows')
    if bound is not None:
        _verify_row_digests(video_rows, audio_rows, bound)
    # Upstream packed_tokens: row=(t, patch_y, patch_x); col=(c,dy,dx).
    video = (video_rows.reshape(1, 32, 14, 25, 24, 2, 2).permute(0, 4, 1, 2, 5, 3, 6)
             .reshape(VIDEO_LATENT).contiguous())
    # Audio rows are left-all-time, then right-all-time (NOT L/R alternating).
    audio = audio_rows.reshape(2, 178, 32).transpose(1, 2).contiguous()
    return video, audio


def _bind_sampler_receipt(receipt, request_sha256):
    # Exact interface from lane_sampler.run_sampler. A two-step diagnostic
    # prefix has identical shapes and MUST NOT be advertised as terminal AV.
    _need(type(receipt) is dict and receipt.get('request_sha256') == request_sha256
          and receipt.get('phase') == 'complete_latents' and receipt.get('mode') in ('diagnostic_full', 'matched_full')
          and receipt.get('terminal_denoise') is True and receipt.get('completed') is True,
          'need request-bound terminal sampler receipt, not a diagnostic prefix')
    for name in ('nfe', 'updates', 'attempted_steps', 'schedule_intervals', 'planned_evaluations', 'requested_steps'):
        _need(type(receipt.get(name)) is int and receipt[name] == 50, 'expected 50 complete sampler evaluations')
    _need(all(type(receipt.get(name)) is float and receipt[name] == 0.
              for name in ('next_sigma_video', 'next_sigma_audio')), 'both modality clocks must terminate at sigma zero')
    steps = receipt.get('steps')
    _need(type(steps) is list and len(steps) == 50 and all(type(r) is dict and (r.get('index'), r.get('block_calls'),
          r.get('fa_calls')) == (i, 50, 50) for i, r in enumerate(steps)) and _is_sha(receipt.get('tables_sha256')),
          'incomplete sampler audit chain')
    result = {}
    for modality in ('video', 'audio'):
        h = receipt.get('final_' + modality + '_rows_sha256')
        _need(_is_sha(h) and h == steps[-1].get(modality + '_target_sha256'), 'terminal row digest drift')
        result[modality] = h
    return result


def _verify_row_digests(video_rows, audio_rows, bound):
    # Same byte order and bounds as lane_sampler._sha. This is transient local
    # D2H only for independent identity binding, not decode, storage, or export.
    for modality, rows in (('video', video_rows), ('audio', audio_rows)):
        tmp = rows.detach().cpu()
        _need(_sha(tmp.numpy()) == bound[modality], 'supplied ' + modality + ' rows are not the audited terminal state')


def _target(path, authorize):
    _permit(authorize)
    _need((os.uname().sysname, os.uname().machine, socket.gethostname(), sys.byteorder)
          == ('Linux', 'aarch64', 'ascend58', 'little'), 'not admitted 910A physical card 0 host')
    root = _private_root(path)
    _need(Path.cwd() == root and Path(__file__).resolve().parent == root and sys.dont_write_bytecode,
          'run only from the admitted private worker, without pycache')
    env = {'ASCEND_RT_VISIBLE_DEVICES': '0', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'TORCH_COMPILE_DISABLE': '1', 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0'}
    _need(all(os.environ.get(k) == v for k, v in env.items()) and not any(os.environ.get(k) for k in
          ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'ASCEND_CUSTOM_OPP_PATH', 'ASCEND_VISIBLE_DEVICES', 'LD_PRELOAD')),
          'wrong worker/device/offline environment')
    for key in ('HF_HOME', 'TMPDIR', 'ASCEND_CACHE_PATH', 'ASCEND_WORK_PATH'):
        p = _private_root(os.environ.get(key, ''))
        _need(p.is_relative_to(root), 'cache escapes private worker: ' + key)
    for key in ('HF_MODULES_CACHE', 'HF_HUB_CACHE', 'TRANSFORMERS_CACHE'):
        if os.environ.get(key):
            _need(_private_root(os.environ[key]).is_relative_to(root), 'cache escapes private worker: ' + key)
    _need(not any(k.startswith('MINIMAX_H3_VAE_DECODER_') or k == 'VLLM_OMNI_VAE_LEGACY_TEMPORAL'
                  for k in os.environ), 'ambient VAE precision/temporal override')
    _small(CANN_ENV.resolve(strict=True), 128 << 10, CANN_SHA)
    return root


def _runtime(torch, torch_npu):
    _need((str(torch.__version__), str(torch_npu.__version__)) == ('2.10.0+cpu', '2.10.0.post7')
          and torch.npu.device_count() == 1 and torch.npu.current_device() == 0
          and torch.npu.get_device_name(0) == 'Ascend910A' and not torch.distributed.is_initialized()
          and not torch.is_autocast_enabled('npu') and not torch.is_autocast_enabled('cpu')
          and torch.npu.is_jit_compile_false() and not torch.npu.matmul.allow_hf32 and not torch.npu.conv.allow_hf32,
          'requires staged exact 910A runtime, JIT and HF32 off, no ambient autocast or TP')
    # Do not set/reset ACL options here. Report effective getter if supported;
    # inability to observe it is not true convolution/linear precision evidence.
    try:
        mode = torch.npu.get_option('ACL_PRECISION_MODE')
    except (AttributeError, RuntimeError, TypeError, ValueError):
        mode = None
    if isinstance(mode, bytes):
        mode = mode.decode('ascii', errors='replace')
    return str(mode)[:128] if mode is not None else None


def _module_bytes(module):
    p = Path(inspect.getfile(module)).resolve(strict=True)
    h, s, b = _digest_file(p, maximum=1 << 20, keep=True)
    return p, h, s, b


def _private_wrapper(root):
    p = root / 'vae_decode_r124.py'
    digest, _, raw = _digest_file(p, maximum=1 << 20, keep=True)
    _need(digest != C49_ENCODE_ONLY_SHA, 'C49 encode-only source is not approved for decoder parameter storage')
    _need(digest == WRAPPER_SHA, 'decoder requires the original pinned R124 VAE wrapper')
    for name, pin in WRAPPER_SUPPORT.items():
        support = importlib.import_module(name)
        _need(_module_bytes(support)[1] == pin, 'native VAE support source changed: ' + name)
    # Exact source bytes, separate module globals; do not overwrite installed
    # vllm_omni...vae or apply the C49 decoder-only patch. Relative imports keep
    # their original names. This does not run a build or import another model.
    import types
    wrapper = types.ModuleType(OMNI_PACKAGE + '._convrot_native_decode')
    wrapper.__package__, wrapper.__file__ = OMNI_PACKAGE, str(p)
    exec(compile(raw, str(p), 'exec', dont_inherit=True), wrapper.__dict__)
    return wrapper


def _loaded_bundle(model, component, roles, root):
    # Transformers copies already verified local modeling modules into its
    # private cache. Check the *loaded* module package as well as the originals.
    entry = sys.modules[type(model.remote).__module__]
    package = entry.__package__
    _need(package and Path(entry.__file__).resolve().is_relative_to(root), 'non-private VAE dynamic module')
    loaded = {}
    for name, row in roles.items():
        parts = name.split('/')
        if parts[0] != component or len(parts) != 2 or not name.endswith('.py'):
            continue
        module = importlib.import_module(package + '.' + Path(name).stem)
        p, _, _, raw = _module_bytes(module)
        digest = hashlib.sha1(f'blob {len(raw)}\0'.encode('ascii') + raw).hexdigest()
        _need(p.is_relative_to(root) and row == dict(bytes=len(raw), algorithm='git_blob_sha1', digest=digest),
              'loaded VAE source differs from release: ' + p.name)
        loaded[p.stem] = module
    return loaded


def _fp32_modules(torch, model, device):
    params = tuple(model.parameters())
    _need(params and all(p.device == device and p.dtype == torch.float32 for p in params)
          and all(b.device == device and (not b.is_floating_point() or b.dtype == torch.float32) for b in model.buffers())
          and not model.training, 'decoder remains original FP32 storage on the selected device')
    return sum(p.nbytes for p in params)


@contextmanager
def _prebuilt_fa(root, pins):
    _need(type(pins) is dict and set(pins) == {'object_sha256', 'metadata_sha256'}
          and all(_is_sha(v) for v in pins.values()), 'need independently audited masked FA object and metadata SHAs')
    path = root / 'fa910a.py'
    _small(path, 128 << 10, FA_SHA)
    _small(BRIDGE, 4 << 20, BRIDGE_SHA)
    fa = importlib.import_module('fa910a')
    _need(_module_bytes(fa)[:2] == (path, FA_SHA) and fa.flash_attention_910a.__globals__ is fa.__dict__
          and fa._LIB_PATH == str(BRIDGE) and fa._KERNEL_DIR == str(root / 'fa_cache'),
          'require admitted existing FA driver with private prebuilt cache')
    core = fa._runtime_core_budget()
    _need(type(core) is int and 1 <= core <= 32, 'unverified native FA scheduling core count')
    br, bc = fa.pick_tile(FA_ALLOC, 128), fa.pick_tile(FA_ALLOC, 304)
    key = fa._kernel_cache_key(1, FA_HEADS, FA_ALLOC, FA_DIM, br, bc, core, FA_ROWS)
    obj = root / 'fa_cache' / key / (key + '.o')
    fdig, fstamp, _ = _digest_file(obj, maximum=32 << 20)
    meta_file = obj.with_suffix('.json')
    mdig, mstamp, raw = _digest_file(meta_file, maximum=128 << 10, keep=True)
    _need((fdig, mdig) == (pins['object_sha256'], pins['metadata_sha256']), 'unproved prebuilt VAE FA object/metadata')
    meta = _json(raw)
    bd = meta.get('blockDim')
    _need(type(bd) is int and 1 <= bd <= core and meta.get('fa910a_key_seq_limit') == FA_ROWS
          and meta.get('fa910a_kernel_version') == 3, 'FA artifact does not exclude every padding key')
    # The stock driver trusts _CACHE and otherwise may build. Use only the verified
    # private pair, never build on a cache miss; restore any previous handles.
    cache = fa._CACHE.copy()
    build = fa._build
    ck = (1, FA_HEADS, FA_ALLOC, FA_DIM, core, FA_ROWS)
    fa._CACHE.pop(('hdl', str(obj)), None)
    fa._CACHE[ck] = (str(obj), key + '__kernel0', bd)
    def no_build(*args, **kwargs):
        raise DecodeRefused('native VAE requires an already audited FA kernel; no compile/fallback')
    fa._build = no_build
    try:
        yield fa.flash_attention_910a, dict(pins, sequence=FA_ROWS, allocation=FA_ALLOC, cores=core, block_dim=bd)
        _verify_stamps({obj: fstamp, meta_file: mstamp})
    finally:
        fa._build = build
        fa._CACHE.clear()
        fa._CACHE.update(cache)


def _fa_adapter(torch, launch, device, authorize, hits, current_stream):
    # Preserve attention's source ABI and precision. Expanded rows are physical
    # alignment only: the accepted kernel masks 123 keys *inside* softmax.
    buffers = None
    stream = None
    def full(query, key, value, causal=False, mask_mod=None, block_sparse=None, aux_tensors=None):
        nonlocal buffers, stream
        _need(causal is False and mask_mod is None and block_sparse is None and aux_tensors is None,
              'original decoder invoked unsupported masked/SP attention')
        _need(hits[0] < FA_CALLS and all(x.shape == (1, FA_ROWS, FA_HEADS, FA_DIM)
               and x.device == device and x.dtype == torch.float16 for x in (query, key, value)),
              'unsupported native VAE attention geometry/dtype')
        if hits[0] % 36 == 0:
            _permit(authorize)
        active = current_stream()
        _need(type(active) is int and active > 0, 'missing current NPU decode stream')
        if buffers is None:
            stream = active
            buffers = tuple(torch.zeros((1, FA_HEADS, FA_ALLOC, FA_DIM), device=device, dtype=torch.float16) for _ in range(3))
        _need(stream == active, 'NPU stream changed during scratch-buffer reuse')
        for pad, src in zip(buffers, (query, key, value), strict=True):
            pad[:, :, :FA_ROWS].copy_(src.transpose(1, 2))
        out = launch(*buffers, n_pad=FA_ALLOC - FA_ROWS, stream=active)
        _need(out.shape == buffers[0].shape and out.device == device and out.dtype == torch.float16, 'wrong TBE FA output')
        hits[0] += 1
        return out[:, :, :FA_ROWS].transpose(1, 2).contiguous()
    return full


@contextmanager
def _video_fa(model, modules, call):
    attention, flash = modules['attention'], modules['flash']
    original = flash.flash_attn
    blocks = model.model.decoder.transformer_blocks
    _need(len(blocks) == 36 and all(type(b.attn) is attention.Attention and not b.attn.spatial_parallel for b in blocks)
          and attention.flash_attn is original and model.parallel_size == 1
          and not model.model.decoder.t_causal and not model.model.stack_tiling
          and not getattr(model.model.decoder, '_omni_h3_vae_optimizations_installed', False),
          'not the unmodified 36-block single-card video decoder')
    attention.flash_attn = flash.flash_attn = call
    try:
        yield
    finally:
        attention.flash_attn = flash.flash_attn = original


def _decode_video(torch, wrapper, latent, roles, root, launch, authorize):
    dev = latent.device
    model = wrapper.MiniMaxH3VideoVAE(str(MODEL / 'video_vae'), device=dev, load_device=torch.device('cpu'),
                                       encode_only=False, decode_only=True, trust_remote_code=True).eval()
    params = _fp32_modules(torch, model, torch.device('cpu'))
    mods = _loaded_bundle(model, 'video_vae', roles, root)
    cfg = model.config_dict
    inner = model.model
    _need(model.decode_only and not hasattr(inner, 'encoder') and cfg['latent_channels'] == 24 and inner.decoder_tiling
          and (inner.clip_length, inner.token_drop, inner.token_overlap, inner.frame_pre_padding,
               inner.decoder_tile_size, inner.decoder_tile_overlap_min) == (17, 3, 2, 3, 256, 64),
          'expected native temporal and spatial decode plan')
    state = mods['parallel'].get_parallel_state()
    _need(state.get('sp_size') == state.get('tp_size') == 1 and state.get('sp_enabled') is False,
          'VAE parallel collectives forbidden')
    hits = [0]
    try:
        _permit(authorize)
        model.decoder_component.load_to_device()
        torch.npu.synchronize()
        _fp32_modules(torch, model, dev)
        start = time.monotonic_ns()
        current_stream = lambda: int(torch.npu.current_stream().npu_stream)
        with _video_fa(model, mods, _fa_adapter(torch, launch, dev, authorize, hits, current_stream)):
            # The original wrapper unnormalizes exactly once (FP32 mean/std
            # as in source). Only native video decode uses Half autocast.
            with torch.autocast('npu', dtype=torch.float16):
                pixels = model.decode_latent(latent)
            torch.npu.synchronize()
        end = time.monotonic_ns()
        _need(hits[0] == FA_CALLS, 'native video attention count differs from temporal tile plan')
        _fp32_modules(torch, model, dev)
        _need(pixels.device == dev and tuple(pixels.shape) == (1, 3, FRAMES, H, W)
              and pixels.dtype in (torch.uint8, torch.float32), 'native video frame/extent mismatch (never crop a 128-frame bypass)')
        if pixels.dtype == torch.float32:
            _need(bool(torch.isfinite(pixels).all()) and float(pixels.min()) >= 0 and float(pixels.max()) <= 1,
                  'expected native reverted unit RGB pixels')
            pixels = pixels.mul(255.0).round_().to(torch.uint8)
        pixels = pixels[0].permute(1, 2, 3, 0).contiguous().cpu()
        return pixels.numpy(), dict(start_ns=start, end_ns=end, parameter_bytes=params, actual_fa_calls=hits[0])
    finally:
        model.decoder_component.offload_to_cpu()
        torch.npu.synchronize()


def _decode_audio(torch, wrapper, latent, roles, root, authorize):
    dev = latent.device
    model = wrapper.MiniMaxH3AudioVAE(str(MODEL / 'audio_vae'), device=dev, load_device=torch.device('cpu'),
                                       encode_only=False, decode_only=True, trust_remote_code=True).eval()
    params = _fp32_modules(torch, model, torch.device('cpu'))
    _loaded_bundle(model, 'audio_vae', roles, root)
    _need(model.decode_only and not hasattr(model.model, 'encoder') and model.sample_rate == RATE
          and model.config_dict['latent_channels'] == 32 and not model.model.decoder.use_tanh_at_final
          and math.prod(model.model.decoder.h.upsample_rates) == AUDIO_HOP,
          'unexpected original DAC/BigVGAN audio clock')
    try:
        _permit(authorize)
        model.load_to_device()
        torch.npu.synchronize()
        _fp32_modules(torch, model, dev)
        _need(not torch.is_autocast_enabled('npu'), 'audio decoder must run with autocast off')
        start = time.monotonic_ns()
        route_begin = time.monotonic()
        with audio_route.exact_audio_routing(torch, model, dev, authorize, tag='native_audio') as routing_row:
            pcm = model.decode_latent(latent)
            torch.npu.synchronize()
        route_wall_s = time.monotonic() - route_begin
        end = time.monotonic_ns()
        routing = audio_route.summarize(routing_row, route_wall_s)
        _fp32_modules(torch, model, dev)
        _need(pcm.device == dev and pcm.dtype == torch.float32 and tuple(pcm.shape) == (1, CHANNELS, SAMPLES)
              and bool(torch.isfinite(pcm).all()) and float(pcm.min()) >= -1 and float(pcm.max()) <= 1,
              'wrong native stereo waveform length/extent; no padding, gain or resampling')
        return pcm[0].detach().contiguous().cpu().numpy(), dict(start_ns=start, end_ns=end, parameter_bytes=params,
                                                                 audio_conv_routing=routing)
    finally:
        model.offload_to_cpu()
        torch.npu.synchronize()


class _BoundedOutput:
    """Seekable MP4 AVIO, with both a disk bound and a lease check on writes."""
    def __init__(self, file, authorize):
        self.file, self.authorize = file, authorize
    def write(self, data):
        _permit(self.authorize)
        _need(self.file.tell() + len(data) <= MAX_MP4_BYTES, 'encoded clip exceeds private byte budget')
        return self.file.write(data)
    def seek(self, offset, whence=os.SEEK_SET):
        pos = self.file.seek(offset, whence)
        _need(0 <= pos <= MAX_MP4_BYTES, 'mux seek outside private byte budget')
        return pos
    def tell(self):
        return self.file.tell()
    def writable(self):
        return True
    def seekable(self):
        return True
    def flush(self):
        return self.file.flush()


def _pcm_levels(x):
    import numpy as np
    _need(x.shape == (CHANNELS, SAMPLES) and bool(np.isfinite(x).all()), 'invalid full stereo data')
    nz = np.count_nonzero(x, axis=1).tolist()
    rms = np.sqrt(np.mean(np.square(x.astype(np.float64)), axis=1)).tolist()
    _need(all(a > 0 and b >= .001 for a, b in zip(nz, rms, strict=True)), 'silent or below -60 dBFS channel')
    _need(all(b <= 1 for b in rms), 'decoded stereo RMS above full scale')
    return dict(nonzero_samples_per_channel=nz, rms_millidbfs_per_channel=[round(20000 * math.log10(a)) for a in rms])


def _encode_mp4(av, file, frames, pcm, authorize):
    import numpy as np
    _need(frames.shape == (FRAMES, H, W, 3) and frames.dtype == np.uint8 and pcm.dtype == np.float32,
          'invalid pre-mux media; no conversion/resampling fallback')
    _pcm_levels(pcm)
    writer = _BoundedOutput(file, authorize)
    # Use an integral common movie timescale: both 24 Hz video and 32000 Hz
    # audio have exact edit-list durations (1000 Hz truncates both clocks).
    with av.open(writer, mode='w', format='mp4',
                 options={'movie_timescale': str(math.lcm(FPS, RATE))}) as out:
        video = out.add_stream('libx264', rate=FPS)
        video.width, video.height, video.pix_fmt = W, H, 'yuv420p'
        video.codec_context.thread_count = 1
        video.options = {'crf': '18', 'preset': 'medium', 'bf': '0'}
        audio = out.add_stream('aac', rate=RATE)
        audio.layout, audio.bit_rate = 'stereo', 192000
        i = j = 0
        while i < FRAMES or j < SAMPLES:
            _permit(authorize)
            if i < FRAMES and (j == SAMPLES or i * RATE <= j * FPS):
                f = av.VideoFrame.from_ndarray(frames[i], format='rgb24')
                f.pts, f.time_base = i, Fraction(1, FPS)
                for p in video.encode(f):
                    out.mux(p)
                i += 1
            else:
                end = min(j + AUDIO_PACKET, SAMPLES)
                f = av.AudioFrame.from_ndarray(np.ascontiguousarray(pcm[:, j:end]), format='fltp', layout='stereo')
                f.sample_rate, f.pts, f.time_base = RATE, j, Fraction(1, RATE)
                for p in audio.encode(f):
                    out.mux(p)
                j = end
        for stream in (video, audio):
            for p in stream.encode():
                out.mux(p)


def _clock(pts, base):
    _need(type(pts) is int and base is not None and Fraction(base) > 0, 'missing actual media clock')
    return pts * Fraction(base)


def _inspect_mp4(av, file, authorize):
    import numpy as np
    file.seek(0)
    nvideo = samples = 0
    pcm = np.empty((CHANNELS, SAMPLES), dtype=np.float32)
    visible_frames = set()
    with av.open(file, mode='r', format='mp4') as media:
        _need(len(media.streams) == 2 and len(media.streams.video) == len(media.streams.audio) == 1,
              'MP4 must contain exactly one video and one audio stream')
        v, a = media.streams.video[0], media.streams.audio[0]
        _need(v.codec_context.name == 'h264' and (v.width, v.height, v.pix_fmt) == (W, H, 'yuv420p')
              and v.average_rate == FPS and a.codec_context.name == 'aac'
              and (a.codec_context.sample_rate, a.codec_context.channels, a.codec_context.layout.name) == (RATE, CHANNELS, 'stereo'),
              'unexpected actual MP4 codec, geometry or audio channel layout')
        _need(_clock(v.start_time, v.time_base) == _clock(a.start_time, a.time_base) == 0
              and _clock(v.duration, v.time_base) == Fraction(FRAMES, FPS)
              and _clock(a.duration, a.time_base) == Fraction(SAMPLES, RATE), 'MP4 presentation clock differs from native output')
        for packet in media.demux(v, a):
            _permit(authorize)
            for frame in packet.decode():
                _need(not frame.is_corrupt, 'corrupt frame from reopened MP4')
                clock = _clock(frame.pts, frame.time_base)
                if packet.stream.index == v.index:
                    _need(nvideo < FRAMES and clock == Fraction(nvideo, FPS) and (frame.width, frame.height) == (W, H),
                          'decoded video frame count/PTS/extent mismatch')
                    # Full decode above; a cheap subsampled luma witness rejects
                    # flat black frames or a static dummy clip without a quality claim.
                    p0 = frame.planes[0]
                    _need(p0.line_size >= W, 'decoded luma stride is too short')
                    y = np.ndarray((H, W), dtype=np.uint8, buffer=p0, strides=(p0.line_size, 1))
                    _need(int(y.max()) > 16, 'blank decoded video frame')
                    visible_frames.add(_sha(y[::32, ::32].tobytes()))
                    nvideo += 1
                else:
                    _need(clock == Fraction(samples, RATE) and frame.sample_rate == RATE
                          and frame.layout.name == 'stereo' and frame.format.name == 'fltp'
                          and 0 < frame.samples <= AUDIO_PACKET and samples + frame.samples < SAMPLES + AUDIO_PACKET,
                          'decoded stereo discontinuity or unsupported AAC representation')
                    decoded = frame.to_ndarray()
                    _need(decoded.shape == (CHANNELS, frame.samples) and bool(np.isfinite(decoded).all()), 'invalid decoded AAC samples')
                    kept = min(frame.samples, max(0, SAMPLES - samples))
                    pcm[:, samples:samples + kept] = decoded[:, :kept]
                    samples += frame.samples
    _need(nvideo == FRAMES and len(visible_frames) > 1 and SAMPLES <= samples < SAMPLES + AUDIO_PACKET,
          'incomplete audio/video, or video does not advance')
    return dict(container='mp4', video_codec='h264', audio_codec='aac', width=W, height=H,
                frames=nvideo, fps_num=FPS, fps_den=1, audio_hz=RATE, channels=CHANNELS,
                audio_samples=SAMPLES, raw_decoded_aac_samples=samples, decoded_aac_padding=samples - SAMPLES,
                video_end=[FRAMES, FPS], audio_end=[SAMPLES, RATE], decode_errors=0,
                **_pcm_levels(pcm))


def _publish(av, root, frames, pcm, authorize):
    _permit(authorize)
    _private_root(root)
    dst = root / OUTPUT
    _need(not os.path.lexists(dst), 'output already exists; never replace')
    fd, name = tempfile.mkstemp(prefix='.clip-', suffix='.partial', dir=root)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w+b') as file:
            _encode_mp4(av, file, frames, pcm, authorize)
            file.flush()
            _need(0 < os.fstat(file.fileno()).st_size <= MAX_MP4_BYTES, 'empty/oversized MP4')
            info = _inspect_mp4(av, file, authorize)
            _permit(authorize)
            os.fchmod(file.fileno(), 0o400)
            os.fsync(file.fileno())
        h, stamp, _ = _digest_file(tmp, maximum=MAX_MP4_BYTES)
        _permit(authorize)
        _need(_stamp(tmp.stat()) == stamp, 'verified MP4 changed before publication')
        os.link(tmp, dst, follow_symlinks=False)  # atomic no overwrite, validation happened before publication
        return dict(info, bytes=stamp[3], bytes_sha256=h, model_media_verified=True)
    finally:
        _need(tmp.parent == root and tmp.name.startswith('.clip-') and tmp.name.endswith('.partial'), 'bound temporary path')
        tmp.unlink()


_DECODER_LOCK = threading.Lock()


@contextmanager
def _bounded_worker():
    _need(_DECODER_LOCK.acquire(blocking=False), 'only one decode in the private worker at a time')
    try:
        yield
    finally:
        _DECODER_LOCK.release()


def _decode_and_write(video_rows, audio_rows, *, private_root, role_manifest, authorize,
                      fa_kernel_pins, request_sha256, dit_sha256, sampler_receipt):
    _need(_is_sha(request_sha256) and dit_sha256 == DIT_SHA, 'unbound request or original DiT identity')
    bound = _bind_sampler_receipt(sampler_receipt, request_sha256)
    root = _target(private_root, authorize)
    _need(not os.path.lexists(root / OUTPUT), 'output already exists; never replace')
    import torch
    import torch_npu
    import av
    mode = _runtime(torch, torch_npu)
    _need(all(getattr(av.Codec(codec, direction), kind) for codec, direction, kind in (
        ('libx264', 'w', 'is_encoder'), ('aac', 'w', 'is_encoder'),
        ('h264', 'r', 'is_decoder'), ('aac', 'r', 'is_decoder'))), 'required installed MP4 codecs unavailable')
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        v, a = _unpack_terminal_rows(torch, video_rows, audio_rows, device=torch.device('npu:0'), bound=bound)
        with _prebuilt_fa(root, fa_kernel_pins) as (launch, fa_receipt):
            roles, stamps = _verify_components(MODEL, role_manifest, authorize)
            wrapper = _private_wrapper(root)
            frames, vs = _decode_video(torch, wrapper, v, roles, root, launch, authorize)
        _verify_stamps(stamps)
        pcm, aud = _decode_audio(torch, wrapper, a, roles, root, authorize)
        audio_conv_routing = aud.pop('audio_conv_routing')
        _verify_stamps(stamps)
        _need(_runtime(torch, torch_npu) == mode, 'ACL precision option drifted during decode')
    start = time.monotonic_ns()
    info = _publish(av, root, frames, pcm, authorize)
    end = time.monotonic_ns()
    return dict(schema='h3.convrot.private_native_decode/v1', scope='paired structural AV diagnostic, not quality/performance acceptance',
                request_sha256=request_sha256, dit_sha256=dit_sha256, terminal_rows_sha256=bound,
                sampler_tables_sha256=sampler_receipt['tables_sha256'],
                video_vae_sha256=WEIGHTS['video_vae/source/model.safetensors'][1],
                audio_vae_sha256=WEIGHTS['audio_vae/model.safetensors'][1], component_manifest_sha256=ROLE_MANIFEST_SHA,
                wrapper_sha256=WRAPPER_SHA, cann_env_sha256=CANN_SHA, fa_driver_sha256=FA_SHA, fa=fa_receipt,
                video_autocast='fp16', parameter_storage='fp32', audio_autocast=False, acl_precision_mode_observed=mode,
                per_op_precision_verified=False, production_admitted=False, media=info,
                audio_conv_routing=audio_conv_routing,
                stages={'decode_video': vs, 'decode_audio': aud, 'mux_and_local_readback': {'start_ns': start, 'end_ns': end}},
                private_name=OUTPUT)


def decode_and_write(video_rows, audio_rows, *, private_root, role_manifest, authorize,
                     fa_kernel_pins, request_sha256, dit_sha256, sampler_receipt):
    """Decode one native 800x448/107/24 + stereo 32k clip, return a diagnostic receipt.

    ``sampler_receipt`` is the same worker's completed ``lane_sampler`` ledger;
    recheck both bounded, in-memory terminal row hashes before decode and never
    persist or transfer latent bytes elsewhere. ``dit_sha256`` is the caller's
    independently verified original weight identity. Stage exact original VAE wrapper bytes as ``vae_decode_r124.py``
    beside this file; supply independent masked FA object and JSON SHA pins.
    Missing device, numeric, or codec support fails without substitution.
    """
    with _bounded_worker():
        return _decode_and_write(video_rows, audio_rows, private_root=private_root,
                                 role_manifest=role_manifest, authorize=authorize,
                                 fa_kernel_pins=fa_kernel_pins, request_sha256=request_sha256,
                                 dit_sha256=dit_sha256, sampler_receipt=sampler_receipt)
