#!/usr/bin/env bash
# Dedicated, disposable private endpoint for the Larry v4 six-step T2VA candidate.
# Not the shared service, not Pika, not Turbo. Offline: pre-staged trees only.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  printf '%s\n' \
    'serve_larry_variant.sh: isolated loopback, Larry v4 T2VA packed-scatter recovery (six steps).' \
    'Requires ascend58, a live lease, a new prepared runtime, and H3_ACK_LARRY_FP16_CANDIDATE=1.' \
    'Refuses launch unless the prior R324 failure and cleanup are verified. Never reuse the old run root.' \
    'Touches no remote host, downloads nothing, and writes only inside the new private run root.' \
    'This is a numerical FP16 candidate, not upstream BF16 equivalence.'
  exit 0
fi

[[ $# == 0 ]] || { echo 'No arguments: this endpoint is fixed to the pinned Larry candidate.' >&2; exit 2; }
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || { echo 'aarch64 Linux only.' >&2; exit 2; }
[[ ${EXPECT_HOST:-ascend58} == ascend58 && $(hostname) == ascend58 ]] || {
  echo 'Only the explicitly authorized ts-58 host may run this endpoint.' >&2; exit 2; }
[[ ${H3_ACK_LARRY_FP16_CANDIDATE:-} == 1 ]] || {
  echo 'H3_ACK_LARRY_FP16_CANDIDATE=1 required: FP16 is a candidate lane, not BF16 equivalence.' >&2
  exit 2; }

# Refuse to compose with any other candidate that may still be in the environment.
for name in H3_VARIANT_ID H3_VARIANT_ADAPTER TURBO_ADAPTER PIKA_RPC_TIMEOUT_S H3_PIKA_NATIVE_SIXSTEP; do
  if [[ -n ${!name:-} ]]; then
    echo "Refusing to start: $name belongs to another candidate." >&2
    exit 2
  fi
done

b=/home
rt="$b/h3-variants-324-larry-scatter-runtime"
ctl="$b/h3-variants-324-larry-scatter-control"
run="$b/h3-variants-324-larry-scatter-run"
model="$b/h3-variants-437-fl2va-source"
py="$b/h3-variants-21-cpython-20261130/venv/bin/python"
port=28491
served=minimax-h3-larry-v4-600-ema-fl2va
release_sha=5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3
release_bytes=779849816
receipt="$rt/larry-private-runtime.json"

[[ -x $py && $(realpath -- "$py") == "$b"/h3-variants-21-cpython-20261130/* ]] || exit 2
[[ ! -e $run && ! -L $run ]] || { echo "Run root already exists: $run" >&2; exit 2; }
[[ $port =~ ^[0-9]+$ ]] && (( port >= 28440 && port <= 28549 )) || exit 2

# Preflight: exact private trees, the verified FL2VA base, the pinned release and
# the standby port, all before anything is created or executed. It prints the one
# resolved artifact path the worker is allowed to bind.
artifact=$("$py" -I -S -B - "$rt" "$ctl" "$model" "$release_sha" "$release_bytes" "$port" "$served" <<'PY'
from pathlib import Path
import hashlib, json, os, socket, sys

rt, ctl, model = (Path(arg) for arg in sys.argv[1:4])
release_sha, release_bytes = sys.argv[4], int(sys.argv[5])
port, served = int(sys.argv[6]), sys.argv[7]

for path in (rt, ctl, model):
    if path.resolve() != path or not path.is_dir():
        raise SystemExit(f"not a canonical private tree: {path}")
    if path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise SystemExit(f"private tree must be owner-controlled: {path}")

receipt_path = rt / 'larry-private-runtime.json'
if receipt_path.resolve() != receipt_path or not receipt_path.is_file() or receipt_path.stat().st_mode & 0o022:
    raise SystemExit('invalid private preparation receipt')
receipt = json.loads(receipt_path.read_bytes())
if (receipt.get('profile'), receipt.get('scope'), receipt.get('served'), receipt.get('source_runtime_modified'),
        receipt.get('alias'), receipt.get('port'), receipt.get('artifact_sha'), receipt.get('projections'),
        receipt.get('steps'), receipt.get('tp_size'), receipt.get('sampler'), receipt.get('euler_or_turbo_wired')) != (
        'larry-v4-fl2va-t2va-6', 'private_larry_t2va_fp16_candidate', False, False, served, port, release_sha, 259,
        6, 8, 'larry-standalone-dual-clock-euler', False):
    raise SystemExit('wrong Larry recovery preparation receipt')

controls = {'community_contract.py', 'prepare_community.py', 'larry_bypass.py', 'larry_native_denoise.py',
            'larry_private_runtime.py', 'larry_sampler.py', 'larry_omni_request.py', 'larry_worker_hook.py',
            'sources/larry_v4_600_ema.header.json', 'sources/singularity_v2_bf16.header.json'}
outputs = {'diffusion/worker/diffusion_worker.py', 'entrypoints/openai/video/generation/helpers.py'}
if set(receipt.get('control_sha256', {})) != controls or set(receipt.get('outputs', {})) != outputs:
    raise SystemExit('wrong recovery control or patch scope')
for path, digest in {**{ctl/name: receipt['control_sha256'][name] for name in controls},
                     **{rt/'omni/vllm_omni'/name: receipt['outputs'][name] for name in outputs},
                     ctl/'larry_private_nan.py': receipt.get('nan_compat_sha')}.items():
    if (path.resolve() != path or not path.is_file() or path.stat().st_mode & 0o022
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
        raise SystemExit('private patched source or compatibility drift: ' + path.name)

# Only import the private overlay after checking its complete control manifest.
sys.path.insert(0, str(ctl))
import larry_worker_hook as hook
spec = hook.O.LarryServiceSpec().validate()
if ((rt, ctl, port, served) != (hook.TARGET, hook.CONTROL, spec.port, spec.served_name)
        or receipt.get('prior_failed_job') != hook.PRIOR_JOB
        or receipt.get('prior_failure_sha256') != hook.PRIOR_FAILURE_SHA
        or receipt.get('nan_compat_sha') != hook.NAN_SHA
        or receipt.get('pins') != hook.SOURCES):
    raise SystemExit('the prepared overlay is not this exact isolated Larry recovery lane')
hook.require_terminal_prior()

tree = json.loads((model / "verified-tree.json").read_bytes())
if (tree.get("host"), tree.get("verified"), tree.get("objects"), tree.get("bytes"),
        tree.get("pinned_manifest_sha256")) != (
    "ascend58", True, 81, 144051182625,
    "27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9"):
    raise SystemExit("the exact native FL2VA base did not pass receiver verification")

artifact = Path(receipt.get("artifact", ""))
expected=Path('/home/h3-variants-437-extra-stage/larry/minimax_h3_turbo_v4_step600_ema.safetensors')
if artifact!=expected or artifact.resolve()!=artifact or not artifact.is_file():
    raise SystemExit('Unexpected exact on-host Larry EMA artifact path')
if artifact.stat().st_size != release_bytes:
    raise SystemExit("Larry artifact size differs from the audited release")
digest = hashlib.sha256()
with artifact.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
if digest.hexdigest() != release_sha:
    raise SystemExit("Larry artifact digest differs from the audited release")

with socket.socket() as probe:
    probe.bind(("127.0.0.1", port))

print(artifact)
PY
)

umask 077
mkdir -m 700 -- "$run"
cd "$run"
mkdir -m 700 -- home tmp cann log fa-kernels

export HOME="$run/home" TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/home/cache"
export ASCEND_PROCESS_LOG_PATH="$run/log" ASCEND_WORK_PATH="$run/cann"
# The endpoint owns its own environment: no inherited offload, quant, LoRA,
# reference cache or another candidate's adapter.
unset H3_VARIANT_ID H3_VARIANT_ADAPTER TURBO_ADAPTER PIKA_RPC_TIMEOUT_S H3_PIKA_NATIVE_SIXSTEP
unset H3_REF_CACHE_DIR H3_910A_HWR_ROOT HWR_ROOT OFFLOAD_CONFIG QUANT LORA PYTHONHOME LD_PRELOAD PYTHONPATH
unset H3_DLO_ENABLE H3_ENABLE_CPU_OFFLOAD H3_ENABLE_LAYERWISE_OFFLOAD
unset VLLM_OMNI_ENABLE_CPU_OFFLOAD VLLM_OMNI_ENABLE_LAYERWISE_OFFLOAD
# Fail closed rather than silently falling back to a CPU/no-hook worker.
unset H3_LARRY_OMNI_RECEIPT
export H3_LARRY_OMNI_STARTUP=1
# Exactly the artifact the preflight hashed; never a glob or a sibling file.
export H3_LARRY_ARTIFACT="$artifact"
[[ $H3_LARRY_ARTIFACT == /home/h3-variants-437-extra-stage/larry/minimax_h3_turbo_v4_step600_ema.safetensors && -f $H3_LARRY_ARTIFACT && ! -L $H3_LARRY_ARTIFACT ]] || {
  echo 'Preflight did not resolve one concrete pinned artifact.' >&2; exit 2; }

set +u
# shellcheck disable=SC1091
source /usr/local/Ascend/cann-9.2.0/set_env.sh
set -u
py_bin=$(dirname "$py")
export PATH="$py_bin:$PATH"
# The private runtime overlay installs the 259 hooks and must come first.
export PYTHONPATH="$ctl:$rt/omni:$rt/site:$rt/compiler:$rt/fa${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn TBE_PARALLEL_COMPILER=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GLOO_SOCKET_IFNAME=lo HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=4200 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=900
export VLLM_OMNI_910A_FLASH_ATTN=1 VLLM_OMNI_910A_FP16_SEQ=1 VLLM_OMNI_910A_TE_DTYPE=fp16
export VLLM_OMNI_910A_TEXT_HF_MATH=1 VLLM_OMNI_910A_NO_FUSED_ACT=1 VLLM_OMNI_910A_NO_FUSED_NORM=1
export H3_FA215_PKG="$rt/fa" H3_FA215_LIB="$rt/fa/libfa910a.so" H3_FA215_KERNEL_DIR="$run/fa-kernels"
export H3_FA_FORCE_PAD=128 H3_FA_BR_CAP=128 H3_FA_BC_CAP=384 H3_FA_TRIM_Q_LIMIT=41792
export H3_FORCE_STREAM_DECODE=1 H3_FREE_COND_BEFORE_DECODE=1
libgomp=("$rt"/site/sentencepiece.libs/libgomp-*.so.1.0.0)
if [[ ${#libgomp[@]} == 1 && -r ${libgomp[0]} ]]; then export LD_PRELOAD=${libgomp[0]}; fi

# Contract self-check before the engine starts: spec, refusals and the six-step
# bridge, all without loading a model or touching a device.
"$py" -s -B "$ctl/larry_omni_request.py" --check >/dev/null

echo "Larry v4 T2VA endpoint: http://127.0.0.1:$port/v1  (served name: $served, six steps, TP8)"
echo "Run root: $run  Receipt: $receipt  Start receipt: $run/home/.larry-started"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run/home/.larry-started"

# One exact model, one candidate, no offload/HSDP/quant flags. Topology is the
# audited physical TP8 (USP1); the private overlay installs the 259 hooks at
# model-ready time and refuses to serve if the receipt is not written.
exec "$py" -s -B -m vllm_omni.entrypoints.cli.main serve "$model/FL2VA" --omni \
  --host 127.0.0.1 --port "$port" --served-model-name "$served" \
  --model-class-name MiniMaxH3Pipeline --task-type fl2va --num-gpus 8 \
  --tensor-parallel-size 8 --ulysses-degree 1 --ring 1 --text-encoder-tp-size 8 \
  --diffusion-attention-backend TORCH_SDPA --vae-use-tiling --vae-use-slicing \
  --dtype half --stage-init-timeout 1800 --init-timeout 1800 --trust-remote-code