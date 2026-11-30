#!/usr/bin/env bash
# R323 independent native Ref2VA instance. No shared production launcher/state.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
  printf '%s\n' 'serve_singularity_variant.sh: exact ascend88 private instance, loopback 28476.' \
    'Requires PRIVATE_PY and SETUP_PY (authorized private executable paths), H3_SINGULARITY_ACK_FP16=1.' \
    'Prepare first: python singularity_private_runtime.py prepare --expect-host ascend88.' \
    'No runtime CPU offload, no LoRA/Turbo, native50 12/3, DiT TP2+USP4 encoderTP8.' \
    'SINGULARITY_AFTER_TP2_OOM=1 admits the measured no-request OOM case only; creates a new TP8/USP1 run at 28478.'
  exit 0
fi
[[ $# == 0 && $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend88 ]] || exit 2
: "${PRIVATE_PY:?}" "${SETUP_PY:?}" "${H3_SINGULARITY_ACK_FP16:?}"
[[ $H3_SINGULARITY_ACK_FP16 == 1 ]] || exit 2
rt=/data2/h3-variants-323-singularity-runtime
model=/data2/h3-variants-323-singularity-control/model
run=/data2/h3-variants-323-singularity-run
port=28476
tp=2
usp=4
retry=${SINGULARITY_AFTER_TP2_OOM:-0}
case "$retry" in
  0) ;;
  1) port=28478; tp=8; usp=1; run=/data2/h3-variants-323-singularity-tp8-run ;;
  *) echo 'SINGULARITY_AFTER_TP2_OOM must be 0 or 1.' >&2; exit 2 ;;
esac
for p in "$rt" "$model" "$SETUP_PY"; do
  [[ $p == /data2/h3-variants-* && $(realpath -- "$p") == "$p" ]] || { echo "Noncanonical private path: $p" >&2; exit 2; }
done
resolved_py=$(realpath -- "$PRIVATE_PY")
[[ $PRIVATE_PY == /data2/h3-variants-* && $resolved_py == /data2/h3-variants-* && -x $resolved_py ]] || { echo 'Python must originate and resolve inside the private CPython store.' >&2; exit 2; }
[[ -x $PRIVATE_PY && -f $SETUP_PY && ! -e $run && ! -L $run ]] || exit 2
if [[ $retry == 1 ]]; then
  "$PRIVATE_PY" -I -S -B - <<'PY'
from pathlib import Path
import os, socket
p=Path('/data2/h3-variants-323-singularity-run')
log=p.parent/'h3-variants-323-singularity-control/serve.log'
s=log.read_text(errors='replace')
if (p.resolve()!=p or not p.is_dir() or (p/'singularity-submission-attempted.json').exists()
    or s.count('Tried to allocate 20.00 MiB')<8 or 'Orchestrator initialization failed' not in s):
    raise SystemExit('TP8 retry is limited to the measured all-rank resident OOM, before any request')
for f in Path('/proc').glob('[0-9]*/cwd'):
    try: wd=Path(os.readlink(f))
    except OSError: continue
    if wd==p or p in wd.parents: raise SystemExit('failed prior private run still has workers')
with socket.socket() as s: s.bind(('127.0.0.1',28478))
PY
fi
# Preflight checks exact private runtime source hashes, compatibility canary,
# model role/schedule/topology and full prepared trunk byte digests. No launch.
"$PRIVATE_PY" -B "$SETUP_PY" check --expect-host ascend88
umask 077
mkdir -m 700 -- "$run"
cd "$run"
mkdir -m 700 -- home tmp cann log fa-kernels
export HOME="$run/home" TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/home/cache"
export ASCEND_PROCESS_LOG_PATH="$run/log" ASCEND_WORK_PATH="$run/cann"
# Critical: old private runtime has a distinct Turbo-only guard. Do not set or
# inherit its alias/schedule variables for a genuine Ref2VA checkpoint.
unset H3_VARIANT_ID H3_VARIANT_FIXED_STEPS H3_VARIANT_VIDEO_SHIFT H3_VARIANT_AUDIO_SHIFT H3_VARIANT_ADAPTER H3_VARIANT_VAE_NAN_COMPAT
unset HWR_ROOT OFFLOAD_CONFIG QUANT LORA H3_REF_CACHE_DIR H3_PERF_PARTITION OVERLAY_ROOT
unset H3_910A_HWR_ROOT H3_DLO_ENABLE H3_ENABLE_CPU_OFFLOAD H3_ENABLE_LAYERWISE_OFFLOAD
unset VLLM_OMNI_ENABLE_CPU_OFFLOAD VLLM_OMNI_ENABLE_LAYERWISE_OFFLOAD VLLM_OMNI_ENABLE_DISTRIBUTED_LAYERWISE_OFFLOAD
unset H3_R126_FULL_SELECTIVE_BOOTSTRAP H3_R126_IPC_KEY_FILE H3_R126_GENERATION_OUT H3_NPU_RAW_OUTPUT_DIR124
unset H3_NPU_ALIGNMENT124_BOOTSTRAP H3_NPU_ALIGNMENT124_SELECTIVE_BOOTSTRAP
unset PYTHONPATH LD_PRELOAD PYTHONHOME
set +u
# shellcheck disable=SC1091
source /usr/local/Ascend/cann-9.2.0/set_env.sh
set -u
py_bin=$(dirname "$PRIVATE_PY")
export PATH="$py_bin:$PATH"
export PYTHONPATH="$rt:$rt/omni:$rt/site:$rt/compiler:$rt/fa${PYTHONPATH:+:$PYTHONPATH}"
export H3_SINGULARITY_PROFILE=minimax-h3-singularity-v2-ref2va
export VLLM_WORKER_MULTIPROC_METHOD=spawn TBE_PARALLEL_COMPILER=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS='ignore::SyntaxWarning,ignore::FutureWarning'
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
export GLOO_SOCKET_IFNAME=lo HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=5400 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=1800
# Same private 910A backend switch as the accepted native FA path. The CLI's
# TORCH_SDPA alone does not prove a 910A kernel is active.
export VLLM_OMNI_910A_FLASH_ATTN=1 VLLM_OMNI_910A_FP16_SEQ=1 VLLM_OMNI_910A_TE_DTYPE=fp16
export VLLM_OMNI_910A_TEXT_HF_MATH=1 VLLM_OMNI_910A_NO_FUSED_ACT=1 VLLM_OMNI_910A_NO_FUSED_NORM=1
export H3_FA215_PKG="$rt/fa" H3_FA215_LIB="$rt/fa/libfa910a.so" H3_FA215_KERNEL_DIR="$run/fa-kernels"
export H3_FA_FORCE_PAD=128 H3_FA_BR_CAP=128 H3_FA_BC_CAP=384 H3_FA_TRIM_Q_LIMIT=41792
export H3_FORCE_STREAM_DECODE=1 H3_FREE_COND_BEFORE_DECODE=1
# Request/stage and optional per-NFE synchronized timing, no raw activation/media
# capture. PERF=1 changes diagnostic timing overhead; report that scope honestly.
case ${SINGULARITY_NFE_TIMING:-0} in 0|1) ;; *) exit 2 ;; esac
export VLLM_OMNI_910A_PERF="${SINGULARITY_NFE_TIMING:-0}"
libgomp=("$rt"/site/sentencepiece.libs/libgomp-*.so.1.0.0)
if [[ ${#libgomp[@]} == 1 && -r ${libgomp[0]} ]]; then export LD_PRELOAD=${libgomp[0]}; fi
# No CPU/layerwise/HSDP/LoRA/quant flags. No public bind or inherited arguments.
exec "$PRIVATE_PY" -s -B -m vllm_omni.entrypoints.cli.main serve "$model/Ref2VA" --omni \
  --host 127.0.0.1 --port "$port" --served-model-name minimax-h3-singularity-v2-ref2va \
  --model-class-name MiniMaxH3Pipeline --task-type ref2va --num-gpus 8 \
  --tensor-parallel-size "$tp" --ulysses-degree "$usp" --ring 1 --text-encoder-tp-size 8 \
  --diffusion-attention-backend TORCH_SDPA --vae-patch-parallel-size 8 \
  --vae-use-tiling --vae-use-slicing --dtype half --stage-init-timeout 1800 --init-timeout 1800 \
  --trust-remote-code
