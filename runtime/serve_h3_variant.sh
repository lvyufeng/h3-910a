#!/usr/bin/env bash
# Start an isolated, resident candidate Omni backend. Never the existing service.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
  printf '%s\n' 'serve_h3_variant.sh: low-level loopback backend, not the public gateway.' \
    'Required: VARIANT_ID MODEL PRIVATE_RUNTIME PRIVATE_PY RUN_ROOT EXPECT_HOST PORT.' \
    'Use only after an exact fleet lease and full checkpoint SHA verification.' \
    'An explicit --experimental-composed is required; this path is not precision-approved.'
  exit 0
fi
[[ $# == 1 && $1 == --experimental-composed ]] || { echo 'The composed path is not precision-approved; --experimental-composed is for the authorized isolated test only.' >&2; exit 2; }
: "${VARIANT_ID:?}" "${MODEL:?}" "${PRIVATE_RUNTIME:?}" "${PRIVATE_PY:?}" "${RUN_ROOT:?}" "${EXPECT_HOST:?}" "${PORT:?}"
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == "$EXPECT_HOST" ]] || exit 2
case "$EXPECT_HOST" in
  ascend88) prefix=/data2 ;;
  ascend58) prefix=/home ;;
  *) echo 'Only the two approved test hosts are configured by this candidate launcher.' >&2; exit 2 ;;
esac
[[ $PORT =~ ^[0-9]{1,5}$ ]] && (( PORT >= 28440 && PORT <= 28549 )) || { echo 'Use dedicated loopback port 28440..28549.' >&2; exit 2; }
for p in "$MODEL" "$PRIVATE_RUNTIME" "$PRIVATE_PY" "$RUN_ROOT"; do
  [[ $p == "$prefix"/h3-variants-* && $(realpath -- "$p") == "$p" ]] || { echo "Not a canonical private path: $p" >&2; exit 2; }
done
[[ -x "$PRIVATE_PY" && -r "$PRIVATE_RUNTIME/models-source-applied.json" && -r "$PRIVATE_RUNTIME/variant-overlay.json" && ! -e "$RUN_ROOT" && ! -L "$RUN_ROOT" ]] || exit 2
case "$VARIANT_ID" in
  minimax-h3-turbo-fl2va-4-v10) steps=4; shift=6; partition=FL2VA; task=fl2va; merges=208 ;;
  minimax-h3-turbo-fl2va-8-v12) steps=8; shift=12; partition=FL2VA; task=fl2va; merges=259 ;;
  *) echo 'No resident Omni path registered for this candidate.' >&2; exit 2 ;;
esac
[[ -r "$MODEL/compose_receipt.json" && -r "$MODEL/$partition/model_index.json" && -r "$MODEL/$partition/transformer/model.safetensors.index.json" ]] || exit 2
for component in transformer text_encoder video_vae audio_vae tokenizer; do
  [[ -d "$MODEL/$partition/$component" ]] || { echo "Missing $component" >&2; exit 2; }
done
"$PRIVATE_PY" -I -B - "$MODEL" "$VARIANT_ID" "$partition" "$steps" "$shift" "$merges" "$PORT" <<'PY'
import json, socket, sys
from pathlib import Path
model, alias, part, steps, shift, merges, port = sys.argv[1:]; m = Path(model)
c = json.loads((m/'compose_receipt.json').read_text())
a = json.loads((m/part/'model_index.json').read_text())['_minimax_h3']
s = c['schedule']
if (c.get('alias') != alias or c.get('applied') is not True or c.get('merged_weights') != int(merges)
        or c.get('shards_written') != 13 or c.get('fp32_islands_copied') != 13
        or s.get('num_steps') != int(steps) or s.get('video_shift') != int(shift) or s.get('audio_shift') != 3
        or a.get('sigma_shift_scales') != {'video': int(shift), 'audio': 3}
        or a.get('base_schedule') is not None):
    raise SystemExit('wrong candidate identity, topology, or schedule')
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(port)))  # fail if in use; never kill anyone
PY
umask 077
mkdir -m 700 -- "$RUN_ROOT"
cd "$RUN_ROOT"
mkdir -m 700 -- home tmp cann log fa-kernels
export HOME="$RUN_ROOT/home" TMPDIR="$RUN_ROOT/tmp" XDG_CACHE_HOME="$RUN_ROOT/home/cache"
export ASCEND_PROCESS_LOG_PATH="$RUN_ROOT/log" ASCEND_WORK_PATH="$RUN_ROOT/cann"
unset HWR_ROOT OFFLOAD_CONFIG QUANT LORA H3_REF_CACHE_DIR PYTORCH_NPU_ALLOC_CONF H3_PERF_PARTITION
set +u
# shellcheck disable=SC1091
source /usr/local/Ascend/cann-9.2.0/set_env.sh
set -u
py_bin=$(dirname "$PRIVATE_PY")
export PATH="$py_bin:$PATH"
export PYTHONPATH="$PRIVATE_RUNTIME/omni:$PRIVATE_RUNTIME/site:$PRIVATE_RUNTIME/compiler:$PRIVATE_RUNTIME/fa${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn TBE_PARALLEL_COMPILER=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS='ignore::SyntaxWarning,ignore::FutureWarning'
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=900
export VLLM_OMNI_910A_FLASH_ATTN=1 VLLM_OMNI_910A_FP16_SEQ=1 VLLM_OMNI_910A_TE_DTYPE=fp16 VLLM_OMNI_910A_TEXT_HF_MATH=1
export VLLM_OMNI_910A_NO_FUSED_ACT=1 VLLM_OMNI_910A_NO_FUSED_NORM=1
export H3_FA215_PKG="$PRIVATE_RUNTIME/fa" H3_FA215_LIB="$PRIVATE_RUNTIME/fa/libfa910a.so" H3_FA215_KERNEL_DIR="$RUN_ROOT/fa-kernels"
export H3_FA_FORCE_PAD=128 H3_FA_BR_CAP=128 H3_FA_BC_CAP=384 H3_FA_TRIM_Q_LIMIT=41792
export H3_FORCE_STREAM_DECODE=1 H3_FREE_COND_BEFORE_DECODE=1
export H3_VARIANT_FIXED_STEPS="$steps" H3_VARIANT_VIDEO_SHIFT="$shift" H3_VARIANT_AUDIO_SHIFT=3
export H3_VARIANT_ID="$VARIANT_ID"
libgomp=("$PRIVATE_RUNTIME"/site/sentencepiece.libs/libgomp-*.so.1.0.0)
if [[ ${#libgomp[@]} == 1 && -r ${libgomp[0]} ]]; then export LD_PRELOAD=${libgomp[0]}; fi
# The private port's FA implementation must accept our private paths. Refuse
# an unadapted port instead of writing to its hard-coded /tmp paths.
fa="$PRIVATE_RUNTIME/omni/vllm_omni/diffusion/attention/backends/fa910a.py"
"$PRIVATE_PY" -I -B - "$fa" <<'PY'
import pathlib, sys
s=pathlib.Path(sys.argv[1]).read_text()
if not all(k in s for k in ('H3_FA215_LIB','H3_FA215_KERNEL_DIR','H3_FA215_PKG')):
    raise SystemExit('install the private FA path overlay before launch')
PY
# One exact model and no offload/HSDP/quant/LoRA flags. Topology is an
# experiment (TP8, USP1, encoder TP8) until measured on all ranks.
exec "$PRIVATE_PY" -s -B -m vllm_omni.entrypoints.cli.main serve --omni "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --served-model-name "$VARIANT_ID" \
  --task-type "$task" --num-gpus 8 --tensor-parallel-size 8 --ulysses-degree 1 --ring 1 \
  --text-encoder-tp-size 8 --diffusion-attention-backend TORCH_SDPA \
  --vae-use-tiling --vae-use-slicing --dtype half --stage-init-timeout 1800 --init-timeout 1800
