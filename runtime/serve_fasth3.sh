#!/usr/bin/env bash
# FastH3 PDD-8: single stage, DiT TP8 and text encoder TP8, no CPU offload.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
  printf '%s\n' 'Usage: MODEL=/path/to/FastH3-Omni-FP16 bash runtime/serve_fasth3.sh' \
    'Override FASTH3_ROOT, PY, CANN_ENV, HOST or PORT to match the provisioned 910A host.' \
    'The published launcher does not enable the experimental reference cache.'
  exit 0
fi
if (( $# )); then
  printf '%s\n' 'Configure this launcher with environment variables, not extra sampler flags.' >&2
  exit 2
fi
root=${FASTH3_ROOT:-/data/h3fast}
model=${MODEL:-$root/models/FastH3-Omni-FP16}
cli=${PY:-$root/rt/bin/vllm-omni}
cann_env=${CANN_ENV:-/usr/local/Ascend/cann-9.2.0/set_env.sh}
fa_pkg=${H3_FA215_PKG:-$root/ref/fa_pkg_v1}
for directory in transformer text_encoder tokenizer processor video_vae audio_vae; do
  [[ -d "$model/$directory" ]] || { printf 'Missing FastH3 component: %s\n' "$model/$directory" >&2; exit 2; }
done
[[ -r "$model/fastvideo_inference.json" ]] || { printf 'Missing FastH3 release contract: %s\n' "$model" >&2; exit 2; }
bin_dir=$(dirname "$cli")
python="$bin_dir/python"
[[ -x "$cli" && -x "$python" && -r "$cann_env" && -d "$fa_pkg" ]] || {
  printf '%s\n' 'Provision the patched vllm-omni runtime, CANN and the TIK FA package first.' >&2; exit 2;
}
"$python" - "$model/fastvideo_inference.json" <<'PY'
import json
import sys
from pathlib import Path

meta = json.loads(Path(sys.argv[1]).read_text())
if (meta.get("schema") or meta.get("schema_version")) != "fasth3-inference-contract-v1" or any(
    meta.get(key) != value for key, value in {
        "model_type": "ref2va", "pdd_steps": 32, "num_inference_steps": 8,
        "pdd_step_indices": list(range(0, 33, 4)),
    }.items()
):
    sys.exit("Expected the FastH3 Omni PDD-8 ref2va checkpoint, not V2 DMD or native H3")
PY

# CANN's environment script expects unset variables to be allowed while sourcing.
set +u
# shellcheck disable=SC1090
source "$cann_env"
set -u
export PATH="$bin_dir:$PATH"
# Only needed by the existing ts-87 runtime; prefer a caller-provided setting.
if [[ -z ${LD_PRELOAD:-} ]]; then
  shopt -s nullglob
  libgomp=("$root"/rt/lib/python*/site-packages/sentencepiece.libs/libgomp-*.so.1.0.0)
  if (( ${#libgomp[@]} == 1 )); then export LD_PRELOAD=${libgomp[0]}; fi
fi
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export VLLM_OMNI_910A_FLASH_ATTN=1 VLLM_OMNI_910A_TE_DTYPE=fp16 VLLM_OMNI_910A_FP16_SEQ=1
export VLLM_OMNI_910A_TEXT_HF_MATH=1 VLLM_OMNI_910A_NO_FUSED_ACT=1 VLLM_OMNI_910A_NO_FUSED_NORM=1
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT="${VLLM_OMNI_DLO_DP_WAVE_TIMEOUT:-3600}"
export H3_FA215_PKG="$fa_pkg" H3_FA215_KERNEL_DIR="${H3_FA215_KERNEL_DIR:-$root/fa_kernels_fasth3}"
export H3_FA_FORCE_PAD=128 H3_FA_BR_CAP=128 H3_FA_BC_CAP=384 H3_FA_TRIM_Q_LIMIT=41792
export H3_FORCE_STREAM_DECODE=1 H3_FREE_COND_BEFORE_DECODE=1
export PYTHONPATH="$fa_pkg${PYTHONPATH:+:$PYTHONPATH}"
unset H3_REF_CACHE_DIR H3_PERF_ALLOW_NON_REF2VA H3_PERF_PARTITION
mkdir -p -- "$H3_FA215_KERNEL_DIR"

# No automatic process kills, weight conversion or patching. Use the installed,
# compatible editable runtime and do not start a second service on busy cards.
exec "$cli" serve --omni "$model" --task-type ref2va --trust-remote-code \
  --num-gpus 8 --tensor-parallel-size 8 --ulysses-degree 1 --text-encoder-tp-size 8 \
  --diffusion-attention-backend TORCH_SDPA --vae-use-tiling --vae-use-slicing \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18091}"
