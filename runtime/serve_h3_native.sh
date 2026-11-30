#!/usr/bin/env bash
# Start the existing native H3 serving profile on an already provisioned NPU host.
# This reproduces the installed A-host recipe, not the experimental R124/R126 path.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help ]]; then
  printf '%s\n' 'Usage: MODEL=/path/to/native-h3 bash runtime/serve_h3_native.sh --existing-a-profile [--daemon]' \
    'Set PY (vllm-omni executable), CANN_HOME, HOST and PORT for an existing runtime.' \
    'This A-host recipe uses HSDP/USP8, text encoder TP8 and its existing text-only layerwise offload.'
  exit 0
fi
if [[ ${1:-} != --existing-a-profile ]]; then
  printf '%s\n' 'The existing A profile uses text encoder offload. Explicitly pass --existing-a-profile to reproduce it.' >&2
  exit 2
fi
shift
if (( $# > 1 )) || [[ $# -eq 1 && $1 != --daemon ]]; then
  printf '%s\n' 'Expected at most --daemon after --existing-a-profile.' >&2
  exit 2
fi
: "${MODEL:?Set MODEL to an existing native MiniMax-H3 checkpoint root}"
: "${PY:=/home/mseco/vllm910a/bin/vllm-omni}"
: "${CANN_HOME:=/home/mseco/Ascend/cann-9.2.0}"
if [[ ! -x "$PY" || ! -r "$CANN_HOME/set_env.sh" ]]; then
  printf '%s\n' 'Provision the H3-patched vllm-omni runtime and CANN before starting.' >&2
  exit 2
fi
export PY CANN_HOME
if [[ ! -r "$MODEL/FL2VA/model_index.json" || ! -d "$MODEL/FL2VA/transformer" ]]; then
  printf 'Expected FL2VA/model_index.json and FL2VA/transformer under %s\n' "$MODEL" >&2
  exit 2
fi
# Refuse the previous locally pinned 4-step checkpoint, even if no LoRA is passed.
if grep -qE '"base_schedule"[[:space:]]*:' "$MODEL/FL2VA/model_index.json" ||
  { [[ -r "$MODEL/model_index.json" ]] && grep -qE '"base_schedule"[[:space:]]*:' "$MODEL/model_index.json"; }; then
  printf '%s\n' 'This checkpoint pins a distilled schedule; use the native FL2VA checkpoint.' >&2
  exit 2
fi
export HOST="${HOST:-127.0.0.1}" PORT="${PORT:-9198}"
export NUM_GPUS=8 USP=8 TE_TP=8 VAE_PP=8 TASK_TYPE=fl2va DTYPE=half HSDP=1 HSDP_SHARD=8
export LORA='' QUANT='' DLO=1 HWR_ROOT=''
export OFFLOAD_CONFIG='{"mode":"layer","components":["text_encoder"],"layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}}'
exec bash "$root/runtime/omni-serve-910a.sh" "$@"
