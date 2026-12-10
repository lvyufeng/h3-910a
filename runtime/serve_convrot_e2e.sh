#!/usr/bin/env bash
# Native FL2VA base on an isolated private Omni backend (8x910A, TP8/USP1).
# No adapter, no composed receipt: this is the shipped checkpoint partition,
# used to get one complete encoder->DiT->VAE+A/V clip on the real hardware.
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
refuse() { printf 'FL2VA E2E serve refused: %s\n' "$1" >&2; exit 2; }
[[ $# == 0 ]] || refuse 'no arguments'
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend58 ]] || refuse 'exact ts-58 required'
root=$(pwd -P)
[[ $root == /home/h3-convrot-i8-e2e20261210c31 ]] || refuse 'wrong private run root'
rt=/home/h3-variants-437-copied-runtime
model=/home/h3-variants-437-fl2va-source
part=FL2VA
py=/home/h3-variants-21-cpython-20261130/venv/bin/python
sdk=/usr/local/Ascend/cann-9.2.0
umask 077
[[ -d $root && -O $root && ! -L $root && $(stat -c '%a' $root) == 700 ]] || refuse 'root not private'
for p in "$root"/{home,tmp,cann,log}; do
  [[ -d $p && -O $p && ! -L $p && $(stat -c '%a' $p) == 700 ]] || refuse 'subdir not private'
done
[[ -f $root/serve_convrot_e2e.sh && $(stat -c '%a' $root/serve_convrot_e2e.sh) == 600 ]] || refuse 'entry not staged'
[[ -d $model/$part && -r $model/$part/model_index.json ]] || refuse 'model partition missing'
for c in transformer text_encoder video_vae audio_vae tokenizer; do
  [[ -d $model/$part/$c ]] || refuse "missing component $c"
done
[[ -r $rt/models-source-applied.json && -r $rt/variant-overlay.json ]] || refuse 'runtime overlay receipts missing'
[[ ! -e $root/launcher-started ]] || refuse 'existing launch intent; reconcile, never replay'
[[ ${CONVROT_E2E_SERVE_GO:-} == yes ]] || refuse 'missing explicit go marker'
[[ ${CONVROT_AUTHORIZATION:-} =~ ^https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[1-9][0-9]{0,15}$ ]] || refuse 'missing authorization comment url'
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES LD_PRELOAD
unset HWR_ROOT OFFLOAD_CONFIG QUANT LORA H3_REF_CACHE_DIR PYTORCH_NPU_ALLOC_CONF H3_PERF_PARTITION
unset H3_VARIANT_ADAPTER H3_VARIANT_VAE_NAN_COMPAT H3_VARIANT_FIXED_STEPS H3_VARIANT_VIDEO_SHIFT H3_VARIANT_AUDIO_SHIFT
( set -o noclobber; printf '%s\n' e2e20261210c31 > $root/launcher-started ) || refuse 'intent conflict'
begin=$SECONDS
set +e
/usr/bin/timeout --signal=TERM --kill-after=60s 14400s bash -c '
  set -eo pipefail
  sdk=$1; py=$2; rt=$3; model=$4; part=$5; root=$6; port=$7
  source "$sdk/set_env.sh"
  set -u
  unset LD_PRELOAD
  export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/home/cache"
  export ASCEND_PROCESS_LOG_PATH="$root/log" ASCEND_WORK_PATH="$root/cann"
  export PATH="$(dirname "$py"):$PATH"
  export PYTHONPATH="$rt/omni:$rt/site:$rt/compiler:$rt/fa${PYTHONPATH:+:$PYTHONPATH}"
  export VLLM_WORKER_MULTIPROC_METHOD=spawn TBE_PARALLEL_COMPILER=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore::SyntaxWarning,ignore::FutureWarning
  export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
  export GLOO_SOCKET_IFNAME=lo HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=900
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export VLLM_OMNI_910A_FLASH_ATTN=1 VLLM_OMNI_910A_FP16_SEQ=1 VLLM_OMNI_910A_TE_DTYPE=fp16
  export VLLM_OMNI_910A_TEXT_HF_MATH=1 VLLM_OMNI_910A_NO_FUSED_ACT=1 VLLM_OMNI_910A_NO_FUSED_NORM=1
  export H3_FA215_PKG="$rt/fa" H3_FA215_LIB="$rt/fa/libfa910a.so" H3_FA215_KERNEL_DIR="$root/fa-kernels"
  export H3_FA_FORCE_PAD=128 H3_FA_BR_CAP=128 H3_FA_BC_CAP=384 H3_FA_TRIM_Q_LIMIT=41792
  export H3_FORCE_STREAM_DECODE=1 H3_FREE_COND_BEFORE_DECODE=1
  mkdir -m 700 "$root/fa-kernels"
  libgomp=("$rt"/site/sentencepiece.libs/libgomp-*.so.1.0.0)
  if [[ ${#libgomp[@]} == 1 && -r ${libgomp[0]} ]]; then export LD_PRELOAD=${libgomp[0]}; fi
  cd "$root"
  exec "$py" -s -B -m vllm_omni.entrypoints.cli.main serve "$model/$part" --omni \
    --host 127.0.0.1 --port "$port" --served-model-name fl2va-native \
    --model-class-name MiniMaxH3Pipeline --task-type fl2va --num-gpus 8 --tensor-parallel-size 8 \
    --ulysses-degree 1 --ring 1 --text-encoder-tp-size 8 --diffusion-attention-backend TORCH_SDPA \
    --vae-use-tiling --vae-use-slicing --dtype half --stage-init-timeout 1800 --init-timeout 1800 \
    --trust-remote-code
' fl2va-e2e-env "$sdk" "$py" "$rt" "$model" "$part" "$root" "${CONVROT_E2E_PORT:-28490}" > "$root/log/private-native.log" 2>&1
rc=$?
set -e
( set -o noclobber; printf '{"schema":"h3.convrot.e2e_serve_result/v1","run_id":"e2e20261210c31","exit_code":%d,"wall_s":%d,"no_replay":true}\n' \
    "$rc" "$((SECONDS - begin))" > $root/launcher-result.json )
printf 'FL2VA_E2E_SERVE_EXIT %d\n' "$rc"
exit "$rc"
