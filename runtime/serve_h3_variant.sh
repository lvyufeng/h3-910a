#!/usr/bin/env bash
# Start an isolated, resident candidate Omni backend. Never the existing service.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
  printf '%s\n' 'serve_h3_variant.sh: low-level loopback backend, not the public gateway.' \
    'Required: VARIANT_ID MODEL PRIVATE_RUNTIME PRIVATE_PY RUN_ROOT EXPECT_HOST PORT.' \
    'Use only after an exact fleet lease and full checkpoint SHA verification.' \
    'Use --dynamic with TURBO_ADAPTER and OVERLAY_ROOT, or the unapproved --experimental-composed path.' \
    'Optional: VARIANT_RPC_TIMEOUT_S (600..5400; default 1800) and VARIANT_STEP_TRACE (0 or 1 for synchronized per-step diagnostic timing).' \
    'Use VARIANT_SEED_R321_FA=1 to seed the one exact preceding ts-88 TIK artifact; this is not a cold-start run.' \
    'Use VARIANT_VAE_NAN_R126=1 only with the private scoped overlay and passing local bit-level canary.'
  exit 0
fi
[[ $# == 1 ]] && [[ $1 == --dynamic || $1 == --experimental-composed ]] || { echo 'Use --dynamic or explicit --experimental-composed on a leased isolated host only.' >&2; exit 2; }
mode=$1
# The whole request RPC includes first-time TIK/CANN compilation. Keep this
# budget distinct from the independent experiment cap, client wait, and HCCL.
rpc=${VARIANT_RPC_TIMEOUT_S:-1800}
trace=${VARIANT_STEP_TRACE:-0}
seed=${VARIANT_SEED_R321_FA:-0}
vae_nan=${VARIANT_VAE_NAN_R126:-0}
[[ $vae_nan == 0 || $vae_nan == 1 ]] || { echo 'VARIANT_VAE_NAN_R126 must be 0 or 1.' >&2; exit 2; }
[[ $seed == 0 || $seed == 1 ]] || { echo 'VARIANT_SEED_R321_FA must be 0 or 1.' >&2; exit 2; }
[[ $rpc =~ ^[1-9][0-9]{2,3}$ ]] && (( rpc >= 600 && rpc <= 5400 )) || { echo 'Invalid VARIANT_RPC_TIMEOUT_S (600..5400).' >&2; exit 2; }
[[ $trace == 0 || $trace == 1 ]] || { echo 'VARIANT_STEP_TRACE must be 0 or 1.' >&2; exit 2; }
: "${VARIANT_ID:?}" "${MODEL:?}" "${PRIVATE_RUNTIME:?}" "${PRIVATE_PY:?}" "${RUN_ROOT:?}" "${EXPECT_HOST:?}" "${PORT:?}"
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == "$EXPECT_HOST" ]] || exit 2
case "$EXPECT_HOST" in
  ascend88) prefix=/data2 ;;
  ascend58) prefix=/home ;;
  *) echo 'Only the two approved test hosts are configured by this candidate launcher.' >&2; exit 2 ;;
esac
[[ $PORT =~ ^[0-9]{1,5}$ ]] && (( PORT >= 28440 && PORT <= 28549 )) || { echo 'Use dedicated loopback port 28440..28549.' >&2; exit 2; }
for p in "$MODEL" "$PRIVATE_RUNTIME" "$RUN_ROOT"; do
  [[ $p == "$prefix"/h3-variants-* && $(realpath -- "$p") == "$p" ]] || { echo "Not a canonical private path: $p" >&2; exit 2; }
done
resolved_py=$(realpath -- "$PRIVATE_PY")
[[ $PRIVATE_PY == "$prefix"/h3-variants-* && $resolved_py == "$prefix"/h3-variants-* && -x "$resolved_py" ]] || { echo 'Python is not an executable in this private mount.' >&2; exit 2; }
[[ -x "$PRIVATE_PY" && -r "$PRIVATE_RUNTIME/models-source-applied.json" && -r "$PRIVATE_RUNTIME/variant-overlay.json" && ! -e "$RUN_ROOT" && ! -L "$RUN_ROOT" ]] || exit 2
case "$VARIANT_ID" in
  minimax-h3-turbo-fl2va-4-v10) steps=4; shift=6; partition=FL2VA; task=fl2va; merges=208 ;;
  minimax-h3-turbo-fl2va-8-v12) steps=8; shift=12; partition=FL2VA; task=fl2va; merges=259 ;;
  *) echo 'No resident Omni path registered for this candidate.' >&2; exit 2 ;;
esac
adapter_args=()
if [[ $mode == --dynamic ]]; then
  : "${TURBO_ADAPTER:?}" "${OVERLAY_ROOT:?}"
  for p in "$TURBO_ADAPTER" "$OVERLAY_ROOT"; do
    [[ $p == "$prefix"/h3-variants-* && $(realpath -- "$p") == "$p" ]] || exit 2
  done
  [[ -r "$PRIVATE_RUNTIME/variant-dynamic-overlay.json" && -r "$OVERLAY_ROOT/runtime_overlay/overlay.py" && -r "$MODEL/verified-tree.json" && ! -e "$MODEL/compose_receipt.json" && -f "$TURBO_ADAPTER" && ! -L "$TURBO_ADAPTER" ]] || exit 2
  adapter_args=(--lora-path "$TURBO_ADAPTER" --lora-backend peft)
else
  [[ -r "$MODEL/compose_receipt.json" ]] || exit 2
  unset TURBO_ADAPTER OVERLAY_ROOT
fi
[[ -r "$MODEL/$partition/model_index.json" && -r "$MODEL/$partition/transformer/model.safetensors.index.json" ]] || exit 2
for component in transformer text_encoder video_vae audio_vae tokenizer; do
  [[ -d "$MODEL/$partition/$component" ]] || { echo "Missing $component" >&2; exit 2; }
done
"$PRIVATE_PY" -I -B - "$MODEL" "$VARIANT_ID" "$partition" "$steps" "$shift" "$merges" "$PORT" "$mode" "$EXPECT_HOST" "${TURBO_ADAPTER:-}" "$PRIVATE_RUNTIME" <<'PY'
import hashlib, json, socket, sys
from pathlib import Path
model, alias, part, steps, shift, merges, port, mode, host, adapter, runtime = sys.argv[1:]
m = Path(model); a = json.loads((m/part/'model_index.json').read_text())['_minimax_h3']
if a.get('base_schedule') is not None or a.get('partition') != 'fl2va':
    raise SystemExit('wrong base partition or unexpected pinned ladder')
if mode == '--dynamic':
    f = Path(adapter); n = {4:('minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors','1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c'),8:('minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors','4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39')}
    filename, digest = n[int(steps)]
    if f.name != filename or a.get('sigma_shift_scales') != {'video':12,'audio':3}:
        raise SystemExit('wrong base shifts or runtime adapter filename')
    with f.open('rb') as h:
        if hashlib.file_digest(h,'sha256').hexdigest() != digest:
            raise SystemExit('adapter does not match release SHA')
    t = json.loads((m/'verified-tree.json').read_text())
    if (t.get('host'),t.get('verified'),t.get('objects'),t.get('bytes'),t.get('pinned_manifest_sha256')) != (host,True,81,144051182625,'27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9'):
        raise SystemExit('the exact native FL2VA base did not pass receiver verification')
    root=Path(runtime)/'omni/vllm_omni'; receipt=json.loads((Path(runtime)/'variant-dynamic-overlay.json').read_text());
    required={'entrypoints/openai/video/generation/helpers.py','diffusion/models/minimax_h3/pipeline_minimax_h3.py','diffusion/worker/diffusion_worker.py'}
    if receipt.get('scope')!='isolated_dynamic_turbo_private_only' or set(receipt.get('output',{}))!=required:
        raise SystemExit('unexpected private dynamic runtime receipt')
    for name, sha in receipt['output'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
            raise SystemExit('isolated dynamic runtime files changed')
else:
    c = json.loads((m/'compose_receipt.json').read_text()); s = c['schedule']
    if (c.get('alias') != alias or c.get('applied') is not True or c.get('merged_weights') != int(merges)
            or c.get('shards_written') != 13 or c.get('fp32_islands_copied') != 13
            or s.get('num_steps') != int(steps) or s.get('video_shift') != int(shift) or s.get('audio_shift') != 3
            or a.get('sigma_shift_scales') != {'video': int(shift), 'audio': 3}):
        raise SystemExit('wrong experimental composed identity, topology, or schedule')
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(port)))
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
export PYTHONPATH="${OVERLAY_ROOT:+$OVERLAY_ROOT:}$PRIVATE_RUNTIME/omni:$PRIVATE_RUNTIME/site:$PRIVATE_RUNTIME/compiler:$PRIVATE_RUNTIME/fa${PYTHONPATH:+:$PYTHONPATH}"
unset H3_VARIANT_ADAPTER H3_VARIANT_VAE_NAN_COMPAT
if [[ $mode == --dynamic ]]; then export H3_VARIANT_ADAPTER="$TURBO_ADAPTER"; fi
if [[ $vae_nan == 1 ]]; then
  [[ $mode == --dynamic ]] || { echo 'Scoped compatibility is only for a verified private dynamic runtime.' >&2; exit 2; }
  "$PRIVATE_PY" -I -B - "$PRIVATE_RUNTIME" "$OVERLAY_ROOT" "$EXPECT_HOST" <<'PY'
from pathlib import Path
import hashlib,json,sys
rt,o=map(Path,sys.argv[1:3]); host=sys.argv[3]
r=json.loads((rt/'variant-vae-nan-overlay.json').read_bytes()); c=json.loads((o/'exact-nan-322.json').read_bytes())
sha='425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252'
if (r.get('scope'),r.get('nan_compat_sha'),r.get('no_model_changes'))!=('isolated_stream_decode_r126_same_operator',sha,True):
    raise SystemExit('bad VAE compatibility runtime receipt')
if (c.get('host'),c.get('passed'),c.get('calls'),c.get('scope_restored'),c.get('source_sha256'))!=(host,True,24,True,sha):
    raise SystemExit('no passing same-host R126 compatibility canary; not starting')
for p,d in ((o/'runtime_overlay/nan_compat_r126.py',sha),(rt/'omni/vllm_omni'/r['module'],r['patched_pipe_sha'])):
    if p.resolve()!=p or hashlib.sha256(p.read_bytes()).hexdigest()!=d:
        raise SystemExit('reviewed video-VAE compatibility file does not match '+p.name)
PY
  export H3_VARIANT_VAE_NAN_COMPAT=1
fi
export VLLM_WORKER_MULTIPROC_METHOD=spawn TBE_PARALLEL_COMPILER=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS='ignore::SyntaxWarning,ignore::FutureWarning'
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
export GLOO_SOCKET_IFNAME=lo
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT="$rpc" VLLM_OMNI_910A_PERF="$trace"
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
if [[ $seed == 1 ]]; then
  [[ $mode == --dynamic && $EXPECT_HOST == ascend88 && $steps == 8 ]] || { echo 'R321 kernel seed is only the exact ts-88 v1.2 case.' >&2; exit 2; }
  "$PRIVATE_PY" -I -B - "$fa" "$H3_FA215_LIB" "$H3_FA215_KERNEL_DIR" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
fa, lib, dest = map(Path, sys.argv[1:])
shape='b1_h7_n15488_d128_br128_bc352_c32_k15448_v3'
old = Path('/data2/h3-variants-321-turbo8-localgloo/fa-kernels') / shape
pins = {fa:'f4252782f5e0b7c059e8466495d4f85986b8e8df6d87ba4efa6d8ccfffc3fbb1',
        lib:'bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043',
        old/(shape+'.o'):'ef3d83e7a5faec6129d3382b69dcb1b37c3130662cf10a4ecbacd560f3e43084',
        old/(shape+'.json'):'358f8444df58f5f621f11314350039b8ab7218e0f093a723911cadc7d59c09b3'}
for p,sha in pins.items():
    if p.resolve()!=p or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
        raise SystemExit('bad R321 same-host kernel or backend pin: '+p.name)
meta=json.loads((old/(shape+'.json')).read_text())
if (meta.get('blockDim'),meta.get('fa910a_key_seq_limit'),meta.get('fa910a_kernel_version'))!=(32,15448,3):
    raise SystemExit('bad R321 FA metadata')
target=dest/shape; target.mkdir(mode=0o700)
for ext in ('.json','.o'):
    with (old/(shape+ext)).open('rb') as i, (target/(shape+ext)).open('xb') as o:
        shutil.copyfileobj(i,o)
with (dest.parent/'fa-cache-seed.json').open('x') as f:
    json.dump({'scope':'same_host_r321_opt_in_not_cold', 'name':shape, 'verified_files':{str(k):v for k,v in pins.items()}},f)
print('Seeded exact R321 TIK shape:',shape,flush=True)
PY
fi
# One exact model and no offload/HSDP/quant flags. Topology is an experiment
# (TP8, USP1, encoder TP8) until measured on all ranks.
# The generic engine discovers model_index at its argument root. The native
# MiniMaxH3Pipeline recognizes an FL2VA path and resolves the parent itself.
exec "$PRIVATE_PY" -s -B -m vllm_omni.entrypoints.cli.main serve "$MODEL/$partition" --omni \
  --host 127.0.0.1 --port "$PORT" --served-model-name "$VARIANT_ID" \
  --model-class-name MiniMaxH3Pipeline --task-type "$task" --num-gpus 8 --tensor-parallel-size 8 --ulysses-degree 1 --ring 1 \
  --text-encoder-tp-size 8 --diffusion-attention-backend TORCH_SDPA \
  --vae-use-tiling --vae-use-slicing --dtype half --stage-init-timeout 1800 --init-timeout 1800 \
  --trust-remote-code "${adapter_args[@]}"  # Only the already verified local release tree is used (offline).
