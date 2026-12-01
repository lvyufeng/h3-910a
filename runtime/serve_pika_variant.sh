#!/usr/bin/env bash
# Opt-in Pika original T2VA-on-FL2VA experiment, not a production service.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
  printf '%s\n' 'Serve one isolated Pika original 6-step T2VA candidate on ascend58 loopback 28480.' \
    'Prepare the private worker with pika_request_hook.prepare_private first (no automatic edits).' \
    'Require H3_ACK_PIKA_FP16_CANDIDATE=1; no Ref2VA, reference upload, or runtime CPU offload.'
  exit 0
fi
[[ $# == 0 && $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend58 ]] || exit 2
[[ ${H3_ACK_PIKA_FP16_CANDIDATE:-} == 1 ]] || { echo 'FP16 Pika adapter is an explicit candidate, not BF16/F32 equivalence.' >&2; exit 2; }
b=/home
rt="$b/h3-variants-324-pika-runtime"
pkg="$b/h3-variants-324-pika-control/pika"
run="$b/h3-variants-324-pika-run"
port=28480
retry=${PIKA_AFTER_WORKER_ENUM_FAILURE:-0}
case "$retry" in
  0) ;;
  1) pkg="$b/h3-variants-324-pika-enum-control/pika"
     run="$b/h3-variants-324-pika-enum-run"
     port=28482 ;;
  2) pkg="$b/h3-variants-324-pika-rows-control/pika"
     run="$b/h3-variants-324-pika-rows-run"
     port=28483 ;;
  *) exit 2 ;;
esac
model="$b/h3-variants-437-fl2va-source"
p="$b/h3-variants-21-cpython-20261130/venv/bin/python"
[[ -x $p && $(realpath -- "$p") == "$b"/h3-variants-21-cpython-20261130/* && ! -e $run && ! -L $run ]] || exit 2
cap=${PIKA_RPC_TIMEOUT_S:-2300}
[[ $cap =~ ^[0-9]{3,4}$ ]] && (( cap >= 600 && cap <= 4400 )) || exit 2
"$p" -I -S -B - "$rt" "$pkg" "$model" "$port" "$retry" <<'PY'
from pathlib import Path
import hashlib,json,os,socket,sys
rt,pkg,model=map(Path,sys.argv[1:4]); port, retry=map(int,sys.argv[4:]);
if retry==1:
    prior=Path('/home/h3-variants-324-pika-run'); ctl=prior.with_name('h3-variants-324-pika-control'); buf=(ctl/'serve.log').read_text(errors='replace')
    if not prior.is_dir() or (prior/'submission-attempted.json').exists() or 'POST /v1/videos' in buf or buf.count("'str' object has no attribute 'value'")<8:
        raise ValueError('need the terminal eight-rank backend enum failure before any request')
elif retry==2:
    prior=Path('/home/h3-variants-324-pika-enum-run'); ctl=prior.with_name('h3-variants-324-pika-enum-control'); buf=(ctl/'serve.log').read_text(errors='replace')
    old=json.loads((prior/'smoke-receipt.json').read_bytes()); bound=json.loads((prior/'all-ranks-adapter-verified.json').read_bytes())
    if (old.get('job_id'),old.get('ended',{}).get('status'))!=('video_gen_00ec48dde9a148bc9b17b754823b4c17','failed') \
       or 'initial target video rows 1 != branch target rows 14985' not in old['ended']['error']['message'] \
       or len(bound)!=8 or buf.count('POST /v1/videos')!=1:
        raise ValueError('need exact terminal wrong-shape original, not an uncertain replay')
if retry:
    for f in Path('/proc').glob('[0-9]*/cwd'):
        try: wd=Path(os.readlink(f))
        except OSError: continue
        if wd==prior or prior in wd.parents:raise ValueError('prior isolated workers did not exit')
for p in (rt,pkg,model):
    if p.resolve()!=p or not p.is_dir() or p.stat().st_uid!=os.getuid() or p.stat().st_mode&0o077:
        raise ValueError('canonical private owner-controlled runtime and weights required')
r=json.loads((rt/'pika-private-runtime.json').read_bytes()); t=json.loads((model/'verified-tree.json').read_bytes())
if (r.get('profile'),r.get('scope'),r.get('served'),r.get('source_runtime_modified'))!=('pika-h3-flex-fl2va-6','private_pika_t2va_fp16_candidate_fp32_latents_not_ref2va',False,False):
    raise ValueError('wrong independent Pika preparation receipt')
if (t.get('host'),t.get('verified'),t.get('objects'),t.get('bytes'),t.get('pinned_manifest_sha256'))!=('ascend58',True,81,144051182625,'27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9'):
    raise ValueError('only the already verified official FL2VA base')
files=r['modified_runtime_sources']; native=rt/'omni/vllm_omni'; prep=Path('/home/h3-variants-322-vae-control/exact-nan-322.json')
if files!={'diffusion/worker/diffusion_worker.py':'f81697a7c4300b0a872963ae79836ef30435e6146d64bc9a75f3881164b13525',
           'entrypoints/openai/video/generation/helpers.py':'145129bc709bf5b7f3a5346caac5e91856e2ef20693a5cf3f54a56205bd7b783'}:
    raise ValueError('wrong pinned private runtime outputs')
pins={**{native/n:d for n,d in files.items()},
      native/'diffusion/models/minimax_h3/pipeline_minimax_h3.py':'f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473',
      native/'diffusion/lora/manager.py':'14d41a6e58edd7fbafdcbf835b19e9b90acb087fc533ec506ab8b3fe43192328',
      pkg/'pika_private_nan.py':'425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252',
      prep:r['nan_proof_sha256']}
for path,digest in pins.items():
    if path.resolve()!=path or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('runtime or proof drift: '+path.name)
with socket.socket() as s:s.bind(('127.0.0.1',port))
PY
umask 077
mkdir -m 700 -- "$run"
cd "$run"
mkdir -m 700 -- home tmp cann log fa-kernels
export HOME="$run/home" TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/home/cache"
export ASCEND_PROCESS_LOG_PATH="$run/log" ASCEND_WORK_PATH="$run/cann"
unset H3_VARIANT_ID H3_VARIANT_ADAPTER H3_SINGULARITY_PROFILE H3_REF_CACHE_DIR H3_910A_HWR_ROOT HWR_ROOT OFFLOAD_CONFIG QUANT LORA PYTHONPATH PYTHONHOME LD_PRELOAD
unset H3_DLO_ENABLE H3_ENABLE_CPU_OFFLOAD H3_ENABLE_LAYERWISE_OFFLOAD VLLM_OMNI_ENABLE_CPU_OFFLOAD VLLM_OMNI_ENABLE_LAYERWISE_OFFLOAD
set +u
# shellcheck disable=SC1091
source /usr/local/Ascend/cann-9.2.0/set_env.sh
set -u
py_bin=$(dirname "$p")
export PATH="$py_bin:$PATH" PYTHONPATH="$pkg:$rt/omni:$rt/site:$rt/compiler:$rt/fa${PYTHONPATH:+:$PYTHONPATH}"
export H3_PIKA_PRIVATE_PROFILE=pika-h3-flex-fl2va-6 H3_PIKA_NATIVE_SIXSTEP=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn TBE_PARALLEL_COMPILER=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS='ignore::SyntaxWarning,ignore::FutureWarning'
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
export GLOO_SOCKET_IFNAME=lo HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT="$cap" HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=900
export VLLM_OMNI_910A_FLASH_ATTN=1 VLLM_OMNI_910A_FP16_SEQ=1 VLLM_OMNI_910A_TE_DTYPE=fp16
export VLLM_OMNI_910A_TEXT_HF_MATH=1 VLLM_OMNI_910A_NO_FUSED_ACT=1 VLLM_OMNI_910A_NO_FUSED_NORM=1
export H3_FA215_PKG="$rt/fa" H3_FA215_LIB="$rt/fa/libfa910a.so" H3_FA215_KERNEL_DIR="$run/fa-kernels"
export H3_FA_FORCE_PAD=128 H3_FA_BR_CAP=128 H3_FA_BC_CAP=384 H3_FA_TRIM_Q_LIMIT=41792
export H3_FORCE_STREAM_DECODE=1 H3_FREE_COND_BEFORE_DECODE=1
libgomp=("$rt"/site/sentencepiece.libs/libgomp-*.so.1.0.0)
if [[ ${#libgomp[@]} == 1 && -r ${libgomp[0]} ]]; then export LD_PRELOAD=${libgomp[0]}; fi
exec "$p" -s -B -m vllm_omni.entrypoints.cli.main serve "$model/FL2VA" --omni \
  --host 127.0.0.1 --port "$port" --served-model-name pika-h3-flex-fl2va-6 \
  --model-class-name MiniMaxH3Pipeline --task-type fl2va --num-gpus 8 \
  --tensor-parallel-size 8 --ulysses-degree 1 --ring 1 --text-encoder-tp-size 8 \
  --diffusion-attention-backend TORCH_SDPA --lora-backend peft \
  --vae-use-tiling --vae-use-slicing --dtype half --stage-init-timeout 1800 --init-timeout 1800 --trust-remote-code
