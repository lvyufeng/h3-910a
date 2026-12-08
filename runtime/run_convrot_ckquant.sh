#!/usr/bin/env bash
# #30 C02, exactly one isolated run on the authorized ts-58 slot.
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
if [[ $# == 1 && $1 == --help ]]; then
  printf '%s\n' 'Block-0 QKV under the published 4090 contracts (C02): #30, ts-58/card 0, 300 s + 10 s. One real weight, host reference quantiser and epilogue, no model forward, service, or retry.'
  exit 0
fi
refuse() { printf 'ConvRot C02 refused: %s\n' "$1" >&2; exit 2; }
[[ $# == 0 ]] || refuse 'only the fixed diagnostic is supported'
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend58 ]] || refuse 'exact ts-58 required'
root=$(pwd -P)
[[ $root == /home/h3-convrot-i8-ckquant20261208c02 ]] || refuse 'wrong private run directory'
rt=/home/h3-variants-437-copied-runtime
pyroot=/home/h3-variants-21-cpython-20261130
py=$pyroot/venv/bin/python
sdk=/usr/local/Ascend/cann-9.2.0
umask 077
private_dir() { [[ -d $1 && ! -L $1 && -O $1 && $(realpath -- "$1") == "$1" && $(stat -c '%a' -- "$1") == 700 ]]; }
for p in "$root" "$root"/{home,tmp,cache,cann,log,extensions} "$rt"; do
  private_dir "$p" || refuse 'private directories must be canonical, owned, and 0700'
done
for p in "$rt"/{site,compiler,fa}; do
  [[ -d $p && -O $p && ! -L $p && $(realpath -- "$p") == "$p" ]] || refuse 'expected pre-staged directories'
done
for name in run_convrot_ckquant.sh run_ckquant.py ck_activation_contract.py ck_epilogue_contract.py \
            ck_projection_model.py run_real_qkv.py real_qkv.py real_qkv_inputs.py run_qkv_slab.py \
            run_i8_micro.py qkv_i8_slab.py qkv_i8_fixture.py execution-gate.json; do
  p="$root/$name"
  [[ -f $p && -O $p && ! -L $p && $(stat -c '%a' -- "$p") == 600 ]] || refuse 'missing owner-private pinned input'
done
for name in launcher-started launcher-result.json attempt.json receipt.json private-error.txt build-qkv; do
  [[ ! -e $root/$name && ! -L $root/$name ]] || refuse 'existing state; reconcile, never replay'
done
for name in RANK LOCAL_RANK WORLD_SIZE ASCEND_CUSTOM_OPP_PATH LD_PRELOAD; do
  [[ -z ${!name:-} ]] || refuse 'unexpected inherited worker or SDK state'
done
[[ -x $py && $(realpath -- "$py") == "$pyroot/"* && -r $sdk/set_env.sh ]] || refuse 'missing exact existing Python or CANN'
[[ ${CONVROT_ADMIT_UNTIL_NS:-} =~ ^[0-9]{1,19}$ ]] || refuse 'missing bounded handoff deadline'
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES
unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH LD_PRELOAD
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann" ASCEND_PROCESS_LOG_PATH="$root/log"
export TORCH_EXTENSIONS_DIR="$root/extensions"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TBE_PARALLEL_COMPILER=1
export ASCEND_RT_VISIBLE_DEVICES=0
# Persist intent before entering any native runtime. Retain it even on refusal.
( set -o noclobber; printf '%s\n' ckquant20261208c02 > launcher-started ) || refuse 'conflicting launch intent'
begin=$SECONDS
set +e
/usr/bin/timeout --signal=TERM --kill-after=10s 300s /bin/bash --noprofile --norc -c '
  set -eo pipefail
  sdk=$1; py=$2; rt=$3; root=$4
  source "$sdk/set_env.sh"
  set -u
  unset LD_PRELOAD ASCEND_VISIBLE_DEVICES ASCEND_CUSTOM_OPP_PATH
  export ASCEND_RT_VISIBLE_DEVICES=0
  export PATH="${py%/*}:$PATH"
  export PYTHONPATH="$rt/site:$sdk/python/site-packages:$rt/compiler${PYTHONPATH:+:$PYTHONPATH}"
  exec "$py" -s -B "$root/run_ckquant.py" --diagnostic-only
' convrot-ckcont-env "$sdk" "$py" "$rt" "$root" > "$root/log/private-native.log" 2>&1
rc=$?
set -e
expired=false
if [[ $rc == 124 || $rc == 137 ]]; then expired=true; fi
# Private raw output stays on the target. The caller uses the read-only auditor.
( set -o noclobber; printf '{"schema":"h3.convrot.integer_launcher_result/v1","run_id":"ckquant20261208c02","exit_code":%d,"wall_s":%d,"timeout_marker":%s,"no_replay":true}\n' \
    "$rc" "$((SECONDS - begin))" "$expired" > "$root/launcher-result.json" )
printf 'CONVROT_C02_ONE_ATTEMPT_EXIT %d\n' "$rc"
exit "$rc"