#!/usr/bin/env bash
# Single-operator experiment, not the Larry endpoint. Run on the leased host.
set -euo pipefail

if [[ $# == 1 && $1 == --help ]]; then
  printf '%s\n' \
    'run_larry_audio_projection_probe.sh: isolated Conv1d diagnostic on ts-58 card 0.' \
    'Requires a fresh ts-58 lease, a verified #28/Project handoff, and a NEW private directory.' \
    'Reuses only the pre-staged Python, torch/torch_npu and CANN; no service, download or build.' \
    'A timeout or lost reply is not permission to replay; reconcile attempt.json and receipt.json.'
  exit 0
fi

refuse() { printf 'Larry audio diagnostic refused: %s\n' "$1" >&2; exit 2; }
[[ $# == 0 ]] || refuse 'only --help or the fixed experiment are supported'
export PATH=/usr/bin:/bin
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend58 ]] || refuse 'exact leased Linux/aarch64 ts-58 required'

root=$(pwd -P)
stage=/home
runtime="$stage/h3-variants-437-copied-runtime"
python_stage="$stage/h3-variants-21-cpython-20261130"
venv="$python_stage/venv"
py="$venv/bin/python"
cann=/usr/local/Ascend/cann-9.2.0/set_env.sh
runner="$root/larry_audio_projection_probe.py"
[[ ${root%/*} == "$stage" && ${root##*/} =~ ^h3-larry-audio-probe-[a-z0-9]{8,32}$ ]] || refuse 'wrong private experiment directory'

private_dir() {
  local path=$1 mode
  [[ -d $path && -O $path && ! -L $path && $(realpath -- "$path") == "$path" ]] || return 1
  mode=$(stat -c '%a' -- "$path") || return 1
  [[ $mode =~ ^[0-7]{3,4}$ ]] && (( (8#$mode & 8#077) == 0 ))
}
for path in "$root" "$root"/{home,tmp,cache,cann,log,extensions} "$runtime"; do
  private_dir "$path" || refuse 'canonical owner-private directories required'
done
for path in "$runner" "$root/larry_audio_probe_contract.py" "$root/execution-gate.json"; do
  [[ -f $path && -O $path && ! -L $path ]] || refuse 'missing or redirected runner, contract or verified handoff'
done
for path in "$root"/{attempt,receipt,private-error}.json; do
  [[ ! -e $path && ! -L $path ]] || refuse 'existing experiment evidence; reconcile instead of replaying'
done
[[ -x $py && $(realpath -- "$py") == "$python_stage"/* ]] || refuse 'missing exact staged Python'
for component in site compiler; do
  path="$runtime/$component"
  [[ -d $path && -O $path && $(realpath -- "$path") == "$path" ]] || refuse "missing canonical staged $component"
done
[[ -f $cann && -r $cann ]] || refuse 'missing fixed CANN environment'
for name in RANK LOCAL_RANK WORLD_SIZE H3_LARRY_OMNI_STARTUP H3_VARIANT_ID; do
  [[ -z ${!name:-} ]] || refuse 'run outside an existing worker or service environment'
done

umask 077
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH
unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH ASCEND_CUSTOM_OPP_PATH
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann" ASCEND_PROCESS_LOG_PATH="$root/log"
export TORCH_EXTENSIONS_DIR="$root/extensions"
# PATH starts at the system utilities; keep only paths added by this CANN script.
set +u
# shellcheck disable=SC1090
source "$cann"
set -euo pipefail
export PATH="$venv/bin:$PATH"
# CANN/GE needs the pre-staged compiler Python dependencies (e.g. decorator)
# during device initialization, even with no JIT warmup or model import.
export PYTHONPATH="$runtime/site:$runtime/compiler${PYTHONPATH:+:$PYTHONPATH}"
unset ASCEND_VISIBLE_DEVICES LD_PRELOAD
export ASCEND_RT_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
# The runner verifies the approval and live-lease handoff BEFORE touching the
# checkpoint or importing a device backend. This wrapper cannot grant approval.
# 180+10 s is below the runner's minimum remaining lease time (300 s).
exec /usr/bin/timeout --signal=TERM --kill-after=10s 180s "$py" -s -B "$runner" --diagnostic-only
