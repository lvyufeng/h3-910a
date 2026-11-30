#!/usr/bin/env bash
# Run source-only synthetic checks in one pre-provisioned private host root.
# No service, model, media, package install or shared driver/SDK write.
set -euo pipefail
root=${1:?usage: check_h3_variant_host.sh PRIVATE_ROOT EXPECTED_HOST DEVICES}
host=${2:?set the exact Linux hostname}
devices=${3:?set an explicit NPU list (0, 0,1,2,3, or 0,1,2,3,4,5,6,7)}
[[ $# == 3 && $(hostname) == "$host" && $(uname -m) == aarch64 && $(uname -s) == Linux ]] || {
  echo 'Incorrect host/architecture; no probe run.' >&2; exit 2;
}
[[ "$root" == /* && "$root" != / && -d "$root" && $(realpath -- "$root") == "$root" && $(stat -c %a "$root") == 700 && $(stat -c %u "$root") == "$(id -u)" ]] || {
  echo 'The expected private, owner-only preflight work directory is required.' >&2; exit 2;
}
case "$devices" in
  0) world=1 ;;
  0,1,2,3|4,5,6,7) world=4 ;;
  0,1,2,3,4,5,6,7) world=8 ;;
  *) echo 'Unsupported explicit device group' >&2; exit 2 ;;
esac
command -v npu-smi >/dev/null
# Exact devices only: never substitute a numbered 910B or 910PremiumA.
if ! npu-smi info | awk -F'|' '
  $2 ~ /^[[:space:]]*[0-9]+[[:space:]]+[[:alnum:]_]+[[:space:]]*$/ {
    v=$2; gsub(/^[[:space:]]+|[[:space:]]+$/, "", v); split(v,a,/[[:space:]]+/);
    if (a[2]!="910A" && a[2]!="910B") bad=1; else n++;
  } END {exit (bad || n!=8)}'; then
  echo 'Failed to prove an 8× exact 910A/un-numbered 910B host. Do not run.' >&2; exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
probe="$here/artifacts/deploy/variants/common/npu_probe.py"
py="$root/venv/bin/python"
[[ -x "$py" && -r "$probe" && -r /usr/local/Ascend/cann-9.2.0/set_env.sh ]]
umask 077
mkdir -p "$root/tmp" "$root/home" "$root/cache" "$root/cann-work" "$root/cann-log"
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export ASCEND_WORK_PATH="$root/cann-work" ASCEND_PROCESS_LOG_PATH="$root/cann-log"
export ASCEND_CACHE_PATH="$root/cache" ASCEND_CUSTOM_OPP_PATH="$root/cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180 TBE_PARALLEL_COMPILER=4
set +u
# shellcheck disable=SC1091
source /usr/local/Ascend/cann-9.2.0/set_env.sh
set -u
# CANN imports TBE dependencies from the venv of the process, not from a shared
# toolkit patch. Make that site dir explicit and prepend it after source.
sites=$("$py" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
[[ "$sites" == "$root/venv/"* && -d "$sites" ]]
export PYTHONPATH="$sites${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="$devices"
cd "$root"
if (( world == 1 )); then
  exec timeout --signal=TERM --kill-after=15 180 "$py" "$probe"
fi
exec timeout --signal=TERM --kill-after=30 300 "$py" -m torch.distributed.run --standalone \
  --nproc_per_node="$world" --max_restarts=0 "$probe"
