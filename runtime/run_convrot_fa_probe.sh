#!/usr/bin/env bash
# C05: TBE flash-attention segment probe on ts-58/card 0.
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
refuse() { printf 'FA probe refused: %s\n' "$1" >&2; exit 2; }
[[ $# == 0 ]] || refuse 'no arguments'
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend58 ]] || refuse 'exact ts-58 required'
root=$(pwd -P)
[[ $root == /home/h3-convrot-i8-fa20261209c05f ]] || refuse 'wrong private root'
rt=/home/h3-variants-437-copied-runtime
py=/home/h3-variants-21-cpython-20261130/venv/bin/python
sdk=/usr/local/Ascend/cann-9.2.0
umask 077
[[ -d $root && -O $root && ! -L $root && $(stat -c '%a' $root) == 700 ]] || refuse 'root not private'
for p in "$root"/{home,tmp,cache,cann,log,extensions}; do
  [[ -d $p && -O $p && ! -L $p && $(stat -c '%a' $p) == 700 ]] || refuse 'subdir not private'
done
for name in run_fa_probe.py fa910a.py flash_attention_fwd_v1.py run_convrot_fa_probe.sh; do
  p="$root/$name"
  [[ -f $p && -O $p && ! -L $p && $(stat -c '%a' $p) == 600 ]] || refuse 'missing pinned input'
done
[[ ! -e $root/launcher-started && ! -e $root/receipt.json ]] || refuse 'existing state'
[[ ${CONVROT_C05_GO:-} == yes ]] || refuse 'missing explicit go marker'
[[ ${CONVROT_AUTHORIZATION:-} =~ ^https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[0-9]+$ ]] || refuse 'missing authorization'
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES LD_PRELOAD
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export TORCH_EXTENSIONS_DIR="$root/extensions" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export ASCEND_RT_VISIBLE_DEVICES=0 ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann"
export ASCEND_PROCESS_LOG_PATH="$root/log" OMP_NUM_THREADS=2 VLLM_OMNI_910A_PERF=1
( set -o noclobber; printf '%s\n' fa20261209c05f > $root/launcher-started ) || refuse 'intent conflict'
set +e
/usr/bin/timeout --signal=TERM --kill-after=15s 600s bash -c '
  set -eo pipefail
  sdk=$1; py=$2; rt=$3; root=$4
  source "$sdk/set_env.sh"
  set -u
  unset LD_PRELOAD
  export PATH="${py%/*}:$PATH"
  export PYTHONPATH="$rt/site:$sdk/python/site-packages:$rt/compiler:$rt/fa${PYTHONPATH:+:$PYTHONPATH}"
  cd "$root"
  exec "$py" -s -B "$root/run_fa_probe.py" --execute
' fa-env "$sdk" "$py" "$rt" "$root" > "$root/log/private-native.log" 2>&1
rc=$?
set -e
( set -o noclobber; printf '{"run_id":"fa20261209c05f","exit_code":%d}\n' "$rc" > $root/launcher-result.json )
printf 'FA_PROBE_EXIT %d\n' "$rc"
exit "$rc"
