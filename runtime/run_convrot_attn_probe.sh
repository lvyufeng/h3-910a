#!/usr/bin/env bash
# C04seg: full-attention segment probe on ts-58/card 0. No model weights.
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
refuse() { printf 'attn probe refused: %s\n' "$1" >&2; exit 2; }
[[ $# == 0 ]] || refuse 'no arguments'
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend58 ]] || refuse 'exact ts-58 required'
root=$(pwd -P)
[[ $root == /home/h3-convrot-i8-seg20261208c04e ]] || refuse 'wrong private root'
rt=/home/h3-variants-437-copied-runtime
py=/home/h3-variants-21-cpython-20261130/venv/bin/python
sdk=/usr/local/Ascend/cann-9.2.0
umask 077
[[ -d $root && -O $root && ! -L $root && $(stat -c '%a' $root) == 700 ]] || refuse 'root not private'
[[ -f $root/run_attention_probe.py && $(stat -c '%a' $root/run_attention_probe.py) == 600 ]] || refuse 'missing entry'
[[ ! -e $root/launcher-started && ! -e $root/receipt.json ]] || refuse 'existing state'
[[ ${CONVROT_C04_GO:-} == yes ]] || refuse 'missing explicit go marker'
[[ ${CONVROT_AUTHORIZATION:-} =~ ^https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[0-9]+$ ]] || refuse 'missing authorization'
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES LD_PRELOAD
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export TORCH_EXTENSIONS_DIR="$root/extensions" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export ASCEND_RT_VISIBLE_DEVICES=0 ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann"
export ASCEND_PROCESS_LOG_PATH="$root/log" OMP_NUM_THREADS=2
( set -o noclobber; printf '%s\n' seg20261208c04e > $root/launcher-started ) || refuse 'intent conflict'
set +e
/usr/bin/timeout --signal=TERM --kill-after=10s 300s bash -c '
  set -eo pipefail
  sdk=$1; py=$2; rt=$3; root=$4
  source "$sdk/set_env.sh"
  set -u
  unset LD_PRELOAD
  export PATH="${py%/*}:$PATH"
  export PYTHONPATH="$rt/site:$sdk/python/site-packages:$rt/compiler${PYTHONPATH:+:$PYTHONPATH}"
  cd "$root"
  exec "$py" -s -B "$root/run_attention_probe.py" --execute
' probe-env "$sdk" "$py" "$rt" "$root" > "$root/log/private-native.log" 2>&1
rc=$?
set -e
( set -o noclobber; printf '{"run_id":"seg20261208c04e","exit_code":%d}\n' "$rc" > $root/launcher-result.json )
printf 'ATTN_PROBE_EXIT %d\n' "$rc"
exit "$rc"
