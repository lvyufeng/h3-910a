#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
refuse() { printf 'copy probe refused: %s\n' "$1" >&2; exit 2; }
[[ $# == 0 ]] || refuse 'no arguments'
[[ $(hostname) == ascend58 && $(uname -m) == aarch64 ]] || refuse 'exact ts-58 required'
root=$(pwd -P); [[ $root == /home/h3-convrot-i8-copy20261209c17 ]] || refuse 'wrong root'
rt=/home/h3-variants-437-copied-runtime; py=/home/h3-variants-21-cpython-20261130/venv/bin/python; sdk=/usr/local/Ascend/cann-9.2.0
umask 077
[[ -d $root && -O $root && $(stat -c '%a' $root) == 700 ]] || refuse 'root not private'
for p in "$root"/{home,tmp,cache,cann,log,extensions}; do [[ -d $p && -O $p && $(stat -c '%a' $p) == 700 ]] || refuse 'subdir not private'; done
[[ -f $root/run_copy_probe.py && $(stat -c '%a' $root/run_copy_probe.py) == 600 ]] || refuse 'missing entry'
[[ ! -e $root/launcher-started && ! -e $root/receipt.json ]] || refuse 'existing state'
[[ ${CONVROT_C06_GO:-} == yes ]] || refuse 'missing go marker'
[[ ${CONVROT_AUTHORIZATION:-} =~ ^https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[0-9]+$ ]] || refuse 'missing authorization'
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES LD_PRELOAD
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" TORCH_EXTENSIONS_DIR="$root/extensions"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 ASCEND_RT_VISIBLE_DEVICES=0
export ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann" ASCEND_PROCESS_LOG_PATH="$root/log" OMP_NUM_THREADS=2
( set -o noclobber; printf '%s\n' copy20261209c17 > $root/launcher-started ) || refuse 'intent conflict'
set +e
/usr/bin/timeout --signal=TERM --kill-after=10s 420s bash -c '
  set -eo pipefail
  source "$1/set_env.sh"
  set -u
  unset LD_PRELOAD
  export PATH="$(dirname $2):$PATH"
  export PYTHONPATH="$3/site:$1/python/site-packages:$3/compiler${PYTHONPATH:+:$PYTHONPATH}"
  cd "$4"
  exec "$2" -s -B "$4/run_copy_probe.py" --execute
' copy-env "$sdk" "$py" "$rt" "$root" > "$root/log/private-native.log" 2>&1
rc=$?
set -e
( set -o noclobber; printf '{"run_id":"copy20261209c17","exit_code":%d}\n' "$rc" > $root/launcher-result.json )
printf 'COPY_PROBE_EXIT %d\n' "$rc"
exit "$rc"
