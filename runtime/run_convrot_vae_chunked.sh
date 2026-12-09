#!/usr/bin/env bash
# C06: single-card video VAE decode probe on ts-58/card 0.
set -euo pipefail
export PATH=/usr/bin:/bin
export LC_ALL=C
refuse() { printf 'VAE probe refused: %s\n' "$1" >&2; exit 2; }
[[ $# == 0 ]] || refuse 'no arguments'
[[ $(uname -s) == Linux && $(uname -m) == aarch64 && $(hostname) == ascend58 ]] || refuse 'exact ts-58 required'
root=$(pwd -P)
[[ $root == /home/h3-convrot-i8-vae20261209c10 ]] || refuse 'wrong private root'
rt=/home/h3-variants-437-copied-runtime
extra=/home/h3-variants-324-pika-runtime/site
py=/home/h3-variants-21-cpython-20261130/venv/bin/python
sdk=/usr/local/Ascend/cann-9.2.0
umask 077
[[ -d $root && -O $root && ! -L $root && $(stat -c '%a' $root) == 700 ]] || refuse 'root not private'
for p in "$root"/{home,tmp,cache,cann,log,extensions}; do
  [[ -d $p && -O $p && ! -L $p && $(stat -c '%a' $p) == 700 ]] || refuse 'subdir not private'
done
[[ -f $root/run_vae_probe_chunked.py && $(stat -c '%a' $root/run_vae_probe_chunked.py) == 600 ]] || refuse 'entry not staged'
[[ ! -e $root/launcher-started && ! -e $root/receipt.json ]] || refuse 'existing state'
[[ ${CONVROT_C06_GO:-} == yes ]] || refuse 'missing explicit go marker'
[[ ${CONVROT_AUTHORIZATION:-} =~ ^https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[0-9]+$ ]] || refuse 'missing authorization'
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES LD_PRELOAD
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export TORCH_EXTENSIONS_DIR="$root/extensions" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export ASCEND_RT_VISIBLE_DEVICES=0 ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann"
export ASCEND_PROCESS_LOG_PATH="$root/log" OMP_NUM_THREADS=4
( set -o noclobber; printf '%s\n' vae20261209c10 > $root/launcher-started ) || refuse 'intent conflict'
set +e
/usr/bin/timeout --signal=TERM --kill-after=20s 1800s bash -c '
  set -eo pipefail
  sdk=$1; py=$2; rt=$3; extra=$4; root=$5
  source "$sdk/set_env.sh"
  set -u
  unset LD_PRELOAD
  export PATH="${py%/*}:$PATH"
  export PYTHONPATH="$rt/site:$sdk/python/site-packages:$rt/compiler:$rt/fa:$extra${PYTHONPATH:+:$PYTHONPATH}"
  cd "$root"
  exec "$py" -s -B "$root/run_vae_probe_chunked.py" --execute
' vae-env "$sdk" "$py" "$rt" "$extra" "$root" > "$root/log/private-native.log" 2>&1
rc=$?
set -e
( set -o noclobber; printf '{"run_id":"vae20261209c10","exit_code":%d}\n' "$rc" > $root/launcher-result.json )
printf 'VAE_PROBE_EXIT %d\n' "$rc"
exit "$rc"
