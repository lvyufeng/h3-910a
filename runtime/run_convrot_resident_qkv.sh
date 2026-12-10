#!/usr/bin/env bash
# Single use in controller-staged e2e20261210c33 on an actively leased ts-58.
set -euo pipefail
root=/home/h3-convrot-i8-e2e20261210c33; rt=/home/h3-variants-437-copied-runtime; sdk=/usr/local/Ascend/cann-9.2.0; py=/home/h3-variants-21-cpython-20261130/venv/bin/python
[[ $(hostname) == ascend58 && $(pwd -P) == "$root" && $(stat -c %a .) == 700 && -O . ]]
[[ $# == 0 && ${C33_GO:-} == https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7577007243 ]]
[[ ! -e launcher-started && ! -L launcher-started && ! -e receipt.json ]]
umask 077; mkdir -m 700 home tmp cache cann log extensions
( set -o noclobber; printf '%s\n' e2e20261210c33 > launcher-started )
exec env -i PATH=/usr/bin:/bin LC_ALL=C HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann" ASCEND_PROCESS_LOG_PATH="$root/log" TORCH_EXTENSIONS_DIR="$root/extensions" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TBE_PARALLEL_COMPILER=1 timeout -k 10 300 /bin/bash --noprofile --norc -c '
set -eo pipefail; source "$1/set_env.sh"; unset ASCEND_CUSTOM_OPP_PATH LD_PRELOAD ASCEND_VISIBLE_DEVICES; export ASCEND_RT_VISIBLE_DEVICES=0 PATH="${2%/*}:$PATH" PYTHONPATH="$3/site:$1/python/site-packages:$3/compiler${PYTHONPATH:+:$PYTHONPATH}"; exec "$2" -s -B run_resident_qkv.py
' c33 "$sdk" "$py" "$rt" > "$root/log/native.log" 2>&1
