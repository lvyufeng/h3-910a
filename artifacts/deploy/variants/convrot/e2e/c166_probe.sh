#!/usr/bin/env bash
## C166 standalone probe launcher for ts-58 card 0.
## Usage:  bash c166_probe.sh [--json PATH] [extra c166_probe.py args...]
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK=/usr/local/Ascend/cann-9.2.0
RT=/home/h3-variants-437-copied-runtime
VENV=/home/h3-variants-21-cpython-20261130/venv/bin/python

# Keep the exact environment agreed for the 910A diagnostic.
set +u
if [ -f "$SDK/set_env.sh" ]; then
    # shellcheck disable=SC1090
    source "$SDK/set_env.sh"
fi
set -u

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1
export PYTHONPATH="$HERE:$HERE/..:$RT/omni:$RT/site:$SDK/python/site-packages:$RT/compiler:$RT/fa${PYTHONPATH:+:$PYTHONPATH}"

exec "$VENV" -B "$HERE/c166_probe.py" "$@"
