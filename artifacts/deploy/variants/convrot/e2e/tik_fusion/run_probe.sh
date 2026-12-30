#!/usr/bin/env bash
# One-command launcher for the fused activation TIK probe on ts-58 card 0.
#
#   ./run_probe.sh [--root DIR] [--reps 7] ...
#
# Environment (overridable): SDK, RT, PY, H3_ACT_TIK_DEVICE.
# The pinned interpreter/venv and copied runtime are the ones used by the
# C149/C160 runs; the wrapper only sets environment variables for this process.
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SDK="${SDK:-/usr/local/Ascend/cann-9.2.0}"
RT="${RT:-/home/h3-variants-437-copied-runtime}"
PY="${PY:-/home/h3-variants-21-cpython-20261130/venv/bin/python}"

export ASCEND_RT_VISIBLE_DEVICES="${H3_ACT_TIK_DEVICE:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# shellcheck disable=SC1090
source "$SDK/set_env.sh"
set -u

export PYTHONPATH="$RT/omni:$RT/site:$SDK/python/site-packages:$RT/compiler:$RT/fa${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" -B "$HERE/probe_activation_tik.py" "$@"
