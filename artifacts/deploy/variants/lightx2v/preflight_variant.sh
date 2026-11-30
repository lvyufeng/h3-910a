#!/usr/bin/env bash
# READ-ONLY preflight for one LightX2V Turbo variant.
#
# This script never starts a server, never starts a job, and never invokes the
# legacy serve profile.  It exists because delegating to
# `runtime/omni-serve-910a.sh` was unsafe: that profile defaults to DLO=1 with
# HSDP on port 9198 and `LORA_BACKEND=distill`, and it only passes `--lora-path`
# when LORA is non-empty.  A request that omits the `lora` field therefore leaves
# a statically loaded PEFT adapter *inactive*: the model would run the plain
# 49-step schedule while the caller believed it was running 4 or 8 steps.  That
# silent mismatch is exactly what this variant work must not ship.
#
# So the launch contract below is deliberately unimplemented, and preflight exits
# non-zero until every gate is satisfied for real:
#   G1 resident / no-weight-offload profile   (no DLO, no layerwise/CPU offload)
#   G2 dedicated port                          (not the native 9198)
#   G3 explicit variant ID honoured per request (never a bare default)
#   G4 verified sampler + schedule source      (base_schedule pin or runtime table)
#   G5 request carries `lora` when PEFT is static, or the weights are premerged
#
# Usage:
#   bash preflight_variant.sh --alias minimax-h3-turbo-fl2va-4-v10 \
#     --artifact /path/to/….safetensors [--model /path/to/MiniMax-H3] [--json out.json]
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON="${PYTHON:-python3}"

alias=""
artifact=""
model=""
receipt=""
while (( $# )); do
  case "$1" in
    --alias) alias=${2:?}; shift 2 ;;
    --artifact) artifact=${2:?}; shift 2 ;;
    --model) model=${2:?}; shift 2 ;;
    --json) receipt=${2:?}; shift 2 ;;
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
case "$alias" in
  minimax-h3-turbo-fl2va-4-v10|minimax-h3-turbo-fl2va-8-v12) ;;
  *) printf 'Unsupported candidate alias: %s\n' "$alias" >&2; exit 2 ;;
esac
[[ -n $artifact ]] || { printf '%s\n' 'Set --artifact to the downloaded .safetensors.' >&2; exit 2; }

# Without --json no receipt or directory is written. Resolve paths in the
# caller's directory; the Python entrypoints already locate their own modules.
artifact_args=()
if [[ -n "$receipt" ]]; then
  (set -o noclobber; : > "$receipt") || { echo 'Use a new --json path' >&2; exit 2; }
  artifact_args=(--receipt "$receipt")
fi
printf '== 1/2 artefact guard (mandatory) ==\n'
if ! "$PYTHON" "$here/inspect_artifact.py" --alias "$alias" --artifact "$artifact" "${artifact_args[@]}"; then
  printf '%s\n' 'Artefact guard failed. Do not load this file.' >&2
  exit 2
fi

printf '\n== 2/2 merge/launch audit ==\n'
audit_rc=0
if [[ -n $model ]]; then
  "$PYTHON" "$here/premerge.py" --alias "$alias" --artifact "$artifact" \
      --model "$model" || audit_rc=$?
else
  printf '%s\n' 'No --model given: base layout, projection grouping, precision exceptions and' \
    'the schedule pin cannot be audited. Treat this variant as un-audited.' >&2
  audit_rc=2
fi

cat >&2 <<'EOF'

== launch gates: NONE are implemented by this directory ==
G1 resident / no-weight-offload profile        NOT IMPLEMENTED
   The legacy serve profile enables DLO=1 and HSDP by default; a "no runtime
   CPU weight offload" variant needs its own profile, not that one.
G2 dedicated port                              NOT IMPLEMENTED
   9198 belongs to the native profile; a variant must not reuse it.
G3 explicit per-request variant ID             NOT IMPLEMENTED
   The request must name the variant, and the server must reject a request that
   names nothing rather than falling back to the base model.
G4 verified sampler + schedule source          NOT IMPLEMENTED
   Steps and flow shift are fixed by the artefact (4/6/3 or 8/12/3), but the
   distilled base_schedule still has to be pinned in FL2VA/model_index.json
   (_minimax_h3.base_schedule + sigma_shift_scales) or supplied by the runtime's
   filename-keyed table. Nothing in this directory may invent it.
G5 adapter actually active                     NOT IMPLEMENTED
   With a static PEFT adapter the request MUST carry
   `lora={"name":…,"path":…,"scale":1.0}`; omitting it silently runs the
   undistilled schedule. A premerged checkpoint has the mirror-image problem: it
   needs the schedule pin in G4.
EOF

if (( audit_rc == 0 )); then
  printf '\nAudit passed, but the launch contract above is still unimplemented.\n' >&2
else
  printf '\nAudit reported blockers; nothing may be launched.\n' >&2
fi
if [[ -n "$receipt" ]]; then printf 'Artifact receipt: %s\n' "$receipt" >&2; fi
exit 2