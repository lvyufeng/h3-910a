#!/bin/bash
# C140 post-run read-back: fetch gate, receipt, all fifty walks/steps and the
# optional published clip, then run the offline C140 review. Never launches.
set -eu
cd /home/lvyufeng/Project/h3-910a/.agents/worktrees/dsh-f6ba9715-28a0/artifacts/deploy/variants/convrot/e2e
R=ts58_c140_20261210.json
ROOT=/home/h3-convrot-i8-e2e20261210c140
D=c140_readback_20261224
for _ in $(seq 1 156); do
  [ -f "$R" ] && break
  sleep 5
done
echo "receipt_present=$([ -f "$R" ] && echo yes || echo no) at $(date -u +%H:%M:%SZ)"
mkdir -m 700 -p "$D"
if [ -f "$R" ]; then
  # One SSH round-trip enumerates the bounded regular files, one tar stream
  # pulls them; every byte is later covered by the receipt/walk/step pins.
  LIST=$(ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && for f in execution-gate.json attempt.json private-error.txt clip.mp4 \$(for i in \$(seq 0 49); do echo walk-\$i.json complete-step-\$i.json; done); do if test -f \"\$f\" && test ! -L \"\$f\"; then echo \"\$f\"; else echo \"missing \$f\" >&2; fi; done" 2>/dev/null)
  echo "remote files: $(printf '%s\n' "$LIST" | grep -c . || true)"
  printf '%s\n' "$LIST" | grep '^missing ' || true
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && tar -czf - \$(for f in execution-gate.json attempt.json private-error.txt clip.mp4 \$(for i in \$(seq 0 49); do echo walk-\$i.json complete-step-\$i.json; done); do test -f \"\$f\" && test ! -L \"\$f\" && printf '%s ' \"\$f\"; done)" | tar -C "$D" --no-same-owner --no-same-permissions -xzf -
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && if test -f log/native.log && test ! -L log/native.log && test \$(stat -c %s log/native.log) -lt 8388608; then /bin/cat log/native.log; fi" > "$D/native.log" || true
  ls -l "$D" | head -20
  sha256sum "$D"/execution-gate.json "$D"/walk-*.json "$D"/complete-step-*.json "$D"/clip.mp4 2>/dev/null || true
  sha256sum "$R"
  PYTHONPATH="$PWD:$PWD/.." python3 -B -S - <<'PY'
import hashlib, json, pathlib
D = pathlib.Path('c140_readback_20261224')
import c140_receipt as v
gate = (D / 'execution-gate.json').read_bytes()
receipt = pathlib.Path('ts58_c140_20261210.json').read_bytes()
walks = [(D / f'walk-{i}.json').read_bytes() for i in range(50)]
steps = [(D / f'complete-step-{i}.json').read_bytes() for i in range(50)]
pin = lambda b: hashlib.sha256(b).hexdigest()
clip = D / 'clip.mp4'
summary = v.validate(gate, receipt, walks, steps, gate_pin=pin(gate), receipt_pin=pin(receipt),
                     clip_path=clip if clip.is_file() else None)
print('VALIDATED', json.dumps(summary, sort_keys=True))
PY
else
  echo '--- remote log tail ---'
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && tail -c 20000 log/native.log" | tail -60
fi
echo "readback done $(date -u +%H:%M:%SZ)"
