"""C136 long-lease, clock, boot and source guard for the one registered ts-58 run.

Same bindings as round43_guard.verified (scope, gate bytes, source hashes,
target boot id, boottime, ts-58 dormant lease, SDK hash and bridge hash) with
this case's registration and the explicitly approved 480-minute lease.  No
authority is created here: the live lease and execution-gate.json do that.
"""
from datetime import datetime, timedelta
from pathlib import Path
import json
import os
import socket
import time

if __package__:
    from .. import run_i8_micro as c
    from . import c136_cases as cases
else:
    import run_i8_micro as c
    import c136_cases as cases

CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
GATE_KEYS = {'scope', 'run_id', 'start_comment', 'project_in_progress_verified', 'lease', 'clock',
             'sources', 'cann_env_sha256', 'bridge_sha256'}


def _handoff(value, *, boot_id, now_ns, source_hashes, scope, run_id, sources):
    # Identical to run_i8_micro.checked_handoff except the approved long TTL.
    c.require(type(value) is dict and set(value) == GATE_KEYS, 'bad_gate_keys')
    c.require((value['scope'], value['run_id']) == (scope, run_id)
              and value['project_in_progress_verified'] is True, 'wrong_scope_or_project')
    c.require(isinstance(value['start_comment'], str)
              and c.ISSUE_COMMENT.fullmatch(value['start_comment']), 'wrong_issue_binding')
    c.require(set(source_hashes) == set(sources) and value['sources'] == source_hashes,
              'source_pin_mismatch')
    c.require(value['bridge_sha256'] == c.BRIDGE_SHA and isinstance(value['cann_env_sha256'], str)
              and c.HEX.fullmatch(value['cann_env_sha256']), 'bad_sdk_or_bridge_pin')
    lease, clock = value['lease'], value['clock']
    c.require(type(lease) is dict and set(lease) == {'host', 'pool', 'claimed_at', 'expires_at', 'note'}
              and (lease['host'], lease['pool'], lease['note']) == ('ts-58', 'dormant', '#30:' + run_id),
              'wrong_lease')
    c.require(type(clock) is dict
              and set(clock) == {'controller_verified_at', 'target_boot_id', 'target_boottime_ns'}
              and type(boot_id) is str and c.BOOT_ID.fullmatch(boot_id)
              and clock['target_boot_id'] == boot_id
              and type(now_ns) is int and type(clock['target_boottime_ns']) is int,
              'wrong_target_clock')
    anchor = clock['target_boottime_ns']
    age = now_ns - anchor
    c.require(anchor >= 0 and 0 <= age <= 90 * c.NS, 'expired_or_future_handoff')
    try:
        a, b, now = (datetime.fromisoformat(v) for v in
                     (lease['claimed_at'], lease['expires_at'], clock['controller_verified_at']))
    except (TypeError, ValueError) as exc:
        raise c.Stop('bad_lease_timestamps') from exc
    c.require(all(t.utcoffset() == timedelta(0) for t in (a, b, now))
              and b - a == timedelta(minutes=cases.LEASE_MINUTES) and a <= now < b,
              'inactive_or_wrong_ttl')
    remaining = (b - now) // timedelta(microseconds=1) * 1000 - age
    c.require(remaining >= 420 * c.NS, 'insufficient_lease_time')
    return {'handoff_age_ns': age, 'lease_remaining_lower_bound_ns': remaining}


def verified(root, key):
    rid = 'e2e20261210' + key
    scope = 'convrot_ts58_card0_' + key
    c.require(root == Path('/home/h3-convrot-i8-' + rid) == Path.cwd() == Path(__file__).resolve().parent
              and socket.gethostname() == 'ascend58' and c.private_dir(root)
              and os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '0', 'wrong scope')
    src = {n: c.digest(c.read_small(root / n, 131072, private=True)) for n in cases.manifest()}
    path = root / 'execution-gate.json'
    raw = c.read_small(path, 16384, private=True)
    g = json.loads(raw)
    now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    boot = c.BOOT.read_text().strip()
    seconds, margin = cases.SECONDS, cases.MARGIN
    url = 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + cases.comment()
    c.require((g['scope'], g['run_id'], g['start_comment'], g['lease']['note'])
              == (scope, rid, url, '#30:' + cases.parent()), 'wrong experiment binding')
    c.require(g['bridge_sha256'] == c.BRIDGE_SHA == c.digest(c.read_small(c.BRIDGE, 4 << 20))
              and g['cann_env_sha256'] == CANN
              == c.digest(c.read_small((c.SDK / 'set_env.sh').resolve(), 131072)),
              'changed runtime')
    w = _handoff({**g, 'run_id': cases.parent()}, boot_id=boot, now_ns=now, source_hashes=src,
                 scope=scope, run_id=cases.parent(), sources=tuple(src))
    c.require(w['handoff_age_ns'] <= 30 * 10**9
              and w['lease_remaining_lower_bound_ns'] >= margin * 10**9, 'handoff expired')
    deadline = min(now + seconds * 10**9, now + w['lease_remaining_lower_bound_ns'] - 110 * 10**9)

    def auth():
        return (c.BOOT.read_text().strip() == boot
                and now <= time.clock_gettime_ns(time.CLOCK_BOOTTIME) < deadline
                and c.read_small(path, 16384, private=True) == raw
                and os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '0')
    return auth
