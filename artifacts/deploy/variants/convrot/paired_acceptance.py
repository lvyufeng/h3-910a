"""Fail-closed scorer for the final eight-lane acceptance gate.

Two paired run manifests (one per side) go in; a single verdict comes out. The
gate is exactly the one in the brief: identical inputs, seeds, media geometry,
step schedule and effective NFE; eight physical devices each running one
independent lane with eight simultaneous requests, prewarmed; quality not worse;
failures and OOM not worse; qualified clips per hour ratio >= 1.00; submit-to-
complete P95 ratio <= 1.00. Everything is arithmetic over the manifests, so the
same scorer can be run before any GPU/NPU time is booked to see what evidence a
run would have to produce.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math

SIDES = ('ascend910a', 'rtx4090')
REQUIRED_STAGES = ('encode_text', 'denoise', 'decode_video', 'decode_audio')
MIN_QUALIFIED_CLIPS = 40
LANES = 8
P95 = Fraction(95, 100)


class GateError(ValueError):
    """A manifest that cannot even be scored, with a constant code."""


def _require(condition, code):
    if not condition:
        raise GateError(code)


def _number(value, code):
    _require(isinstance(value, (int, float, Fraction)) and not isinstance(value, bool), code)
    _require(math.isfinite(value), code)
    return Fraction(value)


def nearest_rank_p95(samples):
    """P95 by the nearest-rank method: the ceil(0.95 n)-th smallest sample."""
    values = sorted(_number(value, 'bad_latency') for value in samples)
    _require(len(values) == len(samples), 'bad_latency')
    _require(values, 'no_latency_samples')
    rank = max(1, math.ceil(P95 * len(values)))
    return values[rank - 1]


def validate_manifest(manifest, side):
    """Shape and type checks that do not depend on the other side."""
    _require(isinstance(manifest, dict), 'manifest_not_object')
    _require(manifest.get('schema') == 'h3.convrot.paired_run/v1', 'wrong_schema')
    _require(manifest.get('side') == side, 'wrong_side')
    _require(isinstance(manifest.get('bucket'), str) and manifest['bucket'], 'missing_bucket')
    identity = manifest.get('identity')
    _require(isinstance(identity, dict), 'missing_identity')
    for key in ('inputs_sha256', 'seed', 'steps', 'effective_nfe', 'dit_sha256',
                'precision_config_sha256', 'sampler_config_sha256'):
        _require(key in identity, 'identity_missing:' + key)
    geometry = identity.get('geometry')
    _require(isinstance(geometry, dict) and
             {'width', 'height', 'frames', 'fps'} <= set(geometry), 'identity_missing:geometry')
    _require(manifest.get('lanes') == LANES, 'lanes_not_eight')
    devices = manifest.get('devices')
    _require(isinstance(devices, list) and len(devices) == LANES and
             len({str(device) for device in devices}) == LANES, 'devices_not_eight_distinct')
    _require(manifest.get('prewarmed') is True, 'not_prewarmed')
    concurrency = manifest.get('concurrency')
    _require(isinstance(concurrency, dict) and concurrency.get('max_in_flight') == LANES and
             concurrency.get('all_lanes_overlap') is True, 'not_eight_concurrent')
    _require(isinstance(manifest.get('clips'), list) and manifest['clips'], 'no_clips')
    _require(_number(manifest.get('window_s'), 'missing_window') > 0, 'missing_window')
    for field in ('failures', 'oom'):
        _require(isinstance(manifest.get(field), int) and manifest[field] >= 0,
                 'bad_' + field)
    for clip in manifest['clips']:
        _require(isinstance(clip, dict), 'clip_not_object')
        for key in ('id', 'submit_ns', 'complete_ns', 'qualified', 'stages',
                    'denoise_steps', 'cache_hit', 'quality_passed'):
            _require(key in clip, 'clip_missing:' + str(clip.get('id')) + ':' + key)
        _require(isinstance(clip['id'], str) and clip['id'], 'clip_without_id')
        submit = _number(clip['submit_ns'], 'bad_submit')
        complete = _number(clip['complete_ns'], 'bad_complete')
        _require(complete > submit, 'complete_before_submit')
        _require(isinstance(clip['qualified'], bool), 'bad_qualified_flag')
        _require(isinstance(clip['quality_passed'], bool), 'bad_quality_flag')
        _require(isinstance(clip['cache_hit'], bool), 'bad_cache_flag')
        _require(clip['cache_hit'] is False, 'cache_hit_in_clip')
        _require(isinstance(clip['stages'], list) and
                 list(clip['stages']) == list(REQUIRED_STAGES), 'stages_incomplete')
        _require(isinstance(clip['denoise_steps'], int), 'bad_denoise_steps')
        _require(clip['denoise_steps'] == identity['effective_nfe'], 'nfe_mismatch')


def side_metrics(manifest):
    """Clips per hour, qualified count and submit-to-complete P95 for one side."""
    latencies = []
    qualified = 0
    for clip in manifest['clips']:
        latencies.append(Fraction(int(clip['complete_ns']) - int(clip['submit_ns']), 10 ** 9))
        if clip['qualified'] and clip['quality_passed'] and not clip['cache_hit']:
            qualified += 1
    window = _number(manifest['window_s'], 'missing_window')
    return {
        'clips': len(manifest['clips']),
        'qualified_clips': qualified,
        'window_s': float(window),
        'qualified_clips_per_hour': float(Fraction(qualified * 3600) / window),
        'p95_submit_to_complete_s': float(nearest_rank_p95(latencies)),
        'failures': manifest['failures'],
        'oom': manifest['oom'],
    }


def score(candidate, reference):
    """Score the 910A manifest against the 4090 manifest. Fail closed."""
    validate_manifest(candidate, 'ascend910a')
    validate_manifest(reference, 'rtx4090')
    _require(candidate['bucket'] == reference['bucket'], 'bucket_mismatch')
    _require(candidate['identity'] == reference['identity'], 'identity_mismatch')
    _require(set(map(str, candidate['devices'])) != set(map(str, reference['devices'])),
             'same_devices_both_sides')
    candidate_metrics = side_metrics(candidate)
    reference_metrics = side_metrics(reference)
    reasons = []
    for side, metrics in (('ascend910a', candidate_metrics), ('rtx4090', reference_metrics)):
        if metrics['qualified_clips'] < MIN_QUALIFIED_CLIPS:
            reasons.append(side + ':fewer_than_40_qualified_clips')
    if candidate_metrics['failures'] > reference_metrics['failures']:
        reasons.append('more_failures_than_reference')
    if candidate_metrics['oom'] > reference_metrics['oom']:
        reasons.append('more_oom_than_reference')
    rate_ratio = (Fraction(candidate_metrics['qualified_clips_per_hour']) /
                  Fraction(reference_metrics['qualified_clips_per_hour'])
                  if reference_metrics['qualified_clips_per_hour'] > 0 else None)
    p95_ratio = (Fraction(candidate_metrics['p95_submit_to_complete_s']) /
                 Fraction(reference_metrics['p95_submit_to_complete_s'])
                 if reference_metrics['p95_submit_to_complete_s'] > 0 else None)
    if rate_ratio is None:
        reasons.append('reference_rate_zero')
    elif rate_ratio < Fraction(1):
        reasons.append('rate_ratio_below_one')
    if p95_ratio is None:
        reasons.append('reference_p95_zero')
    elif p95_ratio > Fraction(1):
        reasons.append('p95_ratio_above_one')
    return {
        'schema': 'h3.convrot.paired_verdict/v1',
        'bucket': candidate['bucket'],
        'accepted': not reasons,
        'reasons': reasons,
        'candidate': candidate_metrics,
        'reference': reference_metrics,
        'ratios': {'qualified_clips_per_hour': None if rate_ratio is None else float(rate_ratio),
                   'p95_submit_to_complete': None if p95_ratio is None else float(p95_ratio)},
        'gate': {'min_qualified_clips_per_side': MIN_QUALIFIED_CLIPS,
                 'lanes': LANES, 'rate_ratio_at_least': 1.0, 'p95_ratio_at_most': 1.0,
                 'requires_identical_identity': True, 'requires_eight_distinct_devices': True,
                 'p95_method': 'nearest-rank ceil(0.95n)-th smallest submit-to-complete latency',
                 'qualified_clip': 'quality passed, no failure, no cache hit, full four stages'},
        'definitions': {
            'qualified_clips_per_hour': 'qualified clips * 3600 / measurement window seconds',
            'submit_to_complete': 'complete_ns - submit_ns for every clip, qualified or not',
            'failures': 'declared per side; a clip with a failure is never qualified',
        },
    }


def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=argparse.FileType('r'))
    parser.add_argument('reference', type=argparse.FileType('r'))
    arguments = parser.parse_args(argv)
    verdict = score(json.load(arguments.candidate), json.load(arguments.reference))
    print(json.dumps(verdict, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0 if verdict['accepted'] else 1


if __name__ == '__main__':
    import sys
    sys.exit(main(sys.argv[1:]))