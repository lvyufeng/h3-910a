"""Summarize a completed C140 read-back after the offline validator accepts it.

Usage (from the e2e directory): python3 -B -S c140_report.py
Reads c140_readback_20261224/ and ts58_c140_20261210.json, never launches or
contacts the target. Prints one JSON document for the Issue/final report.
"""
import hashlib
import json
from pathlib import Path
import statistics

import c140_receipt as v


def main():
    here = Path(__file__).resolve().parent
    readback = here / 'c140_readback_20261224'
    receipt_path = here / 'ts58_c140_20261210.json'
    gate_raw = (readback / 'execution-gate.json').read_bytes()
    receipt_raw = receipt_path.read_bytes()
    walk_raws = [(readback / f'walk-{i}.json').read_bytes() for i in range(50)]
    step_raws = [(readback / f'complete-step-{i}.json').read_bytes() for i in range(50)]
    clip = readback / 'clip.mp4'
    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    summary = v.validate(
        gate_raw, receipt_raw, walk_raws, step_raws,
        gate_pin=sha(gate_raw), receipt_pin=sha(receipt_raw),
        clip_path=clip if clip.is_file() else None)
    r = json.loads(receipt_raw)
    walks = [json.loads(raw) for raw in walk_raws]
    steps = [json.loads(raw) for raw in step_raws]
    per_step = []
    for i, (walk, step) in enumerate(zip(walks, steps, strict=True)):
        by = {}
        for z in walk['layers']:
            by.setdefault(z['backend'], []).append(z['audit_s'])
        per_step.append(dict(
            index=i, wall_audited_s=walk['wall_audited_s'],
            backbone_s=walk['backbone_including_oracles_s'],
            input_and_scratch_s=walk['input_and_scratch_s'], heads_s=walk['heads_s'],
            repack_s=step['audited_update_repack_s'],
            layer_audit_s=round(sum(z['audit_s'] for z in walk['layers']), 3),
            backends={k: len(x) for k, x in by.items()},
            median_layer_s=round(statistics.median([
                z['audit_s'] for z in walk['layers'] if z['backend'] == 'sealed-C109-dual-limb']), 3)
            if 'sealed-C109-dual-limb' in by else None,
            update={k: dict(changed=x['changed'], max_abs=x['max_abs'],
                            max_normalized=x['max_normalized'])
                    for k, x in step['native_update'].items()}))
    walls = [z['wall_audited_s'] for z in walks]
    refined_by_step = {}
    for site in r['refined_sites']:
        refined_by_step.setdefault(site['step'], []).append(site)
    accounts = dict(
        fa_prebuild_s=r['fa_prebuild_s'], producer_s=r['producer_s'],
        native_front_s=r['native_front_s'], store_setup_s=r['store_setup_s'],
        store_exit_s=r['store_exit_s'],
        sum_repack_s=round(sum(z['audited_update_repack_s'] for z in steps), 3),
        sum_walk_s=round(sum(walls), 3),
        walk_min_s=round(min(walls), 3), walk_median_s=round(statistics.median(walls), 3),
        walk_max_s=round(max(walls), 3),
        steps0_3_s=[round(walls[i], 3) for i in range(4)],
        c109_steps_median_s=round(statistics.median(walls[4:]), 3),
    )
    accounts['measured_sum_s'] = round(
        accounts['fa_prebuild_s'] + accounts['producer_s'] + accounts['native_front_s']
        + accounts['store_setup_s'] + accounts['store_exit_s']
        + accounts['sum_repack_s'] + accounts['sum_walk_s'], 3)
    out = dict(
        run_id=r['run_id'],
        gate_sha=summary['gate_sha'], receipt_sha=summary['receipt_sha'],
        clip_sha=summary['clip_sha'], clip_bytes=summary['clip_bytes'],
        wall_s=r['wall_s'], accounts=accounts,
        fa_prebuild=r['fa_prebuild'], store=dict(
            final_fills=r['final_fills'], total_step_h2d_bytes=r['total_step_h2d_bytes'],
            total_int8_launches=r['total_int8_launches'], store_closed=r['store_closed']),
        native_tables=dict(video=r['native_tables']['video']['sha256'],
                           audio=r['native_tables']['audio']['sha256']),
        refined_sites=r['refined_sites'], refined_count_by_step=refined_by_step,
        c135_refined_sites=r['c135_refined_sites'],
        per_step=per_step, decode=dict(
            schema=r['decode']['schema'], fa=r['decode']['fa'],
            video_autocast=r['decode']['video_autocast'],
            audio_autocast=r['decode']['audio_autocast'],
            audio_conv_routing=r['decode']['audio_conv_routing'],
            parameter_storage=r['decode']['parameter_storage'],
            acl_precision_mode_observed=r['decode']['acl_precision_mode_observed'],
            per_op_precision_verified=r['decode']['per_op_precision_verified'],
            production_admitted=r['decode']['production_admitted'],
            stages=r['decode']['stages']),
        media=r['media'],
        checks=dict(completed=r['completed'], full_clip=r['full_clip'],
                    generation_nfe=r['generation_nfe'],
                    completed_clips=r['completed_clips'],
                    production_admitted=r['production_admitted'],
                    cuda_compared=r['cuda_compared'],
                    disposition=r['disposition'],
                    store_closed=r['store_closed'], store_open_count=r['store_open_count'],
                    head_load_count=r['head_load_count'],
                    sealed_attention_handles=r['sealed_attention_handles'],
                    integer_registrations=r['integer_registrations'],
                    process_math_modes_restored=r['runtime']['process_math_modes_restored'],
                    av_codec_preflight=r['av_codec_preflight'],
                    vae_component_preflight=r['vae_component_preflight']))
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
