"""Flat manifests for one-shot round-43 experiments (keys are not authorization)."""
PARENT='e2e20261210c50'
COMMENT='7579178688'
CORE='run_i8_micro real_qkv real_qkv_inputs qkv_i8_slab block_projections activation_lane activation910a static_weight_pack'.split()
BASE='round43_guard round43_cases _lzma'.split()
ENC='conditioning encoder_lane NPU_encoder_FP16_executed124'.split()
CASES={
 'c50':('pair_c50',300,420,BASE+['run_i8_micro','conditioning','pair_c50']),
 'c51':('c51_long',600,730,CORE+BASE+'chain_c43 real_block_c39 layer_staging fa910a conditioning packed_fl2va dit_io long_block c51_long'.split()),
 'c52':('c52_encoder_probe',180,420,BASE+['run_i8_micro']+ENC+['c52_encoder_probe']),
 'c53':('c53_encoder',600,730,BASE+['run_i8_micro']+ENC+['c52_encoder_probe','c53_encoder'])}

def parent(key):
    if key not in CASES:raise ValueError('unregistered case')
    if key in ('c112','c116','c117','c118','c119','c120','c121','c122','c123','c124'):return 'e2e20261210'+key
    if key=='c114':return 'e2e20261210c112'
    if key in ('c113','c115'):return 'e2e20261210c113'
    if key in ('c103','c109','c110','c111'):return 'e2e20261210c109'
    if key in ('c100','c102','c105','c106'):return 'e2e20261210c100'
    if key in ('c92','c95','c96','c101'):return 'e2e20261210c92'
    if key in ('c85','c86','c87','c89','c90','c91','c93','c94'):return 'e2e20261210c85'
    if key in ('c76','c77','c78','c79','c81','c82','c83','c84'):return 'e2e20261210c76'
    if key in ('c64','c68','c70','c71','c72','c73','c74','c75'):return 'e2e20261210c63'
    return 'e2e20261210c59' if key in ('c57','c58','c59','c60','c61','c62','c65','c67') else PARENT

def comment(key):
    if key=='c124':return '7648325508'
    if key=='c123':return '7612130145'
    if key=='c122':return '7593666297'
    if key=='c120':return '7593036477'
    if key=='c121':return '7592384358'
    if key=='c119':return '7590979008'
    if key=='c118':return '7590473291'
    if key=='c117':return '7590474293'
    if key=='c116':return '7589471778'
    if key=='c112':return '7589105055'
    if key=='c114':return '7590202630'
    if key=='c115':return '7588795838'
    if key=='c113':return '7588452119'
    if key=='c110':return '7587652331'
    if key=='c111':return '7587653179'
    if key=='c109':return '7587596418'
    if key=='c103':return '7587597203'
    if key=='c105':return '7586822047'
    if key=='c106':return '7586495529'
    if key=='c101':return '7585930174'
    if key=='c102':return '7586374475'
    if key=='c100':return '7586373676'
    if key=='c95':return '7585513318'
    if key=='c96':return '7585389292'
    if key=='c92':return '7585271213'
    if key in ('c93','c94'):return '7584784952'
    if key=='c91':return '7584580045'
    if key=='c89':return '7584444909'
    if key=='c90':return '7584352274'
    if key in ('c85','c86','c87'):return '7584226907'
    if key in ('c79','c81'):return '7582343517'
    if key=='c82':return '7582721294'
    if key=='c84':return '7582556348'
    if key=='c83':return '7582428427'
    if key in ('c76','c77','c78'):return '7582203851'
    if key in ('c73','c75'):return '7581560810'
    if key=='c74':return '7581443707'
    if key=='c72':return '7581357472'
    if key in ('c70','c71'):return '7581257942'
    if key in ('c64','c68'):return '7581079151'
    if key in ('c57','c59'):return '7580053496'
    if key=='c65':return '7580541203'
    if key=='c67':return '7580610050'
    if key=='c60':return '7580203515'
    if key=='c62':return '7580421901'
    if key=='c61':return '7580222399'
    if key=='c58':return '7580115664'
    if key=='c56':return '7579512146'
    return '7579320842' if key in ('c54','c55') else COMMENT
CASES['c54']=('c54_refine',300,420,CORE+BASE+'chain_c43 real_block_c39 layer_staging fa910a dit_io text_refiner c54_refine'.split())
CASES['c55']=('c55_qkv',300,420,CASES['c51'][3]+['immutable_pack_cache','host_pack_cache','fused_long_qkv','c55_qkv'])

CASES['c57']=('c57_breakdown',300,420,CASES['c55'][3]+['c57_breakdown'])
CASES['c56']=('c56_encoder',600,730,CASES['c52'][3]+['plain_tp1_encoder','c56_encoder'])

CASES['c58']=('c58_decode_fa',300,420,CORE+BASE+'chain_c43 real_block_c39 layer_staging fa910a c58_decode_fa'.split())
CASES['c59']=('c59_encoder',900,1040,list(dict.fromkeys(CASES['c56'][3]+CASES['c54'][3]+['encoder_wide_attention','wide_encoder_lane','c59_encoder'])))
CASES['c60']=('c60_padded_fa',420,550,CASES['c57'][3]+['c60_padded_fa'])
CASES['c61']=('c61_causal_gate',180,420,BASE+['run_i8_micro','conditioning','encoder_wide_attention','c61_causal_gate'])

CASES['c62']=('c62_encoder',900,1040,CASES['c59'][3]+['c61_causal_gate','c62_encoder'])

CASES['c65']=('c65_global_fa_oracle',300,420,CASES['c57'][3]+['c65_global_fa_oracle'])
CASES['c67']=('c67_encoder',600,730,CASES['c62'][3]+['c67_encoder'])

CASES['c64']=('c64_fenced_decode_fa',300,420,CASES['c58'][3]+['c64_fenced_decode_fa'])
CASES['c68']=('c68_wide_global',600,730,CASES['c65'][3]+['wide_global_attention','c68_wide_global'])

CASES['c72']=('c72_stable_reference',600,730,CASES['c68'][3]+['c72_stable_reference'])
CASES['c70']=('c70_fenced_decoder_fa',420,550,CASES['c64'][3]+['fa_plain_scratch','decode_av','vae_decode_r124','c70_fenced_decoder_fa'])
CASES['c71']=('c71_raw_primary',300,420,CASES['c65'][3]+['c58_decode_fa','c64_fenced_decode_fa','c71_raw_primary'])

CASES['c74']=('c74_tree_reference',600,730,CASES['c72'][3]+['c74_tree_reference'])

CASES['c73']=('c73_refiner_oracle',600,730,CASES['c67'][3]+['c73_refiner_oracle'])
CASES['c75']=('c75_reciprocal_fa',420,550,CASES['c71'][3]+['c75_reciprocal_fa'])

CASES['c76']=('c76_attention_roundoff',300,420,list(dict.fromkeys(CASES['c75'][3]+CASES['c74'][3]+['c76_attention_roundoff'])))
CASES['c77']=('c77_decoder_source_pin',420,550,CASES['c70'][3]+['c77_decoder_source_pin'])
CASES['c78']=('c78_short_refiner',600,730,CASES['c73'][3]+['wide_global_attention','c78_short_refiner'])

CASES['c79']=('c79_centered_fa',600,730,CASES['c76'][3]+['c79_tik_softmax','c79_centered_fa'])
CASES['c81']=('c81_deterministic_primary',420,550,CASES['c74'][3]+['c81_deterministic_primary'])
CASES['c83']=('c83_wide_decoder',420,550,CASES['c77'][3]+['wide_global_attention','c83_wide_decoder'])

CASES['c82']=('c82_small_stack',900,1040,CORE+BASE+'chain_c43 real_block_c39 long_block wide_global_attention layer_staging c82_small_stack'.split())

CASES['c84']=('c84_condition_projection',600,730,CASES['c78'][3]+['c84_condition_projection'])

CASES['c85']=('c85_compensated_short',900,1040,CASES['c82'][3]+['c85_compensated_short'])
CASES['c86']=('c86_qualified_block',300,420,CASES['c79'][3]+['c80_corrected_stack','c86_qualified_block'])
CASES['c87']=('c87_conditioning_join',600,730,CASES['c84'][3]+['c87_conditioning_join'])

CASES['c91']=('c91_stable_refiner',600,730,CASES['c87'][3]+['c91_stable_refiner'])
CASES['c90']=('c90_fast_guard',300,420,CASES['c86'][3]+['c90_tik_guard','c90_fast_guard'])
CASES['c89']=('c89_primary_join',900,1040,list(dict.fromkeys(CASES['c79'][3]+CASES['c85'][3]+['c80_corrected_stack','c89_primary_join'])))

CASES['c94']=('c94_condition_entry',600,730,CASES['c91'][3]+['c94_condition_entry'])
CASES['c93']=('c93_guard_witness',300,420,CASES['c90'][3]+['c93_guard_witness'])

CASES['c96']=('c96_real_input',900,1040,CASES['c50'][3]+['c96_real_input'])
CASES['c95']=('c95_decoder_split',420,550,CASES['c83'][3]+['c79_tik_softmax','c88_tik_decoder','c88_fused_decoder','c95_decoder_split'])
CASES['c92']=('c92_certified_domain',900,1040,CASES['c89'][3]+['c92_certified_domain'])

CASES['c101']=('c101_decoder_fast',420,550,CASES['c95'][3]+['c101_decoder_fast'])

CASES['c102']=('c102_deterministic_pair',900,1040,CASES['c96'][3]+['c102_deterministic_pair'])
CASES['c100']=('c100_tail_precision',1200,1340,CASES['c92'][3]+['c100_tail_precision'])

CASES['c103']=('c103_decoder_tile',600,730,CASES['c101'][3]+['c103_decoder_tile'])
CASES['c105']=('c105_fused_tail',600,730,CASES['c100'][3]+['c105_tik_limb','c105_fused_tail'])
CASES['c106']=('c106_audio_decoder',300,420,BASE+['run_i8_micro','decode_av','vae_decode_r124','c106_audio_decoder'])

CASES['c109']=('c109_tail_layout',600,730,CASES['c105'][3]+['c109_tail_layout'])

CASES['c111']=('c111_audio_wide',900,1040,CASES['c106'][3]+['c96_real_input','c102_deterministic_pair','c111_audio_wide'])
CASES['c110']=('c110_native_setup',120,420,['c110_native_setup','c108_native_request','run_i8_micro','_lzma'])

CASES['c113']=('c113_full_fused_dit',1500,1640,CASES['c109'][3]+['c107_confirmed_dit','c113_full_fused_dit'])

CASES['c114']=('c114_video_window',600,730,CASES['c103'][3]+['c114_video_window'])
CASES['c115']=('c115_audio_repeat',900,1040,CASES['c111'][3]+['c115_audio_repeat'])

_C112_EXTRA=['c104_true_request_front','c108_native_request','c98_sampler_trace','lane_sampler','sgl_schedule','c112_local_first_forward']
CASES['c112']=('c112_local_first_forward',1800,1940,list(dict.fromkeys(CASES['c94'][3]+CASES['c100'][3]+CASES['c102'][3]+_C112_EXTRA)))

CASES['c116']=('c116_lean_fused_guard',1500,1640,list(dict.fromkeys(CASES['c113'][3]+CASES['c93'][3]+['c97_warm_dit','c116_lean_fused_guard'])))

CASES['c117']=('c117_head_deltas',900,1040,CASES['c113'][3]+['c117_head_deltas'])
CASES['c118']=('c118_fused_pack_cache',1800,1940,list(dict.fromkeys(CASES['c113'][3]+['cached_c46','host_pack_cache','immutable_pack_cache','c118_fused_pack_cache'])))

CASES['c119']=('c119_native_update',2100,2240,CASES['c112'][3]+['c119_native_update'])

CASES['c121']=('c121_request_fused_steps',2100,2240,list(dict.fromkeys(CASES['c119'][3]+CASES['c113'][3]+['c121_request_fused_steps'])))

CASES['c120']=('c120_video_temporal',2100,2240,CASES['c114'][3]+['c120_video_temporal'])

CASES['c122']=('c122_lean_conditioning',1300,1440,CASES['c102'][3]+['c122_lean_conditioning'])

CASES['c123']=('c123_native_prefix',2100,2240,CASES['c121'][3]+['c123_native_prefix'])
_C124_EXTRA=('c124_abs_envelope','c124_readonly_site','c124_probe')
CASES['c124']=('c124_probe',2100,2240,CASES['c123'][3]+list(_C124_EXTRA))

def files(key):
    if key=='c124':return files('c123')+tuple(n+'.py' for n in _C124_EXTRA)
    if key=='c123':return files('c121')+('c123_native_prefix.py','c123-admission.json')
    if key=='c122':return files('c102')+('c122_lean_conditioning.py',)
    if key=='c121':return tuple(dict.fromkeys(files('c119')+files('c113')+('c121_request_fused_steps.py','c121-admission.json')))
    if key=='c119':return files('c112')+('c119_native_update.py','c119-admission.json')
    if key=='c117':return files('c113')+('c117_head_deltas.py','c117-admission.json')
    if key=='c118':return tuple(dict.fromkeys(files('c113')+('cached_c46.py','host_pack_cache.py','immutable_pack_cache.py','c118_fused_pack_cache.py','c118-admission.json')))
    if key=='c116':return tuple(dict.fromkeys(files('c113')+files('c93')+('c97_warm_dit.py','c116_lean_fused_guard.py','c116-admission.json')))
    if key=='c112':return tuple(dict.fromkeys(files('c94')+files('c100')+files('c102')+tuple(k+'.py' for k in _C112_EXTRA)+('c112-admission.json',)))
    names=CASES[key][3]
    if key=='c110':return tuple(n+'.py' for n in names)+('c31_close_20261210.json','native_serve_progress_20261210.json','c110-ingress.json')
    lineage=('c89','c92','c100','c105','c109','c113')
    extra=tuple(f'{name}-admission.json' for name in lineage[:lineage.index(key)+1]) if key in lineage else ()
    component = key in ('c52','c53','c56','c59','c62','c67','c70','c73','c77','c78','c83','c84','c87','c91','c94','c95','c101','c103','c106','c111','c114','c115','c120')
    return tuple(n+'.py' for n in names)+extra+(('component-identities-323.json',) if component else ())
