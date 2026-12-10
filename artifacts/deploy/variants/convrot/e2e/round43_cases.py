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
    return 'e2e20261210c59' if key in ('c57','c58','c59','c60','c61','c62','c65','c67') else PARENT

def comment(key):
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

def files(key):
    names=CASES[key][3];return tuple(n+'.py' for n in names)+(('component-identities-323.json',) if key in ('c52','c53','c56','c59','c62','c67') else ())
