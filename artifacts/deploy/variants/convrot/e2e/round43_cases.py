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

def comment(key):
    if key=='c57':return '7579694219'
    if key=='c56':return '7579512146'
    return '7579320842' if key in ('c54','c55') else COMMENT
CASES['c54']=('c54_refine',300,420,CORE+BASE+'chain_c43 real_block_c39 layer_staging fa910a dit_io text_refiner c54_refine'.split())
CASES['c55']=('c55_qkv',300,420,CASES['c51'][3]+['immutable_pack_cache','host_pack_cache','fused_long_qkv','c55_qkv'])

CASES['c57']=('c57_breakdown',300,420,CASES['c55'][3]+['c57_breakdown'])
CASES['c56']=('c56_encoder',600,730,CASES['c52'][3]+['plain_tp1_encoder','c56_encoder'])

def files(key):
    names=CASES[key][3];return tuple(n+'.py' for n in names)+(('component-identities-323.json',) if key in ('c52','c53','c56') else ())
