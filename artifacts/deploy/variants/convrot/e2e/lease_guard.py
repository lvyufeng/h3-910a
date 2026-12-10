"""Target-only lease handoff checks for subordinate C44/C45 on C43 lease.
Uses unmodified common.checked_handoff to verify the *actual lease parent* and
validates the child id, scope, source list and registration separately. The
callback rechecks the boot/file and minimum remaining time, not a new grant.
"""
import json
import os
from pathlib import Path
import socket
import time
import run_i8_micro as common

PARENT='e2e20261210c43'
BASE='run_i8_micro real_qkv real_qkv_inputs qkv_i8_slab block_projections activation_lane activation910a static_weight_pack'.split()
C44=BASE+['lease_guard','dit_io']
C45=C44+['chain_c43','layer_staging','real_block_c39','fa910a','coupled_c45']
ORIGIN='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'
CANN='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'

def guard(root, key, scope, comment, names, margin):
    rid='e2e20261210'+key; root=Path(root); path=root/'execution-gate.json'
    common.require(root==Path('/home/h3-convrot-i8-'+rid)==Path.cwd()==Path(__file__).resolve().parent and common.private_dir(root) and socket.gethostname()=='ascend58' and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0','wrong_root_or_card')
    raw=common.read_small(path,16384,private=True); data=json.loads(raw); now=time.clock_gettime_ns(time.CLOCK_BOOTTIME); boot=common.BOOT.read_text().strip(); src={s+'.py':common.digest(common.read_small(root/(s+'.py'),131072,private=True)) for s in names}
    common.require(data['run_id']==rid and data['scope']==scope and data['start_comment']==ORIGIN+comment and data['lease']['note']=='#30:'+PARENT,'wrong_child_or_lease'); common.require(data['cann_env_sha256']==CANN==common.digest(common.read_small((common.SDK/'set_env.sh').resolve(),131072)) and data['bridge_sha256']==common.BRIDGE_SHA==common.digest(common.read_small(common.BRIDGE,4<<20)),'sdk_or_bridge')
    checked=common.checked_handoff({**data,'run_id':PARENT},boot_id=boot,now_ns=now,source_hashes=src,scope=scope,run_id=PARENT,sources=tuple(src)); common.require(checked['handoff_age_ns']<=30*10**9 and checked['lease_remaining_lower_bound_ns']>=margin*10**9,'insufficient_start_budget'); deadline=now+checked['lease_remaining_lower_bound_ns']; stamp=common.stamp(path.lstat())
    def valid():
        current=time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        return common.BOOT.read_text().strip()==boot and now<=current<deadline-30*10**9 and common.stamp(path.lstat())==stamp and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0'
    return valid

def c44_guard(root):return guard(root,'c44','convrot_ts58_card0_dit_io','7578324941',C44,420)
def c49_guard(root):return guard(root,'c49','convrot_ts58_card0_verified_pair','7578921632',C44+['condition_c49','conditioning','packed_fl2va','_lzma'],420)
def c48_guard(root):return guard(root,'c48','convrot_ts58_card0_immutable_transients','7578789188',BASE+['chain_c43','layer_staging','real_block_c39','fa910a','host_pack_cache','lease_guard','cached_c46','immutable_pack_cache','immutable_c48'],730)
def c47_guard(root):return guard(root,'c47','convrot_ts58_card0_conditioning','7578696187',['lease_guard','run_i8_micro','_lzma','condition_c47','conditioning'],420)
def c46_guard(root):return guard(root,'c46','convrot_ts58_card0_cached_transients','7578593244',BASE+['chain_c43','layer_staging','real_block_c39','fa910a','host_pack_cache','lease_guard','cached_c46'],730)
def c45_guard(root):return guard(root,'c45','convrot_ts58_card0_coupled_forward','7578526030',C45,730)
