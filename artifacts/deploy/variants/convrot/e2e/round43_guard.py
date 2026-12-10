"""Source/lease/boot binding for the C50-family single-attempt processes."""
from pathlib import Path
import json,os,socket,time
import run_i8_micro as c
import round43_cases as cases
CANN='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'

def verified(root,key):
    rid='e2e20261210'+key; scope='convrot_ts58_card0_'+key
    c.require(root==Path('/home/h3-convrot-i8-'+rid)==Path.cwd()==Path(__file__).resolve().parent and socket.gethostname()=='ascend58' and c.private_dir(root) and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0','wrong scope')
    src={n:c.digest(c.read_small(root/n,131072,private=True)) for n in cases.files(key)};path=root/'execution-gate.json';raw=c.read_small(path,16384,private=True);g=json.loads(raw);now=time.clock_gettime_ns(time.CLOCK_BOOTTIME);boot=c.BOOT.read_text().strip();seconds,margin=cases.CASES[key][1:3];url='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+cases.comment(key)
    c.require((g['scope'],g['run_id'],g['start_comment'],g['lease']['note'])==(scope,rid,url,'#30:'+cases.parent(key)),'wrong experiment binding');c.require(g['bridge_sha256']==c.BRIDGE_SHA==c.digest(c.read_small(c.BRIDGE,4<<20)) and g['cann_env_sha256']==CANN==c.digest(c.read_small((c.SDK/'set_env.sh').resolve(),131072)),'changed runtime')
    w=c.checked_handoff({**g,'run_id':cases.parent(key)},boot_id=boot,now_ns=now,source_hashes=src,scope=scope,run_id=cases.parent(key),sources=tuple(src));c.require(w['handoff_age_ns']<=30*10**9 and w['lease_remaining_lower_bound_ns']>=margin*10**9,'handoff expired');deadline=min(now+seconds*10**9,now+w['lease_remaining_lower_bound_ns']-110*10**9)
    def auth():return c.BOOT.read_text().strip()==boot and now<=time.clock_gettime_ns(time.CLOCK_BOOTTIME)<deadline and c.read_small(path,16384,private=True)==raw and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0'
    return auth
