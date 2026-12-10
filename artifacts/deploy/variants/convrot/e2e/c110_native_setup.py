#!/usr/bin/env python3
"""C110 one-shot CPU-only native setup; no HTTP, model, CANN or torch_npu.

Fresh owner-private /home/h3-convrot-i8-e2e20261210c110, authorized under parent
#30:e2e20261210c109. Stage this file, c108_native_request.py, run_i8_micro.py,
c31_close_20261210.json, native_serve_progress_20261210.json, _lzma.py, and a reviewed
c110-ingress.json. The latter has exactly `ledger_relative_path` (within the
original C31 root, ends in receipt.json), `ledger_sha256` (whole original file,
NOT the archived HTTP-body hash), and `sigma_dependency_sha256` (null only if
R437 time_request imports no DMD2SigmaSchedule; otherwise reviewed whole file).
Bind all six files to an ordinary execution-gate.json; `run_id=e2e20261210c110`,
`scope=convrot_ts58_host_only_c110`, existing parent lease, fresh #30 comment.
Do not transfer the actual client ledger or PNGs. External timeout 120 s + 10 s
kill grace and >=420 s lease margin. Under a clean env use the existing venv
python `-s -B` and only `/home/h3-variants-437-copied-runtime/site` on PYTHONPATH;
set CPU guards in ENV, private HOME/TMPDIR, no SDK sourcing or inherited devices.
The staged _lzma.py supports only import on the stripped CPython; it refuses
archive operations. Write `launcher-started` with the exact C110 run ID and
newline. No CLI arguments.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import importlib
from importlib.abc import MetaPathFinder
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from types import ModuleType


RUN = 'e2e20261210c110'
PARENT = 'e2e20261210c109'
SCOPE = 'convrot_ts58_host_only_c110'
COMMENT = 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7587652331'
ROOT = Path('/home/h3-convrot-i8-'+RUN)
ORIGINAL = Path('/home/h3-convrot-i8-e2e20261210c31')
RT = Path('/home/h3-variants-437-copied-runtime')
PYTHON = Path('/home/h3-variants-21-cpython-20261130/venv')
WALL = 120
MARGIN = 420
ENV = {'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1', 'TORCH_DEVICE_BACKEND_AUTOLOAD':'0',
       'TORCH_COMPILE_DISABLE':'1', 'OMP_NUM_THREADS':'2', 'OPENBLAS_NUM_THREADS':'1'}
C108 = 'd0f4a2bdf90b8e18e37ded4c83be8630c60b57e85b767b3d490714b7be286841'
COMMON = '70d2f58bca556e66498924a902dd9a8f6e857c84d8cd763f055e7b68a25b6348'
CLOSE = 'c31_close_20261210.json'
PROGRESS = 'native_serve_progress_20261210.json'
INGRESS = 'c110-ingress.json'
PIECES = ('c110_native_setup.py','c108_native_request.py','run_i8_micro.py','_lzma.py',CLOSE,PROGRESS,INGRESS)
LZMA = '1cc4248005e91b41886c204ac52f7cd8841b89969dadea08a73fceb146764feb'
ARCHIVED = {CLOSE:'cb8b7d67f2074d64d7408cc541f4a29b1ac7536b180c401be2fbaa4e4d8dd4f8',
            PROGRESS:'82e6a5963140e24514279773b67e7468aba5aa013da8716de9362f3013545a85'}
REQUEST_PIN = '76c8a2f9bd1bb4b65bf72b4810ea3b244451f9b18f9f5ecb6769b9b79383ce9f'
DMD = 'vllm_omni.diffusion.sched.sigma_schedule'
DMD_ARCHIVE = 'f6fe37c2d62ab0ea5450b7130cfe427eb381785709a6cdadd55332322dc151c2'
DENY = ('vllm', 'vllm_omni', 'torch_npu', 'transformers', 'diffusers', 'safetensors', 'torch_accel', 'triton')


def need(ok, code):
    if not ok:
        raise ValueError(code)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def obj(raw):
    def keys(items):
        d = dict(items)
        need(len(d)==len(items), 'duplicate_json_key')
        return d
    def bad_number(_):
        raise ValueError('nonfinite_json')
    d = json.loads(raw,object_pairs_hook=keys,parse_constant=bad_number)
    need(type(d) is dict,'wrong_json_object')
    return d


def approved_path(spec, c108):
    need(set(spec)=={'ledger_relative_path','ledger_sha256','sigma_dependency_sha256'}, 'bad_ingress_config')
    a = spec['ledger_relative_path']
    need(type(a) is str and len(a)<=180 and re.fullmatch(r'(?:[A-Za-z0-9][A-Za-z0-9_.-]*/)*receipt\.json',a)
         and c108._digest(spec['ledger_sha256'])
         and spec['sigma_dependency_sha256'] in (None,DMD_ARCHIVE), 'unsealed_ingress_path_or_digests')
    return Path(a)


def collect_ingress(common, c108, spec, progress, close, base):
    relative = approved_path(spec,c108)
    raw = common.read_generated(base/relative,65536,root=base)
    need(sha(raw)==spec['ledger_sha256'],'whole_client_ledger_sha_mismatch')
    orig = obj(raw); req = orig['request']; p = progress['request']; j = close['job']
    need(orig.get('schema')=='h3.convrot.e2e_fl2va_smoke/v1' and orig.get('model')=='fl2va-native'
         and orig.get('completed') is False and orig.get('submit_status')==200
         and orig.get('job_id')==j['id']==p['job_id'] and orig.get('last_status')==j['client_ledger']['last_status_seen_by_client']
         and orig.get('error')==j['client_ledger']['error']=='poll timeout' and orig.get('wall_s')==j['client_ledger']['wall_s']
         and orig.get('request_sha256')==j['request_sha256_from_client_ledger']==c108.C31_LEDGER,
         'wrong_original_c31_client_receipt')
    need(set(req)=={'prompt','size','num_frames','fps','steps','video_shift','audio_shift','seed'}
         and req['steps']==p['num_inference_steps'] and p['prompt']==req['prompt']==c108.C31_PROMPT
         and all(req[k]==p[k] for k in ('size','num_frames','fps','video_shift','audio_shift','seed'))
         and p['keyframes']==['inputs/first.png','inputs/last.png'] and p['task']=='fl2va', 'c31_request_fields_changed')
    w,h = map(int,req['size'].split('x'))
    images={}
    for role in ('first','last'):
        png = common.read_generated(base/'inputs'/(role+'.png'),8<<20,root=base)
        need(png[:16]==b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
             and int.from_bytes(png[16:20],'big')==w and int.from_bytes(png[20:24],'big')==h,
             'wrong_c31_png_header')
        images[role]=sha(png)
    q=dict(task=p['task'],width=w,height=h,frames=req['num_frames'],fps=int(req['fps']),seed=req['seed'],
           requested_steps=req['steps'],video_shift=float(req['video_shift']),audio_shift=float(req['audio_shift']),
           prompt_sha256=sha(req['prompt'].encode()),input_files_sha256=images,
           historical_client_ledger_sha256=orig['request_sha256'],anchor_indices=[0,-1])
    c108._bind_request(q,REQUEST_PIN)
    return q


class NoAcceleratorImports(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in DENY:
            raise ImportError('c110_disallowed_runtime_import')
        return None


@contextmanager
def cpu_only():
    need(not any(n.split('.')[0] in DENY+('torch',) for n in sys.modules), 'noncold_python')
    finder=NoAcceleratorImports()
    sys.meta_path.insert(0,finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def preflight_code(name,path,raw):
    """Allow only reviewed stdlib/CPU closure, no package import side effects."""
    tree=ast.parse(raw, filename=str(path))
    imports=set()
    approved={'__future__':{'annotations'},'collections.abc':{'Sequence','Mapping'},
              'dataclasses':{'dataclass'},'typing':{'Any'},DMD:{'DMD2SigmaSchedule'}}
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            for a in node.names:
                need(a.name in {'torch','math'} and a.asname is None,'unreviewed_native_import')
                imports.add(a.name)
        elif isinstance(node,ast.ImportFrom):
            need(node.level==0 and node.module in approved
                 and all(a.name in approved[node.module] and a.asname is None for a in node.names), 'unreviewed_native_import')
            imports.add(node.module)
    need((name=='time_request.py' or DMD not in imports)
         and (name!='sigma_schedule.py' or 'torch' not in imports), 'bad_native_import_closure')
    return compile(tree,str(path),'exec',dont_inherit=True), DMD in imports


def _materialize(stack,name,path,code,dependency=None):
    need(name not in sys.modules,'unexpected_existing_native_module')
    mod=ModuleType(name); mod.__file__=str(path)
    mod.__package__=name.rpartition('.')[0]
    if dependency is not None:
        # Exact native from-import resolves only this already byte-verified module.
        # No vllm_omni parents are imported under the active tripwire.
        need(sys.modules.get(DMD) is dependency,'missing_native_sigma_dependency')
    sys.modules[name]=mod
    stack.callback(sys.modules.pop,name,None)
    exec(code,vars(mod))
    return mod


def setup_once(c108, q, spec, auth):
    from contextlib import ExitStack
    c108._permit(auth)
    expected, files = c108._audit_paths(c108.R437,c108.PACKED_TOKENS_ARCHIVE_SHA,full=False)
    compiled={n:preflight_code(n,*files[n]) for n in ('time_request.py','packed_tokens.py')}
    pin=spec['sigma_dependency_sha256']; dmd=compiled['time_request.py'][1]
    need((pin is not None)==dmd,'undeclared_or_unused_native_sigma_dependency')
    if dmd:
        helper=c108.R437.parents[1]/'sched'
        path,raw=c108._file(helper,'sigma_schedule.py',pin)
        code,uses_dmd=preflight_code('sigma_schedule.py',path,raw)
        need(not uses_dmd,'sigma_dependency_cycle')
    c108._permit(auth)
    with cpu_only(),ExitStack() as stack:
        torch=importlib.import_module('torch')
        need(str(torch.__version__)=='2.10.0+cpu' and Path(torch.__file__).resolve().is_relative_to(RT/'site/torch')
             and getattr(torch.version,'cuda',None) is None and getattr(torch.version,'hip',None) is None,
             'unexpected_cpu_torch_build_or_origin')
        c108._permit(auth)
        module=_materialize(stack,DMD,path,code) if dmd else None
        for name,(body,_) in compiled.items():
            _materialize(stack,c108.MOD+'.'+name.removesuffix('.py'),files[name][0],body,dependency=module)
        out=c108.observe_host_setup(torch, observed_request=q,request_pin=REQUEST_PIN,
                                     packed_tokens_pin=expected['packed_tokens.py'],authorized=auth)
        need(out['original_request_dispatched'] is False and out['model_loaded_here'] is False
             and out['model_forward_calls']==out['sampler_updates']==0 and out['effective_nfe'] is None,
             'setup_scope_changed')
        c108._permit(auth)
        return dict(out,sigma_dependency_sha256=pin)


def host_gate(common, raw, source_hashes):
    boot=common.BOOT.read_text().strip(); now=time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    gate=obj(raw)
    need((gate['run_id'],gate['scope'],gate['start_comment'])==(RUN,SCOPE,COMMENT),'wrong_host_case')
    w=common.checked_handoff({**gate,'run_id':PARENT},boot_id=boot,now_ns=now,
                             source_hashes=source_hashes,scope=SCOPE,run_id=PARENT,sources=PIECES)
    need(w['handoff_age_ns']<=30*common.NS and w['lease_remaining_lower_bound_ns']>=MARGIN*common.NS,'expired_host_handoff')
    deadline=now+WALL*common.NS
    def auth():
        return (common.BOOT.read_text().strip()==boot and time.clock_gettime_ns(time.CLOCK_BOOTTIME)<deadline
                and common.read_small(ROOT/'execution-gate.json',16384,private=True)==raw)
    return auth


def main():
    need(len(sys.argv)==1 and socket.gethostname()=='ascend58' and Path.cwd()==ROOT
         and Path(__file__).resolve()==ROOT/PIECES[0] and ROOT.resolve()==ROOT
         and Path(sys.prefix)==PYTHON and sys.dont_write_bytecode and sys.flags.no_user_site
         and all(os.environ.get(k)==v for k,v in ENV.items()) and os.environ.get('PYTHONPATH')==str(RT/'site')
         and not any(os.environ.get(k) for k in ('LD_PRELOAD','LD_LIBRARY_PATH','RANK','WORLD_SIZE','LOCAL_RANK',
                     'ASCEND_RT_VISIBLE_DEVICES','ASCEND_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','ASCEND_CUSTOM_OPP_PATH')),
         'wrong_private_host_only_bootstrap')
    # Bind bytes before importing either staged helper.
    for n,h in (('run_i8_micro.py',COMMON),('c108_native_request.py',C108),('_lzma.py',LZMA)):
        f=ROOT/n
        need(f.resolve()==f and f.is_file() and 0<f.stat().st_size<=131072 and sha(f.read_bytes())==h,'wrong_helper_bytes')
    import run_i8_micro as common
    need(Path(common.__file__)==ROOT/'run_i8_micro.py' and common.private_dir(ROOT)
         and all(common.private_dir(ROOT/n) and os.environ.get(k)==str(ROOT/n) for k,n in (('HOME','home'),('TMPDIR','tmp')))
         and not any(os.path.lexists(ROOT/n) for n in ('attempt.json','receipt.json'))
         and common.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(), 'nonprivate_or_consumed_run')
    pieces={n:common.read_small(ROOT/n,131072,private=True) for n in PIECES}
    hashes={n:sha(d) for n,d in pieces.items()}
    need(all(hashes[n]==h for n,h in ARCHIVED.items()),'archived_c31_receipt_drift')
    auth=host_gate(common,common.read_small(ROOT/'execution-gate.json',16384,private=True),hashes)
    need(auth(),'expired_before_attempt')
    common.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode())
    r=dict(run_id=RUN,scope=SCOPE,completed=False,phase='c31_ingress',effective_nfe=None,model_forward_calls=0)
    try:
        import c108_native_request as c108
        need(Path(c108.__file__)==ROOT/'c108_native_request.py','wrong_observer_origin')
        spec=obj(pieces[INGRESS]); q=collect_ingress(common,c108,spec,obj(pieces[PROGRESS]),obj(pieces[CLOSE]),ORIGINAL)
        r['phase']='original_cpu_setup'
        report=setup_once(c108,q,spec,auth)
        need(auth(),'expired_before_receipt')
        r.update(completed=True,phase='observed_original_setup_only',setup=report,request_sha256=REQUEST_PIN,
                 original_ledger_whole_file_sha256=spec['ledger_sha256'],source_sha256=hashes)
    except Exception as exc:
        # Avoid stderr/traceback containing original request fields or raw bytes.
        r['error_type']=type(exc).__name__
    raw=(json.dumps(r,sort_keys=True,allow_nan=False)+'\n').encode()
    need(len(raw)<=16384,'unbounded_host_receipt')
    common.write_new(ROOT/'receipt.json',raw)
    return int(not r['completed'])


if __name__=='__main__':
    raise SystemExit(main())
