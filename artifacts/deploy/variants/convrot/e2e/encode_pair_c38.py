"""One private ts-58/card0 conditioning VAE encode; does not start an engine.
Inputs are the C31 pair, not a claim they match ts-133's parity fixtures.
Install only process-local per-instance hooks on the encoder, leaving model
sources/checkpoints, module class definitions, and global torch F.pad alone.
"""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

ROOT=Path('/home/h3-convrot-i8-e2e20261210c38')
COMP=Path('/home/h3-variants-437-fl2va-source/FL2VA/video_vae')
IMAGES=Path('/home/h3-convrot-i8-e2e20261210c31/inputs')
PINS={'first':'b9c48c56738f24b8983a8ec0cc3fb9bb752ddc2aa83844192e37fc17015df478','last':'7cbd7719bdbef445382a6dee1be6cd47b44ba29df9bd36fa7bec0dc08f0042ff'}
CFG='3edd2cdd1ebc823c868be55ef917e1b3b8a398fde4d3150dae44a3bf05d9f627'
CNN='3949b701e6893bd2ea070cd5b18ed8135a7c21d884290df449b1997212d65b11'
CONV='b3adee35f27e5d372543242aa86ce5e0138f13b794b6c81f919001e3e2346723'

def main():
    assert socket.gethostname()=='ascend58' and ROOT==Path.cwd()==Path(__file__).resolve().parent and ROOT.stat().st_mode & 0o777==0o700 and ROOT.stat().st_uid==os.geteuid() and os.environ['ASCEND_RT_VISIBLE_DEVICES']=='0'
    assert not (ROOT/'receipt.json').exists() and (ROOT/'launcher-started').read_text().strip()=='e2e20261210c38'
    r=dict(run_id=ROOT.name.split('i8-')[1],completed=False,scope='C31 first/last synthetic PNG via real FP32 FL2VA encode_image; not an end-to-end AV or 4090 comparison',cases=[],phase='load_pinned_runtime',hooks={},casts={})
    vae=None; handles=[]
    try:
        import torch, torch_npu
        from PIL import Image
        from reflect_pad910a import prepare_reflect_pad910a
        from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE
        assert (str(torch.__version__),str(torch_npu.__version__))==('2.10.0+cpu','2.10.0.post7') and torch.npu.device_count()==1
        dev=torch.device('npu:0'); torch.npu.set_device(dev); assert torch.npu.get_device_name(0)=='Ascend910A' and not torch.distributed.is_initialized(); torch.npu.matmul.allow_hf32=False; torch.npu.conv.allow_hf32=False;torch.npu.set_compile_mode(jit_compile=False)
        assert sha256((COMP/'config.json').read_bytes()).hexdigest()==CFG
        r['phase']='load_encoder';t=perf_counter()
        vae=MiniMaxH3VideoVAE(str(COMP),device=dev,load_device=torch.device('cpu'),encode_only=True,trust_remote_code=True)
        pp=list(vae.parameters()); assert pp and all(v.dtype==torch.float32 for v in pp) and not hasattr(vae.model,'decoder'); r['cpu_load_s']=perf_counter()-t; r['parameter_bytes']=sum(v.nbytes for v in pp)
        source=lambda obj:sha256(Path(inspect.getfile(type(obj))).read_bytes()).hexdigest()
        with torch.inference_mode():
            r['phase']='format_gate';_,r['format_gate']=prepare_reflect_pad910a(dev)
            def resolve(name):
                def prehook(module,args):
                    x,=args; assert x.device==dev and x.dtype==torch.float32 and x.ndim==5
                    fmt=int(torch_npu.get_npu_format(x)); assert fmt in (0,2,30,32)
                    r['hooks'][name]=r['hooks'].get(name,0)+1
                    if fmt==32:
                        r['casts'][name]=r['casts'].get(name,0)+1
                        y=torch_npu.npu_format_cast(x,2); assert int(torch_npu.get_npu_format(y))==2 and (y.dtype,y.shape,y.device)==(x.dtype,x.shape,x.device)
                        return (y,)
                return prehook
            for m in vae.model.encoder.modules():
                if type(m).__name__=='Downsample3D' and m.space_stride==2 and m.pad_mode=='reflect' and not m.conv.spatial_parallel:
                    assert source(m)==CNN;handles.append(m.register_forward_pre_hook(resolve('downsample')))
                elif type(m).__name__=='SpatialParallelConv3d' and getattr(m,'pad_mode',None)=='reflect' and not m.spatial_parallel:
                    assert source(m)==CONV;handles.append(m.register_forward_pre_hook(resolve('conv')))
            assert handles;r['installed_hooks']=len(handles);r['phase']='stage_encoder';t=perf_counter();vae.encoder_component.load_to_device();torch.npu.synchronize();r['h2d_and_sync_s']=perf_counter()-t
            torch.npu.reset_peak_memory_stats(0)
            for key in ('first','last','first'):
                r['phase']='encode_'+key; p=IMAGES/(key+'.png'); assert sha256(p.read_bytes()).hexdigest()==PINS[key]
                with Image.open(p) as im:
                    rgb=im.convert('RGB');assert rgb.size==(800,448); t=perf_counter();rows=vae.encode_image(rgb);torch.npu.synchronize();elapsed=perf_counter()-t
                assert rows.shape==(350,96) and rows.dtype==torch.float32 and rows.device.type=='cpu' and bool(torch.isfinite(rows).all()); digest=sha256(rows.contiguous().numpy().tobytes()).hexdigest();r['cases'].append(dict(image=key,input_sha256=PINS[key],latent_sha256=digest,encode_s=elapsed,shape=list(rows.shape),dtype=str(rows.dtype),finite=True))
            assert r['cases'][0]['latent_sha256']==r['cases'][2]['latent_sha256']!=r['cases'][1]['latent_sha256'] and r['casts'].get('downsample',0)>0
            r.update(peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0),phase='complete',completed=True)
    except Exception as e:
        import traceback
        r.update(error_type=type(e).__name__,error=str(e)[:600],location=' > '.join(z.name+':'+str(z.lineno) for z in traceback.extract_tb(e.__traceback__)[-7:]))
        with (ROOT/'private-error.txt').open('x') as f: f.write(traceback.format_exc()[-10000:])
    finally:
        for h in handles: h.remove()
        if vae is not None:
            try: vae.encoder_component.offload_to_cpu()
            except Exception as e: r.update(cleanup_error=type(e).__name__,completed=False)
        with (ROOT/'receipt.json').open('x') as f:json.dump(r,f,indent=2,sort_keys=True)
    return int(not r['completed'])

if __name__=='__main__':sys.exit(main())
