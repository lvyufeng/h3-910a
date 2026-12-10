"""Opt-in FL2VA Downsample3D (line 79) guard, not a global F.pad override."""
import argparse
import json
import math
import os

PAD=(0,1,0,1,0,0)
SHAPE=(1,128,1,64,64)  # historical FP32 encode site; values below are synthetic

def _fixture(torch,shape):
    w=torch.arange(math.prod(shape),dtype=torch.int32,device='cpu')+0x3f000000
    w[:5]=torch.tensor([0,-2147483648,0x7f800000,-8388608,0x7fc00123],dtype=torch.int32,device='cpu')
    return w.view(torch.float32).reshape(shape)

def _oracle(torch,x):
    wide=torch.cat((x,x[..., -2:-1]),dim=-1)
    return torch.cat((wide,wide[..., -2:-1,:]),dim=-2)

def _check(torch,actual,expected,label):
    if actual.dtype!=expected.dtype or actual.shape!=expected.shape: raise ValueError(label+' metadata')
    a=actual.detach().cpu().contiguous().view(torch.int32); b=expected.contiguous().view(torch.int32)
    diff=int(torch.count_nonzero(a!=b))
    if diff: raise ValueError(f'{label}: {diff}/{b.numel()} words differ')
    return b.numel()

def prepare_reflect_pad910a(device):
    import torch, torch_npu as npu
    from torch.nn.functional import pad as native
    d=torch.device(device); pid=os.getpid()
    if d.type!='npu' or d.index is None or torch.npu.get_device_name(d.index)!='Ascend910A': raise ValueError('requires physical 910A NPU')
    def operand(x):
        fmt=int(npu.get_npu_format(x))
        if fmt in (0,2,30): return x
        if fmt!=32: raise ValueError(f'unprobed format {fmt}')
        y=npu.npu_format_cast(x,2)
        if int(npu.get_npu_format(y))!=2 or (y.shape,y.dtype,y.device)!=(x.shape,x.dtype,x.device): raise ValueError('format cast changed logical metadata')
        return y
    def pad(x,pad,mode='reflect'):
        if os.getpid()!=pid or x.device!=d or x.ndim!=5 or x.dtype!=torch.float32 or tuple(pad)!=PAD or mode!='reflect': raise ValueError('requires the admitted Downsample3D site')
        return native(operand(x),PAD,mode='reflect')
    cases=[]
    with torch.inference_mode(),torch.npu.device(d):
        for label,shape in [('recorded_signature',SHAPE),('noncontiguous_stress',(1,16,1,5,7))]:
            cpu=_fixture(torch,shape); x=npu.npu_format_cast(cpu.to(d),32)
            if label=='noncontiguous_stress':
                cpu,x=cpu.transpose(-1,-2),x.transpose(-1,-2)
                if x.is_contiguous(): raise ValueError('stress view not noncontiguous')
            if int(npu.get_npu_format(x))!=32: raise ValueError('source not actually format 32')
            expected=_oracle(torch,cpu); _check(torch,native(cpu,PAD,mode='reflect'),expected,'cpu reflect oracle')
            count=_check(torch,operand(x),cpu,'ND cast'); y=pad(x,PAD)
            if y.device!=d: raise ValueError('output left device')
            n=_check(torch,y,expected,'device reflect'); cases.append(dict(case=label,shape=list(x.shape),stride=list(x.stride()),source_format=32,cast_format=2,output_format=int(npu.get_npu_format(y)),input_words=count,output_words=n,word_differences=0))
    return pad,dict(passed=True,device=str(d),cases=cases,pad=PAD,scope='historical FP32 conditioning VAE site with synthetic values',current_full_encode_validated=False,site_source_sha256='3949b701e6893bd2ea070cd5b18ed8135a7c21d884290df449b1997212d65b11')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=('npu:0',),required=True); a=p.parse_args()
    try: _,r=prepare_reflect_pad910a(a.device)
    except Exception as e: print(json.dumps(dict(passed=False,error=f'{type(e).__name__}: {str(e)[:500]}')));raise SystemExit(1)
    print(json.dumps(r,sort_keys=True))
