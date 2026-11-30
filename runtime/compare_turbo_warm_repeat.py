#!/usr/bin/env python3
"""Compare only decoded bytes of the two warm Turbo jobs on the original host."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import socket


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def video_diff(left,right):
    import av
    import numpy as np
    from itertools import zip_longest

    changed=0; frames=0; mse=0; max_abs=0; nvals=0
    luma_hashes=[hashlib.sha256(),hashlib.sha256()]
    with av.open(str(left),'r') as a,av.open(str(right),'r') as b:
        for f,g in zip_longest(a.decode(video=0),b.decode(video=0)):
            if f is None or g is None:raise ValueError('decoded video frame counts differ')
            x,y=(t.to_ndarray(format='gray') for t in (f,g))
            if x.shape!=y.shape or x.shape!=(480,864):raise ValueError('decoded shape differs')
            luma_hashes[0].update(x); luma_hashes[1].update(y)
            d=x.astype(np.int16)-y.astype(np.int16); max_abs=max(max_abs,int(np.abs(d).max()))
            changed+=int(np.any(d)); frames+=1
            nvals+=d.size; mse+=float(np.square(d.astype(np.float64)).sum())
    if frames!=124:raise ValueError('warm samples must both contain 124 frames')
    mse/=nvals
    return {'frames':frames,'luma_frames_differ':changed,'luma_max_abs_8bit':max_abs,'luma_mse':mse,
            'luma_psnr_db':10*math.log10(255**2/mse) if mse else None,
            'luma_content_sha256':[x.hexdigest() for x in luma_hashes]}


def pcm(path):
    import av
    import numpy as np

    blocks=[]
    with av.open(str(path),'r') as p:
        scaler=av.audio.resampler.AudioResampler(format='fltp',layout='stereo',rate=32000)
        for f in p.decode(audio=0):blocks.extend(g.to_ndarray() for g in scaler.resample(f))
        blocks.extend(g.to_ndarray() for g in scaler.resample(None))
    d=np.concatenate(blocks,axis=1)
    if not np.isfinite(d).all() or d.shape!=(2,165600):raise ValueError('expected two matched finite decoded PCM streams')
    return np.ascontiguousarray(d)


def main():
    assert os.uname().sysname=='Linux'
    h=socket.gethostname(); base,steps={'ascend58':(Path('/home'),4),'ascend88':(Path('/data2'),8)}[h]
    a,b=[base/f'h3-variants-322-warm{p}-turbo{steps}' for p in ('','-repeat')]
    for d in (a,b):
        if d.resolve()!=d or d.stat().st_uid!=os.getuid() or d.stat().st_mode&0o077:
            raise ValueError('expected previously verified private on-host clips')
    meta=[json.loads((d/'smoke-receipt.json').read_bytes()) for d in (a,b)]
    if any(m['ended']['status']!='completed' or m['probe']['sha256']!=sha(p/'smoke.mp4') for m,p in zip(meta,(a,b))):
        raise ValueError('a warm media SHA did not match its original complete receipt')
    if meta[0]['job_id']==meta[1]['job_id'] or meta[0]['model']!=meta[1]['model']:
        raise ValueError('two independent same-model warm receipts expected')
    paths=[d/'smoke.mp4' for d in (a,b)]; os.umask(0o077)
    video=video_diff(*paths); s,t=map(pcm,paths); delta=(s.astype('float64')-t)
    audio={'sample_values':s.size,'nonidentical_float32_words':int((s.view('uint32')!=t.view('uint32')).sum()),
           'abs_max_pcm':float(abs(delta).max()),'abs_rms_pcm':float(math.sqrt((delta**2).mean())),
           'pcm_sha256':[hashlib.sha256(p.tobytes()).hexdigest() for p in (s,t)]}
    info={'scope':'host_only_decoded_same_warm_input_repeat_not_quality_tolerance','host':h,'model':meta[0]['model'],
          'jobs':[m['job_id'] for m in meta],'video':video,'audio':audio,'model_precision_approved':False}
    with (b/'decoded-repeat-r322.json').open('x') as f:json.dump(info,f,sort_keys=True,indent=2)
    print(json.dumps(info,sort_keys=True),flush=True)


if __name__=='__main__':main()
