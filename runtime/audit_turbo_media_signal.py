#!/usr/bin/env python3
"""Check nontrivial video and stereo signal on the original serving host.

No samples, frames, weight payload, or media are returned; only count, entropy
and amplitude statistics. These detect silent/constant output, not aesthetics,
identity, prompt adherence, spoken words or lip/sound synchronization quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket


def audit(path, smoke):
    import av
    import numpy as np

    if not path.is_file() or path.resolve()!=path or path.stat().st_size>256*2**20:
        raise ValueError('expected a canonical, bounded MP4 from the original run')
    try: candidate=smoke['probe']; expected=smoke['expected_media']
    except KeyError as exc:raise ValueError('original smoke media validation must pass') from exc
    if smoke['ended']['status']!='completed' or expected!={'size':'864x480','frames':124,'fps':24,'audio_channels':2}:
        raise ValueError('only the completed 480p initial release smoke is admitted')
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if candidate['sha256']!=digest or candidate['bytes']!=path.stat().st_size:
        raise ValueError('not the exact retained media bytes')
    colors=[]; temporal=set(); peaks=[]
    with av.open(str(path),'r') as f:
        for i,frame in enumerate(f.decode(video=0)):
            if i in (0,24,48,72,96,123):
                img=frame.to_ndarray(format='gray')
                colors.append(float(img.std()))
                temporal.add(hashlib.sha256(img[::8,::8].tobytes()).hexdigest())
    sumsq=np.zeros(2); signal_peak=np.zeros(2); frames=0; difference=0.0; counted=0
    with av.open(str(path),'r') as f:
        resamp=av.audio.resampler.AudioResampler(format='fltp',layout='stereo',rate=32000)
        def pull(outputs):
            nonlocal sumsq,signal_peak,difference,counted,frames
            for item in outputs:
                data=item.to_ndarray()
                if data.ndim!=2 or data.shape[0]!=2 or not np.isfinite(data).all():
                    raise ValueError('decoded AAC sample contents must be finite stereo')
                frames+=1; counted+=data.shape[1]
                sumsq+=(data.astype(np.float64)**2).sum(axis=1)
                signal_peak=np.maximum(signal_peak,np.abs(data).max(axis=1))
                difference+=float(((data[0].astype(np.float64)-data[1])**2).sum())
        for frame in f.decode(audio=0):pull(resamp.resample(frame))
        pull(resamp.resample(None))
    if not counted or len(colors)!=6:raise ValueError('media decode coverage incomplete')
    rms=np.sqrt(sumsq/counted)
    delta_rms=math.sqrt(difference/counted)
    return {'scope':'retained_mp4_host_only_basic_signal_structure_not_semantic_quality','job_id':smoke['job_id'],
            'model':smoke['model'],'sha256':digest,'sampled_luma_stddev_min':min(colors),
            'unique_downsampled_video_samples':len(temporal),'sampled_frames':len(colors),
            'audio_channel_rms':rms.tolist(),'audio_channel_peak':signal_peak.tolist(),
            'audio_channel_difference_rms':delta_rms,'decoded_audio_frames':frames,'audio_samples_per_channel':counted,
            'non_silent_stereo':bool(min(rms)>1e-4),'non_identical_stereo_channels':delta_rms>1e-6,
            'moving_nonflat_video':len(temporal)>1 and min(colors)>1.0,'human_quality_verified':False}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True); a=p.parse_args()
    h=socket.gethostname(); roots={'ascend58':Path('/home/h3-variants-322-vae-turbo4'),
                                 'ascend88':Path('/data2/h3-variants-322-vae-turbo8')}
    out=a.root/'signal-audit-r322.json'
    if a.root!=roots.get(h) or a.root.resolve()!=a.root or a.root.stat().st_mode&0o077 or out.exists() or a.root.stat().st_uid!=os.getuid():
        p.error('only original private recovery run on the named test host')
    d=audit(a.root/'smoke.mp4',json.loads((a.root/'smoke-receipt.json').read_text()))
    os.umask(0o077)
    with out.open('x') as f:json.dump(d,f,sort_keys=True,indent=2)
    print(json.dumps(d,sort_keys=True),flush=True)


if __name__=='__main__':main()
