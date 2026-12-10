"""C53: single, gated 910A native FP16 Qwen run after the exact C52 receipt.
No retries, accelerator substitutions, persistent activations or performance-parity claim.
"""
import os
if __package__:
    from .c52_encoder_probe import CAPS,invoke,need
else:
    from c52_encoder_probe import CAPS,invoke,need


def run(torch,lane,auth,r):
    need(os.environ.get('VLLM_OMNI_910A_TE_DTYPE')=='fp16' and os.environ.get('VLLM_OMNI_910A_TEXT_HF_MATH')=='1','private FP16 encoder env not configured')
    r['scope']='single native FP16 diagnostic using original encoder shards, explicit FP32 tiled causal attention, C31 images and frozen prompt; no CUDA comparison, DiT or clip'
    out,tags,info=lane.run_c31_hidden(authorize=auth,diagnostic_fp16=True,**CAPS)
    r['encoder']=info;need(info['cuda_compared'] is False and info['production_admitted'] is False and info['header_only'] is False and info['payloads_verified'] is True,'missing complete encoder payload verification')
    need(info['text_blocks']==info['text_calls']==50 and info['vision_calls']==info['vision_blocks']>1 and tuple(out.shape)==(734,5120) and out.device.type=='cpu' and out.dtype==torch.float16 and lane.c._tensor_sha(tags)==lane.TAGS,'missing original encoder traversal or presentation')
    need(0<info['peak_allocated']<=info['peak_reserved']<=CAPS['device_limit_bytes'],'Unverified peak memory');summary=lane.c.inspect_native_hidden(authorize=auth,hidden=out,tags=tags);need(summary==info['actual_hidden'] and summary['finite'] is True and summary['dtype_matches_stock_return'] is False,'bad final diagnostic state');del out,tags
    r['hidden_states_available']=True;r['hidden_states_persisted']=False;r['source_return_dtype_matches_4090_stock']=False


if __name__=='__main__': raise SystemExit(invoke('c53',__file__,run))
