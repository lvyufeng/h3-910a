"""Controller-only C112 closure. No SSH, leases, imports of target workers or writes.

Use files(cases) as the exact registration manifest and extras(E) in the C112
branch of launch_round43 *before* creating a target directory; do not fold it
into the old C96/C102 env= branch which erases the Qwen settings. validate()
requires a fresh numeric C112 comment (not a prior case's), self-parent and the
complete sources. Do NOT import this controller helper from staged round43_cases:
that shared module also runs on other targets where this file is not present.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re

KEY='c112';RUN='e2e20261210c112';ENTRY='c112_local_first_forward';LIMIT=1800;MARGIN=1940
BASES=('c94','c100','c102')
NEW=('c104_true_request_front','c108_native_request','c98_sampler_trace','lane_sampler','sgl_schedule',ENTRY)
JSON_FILES=frozenset(('component-identities-323.json','c89-admission.json','c92-admission.json','c100-admission.json','c112-admission.json'))
ADMISSION_PIN='5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333'
WORKER_PIN='d23eace0871f70470cc9dafa2a6595df074b072ae04d0529bcf1ffccac0bc8cf'
# Full 75-file sorted name->digest document (round43_cases.py alone is mutable
# for preregistration; the real execution-gate must hash its final version too).
FROZEN_MAP='84fe60293a4b9dabac94885722d3eda3a4748a699e8cf87aa29e1bb4a067f485'
REQUEST='868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
# Paired original readbacks. C94 was independently read from its original
# private execution-gate and receipt, not inferred from c112-admission.json.
ORIGINALS={
    'c94':('dd115610e0c15b0c169ebebeec872635fd2176cd97fe0a796eada51d6cfe96e3','eb545846d93186afb9280038ed3f900df8789dc2700d3b04b064b16104c4aab3'),
    'c100':('e5283770b4dd621334f84f280ee0be7ff209ca815ad90287764e6ff7db4c5d03','cd5aff5c661ca312a422f7373b36773b128af9aaa910d8c632aad3efbb1dea7d'),
    'c102':('0be54298f8f9879a599313882c5fcb92d222783a77a40272651802411a658aa1','ff512403e20b00502f657f1993d8aeaa5202cb31709fa7c0c7026adf80ef38b9'),
    'c110':('e3fb32ab21177d59f03739a3aeb45280469bfd2ad348a04a8103684961a74a9b','d636a66016faeff0e1b8cb5d5b11052fb1f317382861ed37734f6c40f1efe53e')}
# These hashes refer to original successes AND intentional historical failures.
# Their meaning is checked in full by the frozen C94/C102 workers on target.
ENV_PINS={
50:'4fb9b4495638d72f091a03b810d21013ab9b7bb624a77b6eede24d0bb7d34376',
52:'e32381752c08f33531f90e1c41a98d47949953dd99d6fd75f82fcd4293bf3b48',
53:'8b0a9db93c9ee0ddef5ffbc08c7aef06bc27529239213ffac0383de3fe3cf6dd',
56:'08c6825be2337de56b46dc43e52ed45a89cd2b46140aaea9695baf3db3386cd7',
59:'850a8a1d268b7a612cc15b3b4fe8bef01841ae30c5738121b7e30b50c8a09803',
61:'5e720aea6c33b84cc7af218c13c88b8c647d7956feaefd01a82a86fae6d1833c',
62:'b8db63d3a62c72cfcbb53f2d7c89238b7ada3cb4d48443b9f90ea89360319539',
65:'8e9533ae3fda3ff7b744613e421ac765027df674434f0e52bc3e9949c297d8c2',
67:'0565b13b777c80dc1f0f827e20a8ecb2d46f04538b9c60bbe7970f3210eba7be',
73:'990e1dc2969f2a8717701334875a4d2103c98583613bda1596899cb142b79a4c',
78:'2011ee78972f07f72afaad9c8c5930fc07882ef21f8044aab0594d2cfca9adcc',
84:'ea31dd4815780fff411aa57e09dc13399b164c7ff52f1d397c9ddd236664ee52',
87:'b35e1208b0a7e210b3e4449c731148c873f9c86d238ccdad9748d575e373ee46',
96:'3c8eaf3aebecc710cf097dafbf902804dea31579c972cce70525dd05650df429'}


def need(ok,why):
    if not ok:raise ValueError(why)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def files(cases):
    names=tuple(dict.fromkeys(n for key in BASES for n in cases.files(key)))
    ans=tuple(dict.fromkeys((*names,*(k+'.py' for k in NEW),'c112-admission.json')))
    need(len(ans)==76 and all(Path(n).name==n and (n.endswith('.py') or n in JSON_FILES) for n in ans) and set(n for n in ans if n.endswith('.json'))==JSON_FILES,'C112 dependency manifest changed')
    return ans


def entry(cases):
    return ENTRY,LIMIT,MARGIN,[n[:-3] for n in files(cases) if n.endswith('.py')]


def _read(path,cap):
    need(path.is_absolute() and path.resolve(strict=True)==path and path.is_file(),'noncanonical input: '+str(path));n=path.stat().st_size;need(0<n<=cap,'unbounded input: '+path.name);data=path.read_bytes();need(len(data)==n,'input changed: '+path.name);return data


def _object(data):
    def uniq(pairs):
        v=dict(pairs);need(len(pairs)==len(v),'duplicate JSON key');return v
    x=json.loads(data,object_pairs_hook=uniq);need(type(x) is dict,'JSON object required');return x


def source_path(e,name):
    e=Path(e);cv=e.parent;need(e.is_absolute() and e.name=='e2e' and cv.name=='convrot' and name==Path(name).name,'invalid source location')
    special={'NPU_encoder_FP16_executed124.py':cv.parents[2]/'diagnostics/round124/NPU_encoder_FP16_executed124.py','component-identities-323.json':cv.parent/'fastvideo/release_metadata/component-identities-323.json'}
    return special.get(name,e/name if (e/name).is_file() else cv/name)


def env_dict(e):
    e=Path(e);out={'VLLM_OMNI_910A_TE_DTYPE':'fp16','VLLM_OMNI_910A_TEXT_HF_MATH':'1'}
    for k,pin in ENV_PINS.items():
        raw=_read(e/f'ts58_c{k}_20261210.json',1<<20);need(sha(raw)==pin,'receipt drift: c'+str(k));out[f'H3_C{k}_RECEIPT_SHA256']=pin
    return out


def extras(e):
    return ' '.join(f'{k}={v}' for k,v in env_dict(e).items())


def admit(raw):
    need(sha(raw)==ADMISSION_PIN,'C112 immutable admission SHA mismatch');doc=_object(raw)
    need(set(doc)=={'originals','request','request_sha256','scope'} and doc['scope']=='one-local-positive-no-update' and doc['request_sha256']==REQUEST,'wrong C112 admission scope/request')
    canon=json.dumps(doc['request'],sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':')).encode();need(sha(canon)==REQUEST,'C112 resolved request changed')
    need(doc['originals']=={k:{'gate':g,'receipt':r} for k,(g,r) in ORIGINALS.items()},'original gate/receipt pin differs');return doc


def preview(cases,e):
    """Read-only closure independent of whether an authorized case yet exists."""
    e=Path(e);names=files(cases);source={n:sha(_read(source_path(e,n),131072)) for n in names};need(source[ENTRY+'.py']==WORKER_PIN,'C112 worker revision unreviewed');fixed={k:h for k,h in source.items() if k!='round43_cases.py'};raw=(json.dumps(fixed,sort_keys=True,separators=(',',':'))+'\n').encode();need(sha(raw)==FROZEN_MAP,'C112 inherited source/metadata fingerprint differs');admit(_read(e/'c112-admission.json',16384));env=env_dict(e)
    for k,(_,pin) in ORIGINALS.items():
        raw=_read(e/f'ts58_{k}_20261210.json',1<<20);need(sha(raw)==pin,'unexpected original '+k);r=_object(raw);need(r['run_id']=='e2e20261210'+k and r['completed'] is True,'missing positive original '+k)
    return {'entry':ENTRY,'parent':RUN,'timeout_s':LIMIT,'lease_margin_s':MARGIN,'sources':source,'environment':env,'admission_sha256':ADMISSION_PIN,'scope':'controller file audit only; not a lease or target attestation'}


def validate(cases,e):
    """Fail before any SSH/tar unless the *live local registry object* matches.
    Existing issue/Project, lease freshness, gates, clocks and boot checks in
    the launcher are still mandatory. This function does not authorize work.
    """
    e=Path(e);need(KEY in cases.CASES and cases.parent(KEY)==RUN,'C112 not registered as its own parent');a=cases.CASES[KEY];need(a[:3]==(ENTRY,LIMIT,MARGIN) and len(a[3])==len(set(a[3])) and set(a[3])==set(entry(cases)[3]),'wrong C112 entry, budget, or source keys');expected=files(cases);actual=tuple(cases.files(KEY));need(len(actual)==len(expected) and set(actual)==set(expected),'C112 exact source/JSON registration differs')
    comment=cases.comment(KEY);need(type(comment) is str and re.fullmatch('[1-9][0-9]{0,15}',comment) is not None and comment not in {cases.comment(k) for k in cases.CASES if k!=KEY},'requires distinct C112 preregistration comment');return preview(cases,e)
