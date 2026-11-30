"""Offline fixtures for exact Singularity receipt/manifest binding."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import stage_singularity_peer as stage


def synthetic_spans():
    q,r=divmod(stage.FILES_BYTES,13)
    return {n:{'sha256':hashlib.sha256(n.encode()).hexdigest(),'bytes':q+(i<r)}
            for i,n in enumerate(sorted(stage.SHARDS))}


def synthetic_receipts():
    spans=synthetic_spans()
    prepare={'completed':True,'applied':True,'artifact_full_sha_verified':True,
             'release':{'alias':stage.ALIAS,'sha256':stage.SOURCE_WEIGHTS},'shards':spans}
    audit={'scope':'full_cpu_singularity_native_conversion_audit_not_npu_deployment',
           'passed':True,'profile':stage.ALIAS,'source_sha256':stage.SOURCE_WEIGHTS,'tensors':535,
           'qkv_complete_scan':52,'dtype_counts':{'F16':522,'F32':13},'payload_bytes_verified':stage.PAYLOAD_BYTES,
           'fp32_byte_exact_sha256':{str(x):'f'*64 for x in range(13)},
           'shards_readback_sha256':{k:v['sha256'] for k,v in spans.items()}}
    return prepare,audit


def synthetic_rows():
    spans=synthetic_spans(); result={}
    for i,name in enumerate(sorted(stage.EXACT_NAMES)):
        if name in stage.NON_SHARDS:
            special={'prepare_receipt.json':stage.PREPARE_SHA,'byte-audit-322.json':stage.AUDIT_SHA}
            obj={'bytes':32,'sha256':special.get(name,'e'*64)}
        else:obj=spans[Path(name).name]
        result[f's{i:03d}']={'path':name,**obj}
    return result


class DirectStageTest(unittest.TestCase):
    def test_covers_all_exact_shards_and_metadata_only(self):
        rows=synthetic_rows(); self.assertIs(stage.check_rows(rows),rows)
        self.assertEqual(len(rows),18)
        for bad in ('FL2VA/model_index.json','Ref2VA/transformer/../config.json','Ref2VA/text_encoder/weights.safetensors'):
            bad_rows=copy.deepcopy(rows); bad_rows['s000']['path']=bad
            with self.assertRaises(ValueError):stage.check_rows(bad_rows)
        bad_rows=copy.deepcopy(rows); bad_rows['s017']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'prior exact audit'):stage.check_rows(bad_rows)
        bad_rows=copy.deepcopy(rows); bad_rows['s002']['bytes']-=1
        with self.assertRaisesRegex(ValueError,'census'):stage.check_rows(bad_rows)

    def test_independent_readback_must_match_every_audited_shard(self):
        prepare,audit=synthetic_receipts(); self.assertEqual(stage.receipts(prepare,audit),prepare['shards'])
        bad=copy.deepcopy(audit); bad['shards_readback_sha256'][next(iter(prepare['shards']))]='0'*64
        with self.assertRaisesRegex(ValueError,'readback mismatch'):stage.receipts(prepare,bad)
        bad=copy.deepcopy(audit); bad['qkv_complete_scan']=51
        with self.assertRaisesRegex(ValueError,'full-byte readback'):stage.receipts(prepare,bad)

    def test_read_json_cannot_accept_replaced_or_duplicated_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp).resolve()/'receipt.json'; p.write_text('{"a":1,"a":2}')
            with self.assertRaisesRegex(ValueError,'duplicate'):stage.load(p)
            p.write_text(json.dumps({'a':1}))
            with self.assertRaisesRegex(ValueError,'changed pinned'):stage.load(p,'0'*64)


if __name__=='__main__': unittest.main()
