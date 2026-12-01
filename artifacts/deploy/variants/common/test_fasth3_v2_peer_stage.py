"""Offline V2 TLS staging/authority/resume tests. No host or real network."""
from __future__ import annotations
import base64
import copy
import hashlib
import http.client
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import peer_stage_pull
import stage_fasth3_v2_peer as stage


def sha(data): return hashlib.sha256(data).hexdigest()
def git(data): return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


class FakeResponse:
    def __init__(self, body, headers, status=200): self.body, self.headers, self.status = body, headers, status
    def getheader(self, name): return self.headers.get(name)
    def read(self, n):
        data, self.body = self.body[:n], self.body[n:]
        return data


class FakeConnection:
    def __init__(self, response): self.response = response; self.calls = []
    def request(self, method, path, headers): self.calls.append((method, path, headers))
    def getresponse(self): return self.response
    def close(self): pass


class V2PeerStage(unittest.TestCase):
    def authority_fixture(self):
        objects = {f'transformer/model-{i:05d}-of-00014.safetensors': {'bytes': 4, 'algorithm': 'sha256', 'digest': sha(bytes([i]) * 4)} for i in range(1,15)}
        objects.update({'transformer/config.json': {'bytes': 2, 'algorithm': 'git_blob_sha1', 'digest': git(b'{}')},
            'transformer/model.safetensors.index.json': {'bytes': 2, 'algorithm': 'git_blob_sha1', 'digest': git(b'{}')}})
        total = sum(row['bytes'] for row in objects.values())
        raw = json.dumps({'repository': stage.REPO, 'revision': stage.REVISION, 'total_bytes': total, 'objects': objects}).encode()
        meta = {name: {'bytes': row[0], 'algorithm': 'git_blob_sha1', 'digest': row[1]} for name,row in stage.META.items()}
        release = json.dumps({'repository':stage.REPO,'revision':stage.REVISION,'total_bytes':sum(row[0] for row in stage.META.values()),'objects':meta}).encode()
        rows = {}
        for i,(name,row) in enumerate(sorted(dict(objects,**meta).items())):
            digest = stage.META[name][2] if name in stage.META else row['digest'] if row['algorithm']=='sha256' else sha(b'{}')
            rows[f'v{i:03d}']={'path':name,'bytes':row['bytes'],'sha256':digest}
        envelope={'schema':1,'scope':stage.SCOPE,'repository':stage.REPO,'revision':stage.REVISION,'receiver':'ascend58',
            'source_tree_base64':base64.b64encode(raw).decode(),'release_tree_base64':base64.b64encode(release).decode(),'objects':rows}
        return raw,release,total,envelope

    def with_fixture(self):
        from contextlib import ExitStack
        raw, release, total, envelope = self.authority_fixture()
        stack=ExitStack()
        stack.enter_context(patch.object(stage,'TREE_SHA',sha(raw)))
        stack.enter_context(patch.object(stage,'TREE_BYTES',total))
        stack.enter_context(patch.object(stage,'META_RECEIPT_BYTES',len(release)))
        stack.enter_context(patch.object(stage,'META_RECEIPT_SHA',sha(release)))
        return stack,envelope

    def test_exact_18_endpoints_original_authority_and_chosen_peer(self):
        stack,envelope=self.with_fixture()
        with stack:
            authorities,rows,_,_=stage.check_manifest(envelope,'ascend58')
            self.assertEqual((len(authorities),len(rows)),(18,18))
            self.assertEqual(sum(n.endswith('.safetensors') for n in authorities),14)
            for name in ('FL2VA/model_index.json','transformer/../secret','text_encoder/model.safetensors'):
                bad=copy.deepcopy(envelope); bad['objects']['v000']['path']=name
                with self.assertRaises(ValueError):stage.check_manifest(bad,'ascend58')
            with self.assertRaises(ValueError):stage.check_manifest(envelope,'ascend88')
            with self.assertRaises(ValueError):stage.check_manifest(envelope,'unauthorized-host')
            bad=copy.deepcopy(envelope); row=next(r for r in bad['objects'].values() if r['path'].endswith('.safetensors'));row['sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'LFS object SHA'):stage.check_manifest(bad,'ascend58')
            bad=copy.deepcopy(envelope);bad['source_tree_base64']=base64.b64encode(b'{}').decode()
            with self.assertRaisesRegex(ValueError,'independently pinned'):stage.check_manifest(bad,'ascend58')

    def test_real_official_metadata_git_and_sha_match(self):
        root=Path(__file__).resolve().parent.parent/'fastvideo/release_metadata'
        for name,(size,blob,digest) in stage.META.items():
            path=(root/name).resolve()
            self.assertEqual(stage.file_identity(path,{'bytes':size,'algorithm':'git_blob_sha1','digest':blob}),digest)

    def test_git_blob_translation_not_arbitrary_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp).resolve()/'config.json';path.write_bytes(b'{}')
            self.assertEqual(stage.file_identity(path,{'bytes':2,'algorithm':'git_blob_sha1','digest':git(b'{}')}),sha(b'{}'))
            path.write_bytes(b'[]')
            with self.assertRaisesRegex(ValueError,'independent object identity'):
                stage.file_identity(path,{'bytes':2,'algorithm':'git_blob_sha1','digest':git(b'{}')})
            link=path.with_name('link');link.symlink_to(path)
            with self.assertRaises(ValueError):stage.file_identity(link,{'bytes':2,'algorithm':'sha256','digest':sha(b'[]')})

    def test_receiver_original_git_rejects_transport_valid_forgery(self):
        # A TLS-valid SHA for a different small source blob must not replace
        # its Git-blob authority from the pinned original staged-tree.
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp).resolve()/'wrong.json';path.write_bytes(b'[]')
            with self.assertRaisesRegex(ValueError,'original independent'):
                stage.file_identity(path,{'bytes':2,'algorithm':'git_blob_sha1','digest':git(b'{}')})

    def test_partial_preflight_no_symlink_overflow_or_published_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();rows={'v000':{'path':'transformer/one','bytes':4,'sha256':'f'*64}}
            self.assertEqual(stage.preflight_receive(root,rows),4)
            part=root/'transformer/one.peer-partial';part.write_bytes(b'12')
            self.assertEqual(stage.preflight_receive(root,rows),2)
            part.write_bytes(b'12345')
            with self.assertRaisesRegex(ValueError,'exceeds'):stage.preflight_receive(root,rows)
            part.write_bytes(b'12');out=root/'transformer/one';out.write_bytes(b'1')
            with self.assertRaisesRegex(ValueError,'Published incomplete'):stage.preflight_receive(root,rows)

    def pull_fixture(self, tmp, payload=b'abcd', have=b'', body=None, status=None, content_range=None, length=None):
        out=Path(tmp).resolve()/'object';part=out.with_name('object.peer-partial')
        if have:part.write_bytes(have)
        digest=sha(payload);remaining=payload[len(have):] if body is None else body
        headers={'Content-Length':str(len(payload)-len(have)) if length is None else length,'ETag':'"'+digest+'"'}
        if have:headers['Content-Range']=content_range or f'bytes {len(have)}-{len(payload)-1}/{len(payload)}'
        connection=FakeConnection(FakeResponse(remaining,headers,(206 if have else 200) if status is None else status))
        return out,part,digest,connection

    def test_shared_pull_exact_range_resume_and_atomic_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            out,part,digest,conn=self.pull_fixture(tmp,have=b'ab')
            with patch.object(peer_stage_pull.ssl,'create_default_context',return_value=SimpleNamespace()),patch.object(peer_stage_pull.http.client,'HTTPSConnection',return_value=conn):
                count=peer_stage_pull.pull(stage.SOURCE_IP,stage.PORT,Path('/unused/cert'),'a'*64,'v000',out,4,digest)
            self.assertEqual(count,2);self.assertEqual(out.read_bytes(),b'abcd');self.assertFalse(part.exists())
            self.assertEqual(conn.calls[0][2]['Range'],'bytes=2-3')
            self.assertEqual(conn.calls[0][1],'/artifact/v000')

    def test_shared_pull_overflow_rejected_before_write_or_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            out,part,digest,conn=self.pull_fixture(tmp,have=b'ab',body=b'cde')
            with patch.object(peer_stage_pull.ssl,'create_default_context',return_value=SimpleNamespace()),patch.object(peer_stage_pull.http.client,'HTTPSConnection',return_value=conn):
                with self.assertRaisesRegex(ValueError,'exceeded pinned length'):
                    peer_stage_pull.pull(stage.SOURCE_IP,stage.PORT,Path('/unused/cert'),'a'*64,'v000',out,4,digest)
            self.assertEqual(part.read_bytes(),b'ab');self.assertFalse(out.exists())

    def test_shared_pull_wrong_range_ignored_resume_and_truncation(self):
        for changes,pattern in (({'status':200},'unexpected peer'),({'content_range':'bytes 1-3/4'},'Content-Range'),({'body':b'c'},'incomplete or SHA')):
            with tempfile.TemporaryDirectory() as tmp:
                out,part,digest,conn=self.pull_fixture(tmp,have=b'ab',**changes)
                with patch.object(peer_stage_pull.ssl,'create_default_context',return_value=SimpleNamespace()),patch.object(peer_stage_pull.http.client,'HTTPSConnection',return_value=conn):
                    with self.assertRaisesRegex(ValueError,pattern):
                        peer_stage_pull.pull(stage.SOURCE_IP,stage.PORT,Path('/unused/cert'),'a'*64,'v000',out,4,digest)
                self.assertFalse(out.exists())
                self.assertLessEqual(part.stat().st_size,4)

    def test_synthetic_source_and_receiver_complete_eighteen_original_objects(self):
        from contextlib import ExitStack
        import shutil
        raw,release_raw,total,_=self.authority_fixture()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp).resolve();source=root/'source';source.mkdir(mode=0o700)
            transformer=source/'fasth3-v2-transformer';release=source/'fasth3-v2-release-meta'
            (transformer/'transformer').mkdir(parents=True);release.mkdir()
            (transformer/'staged-tree.json').write_bytes(raw);(release/'staged-tree.json').write_bytes(release_raw)
            for i in range(1,15): (transformer/'transformer'/f'model-{i:05d}-of-00014.safetensors').write_bytes(bytes([i])*4)
            for name in ('config.json','model.safetensors.index.json'):(transformer/'transformer'/name).write_bytes(b'{}')
            official=Path(__file__).resolve().parent.parent/'fastvideo/release_metadata'
            for name in stage.META:(release/name).write_bytes((official/name).read_bytes())
            for key,value in {'SOURCE':source,'TRANSFORMER':transformer,'RELEASE':release,'TREE_SHA':sha(raw),
                              'TREE_BYTES':total,'META_RECEIPT_BYTES':len(release_raw),'META_RECEIPT_SHA':sha(release_raw)}.items():
                stack.enter_context(patch.object(stage,key,value))
            control=source/'tls-fasth3-v2-324';result=stage.build(control,'ascend58')
            self.assertEqual(result['objects'],18)
            allow=json.loads((control/'allow.json').read_text())
            dest=root/'receiver';stack.enter_context(patch.object(stage,'RECEIVERS',{'ascend58':('100.65.44.54',dest)}))
            def direct_fixture_copy(ip,port,cert,token,key,out,size,digest):
                data=Path(allow[key]['path']).read_bytes()
                self.assertEqual((len(data),sha(data)),(size,digest));out.write_bytes(data);return size
            stack.enter_context(patch.object(stage,'pull',side_effect=direct_fixture_copy))
            stack.enter_context(patch.object(stage.server,'read_token',return_value='a'*64))
            stack.enter_context(patch.object(stage.shutil,'disk_usage',return_value=SimpleNamespace(free=2**40)))
            cert=root/'cert.pem';cert.write_bytes(b'synthetic test certificate')
            args=SimpleNamespace(expect_host='ascend58',root=dest,workers=2,manifest=control/'receiver.json',
                manifest_sha256=result['manifest_sha256'],cert=cert,cert_sha256=sha(cert.read_bytes()),token=root/'unused-token')
            report=stage.receive(args)
            self.assertTrue(report['verified']);self.assertFalse(report['service_enabled'])
            self.assertEqual((dest/'staged-tree.json').read_bytes(),raw)
            self.assertEqual((dest/'release-meta-staged-tree.json').read_bytes(),release_raw)
            self.assertEqual(report['objects'],18)

    def test_server_only_fixed_source_and_one_approved_peer(self):
        self.assertEqual(stage.RECEIVERS['ascend58'],('100.65.44.54',Path('/home/h3-variants-324-fasth3-v2')))
        self.assertEqual((stage.SOURCE_IP,stage.PORT),('100.64.122.53',28439))
        text=Path(stage.__file__).read_text()
        self.assertIn('server.handler(objects, {peer}, token, deadline)',text)
        self.assertNotIn('0.0.0.0',text)
        self.assertNotIn('subprocess',text)
        self.assertIn("'service_enabled': False",text)


if __name__=='__main__':unittest.main()
