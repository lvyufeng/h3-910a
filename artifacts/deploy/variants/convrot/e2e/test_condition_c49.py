"""Offline allow-list provenance, no device, weight, compiler or service."""
import ast
import hashlib
import json
from pathlib import Path
import unittest

E=Path(__file__).resolve().parent
ART=E.parents[3]

def sha(b):return hashlib.sha256(b).hexdigest()

class PairRevision(unittest.TestCase):
    def test_exact_only_changed_hunk_is_unreachable_without_decoder(self):
        before=(ART/'diagnostics/round124/NPU_vae_before124.py').read_bytes();root=ART/'deploy/fasth3';name='vllm_omni/diffusion/models/minimax_h3/vae.py';manifest=json.loads((root/'pdd_port_manifest.json').read_bytes())['files'][name]
        self.assertEqual(sha(before),manifest['before_sha256']);data=(root/'pdd_port.patch').read_bytes().split(('--- a/'+name+'\n').encode());self.assertEqual(len(data),2);hunk=data[1].split(b'@@ -359,8 +359,26 @@\n');self.assertEqual(len(hunk),2)
        self.assertNotIn(b'\n@@',hunk[1]);lines=hunk[1].splitlines(keepends=True);self.assertTrue(all(s.startswith((b' ',b'+',b'-')) for s in lines));a=b''.join(s[1:] for s in lines if s[0:1] in (b' ',b'-'));b=b''.join(s[1:] for s in lines if s[0:1] in (b' ',b'+'));self.assertEqual(before.count(a),1);after=before.replace(a,b);self.assertEqual(sha(after),manifest['after_sha256']);self.assertEqual(sha(after),manifest['deployed_sha256']);self.assertIn(b'if decoder is not None:',a);self.assertIn(b'if decoder is not None:',b)
        def methods(raw):return {v.name:ast.dump(v,include_attributes=False) for cls in ast.parse(raw).body if isinstance(cls,ast.ClassDef) and cls.name=='MiniMaxH3VideoVAE' for v in cls.body if isinstance(v,ast.FunctionDef)}
        ref,live=methods(before),methods(after);self.assertEqual(set(ref),set(live));self.assertEqual([k for k in ref if ref[k]!=live[k]],['__init__']);self.assertEqual(ref['encode_image'],live['encode_image'])
        guard_sha=next(ast.literal_eval(s.value) for s in ast.parse((E/'condition_c49.py').read_bytes()).body if isinstance(s,ast.Assign) and any(isinstance(k,ast.Name) and k.id=='STAGED' for k in s.targets));self.assertEqual(guard_sha,sha(after))

if __name__=='__main__':unittest.main()
