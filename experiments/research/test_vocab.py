import unittest
from search import check_remote

class DraftVocabulary(unittest.TestCase):
    def test_verification_is_specific_to_prefix(self):
        for k in (16384,32768,65536):
            config={'draft_vocab':k}
            marker=f'q4_vocab verified prefix={k} tail=1024'
            for invalid in ('',marker.replace(str(k),str(k*2)),marker.replace('1024','512')):
                with self.assertRaises(RuntimeError):
                    check_remote(config,{},invalid)
            result={}
            check_remote(config,result,marker)
            self.assertEqual(result['draft_rows'],k+1024)

    def test_packing(self):
        rows=248320
        for k in (16384,32768,65536):
            n=k+1024
            for planes in (((0,1152),),((0,1024),(1024,128))):
                end=0
                for offset,stride in planes:
                    self.assertEqual(end,offset*n)
                    self.assertLess(offset*rows+k*stride,offset*rows+(rows-1024)*stride)
                    end=offset*n+k*stride+1024*stride
                self.assertEqual(end,n*1152)
            self.assertLessEqual(n,rows-1024)

    def test_search_skips_smaller_heads_on_drift(self):
        import tempfile
        import search
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.object(search,'P',Path(tmp)):
            (search.P/'build').mkdir()
            (search.P/'build/vocab.so').write_bytes(b'fixture')
            c=dict(dense_down=True,head_q4=1,burst=.99999)
            seen={search.key(c):{}}
            for prefix in (65536,131072,196608):
                cfg=search.tune_verified(c,seen)
                self.assertEqual(cfg['draft_vocab'],prefix)
                seen[search.key(cfg)]={'score':{'parity':False}}
            self.assertEqual(search.tune_verified(c,seen),dict(c,early=.35))

class Bracket(unittest.TestCase):
    def test_draft_bracket(self):
        from search import draft_bracket,key
        from unittest.mock import patch
        parent={'draft_vocab':131072,'rolling_conv':True}
        mid=dict(parent,draft_vocab=98304)
        self.assertEqual(list(draft_bracket(parent,{})),[mid])
        self.assertEqual(list(draft_bracket(parent,{key(mid):{'error':'bad build'}})),[mid])
        for measured,size in ((0,114688),(1.67,81920)):
            with patch('search.floor',return_value=measured):
                self.assertEqual(list(draft_bracket(parent,{key(mid):{'config':mid}})),
                                 [mid,dict(parent,draft_vocab=size)])
        self.assertEqual(parent['draft_vocab'],131072)

    def test_cross_requires_completed_pair_and_near_tie(self):
        from search import key,combine_prefix
        from unittest.mock import patch
        parent=dict(draft_vocab=131072,rolling_conv=True)
        donor=dict(ladder='digest',burst=.99995,survival=.98,second=.97,ffn_sha='ignore')
        mid=dict(parent,draft_vocab=98304)
        small=dict(parent,draft_vocab=81920)
        def row(speed,mean):
            return dict(speed=speed,repeat=dict(geomean=mean))
        seen={key(parent):row(1.73,2.17),key(mid):row(1.725,2.20)}
        with patch('search.floor',side_effect=lambda r:r['speed']):
            self.assertIsNone(combine_prefix(parent,seen,donor))
            seen[key(small)]=row(0,2.3)
            x=combine_prefix(parent,seen,donor)
            self.assertEqual(x['draft_vocab'],98304)
            self.assertEqual(x['second'],.97)
            self.assertNotIn('ffn_sha',x)
            seen[key(small)]=row(1.72,2.21)
            self.assertEqual(combine_prefix(parent,seen,donor)['draft_vocab'],81920)
            seen[key(small)]=row(1.69,2.21)
            seen[key(mid)]=row(1.73,2.16)
            self.assertIsNone(combine_prefix(parent,seen,donor))
