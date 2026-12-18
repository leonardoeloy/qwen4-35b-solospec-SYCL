from unittest import TestCase
from unittest.mock import patch
from attention_balance import offsets,full_rows
from search import check_remote,attention_partitions

class Attention(TestCase):
    def test_plane_addresses(self):
        for parts in (3,4,5):
            for m in (8192,12288):
                local,quant,scale=offsets(m,parts)
                remote=m-local
                self.assertEqual(full_rows(local),m)
                self.assertEqual(local%16,0)
                self.assertEqual(quant+remote*2048,m*2048)
                self.assertEqual(scale+remote*128,m*2176)
                self.assertEqual(scale-m*2048,local*128)

    def test_verify(self):
        cfg=dict(q8split='a',attn_parts=3,attn_direct=False)
        trace='q4_q8split verified\n'*40
        for n in [4,8,12]:
            for i in range(40):
                m=8192 if i%4==3 else 12288
                trace+=f'q4_balance verified blk.{i}.q local={5*m//8} remote={3*m//8} direct=0 width={n}\n'
        out={}
        check_remote(cfg,out,trace)
        self.assertEqual(out['balance_widths'],[4,8,12])
        for bad in (trace.replace('direct=0','direct=1'),trace.replace('local=5120','local=5119'),
                    trace.replace('blk.1.','blk.0.'),trace.strip().rsplit('\n',1)[0]):
            with self.assertRaises(RuntimeError):check_remote(cfg,{},bad)

    def test_transfer_selection(self):
        for gain in (-.01,0,.01):
            with patch('search.confirmed_floor',side_effect=[1.77+gain,1.77]):
                trials=list(attention_partitions({}, {},'a'))
            self.assertEqual([(a['attn_parts'],a['attn_direct']) for a in trials],
                             [(4,True),(3,gain>0),(5,gain>0)])
