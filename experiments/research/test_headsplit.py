import unittest
import search

class HeadSplit(unittest.TestCase):
    def test_planes(self):
        for split in (62080,93120):
            rows=248320
            local=rows-split
            self.assertEqual(split%32,0)
            self.assertEqual(local%32,0)
            self.assertEqual(local*2048+split*2048,rows*2048)
            self.assertEqual(rows*2048+local*128+split*128,540344320)
            self.assertLess(split*2176+160*1024**2,389533696)

    def test_checks(self):
        a=dict(head_rows=62080)
        line='q4_headsplit verified output.weight rows=248320 width='
        with self.assertRaises(RuntimeError):search.check_remote(a,{},line+'4')
        result={}
        search.check_remote(a,result,line+'4\n'+line+'12')
        self.assertEqual(result['head_widths'],[4,12])
