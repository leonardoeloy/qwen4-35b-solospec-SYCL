import unittest
import search

class Scatter(unittest.TestCase):
    def test_combined_checks(self):
        cfg=dict(scatter=True,dense_down=True,remote_ffn=True,paired=True)
        self.assertEqual(search.backend_path(cfg),search.P/'build/scatter/libggml-sycl.so.1')
        banks=''.join(f'q4_{kind} verified bank={b}\n' for kind in ('pair','dense')
                      for b in range(1,41) for gpu in (0,1))
        layers=''.join(f'q4_remote_checked layer={i} width=4\n' for i in range(40))
        for missing in [layers,banks,banks+layers.replace('layer=10 ','layer=11 ')]:
            with self.assertRaises(RuntimeError):
                search.check_remote(cfg,{},missing)
        result={}
        search.check_remote(cfg,result,banks+layers)
        self.assertEqual(result,dict(remote_layers=40,paired_checks=80,down_checks=80))
