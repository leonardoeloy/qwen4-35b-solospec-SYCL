import unittest
from search import check_remote,P

class Fit(unittest.TestCase):
    def test_head_dispatch(self):
        out={}
        cfg={'fit_head':'digest'}
        for name in ['draft-head-q4.gguf','draft-head-fit.gguf.bad','other']:
            with self.assertRaises(RuntimeError):
                check_remote(cfg,out,f"loading draft model '{P}/build/{name}'")
        check_remote(cfg,out,f"loading draft model '{P}/build/draft-head-fit.gguf'")
        self.assertTrue(out['fit_verified'])
