import tempfile,unittest
from pathlib import Path
from dispatch import shared_inputs

class Inputs(unittest.TestCase):
    def test_structural_candidates(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'inputs'
            self.assertIn('error',shared_inputs(p))
            p.write_text('''0 MUL_MAT 2 1 3 32 4 q8_0 first
1 MUL_MAT 4 5 3 64 4 q6_K second
2 MUL_MAT 6 7 3 64 4 f32 excluded
3 MUL_MAT 8 9 3 64 4 q8_0 third
4 MUL_MAT 10 11 3 64 1 q8_0 narrow
5 MUL_MAT 12 13 7 64 4 q8_0 fourth
''')
            self.assertEqual(shared_inputs(p),dict(nodes=6,quantized_matmuls=4,shared_groups=1,extra_uses=2,adjacent=1))
