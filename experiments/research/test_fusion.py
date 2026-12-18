import unittest
import search

class Fusion(unittest.TestCase):
    def test_geometry(self):
        for n in range(2,13):
            # Entire groups return before the routing barriers.
            total=128+n*2048
            self.assertEqual(total%128,0)
            self.assertLessEqual(n*8,128)
            self.assertEqual(list(range(0,total-128,128))[-1]+127,n*2048-1)
            # Remote routes follow the fp16 array with 32-bit alignment.
            self.assertEqual((n*2048*2)%4,0)
            self.assertLessEqual(n*2048*2+n*8*4,(12*2048+2*96)*2)

    def test_gate(self):
        for bit,mode in enumerate(('fusion','pull')):
            cfg=dict(input_mode=mode,scatter=True,remote_ffn=True)
            self.assertEqual(search.backend_path(cfg).parent.name,mode)
            lines=[f'q4_fused_input layer={i} pull={bit}\nq4_remote_checked layer={i} width=4' for i in range(40)]
            out={}
            search.check_remote(cfg,out,'\n'.join(lines))
            self.assertEqual((out['input_checks'],out['remote_layers']),(40,40))
            for broken in [lines[:-1],lines+[lines[0]], [s.replace(f'pull={bit}',f'pull={1-bit}') for s in lines]]:
                with self.assertRaises(RuntimeError):search.check_remote(cfg,{},'\n'.join(broken))
        with self.assertRaises(ValueError):search.backend_path(dict(input_mode='../'))
