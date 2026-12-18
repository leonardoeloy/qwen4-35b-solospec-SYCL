from unittest import TestCase
from search import shared_checks


class SharedGate(TestCase):
    def test_coverage(self):
        for mode in (1,2,3):
            lines=[f'q4_shared verified layer={i} n={n} joint={int(mode==2 or (mode==3 and n==4))} alias={i%2}'
                   for n in (4,14,338) for i in range(40)]
            self.assertEqual(shared_checks(mode,'\n'.join(lines))[2],dict(verified=40,scratch=20))
            for bad in (lines[1:],lines+[lines[0]],lines[1:]+[lines[1]],
                        [s.replace('n=14','n=13').replace('n=4 ','n=13 ') for s in lines]):
                with self.assertRaises(RuntimeError):
                    shared_checks(mode,'\n'.join(bad))
            with self.assertRaises(RuntimeError):
                shared_checks(mode%3+1,'\n'.join(lines))
