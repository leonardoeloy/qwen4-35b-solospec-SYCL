import tempfile,unittest
from pathlib import Path
from trace_summary import overlap

class Timing(unittest.TestCase):
    def test_union(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'timeline'
            path.write_text(''.join(f'{i}\t1\t4\t{dev}\t{a*1000}\t{b*1000}\n'
                for i in (1,12,13) for dev,a,b in [
                    ('a',1,9),('a',3,6),('b',5,10),('a',12,13)]))
            self.assertEqual(overlap(path),{'ctx1-n4':dict(
                calls=2,a=9,b=5,both=4,single=6,gap=2,span=12)})

    def test_exclusive(self):
        from trace_summary import exclusive
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'timeline'
            path.write_text(''.join(f'{i}\t1\t4\t{dev}\t{a*1000}\t{b*1000}\t{op}\n'
                for i in (1,12,13) for dev,a,b,op in [
                    ('a',1,9,'mul'),('a',3,6,'mul'),('b',5,10,'add'),('a',12,13,'mul')]))
            self.assertEqual(exclusive(path),{'ctx1-n4':{'a mul':5,'b add':1,'overlap':4,'idle':2}})
            self.assertEqual(overlap(path)['ctx1-n4']['span'],12)

if __name__=='__main__':unittest.main()
