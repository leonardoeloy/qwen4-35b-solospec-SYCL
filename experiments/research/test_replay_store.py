import unittest
from search import store_checks


class StoreCoverage(unittest.TestCase):
    def test_layers(self):
        for writes in (4,5):
            rows=[f'q4_store verified layer={i} n={n} writes={writes}'
                  for i in range(40) if i%4!=3 for n in (4,12)]
            self.assertEqual(store_checks(writes,'\n'.join(rows)),60*writes)
            for bad in (rows[:-1],rows[1:]+[rows[2]],rows+[rows[0]],
                        [s.replace('n=4','n=1') for s in rows],
                        [s.replace('writes=', 'writes=1') for s in rows]):
                with self.assertRaises(RuntimeError):
                    store_checks(writes,'\n'.join(bad))


class RecurrenceCoverage(unittest.TestCase):
    def test_banks(self):
        from search import recurrence_checks
        for cols in (2,8):
            rows=[f'q4_recurrence verified bank={i} n=4 cols={cols}' for i in range(1,31)]
            self.assertEqual(recurrence_checks(cols,'\n'.join(rows)),180)
            for bad in (rows[:-1],rows[1:]+[rows[2]],rows+[rows[0]],
                        [s.replace('n=4','n=14') for s in rows],
                        [s.replace('cols=', 'cols=1') for s in rows]):
                with self.assertRaises(RuntimeError):
                    recurrence_checks(cols,'\n'.join(bad))
