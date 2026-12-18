import unittest
from unittest.mock import patch
from io import BytesIO
import search

class Restore(unittest.TestCase):
    @patch('search.infer')
    @patch('search.time.sleep')
    @patch('search.urllib.request.urlopen')
    def test_wait(self,get,sleep,infer):
        get.side_effect=[ConnectionRefusedError(),BytesIO(b'{"status":"starting"}'),BytesIO(b'{"status":"ok"}')]
        search.warm_router()
        self.assertEqual(sleep.call_count,2)
        infer.assert_called_once_with(18080,'Reply OK.',4)

    @patch('search.time.monotonic',side_effect=[0,31])
    @patch('search.urllib.request.urlopen',side_effect=TimeoutError())
    def test_timeout(self,get,clock):
        with self.assertRaises(TimeoutError):search.warm_router()
