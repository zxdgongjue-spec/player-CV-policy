import unittest
import numpy as np
from external_eval import align
from baseline import CODES, predict


class TestBaseline(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(len(set(CODES.values())),28)
        self.assertEqual([CODES[i] for i in (0,15,24,35)],['1p','1s','1m','5z'])
        self.assertFalse(set(CODES).intersection([12,13,33,34]))

    def test_cross_platform(self):
        rows = [dict(id='img-1-2-3-4-aaa')]
        self.assertEqual(list(align(rows,{'img-1-2-3-4-bbb':'8p'}))[0][1:],('8p',False))
        with self.assertRaises(ValueError):
            list(align(rows*2,{}))

    def test_predict(self):
        pred,_ = predict(np.eye(2),np.eye(2),np.array(['1p','1s']))
        self.assertEqual(pred.tolist(),['1p','1s'])
