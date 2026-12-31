import unittest
from PIL import Image
import numpy as np
from compare import encode, classify
from offline_check import metrics


class OfflineTest(unittest.TestCase):
    def test_views(self):
        im = Image.new('RGB',(64,88),'white')
        im.paste('red',(12,22,45,46))
        self.assertTrue(np.array_equal(encode(im,7),encode(im,5)))
        q = encode(im,7,True)
        self.assertEqual(q.shape[0],8)
        self.assertTrue(np.array_equal(q[:4],encode(im,5,True)))

    def test_distinct_class_margin(self):
        im = Image.new('RGB',(64,88),'white')
        im.paste('red',(12,22,45,46))
        v = encode(im,5)[0]
        for second,expected in [('1p',False),('2p',True)]:
            pred = classify([im],7,np.stack([v,v]),np.array(['1p',second]),.75,.02)
            self.assertEqual(pred[0][2],expected)

    def test_macro(self):
        row = dict(kind='hand',image='x')
        samples = [(row,k,True) for k in ['1p','1p','2p','unknown']]
        r = metrics(samples,[('1p',1.,False)]*4,{'1p','2p'})
        self.assertEqual(r['macro_accuracy'],.5)
        self.assertEqual(r['summary']['accuracy'],2/3)
        self.assertEqual(r['other']['unsupported_accepted'],1)
