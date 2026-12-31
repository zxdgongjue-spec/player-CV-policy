import unittest
import numpy as np
from PIL import Image
from compare import classify, encode, measure


class CompareTest(unittest.TestCase):
    def test_rejection(self):
        d = measure(['1p','1s'],[('1p',.4,True),('1p',.2,True)])
        self.assertEqual(d['accuracy'],.5)
        self.assertIsNone(d['accepted_accuracy'])
        self.assertEqual(d['matrix']['1s']['1p'],1)

    def test_vote(self):
        im = Image.new('RGB',(50,50),'white')
        im.paste('red',(8,10,18,33))
        v = encode(im,6)[0]
        bank = np.stack([v]*5)
        pred = classify([im],6,bank,np.array(['1p','2p','2p','2p','1p']),.75)
        self.assertEqual(pred[0][0],'2p')

    def test_rotation(self):
        im = Image.new('RGB',(48,48),'white')
        im.paste('blue',(8,10,18,33))
        im.paste('green',(8,30,33,38))
        for mode in (4,5,6):
            a = encode(im,mode)[0]
            b = encode(im.rotate(90),mode,True)
            self.assertGreater((b@a).max(),.98)

    def test_blank(self):
        im = Image.new('RGB',(2,2),'black')
        for mode in range(7):
            self.assertTrue(classify([im],mode,encode(im,mode),np.array(['1p']),0)[0][2])
