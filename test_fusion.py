import unittest
import numpy as np
from PIL import Image
from compare import encode, classify, face_crop
from screen import prepare, source_box
from robustness import measure


class FusionTest(unittest.TestCase):
    def test_felt(self):
        image = Image.new('RGB',(64,88),'#006644')
        image.paste('white',(8,20,56,82))
        image.paste('black',(18,34,44,60))
        self.assertEqual(face_crop(image).size,(48,62))

    def test_rotation(self):
        im = Image.new('RGB',(64,64),'white')
        im.paste('red',(8,8,20,54))
        im.paste('green',(18,45,50,54))
        bank = encode(im,8)
        for k in range(4):
            guess,score,rejected = classify([im.rotate(90*k)],8,bank,np.array(['1s']),.75)[0]
            self.assertGreater(score,.90)
            self.assertFalse(rejected)

    def test_blank(self):
        for color in ('white','black'):
            blank = Image.new('RGB',(64,88),color)
            bank = encode(blank,8)
            self.assertTrue(classify([blank],8,bank,np.array(['1s']),.75)[0][2])

    def test_different_class_margin(self):
        im = Image.new('RGB',(40,60),'white')
        im.paste('green',(8,8,28,30))
        bank = np.repeat(encode(im,8),2,axis=0)
        self.assertTrue(classify([im],8,bank,np.array(['1s','1p']),.75,.01)[0][2])
        self.assertFalse(classify([im],8,bank,np.array(['1s','1s']),.75,.01)[0][2])

    def test_rescale(self):
        im = Image.new('RGB',(768,432),(170,170,170))
        a = prepare(im)
        self.assertEqual(a.size,(1536,864))
        self.assertGreater(a.getpixel((0,0))[0],220)
        self.assertEqual(source_box((100,200,300,400),a,im),(50,100,150,200))

    def test_stress_denominator(self):
        ref = [((0,0,10,10),'1s'),((0,20,10,30),'2s')]
        pred = dict(box=(0,0,10,10),raw='1s',rejected=False)
        result = measure(ref,[pred,pred],{'1s','2s'})
        self.assertEqual(result["unpaired_accepted"],1)
        self.assertEqual((result['eligible'],result['correct'],result['paired']),(2,1,1))

    def test_separate_faces(self):
        from screen import refine
        im = Image.new('RGB',(1000,600),'#006644')
        for i in range(12):
            x = 50+i*65
            im.paste('white',(x,510,x+60,590))
            im.paste('red',(x+20,535,x+40,570))
        bottom,small = refine(im,[(50,511,110,591)],[])
        self.assertEqual((len(bottom),len(small)),(12,0))
        self.assertEqual(bottom[0],(50,510,110,590))

    def test_sparse_fallback(self):
        from screen import refine
        im = Image.new('RGB',(1000,600),'#006644')
        im.paste('white',(320,310,380,390))
        tiles = [dict(box=(320,310,380,390),axis='horizontal')]
        self.assertEqual(refine(im,[],tiles),([],tiles))

    def test_annotations(self):
        from baseline import annotated_frames,crops
        from collections import Counter
        from io import BytesIO
        from zipfile import ZipFile
        buf = BytesIO()
        Image.new('RGB',(100,200),'white').save(buf,'PNG')
        with ZipFile(BytesIO(),'w') as z:
            z.writestr('root/test/images/a.png',buf.getvalue())
            z.writestr('root/test/labels/a.txt','0 .5 .5 .2 .3\n11 .5 .5 .1 .1')
            _,_,truth = next(annotated_frames(z,'test',Counter()))
            self.assertEqual(truth,[((40,70,60,130),'1p')])
            self.assertEqual(list(crops(z,'test',Counter(),lambda im: im.size)),[((20,60),'1p')])

    def test_oracle_and_misses(self):
        from eval_screen import evaluate
        im = Image.new('RGB',(200,120),'black')
        im.paste('white',(25,30,45,60))
        im.paste('red',(30,40,39,50))
        box = (25,30,45,60)
        bank = encode(im.crop(box),8)
        from unittest.mock import patch
        with patch('eval_screen.frame',return_value=([],[],{},{})):
            counts = evaluate(im,[(box,'1p')],8,bank,np.array(['1p']),.82,.01)
        self.assertEqual((counts['reference'],counts['correct'],counts['oracle_correct']),(1,0,1))
