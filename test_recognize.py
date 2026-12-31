import unittest
from unittest.mock import patch
from PIL import Image
import numpy as np
from recognize import frame, chinese


class RecognitionTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual([chinese(v) for v in ('1m','8p','3s','5z','unknown')],
                         ['一万','八筒','三条','红中','未知'])

    def test_blank(self):
        rows,_,stats,_ = frame(Image.new('RGB',(512,300),'green'),5,None,[],.75,{})
        self.assertFalse(rows)
        self.assertEqual(stats['total'],0)

    def test_labels_do_not_change_decision(self):
        im = Image.new('RGB',(1000,600),'green')
        for x in range(100,900,60):
            im.paste('white',(x,500,x+55,580))
        args = (im,5,None,np.array(['1p']),.75)
        with patch('recognize.predict',return_value=[('1p',.9,False)]*14):
            raw,_,_,_ = frame(*args,{})
            labels = {raw[0]['id']:'1p',raw[1]['id']:'unknown'}
            rows,_,stats,_ = frame(*args,labels)
        self.assertEqual((stats['matched'],stats['correct'],stats['unsupported']),(2,1,1))
        self.assertEqual([r['code'] for r in raw],[r['code'] for r in rows])
