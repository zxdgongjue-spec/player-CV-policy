from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from PIL import Image

from android_capture import capture
from mahjong import evaluate, snapshot


class Rules(TestCase):
    hand = '1m 2m 3m 1p 2p 3p 5s 6s 7s 5z 5z 5z 7z 7z'.split()

    def test_regular(self):
        self.assertEqual(evaluate(self.hand,[])['shape'],'standard')
        self.assertEqual(evaluate(self.hand[:-1],[])['waits'],['7z'])

    def test_16(self):
        self.assertEqual(evaluate(self.hand+['4p']*3,[],'basic16')['shape'],'standard')
        self.assertEqual(evaluate(self.hand,[],'basic16')['status'],'review')

    def test_special(self):
        self.assertEqual(evaluate('1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z 7z'.split(),[])['shape'],'orphans')
        self.assertEqual(evaluate('1m 2m 3m 4m 5m 6m 7m'.split()*2,[])['shape'],'seven_pairs')

    def test_suits(self):
        h = self.hand[:9]+['8m']*3+['7p']*2
        self.assertEqual(evaluate(h,[],'missing_suit')['status'],'incomplete')
        self.assertEqual(evaluate([v.replace('s','p') for v in h],[],'missing_suit')['status'],'complete')
        self.assertEqual(evaluate(h[3:],[h[:3]],'missing_suit')['status'],'review')

    def test_meld(self):
        self.assertEqual(evaluate(self.hand[3:],[['9s']*4])['status'],'complete')
        self.assertEqual(evaluate(self.hand[3:],[['1m','2m','3p']])['status'],'review')
        self.assertEqual(snapshot([dict(kind='meld',code='1m')],'basic13')['analysis']['status'],'review')

    def test_invalid(self):
        for h in (['unknown']*13,['1m']*14,[]):
            self.assertEqual(evaluate(h,[])['status'],'review')


class Capture(TestCase):
    @patch('android_capture.command')
    def test_serial(self,cmd):
        buf = BytesIO()
        Image.new('RGB',(400,250),'green').save(buf,format='PNG')
        listing = b'List of devices attached\nphone\tdevice\nemulator-5554\tdevice\n'
        cmd.side_effect = [listing,listing,buf.getvalue()]
        with TemporaryDirectory() as tmp:
            dst = Path(tmp)/'android.png'
            with self.assertRaises(RuntimeError):
                capture(dst,None,'adb')
            capture(dst,'phone','adb')
            self.assertEqual(dst.read_bytes(),buf.getvalue())
            self.assertEqual(cmd.call_args.args[1:],('-s','phone','exec-out','screencap','-p'))

    @patch('android_capture.command')
    def test_unauthorized(self,cmd):
        cmd.return_value = b'phone\tunauthorized\n'
        with self.assertRaises(RuntimeError):
            capture(Path('unused.png'),None,'adb')
        self.assertEqual(cmd.call_count,1)
