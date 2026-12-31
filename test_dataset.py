import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from dataset import evaluate, export, match
from audit_yolo import audit


class TestDataset(unittest.TestCase):
    def test_matching(self):
        a = [0,0,10,10]
        self.assertEqual(match([a,a],[a,[20,20,30,30]]), (1,1,1))
        self.assertEqual(match([a],[[0,0,5,10]]), (1,0,0))

    def test_eval(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            pred = {"a":{"tiles":[{"kind":"prompt","box":[0,0,10,10]},
                                  {"kind":"hand","box":[10,0,20,10]}]}}
            (p/"pred").write_text(json.dumps(pred))
            (p/"gt").write_text('{"a":[[10,0,20,10],[20,0,30,10]]}')
            stats = evaluate(p/"pred",p/"gt")
            self.assertEqual((stats["precision"],stats["recall"]), (1,.5))

    def test_zip(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            im = Image.new("RGB",(1000,600),"green")
            for x in range(100,900,60):
                im.paste("white",(x,500,x+55,580))
            im.save(p/"a.png")
            with ZipFile(p/"test.zip","w") as z:
                for split in ("train","valid"):
                    z.write(p/"a.png",split+"/images/a.png")
                    z.writestr(split+"/labels/a.txt","1 .5 .5 .1 .1\n2 1 0 .3 .4")
            info = audit(p/"test.zip")
            self.assertEqual(info["cross_split_duplicates"],1)
            self.assertEqual(info["splits"]["train"]["invalid"],1)
            export(p/"test.zip",p)
            self.assertEqual(len(json.loads((p/"manifest.json").read_text())),14)
            self.assertEqual(len(list(p.rglob("*.png"))),15)
