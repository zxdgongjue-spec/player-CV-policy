import os
from pathlib import Path
import unittest

from PIL import Image
from player_cv import detect, inputs


class TestPlayer(unittest.TestCase):
    def test_blank(self):
        for color in ("black", "white", "green"):
            self.assertEqual(detect(Image.new("RGB", (800, 450), color)), [])

    def test_synthetic(self):
        image = Image.new("RGB", (1000, 600), "green")
        for x in range(100, 900, 60):
            image.paste("white", (x, 500, x+55, 580))
        self.assertEqual(len(detect(image)), 14)

    def test_screenshots(self):
        source = Path(os.environ.get("PLAYER_SAMPLES", "samples"))
        if "PLAYER_SAMPLES" not in os.environ and not any(inputs(source)):
            self.skipTest("Set PLAYER_SAMPLES to Player-CV.zip for screenshot tests")
        files = {Path(name).name: f for name, f in inputs(source)}
        for n, count in enumerate((14, 13, 0, 17), 224934):
            name = f"{n}.webp"
            with self.subTest(name=name):
                self.assertIn(name, files)
                with Image.open(files[name]) as image:
                    boxes = detect(image)
                    self.assertEqual(len(boxes), count)
                    for x, y, r, z in boxes:
                        self.assertTrue(0 <= x < r <= image.width)
                        self.assertTrue(0 <= y < z <= image.height)
                    for a, b in zip(boxes, boxes[1:]):
                        self.assertLessEqual(a[2], b[0])


if __name__ == "__main__":
    unittest.main()
