import os
from collections import Counter
from zones import classify, normalized
from pathlib import Path
import unittest

from PIL import Image
from table_cv import detect_table
from player_cv import detect, inputs


class TestPlayer(unittest.TestCase):
    def test_triplet_without_icon(self):
        image = Image.new("RGB", (500, 400), "green")
        small = [dict(axis="horizontal", box=(x, 230, x+30, 270))
                 for x in (100, 130, 160)]
        self.assertEqual([t["kind"] for t in classify(image, [], small)], ["river"]*3)
        image.paste((240, 100, 20), (51, 230, 99, 270))
        self.assertEqual([t["kind"] for t in classify(image, [], small)], ["prompt"]*3)

    def test_blank(self):
        for color in ("black", "white", "green"):
            self.assertEqual(detect(Image.new("RGB", (800, 450), color)), [])

    def test_table_negative(self):
        image = Image.new("RGB", (1000, 600), "green")
        for x in range(100, 900, 60):
            image.paste("white", (x, 500, x+55, 580))
        self.assertEqual(detect_table(image, detect(image)), [])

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
                    small = detect_table(image, boxes)
                    self.assertEqual(len(small), (26, 55, 40, 25)[n-224934])
                    tiles = classify(image, boxes, small)
                    expected = [
                        dict(hand=4, draw=1, meld=9, river=26),
                        dict(hand=10, meld=3, river=55),
                        dict(edge=8, river=32),
                        dict(hand=16, draw=1, river=8, edge=8, prompt=9),
                    ][n-224934]
                    self.assertEqual(Counter(t["kind"] for t in tiles), expected)
                    rivers = Counter(t["side"] for t in tiles if t["kind"] == "river")
                    self.assertEqual([rivers[k] for k in ("top","right","bottom","left")],
                                     [[7,6,7,6],[13,15,14,13],[8,8,8,8],[0,0,0,8]][n-224934])
                    self.assertEqual(normalized(image, tiles[0]).size, (64,88))
                    if n == 224936:
                        # Manually selected interior points in the original screenshot.
                        points = [(1180, 65), (210, 675)]
                        for x, y, dx, dy, size in [
                            (655, 350, 53, 0, 6), (920, 285, 53, 0, 2),
                            (640, 725, 53, 0, 6), (585, 790, 53, 0, 2),
                            (525, 420, 0, 48, 6), (455, 370, 0, 48, 2),
                            (1010, 415, 0, 48, 6), (1080, 650, 0, 48, 2),
                            (210, 500, 0, 48, 3), (1335, 645, 0, 48, 3),
                        ]:
                            points.extend((x+i*dx, y+i*dy) for i in range(size))
                        for tile in small:
                            a, b, c, d = tile["box"]
                            hits = [(u,v) for u,v in points if a <= u < c and b <= v < d]
                            self.assertEqual(len(hits), 1, tile)
                            points.remove(hits[0])
                        self.assertFalse(points)
                    for x, y, r, z in boxes:
                        self.assertTrue(0 <= x < r <= image.width)
                        self.assertTrue(0 <= y < z <= image.height)
                    for a, b in zip(boxes, boxes[1:]):
                        self.assertLessEqual(a[2], b[0])


if __name__ == "__main__":
    unittest.main()
