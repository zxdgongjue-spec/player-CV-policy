"""Geometric candidates only. Do not infer game state from counts."""
import numpy as np
from PIL import Image, ImageOps

LABELS = {
    "hand": ("手牌", "#ff6086"), "meld": ("副露候选", "#c78aff"),
    "draw": ("摸牌候选", "#ffe15b"), "river": ("牌河候选", "#00ebff"),
    "edge": ("外沿明牌", "#72ff87"), "prompt": ("操作提示", "#ff922e"),
}


def prompt_indices(image, small):
    """Require an isolated horizontal triplet next to an orange action icon."""
    rgb = np.asarray(image.convert("RGB"))
    found = set()
    rows = {}
    for i, tile in enumerate(small):
        x, y, r, z = tile["box"]
        if tile["axis"] == "horizontal" and y > image.height*.52:
            rows.setdefault((y, z), []).append((x, r, i))
    for (y, z), row in rows.items():
        group = []
        for x, r, i in sorted(row) + [(image.width+1, 0, -1)]:
            if group and x != group[-1][1]:
                if len(group) == 3:
                    left, end, _ = group[0]
                    patch = rgb[y:z, max(0, left-round(1.7*(end-left))):left]
                    if patch.size:
                        red, green, blue = patch.transpose(2, 0, 1)
                        orange = (red > 160) & (green < 160) & (blue < 90)
                        if orange.mean() > .22:
                            found.update(item[2] for item in group)
                group = []
            group.append((x, r, i))
    return found


def classify(image, bottom, small):
    w, h = image.size
    tiles = []
    if bottom:
        widths = [r-x for x, _, r, _ in bottom]
        gaps = [0] + [b[0]-a[2] for a,b in zip(bottom, bottom[1:])]
        typical = float(np.median(widths[-4:]))
        # Smaller exposed groups or a separated triplet at the left edge.
        split = 0
        for i in range(3, len(bottom)-1, 3):
            if (max(widths[:i]) < .85*typical and widths[i] >= .9*typical
                    or gaps[i] > .2*typical):
                split = i
                break
        for i, box in enumerate(bottom):
            kind = "meld" if i < split else "hand"
            if i == len(bottom)-1 and gaps[i] > .2*typical:
                kind = "draw"
            tiles.append(dict(box=box, side="bottom", kind=kind, rotation_ccw=0))
    prompts = prompt_indices(image, small)
    for i, tile in enumerate(small):
        x,y,r,z = tile["box"]
        cx, cy = (x+r)/(2*w), (y+z)/(2*h)
        if tile["axis"] == "vertical":
            side = "left" if cx < .5 else "right"
            edge = min(cx, 1-cx) < .145
        else:
            side = "top" if cy < .5 else "bottom"
            edge = cy < .18 or cy > .86
        kind = "edge" if edge else "river"
        if i in prompts:
            side, kind = "ui", "prompt"
        rotation = {"left": 90, "right": 270}.get(side, 0)
        tiles.append(dict(box=tile["box"], side=side, kind=kind, rotation_ccw=rotation))
    return tiles


def normalized(image, tile):
    crop = image.crop(tile["box"]).rotate(tile["rotation_ccw"], expand=True)
    return ImageOps.pad(crop, (64, 88), method=Image.Resampling.LANCZOS)
