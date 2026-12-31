"""Offline Mahjong tile segmentation and local HTML review."""
from table_cv import detect_table
from zones import LABELS, classify, normalized
from collections import Counter
import argparse
import base64
import html
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing
from scipy.signal import find_peaks


def spans(mask, gap):
    closed = binary_closing(mask, np.ones(max(1, round(gap))))
    return np.flatnonzero(np.diff(np.r_[0, closed, 0])).reshape(-1, 2)


def detect(image):
    """Return half-open (left, top, right, bottom) boxes in pixels."""
    w, h = image.size
    intensity = np.asarray(image.convert("RGB")).min(axis=2)
    bright = intensity > 125
    boxes = []
    for top, bottom in spans(bright.mean(1) > .29, w * .009):
        if top < h * .73 or bottom - top < w * .04:
            continue
        columns = bright[top:bottom].mean(0)
        for x, end in spans(columns > .12, w * .007):
            if end - x < w * .033:
                continue
            # Upper percentile reduces the influence of dark tile symbols.
            profile = np.percentile(intensity[top:bottom, x:end], 85, axis=0)
            seams, _ = find_peaks(-profile, distance=max(1, w * .042), prominence=15)
            cuts = [x] + [x+i for i in seams if min(i, end-x-i) > .035*w] + [end]
            for left, right in zip(cuts, cuts[1:]):
                if .032*w < right-left < .095*w:
                    boxes.append(tuple(map(int, (left, top, right, bottom))))
    return boxes


def inputs(source):
    extensions = {".webp", ".png", ".jpg", ".jpeg"}
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            for item in archive.infolist():
                if Path(item.filename).suffix.lower() in extensions:
                    yield item.filename, io.BytesIO(archive.read(item))
    else:
        for path in sorted(source.iterdir()) if source.is_dir() else [source]:
            if path.is_file() and path.suffix.lower() in extensions:
                yield path.name, path


def data_uri(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run(source, output):
    results = {}
    table = {}
    zones = {}
    page = ['<meta charset="utf-8"><title>Player CV</title>',
            '<style>body{background:#152531;color:white;margin:4%}svg{width:100%}</style>']
    for name, file in inputs(source):
        with Image.open(file) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        boxes = results[name] = detect(image)
        small = table[name] = detect_table(image, boxes)
        tiles = classify(image, boxes, small)
        counts = Counter(t["kind"] for t in tiles)
        zones[name] = {"counts": counts, "tiles": tiles}
        print(name, dict(counts))
        w, h = image.size
        legend = "　".join(f'<span style="color:{color}">{label} {counts[key]}</span>'
                          for key, (label, color) in LABELS.items())
        page.append(f'<h2>{html.escape(name)}</h2><p>{legend}</p>'
                    f'<svg viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" '
                    f'href="{data_uri(image)}"/>')
        groups = {}
        for i, tile in enumerate(tiles, 1):
            x, y, r, z = tile["box"]
            label, color = LABELS[tile["kind"]]
            title = f'{i} {tile["side"]} {label}'
            page.append(f'<rect x="{x}" y="{y}" width="{r-x}" height="{z-y}" '
                        f'fill="transparent" stroke="{color}" stroke-width="3">'
                        f'<title>{title}</title></rect>')
            key = (tile["side"], label)
            thumbnail = data_uri(normalized(image, tile))
            groups.setdefault(key, []).append(f'<img title="{title}" src="{thumbnail}">')
        page.append("</svg><details><summary>查看分区牌面 · 按屏幕位置旋转</summary>")
        for (side, label), images in groups.items():
            page.append(f'<p>{side} · {label} · {len(images)}</p>' + " ".join(images))
        page.append("</details>")
    if not results:
        raise SystemExit("No images found. Provide a screenshot, directory or ZIP.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "review.html").write_text("".join(page), encoding="utf-8")
    (output / "boxes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output / "table.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    (output / "zones.json").write_text(json.dumps(zones, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?", default=Path("samples"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    run(args.source, args.output)
