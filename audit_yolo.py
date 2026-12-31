"""Read a trusted local YOLO detection ZIP without extracting it."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import PurePosixPath
from zipfile import ZipFile
from PIL import Image
from dataset import digest


def audit(source):
    splits = {}
    seen = defaultdict(set)
    configs = []
    with ZipFile(source) as archive:
        names = set(archive.namelist())
        for name in sorted(names):
            path = PurePosixPath(name)
            if path.name in ("data.yaml","data.yml"):
                configs.append(archive.read(name).decode("utf-8-sig"))
            if path.parent.name != "images" or path.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}:
                continue
            split = path.parent.parent.name
            stats = splits.setdefault(split, dict(images=0, missing=0, empty=0,
                                                  invalid=0, polygons=Counter(), classes=Counter()))
            stats["images"] += 1
            with Image.open(BytesIO(archive.read(name))) as im:
                seen[digest(im.convert("RGB"))].add(split)
            label = str((path.parent.parent/"labels"/path.name).with_suffix(".txt"))
            if label not in names:
                stats["missing"] += 1
                continue
            lines = archive.read(label).decode("utf-8-sig").strip().splitlines()
            stats["empty"] += int(not lines)
            for line in lines:
                try:
                    cat, *values = line.split()
                    if len(values) >= 6 and len(values)%2 == 0 and int(cat)>=0:
                        if not all(0 <= float(v) <= 1 for v in values):
                            raise ValueError
                        stats["polygons"][int(cat)] += 1
                        continue
                    x,y,w,h = map(float,values)
                    idx = int(cat)
                    if not (idx >= 0 and 0 < w <= 1 and 0 < h <= 1 and
                            w/2-1e-5 <= x <= 1-w/2+1e-5 and h/2-1e-5 <= y <= 1-h/2+1e-5):
                        raise ValueError
                    stats["classes"][idx] += 1
                except ValueError:
                    stats["invalid"] += 1
    if not splits:
        raise ValueError("Expected split/images and split/labels in YOLO detection ZIP")
    return dict(splits=splits, unique_images=len(seen),
                cross_split_duplicates=sum(len(s)>1 for s in seen.values()),
                yaml_text=configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip")
    args = parser.parse_args()
    print(json.dumps(audit(args.zip), indent=2))
