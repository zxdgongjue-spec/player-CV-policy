"""Offline crop review and independent detection evaluation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps
from player_cv import inputs, detect, detect_table, classify, normalized, data_uri


def digest(im):
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()


def export(source, output):
    rows, seen = [], set()
    output.mkdir(parents=True, exist_ok=True)
    for name, file in inputs(source):
        with Image.open(file) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        key = digest(im)
        if key in seen:
            continue
        seen.add(key)
        bottom = detect(im)
        for tile in classify(im, bottom, detect_table(im, bottom)):
            if tile["kind"] == "prompt":
                continue
            crop = normalized(im, tile)
            uid = key[:20]+"-"+"-".join(map(str,tile["box"]))+"-"+digest(crop)[:12]
            folder = output/"crops"/key[:20]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/(uid+".png")
            crop.save(path)
            rows.append(dict(id=uid, image=name, group=key, split="dev",
                             path=path.relative_to(output).as_posix(), **tile))
    if not seen:
        raise ValueError("No images found")
    (output/"manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    cards = [dict(id=r["id"], info=f'{r["image"]} · {r["side"]} · {r["kind"]}',
                  src=data_uri(Image.open(output/r["path"]))) for r in rows]
    template = Path(__file__).with_name("label.html").read_text(encoding="utf8")
    payload = json.dumps(cards).replace("<", r"\u003c")
    (output/"label.html").write_text(template.replace("/*CARDS*/",payload), encoding="utf8")
    print(len(seen), "unique images,", len(rows), "crops", Counter(r["kind"] for r in rows))


def iou(a, b):
    x,y,r,z = a
    l,t,u,v = b
    shared = max(0,min(r,u)-max(x,l))*max(0,min(z,v)-max(y,t))
    return shared/((r-x)*(z-y)+(u-l)*(v-t)-shared)


def match(pred, truth):
    pairs = sorted(((iou(p,t),i,j) for i,p in enumerate(pred)
                    for j,t in enumerate(truth)), reverse=True)
    used, found = set(), set()
    for score,i,j in pairs:
        if score >= .5 and i not in used and j not in found:
            used.add(i)
            found.add(j)
    return len(used), len(pred)-len(used), len(truth)-len(found)


def evaluate(predictions, annotations):
    pred, gt = [json.loads(p.read_text(encoding="utf-8-sig")) for p in (predictions, annotations)]
    if not gt:
        raise ValueError("No annotated images")
    tp = fp = fn = 0
    for name, boxes in gt.items():
        if name not in pred:
            raise ValueError("Missing prediction for "+name)
        for x,y,r,z in boxes:
            if not (0 <= x < r and 0 <= y < z):
                raise ValueError(name)
        detected = [t["box"] for t in pred[name]["tiles"] if t["kind"] != "prompt"]
        a,b,c = match(detected, boxes)
        print(name, "TP FP FN", a,b,c)
        tp,fp,fn = tp+a,fp+b,fn+c
    return dict(images=len(gt), tp=tp,fp=fp,fn=fn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/dataset"))
    parser.add_argument("--truth", type=Path)
    args = parser.parse_args()
    if args.truth:
        print(json.dumps(evaluate(args.source,args.truth)))
    else:
        export(args.source,args.output)
