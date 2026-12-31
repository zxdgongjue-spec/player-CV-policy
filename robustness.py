"""Paired full-screen stress test. Source annotations are reference boxes, not exhaustive GT."""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import json
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from dataset import digest, iou
from recognize import frame, inputs, templates


def variants(im):
    yield 'original',im
    for f in (.5,.75):
        yield f'scale_{f}',im.resize(tuple(round(v*f) for v in im.size))
    buf = BytesIO()
    im.save(buf,'JPEG',quality=55)
    with Image.open(buf) as jpeg:
        yield 'jpeg55',jpeg.convert('RGB')
    yield 'dim70',ImageEnhance.Brightness(im).enhance(.7)
    yield 'blur1',im.filter(ImageFilter.GaussianBlur(1))


def measure(ref, rows, supported):
    pairs = sorted(((iou(box,r['box']),i,j) for i,(box,_) in enumerate(ref)
                    for j,r in enumerate(rows)),reverse=True)
    used, seen = set(),set()
    counts = Counter(reference=len(ref), detected=len(rows), paired=0,
                     eligible=sum(v in supported for _,v in ref),correct=0,
                     accepted=0,accepted_correct=0,other_accepted=0)
    for score,i,j in pairs:
        if score < .5:
            break
        if i in used or j in seen:
            continue
        used.add(i)
        seen.add(j)
        counts['paired'] += 1
        truth = ref[i][1]
        r = rows[j]
        accepted = not r['rejected']
        if truth in supported:
            counts['correct'] += int(r['raw']==truth)
            counts['accepted'] += int(accepted)
            counts['accepted_correct'] += int(accepted and r['raw']==truth)
        else:
            counts['other_accepted'] += int(accepted)
    counts["unpaired_accepted"] = sum(not row["rejected"] for j,row in enumerate(rows) if j not in seen)
    return counts


def run(args):
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    labels = json.loads(args.labels.read_text(encoding='utf-8-sig'))
    report = {}
    for mode,threshold,margin in [(7,.75,.02),(8,.82,.01)]:
        bank,targets = templates(args.train,mode,out)
        results = report[f'A{mode}'] = {}
        for name,file in inputs(args.source):
            with Image.open(file) as raw:
                im = ImageOps.exif_transpose(raw).convert('RGB')
            key = digest(im)[:20]+'-'
            truth = [(list(map(int,k.split('-')[1:5])),v) for k,v in labels.items() if k.startswith(key)]
            if not truth:
                raise ValueError('Missing original labels for '+name)
            for case,variant in variants(im):
                rows,_,_,_ = frame(variant,mode,bank,targets,threshold,{},margin)
                ref = [([round(x*a/b) for x,a,b in zip(box,variant.size*2,im.size*2)],v)
                       for box,v in truth]
                results.setdefault(case,Counter()).update(measure(ref,rows,set(targets)))
            print(name,mode,flush=True)
        for case,stats in results.items():
            print(case,dict(stats))
        if not results:
            raise ValueError('No images')
        (out/'robustness.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--labels',type=Path,default=Path('labels.json'))
    parser.add_argument('--train',type=Path,default=Path('roboflow-v7.zip'))
    parser.add_argument('--output',type=Path,default=Path('output'))
    run(parser.parse_args())
