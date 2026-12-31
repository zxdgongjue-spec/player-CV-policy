"""Compare predicted classes with manually labeled, pre-cropped screenshots."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from baseline import features, predict


def align(rows, labels):
    def key(uid):
        return uid.rsplit('-',1)[0]
    fallback = {}
    for uid, label in labels.items():
        k = key(uid)
        if k in fallback:
            raise ValueError('Ambiguous label ID: '+k)
        fallback[k] = label
    seen = set()
    for row in rows:
        uid = row['id']
        k = key(uid)
        if k in seen:
            raise ValueError('Duplicate crop: '+k)
        seen.add(k)
        yield row, fallback.get(k), uid in labels


def evaluate(model, manifest, labels):
    with np.load(model,allow_pickle=False) as data:
        bank, classes = data['bank'],data['labels']
    rows, manual = [json.loads(p.read_text(encoding='utf-8-sig')) for p in (manifest,labels)]
    results = {}
    for row,label,exact in align(rows,manual):
        counts = results.setdefault(row['image'],dict(total=0,matched=0,fallback=0,eligible=0,correct=0))
        counts['total'] += 1
        if not label:
            continue
        counts['matched'] += 1
        counts['fallback'] += int(not exact)
        if label not in classes:
            continue
        with Image.open(manifest.parent/row['path']) as crop:
            query = features(crop)[None,:]
        predicted,_ = predict(query,bank,classes)
        counts['eligible'] += 1
        counts['correct'] += int(predicted[0]==label)
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('labels',type=Path)
    parser.add_argument('--manifest',type=Path,default=Path('output/dataset/manifest.json'))
    parser.add_argument('--model',type=Path,default=Path('output/baseline/templates.npz'))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model,args.manifest,args.labels),indent=2))
