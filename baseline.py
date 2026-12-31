"""Roboflow 4-m6w2y v7 CPU template baseline on annotated crops."""
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from io import BytesIO
import argparse
import json
import re
import numpy as np
from PIL import Image

NAMES = ([f'b{i}' for i in range(1,10)] + 'baopai baoting chi gang guo peng'.split()
         + [f'{s}{i}' for s in 'tw' for i in range(1,10)] + ['x2','x3','z'])
CODES = {i: name[1]+dict(b='p',t='s',w='m')[name[0]] for i,name in enumerate(NAMES)
         if re.fullmatch('[btw][1-9]',name)}
CODES[35] = '5z'


def features(im):
    rgb = np.asarray(im.convert('RGB').resize((16,20),Image.Resampling.BILINEAR),dtype=np.float32)
    signal = np.maximum(np.percentile(rgb,90,axis=(0,1))-rgb,0)
    signal[[0,-1]] *= .35
    signal[:,[0,-1]] *= .35
    return (signal/max(np.linalg.norm(signal),1)).ravel().astype(np.float32)


def annotated_frames(z,split,stats):
    seen = set()
    for path in sorted(z.namelist()):
        p = PurePosixPath(path)
        if p.parts[-3:-1] != (split,'images') or p.suffix.lower() not in ('.jpg','.jpeg','.png'):
            continue
        stats['images'] += 1
        source = p.stem.split('.rf.')[0]
        if split=='train' and source in seen:
            continue
        seen.add(source)
        stats['used_images'] += 1
        with Image.open(BytesIO(z.read(path))) as raw:
            im = raw.convert('RGB')
        w,h = im.size
        label = str(p.parent.parent/'labels'/p.with_suffix('.txt').name)
        annotations = []
        for line in z.read(label).decode('utf-8-sig').splitlines():
            cat,*values = line.split()
            if int(cat) not in CODES:
                stats['excluded'] += 1
                continue
            x,y,b,d = map(float,values)
            coords = (round((x-b/2)*w),round((y-d/2)*h),round((x+b/2)*w),round((y+d/2)*h))
            a,t,r,u = coords
            if not (0<=a<r<=w and 0<=t<u<=h):
                raise ValueError(label)
            annotations.append((coords,CODES[int(cat)]))
        yield path, im, annotations


def crops(z,split,stats, transform=features):
    for _,im,annotations in annotated_frames(z,split,stats):
        for coords,code in annotations:
            yield transform(im.crop(coords)),code


def predict(query,bank,labels):
    scores = query @ bank.T
    idx = scores.argmax(axis=1)
    return labels[idx], scores[np.arange(len(idx)),idx]


def run(source,output,split):
    report = {}
    with ZipFile(source) as z:
        config = z.read(next(n for n in z.namelist() if PurePosixPath(n).name=='data.yaml')).decode()
        match = re.search(r'(?m)^names:\s*\[([^\]]+)\]',config)
        if not match or re.findall('[a-z0-9]+', match[1]) != NAMES:
            raise ValueError('Expected v7 class order')
        def load(part):
            stats = report[part] = Counter()
            data = list(crops(z,part,stats))
            if not data:
                raise ValueError('No tile crops in '+part)
            x,y = map(np.asarray,zip(*data))
            stats.update(crops=len(y),classes=len(set(y)))
            return x,y
        bank,labels = load('train')
        query,truth = load(split)
    pred,sim = predict(query,bank,labels)
    ok = pred==truth
    report.update(correct=int(ok.sum()),accuracy=float(ok.mean()),
                  confusion={f'{a}->{b}':n for (a,b),n in Counter(zip(truth[~ok],pred[~ok])).most_common()})
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'templates.npz',bank=bank,labels=labels)
    (output/(split+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,default=Path('output/baseline'))
    parser.add_argument('--split',choices=['valid','test'],default='valid')
    args = parser.parse_args()
    print(json.dumps(run(args.source,args.output,args.split),indent=2))
