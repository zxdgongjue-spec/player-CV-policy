"""Compare A5, A7 and A8 on identical labeled crops without a device."""
import argparse
from collections import Counter
import json
from pathlib import Path
from PIL import Image
from compare import classify
from external_eval import align
from recognize import templates


def metrics(records, predictions, supported):
    counts = Counter()
    groups = {}
    for (row,truth,_),(guess,_,reject) in zip(records,predictions,strict=True):
        if truth not in supported:
            counts['unsupported'] += 1
            counts['unsupported_accepted'] += int(not reject)
            continue
        for name in ('all','image/'+row['image'],'region/'+row['kind'],'class/'+truth):
            c = groups.setdefault(name,Counter())
            c['n'] += 1
            c['correct'] += int(guess==truth)
            c['accepted'] += int(not reject)
            c['safe_hits'] += int(not reject and guess==truth)
    if 'all' not in groups:
        raise ValueError('No matched known classes')
    for c in groups.values():
        c['accuracy'] = c['correct']/c['n']
        c['coverage'] = c['accepted']/c['n']
        c['accepted_accuracy'] = c['safe_hits']/c['accepted'] if c['accepted'] else None
    macro = [c['accuracy'] for k,c in groups.items() if k.startswith('class/')]
    return dict(summary=groups['all'],macro_accuracy=sum(macro)/len(macro),
                other=counts,groups=groups)


def run(args):
    rows,labels = [json.loads(p.read_text(encoding='utf-8-sig')) for p in (args.manifest,args.labels)]
    records = [(r,l,e) for r,l,e in align(rows,labels) if l]
    if not records:
        raise ValueError('No matching labels')
    images = []
    for row,_,_ in records:
        with Image.open(args.manifest.parent/row['path']) as im:
            images.append(im.convert('RGB'))
    args.output.mkdir(parents=True,exist_ok=True)
    bank,targets = templates(args.train,5,args.output)
    supported = set(targets)
    report = dict(matched=len(records),unmatched=len(rows)-len(records),templates=len(bank),runs={})
    for mode,margin in [(5,0.),(7,0.),(7,.02),(7,.04)]:
        key = f'A{mode} margin={margin}'
        preds = classify(images,mode,bank,targets,.75,margin)
        m = metrics(records,preds,supported)
        report['runs'][key] = m
        print(key,dict(m['summary']),dict(m['other']), 'macro',round(m['macro_accuracy'],4))
    bank8,targets8 = templates(args.train,8,args.output)
    if targets.tolist() != targets8.tolist():
        raise ValueError('Template order mismatch')
    for threshold,margin in [(.75,.02),(.82,.01)]:
        key = f'A8 threshold={threshold} margin={margin}'
        preds = classify(images,8,bank8,targets8,threshold,margin)
        m = metrics(records,preds,supported)
        report['runs'][key] = m
        print(key,dict(m['summary']),dict(m['other']), 'macro',round(m['macro_accuracy'],4))
    (args.output/'offline.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',type=Path,default=Path('roboflow-v7.zip'))
    parser.add_argument('--manifest',type=Path,default=Path('output/dataset/manifest.json'))
    parser.add_argument('--labels',type=Path,default=Path('labels.json'))
    parser.add_argument('--output',type=Path,default=Path('output'))
    run(parser.parse_args())
