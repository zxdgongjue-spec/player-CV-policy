"""Run detection + recognition and classification with oracle boxes side by side."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
from baseline import annotated_frames
from compare import classify
from recognize import frame, templates
from robustness import measure


def evaluate(im, truth, mode, bank, targets, threshold, margin):
    # Run detector before using any coordinates from the annotations.
    rows,_,_,_ = frame(im,mode,bank,targets,threshold,{},margin)
    metrics = measure(truth,rows,set(targets))
    crops = [im.crop(box) for box,_ in truth]
    pred = classify(crops,mode,bank,targets,threshold,margin)
    for (_,label),(value,_,reject) in zip(truth,pred,strict=True):
        metrics['oracle_correct'] += int(label == value)
        metrics['oracle_accepted'] += int(not reject)
        metrics['oracle_accepted_correct'] += int(not reject and label == value)
    return metrics


def run(source, output, split):
    output.mkdir(parents=True,exist_ok=True)
    report = {}
    for mode,threshold,margin in [(7,.75,.02),(8,.82,.01)]:
        bank,targets = templates(source,mode,output)
        counts,details = Counter(),{}
        with ZipFile(source) as archive:
            for path,im,truth in annotated_frames(archive,split,Counter()):
                stats = evaluate(im,truth,mode,bank,targets,threshold,margin)
                details[path] = stats
                counts.update(stats)
        if not counts['reference']:
            raise ValueError('No reference tiles in '+split)
        report[f'A{mode}'] = dict(threshold=threshold,margin=margin,templates=len(bank),
                                  summary=counts,images=details)
        print(f'A{mode}',len(details),'frames',dict(counts),flush=True)
    (output/f'screen-{split}.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--split',choices=['valid','test'],default='valid')
    parser.add_argument('--output',type=Path,default=Path('output'))
    args = parser.parse_args()
    run(args.source,args.output,args.split)
