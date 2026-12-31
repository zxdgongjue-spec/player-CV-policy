"""Offline screenshot recognition with optional human-label evaluation."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from baseline import NAMES, crops
from compare import classify as predict, encode
from screen import prepare, source_box, refine
from dataset import digest
from mahjong import PROFILES, snapshot
from external_eval import align
from player_cv import inputs, detect, detect_table, data_uri
from zones import classify, normalized, LABELS


def chinese(code):
    if re.fullmatch('[1-9][mps]', code):
        return '一二三四五六七八九'[int(code[0])-1] + dict(m='万',p='筒',s='条')[code[1]]
    if re.fullmatch('[1-7]z', code):
        return ['东','南','西','北','红中','发财','白板'][int(code[0])-1]
    return {'unknown':'未知','reject':'误框'}.get(code,'其他')


def templates(path, mode, output):
    # Invalidate when archive metadata or feature implementation changes.
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns,
           Path(__file__).with_name('compare.py').stat().st_mtime_ns, mode)
    cache = output/f'bank-A{mode}.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data['key']) == json.dumps(key):
                return data['bank'], data['targets']
    with ZipFile(path) as archive:
        config = archive.read(next(n for n in archive.namelist() if Path(n).name=='data.yaml')).decode()
        match = re.search(r'(?m)^names:\s*\[([^\]]+)\]', config)
        if not match or re.findall('[a-z0-9]+',match[1]) != NAMES:
            raise ValueError('Expected Roboflow v7 class order')
        rows = list(crops(archive,'train',Counter(),lambda im: encode(im,mode)[0]))
    if not rows:
        raise ValueError('No train crops')
    bank,targets = map(np.asarray,zip(*rows))
    np.savez(cache,key=json.dumps(key),bank=bank,targets=targets)
    return bank,targets


def frame(im, mode, bank, targets, threshold, labels, margin=0.):
    start = perf_counter()
    source = im
    if mode == 8:
        im = prepare(source)
    bottom = detect(im)
    small = detect_table(im,bottom)
    if mode == 8:
        bottom,small = refine(im,bottom,small)
    tiles = classify(im,bottom,small)
    rows, patches = [], []
    key = digest(source)[:20]
    for tile in tiles:
        if tile['kind']=='prompt':
            continue
        crop = normalized(im,tile)
        tile = dict(tile,box=source_box(tile["box"],im,source))
        uid = key+'-'+'-'.join(map(str,tile['box']))+'-'+digest(crop)[:12]
        rows.append(dict(id=uid,**tile))
        patches.append(crop)
    mid = perf_counter()
    decisions = predict(patches,mode,bank,targets,threshold,margin)
    end = perf_counter()
    supported = set(targets)
    stats = Counter(total=len(rows),prompts=len(tiles)-len(rows),matched=0,fallback=0,
                    eligible=0,correct=0,rejected=0,accepted_known=0,accepted_correct=0,
                    unsupported=0,unsupported_rejected=0)
    for (row,truth,exact),(pred,score,reject) in zip(align(rows,labels),decisions,strict=True):
        eligible = truth in supported
        stats.update(matched=int(bool(truth)),fallback=int(bool(truth) and not exact),
                     eligible=int(eligible),correct=int(eligible and truth==pred),
                     rejected=int(reject),accepted_known=int(eligible and not reject),
                     accepted_correct=int(eligible and not reject and truth==pred),
                     unsupported=int(bool(truth) and not eligible),
                     unsupported_rejected=int(bool(truth) and not eligible and reject))
        row.update(raw=pred,code='unknown' if reject else pred,similarity=round(score,5),
                   truth=truth,eligible=eligible,rejected=reject,
                   error=eligible and truth!=pred)
    return rows,patches,stats,dict(detection_ms=round(1000*(mid-start),2),
                                  classification_ms=round(1000*(end-mid),2))


def panel(name, im, rows, patches, stats, output, index, run_id):
    w,h = im.size
    parts = [f'<h2>{escape(name)}</h2><p>候选 {len(rows)}　拒识 {stats["rejected"]}　'
             f'已知类首选正确 {stats["correct"]}/{stats["eligible"]}　排除提示 {stats["prompts"]}</p>',
             f'<svg viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" href="{data_uri(im)}"/>']
    cards = []
    for n,(t,patch) in enumerate(zip(rows,patches),1):
        for folder,flag in [('errors',t['error']),('unknown',t['rejected'])]:
            if flag:
                path = output/folder/run_id/f'{index:04d}-{n:03d}.png'
                patch.save(path)
        a,b,r,z = t['box']
        other = bool(t['truth']) and not t['eligible']
        color = ('#ffbf44' if t['rejected'] else '#ff5378' if t['error']
                 else '#cd98ff' if other else '#49f6da')
        size = min(24,(r-a)/2.4)
        label = chinese(t['code'])
        title = f'#{n} {LABELS[t["kind"]][0]} · 首选 {chinese(t["raw"])} {t["similarity"]:.3f}'
        if t['truth']:
            title += ' · 标注 '+chinese(t['truth'])
        parts.append(f'<g><title>{title}</title><rect x="{a}" y="{b}" width="{r-a}" height="{z-b}" '
                     f'fill="transparent" stroke="{color}" stroke-width="2"/>'
                     f'<text x="{(a+r)/2}" y="{b+size}" text-anchor="middle" font-size="{size}" '
                     f'paint-order="stroke" stroke="#10212c" stroke-width="4" fill="{color}">{label}</text></g>')
        flags = (' error' if t['error'] else '')+(' reject' if t['rejected'] else '')
        if t['truth'] and not t['eligible']:
            flags += ' other'
        if other and not t['rejected']:
            flags += ' review'
        cards.append(f'<article class="tile{flags}" style="border-color:{color}"><img src="{data_uri(patch)}">'
                     f'<strong>{label}</strong><br>{title}'
                     f'{" · 误判" if t["error"] else ""}{" · 不计分" if "other" in flags else ""}</article>')
    return ''.join(parts+['</svg><section>',*cards,'</section>'])


def run(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    if getattr(args,'android',False):
        from android_capture import capture
        args.source = capture(out/'android.png',args.serial,args.adb_path)
    mode = int(args.model[1])
    labels = json.loads(args.labels.read_text(encoding='utf-8-sig')) if args.labels else {}
    start = perf_counter()
    bank,targets = templates(args.train,mode,out)
    timing = dict(template_ms=round((perf_counter()-start)*1000,2),frames=[])
    report = dict(model=args.model,margin=getattr(args,"margin",0.),threshold=args.threshold,templates=len(bank),images=[])
    total = Counter()
    panels = []
    states = []
    from datetime import datetime
    run_id = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    report['crop_run'] = run_id
    for folder in ['errors','unknown']:
        directory = out/folder/run_id
        directory.mkdir(parents=True, exist_ok=True)
    for index,(name,file) in enumerate(inputs(args.source),1):
        with Image.open(file) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
        rows,patches,stats,times = frame(im,mode,bank,targets,args.threshold,labels,getattr(args,"margin",0.))
        state = snapshot(rows,getattr(args,'rules','basic13'))
        states.append(dict(image=name,**state))
        total.update(stats)
        report['images'].append(dict(name=name,stats=stats,tiles=rows))
        timing['frames'].append(dict(name=name,**times))
        panels.append(panel(name,im,rows,patches,stats,out,index,run_id))
        print(name,dict(stats),times)
    if not panels:
        raise ValueError('No screenshots found')
    report['summary'] = total
    for filename,obj in [('state',states),('recognition',report),('performance',timing)]:
        (out/(filename+'.json')).write_text(json.dumps(obj,indent=2),encoding='utf8')
    page = Path(__file__).with_name('recognition.html').read_text(encoding='utf8')
    header = (f'{args.model}　·　{len(bank)} 个模板　·　阈值 {args.threshold}　·　最小分差 {report["margin"]}　·　'
              f'{total["total"]} 个候选　·　拒识 {total["rejected"]}')
    if total['eligible']:
        header += f'　·　已知类首选正确 {total["correct"]}/{total["eligible"]}'
    else:
        header += '　·　无可计分标注'
    (out/'recognition.html').write_text(page.replace('<!--summary-->',header)+''.join(panels),encoding='utf8')
    print(out/'recognition.html',dict(total))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path,nargs='?')
    parser.add_argument('--android',action='store_true')
    parser.add_argument('--serial')
    parser.add_argument('--adb-path')
    parser.add_argument('--rules',choices=sorted(PROFILES),default='basic13')
    parser.add_argument('--train',type=Path,default=Path('roboflow-v7.zip'))
    parser.add_argument('--model',choices=[f'A{i}' for i in range(9)],default='A5')
    parser.add_argument('--margin',type=float,default=0.)
    parser.add_argument('--threshold',type=float,default=.75)
    parser.add_argument('--output',type=Path,default=Path('output'))
    parser.add_argument('--labels',type=Path,default=Path('labels.json') if Path('labels.json').is_file() else None)
    args = parser.parse_args()
    if not 0 <= args.margin <= 1 or (args.model == 'A6' and args.margin):
        parser.error('margin must be in [0,1] and zero for A6')
    if not 0 <= args.threshold <= 1:
        parser.error('threshold must be in [0,1]')
    if bool(args.source)==args.android:
        parser.error('Choose one screenshot source or --android')
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
