"""Run controlled CPU crop experiments. No tuning on evaluation labels."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import re

import numpy as np
from PIL import Image
from baseline import crops, features, NAMES, CODES
from external_eval import align
from player_cv import data_uri

MODES = ['原始 RGB','去边与背景归一化','图案裁剪','梯度方向 HOG','四方向 RGB','四方向 RGB + HOG','融合 + 5 邻居投票','双裁剪 RGB + HOG']


def unit(x):
    return (x / max(float(np.linalg.norm(x)), 1e-6)).astype('f')


def pattern(im, tight):
    # Remove solid padding introduced by ImageOps.pad and suppress edge shading.
    a = np.asarray(im.convert('RGB'))
    y,x = np.where(a.max(2)>24)
    if not len(x):
        return np.zeros((24,24,3),'f')
    a = a[y.min():y.max()+1,x.min():x.max()+1]
    dy,dx = (round(v*.06) for v in a.shape[:2])
    a = a[dy:len(a)-dy,dx:a.shape[1]-dx].astype('f')
    ink = np.clip(np.percentile(a,90,axis=(0,1))-a-18,0,255)
    if tight:
        mask = ink.max(2)>50
        y,x = np.where(mask)
        if len(x)>5:
            t,b = np.percentile(y,[1,99]).round().astype(int)
            l,r = np.percentile(x,[1,99]).round().astype(int)
            ink = ink[t:b+1,l:r+1]
    return np.asarray(Image.fromarray(ink.astype('uint8')).resize((24,24),Image.Resampling.BILINEAR),dtype='f')


def hog(a):
    dy,dx = np.gradient(a.max(2))
    angle = np.arctan2(dy,dx)*8/np.pi % 8
    bins = np.floor(angle).astype(int)
    y,x = np.indices(angle.shape)
    cell = (y//6*4+x//6)*8
    mag = np.hypot(dx,dy)
    def hist(offset, weight):
        return np.bincount((cell+(bins+offset)%8).ravel(),
                           (mag*weight).ravel(),minlength=128)
    h = (hist(0,1-(angle-bins))+hist(1,angle-bins)).reshape(16,8)
    return unit(h/(np.linalg.norm(h,axis=1,keepdims=True)+100)).ravel()


def encode(im, mode, query=False):
    if mode == 7:
        base = encode(im,5,query)
        if not query:
            return base
        # Alternative view for excess borders, leaving the full view available.
        w,h = im.size
        dx,dy = round(.05*w),round(.05*h)
        inner = im.crop((dx,dy,w-dx,h-dy))
        return np.concatenate([base, encode(inner,5,True)])
    if mode == 0:
        return features(im)[None,:]
    a = pattern(im,mode!=1)
    def vector(x):
        if mode == 3:
            return hog(x)
        rgb = unit(x).ravel()
        if mode < 5:
            return rgb
        return unit(np.r_[rgb,hog(x)*.75])
    return np.stack([vector(np.rot90(a,k)) for k in range(4 if query and mode>=4 else 1)])


def classify(images, mode, bank, targets, threshold, margin=0.):
    decisions = []
    for start in range(0,len(images),64):
        batch = np.stack([encode(im,mode,True) for im in images[start:start+64]])
        scores = (batch.reshape(-1,bank.shape[1]) @ bank.T).reshape(len(batch),-1,len(bank)).max(1)
        for row in scores:
            if mode != 6:
                i = int(row.argmax())
                label, best = targets[i], float(row[i])
                weak = best <= 0 or best < threshold
                if margin:
                    rival = row[targets != label].max(initial=-1.)
                    weak = weak or best-float(rival) < margin
                decisions.append((str(label),best,bool(weak)))
                continue
            near = np.argsort(-row,kind='stable')[:5]
            votes = Counter(targets[i] for i in near)
            label = votes.most_common(1)[0][0]
            best = float(row[targets==label].max())
            decisions.append((str(label),best,best < threshold or best <= 0))
    return decisions


def measure(truth, decisions):
    matrix, errors = {}, []
    correct = accepted = hits = 0
    for i,(actual,(pred,score,rejected)) in enumerate(zip(truth,decisions,strict=True)):
        matrix.setdefault(actual,Counter())[pred] += 1
        correct += int(actual==pred)
        accepted += int(not rejected)
        hits += int(not rejected and actual==pred)
        if actual!=pred or rejected:
            errors.append(dict(index=i,truth=actual,pred=pred,score=round(score,4),rejected=rejected))
    return dict(n=len(truth),correct=correct,accuracy=correct/len(truth),
                rejected=len(truth)-accepted,coverage=accepted/len(truth),
                accepted_accuracy=hits/accepted if accepted else None,matrix=matrix,errors=errors)


def load(args):
    sets = {}
    with ZipFile(args.zip) as z:
        config = z.read(next(n for n in z.namelist() if Path(n).name=='data.yaml')).decode()
        match = re.search(r'(?m)^names:\s*\[([^\]]+)\]',config)
        if not match or re.findall('[a-z0-9]+',match[1]) != NAMES:
            raise ValueError('Expected Roboflow v7 class order')
        for split in ['train',args.split]:
            records = list(crops(z,split,Counter(),lambda im:im))
            if not records:
                raise ValueError('No crops for '+split)
            sets[split] = list(zip(*records))
    rows,labels = [json.loads(p.read_text(encoding='utf-8-sig')) for p in [args.manifest,args.labels]]
    supported = set(sets['train'][1])
    samples = []
    for row,label,_ in align(rows,labels):
        if label in supported:
            with Image.open(args.manifest.parent/row['path']) as im:
                samples.append((im.convert('RGB'),label,row['image']))
    if not samples:
        raise ValueError('No eligible external labels')
    sets['external'] = list(zip(*samples))
    return sets


def run(args):
    sets = load(args)
    train,targets = sets.pop('train')
    targets = np.array(targets)
    report = dict(threshold=args.threshold,templates=len(train),results={})
    for mode,desc in enumerate(MODES):
        bank = np.stack([encode(im,mode)[0] for im in train])
        key = 'A'+str(mode)
        result = report['results'][key] = {}
        for split,(images,truth,*sources) in sets.items():
            start = perf_counter()
            decisions = classify(images,mode,bank,targets,args.threshold)
            ms = (perf_counter()-start)*1000/len(images)
            data = result[split] = measure(truth,decisions)
            data['ms'] = round(ms,3)
            if sources:
                data['groups'] = {}
                for name in sorted(set(sources[0])):
                    indices = [i for i,v in enumerate(sources[0]) if v==name]
                    data['groups'][name] = [sum(decisions[i][0]==truth[i] for i in indices),len(indices)]
            print(key,split,data['correct'],len(images),data['rejected'],data['ms'],flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report,sets


def render(report, sets, output):
    page = ['''<!doctype html><meta charset="utf-8"><title>Player CV · CPU 分类实验</title>
<style>body{margin:4%;font:16px/1.55 system-ui;color:#153145;background:#f4f8fa}
table{border-collapse:collapse;background:white}td,th{padding:6px 12px;text-align:right;border-bottom:1px solid #ddd}
th{background:#153145;color:white}details{padding:10px;margin:8px 0;background:white}
summary{cursor:pointer;font-weight:600}figure{display:inline-block;margin:6px;text-align:center;font-size:13px}
img{width:64px;height:88px;object-fit:contain;background:#102638}b{color:#af4016}
.grid td,.grid th{font-size:12px;padding:4px}section{overflow:auto}h2{color:#08736b}</style>
<h1>Player CV　·　CPU 牌面分类对照</h1>''']
    page.append(f'<p>模板 {report["templates"]} 张　·　相似度阈值 {report["threshold"]}（未校准）'
                '　·　按 64 张分批，耗时含特征与匹配，不含训练、读图和检测。</p>'
                '<p>原始正确率计入全部可评估样本。外部集仅统计有模板的已标注牌种。'
                '拒识测试只衡量已知牌，不能反映未知牌拦截率。混淆矩阵按拒识前预测统计。</p>')
    def pct(x):
        return '—' if x is None else f'{x:.2%}'
    for split,(images,truth,*sources) in sets.items():
        title = '外部网图 · 自动切片' if sources else f'Roboflow {split} · 标注框'
        page.append(f'<h2>{title}　/　{len(images)} 张</h2><section><table><tr>'
                    '<th>方案</th><th>正确</th><th>原始正确率</th><th>拒识率</th>'
                    '<th>接受后正确率</th><th>毫秒 / 张</th></tr>')
        panels = []
        for key,result in report['results'].items():
            d = result[split]
            name = MODES[int(key[1:])]
            page.append(f'<tr><td>{key} {name}</td><td>{d["correct"]}</td>'
                        f'<td>{pct(d["accuracy"])}</td><td>{pct(1-d["coverage"])}</td>'
                        f'<td>{pct(d["accepted_accuracy"])}</td><td>{d["ms"]}</td></tr>')
            panels.append(f'<details><summary>{key} {name}　·　混淆矩阵和误判 / 拒识样本</summary>')
            if sources:
                panels.append('　'.join(f'{html.escape(k)} {v[0]}/{v[1]}' for k,v in d['groups'].items()))
            codes = sorted(CODES.values(),key=lambda c:c[::-1])
            panels.append('<section><table class="grid"><tr><th>真值 / 预测</th>'+
                          ''.join(f'<th>{c}</th>' for c in codes)+'</tr>')
            for c in codes:
                panels.append(f'<tr><th>{c}</th>')
                for q in codes:
                    count = d['matrix'].get(c,{}).get(q,0)
                    bg = ('#b3ebda' if c==q else '#ffcfb9') if count else 'white'
                    panels.append(f'<td style="background:{bg}">{count or ""}</td>')
                panels.append('</tr>')
            panels.append('</table></section><p>真值 → 预测　·　相似度　·　m 万 / p 筒 / s 条 / 5z 中</p>')
            for e in d['errors']:
                i = e['index']
                src = html.escape(sources[0][i]) if sources else split
                flag = '<b> 拒识</b>' if e['rejected'] else ''
                panels.append(f'<figure><img loading="lazy" src="{data_uri(images[i])}">'
                              f'<figcaption>{src} #{i}<br>{e["truth"]} → {e["pred"]}'
                              f'<br>{e["score"]}{flag}</figcaption></figure>')
            panels.append('</details>')
        page.append('</table></section>')
        page.extend(panels)
    (output/'report.html').write_text(''.join(page),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('zip',type=Path)
    parser.add_argument('labels',type=Path)
    parser.add_argument('--manifest',type=Path,default=Path('output/dataset/manifest.json'))
    parser.add_argument('--output',type=Path,default=Path('output/compare'))
    parser.add_argument('--split',choices=['valid','test'],default='valid')
    parser.add_argument('--threshold',type=float,default=.75)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('threshold must be in [0,1]')
    render(*run(args),args.output)
