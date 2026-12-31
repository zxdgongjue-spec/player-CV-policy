"""Find small, axis-aligned face-up tile candidates on a landscape board."""
import numpy as np
from scipy import ndimage as nd


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def detect_table(image, bottom=()):
    w, h = image.size
    light = np.asarray(image.convert("RGB")).min(2)
    bright = light > 174
    for x, y, r, z in bottom:
        bright[y:z, x:r] = False
    # Remove isolated text strokes, then bridge the gaps between neighbors.
    opened = nd.minimum_filter(bright, max(1, round(w*.0026)))
    opened = nd.maximum_filter(opened, max(1, round(w*.0026)))
    mask = nd.binary_closing(opened, np.ones((max(1, round(w*.004)),)*2))
    mask = nd.binary_fill_holes(mask)
    result = []
    for ys, xs in nd.find_objects(nd.label(mask)[0]):
        x, y = xs.start, ys.start
        width, height = xs.stop-x, ys.stop-y
        if min(width, height) < .02*w or max(width, height) > .49*w:
            continue
        if not .09*w < x+width/2 < .91*w or y > .88*h:
            continue
        vertical = height > width
        region = mask[ys, xs]
        if vertical:
            region = region.T
        depth, length = region.shape
        if depth > .10*w:
            continue
        # A stepped outline may contain a short second row or column.
        lanes = 2 if depth > .06*w and length > depth*1.6 else 1
        for i in range(lanes):
            lo, hi = i*depth//lanes, (i+1)*depth//lanes
            band = region[lo:hi]
            active = band.mean(0) > .36
            active = nd.grey_closing(active, size=max(1, round(.012*w)))
            for start, stop in runs(active):
                span = stop-start
                if span < .018*w:
                    continue
                if lanes == 1 and length < depth*1.55:
                    if region.mean() < .74 or length < depth*1.15:
                        continue
                    vertical = width > height
                    coords = (x,y,x+width,y+height)
                    result.append(dict(box=coords, axis="vertical" if vertical else "horizontal"))
                    continue
                if lanes == 1 and start < depth*.45:
                    start = 0
                patch = light[ys,xs]
                if vertical:
                    patch = patch.T
                stripe = patch[lo:hi, start:stop]
                pitch = (hi-lo)*(.66 if vertical else .77)
                n = max(1, round((stop-start)/pitch))
                scores = {}
                for k in range(max(1,n-2),n+3) if not vertical else ():
                    step = (stop-start)/k
                    if not .78 < step/pitch < 1.23:
                        continue
                    if k == 1:
                        scores[k] = 0
                        continue
                    profile = np.percentile(stripe, 85, axis=0)
                    seams = np.rint(np.arange(1,k)*step).astype(int)
                    scores[k] = round(np.mean(nd.minimum_filter1d(profile, 7)[seams]) + 90*abs(step/pitch-1))
                if vertical:
                    # Side columns are foreshortened. Dense paired columns
                    # use a smaller pitch than a short, staggered formation.
                    ratio = .66 if lanes == 1 else (.60 if length/depth > 2.8 else .70)
                    n = max(1, round((stop-start)/((hi-lo)*ratio)))
                elif scores:
                    n = min(scores, key=scores.get)
                edges = np.linspace(start, stop, n+1).round().astype(int)
                for a, b in zip(edges, edges[1:]):
                    coords = ((x+lo, y+a, x+hi, y+b) if vertical
                              else (x+a, y+lo, x+b, y+hi))
                    result.append(dict(box=tuple(map(int, coords)),
                                       axis="vertical" if vertical else "horizontal"))
    return result
