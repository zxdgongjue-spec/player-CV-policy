"""Optional landscape screen preconditioning, with coordinates mapped to source."""
import numpy as np


def prepare(image):
    if image.width < 480 or image.width <= image.height:
        return image
    if image.width < 1280:
        image = image.resize((1536,round(image.height*1536/image.width)))
    sample = np.asarray(image)[::4,::4]
    white = float(np.percentile(sample.max(axis=2),99.95))
    if 100 <= white < 224:
        image = image.point([min(255,round(v*255/white)) for v in range(256)]*3)
    return image


def source_box(box, work, source):
    return tuple(round(value*end/start) for value,start,end in zip(box,work.size*2,source.size*2))


def separated_faces(image, light=None, cutoff=205):
    """Find isolated light faces when a skin draws crisp gaps between tiles."""
    from scipy import ndimage as nd
    w = image.width
    if light is None:
        light = np.asarray(image).min(2)
    faces = []
    for ys,xs in nd.find_objects(nd.label(light>cutoff)[0]):
        x,y,r,b = xs.start,ys.start,xs.stop,ys.stop
        width,height = r-x,b-y
        if not (.021*w <= min(width,height) and max(width,height) <= .10*w
                and .6 < width/height < 2.15):
            continue
        if min(width,height)<7:
            continue
        a = light[ys,xs]
        # Require a bright rim on each side, even for ink-heavy tiles.
        strips = [a[:height//7],a[-(height//7):],a[:,:width//7],a[:,-(width//7):]]
        if min(np.mean(s>cutoff) for s in strips)<.47 or np.mean(a>cutoff)<.35:
            continue
        faces.append((x,y,r,b))
    return faces


def refine(image, bottom, small):
    """Switch to separate faces only on a board with repeated, clear boundaries."""
    from collections import Counter
    light = np.asarray(image).min(2)
    faces = separated_faces(image,light)
    sizes = Counter((r-x,b-y) for x,y,r,b in faces)
    repeated = sum(n for n in sizes.values() if n>=3)
    if len(faces)<10:
        return bottom,small
    # Strong white interiors allow more tolerance for merged rows and
    # over-segmentation by the projection detector.
    contrast = np.median([np.mean(light[y:b,x:r]>232) for x,y,r,b in faces])
    ratio, support = (.50,.45) if contrast>.30 else (.80,.60)
    if len(faces)<ratio*(len(bottom)+len(small)) or repeated<support*len(faces):
        return bottom,small

    def overlaps(box):
        x,y,r,b = box
        for a,t,c,d in faces:
            area = max(0,min(c,r)-max(x,a))*max(0,min(d,b)-max(y,t))
            if area > .25*min((c-a)*(d-t),(r-x)*(b-y)):
                return True
        return False

    # Recover fragmented faces only when a second threshold yields a
    # rectangle consistent with an existing tile size.
    common = [size for size,n in sizes.items() if n>=3]
    for box in separated_faces(image,light,185):
        x,y,r,b = box
        if not overlaps(box) and any(abs((r-x)/w-1)<.10 and abs((b-y)/h-1)<.20 for w,h in common):
            faces.append(box)

    # Retain the projection-based hand if an animation merges adjacent faces.
    hand = [box for box in bottom if not overlaps(box)]
    table = []
    w,h = image.size
    for box in faces:
        x,y,r,b = box
        if y>.80*h and b>.93*h and b-y>.045*w and r-x<b-y:
            hand.append(box)
        else:
            axis = 'vertical' if r-x > 1.25*(b-y) else 'horizontal'
            table.append(dict(box=box,axis=axis))
    return sorted(hand),table
