"""Pure hand-shape rules. No scoring or action authorization."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json

TILES = tuple(f'{n}{s}' for s in 'mpsz' for n in range(1,8 if s=='z' else 10))
PROFILES = json.loads(Path(__file__).with_name('rules.json').read_text(encoding='utf8'))


@lru_cache(maxsize=50000)
def groups(counts):
    if not any(counts):
        return True
    i = next(i for i,n in enumerate(counts) if n)
    options = [(i,i,i)] if counts[i]>=3 else []
    if i < 27 and i%9 <= 6 and counts[i+1] and counts[i+2]:
        options.append((i,i+1,i+2))
    for option in options:
        rest = list(counts)
        for j in option:
            rest[j] -= 1
        if groups(tuple(rest)):
            return True
    return False


def shape(hand, melds, rule):
    counts = Counter(hand)
    suits = {v[1] for v in hand+sum(melds,[]) if v[1]!='z'}
    if len(suits)>rule['max_suits']:
        return None
    if not melds and len(hand)==14:
        if rule['seven_pairs'] and len(counts)==7 and set(counts.values())=={2}:
            return 'seven_pairs'
        if rule['orphans'] and set(hand)=={v for v in TILES if v.endswith('z') or v[0] in '19'}:
            return 'orphans'
    for tile,n in counts.items():
        if n>=2 and groups(tuple(counts[v]-2*(v==tile) for v in TILES)):
            return 'standard'
    return None


def evaluate(hand, melds, profile='basic13'):
    """hand includes any draw. Each confirmed meld is a list of 3 or 4 tiles."""
    rule = PROFILES[profile]
    hand = list(hand)
    melds = [list(m) for m in melds]
    deck = TILES if rule['honors'] else TILES[:27]
    counts = Counter(hand+sum(melds,[]))
    issues = []
    if set(counts)-set(deck):
        issues.append('unknown_or_disallowed_tile')
    if any(n>4 for n in counts.values()):
        issues.append('over_four_copies')
    for m in melds:
        if len(m) in (3,4) and len(set(m))==1:
            continue
        if (len(m)==3 and rule['chi'] and all(v in TILES[:27] for v in m)
                and len({v[1] for v in m})==1 and len(set(m))==3
                and int(max(m)[0])-int(min(m)[0])==2):
            continue
        issues.append('invalid_meld')
    size = 3*(rule['groups']-len(melds))+2
    if size<2 or len(hand) not in (size-1,size):
        issues.append('unexpected_tile_count')
    if issues:
        return dict(status='review',issues=issues)
    if len(hand)==size:
        kind = shape(hand,melds,rule)
        return dict(status='complete' if kind else 'incomplete',shape=kind)
    waits = [v for v in deck if counts[v]<4 and shape(hand+[v],melds,rule)]
    return dict(status='waiting' if waits else 'not_ready',waits=waits)


def snapshot(rows, profile):
    sections = {k:[] for k in ('hand','draw','meld','edge')}
    rivers = {k:[] for k in ('top','bottom','left','right')}
    for tile in rows:
        kind = tile['kind']
        if kind in sections:
            sections[kind].append(tile['code'])
        elif kind=='river':
            rivers[tile['side']].append(tile['code'])
    if sections['meld']:
        result = dict(status='review',issues=['confirm_meld_groups'])
    else:
        result = evaluate(sections['hand']+sections['draw'],[],profile)
    return dict(profile=profile,source='unverified_cv',rivers=rivers,**sections,analysis=result)
