"""Give the roofs their unit-by-unit numbers (Ben, December 29, 2026).

The other tools and roof_shapes.json still use the older numbers. This is the last
step after them: python3 tools/renumber.py. The old-to-new list is roof_numbers.json;
it is fixed, so a later change to a roof's height or slope never renumbers it.
"""
import json, re, hashlib, pathlib, numpy as np, shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

T = pathlib.Path(__file__).parent; MODEL = T.parent/'roofs/model.json'; PAGE = T.parent/'roofs/index.html'
NEW = json.loads((T/'roof_numbers.json').read_text()); D = json.loads(MODEL.read_text())
if D[-1].get('num') == 'unit': raise SystemExit('already renumbered')


def plane(p): p = np.array(p, float); return np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)[0]
def at(k, x, y): return k[0]*x+k[1]*y+k[2]


def refit(b, s, n):   # the number got longer or shorter: biggest label of the new shape that stays clear of other roofs and boxes
    l = np.array(s['l'], float); k = plane(l); c = l[:, :2].mean(0); r = l[1, :2]-l[0, :2]; r /= np.hypot(*r); u = np.array([-r[1], r[0]])
    if u @ (l[3, :2]-l[0, :2]) < 0: u = -u
    h0 = np.hypot(*(l[3, :2]-l[0, :2])); asp = .62*n+.1; own = Polygon([p[:2] for p in s['r'][0]]).buffer(0); hide = []
    for o in b['s']:
        if o is s: continue
        q = Polygon([p[:2] for p in o['r'][0]]).buffer(0).intersection(own)
        if q.area > .02 and at(plane(o['r'][0]), *q.centroid.coords[0]) > at(k, *q.centroid.coords[0]): hide.append(q)
    for x, y, z0, z1, w, d, g in b['b']:
        a = np.radians(g); e = np.array([np.cos(a), np.sin(a)]); f = np.array([-e[1], e[0]])
        hide.append(Polygon([(x, y)+e*i*w/2+f*j*d/2 for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]).buffer(.05))
    hide += [Polygon([p[:2] for p in q['p']]).buffer(.05) for q in b['p']]
    free = own.difference(unary_union(hide)) if hide else own; free = free.buffer(-.1); q = Polygon(l[:, :2])
    if free.is_empty: raise SystemExit('no room for the label')
    quad = lambda c, h: Polygon([c-r*h*asp/2-u*h/2, c+r*h*asp/2-u*h/2, c+r*h*asp/2+u*h/2, c-r*h*asp/2+u*h/2])
    x0, y0, x1, y1 = free.bounds; g = np.stack(np.meshgrid(np.arange(x0, x1, .1), np.arange(y0, y1, .1)), -1).reshape(-1, 2); g = g[shapely.contains_xy(free, g[:, 0], g[:, 1])]; g = np.r_[[c], g[np.argsort(((g-c)**2).sum(1))]]
    shapely.prepare(free); lo, hi, best = .15, max(h0, 1.6), None
    for _ in range(8):
        h = (lo+hi)/2; ok = next((p for p in g if free.contains(quad(p, h))), None)
        if ok is None: hi = h
        else: best = (ok, h); lo = h
    p, h = best; s['l'] = [[round(float(x), 3), round(float(y), 3), round(float(at(k, x, y)), 3)] for x, y in list(quad(p, h).exterior.coords)[:4]]
    return h0, h


for b in D[:-1]:
    deck = [s for s in b['s'] if s.get('k') == 'deck']; roof = [s for s in b['s'] if s.get('k') != 'deck']
    for s in roof:
        o, n = s['id'], NEW[s['id']]
        if len(o) != len(n): print(o, '->', n, 'label height %.2f -> %.2f' % refit(b, s, len(n)))
    for s in roof: s['id'] = NEW[s['id']]
    roof.sort(key=lambda s: int(s['id'][1:])); b['s'] = roof+deck
    assert [s['id'] for s in roof] == [f"{b['k']}{i+1}" for i in range(len(roof))]
D[-1]['num'] = 'unit'; del D[-1]['v']; ver = hashlib.sha1(json.dumps(D, separators=(',', ':')).encode()).hexdigest()[:8]; D[-1]['v'] = ver
MODEL.write_text('[\n'+',\n'.join(json.dumps(b, separators=(',', ':'), ensure_ascii=False) for b in D)+'\n]\n')
h, k = re.subn(r"VER='\w+',DATA='model\.json\?v=\w+'", f"VER='{ver}',DATA='model.json?v={ver}'", PAGE.read_text()); assert k == 1; PAGE.write_text(h); print('version', ver)
