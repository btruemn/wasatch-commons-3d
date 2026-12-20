"""Stretch each roof section out to the real edge of its roof.

Section outlines were traced a little inside the roof, so a band of the building's own roof
(the eave overhang and the trim) showed outside the outline. For each section this takes the
building's roof faces that lie in the same plane, touch the section and belong to no other
section, and grows the section over them. Areas are scaled to match.
Runs after fix_porches.py, before fix_labels.py.
"""
import json, math, pathlib
import numpy as np, shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
P = pathlib.Path(__file__).resolve().parent.parent / 'roofs' / 'model.json'
d = json.loads(P.read_text())

def plane(r):
    A = np.array([[p[0], p[1], 1] for p in r]); Z = np.array([p[2] for p in r])
    a, b, c = np.linalg.lstsq(A, Z, rcond=None)[0]
    return (lambda x, y: a*x + b*y + c), np.array([-a, -b, 1.]) / math.hypot(a, b, 1)

def square_corners(U, others, short=.45):
    """Fill small bites and chamfers at corners: where a run of short edges joins two long
    edges that meet at an angle, run the long edges on to their corner."""
    for _ in range(20):
        pts = list(U.exterior.coords)[:-1]; n = len(pts); done = False
        for i in range(n):
            for m in (1, 2, 3, 4):
                if m + 3 > n: break
                ch = [pts[(i+j) % n] for j in range(m+1)]
                if any(math.dist(ch[j], ch[j+1]) > short for j in range(m)): continue
                a0, a1 = np.array(pts[(i-1) % n]), np.array(ch[0]); b0, b1 = np.array(ch[-1]), np.array(pts[(i+m+1) % n])
                d1, d2 = a1-a0, b1-b0
                if min(np.linalg.norm(d1), np.linalg.norm(d2)) < short: continue
                cr = d1[0]*d2[1]-d1[1]*d2[0]
                if abs(cr) < math.sin(math.radians(30))*np.linalg.norm(d1)*np.linalg.norm(d2): continue
                s_ = ((b0-a0)[0]*d2[1]-(b0-a0)[1]*d2[0])/cr; X = a0+s_*d1
                if max(math.dist(X, q) for q in ch) > .8: continue
                new = [pts[(i+j) % n] for j in range(m+1, n)] + [tuple(X)]
                Q = Polygon(new)
                if not Q.is_valid or not 0 < Q.area-U.area < .3 or Q.difference(U).intersection(others).area > .01: continue
                U = Q; done = True; break
            if done: break
        if not done: break
    return U

# Porch roofs drawn from Ben's photos (tools/fix_porches.py) already reach their real edges, and
# growing them fills in the small L where the strip runs up beside the porch.
PORCHES = {'L1', 'L2', 'L4', 'L7', 'M1', 'M2', 'J7', 'J9', 'J11', 'E1', 'D10'}
grown = []
R = .35
for b in d[:-1]:
    V, F = b['v'], b['f']
    tris = []
    for i in range(len(F)//3):
        q = np.array([V[F[i*3+k]*3:F[i*3+k]*3+3] for k in range(3)], float)/100
        n = np.cross(q[1]-q[0], q[2]-q[0]); L = np.linalg.norm(n)
        if L < 1e-6: continue
        n /= L
        if n[2] < 0: n = -n
        if n[2] < .3: continue
        T = Polygon(q[:, :2])
        if T.area < 1e-4: continue
        tris.append((q, n, T))
    secs = [s for s in b['s'] if s.get('k') not in ('deck', 'glass') and len(s['r']) == 1 and s['id'] not in PORCHES]
    polys = {s['id']: Polygon([p[:2] for p in s['r'][0]]).buffer(0) for s in b['s']}
    for s in secs:
        zf, nrm = plane(s['r'][0]); Ps = polys[s['id']]
        def near(k, g):                     # only sections at about the same height block growth
            c = g.representative_point(); o = next(x for x in b['s'] if x['id'] == k)
            return abs(plane(o['r'][0])[0](c.x, c.y) - zf(c.x, c.y)) < .35
        others = unary_union([g.buffer(-.02) for k, g in polys.items() if k != s['id'] and near(k, g)])
        reach = Ps.buffer(.9, join_style=2)
        add = []
        for q, n, T in tris:
            if abs(np.dot(n, nrm)) < .985: continue
            if not T.intersects(reach): continue
            if max(abs(p[2] - zf(p[0], p[1])) for p in q) > .12: continue
            add.append(T.buffer(.01, join_style=2))
        if not add: continue
        U = unary_union([Ps] + add).intersection(reach).difference(others)
        if U.geom_type != 'Polygon':
            parts = [g for g in getattr(U, 'geoms', []) if g.geom_type == 'Polygon']
            if not parts: continue
            U = max(parts, key=lambda g: g.intersection(Ps).area)
        U = Polygon(U.exterior).buffer(.03, join_style=2).buffer(-.03, join_style=2)
        # square off the mesh's ragged eave edge: fill notches and trim spikes under 0.7 m
        # (a low mitre limit, so a sharp inside corner can't throw out a spike, as it did at L13)
        U = U.buffer(R, join_style=2, mitre_limit=1.5).buffer(-R, join_style=2, mitre_limit=1.5)
        U = U.buffer(-R, join_style=2, mitre_limit=1.5).buffer(R, join_style=2, mitre_limit=1.5)
        U = unary_union([U, Ps]).difference(others)
        if U.geom_type != 'Polygon':
            parts = [g for g in getattr(U, 'geoms', []) if g.geom_type == 'Polygon']
            if not parts: continue
            U = max(parts, key=lambda g: g.intersection(Ps).area)
        U = Polygon(U.exterior).buffer(.03, join_style=2).buffer(-.03, join_style=2).simplify(.05)
        U = square_corners(U, others)
        # knock off small teeth (under 10 cm) and fill small dents (under 25 cm) the buffering can
        # leave on a straight edge
        for _ in range(10):
            pts = list(U.exterior.coords)[:-1]; done = False
            for i in range(len(pts) if len(pts) > 4 else 0):
                a, c, e = np.array(pts[i-1]), np.array(pts[i]), np.array(pts[(i+1) % len(pts)])
                ae = e - a; L_ = np.linalg.norm(ae)
                if L_ < .1: continue
                h = abs(ae[0]*(c-a)[1] - ae[1]*(c-a)[0]) / L_
                if h < .25 and h*L_/2 < .08:
                    Q = Polygon(pts[:i] + pts[i+1:])
                    if not Q.is_valid or not Q.contains(Ps.buffer(-.05)): continue
                    if Q.area > U.area and Q.difference(U).intersection(others).area > .01: continue
                    if Q.area < U.area and h > .1: continue     # cut off only small teeth; fill dents up to 25 cm
                    U = Q; done = True; break
            if not done: break
        if U.geom_type != 'Polygon' or U.area < Ps.area * 1.01 or not U.contains(Ps.buffer(-.05)): continue
        ex = []
        for t in shapely.constrained_delaunay_triangles(U).geoms:
            if t.within(U.buffer(1e-6)): ex += list(t.exterior.coords)[:3]
        s['v'] = [int(round(c*100)) for x, y in ex for c in (x, y, zf(x, y))]; s['t'] = list(range(len(ex)))
        s['_r0'] = s['r']                   # fix_labels.py checks label cover on the traced outline, then drops this
        s['r'] = [[[round(x, 2), round(y, 2), round(zf(x, y), 2)] for x, y in U.exterior.coords]]
        s['a'] = round(s['a'] * U.area / Ps.area)
        polys[s['id']] = U
        grown.append((s['id'], round(U.area / Ps.area, 2)))
# Drop zero-width spurs from outlines (M3 had one 2 m long where its porch strip was cut back).
def despike(r):
    pts = r[:-1]
    while len(pts) > 3:
        for i in range(len(pts)):
            a, c, e = pts[i-1], pts[i], pts[(i+1) % len(pts)]
            u, v = (c[0]-a[0], c[1]-a[1]), (e[0]-c[0], e[1]-c[1]); lu, lv = math.hypot(*u), math.hypot(*v)
            if lu < .005 or lv < .005 or (u[0]*v[0]+u[1]*v[1])/lu/lv < -.95: del pts[i]; break
        else: break
    return pts + [pts[0]]
spurs = 0
for b in d[:-1]:
    for s in b['s']:
        if s.get('k') == 'deck': continue
        new = [despike(r) for r in s['r']]
        spurs += sum(len(a) - len(b_) for a, b_ in zip(s['r'], new)); s['r'] = new
print(spurs, 'outline spur points removed')
P.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print(len(grown), 'sections grown to their roof edge; median x', sorted(g for _, g in grown)[len(grown)//2] if grown else '-')
print(grown)
