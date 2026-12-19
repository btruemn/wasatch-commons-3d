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

grown = []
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
    secs = [s for s in b['s'] if s.get('k') not in ('deck', 'glass') and len(s['r']) == 1]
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
        U = Polygon(U.exterior).buffer(.03, join_style=2).buffer(-.03, join_style=2).simplify(.03)
        if U.geom_type != 'Polygon' or U.area < Ps.area * 1.01 or not U.contains(Ps.buffer(-.05)): continue
        ex = []
        for t in shapely.constrained_delaunay_triangles(U).geoms:
            if t.within(U.buffer(1e-6)): ex += list(t.exterior.coords)[:3]
        s['v'] = [int(round(c*100)) for x, y in ex for c in (x, y, zf(x, y))]; s['t'] = list(range(len(ex)))
        s['r'] = [[[round(x, 2), round(y, 2), round(zf(x, y), 2)] for x, y in U.exterior.coords]]
        s['a'] = round(s['a'] * U.area / Ps.area)
        polys[s['id']] = U
        grown.append((s['id'], round(U.area / Ps.area, 2)))
P.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print(len(grown), 'sections grown to their roof edge; median x', sorted(g for _, g in grown)[len(grown)//2] if grown else '-')
print(grown)
