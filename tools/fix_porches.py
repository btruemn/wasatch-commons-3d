"""Porch roofs on L and M (Units 25, 23, 21, 20, 18, 16), from Ben's ground photos IMG_0133-0141.

Each porch roof is L-shaped: the deep part in front of the door, plus a strip that runs on in
front of the two-storey block beside it, over the ground-floor bay window. The upper floor of
that block is set back behind the strip. The mesh had the block's wall and roof coming all the
way out to the porch eave, hiding the strip, so this cuts the block back above the porch roof
and widens the porch section. Strip sizes are estimates from photos, not for ordering.
Runs after fix_sections.py, before fix_labels.py.
"""
import json, math, pathlib
import numpy as np, shapely
from shapely.geometry import Polygon, box
P = pathlib.Path(__file__).resolve().parent.parent / 'roofs' / 'model.json'
d = json.loads(P.read_text())

SD = 1.5                                   # strip depth, eave to the set-back upper wall
# porch section, upper section beside it, strip width
# The strip covers the ground-floor bay window, about 2.7 m wide on every unit (the photos
# show the same design each time, with a stretch of two-storey wall between neighbours).
SW = 2.7
PORCHES = [('L', 'L1', 'L3', SW), ('L', 'L2', 'L5', SW), ('L', 'L4', 'L8', SW),
           ('L', 'L7', 'L11', SW), ('M', 'M1', 'M3', SW), ('M', 'M2', 'M4', SW)]

def plane(r):
    A = np.array([[p[0], p[1], 1] for p in r]); z = np.array([p[2] for p in r])
    a, b, c = np.linalg.lstsq(A, z, rcond=None)[0]
    return lambda x, y: a*x + b*y + c, (a, b, c)

def resurface(s, poly, zf):
    tris = [t for t in shapely.constrained_delaunay_triangles(poly).geoms]
    vs, ts = [], []
    for t in tris:
        for x, y in list(t.exterior.coords)[:3]:
            vs.append((x, y)); ts.append(len(vs)-1)
    s['v'] = [int(round(q)) for x, y in vs for q in (x*100, y*100, zf(x, y)*100)]; s['t'] = ts
    s['r'] = [[[round(x, 2), round(y, 2), round(zf(x, y), 2)] for x, y in g.coords] for g in [poly.exterior] + list(poly.interiors)]

def clip(poly, n, c):
    """Split a 3D polygon by the plane n.p = c into (inside n.p >= c, outside)."""
    ins, out = [], []
    for i, p in enumerate(poly):
        q = poly[(i+1) % len(poly)]
        dp, dq = np.dot(n, p) - c, np.dot(n, q) - c
        (ins if dp >= 0 else out).append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp/(dp-dq); m = p + t*(q-p); ins.append(m); out.append(m)
    return ins, out

def fan(poly):
    return [[poly[0], poly[i], poly[i+1]] for i in range(1, len(poly)-1)]

for bk, pid, uid, sw in PORCHES:
    b = next(x for x in d if x.get('k') == bk)
    ps = next(s for s in b['s'] if s['id'] == pid); us = next(s for s in b['s'] if s['id'] == uid)
    zp, (pa, pb, pc) = plane(ps['r'][0]); zu, _ = plane(us['r'][0])
    xs = [p[0] for p in ps['r'][0]]; ys = [p[1] for p in ps['r'][0]]
    xe, yf = max(xs), max(ys)              # east edge and front (north) eave of the porch
    x0, x1, y0 = xe, xe + sw, yf - SD
    strip = box(x0, y0, x1, yf)
    # widen the porch section, cut the upper section back
    Pp = Polygon([p[:2] for p in ps['r'][0]]).union(strip.buffer(.005, join_style=2)).simplify(.01)
    old = ps['a']; resurface(ps, Pp, zp)
    ps['a'] = round(old + sw*SD*math.hypot(1, pb) * 10.7639)
    Up = Polygon([p[:2] for p in us['r'][0]]).difference(box(x0-.01, y0, x1, yf+1)).simplify(.01)
    if Up.geom_type == 'MultiPolygon': Up = max(Up.geoms, key=lambda g: g.area)
    olda, oarea = us['a'], Polygon([p[:2] for p in us['r'][0]]).area
    resurface(us, Up, zu); us['a'] = round(olda * Up.area / oarea)
    # cut the body: remove everything above the porch roof plane over the strip
    V, F, C = b['v'], b['f'], b['c']
    halfs = [(np.array([1., 0, 0]), x0 - .02), (np.array([-1., 0, 0]), -(x1)),
             (np.array([0, 1., 0]), y0), (np.array([0, -1., 0]), -(yf + .05)),
             (np.array([-pa, -pb, 1.]), pc + .02)]
    nf, nc, kept, cut = [], [], [], 0
    newtris = []
    for i in range(len(F)//3):
        tri = [np.array(V[F[i*3+k]*3:F[i*3+k]*3+3], float)/100 for k in range(3)]
        rem, outs = tri, []
        for n, c in halfs:
            ins, out = clip(rem, n, c)
            if len(out) >= 3: outs.append(out)
            rem = ins
            if len(rem) < 3: break
        if len(rem) < 3 or Polygon([(p[0], p[1]) for p in rem]).area < 1e-6 and \
                max(abs(np.dot(halfs[4][0], p) - halfs[4][1]) for p in rem) < 1e-6 and False:
            nf += F[i*3:i*3+3]; nc.append(C[i]); continue
        cut += 1
        for o in outs:
            for t in fan(o): newtris.append((t, C[i]))
    # new walls: the set-back upper wall and the block's east side above the strip, and the strip's own roof
    def W(p): return np.array(p, float)
    wall = 1
    a1, a2 = W([x0, y0, zp(x0, y0)]), W([x1, y0, zp(x1, y0)])
    b1, b2 = W([x0, y0, zu(x0, y0)]), W([x1, y0, zu(x1, y0)])
    e1, e2 = W([x1, yf, zp(x1, yf)]), W([x1, yf, zu(x1, yf)])
    roofcol = 0
    for t, col in [([a1, a2, b2], wall), ([a1, b2, b1], wall), ([a2, e1, e2], wall), ([a2, e2, b2], wall)]:
        newtris += [(t, col), (t[::-1], col)]
    r1, r2, r3, r4 = (W([x, y, zp(x, y) - .05]) for x, y in ((x0, y0), (x1, y0), (x1, yf), (x0, yf)))
    newtris += [([r1, r2, r3], roofcol), ([r1, r3, r4], roofcol), ([r1, r3, r2], roofcol), ([r1, r4, r3], roofcol)]
    for t, col in newtris:
        for p in t:
            V.extend(int(round(q*100)) for q in p); nf.append(len(V)//3 - 1)
        nc.append(col)
    b['f'], b['c'] = nf, nc
    print(f'{pid}: strip {sw} x {SD} m added, {uid} cut back, {cut} body faces clipped; {pid} now {ps["a"]} sq ft')
P.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
