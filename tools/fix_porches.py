"""Porch roofs on L, M, J and E (Units 25, 23, 21, 20, 18, 16, 26, 24, 7), from Ben's ground photos
IMG_0127, IMG_0131 and IMG_0133-0141.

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
# Each porch's frame: U points along the eave toward the two-storey block, V points out
# through the front eave (both as world x, y).
N_, S_, E_, W_ = (0, 1), (0, -1), (1, 0), (-1, 0)
PORCHES = [('L', 'L1', 'L3', SW, E_, N_), ('L', 'L2', 'L5', SW, E_, N_), ('L', 'L4', 'L8', SW, E_, N_),
           ('L', 'L7', 'L11', SW, E_, N_), ('M', 'M1', 'M3', SW, E_, N_), ('M', 'M2', 'M4', SW, E_, N_),
           ('J', 'J7', 'J8', SW, E_, S_), ('J', 'J11', 'J12', SW, E_, S_), ('J', 'J9', 'J10', SW, E_, S_),
           ('E', 'E1', 'E2', SW, S_, W_)]
SEEN = {'L1', 'J11', 'J12', 'E1'}          # were marked estimated; the photos now show them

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

for bk, pid, uid, sw, U, Vv in PORCHES:
    U, Vv = np.array(U, float), np.array(Vv, float)
    loc = lambda x, y: (x*U[0] + y*U[1], x*Vv[0] + y*Vv[1])
    wld = lambda u, v: (u*U[0] + v*Vv[0], u*U[1] + v*Vv[1])
    lbox = lambda u0, v0, u1, v1: Polygon([wld(u0, v0), wld(u1, v0), wld(u1, v1), wld(u0, v1)])
    b = next(x for x in d if x.get('k') == bk)
    ps = next(s for s in b['s'] if s['id'] == pid); us = next(s for s in b['s'] if s['id'] == uid)
    zp, (pa, pb, pc) = plane(ps['r'][0]); zu, _ = plane(us['r'][0])
    lu = [loc(p[0], p[1]) for p in ps['r'][0]]
    ue, vf = max(q[0] for q in lu), max(q[1] for q in lu)   # block-side edge and front eave of the porch
    # The porch stays L-shaped: the deep part at the door plus a shallow strip (SD deep) along
    # the front. The strip runs the whole width of the upper block's forward part, so the upper
    # roof is cut back to one straight front edge behind it (Ben: the upper roofs step only once,
    # and the porches keep their small L).
    lup = [loc(p[0], p[1]) for p in us['r'][0]]
    fwd = [q[0] for q in lup if q[1] > vf - SD + .3 and q[0] > ue - .2]
    u0, u1, v0 = ue, max(fwd) if fwd else ue + sw, vf - SD
    sw = u1 - u0
    strip = lbox(u0 - .05, v0, u1, vf)          # overlap a little: porch edges are not quite square
    Pp = Polygon([p[:2] for p in ps['r'][0]]).union(strip.buffer(.005, join_style=2)).simplify(.01)
    old = ps['a']; resurface(ps, Pp, zp)
    ps['a'] = round(old + sw*(vf - v0)*math.hypot(1, math.hypot(pa, pb)) * 10.7639)
    if pid in SEEN: ps['n'] = 0
    if uid in SEEN: us['n'] = 0
    Up = Polygon([p[:2] for p in us['r'][0]]).difference(lbox(u0-.01, v0, u1, vf+1)).simplify(.01)
    if Up.geom_type == 'MultiPolygon': Up = max(Up.geoms, key=lambda g: g.area)
    olda, oarea = us['a'], Polygon([p[:2] for p in us['r'][0]]).area
    resurface(us, Up, zu); us['a'] = round(olda * Up.area / oarea)
    # cut the body: remove everything above the porch roof plane over the strip
    V, F, C = b['v'], b['f'], b['c']
    U3, V3 = np.array([U[0], U[1], 0]), np.array([Vv[0], Vv[1], 0])
    halfs = [(U3, u0 - .02), (-U3, -u1), (V3, v0), (-V3, -(vf + .05)),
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
    def at(u, v, f): x, y = wld(u, v); return W([x, y, f(x, y)])
    a1, a2, b1, b2 = at(u0, v0, zp), at(u1, v0, zp), at(u0, v0, zu), at(u1, v0, zu)
    e1, e2 = at(u1, vf, zp), at(u1, vf, zu)
    roofcol = 0
    for t, col in [([a1, a2, b2], wall), ([a1, b2, b1], wall), ([a2, e1, e2], wall), ([a2, e2, b2], wall)]:
        newtris += [(t, col), (t[::-1], col)]
    r1, r2, r3, r4 = (at(u, v, lambda x, y: zp(x, y) - .05) for u, v in ((u0, v0), (u1, v0), (u1, vf), (u0, vf)))
    newtris += [([r1, r2, r3], roofcol), ([r1, r3, r4], roofcol), ([r1, r3, r2], roofcol), ([r1, r4, r3], roofcol)]
    for t, col in newtris:
        for p in t:
            V.extend(int(round(q*100)) for q in p); nf.append(len(V)//3 - 1)
        nc.append(col)
    b['f'], b['c'] = nf, nc
    print(f'{pid}: strip {sw} x {vf - v0:.2f} m added, {uid} cut back, {cut} body faces clipped; {pid} now {ps["a"]} sq ft')
# Units 5 and 6 (IMG_0130): D3 and D5 already have this porch shape, now seen through the tree.
# Unit 5's own porch (Ben, IMG_0130): a plain rectangular shed roof in the inside corner below
# D5, against D8's side wall. New section D10. About 3.6 m wide; the mesh had no roof there.
def add_d10():
    b = next(x for x in d if x.get('k') == 'D')
    if any(s['id'] == 'D10' for s in b['s']): return
    U, Nn = np.array([-0.9, 0.437]), np.array([-0.437, -0.9])     # along the eave (to NW), out (SW)
    U /= np.linalg.norm(U); Nn /= np.linalg.norm(Nn)
    u0, u1, vb, vf, zf, k = 44.67, 48.3, -18.82, -16.23, 2.8, 0.3
    def at(u, v, dz=0.0):
        x, y = u*U + v*Nn; return [round(float(x), 2), round(float(y), 2), round(zf + k*(vf - v) + dz, 2)]
    ring = [at(u0, vf), at(u1, vf), at(u1, vb), at(u0, vb)]
    um, vm, w, h = (u0+u1)/2, (vb+vf)/2, 1.6, .8
    sec = {'id': 'D10', 'u': '5', 'a': round((u1-u0)*(vf-vb)*math.hypot(1, k)*10.7639), 's': 4, 'd': 'SW', 'n': 0, 'c': 1,
           'v': [int(round(c*100)) for p in ring for c in p], 't': [0, 1, 2, 0, 2, 3],
           'r': [ring + [ring[0]]],
           'l': [at(um+w/2, vm+h/2, .03), at(um-w/2, vm+h/2, .03), at(um-w/2, vm-h/2, .03), at(um+w/2, vm-h/2, .03)], 'm': .8}
    b['s'].append(sec)
    V, F, C = b['v'], b['f'], b['c']
    def tri(pts, col, both=True):
        for t in ([pts, pts[::-1]] if both else [pts]):
            for p in t:
                V.extend(int(round(c*100)) for c in p); F.append(len(V)//3 - 1)
            C.append(col)
    r = [at(u, v, -.05) for u, v in ((u0, vf), (u1, vf), (u1, vb), (u0, vb))]
    tri([r[0], r[1], r[2]], 0); tri([r[0], r[2], r[3]], 0)
    # solid base under the porch roof, like the other porches (and printable): walls down to the ground
    g = [(u0, vb), (u1, vb), (u1, vf), (u0, vf)]
    for (ua, va), (ub, vb_) in zip(g, g[1:] + g[:1]):
        ta, tb = at(ua, va, -.06), at(ub, vb_, -.06)
        tri([ta[:2] + [0], tb[:2] + [0], tb], 1); tri([ta[:2] + [0], tb, ta], 1)
    print('D10: new porch for Unit 5,', sec['a'], 'sq ft')
add_d10()

# B3 (Unit 2) is seen through a tree in IMG_0133 and IMG_0134.
for b in d[:-1]:
    for s in b['s']:
        if s['id'] in ('D3', 'D5', 'B3', 'N1'): s['n'] = 0   # N1: IMG_0142-0144

P.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
