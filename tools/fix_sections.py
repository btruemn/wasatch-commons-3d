"""Hand fixes to single sections, from Ben's photos. Runs after add_decks.py, before fix_labels.py.

N13 (Common House): the small membrane patch with the vent pipe, against the step below
N11, lined up with the north-east end of N12 (overhead drone photo + ground photo IMG_0126).
About 1.5 m along the step and 2.0 m down the slope. The old mesh slab for it is removed.
"""
import json, math, pathlib
P = pathlib.Path(__file__).resolve().parent.parent / 'roofs' / 'model.json'
d = json.loads(P.read_text())
b = next(x for x in d if x.get('k') == 'N')
s = next(x for x in b['s'] if x['id'] == 'N13')

O = (-59.0, -41.04); ZT = 4.73                 # top corner of N14 at the step
A = (-0.703, -0.711)                           # along the step, towards SW
D = (0.711, -0.703)                            # down the N14 slope, towards SE
K = (4.73 - 2.68) / 6.0                        # N14 rise per metre
def pt(a, dd, lift=0.0):
    return [round(O[0] + A[0]*a + D[0]*dd, 2), round(O[1] + A[1]*a + D[1]*dd, 2), round(ZT - K*dd + lift, 2)]
a0, a1, d0, d1 = 1.95, 3.45, 0.0, 2.0
# A cut-out well: its floor sits DEEP below the N14 shingles at the step and slopes
# gently out to meet them at the lower edge (ground photo IMG_0126).
DEEP = 0.45
def fl(a, dd, lift=0.0):              # point on the well floor
    x, y, z = pt(a, dd); return [x, y, round(z - DEEP*(1 - dd/d1) + lift, 2)]
ring = [fl(a0, d0), fl(a0, d1), fl(a1, d1), fl(a1, d0)]
s['r'] = [ring + [ring[0]]]
s['v'] = [round(c*100) for p in ring for c in p]
s['t'] = [0, 1, 2, 0, 2, 3]
s['s'] = round(12*(K*(d1-d0) - DEEP)/(d1-d0), 1)
s['a'] = round((a1-a0)*(d1-d0)*math.hypot(1, s['s']/12) * 10.7639)
am, dm, w, h = (a0+a1)/2, (d0+d1)/2, 1.2, 0.62
s['l'] = [fl(am+w/2, dm+h/2, .03), fl(am-w/2, dm+h/2, .03), fl(am-w/2, dm-h/2, .03), fl(am+w/2, dm-h/2, .03)]

n14 = next(x for x in b['s'] if x['id'] == 'N14')
n14['r'] = n14['r'][:1]   # its old hole for N13 (fix_labels cuts the new one)

# drop the old raised slab faces of N13 from the building body
V = b['v']; F = b['f']
def face(i): return [V[F[i*3+k]*3:F[i*3+k]*3+3] for k in range(3)]
old = {(-6167, -4417), (-5979, -4603), (-5856, -4478), (-6044, -4292)}
drop = [i for i in range(len(F)//3) if all((p[0], p[1]) in old for p in face(i))]
assert len(drop) <= 12, drop  # the slab: top and sides
keep = [i for i in range(len(F)//3) if i not in drop]
b['f'] = [F[i*3+k] for i in keep for k in range(3)]
b['c'] = [b['c'][i] for i in keep]
# Cut the well out of the body's roof under N14 and add its floor and three stucco walls.
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
V = b['v']; F = b['f']
foot = Polygon([p[:2] for p in ring])
def z14(x, y):
    dd = (x-O[0])*D[0] + (y-O[1])*D[1]; return ZT - K*dd - 0.05
hit = []
for i in range(len(F)//3):
    q = face(i)
    T = Polygon([(p[0]/100, p[1]/100) for p in q])
    if T.area > .01 and T.intersection(foot).area > .01 and all(abs(p[2]/100 - z14(p[0]/100, p[1]/100)) < .12 for p in q):
        hit.append(i)
roofcol = b['c'][hit[0]]
rest = unary_union([Polygon([(p[0]/100, p[1]/100) for p in face(i)]) for i in hit]).difference(foot)
tris = []
for g in (rest.geoms if rest.geom_type == 'MultiPolygon' else [rest]):
    for t in shapely.constrained_delaunay_triangles(g).geoms:
        if t.within(g.buffer(1e-6)): tris.append(([(x, y, z14(x, y)) for x, y in list(t.exterior.coords)[:3]], roofcol))
fz = lambda a, dd: fl(a, dd, -.05)
def quad(p, q, r, u, col): tris.extend([([p, q, r], col), ([p, r, u], col)])
quad(fz(a0, d0), fz(a0, d1), fz(a1, d1), fz(a1, d0), roofcol)
wall = 1
top = lambda a, dd: (*pt(a, dd)[:2], z14(*pt(a, dd)[:2]))
quad(fz(a0, d0), fz(a1, d0), top(a1, d0), top(a0, d0), wall)        # back wall at the step
tris.append(([fz(a0, d0), top(a0, d0), fz(a0, d1)], wall))           # side walls, tapering out
tris.append(([fz(a1, d0), fz(a1, d1), top(a1, d0)], wall))
tris += [(pts[::-1], col) for pts, col in tris if col == wall]   # walls seen from either side
keep = [i for i in range(len(F)//3) if i not in hit]
nf, nc = [F[i*3+k] for i in keep for k in range(3)], [b['c'][i] for i in keep]
for pts, col in tris:
    for p in pts:
        V.extend(int(round(c*100)) for c in p); nf.append(len(V)//3 - 1)
    nc.append(col)
b['v'], b['f'], b['c'] = V, nf, nc
print('well: replaced', len(hit), 'body faces with', len(tris))

# N8 and N14 are one roof; the line between them is a gutter (Ben). Keep N8, retire N14.
from shapely.ops import polylabel
n8 = next(x for x in b['s'] if x['id'] == 'N8')
U = unary_union([Polygon([p[:2] for p in x['r'][0]]) for x in (n8, n14)]).buffer(.02).buffer(-.02).simplify(.03)
z8 = lambda x, y: z14(x, y) + .05
n8['r'] = [[[round(x, 2), round(y, 2), round(z8(x, y), 2)] for x, y in U.exterior.coords]]
k = len(n8['v'])//3
n8['v'] = n8['v'] + n14['v']; n8['t'] = n8['t'] + [i + k for i in n14['t']]
n8['a'] = n8['a'] + n14['a']; n8['al'] = ['N14']
c = polylabel(U.buffer(-1.2), .05)
l0 = n8['l']; ux, uy = l0[1][0]-l0[0][0], l0[1][1]-l0[0][1]; vx, vy = l0[3][0]-l0[0][0], l0[3][1]-l0[0][1]
n8['l'] = [[round(c.x + sx*ux/2 + sy*vx/2, 3), round(c.y + sx*uy/2 + sy*vy/2, 3), 0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
for q in n8['l']: q[2] = round(z8(q[0], q[1]) + .03, 3)
b['s'].remove(n14)
print('merged N14 into N8:', n8['a'], 'sq ft')

# Behind Unit 4 (back of C3) the mesh has a one-storey box that looks like a deck. It is a
# gazebo-type structure the HOA does not track (Ben), so take it out and close the house wall.
from shapely.geometry import Point
c = next(x for x in d if x.get('k') == 'C')
cv, cf = c['v'], c['f']
def cface(i): return [[q/100 for q in cv[cf[i*3+k]*3:cf[i*3+k]*3+3]] for k in range(3)]
box = Polygon([(-51.24, 54.62), (-47.12, 53.51), (-47.32, 53.86), (-46.55, 57.09), (-49.42, 57.77)]).convex_hull.buffer(2.5)
gone = [i for i in range(len(cf)//3) if all(box.contains(Point(p[0], p[1])) for p in cface(i))
        and max(p[2] for p in cface(i)) <= 3.65]
assert 30 <= len(gone) <= 50, gone
keep = [i for i in range(len(cf)//3) if i not in gone]
nf, nc = [cf[i*3+k] for i in keep for k in range(3)], [c['c'][i] for i in keep]
A_, B_ = (-51.49, 54.54), (-47.12, 53.51)
for pts in ([(*A_, 0), (*B_, 0), (*B_, 3.0)], [(*A_, 0), (*B_, 3.0), (*A_, 3.0)]):
    for tri in (pts, pts[::-1]):
        for p in tri:
            cv.extend(int(round(q*100)) for q in p); nf.append(len(cv)//3 - 1)
        nc.append(1)
c['f'], c['c'] = nf, nc
print('removed the gazebo box behind Unit 4:', len(gone), 'faces')

# Unit 4's greenhouse (IMG_0132): a curved glass roof in front of C10, which wraps round its
# west side. New section C11, glass. The mesh had it as a low box; rebuild it as a glass room.
import numpy as np
c = next(x for x in d if x.get('k') == 'C')
if not any(x['id'] == 'C11' for x in c['s']):
    T, Nn = np.array([0.973, -0.230]), np.array([-0.230, -0.973])    # along the front, out (S)
    t0, t1 = -60.10, -56.99                                           # west and east ends
    nb, nf = -30.43, -28.78                                           # back (C10 eave line), front
    def P3(t, n, z): x, y = t*T + n*Nn; return [round(float(x), 2), round(float(y), 2), round(z, 2)]
    # profile: vertical glass to 1.15 m, a quarter-curve over 0.9 m, then nearly flat to the eave
    prof = [(nf, 1.15)] + [(nf - 0.9*(1 - math.cos(a)), 1.15 + 0.4*math.sin(a)) for a in np.linspace(0, math.pi/2, 7)[1:]] + [(nb, 1.62)]
    cv, cf, cc = c['v'], c['f'], c['c']
    foot = Polygon([P3(t0-.15, nf+.15, 0)[:2], P3(t1+.15, nf+.15, 0)[:2], P3(t1+.15, nb, 0)[:2], P3(t0-.15, nb, 0)[:2]])
    gone = [i for i in range(len(cf)//3) if all(foot.contains(Point(p[0], p[1])) for p in cface(i)) and max(p[2] for p in cface(i)) <= 1.5]
    keep = [i for i in range(len(cf)//3) if i not in gone]
    nf_, nc_ = [cf[i*3+k] for i in keep for k in range(3)], [cc[i] for i in keep]
    def put(tri, col):
        for t in (tri, tri[::-1]):
            for p in t:
                cv.extend(int(round(q*100)) for q in p); nf_.append(len(cv)//3 - 1)
            nc_.append(col)
    GL, FR = 4, 5
    vs, ts = [], []
    for (na, za), (nb_, zb) in zip(prof, prof[1:]):                  # the curved roof (section surface)
        q = [P3(t0, na, za), P3(t1, na, za), P3(t1, nb_, zb), P3(t0, nb_, zb)]
        put([q[0], q[1], q[2]], GL); put([q[0], q[2], q[3]], GL)
        k = len(vs); vs += [[a, b_, z + .02] for a, b_, z in q]; ts += [k, k+1, k+2, k, k+2, k+3]
    f = [P3(t0, nf, 0), P3(t1, nf, 0), P3(t1, nf, 1.15), P3(t0, nf, 1.15)]  # front glass
    put([f[0], f[1], f[2]], GL); put([f[0], f[2], f[3]], GL)
    for t in (t1,):                       # east side glass (the west side is against C10's wall)
        for (na, za), (nb_, zb) in zip([(nf, 0)] + prof[:-1], prof):
            pass
        pts = [P3(t, n, z) for n, z in prof]
        base = [P3(t, nf, 0), P3(t, nb, 0)]
        put([base[0], base[1], pts[-1]], GL)
        for a, b_ in zip(pts, pts[1:]): put([base[0], a, b_], GL)
        put([base[0], pts[0], pts[0]], GL)
    for t in np.linspace(t0, t1, 5):                                  # metal frame ribs
        for (na, za), (nb_, zb) in zip([(nf, 0)] + prof, prof):
            a, b_ = P3(t - .03, na, za + .01), P3(t + .03, nb_, zb + .01)
            m1, m2 = P3(t + .03, na, za + .01), P3(t - .03, nb_, zb + .01)
            put([a, m1, b_], FR); put([a, b_, m2], FR)
    c['f'], c['c'] = nf_, nc_
    # C10 wraps round the greenhouse's west side (IMG_0132): its west end runs on down the same
    # slope to the greenhouse front, over a solid stucco wing.
    c10 = next(x for x in c['s'] if x['id'] == 'C10')
    A = np.array([[p[0], p[1], 1] for p in c10['r'][0]]); Z = np.array([p[2] for p in c10['r'][0]])
    ka, kb, kc = np.linalg.lstsq(A, Z, rcond=None)[0]; z10 = lambda x, y: ka*x + kb*y + kc
    tw = min(float(np.dot(T, p[:2])) for p in c10['r'][0])
    def tn(t, n): x, y = t*T + n*Nn; return (float(x), float(y))
    ext = Polygon([tn(tw, nb - .05), tn(t0, nb - .05), tn(t0, nf), tn(tw, nf)])
    P10 = Polygon([p[:2] for p in c10['r'][0]]).union(ext).buffer(.005, join_style=2).simplify(.01)
    ex = []
    for tr_ in shapely.constrained_delaunay_triangles(P10).geoms:
        if tr_.within(P10.buffer(1e-6)): ex += list(tr_.exterior.coords)[:3]
    c10['v'] = [int(round(q*100)) for x, y in ex for q in (x, y, z10(x, y))]; c10['t'] = list(range(len(ex)))
    c10['r'] = [[[round(x, 2), round(y, 2), round(z10(x, y), 2)] for x, y in P10.exterior.coords]]
    c10['a'] = round(c10['a'] + ext.area * math.hypot(1, math.hypot(ka, kb)) * 10.7639)
    cb = [tn(tw, nb), tn(t0, nb), tn(t0, nf), tn(tw, nf)]
    def wput(tri):
        for t in (tri, tri[::-1]):
            for p in t:
                cv.extend(int(round(q*100)) for q in p); c['f'].append(len(cv)//3 - 1)
            c['c'].append(1)
    for (xa, ya), (xb, yb) in zip(cb, cb[1:] + cb[:1]):
        ta, tb = [xa, ya, z10(xa, ya) - .06], [xb, yb, z10(xb, yb) - .06]
        wput([[xa, ya, 0], [xb, yb, 0], tb]); wput([[xa, ya, 0], tb, ta])
    print('C10 wraps the greenhouse: now', c10['a'], 'sq ft')
    outline = [P3(t0, nf, 1.17), P3(t1, nf, 1.17), P3(t1, nb, 1.64), P3(t0, nb, 1.64)]
    area = sum(math.hypot(nb_-na, zb-za) for (na, za), (nb_, zb) in zip(prof, prof[1:])) * (t1-t0) + 1.15*(t1-t0)
    tm, w, h = (t0+t1)/2, 2.3, .9
    lz = lambda n: np.interp(-n, [-x for x, _ in prof], [z for _, z in prof]) + .06
    nm = nf - 1.25
    c['s'].append({'id': 'C11', 'u': '4', 'k': 'glass', 'a': round(area*10.7639), 's': None, 'd': 'S', 'n': 0, 'c': 0,
                   'v': [int(round(q*100)) for p in vs for q in p], 't': ts, 'r': [outline + [outline[0]]],
                   'l': [P3(tm-w/2, nm+h/2, lz(nm+h/2)), P3(tm+w/2, nm+h/2, lz(nm+h/2)), P3(tm+w/2, nm-h/2, lz(nm-h/2)), P3(tm-w/2, nm-h/2, lz(nm-h/2))], 'm': .6})
    print('C11: greenhouse glass for Unit 4, removed', len(gone), 'mesh faces')

# N9 doesn't stick out in front of N5 (Ben, IMG_0144): the lower roof N2 runs on up to the
# two-storey wall there. Cut that triangle out of N9, extend N2 over it, and put a wall between.
def _plane(r):
    A = np.array([[p[0], p[1], 1] for p in r]); Z = np.array([p[2] for p in r])
    a_, b_, c_ = np.linalg.lstsq(A, Z, rcond=None)[0]; return lambda x, y: a_*x + b_*y + c_
def _resurf(sec, poly, zf):
    ex = []
    for tr_ in shapely.constrained_delaunay_triangles(poly).geoms:
        if tr_.within(poly.buffer(1e-6)): ex += list(tr_.exterior.coords)[:3]
    sec['v'] = [int(round(q*100)) for x, y in ex for q in (x, y, zf(x, y))]; sec['t'] = list(range(len(ex)))
    sec['r'] = [[[round(x, 2), round(y, 2), round(zf(x, y), 2)] for x, y in poly.exterior.coords]]
n9 = next(x for x in b['s'] if x['id'] == 'N9'); n2 = next(x for x in b['s'] if x['id'] == 'N2')
Ta, Tb, Tc = (-65.17, -38.82), (-65.34, -34.71), (-61.94, -38.07)
R = Polygon([Ta, Tb, Tc])
z9, z2 = _plane(n9['r'][0]), _plane(n2['r'][0])
P9 = Polygon([p[:2] for p in n9['r'][0]]).difference(R.buffer(.01, join_style=2)).simplify(.01)
if P9.geom_type == 'MultiPolygon': P9 = max(P9.geoms, key=lambda g: g.area)
o9 = Polygon([p[:2] for p in n9['r'][0]]).area; n9a = n9['a']; _resurf(n9, P9, z9); n9['a'] = round(n9a*P9.area/o9)
P2 = Polygon([p[:2] for p in n2['r'][0]]).union(R.buffer(.01, join_style=2)).buffer(.02, join_style=2).buffer(-.02, join_style=2).simplify(.02)
if P2.geom_type == 'MultiPolygon': P2 = max(P2.geoms, key=lambda g: g.area)
o2 = Polygon([p[:2] for p in n2['r'][0]]).area; n2a = n2['a']; _resurf(n2, P2, z2); n2['a'] = round(n2a*P2.area/o2)
V, F = b['v'], b['f']
inner = R.buffer(-.03)
drop = set()
for i in range(len(F)//3):
    q = [[c/100 for c in V[F[i*3+k]*3:F[i*3+k]*3+3]] for k in range(3)]
    cx, cy, cz = (sum(p[j] for p in q)/3 for j in range(3))
    if inner.contains(Point(cx, cy)) and cz > z2(cx, cy) - .1: drop.add(i)
keep = [i for i in range(len(F)//3) if i not in drop]
nf, nc = [F[i*3+k] for i in keep for k in range(3)], [b['c'][i] for i in keep]
def put(tri, col):
    for t in (tri, tri[::-1]):
        for p in t:
            V.extend(int(round(q*100)) for q in p); nf.append(len(V)//3 - 1)
        nc.append(col)
lo = lambda P_: [P_[0], P_[1], z2(*P_) - .05]
hi = lambda P_: [P_[0], P_[1], z9(*P_)]
put([lo(Ta), lo(Tb), lo(Tc)], 0)
for e0, e1 in ((Ta, Tc), (Ta, Tb)):
    put([lo(e0), lo(e1), hi(e1)], 1); put([lo(e0), hi(e1), hi(e0)], 1)
b['f'], b['c'] = nf, nc
print('N9 cut back in front of N5; N2 runs up to the wall (removed', len(drop), 'faces)')

P.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print('N13', s['a'], 'sqft; removed faces', drop)
