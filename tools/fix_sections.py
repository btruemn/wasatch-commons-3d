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

P.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print('N13', s['a'], 'sqft; removed faces', drop)
