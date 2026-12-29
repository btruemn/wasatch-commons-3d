"""Rebuild the roofs, walls and decks in roofs/model.json from tools/roof_shapes.json.

roof_shapes.json holds each roof section as read off the winter 2026 drone map: its corners in
metres along the building's own two directions, which way it slopes, how steeply, and how high.
This script keeps every section's number, unit and colour, and replaces its shape. It also
rebuilds the building bodies, so eaves, walls, decks and rooftop boxes follow the same lines.
Run:  python3 tools/measured_roofs.py old_model.json   (needs numpy and shapely 2.1+)
Do not run the older fix_*, snap_* or add_decks tools afterwards; this replaces them.
"""
import json, sys, math, hashlib, pathlib, datetime
import numpy as np, shapely
from shapely.geometry import Polygon, box, LineString, Point
from shapely.ops import unary_union, polylabel
from shapely.affinity import affine_transform
HERE = pathlib.Path(__file__).parent; OUT = HERE.parent/'roofs'/'model.json'; PAGE = HERE.parent/'roofs'/'index.html'
OLD = json.loads(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else OUT).read_text()); NEW = json.loads((HERE/'roof_shapes.json').read_text())
SLAB, EAVE, TUCK, REACH, SQFT = .26, .32, .45, 1.4, 10.7639   # metres: roof edge depth, wall set back from an open edge, deck reach, furthest a roof runs under another
DIRS = ['E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE']
polys = lambda g: [p for p in (g.geoms if hasattr(g, 'geoms') else [g]) if p.geom_type == 'Polygon' and p.area > .004]

tidy = lambda g, r: g.buffer(-r, join_style=2).buffer(r, join_style=2)   # drops anything narrower than twice r


def not_below(y, z):   # where plane y is less than .3 below plane z
    f = lambda p: y(p)-z(p)+.3; g = np.array([f((1, 0))-f((0, 0)), f((0, 1))-f((0, 0))]); far = box(-99, -99, 99, 99)
    if np.linalg.norm(g) < .01: return far if f((0, 0)) > 0 else Polygon()
    c = -g*f((0, 0))/(g@g); u = g/np.linalg.norm(g)*199; t = np.array([-u[1], u[0]]); return Polygon([c-t, c+t, c+t+u, c-t+u])


def straight(g, walls, most=.21):   # a roof edge that misses its own line by a few centimetres is one straight edge
    for _ in range(4):
        c = list(shapely.geometry.polygon.orient(Polygon(g.exterior), 1).exterior.coords)[:-1]; add = None
        for i in range(len(c)):
            a, b, d, e = (np.array(c[(i+j) % len(c)]) for j in (-1, 0, 1, 2)); L = math.dist(b, d); e1, e2 = b-a, e-d
            if not .03 < L < most or e1@e2 < .95*np.linalg.norm(e1)*np.linalg.norm(e2): continue
            out = np.cross(e1, d-b) < 0   # the edge after the short one lies further out, so the one before it moves
            q = Polygon([a, b, d, a+d-b] if out else [d, e, e+b-d, b]).buffer(0)
            if q.difference(walls).area > .95*q.area: add = q.buffer(.004, join_style=2); break
        if add is None: return g
        g = max(polys(g.union(add).buffer(.004, join_style=2).buffer(-.008, join_style=2).buffer(.004, join_style=2)), key=lambda q: q.area).simplify(.012)
    return g


class Body:
    def __init__(self): self.v, self.f, self.c, self.ix = [], [], [], {}
    def vert(self, p):
        q = tuple(int(round(float(x)*100)) for x in p)
        if q not in self.ix: self.ix[q] = len(self.ix); self.v += q
        return self.ix[q]
    def tri(self, a, b, c, col):
        i = [self.vert(p) for p in (a, b, c)]
        if len(set(i)) == 3: self.f += i; self.c.append(col)
    def solid(self, g, zb, zt, cb, ct, cs):   # closed block between two surfaces zb(u,v) and zt(u,v)
        for p in polys(g):
            p = shapely.geometry.polygon.orient(p, 1)
            for t in shapely.constrained_delaunay_triangles(p).geoms:
                q = list(shapely.geometry.polygon.orient(t, 1).exterior.coords)[:3]
                self.tri(*[(*W(x), zt(x)) for x in q], ct); self.tri(*[(*W(x), zb(x)) for x in q[::-1]], cb)
            for r in [p.exterior, *p.interiors]:
                c = list(r.coords)
                for a, b in zip(c, c[1:]):
                    A, B = W(a), W(b); self.tri((*A, zb(a)), (*B, zb(b)), (*B, zt(b)), cs); self.tri((*A, zb(a)), (*B, zt(b)), (*A, zt(a)), cs)

    def stack(self, regions, col):   # side by side blocks of different heights as ONE skin from the ground up: no stacked or overlapping faces, and every corner is shared, so no line can show through
        R = []
        for g, h in regions: R += [(shapely.geometry.polygon.orient(q, 1), h) for q in polys(g) if q.area > .002]
        pts = np.array([c[:2] for q, _ in R for c in q.exterior.coords]); near = lambda c: np.hypot(*(pts-c).T) < .006
        for i in range(len(pts)): pts[i] = pts[np.argmax(near(pts[i]))]   # the same corner everywhere
        uniq = np.unique(pts, axis=0); rings = []
        for q, h in R:
            c = [tuple(pts[np.argmax(near(np.array(x[:2])))]) for x in q.exterior.coords]; out = []
            for A, B in zip(c, c[1:]):
                A_, B_ = np.array(A), np.array(B); d = B_-A_; L = np.hypot(*d)
                if L < .006: continue
                t = (uniq-A_)@d/L; off = abs((uniq-A_)[:, 0]*d[1]-(uniq-A_)[:, 1]*d[0])/L
                out += [A]+[tuple(uniq[j]) for j in np.argsort(t) if off[j] < .006 and .006 < t[j] < L-.006]
            rings.append((out, h))
        edge = {(A, B): h for r, h in rings for A, B in zip(r, r[1:]+r[:1])}; level = {}
        for r, h in rings:
            for A in r: level.setdefault(A, {0.}).add(h)
        for r, h in rings:
            for t in shapely.constrained_delaunay_triangles(Polygon(r)).geoms:
                q = list(shapely.geometry.polygon.orient(t, 1).exterior.coords)[:3]; self.tri(*[(*W(x), h) for x in q], col); self.tri(*[(*W(x), 0) for x in q[::-1]], col)
            for A, B in zip(r, r[1:]+r[:1]):
                h0 = edge.get((B, A), 0.)
                if h0 >= h: continue
                l_, r_ = [[(*W(X), z) for z in sorted(level[X] | {h0}) if h0 <= z <= h] for X in (A, B)]; i = j = 0
                while i < len(l_)-1 or j < len(r_)-1:
                    if j < len(r_)-1 and (i == len(l_)-1 or r_[j+1][2] <= l_[i+1][2]): self.tri(l_[i], r_[j], r_[j+1], col); j += 1
                    else: self.tri(l_[i], r_[j], l_[i+1], col); i += 1


def label(P, z, sid, up, right, cap, keep):   # biggest upright label that fits, clear of boxes and panels
    asp = .62*len(sid)+.1; free = P.buffer(-.13 if min(P.bounds[2]-P.bounds[0], P.bounds[3]-P.bounds[1]) > 1.2 else -.07).difference(keep); u0, v0, u1, v1 = P.bounds; best = None
    if free.is_empty: free = P.buffer(-.04)
    c0 = np.array(P.centroid.coords[0]); g = np.stack(np.meshgrid(np.arange(u0, u1, .08), np.arange(v0, v1, .08)), -1).reshape(-1, 2); g = g[shapely.contains_xy(free, g[:, 0], g[:, 1])]; g = g[np.argsort(((g-c0)**2).sum(1))]
    lo, hi = .2, cap
    for _ in range(9):
        h = (lo+hi)/2; hw, hh = np.abs(right)*h*asp/2+np.abs(up)*h/2; ok = shapely.contains(free, shapely.box(g[:, 0]-hw, g[:, 1]-hh, g[:, 0]+hw, g[:, 1]+hh))
        if ok.any(): best = (g[ok.argmax()], h); lo = h
        else: hi = h
    if not best: raise SystemExit('no room for the label of '+sid)
    c, h = best; return [[*W(p), z(p)+.045] for p in (c-right*h*asp/2-up*h/2, c+right*h*asp/2-up*h/2, c+right*h*asp/2+up*h/2, c-right*h*asp/2+up*h/2)], h


def band(P, z, W, width=.1, hidden=None, lift=.03):   # the dark line around a roof section: a flat band that starts exactly at its edge and lies inside it, in mm
    g = P.difference(P.buffer(-width, join_style=2), grid_size=1e-4); g = g if hidden is None else g.difference(hidden, grid_size=1e-4); vs, ts = {}, []
    for q in polys(g):
        if q.area < .002: continue
        for t3 in shapely.constrained_delaunay_triangles(q).geoms:
            for p in list(shapely.geometry.polygon.orient(t3, 1).exterior.coords)[:3]: ts.append(vs.setdefault(tuple(int(round(x*1000)) for x in (*W(p), z(p)+lift)), len(vs)))
    return [x for p in vs for x in p], ts


report = []
for b in OLD[:-1]:
    k = b['k']; N = NEW[k]; t = math.radians(N['deg']); M2 = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]); org = np.array(N['o'])
    W = lambda p: tuple(np.asarray(p[:2], float)@M2+org)
    lift = N.get('lift', 0)   # the page has flat ground; a building whose own ground is lower is raised to stand on it
    if lift:
        N = json.loads(json.dumps(N))
        for s in N['s'].values(): s['c'] += lift
        for q in N.get('box', []): q[4] += lift
        for q in N.get('deck', {}).values(): q['z'] += lift
        if N.get('glass'): N['glass']['dz'] += lift
    S = {n: (shapely.geometry.polygon.orient(Polygon(s['p']), 1), (lambda p, i=0 if s['ax'] == 'u' else 1, g=s['g'], c=s['c']: g*p[i]+c), s) for n, s in N['s'].items()}
    body = Body(); oldS = {s['id']: s for s in b['s']}; assert set(S) == {n for n, s in oldS.items() if 'k' not in s}, set(S) ^ set(oldS)
    decks = {'Deck '+u: d for u, d in N.get('deck', {}).items()}; boxes = [box(q[0]-.1, q[2]-.1, q[1]+.1, q[3]+.1) for q in N.get('box', [])]
    solar = N.get('solar'); keep = unary_union(boxes+([box(solar[0]-.05, solar[2]-.05, solar[1]+.05, solar[3]+.05)] if solar else [])); glass = N.get('glass'); opened, back = N.get('open', {}), N.get('back', {})
    everything = unary_union([P for P, _, _ in S.values()])
    strips = {n for n, o in oldS.items() if o['n'] == 2}; near = {}
    for n, (P, z, s) in S.items():
        level, higher = [P], []
        for m, (Q, y, _) in S.items():
            if m == n: continue
            e = P.buffer(.06, join_style=2).intersection(Q)
            if e.area < .004: continue
            c = e.representative_point().coords[0]; d = y(c)-z(c)
            if d > .3: higher.append(m)
            if d > .3 and m in strips:   # under a ridge overhang the wall runs straight on to the ridge, no wider than this roof
                j = 0 if S[m][2]['ax'] == 'u' else 1; q = list(P.bounds); q[j], q[j+2] = Q.bounds[j]-EAVE-.02, Q.bounds[j+2]+EAVE+.02; level.append(box(*q))
            elif d > -.3 or {m, n} == {'N8', 'N13'}:
                if d < .3 and k != 'N' and min(y(q)-z(q) for q in e.convex_hull.exterior.coords) < -.3:   # level along part of the edge only: past that this roof stands clear, and its end wall is set back as usual
                    level.append(e.intersection(not_below(y, z)).buffer(1, join_style=2).intersection(Q).intersection(not_below(y, z)).buffer(.006, join_style=2))
                else: level.append(Q.buffer(.006, join_style=2))
        near[n] = (level, higher)
    # walls stand EAVE in from an open edge. The narrow strips along the ridges are overhangs: the wall is under the ridge.
    wall = {n: Polygon() if n in strips else P if n == 'N13' else P.intersection(unary_union(near[n][0]).buffer(-EAVE, join_style=2)) for n, (P, z, s) in S.items()}
    deep = {n: unary_union([box(q[0], q[2], q[1], q[3]) for q in (Q if isinstance(Q[0], list) else [Q])]) for n, Q in N.get('deep', {}).items()}   # no wall here: photos show it stands deeper under this eave than EAVE
    for n, q in deep.items(): wall[n] = wall[n].difference(q)
    full = {}
    for again in range(2):   # second time round, the walls under the ridge strips are known too and stop a neighbour's roof
        if again:
            for n, (P, z, s) in S.items():
                if n not in strips and n != 'N13': wall[n] = wall[n].union(full[n].intersection(unary_union([full[n]]+near[n][0]).buffer(-EAVE, join_style=2))).difference(deep.get(n, Polygon()))
        for n, (P, z, s) in S.items():   # a lower roof carries on under the eave above it until it meets the wall
            hi = [S[m][0] for m in near[n][1]]; ext = [P]
            if hi:
                over = unary_union(hi).buffer(.004, join_style=2).difference(unary_union([wall[m] for m in S if m != n and m not in near[n][0] and (m in near[n][1] or again and S[m][1](S[m][0].representative_point().coords[0]) > z(S[m][0].representative_point().coords[0])+.3)])); c = list(P.exterior.coords)[:-1]; hit = []
                for p0, p1 in zip(c, c[1:]+c[:1]):
                    d0 = np.subtract(p1, p0)/math.dist(p0, p1); o_ = np.array([d0[1], -d0[0]])*REACH; near_ = unary_union(hi).buffer(.06, join_style=2); e = LineString([p0, p1]).intersection(near_); hit.append((o_, d0) if e.length > .1 else None)
                    if e.length <= .1: continue
                    mid = np.add(p0, p1)/2+o_/REACH*.05
                    if max([S[m][1](mid)-z(mid) for m in near[n][1] if S[m][0].buffer(.06).contains(shapely.Point(mid))]+[-9]) < .25 and near_.contains(shapely.Point(mid)): hit[-1] = None; continue   # level with its neighbour here, as at a ridge
                    for g in (e.geoms if hasattr(e, 'geoms') else [e]):
                        if g.length < .1: continue
                        a0, a1 = np.array(g.coords[0]), np.array(g.coords[-1]); st = Polygon([a0, a1, a1+o_, a0+o_]).intersection(over); edge = LineString([a0, a1]).buffer(.03)
                        ext += [q for q in polys(st) if q.intersects(edge)]
                for i, p in enumerate(c):   # the corner between two such edges
                    if hit[i-1] and hit[i] and hit[i-1][1][0]*hit[i][1][1]-hit[i-1][1][1]*hit[i][1][0] > .9:
                        a0 = np.array(p); q = Polygon([a0, a0+hit[i-1][0], a0+hit[i-1][0]+hit[i][0], a0+hit[i][0]]).intersection(over); ext += [x for x in polys(q) if x.distance(shapely.Point(p)) < .03]
            g = unary_union([q.buffer(.004, join_style=2) for q in ext]).buffer(-.004, join_style=2); cores = g.buffer(-.55, join_style=2).buffer(.55, join_style=2).intersection(g).union(P).buffer(.004, join_style=2).buffer(-.004, join_style=2); cores = unary_union([cores]+[q for q in polys(g.difference(cores)) if q.area > .1 and q.buffer(.03).intersection(P.exterior).length > 1.3]).buffer(.004, join_style=2).buffer(-.004, join_style=2); g = max(polys(cores), key=lambda q: q.area)   # drop narrow tabs in the corners
            if hi and P.area > .985*P.minimum_rotated_rectangle.area:   # a plain rectangle stays one, if what that adds is out of sight
                q = box(*g.bounds); more = q.difference(g)
                if more.area < 1.5 and more.difference(unary_union(hi).buffer(.02)).area < .04: g = q
            full[n] = shapely.geometry.polygon.orient(Polygon(g.exterior).simplify(.012), 1)
    face_ = {}; run_ = {}   # a porch roof that carries on along the front wall under the eave above, like a canopy; the wall behind it is one flat face
    for n, (end, dep, m) in N.get('run', {}).items():
        P, z, s = S[n]; i = 0 if s['ax'] == 'u' else 1; a = 1-i; sg = 1 if s['g'] > 0 else -1; low = P.bounds[i] if sg > 0 else P.bounds[i+2]; line = low+sg*dep; q = [0]*4
        q[i], q[i+2] = sorted((low, line)); q[a], q[a+2] = sorted((end, P.bounds[a+2]-.1 if end < P.bounds[a] else P.bounds[a]+.1)); run_[n] = box(*q)
        full[n] = shapely.geometry.polygon.orient(max(polys(full[n].union(run_[n]).buffer(.004, join_style=2).buffer(-.004, join_style=2)), key=lambda g: g.area).simplify(.012), 1)
        h = [-99, -99, 99, 99]; h[i], h[i+2] = (-99, line) if sg > 0 else (line, 99)
        face_[n] = box(*h).difference(box(*[N['open'][n][j] for j in (0, 2, 1, 3)])) if n in opened else box(*h); face_[m] = box(*h)
    for n in S:
        if k == 'N' and n != 'N2': continue
        g = full[n].buffer(.03, join_style=2).buffer(-.03, join_style=2)
        if k == 'N': g = max(polys(g.difference(box(16, 6.9, 17.58, 7.6))), key=lambda q: q.area)   # a stray tab beside the entry porch
        else:
            for m, (Q, y, _) in S.items():   # a neighbour that rises above this roof along part of their shared edge: run on to its end wall there
                if m == n or m in near[n][1] or m in strips: continue
                e = S[n][0].buffer(.06, join_style=2).intersection(Q); z_ = S[n][1]
                if e.area < .004 or max(y(q)-z_(q) for q in e.convex_hull.exterior.coords) < .35: continue
                x = e.intersection(not_below(y, lambda q: z_(q)+.6)).buffer(EAVE-.055, join_style=2).intersection(Q).intersection(not_below(y, lambda q: z_(q)+.55))
                if x.area > .03: g = g.union(x.buffer(.006, join_style=2)); print(k, n, 'runs on under', m)
            for m in near[n][1]:   # where the wall above was moved back to one flat face, the lower roof follows it
                if m not in face_ or m in strips or n in run_ and N['run'][n][2] == m: continue
                j = 0 if S[m][2]['ax'] == 'u' else 1; q = [-99, -99, 99, 99]; q[1-j], q[3-j] = g.bounds[1-j], g.bounds[3-j]
                for x in polys(S[m][0].intersection(face_[m]).intersection(box(*q)).difference(g)):
                    if x.area < .4 and x.buffer(.02).intersects(g): g = g.union(x.buffer(.006, join_style=2))
            g = max(polys(g.buffer(.02, join_style=2).buffer(-.02, join_style=2)), key=lambda q: q.area); g = straight(g, unary_union([wall[m] for m in near[n][1]]+[Polygon()]))
        full[n] = shapely.geometry.polygon.orient(Polygon(g.exterior).simplify(.012), 1)
    cells = []; walls_n = []; porch = [box(q[0], q[2], q[1], q[3]) for q in opened.values()]
    shed = N.get('shed', [])   # a separate small building: walls straight up to the roof's own edge, thin roof, not joined to the house
    for n in shed: full[n] = S[n][0]
    for n, (P, z, s) in S.items():
        if n in shed: body.solid(P, lambda p: z(p)-.07, z, 0, 0, 0); body.solid(P.buffer(-.02, join_style=2), lambda p: 0, lambda p: z(p)-.05, 1, 1, 1); continue
        body.solid(full[n], lambda p: z(p)-SLAB, z, 2, 0, 2)
        if n in strips: continue
        # a lower neighbour's wall is left out, so the upper wall stays one flat face above the lower roof
        cell = full[n] if n == 'N13' else full[n].intersection(unary_union([full[n]]+near[n][0]+[wall[m].buffer(.01) if k == 'N' else wall[m].buffer(.01).intersection(not_below(S[m][1], z)) for m in S if m != n and n not in near[m][1]]).buffer(-EAVE, join_style=2))
        if n in deep: cell = cell.difference(deep[n])
        if n in opened and any(m in deep for m in near[n][1]): cell = cell.intersection(everything.buffer(-EAVE, join_style=2))   # the porch gable stays flush with the wall behind it
        if k != 'N': cell = tidy(cell, .05)
        for m in near[n][1]:   # beside a wall that was moved back to one flat face, this wall runs on in its own line
            if m not in face_ or m in strips or n in opened: continue
            z_ = S[m][0].intersection(face_[m]); rest = cell.difference(z_.buffer(.01)); j = 0 if S[m][2]['ax'] == 'u' else 1; q = [-99, -99, 99, 99]
            if rest.is_empty: continue
            q[1-j], q[3-j] = rest.intersection(z_.buffer(1, join_style=2)).bounds[1-j::2] if rest.intersects(z_.buffer(1)) else (-99, 99); cell = tidy(cell.difference(z_.difference(box(*q))), .05)
        i = 0 if s['ax'] == 'u' else 1; e0, e1 = P.bounds[i], P.bounds[i+2]; low = e0 if s['g'] > 0 else e1
        if n in back:   # the wall under this eave is set well back
            q = [-99, -99, 99, 99]; q[i], q[i+2] = sorted((low, low+math.copysign(back[n], s['g']))); cell = cell.difference(box(*q))
        if n in face_: cell = cell.difference(face_[n])
        if n in N.get('front', {}):   # the wall follows this line, measured from photos, left to right with the house behind it
            f_ = N['front'][n]; far_ = max(q[1] for q in f_)+1; cell = cell.union(Polygon([*f_, (f_[-1][0], far_), (f_[0][0], far_)])).difference(Polygon([*f_, (f_[-1][0], -99), (f_[0][0], -99)])).difference(box(-99, -99, f_[0][0], far_)); cell = max(polys(cell.buffer(.004, join_style=2).buffer(-.004, join_style=2)), key=lambda q: q.area)
        if n in opened:   # a porch: open below, closed only between the beam and the roof
            u0, u1, v0, v1 = opened[n]; o_ = box(u0, v0, u1, v1); beam = min(z(p) for p in (P if k == 'N' else max(polys(P.intersection(o_)), key=lambda g: g.area)).exterior.coords)-SLAB-.12; beam = N.get('beam', {}).get(n, beam if k == 'N' else beam+SLAB+.1)   # top of the porch opening: level with the roof's low edge in ground photos of G6 and L4; 'beam' holds the measured ones
            body.solid(tidy(cell.intersection(o_), .2) if k != 'N' else cell.intersection(o_), lambda p: beam, lambda p: max(beam+.02, z(p)-SLAB/2), 1, 1, 1); cell_ = cell.intersection(o_); cell = cell.difference(o_)
            for q in N['post']:
                if P.buffer(.1).contains(shapely.Point(q)) and o_.contains(shapely.Point(q)): 
                    post = shapely.Point(q).buffer(.14, cap_style=3); out = post.difference(full[n].buffer(-.03, join_style=2)).area
                    print('post', k, n, q, 'gap closed %.2f' % (z(q)-SLAB-beam-.01), 'under beam' if cell_.contains(post) else 'clear of beam', 'STICKS OUT %.3f' % out if out > .001 else '')
                    body.solid(post, lambda p: 0, lambda p: z(p)-SLAB/2, 5, 5, 5)   # up into the roof itself, so it never stops short
        if k == 'N': walls_n.append((cell, n))   # built below, as one footprint
        else: body.solid(cell, lambda p: 0, lambda p: z(p)-SLAB/2, 1, 1, 1)
        cells.append(cell)
    for q in N.get('fill', []):   # walls the outlines can't give: a room that runs under two roofs (the N1 entry room under N1 and N2)
        for m in S: walls_n.extend((x, m) for x in polys(box(*q).intersection(full[m])))
    for q in N.get('cut', []):   # wall faces the outlines put a few cm off the real flat facade
        walls_n = [(c.difference(box(*q)), m) for c, m in walls_n]
    if walls_n:   # N: one wall footprint, cracks and steps under 25 cm closed, then cut up so that no two walls overlap
        foot = unary_union([c for c, _ in walls_n]).buffer(.12, join_style=2).buffer(-.12, join_style=2)
        foot = unary_union([Polygon(q.exterior, [i for i in q.interiors if Polygon(i).area > 3]) for q in polys(foot)])   # small closed pockets between walls are filled
        walk = [(box(*w['b']), w['h']) for w in N.get('walk', [])]   # a covered walk: the ground floor stands back, the upper wall carries on above the posts
        def wall(x, m):
            top = lambda p, m=m: S[m][1](p)-SLAB/2
            for B, h in walk:
                for y in polys(x.intersection(B)): body.solid(y, lambda p, h=h: h, lambda p, h=h, top=top: max(h+.02, top(p)), 1, 1, 1)
                x = x.difference(B)
            for y in polys(x): body.solid(y, lambda p: 0, top, 1, 1, 1)
        for w in N.get('walk', []):
            for q in w['post']: body.solid(shapely.Point(q).buffer(.14, cap_style=3), lambda p: 0, lambda p, h=w['h']: h+.05, 5, 5, 5)
            if w.get('beam'):   # the timber beam on the post tops, under the upper wall
                ps = w['post']; u = sum(q[0] for q in ps)/len(ps); v0, v1 = min(q[1] for q in ps), max(q[1] for q in ps)
                body.solid(box(u-.15, v0-.14, u+.15, v1+.14), lambda p, h=w['h']: h-.3, lambda p, h=w['h']: h+.01, 5, 5, 5)
        done = Polygon(); order = sorted(walls_n, key=lambda cm: min(S[cm[1]][1](p) for p in polys(cm[0])[0].exterior.coords) if polys(cm[0]) else 0)
        for c, m in order:
            for x in polys(c.difference(done)): wall(x, m)
            done = done.union(c)
        for m in sorted(S, key=lambda m: min(S[m][1](p) for p in S[m][0].exterior.coords)):   # the closed cracks, under the lowest roof above them
            for x in polys(foot.difference(done).intersection(full[m])):   # only cracks and closed pockets, walled on most sides; a filled outside corner would bulge out
                if x.area > .002 and x.exterior.intersection(done.buffer(.01)).length > .7*x.exterior.length: wall(x, m)
            done = done.union(full[m].intersection(foot))
        cells.append(foot)
    gw = .45 if k != 'N' else .2   # N's walls meet at odd angles: close only cracks, not its real recesses
    solidw = unary_union(cells); grooves = solidw.buffer(gw, join_style=2).buffer(-gw, join_style=2).difference(unary_union([solidw.buffer(.002, join_style=2)]+[Q.buffer(.4) for Q in porch])).intersection(everything)
    flat = solidw.buffer(gw, join_style=2).buffer(-gw, join_style=2)
    for q in polys(grooves):   # narrow slots between two walls that are one flat wall in real life
        small = q.area < .02   # a crack a few cm wide where two walls just miss (the seam above B4); a sliver under 2 cm is only rounding
        if small and (k == 'N' or q.area < .004 or q.minimum_rotated_rectangle.area < .004 or q.buffer(-.008).is_empty): continue
        if k == 'N' and q.area > 1.5: continue
        for m, (_, y, _) in S.items():
            part = q.intersection(S[m][0]); pieces = [part]   # cut along the lower roofs' edges, so each piece stops under its own roof
            for t in S:
                if t != m and full[t].intersection(part).area > .004: pieces = [x for y_ in pieces for x in (y_.intersection(full[t]), y_.difference(full[t]))]
            for r in [r for y_ in pieces for r in polys(y_)]:
                c = r.representative_point(); tops = [S[t][1] for t in S if full[t].buffer(.01).contains(c)]
                if r.area > (.003 if small else .01): body.solid(r.buffer(.002, join_style=2).intersection(flat) if small else r.buffer(.01, join_style=2),   # a small one ends on the walls' own corners, so it is exactly flush
                                         lambda p: 0, lambda p: min(t(p) for t in tops)-SLAB/2, 1, 1, 1); print(k, 'groove', m, round(r.area, 2), [round(x, 2) for x in r.bounds])
    for u0, v0, u1, v1, z0 in N.get('plug', []):   # hairline steps beside a porch, closed from the porch roof up
        c = box(u0, v0, u1, v1); body.solid(c, lambda p: z0, lambda p: min(S[t][1](p) for t in S if full[t].intersects(c))-SLAB/2, 1, 1, 1)
    secs = []
    for o in b['s']:
        s = dict(o); n = s['id']; kind = s.get('k')
        if kind == 'glass': secs.append(s); continue
        if kind == 'deck':
            d = decks[n]; u0, u1, v0, v1 = d['b']; hs = d['h']; zf = d['z']; T_ = .2; ax = 0 if hs[0] == 'u' else 1; sg = 1 if hs[1] == '+' else -1
            lo, hi = [u0, v0], [u1, v1]; house, front = (hi, lo) if sg > 0 else (lo, hi); a = 1-ax   # a runs along the front
            def rect(f0, f1, s0, s1):   # f: distance out from the house; s: along the front
                p = [0, 0]; q = [0, 0]; p[ax], q[ax] = house[ax]-sg*f0, house[ax]-sg*f1; p[a], q[a] = s0, s1; return box(min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))
            dep = abs(front[ax]-house[ax]); in_ = max(polys(rect(0, dep-.06, lo[a]+T_, hi[a]-T_).difference(everything)), key=lambda g: g.area)
            # how far behind the eave the house wall really is, measured on the walls just built, so the deck runs right into it
            at = {}
            for x_ in np.arange(lo[a]+.03, hi[a], .05):
                p_ = [0, 0]; q_ = [0, 0]; p_[ax], q_[ax] = house[ax], house[ax]+sg*1.3; p_[a] = q_[a] = x_; g_ = LineString([p_, q_]).intersection(solidw)
                if not g_.is_empty: at[x_] = min(sg*(c_[ax]-house[ax]) for h_ in (g_.geoms if hasattr(g_, 'geoms') else [g_]) for c_ in h_.coords)
            inn = max(np.median(list(at.values())), *[t for x_, t in at.items() if t < np.median(list(at.values()))+.15])+.06
            p_ = [0, 0]; q_ = [0, 0]; p_[ax] = q_[ax] = house[ax]+sg*(inn+.04); p_[a], q_[a] = lo[a]-1, hi[a]+1; g_ = LineString([p_, q_]).intersection(solidw)   # where the house wall behind the deck starts and ends
            ends = max((sorted(c_[a] for c_ in h_.coords) for h_ in (g_.geoms if hasattr(g_, 'geoms') else [g_])), key=lambda e: min(e[-1], hi[a])-max(e[0], lo[a])); was = lo[a], hi[a]
            if .005 < ends[0]-lo[a] < .25: lo[a] = ends[0]   # the deck's side wall is one flat face with the house's own side wall, as the drone photos show
            if .005 < hi[a]-ends[-1] < .25: hi[a] = ends[-1]
            for side_ in (0, 1):   # a house wall that runs out right beside the deck: the deck's side wall stands against it
                w_ = rect(.1, .9, lo[a]-.25, lo[a]) if side_ == 0 else rect(.1, .9, hi[a], hi[a]+.25); w_ = w_.intersection(solidw)
                if w_.area > .01:
                    if side_ == 0: lo[a] = w_.bounds[a+2]
                    else: hi[a] = w_.bounds[a]
            print('deck', k, n, 'house wall', round(min(at.values()), 2), 'to', round(inn-.06, 2), 'behind the eave;', 'side moved to the corner: %s -> %s' % (was, (round(lo[a], 2), round(hi[a], 2))) if was != (lo[a], hi[a]) else 'sides kept')
            wedge = None
            if d['w']:   # the side wall that runs out at an angle to the house wall
                p0, p1 = np.array(d['w'][0], float), np.array(d['w'][1], float); dr = p1-p0; t = (house[ax]+sg*inn-p0[ax])/dr[ax]; p1 = p0+dr*t; way = np.sign(p1[a]-p0[a])
                p_ = [0, 0]; q_ = [0, 0]; p_[ax] = q_[ax] = house[ax]+sg*(inn+.04); half_ = .1*np.hypot(*dr)/abs(dr[ax])-.06*abs(dr[a]/dr[ax]); p_[a], q_[a] = p0[a], p1[a]+way*2; g_ = LineString([p_, q_]).intersection(solidw); at_ = list(p_); at_[a] = p1[a]
                run = min((g_.geoms if hasattr(g_, 'geoms') else [g_]), key=lambda h_: h_.distance(Point(at_))); e_ = max(way*c_[a] for c_ in run.coords)*way; short = way*(e_-p1[a])-half_   # from the outer face of the angled wall to the house corner
                print('   angled wall', k, n, 'outer face to house corner: %.1f cm' % (short*100))
                if short < -.003 or .003 < short < .25: print('   angled wall ended', round(short*100, 1), 'cm from the house corner, now on it', k, n); p1[a] = e_-way*half_
                mid = np.array(p0); mid[a] = (lo[a]+hi[a])/2; far = np.array(mid); far[ax] = p1[ax]; wedge = Polygon([p0, p1, far, mid]).buffer(0); d = dict(d, w=[p0.tolist(), p1.tolist()])
            room = unary_union([rect(-inn, dep-d['room'], lo[a], hi[a])]+([wedge, LineString(d['w']).buffer(.1, cap_style=2)] if wedge else [])); room = max(polys(room.buffer(.01, join_style=2).buffer(-.01, join_style=2)), key=lambda g: g.area)
            half = dep-1.75; EAR = .05; f0w = abs(d['w'][0][ax]-house[ax]) if d['w'] else 0; e_ = dep-d['room']; tall, low = [], []
            for s0, s1 in ((lo[a], lo[a]+T_), (hi[a]-T_, hi[a])):   # stucco side walls: tall by the house, low further out
                low.append(rect(half, e_, s0, s1))
                if wedge is not None and abs((s0+s1)/2-d['w'][0][a]) < .5:   # bends and runs out at an angle to the house wall
                    q_ = [0, 0]; q_[ax] = house[ax]-sg*half; q_[a] = (s0+s1)/2; tall.append(LineString([q_, *d['w']]).buffer(.1, cap_style=2, join_style=2))
                else: tall.append(rect(-inn, half, s0, s1))
            tall, low = unary_union(tall), unary_union(low); inside = max(polys(room.difference(tall.union(low).buffer(.003, join_style=2))), key=lambda g: g.area).buffer(.003, join_style=2)
            body.stack([(tall, zf+.95), (low, zf+.6), (inside, zf)], 1)
            body.solid(rect(e_, dep, lo[a], hi[a]).union(rect(e_-.05, e_, lo[a]+.03, hi[a]-.03)), lambda p: zf-.28, lambda p: zf-.005, 1, 3, 2)
            floor = unary_union([rect(-inn, dep-.06, lo[a]+T_, hi[a]-T_), rect(dep-d['room'], dep-.06, lo[a]+EAR, hi[a]-EAR)]+([wedge.difference(LineString(d['w']).buffer(.1, cap_style=2)).difference(rect(f0w, dep, lo[a], lo[a]+T_).union(rect(f0w, dep, hi[a]-T_, hi[a])))] if wedge else []))   # all of the floor you can stand on: back to the house wall, out to the angled wall and the railings
            floor = floor.difference(solidw)   # it ends at the house wall
            floor = max(polys(floor.buffer(.01, join_style=2).buffer(-.01, join_style=2).simplify(.02)), key=lambda g: g.area)
            c = list(shapely.geometry.polygon.orient(floor, 1).exterior.coords)
            corner = lambda f, x: W([x, house[1]-sg*f] if ax else [house[0]-sg*f, x]); r2 = lambda p, q: [round(x, 2) for x in (*p, *q)]
            s['rails'] = [r2(corner(dep-.05, lo[a]+.05), corner(dep-.05, hi[a]-.05)), r2(corner(half, lo[a]+.1), corner(dep-.05, lo[a]+.1)), r2(corner(half, hi[a]-.1), corner(dep-.05, hi[a]-.1))]
            up = np.zeros(2); up[ax] = sg; UP = up@M2; m = np.array(in_.centroid.coords[0]); side = min(dep, hi[a]-lo[a]-2*T_)-.5; lw = side; lh = lw/(.62*len(n)+.1)
            s.update(z=round(zf, 2), lc=[*[round(x, 3) for x in W(m)], round(lw, 3), round(lh, 3), round(float(UP[0]), 4), round(float(UP[1]), 4)], a=int(round(floor.area*SQFT/5)*5), n=0)
            rt = np.array([up[1], -up[0]]); L = [[*W(p), zf+.06] for p in (m-rt*lw/2-up*lh/2, m+rt*lw/2-up*lh/2, m+rt*lw/2+up*lh/2, m-rt*lw/2+up*lh/2)]
            face = -UP; P, z = floor, (lambda p: zf+.04); s['s'] = None
            s['e'], s['et'] = band(floor.buffer(-.01, join_style=2), z, W)
        else:
            P, z, q = S[n]; seen = P; P = full[n]; i = 0 if q['ax'] == 'u' else 1; down = np.zeros(2); down[i] = -np.sign(q['g']); face = down@M2
            l = np.array(o['l']); u = np.array([(l[3]-l[0])[:2]@M2[0], (l[3]-l[0])[:2]@M2[1]]); up = np.zeros(2); j = int(np.abs(u).argmax()); up[j] = np.sign(u[j]); rt = np.array([up[1], -up[0]])
            others = unary_union([Q for m, (Q, y, _) in S.items() if m != n and y(Q.centroid.coords[0]) > z(Q.centroid.coords[0])+.05 and Q.intersects(P)]) ; cut = keep if others.is_empty else keep.union(others)
            L, h = label(seen, z, n, up, rt, 1.7, cut)
            sl = -down; r2_ = np.array([sl[1], -sl[0]]); L2, h2 = label(seen, z, n, sl, r2_, 1.7, cut)   # reads up the slope when that costs little
            if h2 > h*.8 and k != 'N': L, h = L2, h2
            s.update(a=int(round(P.area*math.hypot(1, q['g'])*SQFT/5)*5), s=int(q['in12']) if q['in12'] == int(q['in12']) else q['in12'], m=round(h, 2))
            s['n'] = 2 if n in strips else 3 if P.area > seen.area+.5 else 0
            c = list(P.exterior.coords)
            under = []   # tucked right up under a neighbour's roof: nothing to outline there
            for m in S:
                q = shapely.MultiPolygon(polys(S[m][0].intersection(P)))
                if m != n and q.area > .001:
                    for w_ in (not_below(S[m][1], lambda p: z(p)+.27), not_below(z, lambda p: S[m][1](p)-.05)): q = shapely.MultiPolygon(polys(q.intersection(w_, grid_size=1e-4)))
                    under += polys(q)
            tucked = unary_union([Polygon()]+[q.buffer(.002, join_style=2) for q in under]); s['e'], s['et'] = band(P, z, W, hidden=tucked)
            if n in N.get('noline', {}):   # no outline where a neighbour's roof corner lands on this roof
                q_ = box(*N['noline'][n]); E_ = np.array(s['e'], float).reshape(-1, 3)/1000; uv = (E_[:, :2]-np.array(N['o']))@M2.T; s['et'] = [i_ for t_ in np.array(s['et']).reshape(-1, 3) if not q_.contains(Point(uv[t_].mean(0))) for i_ in map(int, t_)]
        s['d'] = DIRS[round(math.degrees(math.atan2(face[1], face[0]))/45) % 8]
        if o['d'] != s['d']: report.append(f"{n} faces {o['d']} -> {s['d']}")
        vs, ts = [], []
        for part in [P] if s.get('k') == 'deck' or tucked.is_empty else polys(P.difference(tucked, grid_size=1e-4)):   # the coloured surface leaves out what is tucked under a neighbour, so it cannot show through
          for t3 in shapely.constrained_delaunay_triangles(part).geoms:
            for p in list(shapely.geometry.polygon.orient(t3, 1).exterior.coords)[:3]:
                if p not in vs: vs.append(p)
                ts.append(vs.index(p))
        s['v'] = [int(round(x*100)) for p in vs for x in (*W(p), z(p)+(0 if s.get('k') == 'deck' else .015))]; s['t'] = ts; s['r'] = [[[round(x, 2) for x in (*W(p), z(p))] for p in c]]; s['l'] = [[round(float(x), 3) for x in p] for p in L]
        secs.append(s)
    if glass:   # the greenhouse keeps its curved shape, moved and stretched to its measured footprint
        g = next(s for s in secs if s.get('k') == 'glass'); r = np.array([p for q in g['r'] for p in q]); th = math.radians(glass['olddeg']); R0 = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]]); uv = r[:, :2]@R0.T; a0, a1 = uv.min(0), uv.max(0); b0, b1 = np.array(glass['b'][::2]), np.array(glass['b'][1::2])
        g_old = [p for q in g['r'] for p in q]
        def mv(p): q = (np.array(p[:2])@R0.T-a0)/(a1-a0)*(b1-b0)+b0; return (*W(q), p[2]+glass['dz'])
        g['v'] = [int(round(x*100)) for i in range(0, len(g['v']), 3) for x in mv([q/100 for q in g['v'][i:i+3]])]; g['r'] = [[[round(x, 2) for x in mv(p)] for p in q] for q in g['r']]; g['l'] = [[round(x, 3) for x in mv(p)] for p in g['l']]
        Vg = [tuple(mv(p)) for p in g_old]; Uv = [((np.array(p[:2])-org)@M2.T) for p in Vg]   # its outline follows the curve
        ends = [sorted({(round(float(q[1]), 3), round(p[2], 3)) for p, q in zip(Vg, Uv) if abs(q[0]-e) < .06}) for e in (b0[0], b1[0])]; e, et = [], []
        def quad(ps): j = len(e)//3; e.extend(int(round(x*1000)) for u, v, h in ps for x in (*W((u, v)), h+.02)); et.extend((j, j+1, j+2, j, j+2, j+3))
        for u, w_, prof in ((b0[0], .1, ends[0]), (b1[0], -.1, ends[1])):
            for (v0, h0), (v1, h1) in zip(prof, prof[1:]): quad([(u, v0, h0), (u+w_, v0, h0), (u+w_, v1, h1), (u, v1, h1)])
        for prof in (ends[0], ends[0][::-1]):   # front and back edge: the first .1 m along the curve
            left = .1
            for (v0, h0), (v1, h1) in zip(prof, prof[1:]):
                L_ = math.hypot(v1-v0, h1-h0); f = min(1, left/L_); v1, h1 = v0+(v1-v0)*f, h0+(h1-h0)*f; quad([(b0[0]+.1, v0, h0), (b1[0]-.1, v0, h0), (b1[0]-.1, v1, h1), (b0[0]+.1, v1, h1)]); left -= L_
                if left <= .001: break
        g['e'], g['et'] = e, et
        V = np.array(b['v']).reshape(-1, 3)/100
        for i, c in enumerate(b['c']):
            if c not in (4, 5): continue
            T3 = [V[j] for j in b['f'][3*i:3*i+3]]; uvs = [(np.array(p[:2])@R0.T-a0)/(a1-a0) for p in T3]
            if max(max(abs(q-.5)) for q in uvs) > .55: continue   # an old porch post, not part of the greenhouse
            body.tri(*[(*mv(p)[:2], 0 if p[2] < .05 else mv(p)[2]) for p in T3], c)
        side = [mv(p) for p in g_old if abs(((np.array(p[:2])@R0.T-a0)/(a1-a0))[0]) < .02]; side.sort(key=lambda p: ((np.array(p[:2])-org)@M2.T)[1])   # the left end, from the front to the house
        F = (*side[0][:2], 0)
        for p, q in zip([(*side[0][:2], 0)]+side, side+[(*side[-1][:2], 0)]): body.tri(F, p, q, 4); body.tri(q, p, F, 4)
        body.solid(box(b0[0]-.03, b0[1]-.05, b1[0]+.05, b1[1]).difference(box(b0[0]+.1, b0[1]+.1, b1[0]-.1, 99)), lambda p: 0, lambda p: .35, 1, 1, 1)   # low stucco wall it stands on
        if 'fill' in glass: z = S['C10'][1]; q = glass['fill']; body.solid(box(q[0], q[2], q[1], q[3]), lambda p: 0, lambda p: z(p)-SLAB/2, 1, 1, 1)   # house wall it is built against

    bx = []
    for u0, u1, v0, v1, top in N.get('box', []):
        c = ((u0+u1)/2, (v0+v1)/2); zz = [min(z(p) for p in ((u0, v0), (u1, v1))) for P, z, _ in S.values() if P.contains(shapely.Point(c))]; bx.append([*[round(x, 2) for x in W(c)], round(max(zz)-.1, 2), top, round(u1-u0, 2), round(v1-v0, 2), N['deg']])
    pn = []
    if solar: z = S[solar[4]][1]; u0, u1, v0, v1 = solar[:4]; pn = [{'t': 'solar', 'p': [[round(x, 2) for x in (*W(p), z(p)+.02)] for p in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]}]
    xy = np.array([p[:2] for s in secs for p in s['r'][0]]); c = (xy.min(0)+xy.max(0))/2; b.update(x=round(float(c[0]), 2), y=round(float(c[1]), 2), h=round(max([q[3] for q in bx]+[p[2] for s in secs for p in s['r'][0]]), 2), r=round(float(np.hypot(*(xy-c).T).max()), 1), v=body.v, f=body.f, c=body.c, b=bx, p=pn, s=secs)
# trees read off the drone photos: x, y, height, crown radius, kind (0 bare or leafy tree, 1 evergreen, 2 shrub, 3 red leaves)
site = OLD[-1]; site['up'] = NEW['up']; del site['v']; site['trees'] = json.loads((pathlib.Path(__file__).parent/'trees.json').read_text())
ver = hashlib.sha1(json.dumps(OLD, separators=(',', ':')).encode()).hexdigest()[:8]; site['v'] = ver
OUT.write_text('[\n'+',\n'.join(json.dumps(x, separators=(',', ':')) for x in OLD)+'\n]\n')
import re; h = PAGE.read_text(); h2 = re.sub(r"VER='[0-9a-f]{8}',DATA='model\.json\?v=[0-9a-f]{8}'", f"VER='{ver}',DATA='model.json?v={ver}'", h); assert ver in h2; PAGE.write_text(h2)
print('version', ver, OUT.stat().st_size//1024, 'KB'); print('\n'.join(report))
