"""Add the 13 decks to roofs/model.json as numbered sections, named by unit.

Each deck floor is already in the building bodies (colour index 3, about
2.3-3.1 m up). This finds each floor, fits a rectangle to it, works out which
side is open (no wall above that edge), and stores:
  id "Deck <unit>", kind "deck", the outline, a label quad, and the railing line.
Run it again after regenerating model.json:  python3 tools/add_decks.py
"""
import json, math, sys, pathlib
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, polygonize

PATH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent.parent / 'roofs' / 'model.json')
UNIT_FIX = {}
NOT_DECKS = {'4'}  # units whose flat floor in the model is not a deck (Ben: unit 4 has no back deck)
RAIL_COLOUR = {'21': 'black'}  # the one deck in the photos with a dark railing  # e.g. {'C': {'4': '3'}} if a deck's unit turns out wrong
DIRS = ['E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE']


def tri_area(p):
    return abs((p[1][0]-p[0][0])*(p[2][1]-p[0][1])-(p[2][0]-p[0][0])*(p[1][1]-p[0][1]))/2


def hull(pts):
    pts = sorted(set(pts))
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1]+up[:-1]


def min_rect(h):
    best = None
    for i in range(len(h)):
        a, b = h[i], h[(i+1) % len(h)]
        L = math.hypot(b[0]-a[0], b[1]-a[1])
        if L < 1e-6: continue
        ux, uy = (b[0]-a[0])/L, (b[1]-a[1])/L
        us = [p[0]*ux+p[1]*uy for p in h]; ws = [-p[0]*uy+p[1]*ux for p in h]
        area = (max(us)-min(us))*(max(ws)-min(ws))
        if best is None or area < best[0]:
            best = (area, ux, uy, min(us), max(us), min(ws), max(ws))
    _, ux, uy, u0, u1, w0, w1 = best
    to = lambda u, w: (u*ux-w*uy, u*uy+w*ux)
    return [to(u0, w0), to(u1, w0), to(u1, w1), to(u0, w1)]  # counter-clockwise


def ray_hits(o, d, tris):
    for a, b, c in tris:
        e1 = [b[i]-a[i] for i in range(3)]; e2 = [c[i]-a[i] for i in range(3)]
        p = [d[1]*e2[2]-d[2]*e2[1], d[2]*e2[0]-d[0]*e2[2], d[0]*e2[1]-d[1]*e2[0]]
        det = sum(e1[i]*p[i] for i in range(3))
        if abs(det) < 1e-9: continue
        t0 = [o[i]-a[i] for i in range(3)]
        u = sum(t0[i]*p[i] for i in range(3))/det
        if u < 0 or u > 1: continue
        q = [t0[1]*e1[2]-t0[2]*e1[1], t0[2]*e1[0]-t0[0]*e1[2], t0[0]*e1[1]-t0[1]*e1[0]]
        v = sum(d[i]*q[i] for i in range(3))/det
        if v < 0 or u+v > 1: continue
        t = sum(e2[i]*q[i] for i in range(3))/det
        if 0 < t < 1: return True
    return False


def seg_d(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]; L = dx*dx+dy*dy or 1e-9
    t = max(0, min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/L))
    return math.hypot(p[0]-a[0]-t*dx, p[1]-a[1]-t*dy)


d = json.loads(PATH.read_text())
n = 0
for b in d[:-1]:
    b['s'] = [s for s in b['s'] if s.get('k') != 'deck']
    V, F, C = b['v'], b['f'], b['c']
    pts = lambda j: [(V[k*3]/100, V[k*3+1]/100, V[k*3+2]/100) for k in F[j*3:j*3+3]]
    walls = [pts(j) for j in range(len(F)//3) if max(q[2] for q in pts(j))-min(q[2] for q in pts(j)) > .3]
    floors = []
    for j in range(len(F)//3):
        p = pts(j)
        if C[j] == 3 and max(q[2] for q in p)-min(q[2] for q in p) < .02 and 2 < p[0][2] < 3.5:
            floors.append(p)
    groups = []; flat = 0
    for t in floors:
        ks = {(round(q[0], 2), round(q[1], 2)) for q in t}
        hit = [g for g in groups if g['k'] & ks and abs(g['z']-t[0][2]) < .05]
        g2 = {'k': ks, 't': [t], 'z': t[0][2]}
        for g in hit: g2['k'] |= g['k']; g2['t'] += g['t']; groups.remove(g)
        groups.append(g2)
    for g in groups:
        area = sum(tri_area(t) for t in g['t'])
        if area < 4: continue
        z = g['z']; rect = min_rect(hull(list(g['k'])))
        cx = sum(p[0] for p in rect)/4; cy = sum(p[1] for p in rect)/4
        # which edges have a wall above them
        open_e = []
        for i in range(4):
            a, c = rect[i], rect[(i+1) % 4]
            mx, my = (a[0]+c[0])/2, (a[1]+c[1])/2
            ox, oy = mx-cx, my-cy; L = math.hypot(ox, oy); ox, oy = ox/L, oy/L
            hits = 0
            for f in (.25, .5, .75):
                sx, sy = a[0]+(c[0]-a[0])*f-ox*.3, a[1]+(c[1]-a[1])*f-oy*.3
                hits += ray_hits((sx, sy, z+.45), (ox*.6, oy*.6, 0), walls)
            open_e.append((hits, -math.hypot(c[0]-a[0], c[1]-a[1]), i))
        open_e.sort(); ei = open_e[0][2]
        hitmap = {i: h for h, _, i in open_e}
        side_missing = [k for k, i in ((1, (ei+1) % 4), (3, (ei+3) % 4)) if hitmap[i] < 2]
        rect = rect[ei:]+rect[:ei]  # rect[0]->rect[1] is now the open (railing) edge
        a, c = rect[0], rect[1]
        ex, ey = c[0]-a[0], c[1]-a[1]; L = math.hypot(ex, ey)
        ox, oy = (a[0]+c[0])/2-cx, (a[1]+c[1])/2-cy; OL = math.hypot(ox, oy); ox, oy = ox/OL, oy/OL
        face = DIRS[round(math.degrees(math.atan2(oy, ox))/45) % 8]
        near = min(b['s'], key=lambda s: min(seg_d((cx, cy), r[i], r[i+1]) for r in s['r'] for i in range(len(r)-1)))
        unit = UNIT_FIX.get(b['k'], {}).get(near['u'], near['u'])
        sid = 'Deck U' + unit
        if unit in NOT_DECKS: continue
        depth = math.hypot(rect[3][0]-rect[0][0], rect[3][1]-rect[0][1])
        # label: reads upright from the open end, so "up" points back toward the house
        lw = min(L*.78, 3.4); lh = lw/(.62*len(sid)+.1)
        if lh > depth*.5: lh = depth*.5; lw = lh*(.62*len(sid)+.1)
        upx, upy = -ox, -oy
        rx, ry = upy, -upx         # right-hand side, for text whose top points at the house
        zl = z+.06
        lab = [(cx-rx*lw/2-upx*lh/2, cy-ry*lw/2-upy*lh/2), (cx+rx*lw/2-upx*lh/2, cy+ry*lw/2-upy*lh/2),
               (cx+rx*lw/2+upx*lh/2, cy+ry*lw/2+upy*lh/2), (cx-rx*lw/2+upx*lh/2, cy-ry*lw/2+upy*lh/2)]
        zs = z+.04
        ring = [[round(p[0], 2), round(p[1], 2), round(zs, 2)] for p in rect]
        # The deck outline is the floor itself, which follows the walls of the floor below
        # (not the bounding box). A railing goes on each outline edge that has no stucco wall
        # beside it and isn't against the house.
        poly = unary_union([Polygon([(v[0], v[1]) for v in t]).buffer(.005) for t in g['t']]).buffer(-.005)
        if poly.geom_type != 'Polygon': poly = max(poly.geoms, key=lambda x: x.area)
        poly = shapely.geometry.polygon.orient(Polygon(poly.exterior).simplify(.04), 1)
        area = poly.area
        ring2 = list(poly.exterior.coords)[:-1]
        rails = []
        for i in range(len(ring2)):
            p1, p2 = ring2[i], ring2[(i+1) % len(ring2)]
            ex2, ey2 = p2[0]-p1[0], p2[1]-p1[1]; l2 = math.hypot(ex2, ey2)
            if l2 < .15: continue
            ox2, oy2 = ey2/l2, -ex2/l2  # outward for a counter-clockwise ring
            blocked = 0
            for f in (.2, .5, .8):
                sx, sy = p1[0]+ex2*f-ox2*.35, p1[1]+ey2*f-oy2*.35
                for h in (.3, 1.8):
                    if ray_hits((sx, sy, z+h), (ox2*.8, oy2*.8, 0), walls): blocked += 1; break
            if blocked <= 1:
                rails.append([round(p1[0], 2), round(p1[1], 2), round(p2[0], 2), round(p2[1], 2)])
        if not rails:  # walled all round in the model: railing on every outline edge facing the open end
            for i in range(len(ring2)):
                p1, p2 = ring2[i], ring2[(i+1) % len(ring2)]
                ex2, ey2 = p2[0]-p1[0], p2[1]-p1[1]; l2 = math.hypot(ex2, ey2)
                if l2 < .3 or (ey2/l2)*ox+(-ex2/l2)*oy < .7: continue
                rails.append([round(p1[0], 2), round(p1[1], 2), round(p2[0], 2), round(p2[1], 2)])
        # label: largest size that fits in the open floor, clear of the side walls
        from shapely.ops import polylabel
        inner = poly.buffer(-.3)
        if inner.is_empty: inner = poly.buffer(-.1)
        if inner.geom_type != 'Polygon': inner = max(inner.geoms, key=lambda x: x.area)
        lc = None
        c0 = polylabel(inner, .02); asp = .62*len(sid)+.1
        for k in range(40):
            lw2 = 3.4*(.94**k); lh2 = lw2/asp
            for dx, dy in [(0, 0)]+[(math.cos(t/8*math.pi)*r, math.sin(t/8*math.pi)*r) for r in (.2, .4, .6) for t in range(16)]:
                mx, my = c0.x+dx, c0.y+dy
                q = [(mx-rx*lw2/2-upx*lh2/2, my-ry*lw2/2-upy*lh2/2), (mx+rx*lw2/2-upx*lh2/2, my+ry*lw2/2-upy*lh2/2),
                     (mx+rx*lw2/2+upx*lh2/2, my+ry*lw2/2+upy*lh2/2), (mx-rx*lw2/2+upx*lh2/2, my-ry*lw2/2+upy*lh2/2)]
                q90 = [(mx-upx*lw2/2+rx*lh2/2, my-upy*lw2/2+ry*lh2/2), (mx+upx*lw2/2+rx*lh2/2, my+upy*lw2/2+ry*lh2/2),
                       (mx+upx*lw2/2-rx*lh2/2, my+upy*lw2/2-ry*lh2/2), (mx-upx*lw2/2-rx*lh2/2, my-upy*lw2/2-ry*lh2/2)]
                if inner.contains(Polygon(q)) and inner.contains(Polygon(q90)):  # fits turned either way
                    lab = q; lc = [round(mx, 3), round(my, 3), round(lw2, 3), round(lh2, 3), round(upx, 4), round(upy, 4)]; break
            else: continue
            break
        tris = [t for t in shapely.constrained_delaunay_triangles(poly).geoms]
        verts = []; tix = []
        for t in tris:
            for c in list(t.exterior.coords)[:3]:
                k = next((i for i, v in enumerate(verts) if abs(v[0]-c[0]) < 1e-6 and abs(v[1]-c[1]) < 1e-6), None)
                if k is None: verts.append(c); k = len(verts)-1
                tix.append(k)
        ring = [[round(v[0], 2), round(v[1], 2), round(zs, 2)] for v in verts]
        outline = [[round(v[0], 2), round(v[1], 2), round(zs, 2)] for v in ring2]
        rail = []; wall = []
        b['s'].append({
            'id': sid, 'k': 'deck', 'u': unit, 'a': int(round(area*10.7639/5)*5), 's': None, 'd': face, 'n': 0, 'c': 0,
            'v': [int(round(q*100)) for p in ring for q in p], 't': tix,
            'r': [outline+[outline[0]]], 'l': [[round(p[0], 3), round(p[1], 3), round(zl, 3)] for p in lab], 'm': 0,
            'rails': rails, 'z': round(z, 2), 'lc': lc,
        })
        n += 1
        print(f"{b['k']}: {sid:9} {area*10.764:5.0f} sq ft, open end faces {face}, {len(rails)} railing runs, outline {len(ring2)} corners")
d[-1]['decks'] = n
PATH.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print(n, 'decks')
