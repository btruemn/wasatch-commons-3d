"""Add the 13 decks to roofs/model.json as numbered sections, named by unit.

Each deck floor is already in the building bodies (colour index 3, about
2.3-3.1 m up). This finds each floor, fits a rectangle to it, works out which
side is open (no wall above that edge), and stores:
  id "Deck <unit>", kind "deck", the outline, a label quad, and the railing line.
Run it again after regenerating model.json:  python3 tools/add_decks.py
"""
import json, math, sys, pathlib

PATH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent.parent / 'roofs' / 'model.json')
UNIT_FIX = {}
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
        if C[j] == 3 and max(q[2] for q in p)-min(q[2] for q in p) < .02 and 2 < p[0][2] < 3.3:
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
        # Build each side as in the drone photos: stucco wall over the back half, metal railing
        # over the front half and across the open end. A side that is a tall house wall gets neither.
        ux, uy = (rect[1][0]-rect[0][0])/L, (rect[1][1]-rect[0][1])/L
        nx, ny = (rect[3][0]-rect[0][0])/depth, (rect[3][1]-rect[0][1])/depth
        to = lambda u, w: [round(rect[0][0]+ux*u+nx*w, 2), round(rect[0][1]+uy*u+ny*w, 2)]
        def house_side(u_in, out):
            return sum(ray_hits((*to(u_in, depth*t), z+1.8), (out[0]*.6, out[1]*.6, 0), walls) for t in (.3, .6)) >= 1
        open0 = not house_side(.3, (-ux, -uy)); open1 = not house_side(L-.3, (ux, uy))
        half = depth*.5
        rail = ([to(.04, half)] if open0 else []) + [to(.04, .04), to(L-.04, .04)] + ([to(L-.04, half)] if open1 else [])
        wall = ([to(.075, half)+to(.075, depth-.02)] if open0 else []) + ([to(L-.075, half)+to(L-.075, depth-.02)] if open1 else [])
        # flatten the old parapet pieces that stood on the deck: any body vertex over the deck,
        # between the floor and railing height, is lowered onto the floor
        for k in range(len(V)//3):
            vx, vy, vz = V[k*3]/100, V[k*3+1]/100, V[k*3+2]/100
            if not z+.02 < vz < z+1.7: continue
            u = (vx-rect[0][0])*ux+(vy-rect[0][1])*uy; w = (vx-rect[0][0])*nx+(vy-rect[0][1])*ny
            if -.35 < u < L+.35 and -.35 < w < depth-.08: V[k*3+2] = int(round(z*100)); flat += 1
        b['s'].append({
            'id': sid, 'k': 'deck', 'u': unit, 'a': int(round(area*10.7639/5)*5), 's': None, 'd': face, 'n': 0, 'c': 0,
            'v': [int(round(q*100)) for p in ring for q in p], 't': [0, 1, 2, 0, 2, 3],
            'r': [ring+[ring[0]]], 'l': [[round(p[0], 3), round(p[1], 3), round(zl, 3)] for p in lab], 'm': 0,
            'rail': rail, 'wall': wall, 'z': round(z, 2),
        })
        n += 1
        print(f"{b['k']}: {sid:9} {area*10.764:5.0f} sq ft, open end faces {face}, deck sides {int(open0)+int(open1)}")
    if flat: print(f"  {b['k']}: lowered {flat} old parapet points onto the deck floors")
d[-1]['decks'] = n
PATH.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print(n, 'decks')
