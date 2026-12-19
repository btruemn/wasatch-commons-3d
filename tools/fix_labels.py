"""Move roof labels out from under higher roofs, so they can be seen.

A label is hidden from most angles when part of it sits under a roof above it
(N13 under N12, for example). For each such section, this refits the label, at
the same angle, into the part of the section that is open to the sky.
Run after tools/add_decks.py:  python3 tools/fix_labels.py
"""
import json, math, sys, pathlib
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union, polylabel

PATH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent.parent / 'roofs' / 'model.json')
d = json.loads(PATH.read_text())


def plane(r):
    (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = r[0], r[1], r[2]
    for k in range(2, len(r)):
        x3, y3, z3 = r[k]
        nx = (y2-y1)*(z3-z1)-(z2-z1)*(y3-y1); ny = (z2-z1)*(x3-x1)-(x2-x1)*(z3-z1); nz = (x2-x1)*(y3-y1)-(y2-y1)*(x3-x1)
        if abs(nz) > 1e-6: break
    return lambda x, y: z1-(nx*(x-x1)+ny*(y-y1))/nz


moved = []
for b in d[:-1]:
    secs = [s for s in b['s'] if s.get('k') != 'deck']
    for s in secs:
        ring = s.get('_r0', s['r'])[0]; P = Polygon([(p[0], p[1]) for p in ring]).buffer(0)
        top = max(p[2] for p in ring)
        zs = plane(ring); over = []
        for o in secs:
            if o is s: continue
            Po = Polygon([(p[0], p[1]) for p in o.get('_r0', o['r'])[0]]).buffer(0); inter = P.intersection(Po)
            if inter.area < .05: continue
            c = inter.representative_point()
            if plane(o['r'][0])(c.x, c.y) > zs(c.x, c.y)+.05: over.append(inter)  # this part is under roof o
        if not over: continue
        cover = unary_union(over).buffer(.15)
        l = s['l']; lab = Polygon([(p[0], p[1]) for p in l])
        if lab.intersection(cover).area < lab.area*.08: continue
        free = P.difference(cover).buffer(-.12)
        if free.is_empty: continue
        if free.geom_type != 'Polygon': free = max(free.geoms, key=lambda g: g.area)
        W = math.dist(l[0][:2], l[1][:2]); H = math.dist(l[0][:2], l[3][:2])
        rx, ry = (l[1][0]-l[0][0])/W, (l[1][1]-l[0][1])/W; ux, uy = (l[3][0]-l[0][0])/H, (l[3][1]-l[0][1])/H
        c0 = polylabel(free, .02); z = plane(ring)
        for k in range(40):
            w, h = W*.95**k, H*.95**k; done = None
            for dx, dy in [(0, 0)]+[(math.cos(t/8*math.pi)*r, math.sin(t/8*math.pi)*r) for r in (.15, .3, .5) for t in range(16)]:
                mx, my = c0.x+dx, c0.y+dy
                q = [(mx-rx*w/2-ux*h/2, my-ry*w/2-uy*h/2), (mx+rx*w/2-ux*h/2, my+ry*w/2-uy*h/2),
                     (mx+rx*w/2+ux*h/2, my+ry*w/2+uy*h/2), (mx-rx*w/2+ux*h/2, my-ry*w/2+uy*h/2)]
                if free.contains(Polygon(q)): done = q; break
            if done: break
        if not done: continue
        lift = l[0][2]-z(l[0][0], l[0][1])  # keep the same small gap above the roof
        s['l'] = [[round(x, 3), round(y, 3), round(z(x, y)+lift, 3)] for x, y in done]
        moved.append(f"{s['id']} ({w/W:.0%} size)")
# A section drawn just under the building's own roof slab (N13) is hidden from most angles.
# Lift it, outline and label to sit on top of the slab.
def bary(px, py, t):
    (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = t
    dd = (y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
    if abs(dd) < 1e-9: return None
    a1 = ((y2-y3)*(px-x3)+(x3-x2)*(py-y3))/dd; a2 = ((y3-y1)*(px-x3)+(x1-x3)*(py-y3))/dd; a3 = 1-a1-a2
    return a1*z1+a2*z2+a3*z3 if min(a1, a2, a3) >= -1e-6 else None
for b in d[:-1]:
    V, F = b['v'], b['f']
    tris = [[(V[k*3]/100, V[k*3+1]/100, V[k*3+2]/100) for k in F[j*3:j*3+3]] for j in range(len(F)//3)]
    for s in b['s']:
        if s.get('k') in ('deck', 'glass'): continue
        r0 = s.get('_r0', s['r'])[0]; P = Polygon([(p[0], p[1]) for p in r0]).buffer(0); zs = plane(r0); lifts = []
        for pt in [P.buffer(-.5).representative_point(), P.buffer(-.8).representative_point()]:  # well inside: grown edges reach under eaves
            if pt.is_empty: continue
            for t in tris:
                zb = bary(pt.x, pt.y, t)
                if zb is None or not .01 < zb-zs(pt.x, pt.y) < .3: continue
                ga, gb = zs(pt.x+1, pt.y)-zs(pt.x, pt.y), zs(pt.x, pt.y+1)-zs(pt.x, pt.y)
                (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = t
                nt = np.cross([x2-x1, y2-y1, z2-z1], [x3-x1, y3-y1, z3-z1]); nt = nt/np.linalg.norm(nt)
                ns = np.array([-ga, -gb, 1.])/math.hypot(ga, gb, 1)
                if abs(np.dot(nt, ns)) > .99: lifts.append(zb-zs(pt.x, pt.y))   # a slab parallel to it
        if not lifts: continue
        dz = max(lifts)+.02
        s['v'] = [v+int(round(dz*100)) if i % 3 == 2 else v for i, v in enumerate(s['v'])]
        s['r'] = [[[p[0], p[1], round(p[2]+dz, 2)] for p in r] for r in s['r']]
        s['l'] = [[p[0], p[1], round(p[2]+dz, 3)] for p in s['l']]
        moved.append(f"{s['id']} lifted {dz*100:.0f} cm")

# A label left partly outside its own section (L3, M3 and the other upper roofs were cut back
# for the porch strips) is refitted, at the same angle, inside the section.
for b in d[:-1]:
    for s in b['s']:
        if s.get('k') in ('deck', 'glass'): continue
        ring = s['r'][0]; P = Polygon([(p[0], p[1]) for p in ring]).buffer(0)
        l = s['l']; lab = Polygon([(p[0], p[1]) for p in l])
        if lab.intersection(P).area >= lab.area*.97: continue
        free = P.buffer(-.12)
        if free.is_empty: continue
        if free.geom_type != 'Polygon': free = max(free.geoms, key=lambda g: g.area)
        W = math.dist(l[0][:2], l[1][:2]); H = math.dist(l[0][:2], l[3][:2])
        rx, ry = (l[1][0]-l[0][0])/W, (l[1][1]-l[0][1])/W; ux, uy = (l[3][0]-l[0][0])/H, (l[3][1]-l[0][1])/H
        c0 = polylabel(free, .02); z = plane(ring); done = None
        for k in range(40):
            w, h = W*.95**k, H*.95**k
            for dx, dy in [(0, 0)]+[(math.cos(t/8*math.pi)*r, math.sin(t/8*math.pi)*r) for r in (.15, .3, .5, .8) for t in range(16)]:
                mx, my = c0.x+dx, c0.y+dy
                q = [(mx-rx*w/2-ux*h/2, my-ry*w/2-uy*h/2), (mx+rx*w/2-ux*h/2, my+ry*w/2-uy*h/2),
                     (mx+rx*w/2+ux*h/2, my+ry*w/2+uy*h/2), (mx-rx*w/2+ux*h/2, my-ry*w/2+uy*h/2)]
                if free.contains(Polygon(q)): done = q; break
            if done: break
        if not done: continue
        lift = l[0][2]-z(l[0][0], l[0][1])
        s['l'] = [[round(x, 3), round(y, 3), round(z(x, y)+lift, 3)] for x, y in done]
        moved.append(f"{s['id']} back inside ({w/W:.0%} size)")

# Grown eaves overlap their neighbours a little; that is not a roof over the label. Both
# checks above use the traced outline, so they stay the same as before the outlines grew.
for b in d[:-1]:
    for s in b['s']: s.pop('_r0', None)

# A small section that lies on top of a bigger one (N13 on N14) fights with it for the same
# pixels, so its colour and label flicker. Cut it out of the bigger section's surface.
import shapely
for b in d[:-1]:
    secs = [s for s in b['s'] if s.get('k') != 'deck']
    for s in secs:
        P = Polygon([(p[0], p[1]) for p in s['r'][0]]).buffer(0)
        for o in secs:
            if o is s: continue
            Po = Polygon([(p[0], p[1]) for p in o['r'][0]]).buffer(0)
            if Po.area <= P.area or P.intersection(Po).area < P.area*.8: continue
            c = P.representative_point()
            if abs(plane(o['r'][0])(c.x, c.y)-plane(s['r'][0])(c.x, c.y)) > .4: continue
            # rebuild o's surface (not its outline) without s's footprint
            zo = plane(o['r'][0]); cut = Po.difference(P.buffer(.01))
            parts = cut.geoms if cut.geom_type == 'MultiPolygon' else [cut]
            vs, ts = [], []
            for part in parts:
                for t in shapely.constrained_delaunay_triangles(part).geoms:
                    for x, y in list(t.exterior.coords)[:3]:
                        vs.append((x, y)); ts.append(len(vs)-1)
            o['v'] = [int(round(q)) for x, y in vs for q in (x*100, y*100, zo(x, y)*100)]; o['t'] = ts
            moved.append(f"{s['id']} cut out of {o['id']}")
PATH.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print('moved:', ', '.join(moved) or 'none')
