"""Stop the angled corners of F11, E5 and E11 flush at the wall corner above them, as in
Ben's photos IMG_0452 (F11) and IMG_0438 (E5, E11). They ran 19 cm past the wall.
Run once, after renumber.py: python3 tools/flush_corners.py
"""
import json, re, hashlib, math, pathlib, numpy as np, shapely
from shapely.geometry import Polygon

ROOT = pathlib.Path(__file__).parent.parent; MODEL = ROOT/'roofs/model.json'; PAGE = ROOT/'roofs/index.html'; D = json.loads(MODEL.read_text())
FIX = {'F11': (((-35.31, -10.76), (-34.98, -10.76)), -10.57), 'E5': (((-28.14, 19.35), (-27.81, 19.35)), 19.54), 'E11': (((-30.56, 11.0), (-30.23, 11.01)), 11.19)}   # corner points, and the wall's line


def tris(e, t): p = np.array(e, float).reshape(-1, 3)[:, :2]/1000; return shapely.unary_union([Polygon(p[t[i:i+3]]).buffer(1e-4) for i in range(0, len(t), 3)])
def ring(P): return P.difference(P.buffer(-.1, join_style=2), grid_size=1e-4)


for b in D[:-1]:
    for s in b['s']:
        if s['id'] not in FIX: continue
        old, y = FIX[s['id']]; hit = lambda p: any(abs(p[0]-q[0]) < .006 and abs(p[1]-q[1]) < .006 for q in old); n = [0, 0, 0]
        P0 = Polygon([p[:2] for p in s['r'][0]]); hidden = ring(P0).difference(tris(s['e'], s['et']).buffer(.004)).buffer(-.004).buffer(.008); lift = 0
        for i in range(0, len(b['v']), 3):
            if hit((b['v'][i]/100, b['v'][i+1]/100)): b['v'][i+1] = round(y*100); n[0] += 1
        for i in range(0, len(s['v']), 3):
            if hit((s['v'][i]/100, s['v'][i+1]/100)): s['v'][i+1] = round(y*100); n[1] += 1
        for p in s['r'][0]:
            if hit(p): p[1] = y; n[2] += 1
        assert n[0] and n[1] >= 2 and n[2] >= 2, (s['id'], n)
        R = np.array(s['r'][0]); k = np.linalg.lstsq(np.c_[R[:, :2], np.ones(len(R))], R[:, 2], rcond=None)[0]; E = np.array(s['e'], float).reshape(-1, 3)/1000; lift = float(np.median(E[:, 2]-E[:, :2]@k[:2]-k[2]))
        P1 = Polygon(R[:, :2]); g = ring(P1).difference(hidden, grid_size=1e-4); vs, ts = {}, []
        for q in getattr(g, 'geoms', [g]):
            if q.geom_type != 'Polygon' or q.area < .002: continue
            for t in shapely.constrained_delaunay_triangles(q).geoms:
                for p in list(shapely.geometry.polygon.orient(t, 1).exterior.coords)[:3]: ts.append(vs.setdefault(tuple(int(round(c*1000)) for c in (*p[:2], p[0]*k[0]+p[1]*k[1]+k[2]+lift)), len(vs)))
        s['e'] = [c for p in vs for c in p]; s['et'] = ts
        f = lambda P: P.area*math.sqrt(1+k[0]**2+k[1]**2)*10.7639
        print(s['id'], 'moved', n, 'size', s['a'], 'measured %.1f -> %.1f' % (f(P0), f(P1)), 'hidden %.3f' % hidden.area, 'lift %.3f' % lift, 'valid', P1.is_valid); s['a'] += round((round(f(P1)/5)-round(f(P0)/5))*5)
D[-1].pop('v'); ver = hashlib.sha1(json.dumps(D, separators=(',', ':')).encode()).hexdigest()[:8]; D[-1]['v'] = ver
MODEL.write_text('[\n'+',\n'.join(json.dumps(b, separators=(',', ':'), ensure_ascii=False) for b in D)+'\n]\n')
h, c = re.subn(r"VER='\w+',DATA='model\.json\?v=\w+'", f"VER='{ver}',DATA='model.json?v={ver}'", PAGE.read_text()); assert c == 1; PAGE.write_text(h); print('version', ver)
