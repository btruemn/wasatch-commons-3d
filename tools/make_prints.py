"""1:200 printable building models (and the 1:600 site plate) from roofs/model.json.

The viewer's building bodies have been hand-edited (porches, decks, N13 well, C10/C11, D10) and are
no longer closed meshes, so this rebuilds each building as a solid:
  1. In the building's own frame (walls along the axes, from frames.json), cast a vertical ray down
     every 5 cm column and count the roof/underside faces it crosses (+1 up-facing, -1 down-facing).
     A point is solid where that count is above zero. Gaps in vertical walls don't matter to this.
  2. Deck railings are added as solid 0.16 m walls (0.8 mm at 1:200) on the deck side of each run, 1.05 m tall.
  3. Marching cubes on the column distance field gives a closed mesh; manifold3d checks and cleans it.
  4. As before: the building letter is engraved mirrored in the base, model centred, units mm.

Usage: python tools/make_prints.py OUTDIR [FRAMES_JSON]
"""
import json, math, sys, pathlib
import numpy as np, trimesh, manifold3d as m3
from manifold3d import Manifold, CrossSection
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union
from shapely import affinity
from shapely.ops import polylabel
from skimage.measure import marching_cubes

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(sys.argv[1]); (OUT / 'stl').mkdir(parents=True, exist_ok=True); (OUT / '3mf').mkdir(exist_ok=True)
FR = json.load(open(sys.argv[2] if len(sys.argv) > 2 else ROOT.parent / 'roof-map' / 'source' / 'frames.json'))
MODEL = json.load(open(ROOT / 'roofs' / 'model.json'))
DXY, DZ = 0.05, 0.04          # metres
RAIL_T, RAIL_H = 0.16, 1.05   # railing wall thickness / height, metres (0.8 mm / 5.3 mm at 1:200)
S200, S600 = 1000 / 200, 1000 / 600


def Rm(k):
    a = math.radians(FR[k]['ang']); return np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
def toloc(k, p): return (np.asarray(p, float) - FR[k]['c']) @ Rm(k).T
def toworld(k, p): return np.asarray(p, float) @ Rm(k) + FR[k]['c']


def columns(V, F, xs, ys, up):
    """per-column face crossings -> list of solid z intervals"""
    nx, ny = len(xs), len(ys); hits = [[] for _ in range(nx * ny)]
    T = V[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    for tri, nn, u in zip(T, n, up):
        if abs(nn[2]) < 1e-9 * max(1e-12, np.linalg.norm(nn)) or abs(nn[2]) < 1e-10: continue
        sgn = 1 if (u or nn[2] > 0) else -1
        x0, y0 = tri[:, :2].min(0); x1, y1 = tri[:, :2].max(0)
        i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1, 'right')
        j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1, 'right')
        if i0 >= i1 or j0 >= j1: continue
        gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing='ij'); gx = gx.ravel(); gy = gy.ravel()
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = tri
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-14: continue
        l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / d
        l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / d
        l3 = 1 - l1 - l2; ok = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not ok.any(): continue
        z = l1 * az + l2 * bz + l3 * cz
        ii = (np.arange(i0, i1)[:, None] * ny + np.arange(j0, j1)[None, :]).ravel()
        for c, zz in zip(ii[ok], z[ok]): hits[c].append((zz, sgn))
    iv = []
    for h in hits:
        h.sort(key=lambda q: -q[0]); w = 0; cur = []; top = None
        for zz, s in h:                   # walk down from the sky
            nw = w + s
            if w <= 0 < nw: top = zz
            elif w > 0 >= nw: cur.append((zz, top))
            w = nw
        if w > 0: cur.append((0.0, top))  # open bottom: solid down to the ground
        cur.sort()                         # close slits thinner than 15 cm (0.75 mm printed): they're
        m = []                             # overlapping hand-made faces, and would print as hidden voids
        for a, bb in cur:
            if m and a - m[-1][1] < 0.15: m[-1] = (m[-1][0], max(m[-1][1], bb))
            else: m.append((a, bb))
        iv.append(m)
    return iv


def add_box_cols(iv, xs, ys, poly, lo, hi):
    ny = len(ys); x0, y0, x1, y1 = poly.bounds
    from shapely import contains_xy
    i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1, 'right'); j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1, 'right')
    gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing='ij')
    m = contains_xy(poly, gx, gy)
    for i, j in zip(*np.nonzero(m)): iv[(i0 + i) * ny + j0 + j].append((lo, hi))


def solid(b, k):
    V = np.array(b['v'], float).reshape(-1, 3) / 100; F = np.array(b['f']).reshape(-1, 3)
    V[:, :2] = toloc(k, V[:, :2])
    # two-sided sheets (the same triangle both ways round, e.g. D10, C11) would cancel out: keep the upward copy
    key = {}
    for i, t in enumerate(F): key.setdefault(tuple(sorted(map(tuple, np.round(V[t], 3)))), []).append(i)
    nz = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2]; drop = set()
    for ids in key.values():
        if len(ids) > 1 and (nz[ids] > 0).any() and (nz[ids] < 0).any(): drop.update(i for i in ids if nz[i] < 0)
    kept = [i for i in range(len(F)) if i not in drop]; F = F[kept]
    # roof, deck, glass and frame faces are tops whichever way round they were written (the N13 well
    # floor and some hand-added roof pieces are wound downward); trim and walls keep their own winding
    up = np.isin(np.array(b['c'])[kept], (0, 3, 4, 5))
    rails = []
    for s in b['s']:
        for x0, y0, x1, y1 in s.get('rails', []):
            dp = Polygon(toloc(k, np.array(s['r'][0])[:, :2])).buffer(0.01)
            ln = LineString(toloc(k, [(x0, y0), (x1, y1)]))
            st = ln.buffer(RAIL_T, cap_style=2, join_style=2).intersection(dp)
            if st.area < 1e-4: st = ln.buffer(RAIL_T / 2, cap_style=2)
            rails.append((st, s['z'] - 0.3, s['z'] + RAIL_H))
    lo = V[:, :2].min(0) - 0.25; hi = V[:, :2].max(0) + 0.25
    xs = np.arange(lo[0], hi[0], DXY) + 0.01237; ys = np.arange(lo[1], hi[1], DXY) + 0.00731
    iv = columns(V, F, xs, ys, up)
    for st, z0, z1 in rails: add_box_cols(iv, xs, ys, st, z0, z1)
    # Every roof section must have solid under it, up to its own height. Where the body has no top
    # at all under a section (C10's wing beside the greenhouse has walls but its roof is only in the
    # section layer), fill from the ground up to the section. Partial gaps are reported, not filled.
    from shapely import contains_xy
    gx, gy = np.meshgrid(xs, ys, indexing='ij'); miss = []; filled = []
    for sct in b['s']:
        r = np.array(sct['r'][0]); rl = toloc(k, r[:, :2]); poly = Polygon(rl).buffer(0)
        pl = np.linalg.lstsq(np.c_[rl, np.ones(len(rl))], r[:, 2], rcond=None)[0]
        zat = lambda i, j: pl @ [xs[i], ys[j], 1] - 0.035
        n = 0
        for i, j in zip(*np.nonzero(contains_xy(poly, gx, gy))):
            c = iv[i * len(ys) + j]
            if not c: c.append((0.0, zat(i, j))); n += 1
        if n: filled.append((sct['id'], round(n * DXY * DXY, 2)))
        ins = np.nonzero(contains_xy(poly.buffer(-0.12), gx, gy))
        if not len(ins[0]): continue
        bad = sum(max([hh for _, hh in iv[i * len(ys) + j]], default=0) < zat(i, j) - 0.3 for i, j in zip(*ins))
        if bad / len(ins[0]) > 0.02: miss.append((sct['id'], f'{100 * bad / len(ins[0]):.0f}% lower than the section'))
    zt = max(V[:, 2].max(), max([r[2] for r in rails], default=0)) + 0.2
    zs = np.arange(-2 * DZ, zt, DZ) + 0.0013
    K = max(1, max(len(c) for c in iv)); L = np.full((len(iv), K), np.nan); H = np.full((len(iv), K), np.nan)
    for c, q in enumerate(iv):
        for e, (a, bb) in enumerate(q): L[c, e] = a; H[c, e] = bb
    f = np.full((len(iv), len(zs)), -2 * DZ, np.float32)
    for e in range(K):
        a = L[:, e:e + 1]; bb = H[:, e:e + 1]; ok = ~np.isnan(a[:, 0])
        g = np.minimum(zs[None, :] - a[ok], bb[ok] - zs[None, :])
        f[ok] = np.maximum(f[ok], g)
    f = np.clip(f, -2 * DZ, 2 * DZ).reshape(len(xs), len(ys), len(zs))
    # Clean up for printing. Unit walls that meet a few cm out of line, roofs that stop a step apart and
    # hand-made trim leave slots, notches and fins 5-30 cm across, which print as cracks and ridges
    # under 1.5 mm. Layer by layer: fill notches up to 30 cm wide, then take off fins up to 10 cm thick.
    # Then in 3D: close gaps up to 20 cm (under overhangs too) and drop anything thinner than 10 cm.
    # Then the top surface: fill trenches narrower than 25 cm, shave ridges narrower than 15 cm.
    # Railings are thinner than that on purpose, so they are put back as they were.
    from scipy import ndimage
    S = f > 0; box = lambda a, b, c: np.ones((a, b, c), bool)
    C = ndimage.binary_opening(ndimage.binary_closing(S, box(7, 7, 1), border_value=0), box(3, 3, 1), border_value=0)
    C = ndimage.binary_opening(ndimage.binary_closing(C, box(5, 5, 5), border_value=0), box(3, 3, 3), border_value=0)
    nz = C.shape[2]; idx = np.arange(nz)[None, None, :]
    top = np.where(C.any(2), nz - 1 - np.argmax(C[:, :, ::-1], 2), -1)
    t2 = ndimage.grey_opening(ndimage.grey_closing(top, size=(5, 5)), size=(3, 3))
    C = np.where(idx <= t2[:, :, None], C | (idx > top[:, :, None]), False)
    keep = np.zeros_like(S)
    for st, z0, z1 in rails:
        keep |= contains_xy(st.buffer(DXY), gx, gy)[:, :, None] & ((zs >= z0 - DZ) & (zs <= z1 + DZ))[None, None, :]
    C = np.where(keep, S, C)
    f = np.where(C & ~S, DZ / 2, np.where(S & ~C, -DZ / 2, f)).astype(np.float32)
    near = ndimage.binary_dilation(C != S, box(3, 3, 3)); f = np.where(near, ndimage.uniform_filter(f, 3), f).astype(np.float32)   # no steps where it changed
    f[0] = f[-1] = f[:, 0] = f[:, -1] = -2 * DZ; f[:, :, 0] = -2 * DZ; f[:, :, -1] = -2 * DZ
    vv, ff, _, _ = marching_cubes(f, 0.0, spacing=(DXY, DXY, DZ), allow_degenerate=False)
    vv += [xs[0], ys[0], zs[0]]
    mesh = m3.Mesh(vert_properties=np.ascontiguousarray(vv, np.float32), tri_verts=np.ascontiguousarray(ff[:, ::-1], np.uint32))
    M = Manifold(mesh)
    if M.volume() < 0: M = Manifold(m3.Mesh(vert_properties=mesh.vert_properties, tri_verts=np.ascontiguousarray(ff, np.uint32)))
    M = M.trim_by_plane((0, 0, 1), 0)
    return M, miss, filled


def tm(M):
    m = M.to_mesh(); return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)


def letter(ch, size):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family='DejaVu Sans', weight='bold')
    ps = [np.array(p) for p in TextPath((0, 0), ch, size=size, prop=fp).to_polygons() if len(p) > 3]
    g = Polygon()
    for p in sorted(ps, key=lambda p: -Polygon(p).area): g = g.symmetric_difference(Polygon(p))
    b = g.bounds; g = affinity.translate(g, -(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2); return affinity.scale(g, -1, 1, origin=(0, 0))


def prism(poly, z0, z1):
    from shapely.geometry.polygon import orient
    out = []
    for q in (poly.geoms if hasattr(poly, 'geoms') else [poly]):
        q = orient(q, 1.0); cs = CrossSection([np.array(q.exterior.coords)[:-1]] + [np.array(i.coords)[:-1] for i in q.interiors])
        out.append(Manifold.extrude(cs, z1 - z0).translate((0, 0, z0)))
    return Manifold.batch_boolean(out, m3.OpType.Add)


def check(t):
    q = t.copy(); q.merge_vertices()
    return dict(watertight=q.is_watertight, winding=q.is_winding_consistent, bodies=q.body_count,
                mm=np.round(q.extents, 1).tolist(), cm3=round(q.volume / 1000, 1))


site = []; report = {}
for b in MODEL[:-1]:
    k = b['k']; M, miss, filled = solid(b, k)
    bridged = []; parts = M.decompose(); small = [p for p in parts if p.volume() < 3 / S200 ** 3]
    big = [p for p in parts if p.volume() >= 3 / S200 ** 3]
    floating = [round(p.bounding_box()[2], 2) for p in big if p.bounding_box()[2] > 0.01]
    if len(big) > 1:   # a deck or wing standing a few cm off the wall (B's Deck U1): bridge gaps up to 10 cm
        big.sort(key=lambda p: -p.volume()); hull = Manifold.batch_hull(big); main = tm(big[0])
        for n, p in enumerate(big[1:], 1):
            if -trimesh.proximity.ProximityQuery(main).signed_distance(tm(p).vertices).max() > 0.1: continue
            sh = [p.translate((0.05 * dx, 0.05 * dy, 0)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
            big[n] = Manifold.batch_boolean(sh, m3.OpType.Add) ^ hull
            bridged.append(round(p.volume(), 2))
    M = Manifold.batch_boolean(big, m3.OpType.Add) if len(big) > 1 else big[0]
    t0 = tm(M); t0.merge_vertices(); sh = t0.split(only_watertight=False)
    if len(sh) > 1 and all(q.volume <= 0 for q in sorted(sh, key=lambda q: -q.volume)[1:]):   # sealed slivers inside: fill
        t0 = max(sh, key=lambda q: q.volume)
        M = Manifold(m3.Mesh(vert_properties=np.ascontiguousarray(t0.vertices, np.float32), tri_verts=np.ascontiguousarray(t0.faces, np.uint32)))
    site.append(M.transform(np.array([[*Rm(k)[:, 0], 0, FR[k]['c'][0]], [*Rm(k)[:, 1], 0, FR[k]['c'][1]], [0, 0, 1, 0]])))
    m = M.scale((S200,) * 3)
    base = m.slice(0.05).to_polygons(); P = unary_union([Polygon(p) for p in base if Polygon(p).area > 1])
    P = max(P.geoms, key=lambda g: g.area) if hasattr(P, "geoms") else P; x, y = polylabel(P, tolerance=0.05).coords[0]
    m = m - prism(letter(k, 18), -1, 0.4).translate((x, y, 0))
    raw = m
    for tol in (0.03, 0.02, 0.01, 0.0):
        m = raw.simplify(tol) if tol else raw; t = tm(m); t.merge_vertices()
        sp = sorted(t.split(only_watertight=False), key=lambda q: -q.volume)
        cav = [round(q.volume, 3) for q in sp[1:] if q.volume <= 0]   # sealed slivers inside the solid: fill them
        if len(sp) > 1 and all(q.volume <= 0 for q in sp[1:]): t = sp[0]
        c = check(t)
        if c['watertight'] and c['bodies'] == 1: break
    bb = t.bounds; t.apply_translation([-(bb[0][0] + bb[1][0]) / 2, -(bb[0][1] + bb[1][1]) / 2, 0])
    t.metadata['name'] = f'Building {k}'
    sc = trimesh.Scene(); sc.units = 'mm'; sc.add_geometry(t, node_name=f'Building_{k}', geom_name=f'Building_{k}')
    sc.export(OUT / '3mf' / f'Building_{k}_1-200.3mf'); t.export(OUT / 'stl' / f'Building_{k}_1-200.stl')
    c = check(t); c.update(bridged_m3=bridged, dropped_specks_mm3=[round(p.volume() * S200 ** 3, 2) for p in small], filled_cavities_mm3=cav, sections_low=miss, filled_m2=filled, tris=len(t.faces), floating_zmin_m=floating, simplify_tol=tol)
    report[k] = c; print(k, c, flush=True)

U = Manifold.batch_boolean(site, m3.OpType.Add).scale((S600,) * 3)
bx = U.bounding_box(); mg = 4
plate = Manifold.cube((bx[3] - bx[0] + 2 * mg, bx[4] - bx[1] + 2 * mg, 2.2)).translate((bx[0] - mg, bx[1] - mg, -2))
for tol in (0.03, 0.02, 0.01, 0.005, 0.0):
    t = tm((U + plate).simplify(tol) if tol else U + plate); t.merge_vertices()
    sp = sorted(t.split(only_watertight=False), key=lambda q: -abs(q.volume)); t = sp[0]
    if check(t)['watertight']: break
print('site: simplify', tol, 'dropped zero-volume slivers', [round(q.volume, 3) for q in sp[1:]])
bb = t.bounds
t.apply_translation([-(bb[0][0] + bb[1][0]) / 2, -(bb[0][1] + bb[1][1]) / 2, -bb[0][2]])
t.export(OUT / 'stl' / 'Site_all_buildings_1-600.stl')
sc = trimesh.Scene(); sc.units = 'mm'; sc.add_geometry(t, geom_name='Site', node_name='Site'); sc.export(OUT / '3mf' / 'Site_all_buildings_1-600.3mf')
report['Site'] = check(t); print('Site', report['Site'])
json.dump(report, open(OUT / 'check.json', 'w'), indent=1)
