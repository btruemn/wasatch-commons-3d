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
ring = [pt(a0, d0), pt(a0, d1), pt(a1, d1), pt(a1, d0)]
s['r'] = [ring + [ring[0]]]
s['v'] = [round(c*100) for p in ring for c in p]
s['t'] = [0, 1, 2, 0, 2, 3]
s['a'] = round((a1-a0)*(d1-d0)*math.hypot(1, K) * 10.7639)
am, dm, w, h = (a0+a1)/2, (d0+d1)/2, 1.2, 0.62
s['l'] = [pt(am+w/2, dm+h/2, .03), pt(am-w/2, dm+h/2, .03), pt(am-w/2, dm-h/2, .03), pt(am+w/2, dm-h/2, .03)]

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
P.write_text('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in d) + '\n]\n')
print('N13', s['a'], 'sqft; removed faces', drop)
