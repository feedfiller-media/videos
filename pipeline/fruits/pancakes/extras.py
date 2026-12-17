"""Extra real geometry: strawberry calyx (sepals + stem), banana stalk. Rows: pos, nrm, rest, flag."""
import numpy as np, math
from geom import warp, RM

def _tri_rows(P, Rst, flag, quads):
    rows = []
    for a, b, c, d in quads:
        for t in ((a, b, c), (a, c, d)):
            p = P[list(t)]; n = np.cross(p[1] - p[0], p[2] - p[0]); n /= np.linalg.norm(n) + 1e-12
            for k in t: rows.append(np.concatenate([P[k], n, Rst[k], [flag]]))
            for k in t[::-1]: rows.append(np.concatenate([P[k], -n, Rst[k], [flag]]))   # double sided
    return rows

def _surf(dirs):                      # warped surface point for unit sphere directions
    return warp(np.asarray(dirs) * RM)

def strawberry_calyx(n_leaf=8, seed=4):
    rng = np.random.default_rng(seed); rows = []
    ax = np.array([1.0, 0, 0]); e1 = np.array([0, 1.0, 0]); e2 = np.array([0, 0, 1.0])
    for k in range(n_leaf):
        phi = 2 * math.pi * k / n_leaf + rng.uniform(-0.15, 0.15); L = rng.uniform(0.62, 0.85)
        dirr = math.cos(phi) * e1 + math.sin(phi) * e2; S = 9; P = []; R_ = []
        for i in range(S + 1):
            t = i / S; ang = 0.05 + L * t
            u = math.cos(ang) * ax + math.sin(ang) * dirr
            side = np.cross(u, dirr); side /= np.linalg.norm(side)
            base = _surf(u[None])[0]; nrm = base / (np.linalg.norm(base) + 1e-9)
            lift = 0.004 + 0.014 * t ** 2.0                       # tip curls up
            w = 0.026 * math.sin(math.pi * min(1.0, t * 1.08)) ** 0.8 + 0.001
            c = base + nrm * lift
            P += [c - side * w, c + side * w]; R_ += [[t, -1.0, 0.0], [t, 1.0, 0.0]]
        P = np.array(P); R_ = np.array(R_)
        rows += _tri_rows(P, R_, 4.0, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(S)])
    # stem
    top = _surf(ax[None])[0]; seg = 10; h = 0.035; r0 = 0.0055; P = []; R_ = []
    for j in range(2):
        for i in range(seg):
            a = 2 * math.pi * i / seg; off = np.array([0, math.cos(a), math.sin(a)]) * r0 * (1 - 0.25 * j)
            P.append(top + np.array([h * j, 0, 0.012 * j]) + off); R_.append([0, 0, 0])
    P = np.array(P); R_ = np.array(R_)
    rows += _tri_rows(P, R_, 5.0, [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)])
    return np.array(rows, np.float32)

def banana_stalk():
    rows = []; seg = 12
    p0 = _surf(np.array([[0.985, 0, 0]]))[0]; p1 = _surf(np.array([[0.93, 0, 0]]))[0]
    d = p0 - p1; d /= np.linalg.norm(d); s1 = np.cross(d, [0, 1.0, 0]); s1 /= np.linalg.norm(s1); s2 = np.cross(d, s1)
    P = []; R_ = []
    for j, (ln, r) in enumerate(((-0.006, 0.011), (0.03, 0.008), (0.05, 0.0095))):
        for i in range(seg):
            a = 2 * math.pi * i / seg; rr = r * (1 + 0.12 * math.cos(5 * a))
            P.append(p0 + d * ln + (s1 * math.cos(a) + s2 * math.sin(a)) * rr); R_.append([0, 0, 0])
    P = np.array(P); R_ = np.array(R_)
    quads = [(j * seg + i, j * seg + (i + 1) % seg, (j + 1) * seg + (i + 1) % seg, (j + 1) * seg + i) for j in range(2) for i in range(seg)]
    rows += _tri_rows(P, R_, 5.0, quads)
    cap = p0 + d * 0.05; rows += [np.concatenate([cap, d, [0, 0, 0], [5.0]])] * 0
    return np.array(rows, np.float32)

def lychee_stem():
    rows = []; seg = 10
    p0 = _surf(np.array([[1.0, 0, 0]]))[0]; d = np.array([1.0, 0, 0.35]); d /= np.linalg.norm(d)
    s1 = np.cross(d, [0, 1.0, 0]); s1 /= np.linalg.norm(s1); s2 = np.cross(d, s1); P = []; R_ = []
    for j, (ln, r) in enumerate(((-0.004, 0.009), (0.012, 0.0045), (0.028, 0.0035))):
        for i in range(seg):
            a = 2 * math.pi * i / seg; P.append(p0 + d * ln + (s1 * math.cos(a) + s2 * math.sin(a)) * r); R_.append([0, 0, 0])
    P = np.array(P); R_ = np.array(R_)
    rows += _tri_rows(P, R_, 5.0, [(j * seg + i, j * seg + (i + 1) % seg, (j + 1) * seg + (i + 1) % seg, (j + 1) * seg + i) for j in range(2) for i in range(seg)])
    return np.array(rows, np.float32)

def cherry_stem():
    rows = []; seg = 10; P = []; R_ = []
    base = _surf(np.array([[0, 0, 1.0]]))[0]
    pts = [base + np.array([0.0, 0.0, -0.006]), base + np.array([0.002, 0.0, 0.012]), base + np.array([0.006, 0.0, 0.024]),
           base + np.array([0.012, 0.0, 0.034]), base + np.array([0.020, 0.0, 0.040])]
    for j, c in enumerate(pts):
        d = (pts[min(j + 1, len(pts) - 1)] - pts[max(j - 1, 0)]); d /= np.linalg.norm(d)
        s1 = np.cross(d, [0, 1.0, 0]); s1 /= np.linalg.norm(s1); s2 = np.cross(d, s1); r = 0.0042 if j else 0.006
        for i in range(seg):
            a = 2 * math.pi * i / seg; P.append(c + (s1 * math.cos(a) + s2 * math.sin(a)) * r); R_.append([0, 0, 0])
    P = np.array(P); R_ = np.array(R_); n = len(pts)
    rows += _tri_rows(P, R_, 4.6, [(j * seg + i, j * seg + (i + 1) % seg, (j + 1) * seg + (i + 1) % seg, (j + 1) * seg + i) for j in range(n - 1) for i in range(seg)])
    return np.array(rows, np.float32)


def _solid(fn, mark, k=20):
    """closed surface fn(u, v) -> xyz, u 0..1 pole to pole, v 0..1 around, smooth outward normals"""
    P = []; R_ = []; Nn = []; h = 1e-3
    for i in range(k + 1):
        for j in range(k + 1):
            u = min(max(i / k, 2e-3), 1 - 2e-3); v = j / k; p = fn(i / k, v)
            n = np.cross(fn(u + h, v) - fn(u - h, v), fn(u, v + h) - fn(u, v - h)); n /= np.linalg.norm(n) + 1e-12
            P.append(p); R_.append([i / k, v, mark]); Nn.append(n)
    P = np.array(P); R_ = np.array(R_); Nn = np.array(Nn); c = P.mean(0); rows = []
    if ((P - c) * Nn).sum() < 0: Nn = -Nn
    for i in range(k):
        for j in range(k):
            a = i * (k + 1) + j
            for t in ((a, a + 1, a + k + 2), (a, a + k + 2, a + k + 1)):
                for tt in (t, t[::-1]): rows += [np.concatenate([P[q], Nn[q], R_[q], [4.0]]) for q in tt]
    return rows

def topping():
    """butter pat and three strawberries lying on the top pancake"""
    z0 = float(warp(np.array([[0, 0, RM]]))[0, 2]); rows = []
    def berry(x, y, a, s):
        a += math.pi                                     # tips meet in the middle, leaves point outwards
        d = np.array([math.cos(a), math.sin(a), 0.10]); d /= np.linalg.norm(d); e1 = np.cross(d, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(e1, d)
        c = np.array([x, y, z0 + 0.021 * s])
        def f(u, v):
            r = 0.024 * s * max(0.0, math.sin(math.pi * min(1.0, u))) ** 0.75 * (1.25 - 0.62 * u); L = 0.062 * s * (u - 0.4)
            return c + d * L + (e1 * math.cos(2 * math.pi * v) + e2 * math.sin(2 * math.pi * v)) * r
        rr = _solid(f, 1.0); base = c - d * 0.025 * s
        for k in range(7):                               # little green leaves at the thick end
            g = 2 * math.pi * k / 7; o = e1 * math.cos(g) + e2 * math.sin(g); w = np.cross(d, o)
            P = np.array([base - w * 0.004, base + w * 0.004, base + o * 0.013 * s + w * 0.005, base + o * 0.013 * s - w * 0.005,
                          base + o * 0.024 * s + d * 0.004 + w * 0.0005, base + o * 0.024 * s + d * 0.004 - w * 0.0005])
            rr += _tri_rows(P, np.tile([0, 0, 2.0], (6, 1)), 4.0, [(0, 1, 2, 3), (3, 2, 4, 5)])
        return rr
    rows += berry(-0.056, 0.012, 2.9, 1.1) + berry(0.030, 0.052, 1.0, 1.1) + berry(0.058, -0.012, -0.3, 1.1)
    def pat(u, v):
        th = math.pi * u; f = 2 * math.pi * v; q = np.array([math.sin(th) * math.cos(f), math.sin(th) * math.sin(f), math.cos(th)])
        q = np.sign(q) * np.abs(q) ** 0.35; a = 0.2; x, y, z = q * np.array([0.027, 0.027, 0.011])
        return np.array([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a) - 0.030, z + z0 + 0.010])
    rows += _solid(pat, 0.0, 28)
    return np.array(rows, np.float32)
