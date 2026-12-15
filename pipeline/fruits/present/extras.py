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


def gift_bow():
    """golden satin bow on top of the box: four loops, two tails and a knot"""
    rows = []; z0 = float(warp(np.array([[0, 0, RM]]))[0, 2]); e = np.array([0, 0, 1.0])
    def strip(path, half, side):
        P = []; R_ = []; n = len(path) - 1
        for i, c in enumerate(path):
            w = half[i]; P += [c - side * w, c + side * w]; R_ += [[i / n, -1.0, 0.0], [i / n, 1.0, 0.0]]
        rows.extend(_tri_rows(np.array(P), np.array(R_), 4.0, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n)]))
    for a, L, hgt in ((0.35, 0.066, 0.040), (0.35 + math.pi, 0.066, 0.040), (0.35 + math.pi / 2, 0.056, 0.048), (0.35 - math.pi / 2, 0.056, 0.048)):
        d = np.array([math.cos(a), math.sin(a), 0]); s = np.array([-d[1], d[0], 0]); path = []; hw = []
        for i in range(25):
            t = 2 * math.pi * i / 24; u = 0.5 - 0.5 * math.cos(t)
            path.append(d * L * u + e * (z0 + 0.007 + hgt * (0.55 * u + 0.42 * math.sin(t) * u ** 0.5))); hw.append(0.006 + 0.011 * u)
        strip(path, hw, s)
    for a in (-0.45, -0.45 - 1.9):
        d = np.array([math.cos(a), math.sin(a), 0]); s = np.array([-d[1], d[0], 0])
        strip([d * 0.078 * t + e * (z0 + 0.004 + 0.007 * abs(math.sin(5 * t))) for t in np.linspace(0, 1, 14)], [0.006 + 0.007 * t for t in np.linspace(0, 1, 14)], s)
    k = 10; P = []; R_ = []                                # knot
    for i in range(k + 1):
        for j in range(k + 1):
            th = math.pi * i / k; f = 2 * math.pi * j / k
            P.append([0.012 * math.sin(th) * math.cos(f), 0.012 * math.sin(th) * math.sin(f), z0 + 0.014 + 0.010 * math.cos(th)]); R_.append([0.5, 1.0, 0])
    rows.extend(_tri_rows(np.array(P), np.array(R_), 4.0, [(i * (k + 1) + j, i * (k + 1) + j + 1, (i + 1) * (k + 1) + j + 1, (i + 1) * (k + 1) + j) for i in range(k) for j in range(k)]))
    return np.array(rows, np.float32)
