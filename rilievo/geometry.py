"""Utilità geometriche: griglie raster, poligoni ortogonali, decomposizione in rettangoli."""
import numpy as np
from scipy import ndimage as nd
from skimage import measure
from skimage.draw import polygon as draw_polygon
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
from shapely.prepared import prep


class Grid:
    def __init__(self, x0, y0, x1, y1, res):
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.W = int(np.ceil((x1 - x0) / res)) + 1
        self.H = int(np.ceil((y1 - y0) / res)) + 1

    def ij(self, xy):
        i = ((xy[:, 0] - self.x0) / self.res).astype(np.int64)
        j = ((xy[:, 1] - self.y0) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.W) & (j >= 0) & (j < self.H)
        return i, j, ok

    def count(self, xy):
        i, j, ok = self.ij(xy)
        g = np.zeros((self.H, self.W), np.int32)
        np.add.at(g, (j[ok], i[ok]), 1)
        return g

    def reduce(self, xy, v, fn, init):
        i, j, ok = self.ij(xy)
        g = np.full((self.H, self.W), init, np.float64)
        fn.at(g, (j[ok], i[ok]), v[ok])
        return g

    def raster(self, geom):
        m = np.zeros((self.H, self.W), bool)
        for g in iter_polys(geom):
            x, y = g.exterior.xy
            rr, cc = draw_polygon((np.array(y) - self.y0) / self.res - 0.5, (np.array(x) - self.x0) / self.res - 0.5, (self.H, self.W))
            m[rr, cc] = True
            for h in g.interiors:
                x, y = h.xy
                rr, cc = draw_polygon((np.array(y) - self.y0) / self.res - 0.5, (np.array(x) - self.x0) / self.res - 0.5, (self.H, self.W))
                m[rr, cc] = False
        return m

    def polygons(self, mask, min_area=0.3, tol=0.04):
        out = []
        lab, n = nd.label(mask)
        for k in range(1, n + 1):
            mk = lab == k
            if mk.sum() * self.res ** 2 < min_area:
                continue
            cs = measure.find_contours(np.pad(mk, 1).astype(float), 0.5)
            c = max(cs, key=len) - 1
            P = Polygon(np.c_[self.x0 + (c[:, 1] + 0.5) * self.res, self.y0 + (c[:, 0] + 0.5) * self.res]).buffer(0)
            if P.geom_type != "Polygon":
                P = max(P.geoms, key=lambda g: g.area)
            out.append((P.simplify(tol), mk))
        return out

    def contours(self, mask, min_len=6, tol=0.01):
        from shapely.geometry import LineString
        res = []
        for cnt in measure.find_contours(np.pad(mask, 1).astype(float), 0.5):
            if len(cnt) < min_len:
                continue
            ls = LineString(np.c_[self.x0 + (cnt[:, 1] - 0.5) * self.res, self.y0 + (cnt[:, 0] - 0.5) * self.res]).simplify(tol)
            res.append(list(ls.coords))
        return res


def iter_polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if hasattr(g, "geoms"):
        return [x for x in g.geoms if x.geom_type == "Polygon" and not x.is_empty]
    return []


def largest(g):
    ps = iter_polys(g)
    return max(ps, key=lambda x: x.area) if ps else Polygon()


def orthogonalize(poly, tol=0.04, minlen=0.10):
    """Rende ortogonale (lati paralleli agli assi) un poligono quasi ortogonale."""
    pts = np.array(poly.exterior.coords)[:-1]
    E = []
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        d = b - a
        L = float(np.hypot(*d))
        if L < 1e-9:
            continue
        o = "H" if abs(d[0]) >= abs(d[1]) else "V"
        c = (a[1] + b[1]) / 2 if o == "H" else (a[0] + b[0]) / 2
        E.append(dict(o=o, c=c, L=L, a=a.copy(), b=b.copy()))

    def merge(E):
        ch = True
        while ch and len(E) > 3:
            ch = False
            for k in range(len(E)):
                e = E[k]
                f = E[(k + 1) % len(E)]
                if e["o"] == f["o"] and abs(e["c"] - f["c"]) < tol:
                    L = e["L"] + f["L"]
                    e["c"] = (e["c"] * e["L"] + f["c"] * f["L"]) / L
                    e["L"] = L
                    e["b"] = f["b"]
                    E.pop((k + 1) % len(E))
                    ch = True
                    break
        return E

    E = merge(E)
    guard = 0
    while len(E) > 4 and guard < 500:
        guard += 1
        k = min(range(len(E)), key=lambda k: E[k]["L"])
        if E[k]["L"] >= minlen:
            break
        prev = E[k - 1]
        nxt = E[(k + 1) % len(E)]
        if prev["o"] == nxt["o"]:
            E.pop(k)
            E = merge(E)
        else:
            E[k]["L"] = minlen
    if len(E) < 3:
        return poly
    F = []
    for k, e in enumerate(E):
        F.append(e)
        f = E[(k + 1) % len(E)]
        if f["o"] == e["o"]:
            o = "V" if e["o"] == "H" else "H"
            jp = (e["b"] + f["a"]) / 2
            F.append(dict(o=o, c=jp[0] if o == "V" else jp[1], L=0))
    V = []
    for k, e in enumerate(F):
        f = F[(k + 1) % len(F)]
        V.append((f["c"], e["c"]) if e["o"] == "H" else (e["c"], f["c"]))
    try:
        P = Polygon(V).buffer(0)
    except Exception:
        return poly
    P = largest(P)
    if P.is_empty or P.area < 0.5 * poly.area:
        return poly
    return P.simplify(0.001)


def cluster_values(vals, tol=0.035):
    vals = np.array(sorted(vals))
    if len(vals) == 0:
        return {}
    groups = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] < tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    mp = {}
    for g in groups:
        m = float(np.mean(g))
        for v in g:
            mp[v] = m
    return mp


def snap_polygons(polys, tol=0.035):
    """Allinea le coordinate dei lati di più poligoni (facce dei muri condivise)."""
    xs = [c[0] for P in polys for c in P.exterior.coords]
    ys = [c[1] for P in polys for c in P.exterior.coords]
    mx, my = cluster_values(xs, tol), cluster_values(ys, tol)
    out = []
    for P in polys:
        Q = largest(Polygon([(mx[a], my[b]) for a, b in P.exterior.coords]).buffer(0))
        out.append(orthogonalize(Q, tol=0.01, minlen=0.12) if not Q.is_empty else P)
    return out


def rectangles(geom, min_area=0.002):
    """Decompone poligoni ortogonali in rettangoli (per muri IFC)."""
    out = []
    for g in iter_polys(geom):
        if g.area < 0.005:
            continue
        g = g.simplify(0.002)
        coords = list(g.exterior.coords) + [c for h in g.interiors for c in h.coords]
        xs = sorted(set(round(c[0], 3) for c in coords))
        ys = sorted(set(round(c[1], 3) for c in coords))
        nx, ny = len(xs) - 1, len(ys) - 1
        if nx < 1 or ny < 1:
            continue
        pg = prep(g.buffer(1e-4))
        cell = np.zeros((ny, nx), bool)
        for j in range(ny):
            for i in range(nx):
                cell[j, i] = pg.contains(Point((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2))
        used = np.zeros_like(cell)
        while True:
            free = cell & ~used
            if not free.any():
                break
            best = None
            for j, i in zip(*np.nonzero(free)):
                for order in (0, 1):
                    i2, j2 = i, j
                    if order == 0:
                        while i2 + 1 < nx and free[j, i2 + 1]:
                            i2 += 1
                        while j2 + 1 < ny and free[j2 + 1, i:i2 + 1].all():
                            j2 += 1
                    else:
                        while j2 + 1 < ny and free[j2 + 1, i]:
                            j2 += 1
                        while i2 + 1 < nx and free[j:j2 + 1, i2 + 1].all():
                            i2 += 1
                    L = max(xs[i2 + 1] - xs[i], ys[j2 + 1] - ys[j])
                    if best is None or L > best[0]:
                        best = (L, i, j, i2, j2)
            L, i, j, i2, j2 = best
            used[j:j2 + 1, i:i2 + 1] = True
            r = (xs[i], ys[j], xs[i2 + 1], ys[j2 + 1])
            if (r[2] - r[0]) * (r[3] - r[1]) > min_area:
                out.append(r)
    return out
