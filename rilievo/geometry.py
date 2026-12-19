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


def _snap_axis(vals, snap):
    """Raggruppa coordinate entro 'snap' (gruppo di ampiezza massima snap) -> dict valore->centro."""
    vals = sorted(set(vals))
    mp, grp = {}, []
    for v in vals + [None]:
        if v is not None and grp and v - grp[0] < snap:
            grp.append(v)
            continue
        if grp:
            c = round(float(np.mean(grp)), 3)
            for g in grp:
                mp[g] = c
        grp = [v]
    return mp


def wall_rectangles(geoms, snap=0.03, min_side=0.03):
    """Rettangoli 'puliti' per muri IFC/BIM a partire da piu' geometrie (es. misurati, presunti).

    Le coordinate dei bordi entro 'snap' vengono allineate (spariscono i gradini di pochi cm delle
    facce rilevate), una cella appartiene a un muro se e' coperta per almeno meta', i rettangoli
    sono scelti dal piu' lungo, e le geometrie precedenti hanno la precedenza sulle celle condivise.
    Restituisce una lista di liste di rettangoli (x0, y0, x1, y1), una per geometria."""
    import shapely
    polys = [[g for g in iter_polys(geom) if g.area > 0.004] for geom in geoms]
    allp = [g for ps in polys for g in ps]
    if not allp:
        return [[] for _ in geoms]
    cx, cy = [], []
    for g in allp:
        for ring in [g.exterior] + list(g.interiors):
            for x, y in ring.coords:
                cx.append(round(x, 4))
                cy.append(round(y, 4))
    mx, my = _snap_axis(cx, snap), _snap_axis(cy, snap)
    xs = np.array(sorted(set(mx.values())))
    ys = np.array(sorted(set(my.values())))
    if len(xs) < 2 or len(ys) < 2:
        return [[] for _ in geoms]
    nx, ny = len(xs) - 1, len(ys) - 1
    X0, Y0 = np.meshgrid(xs[:-1], ys[:-1])
    X1, Y1 = np.meshgrid(xs[1:], ys[1:])
    cells = shapely.box(X0, Y0, X1, Y1)
    carea = (X1 - X0) * (Y1 - Y0)
    taken = np.zeros((ny, nx), bool)
    result = []
    for ps in polys:
        own = np.zeros((ny, nx), bool)
        for g in ps:
            x0, y0, x1, y1 = g.bounds
            i0, i1 = max(0, np.searchsorted(xs, x0 - snap) - 1), min(nx, np.searchsorted(xs, x1 + snap) + 1)
            j0, j1 = max(0, np.searchsorted(ys, y0 - snap) - 1), min(ny, np.searchsorted(ys, y1 + snap) + 1)
            if i1 <= i0 or j1 <= j0:
                continue
            sub = cells[j0:j1, i0:i1]
            a = shapely.area(shapely.intersection(sub, g))
            own[j0:j1, i0:i1] |= a >= 0.5 * carea[j0:j1, i0:i1]
        own &= ~taken
        taken |= own
        result.append(_greedy_rects(own, xs, ys, min_side))
    return result


def _greedy_rects(cell, xs, ys, min_side):
    ny, nx = cell.shape
    used = np.zeros_like(cell)
    out = []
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
                w, h = xs[i2 + 1] - xs[i], ys[j2 + 1] - ys[j]
                # preferisce il pezzo piu' lungo; a parita', il piu' spesso
                key = (round(max(w, h), 3), min(w, h))
                if best is None or key > best[0]:
                    best = (key, i, j, i2, j2)
        _, i, j, i2, j2 = best
        used[j:j2 + 1, i:i2 + 1] = True
        r = (float(xs[i]), float(ys[j]), float(xs[i2 + 1]), float(ys[j2 + 1]))
        if min(r[2] - r[0], r[3] - r[1]) >= min_side:
            out.append(r)
    return out


def merge_wall_strips(rects, max_thick=0.80, thin=0.06, gap=0.03):
    """Fonde strisce di muro parallele e adiacenti (facce rilevate a gradini) in muri unici.

    rects: lista di (x0, y0, x1, y1, tag). Due rettangoli con lo stesso orientamento che si toccano
    sul lato lungo e si sovrappongono per >= 60% del piu' corto diventano uno solo (riquadro comune)
    se hanno lunghezze simili; una striscia sottile (< thin) accostata a un muro piu' lungo viene
    assorbita da questo. Errore tipico: pochi centimetri (modello BIM, non i DXF)."""
    R = [list(r) for r in rects]

    def axes(r):
        x0, y0, x1, y1 = r[:4]
        if x1 - x0 >= y1 - y0:
            return 0, x0, x1, y0, y1    # orizzontale: lunghezza su x, spessore su y
        return 1, y0, y1, x0, x1

    changed = True
    while changed:
        changed = False
        for a in range(len(R)):
            if R[a] is None:
                continue
            oa, la0, la1, ta0, ta1 = axes(R[a])
            for b in range(len(R)):
                if a == b or R[b] is None:
                    continue
                ob, lb0, lb1, tb0, tb1 = axes(R[b])
                if oa != ob:
                    continue
                touch = abs(ta1 - tb0) <= gap or abs(tb1 - ta0) <= gap
                if not touch:
                    continue
                LA, LB = la1 - la0, lb1 - lb0
                ov = min(la1, lb1) - max(la0, lb0)
                if ov < 0.6 * min(LA, LB):
                    continue
                t0, t1 = min(ta0, tb0), max(ta1, tb1)
                if t1 - t0 > max_thick:
                    continue
                similar = abs(LA - LB) <= max(0.15, 0.25 * max(LA, LB))
                if similar:
                    l0, l1 = min(la0, lb0), max(la1, lb1)
                elif (tb1 - tb0) < thin and LB < LA:
                    l0, l1 = la0, la1           # b sottile e piu' corto: assorbito da a
                    if ov < 0.6 * LA:
                        t0, t1 = ta0, ta1       # copre poco di a: la striscia si elimina
                else:
                    continue
                tag = R[a][4] if R[a][4] == R[b][4] else max(R[a][4], R[b][4])
                R[a] = ([l0, t0, l1, t1] if oa == 0 else [t0, l0, t1, l1]) + [tag]
                R[b] = None
                oa, la0, la1, ta0, ta1 = axes(R[a])
                changed = True
    return [tuple(r) for r in R if r is not None]
