"""Estrazione di vani, muri e aperture di un piano dalla nuvola (già orientata)."""
import numpy as np
from scipy import ndimage as nd
from skimage.segmentation import watershed
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union

from .geometry import Grid, orthogonalize, snap_polygons, iter_polys, largest

R = 0.02  # risoluzione raster di lavoro (m)


def _clean(g, min_area=0.02):
    return unary_union([x for x in iter_polys(g) if x.area > min_area])


def extract_storey(p, level, top, prm, log=print, top_ceil=None):
    zf = level["floor"]
    zc_nom = level["ceiling"]
    m = (p[:, 2] > zf - 0.3) & (p[:, 2] < top)
    P = p[m]
    if len(P) < 1000:
        raise ValueError("Troppo pochi punti nel piano.")
    lo = P[:, :2].min(0) - 0.5
    hi = P[:, :2].max(0) + 0.5
    G = Grid(lo[0], lo[1], hi[0], hi[1], R)
    z = P[:, 2]

    # --- 1. soffitti: celle con superficie orizzontale alta ---
    # fascia dei soffitti: da (soffitto nominale - tolleranza) in su; esclude la sommità degli arredi alti
    fb0 = (z > zf - 0.08) & (z < zf + 0.06)
    floor0 = nd.binary_dilation(G.count(P[fb0][:, :2]) >= 1, iterations=2)
    # densità della nuvola: con nuvole sfoltite (circa 1 punto ogni 2 cm) i soffitti si cercano su celle
    # più grandi, altrimenti nessuna cella da 2 cm ha abbastanza punti per dirsi "orizzontale"
    cf = G.count(P[fb0][:, :2])
    dens = float(np.mean(cf[cf > 0])) if (cf > 0).any() else 4.0
    f = 1 if dens >= 2.5 else int(np.clip(np.ceil(np.sqrt(8.0 / max(dens, 0.1))), 2, 4))
    if f > 1:
        log(f"  nuvola rada ({dens:.1f} punti ogni {R * 100:.0f} cm): soffitti cercati su celle da {f * R * 100:.0f} cm")

    # pavimento più basso per cella (fino a 1.2 m sopra il piano): i vani rialzati rispetto alla quota
    # del piano (es. volume su una terrazza) hanno il loro pavimento
    lb = (z > zf - 0.1) & (z < zf + 1.2)
    zlow = G.reduce(P[lb][:, :2], P[lb][:, 2], np.minimum, np.inf)

    # punti per i soffitti: fino a poco sopra il piano superiore (soffitti di parti più alte, es.
    # autorimessa con pavimento in rampa e solaio a quote diverse)
    tc = top if top_ceil is None else max(top, top_ceil)
    Pc = p[(p[:, 2] > zf + 1.4) & (p[:, 2] < tc)]
    Pc = Pc[(Pc[:, 0] > lo[0]) & (Pc[:, 0] < hi[0]) & (Pc[:, 1] > lo[1]) & (Pc[:, 1] < hi[1])]

    def find_rooms(band_lo, ext=False):
        Q = Pc[Pc[:, 2] > band_lo]
        if not ext:
            Q = Q[Q[:, 2] < top]
        qi, qj, qok = G.ij(Q[:, :2])
        Q, qi, qj = Q[qok], qi[qok] // f, qj[qok] // f
        Hc, Wc = -(-G.H // f), -(-G.W // f)
        flat = qj * Wc + qi
        below = Q[:, 2] < top
        zm = np.full(Hc * Wc, -np.inf)
        np.maximum.at(zm, flat[below], Q[below, 2])
        cnt = np.bincount(flat[below], minlength=Hc * Wc)
        # cella "soffitto" se la maggior parte dei punti sta entro 4 cm dal punto più alto
        # (le pareti hanno punti distribuiti in altezza, i soffitti no)
        ctop = np.bincount(flat[below & (Q[:, 2] > zm[flat] - 0.04)], minlength=Hc * Wc)
        hmax = (ctop >= 2) & (ctop >= 0.6 * cnt)
        # oppure: superficie orizzontale più bassa (intradosso), anche se sopra c'è il pavimento del piano
        # superiore visto dall'alto
        zn = np.full(Hc * Wc, np.inf)
        np.minimum.at(zn, flat, Q[:, 2])
        dz = Q[:, 2] - zn[flat]
        clo = np.bincount(flat[dz < 0.04], minlength=Hc * Wc)
        cwin = np.bincount(flat[dz < 0.15], minlength=Hc * Wc)
        hmin = (clo >= 2) & (clo >= 0.6 * cwin) & ~hmax if ext else np.zeros_like(hmax)
        up2 = lambda a: np.repeat(np.repeat(a, f, 0), f, 1)[:G.H, :G.W]
        horiz = up2((hmax | hmin).reshape(Hc, Wc))
        zc_ = np.where(hmax, zm, zn)
        zceil = np.where(horiz, up2(zc_.reshape(Hc, Wc)), np.nan)


        # --- 2. vani: regioni coperte da soffitto, separate da muri e strozzature (porte) ---
        mk = nd.binary_closing(horiz, iterations=1)
        mk = nd.binary_opening(mk, structure=np.ones((7, 7)))
        mk = nd.binary_fill_holes(mk)
        dist = nd.distance_transform_edt(mk) * R
        seeds, ns = nd.label(dist > prm["door_split"] / 2)
        lab = watershed(-dist, seeds, mask=mk)
        rooms = []
        for k in range(1, ns + 1):
            r = nd.binary_opening(lab == k, structure=np.ones((9, 9)))
            if r.sum() * R * R < prm["min_room_area"]:
                continue
            for poly, msk in G.polygons(r, min_area=prm["min_room_area"]):
                op = orthogonalize(poly)
                hz = zceil[msk & np.isfinite(zceil)]
                # un vano reale ha il pavimento visibile (scarta tettoie, cornicioni, rumore):
                # alla quota del piano oppure, se rialzato, alla sua quota propria
                sup = (floor0 & msk).sum() / max(msk.sum(), 1)
                zr = zf
                if sup < prm.get("floor_support", 0.15):
                    zl = zlow[msk & np.isfinite(zlow)]
                    if len(zl) < 50:
                        continue
                    zr = float(np.median(zl))
                    sup = (np.abs(zlow[msk] - zr) < 0.06).sum() / max(msk.sum(), 1)
                    if sup < prm.get("floor_support", 0.15) or zr < zf + 0.10:
                        continue
                h = float(np.median(hz) - zr) if len(hz) else zc_nom - zr
                rooms.append(dict(poly=op, h=h, outdoor=False, floor=zr))
        return rooms, horiz, zceil

    rooms, horiz, zceil = find_rooms(max(zf + 1.9, zc_nom - prm.get("ceil_band", 0.40)))
    if not rooms:
        # soffitti inclinati / sottotetti / soffitto stimato: coperture cercate da 1.5 m sopra il pavimento
        rooms, horiz, zceil = find_rooms(zf + 1.5)
        if rooms:
            log("  soffitto non piano (falde o sottotetto): vani cercati da 1.50 m sopra il pavimento")
    if top_ceil is not None and top_ceil > top:
        # secondo passaggio: soffitti più alti del piano superiore o sotto il suo pavimento (solai a quote
        # diverse, rampe); si aggiungono solo i vani nuovi, quelli già trovati restano come sono
        bl = max(zf + 1.9, zc_nom - prm.get("ceil_band", 0.40))
        r2, h2, zc2 = find_rooms(bl, ext=True)
        U0 = unary_union([r["poly"] for r in rooms]) if rooms else Polygon()
        nuovi = [r for r in r2 if r["poly"].intersection(U0).area < 0.2 * r["poly"].area]
        if nuovi:
            rooms += nuovi
            horiz = horiz | h2 if horiz is not None else h2
            zceil = np.where(np.isfinite(zceil), zceil, zc2) if zceil is not None else zc2
            log(f"  {len(nuovi)} vani con soffitto a quota diversa (solaio sfalsato)")
    if not rooms:
        raise ValueError("Nessun vano riconosciuto: la nuvola contiene i soffitti?")
    log(f"  vani riconosciuti: {len(rooms)}")

    # --- 3. spazi esterni coperti (logge, portici): pavimento visibile oltre il soffitto ---
    fb = (z > zf - 0.08) & (z < zf + 0.06)
    floor = nd.binary_closing(G.count(P[fb][:, :2]) >= 2, iterations=1)
    U = unary_union([r["poly"] for r in rooms])
    ceilm = G.raster(U)
    near = G.raster(U.buffer(0.45, join_style=2))
    ext = floor & near & ~ceilm
    L = int(1.2 / R)
    # striscia larga almeno 20 cm e lunga almeno 1,2 m (esclude i bordi di pavimento sotto i soffitti)
    ext = nd.binary_opening(ext, structure=np.ones((10, 10)))
    ext = nd.binary_opening(ext, structure=np.ones((1, L))) | nd.binary_opening(ext, structure=np.ones((L, 1)))
    for r in rooms:
        rm = G.raster(r["poly"].buffer(0.02, join_style=2))
        lb, _ = nd.label(ext | rm)
        ids = set(np.unique(lb[rm])) - {0}
        add = np.isin(lb, list(ids)) & ext
        r["outdoor"] = bool(add.sum() * R * R > 0.5)
        if r["outdoor"]:
            Pp = unary_union([r["poly"]] + [q.buffer(0.01) for q, _ in G.polygons(add)])
            r["poly"] = orthogonalize(largest(Pp).simplify(0.03))

    # --- 4. allineamento delle facce dei muri tra vani adiacenti ---
    polys = snap_polygons([r["poly"] for r in rooms])
    for r, Pq in zip(rooms, polys):
        r["poly"] = Pq
        r["area"] = Pq.area

    # --- 5. muri: spazio tra i vani (misurato) + perimetro presunto ---
    D = prm["max_wall"] / 2
    U = unary_union([r["poly"] for r in rooms])
    Ui = unary_union([r["poly"] for r in rooms if not r["outdoor"]])
    Uo = unary_union([r["poly"] for r in rooms if r["outdoor"]]) if any(r["outdoor"] for r in rooms) else Polygon()
    env = U.buffer(D, join_style=2).buffer(-D, join_style=2)
    known = env.difference(U)
    envi = Ui.buffer(D, join_style=2).buffer(-D, join_style=2)
    assumed = envi.buffer(prm["ext_wall"], join_style=2).difference(env).difference(Uo.buffer(0.05, join_style=2))
    assumed = assumed.buffer(-0.05, join_style=2).buffer(0.05, join_style=2)
    known = _clean(known.buffer(-0.01, join_style=2).buffer(0.01, join_style=2))
    assumed = _clean(assumed)
    allw = unary_union([known, assumed])

    # nomi
    ind = sorted([r for r in rooms if not r["outdoor"]], key=lambda r: (-round(r["poly"].centroid.y), r["poly"].centroid.x))
    for k, r in enumerate(ind, 1):
        r["name"] = f"Vano {k:02d}"
    for k, r in enumerate(sorted([r for r in rooms if r["outdoor"]], key=lambda r: r["poly"].centroid.x), 1):
        r["name"] = f"Esterno coperto {k}"
    for r in rooms:
        r["stair"] = r["h"] > (zc_nom - zf) + 0.35
        if r["stair"]:
            r["name"] += " (vano scala/doppia altezza)"
        if r.get("floor", zf) > zf + 0.10:
            r["name"] += f" (pavimento rialzato {r['floor']:+.2f})"

    # --- 6. aperture ---
    def wall_span(cx, cy, horiz):
        Ln = LineString([(cx, cy - 1), (cx, cy + 1)]) if horiz else LineString([(cx - 1, cy), (cx + 1, cy)])
        g = Ln.intersection(allw)
        segs = [s for s in (g.geoms if hasattr(g, "geoms") else [g]) if not s.is_empty and s.length > 0.03]
        if not segs:
            return None
        c = Point(cx, cy)
        s = min(segs, key=lambda s: s.distance(c))
        if s.distance(c) > 0.25:
            return None
        xs, ys = s.xy
        return (min(ys), max(ys)) if horiz else (min(xs), max(xs))

    outd = [r for r in rooms if r["outdoor"]]
    wm = G.raster(allw.buffer(-0.025, join_style=2))

    def stats(z0, z1):
        Q = P[(z > zf + z0) & (z < zf + z1)]
        c_ = G.count(Q[:, :2])
        mn = G.reduce(Q[:, :2], Q[:, 2], np.minimum, np.inf)
        mx = G.reduce(Q[:, :2], Q[:, 2], np.maximum, -np.inf)
        return c_, mn, mx

    cf, _, _ = stats(-0.06, 0.05)
    door_c = wm & (cf >= 2)
    cs, mn, mx = stats(0.25, 1.4)
    sill_c = wm & (cs >= 3) & ((mx - mn) < 0.05)
    cl, mnl, mxl = stats(1.9, min(2.55, zc_nom - zf - 0.1))
    lint_c = wm & (cl >= 3) & ((mxl - mnl) < 0.05)

    cands = []
    for mask, kind in ((door_c, "porta"), (sill_c, "finestra")):
        mask = nd.binary_closing(mask, structure=np.ones((7, 7))) & wm
        lb, n = nd.label(mask)
        for k in range(1, n + 1):
            jj, ii = np.nonzero(lb == k)
            xa, xb = G.x0 + ii.min() * R, G.x0 + (ii.max() + 1) * R
            ya, yb = G.y0 + jj.min() * R, G.y0 + (jj.max() + 1) * R
            w = max(xb - xa, yb - ya)
            if w < 0.45 or w > 3.0:
                continue
            o = dict(kind=kind, bbox=(xa, ya, xb, yb), width=w)
            if kind == "finestra":
                v = mn[lb == k]
                o["sill"] = float(np.median(v[np.isfinite(v)]) - zf)
            lm = lint_c & nd.binary_dilation(lb == k, iterations=3)
            o["head"] = float(np.median(mnl[lm]) - zf) if lm.sum() > 3 else None
            cands.append(o)
    doors_bb = [box(*o["bbox"]).buffer(0.05) for o in cands if o["kind"] == "porta"]
    cands = [o for o in cands if o["kind"] == "porta" or not any(box(*o["bbox"]).intersects(d) for d in doors_bb)]

    openings = []
    for o in cands:
        xa, ya, xb, yb = o["bbox"]
        horiz = (xb - xa) >= (yb - ya)
        w = o["width"]
        if o["kind"] == "porta" and not (0.6 <= w <= 2.7):
            continue
        if o["kind"] == "finestra" and not (0.45 <= w <= 2.6):
            continue
        sp = wall_span((xa + xb) / 2, (ya + yb) / 2, horiz)
        if sp is None:
            continue
        rect = box(xa, sp[0], xb, sp[1]) if horiz else box(sp[0], ya, sp[1], yb)
        to_out = any(rect.buffer(0.05).intersects(r["poly"]) for r in outd)
        on_ext = to_out or rect.buffer(0.05).intersects(assumed)
        kind = o["kind"]
        if kind == "finestra" and not on_ext:
            continue
        if kind == "porta" and to_out:
            kind = "portafinestra"
        head = o["head"] or (2.10 if kind != "finestra" else 2.20)
        sill = 0.0 if kind != "finestra" else max(0.0, o.get("sill", 0.9))
        openings.append(dict(kind=kind, rect=rect, horiz=horiz, width=round(w, 2), head=round(head, 2),
                             sill=round(sill, 2), source="interno"))

    # aperture lette sulla facciata vista dagli spazi esterni (più affidabili)
    fac = _facade_openings(P, zf, rooms, allw, wall_span)
    openings = [o for o in openings if not any(o["rect"].buffer(0.06).intersects(r["poly"]) for r in outd)] + fac
    openings.sort(key=lambda o: -o["rect"].area)
    final = []
    for o in openings:
        if not any(o["rect"].intersects(f["rect"]) for f in final):
            final.append(o)
    openings = final

    # passaggi: vani a contatto senza muro (porte senza architrave rilevato)
    passages = []
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            a, b = rooms[i]["poly"], rooms[j]["poly"]
            g = a.buffer(0.12, join_style=2).intersection(b.buffer(0.12, join_style=2))
            if g.is_empty or g.area < 0.01:
                continue
            g = g.difference(allw)
            for gg in iter_polys(g):
                bx = gg.bounds
                w = max(bx[2] - bx[0], bx[3] - bx[1])
                if w < 0.5:
                    continue
                passages.append(dict(rect=box(*bx), horiz=(bx[2] - bx[0]) >= (bx[3] - bx[1]), width=round(w, 2),
                                     rooms=(rooms[i]["name"], rooms[j]["name"])))
    log(f"  aperture: {len(openings)}  passaggi: {len(passages)}")
    hmax = float(np.median([r["h"] for r in rooms if not r["outdoor"] and not r["stair"]] or [zc_nom - zf]))
    try:
        pillars = find_pillars(P, zf, zc_nom, rooms, allw, known)
    except Exception as e:  # noqa - i pilastri sono un di più: non devono bloccare il piano
        log(f"  pilastri non cercati: {e}")
        pillars = []
    if pillars:
        log(f"  pilastri: {len(pillars)} ({sum(p['tondo'] for p in pillars)} tondi)")
    return dict(floor=zf, h=hmax, rooms=rooms, walls=known, assumed=assumed, allw=allw,
                openings=openings, passages=passages, grid=(G.x0, G.y0, G.W, G.H), pillars=pillars)


def find_pillars(P, zf, zc, rooms, walls, known=None, res=0.03, nb=6):
    """Pilastri: elementi piccoli, isolati, con sezione costante dal pavimento al soffitto, dentro i vani coperti."""
    if not rooms:
        return []
    cover = unary_union([r["poly"] for r in rooms]).buffer(0.05, join_style=2)
    lo = np.array(cover.bounds[:2]) - 0.5
    hi = np.array(cover.bounds[2:]) + 0.5
    m = (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1])
    P = P[m]
    G = Grid(lo[0], lo[1], hi[0], hi[1], res)
    edges = np.linspace(zf + 0.6, zc - 0.35, nb + 1)
    if edges[-1] - edges[0] < 1.2:
        return []
    occ = np.zeros((G.H, G.W), np.int16)
    areas = []
    Qt = P[(P[:, 2] > zc - 0.40) & (P[:, 2] < zc - 0.05)]
    near_ceiling = nd.binary_dilation(G.count(Qt[:, :2]) >= 1, iterations=2)
    for a, b in zip(edges[:-1], edges[1:]):
        Q = P[(P[:, 2] > a) & (P[:, 2] < b)]
        o = nd.binary_dilation(G.count(Q[:, :2]) >= 1)
        occ += o
        areas.append(o)
    # contorni chiusi (pilastro scansionato da più lati) -> pieni
    vert = nd.binary_fill_holes(nd.binary_closing(occ >= nb - 1, iterations=2))
    lab, n = nd.label(vert)
    inner = cover.buffer(0.6, join_style=2)   # anche lungo il perimetro (pilastri di facciata)
    out = []
    for k, sl in enumerate(nd.find_objects(lab), 1):
        mk = lab[sl] == k
        h, w = mk.shape
        H, W = h * res, w * res
        if mk.sum() < 8 or max(H, W) > 1.5 or min(H, W) < 0.27 or max(H, W) / max(min(H, W), 0.05) > 4:
            continue
        # isolato: nient'altro di verticale nell'anello di 25 cm attorno
        r = int(0.25 / res)
        j0, j1 = max(sl[0].start - r, 0), min(sl[0].stop + r, G.H)
        i0, i1 = max(sl[1].start - r, 0), min(sl[1].stop + r, G.W)
        ring = vert[j0:j1, i0:i1].copy()
        ring[sl[0].start - j0:sl[0].stop - j0, sl[1].start - i0:sl[1].stop - i0] &= ~mk
        if ring.sum() > 0.10 * mk.sum():
            continue
        # sezione costante: in ogni fascia di quota l'ingombro è simile (gli arredi non lo sono)
        a_ = [(nd.binary_fill_holes(o[sl]) & mk).sum() for o in areas]
        if sum(v >= 0.6 * max(a_) for v in a_) < nb - 1:   # una fascia può essere coperta (materiale, ghiaia)
            continue
        # arriva al soffitto (i cumuli di materiale e gli arredi no)
        if (near_ceiling[sl] & mk).sum() < 0.5 * mk.sum():
            continue
        jj, ii = np.nonzero(mk)
        xs = G.x0 + (ii + sl[1].start + 0.5) * res
        ys = G.y0 + (jj + sl[0].start + 0.5) * res
        cx, cy = float((xs.min() + xs.max()) / 2), float((ys.min() + ys.max()) / 2)
        if not inner.contains(Point(cx, cy)):
            continue
        # tondo o rettangolare: cerchio ai minimi quadrati sui punti della sezione
        Q = P[(P[:, 2] > edges[1]) & (P[:, 2] < edges[-2]) & (np.abs(P[:, 0] - cx) < W / 2 + 0.03) & (np.abs(P[:, 1] - cy) < H / 2 + 0.03)]
        tondo, d = False, max(W, H) - 0.06
        if len(Q) > 30 and abs(W - H) < 0.10:
            A = np.c_[2 * Q[:, 0], 2 * Q[:, 1], np.ones(len(Q))]
            sol = np.linalg.lstsq(A, Q[:, 0] ** 2 + Q[:, 1] ** 2, rcond=None)[0]
            rr = np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0))
            res_ = np.abs(np.hypot(Q[:, 0] - sol[0], Q[:, 1] - sol[1]) - rr)
            if 0.125 <= rr < 0.45 and np.median(res_) < 0.02 and np.hypot(sol[0] - cx, sol[1] - cy) < 0.15:
                tondo, cx, cy, d = True, float(sol[0]), float(sol[1]), float(2 * rr)
        bx, by = max(W - 0.06, 0.10), max(H - 0.06, 0.10)   # tolta la dilatazione della griglia
        shape = Point(cx, cy).buffer(d / 2, 24) if tondo else box(cx - bx / 2, cy - by / 2, cx + bx / 2, cy + by / 2)
        if min(bx, by) > 0.80 and not tondo:   # blocchi (cavedi, canne fumarie, arredi), non pilastri
            continue
        # già muro: dentro un muro misurato (cavedi, canne fumarie) o spalletta sottile sul filo di un muro
        if walls is not None and not walls.is_empty:
            fa = shape.intersection(walls).area / shape.area
            fk = shape.intersection(known).area / shape.area if known is not None and not known.is_empty else 0
            if not tondo and max(fa, fk) > 0.5 and min(bx, by) < 0.30:
                continue
        out.append(dict(x=cx, y=cy, tondo=tondo, d=round(d, 2) if tondo else None, bx=round(bx, 2), by=round(by, 2), poly=shape))
    return out


def find_terraces(P, zf, rooms_here, rooms_below, res=0.06, min_area=3.0):
    """Terrazze scoperte: pavimento senza copertura sopra i vani del piano inferiore.
    Più livelli (es. terrazza e fascia a prato rialzata): ognuno con la sua quota."""
    below = unary_union([r["poly"] for r in rooms_below if not r["outdoor"]])
    if below.is_empty:
        return []
    foot = below.buffer(0.6, join_style=2)
    b = foot.bounds
    Q = P[(P[:, 0] > b[0]) & (P[:, 0] < b[2]) & (P[:, 1] > b[1]) & (P[:, 1] < b[3])]
    G = Grid(b[0], b[1], b[2], b[3], res)
    cov = nd.binary_dilation(G.count(Q[(Q[:, 2] > zf + 2.0) & (Q[:, 2] < zf + 6.0)][:, :2]) >= 2, iterations=2)
    free = G.raster(foot) & ~cov
    if rooms_here:
        free &= ~G.raster(unary_union([r["poly"] for r in rooms_here]).buffer(0.10, join_style=2))
    lb = (Q[:, 2] > zf - 0.10) & (Q[:, 2] < zf + 0.90)
    zl = G.reduce(Q[lb][:, :2], Q[lb][:, 2], np.minimum, np.inf)
    ok = free & np.isfinite(zl)
    if ok.sum() * res * res < min_area:
        return []
    # livelli: picchi della distribuzione delle quote del piano di calpestio
    h, e = np.histogram(zl[ok], bins=np.arange(zf - 0.10, zf + 0.95, 0.05))
    levels = []
    for k in np.argsort(h)[::-1]:
        if h[k] * res * res < min_area:
            break
        zc_ = (e[k] + e[k + 1]) / 2
        if all(abs(zc_ - l) > 0.15 for l in levels):
            levels.append(zc_)
    out, used = [], np.zeros_like(ok)
    for lv in sorted(levels):
        t = ok & (np.abs(zl - lv) < 0.10) & ~used
        t = nd.binary_closing(t, iterations=3) & free & ~used
        t = nd.binary_fill_holes(nd.binary_opening(t, structure=np.ones((9, 9))))
        used |= t
        for poly, msk in G.polygons(t, min_area=min_area):
            g = orthogonalize(poly.simplify(0.05))
            if g.is_valid and g.area >= min_area:
                zz = zl[msk & np.isfinite(zl)]
                out.append(dict(poly=g, area=g.area, z=float(np.median(zz)) if len(zz) else lv))
    out.sort(key=lambda t: -t["area"])
    # piccole fasce di raccordo (scarpate, gradini) tra due terrazze: scartate
    keep = []
    for t in out:
        nb_ = [k for k in keep if k["poly"].distance(t["poly"]) < 0.25]
        if t["area"] < 10.0 and nb_:
            continue
        else:
            keep.append(t)
    out = [t for t in keep if t["poly"].geom_type == "Polygon" and t["poly"].is_valid]
    for k, t in enumerate(out, 1):
        t["name"] = f"Terrazza scoperta {k}"
    return out


def fallback_storey(p, level, top, cut=1.20, reason=""):
    """Piano di base quando i vani non si riconoscono: muri presi dalla sezione della nuvola alla
    quota di taglio (come fa un disegnatore sull'ortofoto). Nessun vano, nessuna apertura."""
    zf = level["floor"]
    m = (p[:, 2] > zf - 0.3) & (p[:, 2] < top)
    P = p[m]
    if len(P) < 200:
        raise ValueError("Troppo pochi punti nel piano.")
    lo = P[:, :2].min(0) - 0.5
    hi = P[:, :2].max(0) + 0.5
    G = Grid(lo[0], lo[1], hi[0], hi[1], R)
    zc = zf + cut
    sl = P[(P[:, 2] > zc - 0.05) & (P[:, 2] < zc + 0.05)]
    mask = nd.binary_closing(G.count(sl[:, :2]) >= 1, iterations=2)
    parts = [poly for poly, _ in G.polygons(mask, min_area=0.03)]
    if not parts:
        raise ValueError("Nessun muro nella sezione alla quota di taglio.")
    # tiene il gruppo principale di muri (scarta punti sparsi lontani dall'edificio)
    groups = list(iter_polys(unary_union([q.buffer(1.0) for q in parts])))
    best = max(groups, key=lambda g: sum(q.area for q in parts if q.intersects(g)))
    walls = unary_union([q for q in parts if q.intersects(best)]).buffer(0)
    return dict(floor=zf, h=float(level["ceiling"] - zf), rooms=[], walls=walls, assumed=Polygon(), allw=walls,
                openings=[], passages=[], pillars=[], grid=(G.x0, G.y0, G.W, G.H), parziale=reason or "vani non riconosciuti")


def _facade_openings(P, zf, rooms, allw, wall_span):
    """Aperture ricavate dai 'buchi' nel piano di facciata visto da logge/portici."""
    res = []
    Ui = unary_union([r["poly"] for r in rooms if not r["outdoor"]])
    if Ui.is_empty:
        return res
    cen = Ui.centroid
    for lg in [r for r in rooms if r["outdoor"]]:
        bx = lg["poly"].bounds
        vert = (bx[3] - bx[1]) > (bx[2] - bx[0])
        ax_ = 0 if vert else 1
        ucol = 1 - ax_
        lo_, hi_ = (bx[0], bx[2]) if vert else (bx[1], bx[3])
        ulo, uhi = (bx[1], bx[3]) if vert else (bx[0], bx[2])
        cc_ = cen.x if vert else cen.y
        edge = hi_ if abs(hi_ - cc_) < abs(lo_ - cc_) else lo_
        sel = (P[:, ucol] > ulo + 0.2) & (P[:, ucol] < uhi - 0.2) & (P[:, 2] > zf + 0.3) & (P[:, 2] < zf + 2.4)
        rng = (edge - 0.5, edge + 0.2) if edge == hi_ else (edge - 0.2, edge + 0.5)
        v = P[sel & (P[:, ax_] > rng[0]) & (P[:, ax_] < rng[1]), ax_]
        if len(v) < 200:
            continue
        h_, e_ = np.histogram(v, bins=np.arange(rng[0], rng[1] + 1e-6, 0.02))
        pk = [k for k in range(len(h_)) if h_[k] >= 0.3 * h_.max()]
        k = min(pk) if edge == hi_ else max(pk)
        face = (e_[k] + e_[k + 1]) / 2
        m = (np.abs(P[:, ax_] - face) < 0.08) & (P[:, ucol] > ulo + 0.1) & (P[:, ucol] < uhi - 0.1)
        q = P[m]
        u = np.arange(ulo, uhi, R)
        zb = np.arange(0, 2.6, R)
        g = np.zeros((len(zb), len(u)), bool)
        i = ((q[:, ucol] - ulo) / R).astype(int)
        j = ((q[:, 2] - zf) / R).astype(int)
        ok = (j >= 0) & (j < len(zb)) & (i >= 0) & (i < len(u))
        g[j[ok], i[ok]] = True
        mid = g[(zb > 1.0) & (zb < 1.8)].mean(0)
        low = g[(zb > 0.2) & (zb < 0.7)].mean(0)

        def runs(mask, minw):
            out, s = [], None
            for kk, hh in enumerate(np.r_[mask, False]):
                if hh and s is None:
                    s = kk
                if not hh and s is not None:
                    if (kk - s) * R >= minw:
                        out.append((s, kk))
                    s = None
            return out

        for a, b in runs(mid < 0.35, 0.45):
            sub_low = low[a:b] > 0.5
            parts, s, cur = [], a, sub_low[0]
            for kk in range(a, b + 1):
                vv = sub_low[kk - a] if kk < b else None
                if vv != cur:
                    if (kk - s) * R >= 0.4:
                        parts.append((s, kk, cur))
                    s, cur = kk, vv
            if not parts or len(parts) == 1 or any((e2 - s2) * R < 0.6 for s2, e2, _ in parts):
                parts = [(a, b, bool(sub_low.mean() > 0.5))]
            for s_, e2, isw in parts:
                col = g[:, s_ + 2:max(s_ + 3, e2 - 2)]
                frac = col.mean(1)
                zs = zb[(zb > 1.8) & (frac > 0.6)]
                head = float(zs.min()) if len(zs) else 2.2
                zl = zb[(zb < 1.2) & (frac > 0.6)]
                sill = float(zl.max() + R) if (isw and len(zl)) else 0.0
                isw = isw and sill >= 0.3
                sill = sill if isw else 0.0
                ua, ub = u[s_], u[min(e2, len(u) - 1)]
                c_ = (ua + ub) / 2
                if vert:
                    sp = wall_span(face + (0.1 if face < cen.x else -0.1), c_, False)
                    if sp is None:
                        continue
                    rect, horiz = box(sp[0], ua, sp[1], ub), False
                else:
                    sp = wall_span(c_, face + (0.1 if face < cen.y else -0.1), True)
                    if sp is None:
                        continue
                    rect, horiz = box(ua, sp[0], ub, sp[1]), True
                res.append(dict(kind="finestra" if isw else "portafinestra", rect=rect, horiz=horiz,
                                width=round(ub - ua, 2), head=round(head, 2), sill=round(sill, 2), source="facciata"))
    return res
