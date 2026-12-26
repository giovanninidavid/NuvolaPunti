"""Scrittura dei disegni DXF: piante, sezioni, prospetti (unità: metri)."""
import json
import math
import os
import numpy as np
import ezdxf
from ezdxf import units
from ezdxf.math import Matrix44
from scipy import ndimage as nd
from PIL import Image
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from .geometry import Grid, iter_polys
from .serramenti import frame, etichetta, tipo_esteso, misure_cm

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LAYERS = os.path.join(os.path.dirname(HERE), "config", "layer.json")


def load_layers(path=None):
    with open(DEFAULT_LAYERS, encoding="utf-8") as f:
        d = json.load(f)
    if path and os.path.abspath(path) != os.path.abspath(DEFAULT_LAYERS):
        with open(path, encoding="utf-8") as f:
            d.update(json.load(f))   # un file layer personale vecchio eredita i layer nuovi
    return {k: v for k, v in d.items() if not k.startswith("_")}


class Drawing:
    def __init__(self, layers, scale=100):
        self.L = layers
        self.k = scale / 100.0  # fattore per testi/quote
        doc = ezdxf.new("R2013", setup=True)
        doc.units = units.M
        doc.header["$INSUNITS"] = 6
        doc.header["$MEASUREMENT"] = 1
        doc.header["$LTSCALE"] = 0.5 * self.k
        for v in layers.values():
            lay = doc.layers.add(v["nome"], color=int(v["colore"]), linetype=v.get("tipolinea", "CONTINUOUS"))
            if v.get("spessore"):
                lay.dxf.lineweight = int(v["spessore"])
        ds = doc.dimstyles.new("QUOTE_RILIEVO")
        k = self.k
        ds.dxf.dimtxt = 0.18 * k
        ds.dxf.dimasz = 0.08 * k
        ds.dxf.dimtsz = 0.06 * k
        # stile di studio: linee di richiamo corte (trattino che attraversa la linea di quota)
        ds.dxf.dimexo = 0.0
        ds.dxf.dimexe = 0.12 * k
        ds.dxf.dimdle = 0.0
        ds.dxf.dimgap = 0.04 * k
        ds.dxf.dimdec = 0
        ds.dxf.dimlfac = 100.0     # disegno in metri, quote scritte in centimetri
        ds.dxf.dimtad = 1
        ds.dxf.dimtmove = 2       # testo spostabile senza spostare la linea di quota
        ds.dxf.dimlunit = 2
        ds.dxf.dimdsep = ord(".")
        ds.dxf.dimclrd = 1
        ds.dxf.dimclre = 1
        ds.dxf.dimzin = 0
        doc.styles.add("TESTI", font="arial.ttf")
        self.doc = doc
        self.msp = doc.modelspace()

    def ly(self, key):
        return self.L[key]["nome"]

    def poly(self, g, key, hatch=None, hcolor=None, pattern="SOLID", scale=0.015):
        for x in iter_polys(g):
            self.msp.add_lwpolyline(list(x.exterior.coords)[:-1], close=True, dxfattribs={"layer": self.ly(key)})
            for h in x.interiors:
                self.msp.add_lwpolyline(list(h.coords)[:-1], close=True, dxfattribs={"layer": self.ly(key)})
            if hatch:
                ht = self.msp.add_hatch(color=hcolor or 256, dxfattribs={"layer": self.ly(hatch)})
                if pattern != "SOLID":
                    ht.set_pattern_fill(pattern, scale=scale * self.k)
                ht.paths.add_polyline_path(list(x.exterior.coords)[:-1], is_closed=True, flags=1)
                for h in x.interiors:
                    ht.paths.add_polyline_path(list(h.coords)[:-1], is_closed=True, flags=16)

    def line(self, a, b, key, **kw):
        return self.msp.add_line(a, b, dxfattribs={"layer": self.ly(key), **kw})

    def pline(self, pts, key, close=False):
        return self.msp.add_lwpolyline(pts, close=close, dxfattribs={"layer": self.ly(key)})

    def text(self, s, x, y, h, key, align="MIDDLE_CENTER", rot=0):
        t = self.msp.add_mtext(s, dxfattribs={"layer": self.ly(key), "char_height": h * self.k, "style": "TESTI"})
        t.set_location((x, y), attachment_point={"MIDDLE_CENTER": 5, "TOP_LEFT": 1, "BOTTOM_LEFT": 7, "MIDDLE_LEFT": 4}[align])
        if rot:
            t.dxf.rotation = rot
        return t

    def dim(self, p1, p2, base, angle, location=None, key="quote"):
        d = self.msp.add_linear_dim(base=base, p1=p1, p2=p2, angle=angle, dimstyle="QUOTE_RILIEVO",
                                    location=location, dxfattribs={"layer": self.ly(key)})
        d.render()

    def image(self, fn, w_px, h_px, insert, size, key="ortofoto", visible=True):
        idef = self.doc.add_image_def(filename=fn, size_in_pixel=(w_px, h_px))
        self.msp.add_image(idef, insert=insert, size_in_units=size, dxfattribs={"layer": self.ly(key)})
        if not visible:
            self.doc.layers.get(self.ly(key)).off()

    def level_mark(self, x, z, label):
        k = self.k
        self.pline([(x - 0.1 * k, z + 0.12 * k), (x, z), (x + 0.1 * k, z + 0.12 * k)], "quote_altimetriche", close=True)
        self.line((x - 0.3 * k, z), (x + 0.9 * k, z), "quote_altimetriche")
        self.text(label, x + 0.15 * k, z + 0.2 * k, 0.18, "quote_altimetriche", "BOTTOM_LEFT")

    def save(self, path, rotate_deg=0.0):
        if abs(rotate_deg) > 1e-9:
            m = Matrix44.z_rotate(math.radians(rotate_deg))
            for e in list(self.msp):
                try:
                    e.transform(m)
                except Exception:
                    pass
        self.doc.saveas(path)


def fmt_z(z):
    s = f"{z:+.2f}".replace(".", ",")
    return "±0,00" if abs(z) < 0.005 else s


def ortho_image(u, v, depth, rgb, res, ulo, uhi, vlo, vhi, near_first=False):
    """Immagine ortogonale: in ogni pixel vince il punto più vicino all'osservatore."""
    Wp = int((uhi - ulo) / res) + 1
    Hp = int((vhi - vlo) / res) + 1
    i = ((u - ulo) / res).astype(np.int64)
    j = ((v - vlo) / res).astype(np.int64)
    ok = (i >= 0) & (i < Wp) & (j >= 0) & (j < Hp)
    i, j, d = i[ok], j[ok], depth[ok]
    col = rgb[ok] if rgb is not None else np.repeat(np.clip(200 - 0 * d, 0, 255).astype(np.uint8)[:, None], 3, 1)
    o = np.argsort(-d)  # i più lontani prima, i vicini sovrascrivono
    img = np.zeros((Hp, Wp, 4), np.uint8)
    img[j[o], i[o], :3] = col[o]
    img[j[o], i[o], 3] = 255
    for _ in range(2):
        a = img[..., 3] == 0
        for ch in range(4):
            img[..., ch] = np.where(a, nd.maximum_filter(img[..., ch], size=3), img[..., ch])
    img[img[..., 3] == 0] = 255
    return img[::-1, :, :3], Wp, Hp


def _door(D, rect, horiz, w, key, leaf=True):
    xa, ya, xb, yb = rect.bounds
    if horiz:
        D.line((xa, ya), (xa, yb), key)
        D.line((xb, ya), (xb, yb), key)
        if leaf and w <= 1.3:
            D.line((xa, yb), (xa, yb + w), key)
            D.msp.add_arc((xa, yb), w, 0, 90, dxfattribs={"layer": D.ly(key)})
    else:
        D.line((xa, ya), (xb, ya), key)
        D.line((xa, yb), (xb, yb), key)
        if leaf and w <= 1.3:
            D.line((xb, ya), (xb + w, ya), key)
            D.msp.add_arc((xb, ya), w, 0, 90, dxfattribs={"layer": D.ly(key)})


def _window(D, rect, horiz):
    xa, ya, xb, yb = rect.bounds
    if horiz:
        for y in (ya, yb, (ya + yb) / 2 - 0.02, (ya + yb) / 2 + 0.02):
            D.line((xa, y), (xb, y), "finestre")
        D.line((xa, ya), (xa, yb), "finestre")
        D.line((xb, ya), (xb, yb), "finestre")
    else:
        for x in (xa, xb, (xa + xb) / 2 - 0.02, (xa + xb) / 2 + 0.02):
            D.line((x, ya), (x, yb), "finestre")
        D.line((xa, ya), (xb, ya), "finestre")
        D.line((xa, yb), (xb, yb), "finestre")


def _arc(D, c, p_closed, p_open, key):
    """Arco di apertura di 90 gradi tra anta chiusa e anta aperta (centro sulla cerniera)."""
    a1 = math.degrees(math.atan2(p_closed[1] - c[1], p_closed[0] - c[0])) % 360
    a2 = math.degrees(math.atan2(p_open[1] - c[1], p_open[0] - c[0])) % 360
    r = math.dist(c, p_open)
    if (a2 - a1) % 360 <= 180:
        D.msp.add_arc(c, r, a1, a2, dxfattribs={"layer": D.ly(key)})
    else:
        D.msp.add_arc(c, r, a2, a1, dxfattribs={"layer": D.ly(key)})


def leaf_hinges(o, u0, u1):
    """Cerniere delle ante: lista di (u_cerniera, verso di chiusura +1/-1, larghezza anta)."""
    n, w = o.get("leaves", 1), u1 - u0
    if n == 1:
        return [(u0, 1, w)] if o.get("hinge", 0) == 0 else [(u1, -1, w)]
    if n == 2:
        return [(u0, 1, w / 2), (u1, -1, w / 2)]
    return [(u0, 1, w / 3), (u0 + w / 3, 1, w / 3), (u1, -1, w / 3)]


def draw_opening(D, o):
    """Porta / finestra / portafinestra in pianta con ante e verso di apertura proposti."""
    u0, u1, t0, t1, P = frame(o)
    kind = o["kind"]
    key = "porte" if kind == "porta" else "finestre"
    D.line(P(u0, t0), P(u0, t1), key)
    D.line(P(u1, t0), P(u1, t1), key)
    if kind != "porta":
        tm = (t0 + t1) / 2
        for t in (tm - 0.02, tm + 0.02):
            D.line(P(u0, t), P(u1, t), "finestre")
    if kind == "finestra":
        D.line(P(u0, t0), P(u1, t0), "finestre")
        D.line(P(u0, t1), P(u1, t1), "finestre")
    side = o.get("side", 1)
    tf = t1 if side == 1 else t0
    lkey = "porte" if kind == "porta" else "finestre_ante"
    for uh, d, lw in leaf_hinges(o, u0, u1):
        h = P(uh, tf)
        opened = P(uh, tf + side * lw)
        D.line(h, opened, lkey)
        _arc(D, h, P(uh + d * lw, tf), opened, lkey)
    tl = (t0 if side == 1 else t1) - side * 0.22
    D.text(etichetta(o), *P((u0 + u1) / 2, tl), 0.12, "testi", rot=0 if o["horiz"] else 90)


def abaco_dxf(D, S, x, y, h=0.16):
    """Tabella 'abaco serramenti' del piano, con angolo in alto a sinistra in (x, y)."""
    ops = sorted(S["openings"], key=lambda o: o.get("code", ""))
    if not ops:
        return
    cols = [("Sigla", 0.0), ("Tipo", 1.0), ("L x H (cm)", 4.3), ("Dav.", 6.0), ("Apre verso", 6.9)]
    W, rh = 10.0, h * 2.2
    D.text(f"ABACO SERRAMENTI - PIANO {S['index']}  (proposta: ante e versi da verificare)", x, y + rh * 0.6, h * 1.2,
           "testi", "BOTTOM_LEFT")
    rows = [[c for c, _ in cols]]
    for o in ops:
        L, H, Dv = misure_cm(o)
        rows.append([o.get("code", ""), tipo_esteso(o), f"{L} x {H}", str(Dv) if o["kind"] == "finestra" else "-",
                     o.get("room_in", "") or "-"])
    for i, row in enumerate(rows):
        yy = y - i * rh
        D.line((x, yy), (x + W, yy), "testi")
        for (c, cx), val in zip(cols, row):
            D.text(val, x + cx + 0.08, yy - rh / 2, h, "testi", "MIDDLE_LEFT")
    yb = y - len(rows) * rh
    D.line((x, yb), (x + W, yb), "testi")
    for _, cx in cols + [("", W)]:
        D.line((x + cx, y), (x + cx, yb), "testi")


def opening_label(o, floor=0.0):
    if o["kind"] == "finestra":
        return f"F {o['width']:.2f}x{o['head'] - o['sill']:.2f}\\Pdav. {o['sill']:.2f}"
    return f"{'P' if o['kind'] == 'porta' else 'PF'} {o['width']:.2f}x{o['head']:.2f}"


def _outward_edges(poly, n, min_len=0.05):
    """Lati del poligono (anello esterno) la cui normale uscente e' n. -> lista di (p0, p1)."""
    from shapely.geometry.polygon import orient
    ring = list(orient(poly, 1.0).exterior.coords)
    out = []
    for p0, p1 in zip(ring[:-1], ring[1:]):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        if L < min_len:
            continue
        nx, ny = dy / L, -dx / L
        if nx * n[0] + ny * n[1] > 0.98:
            out.append((p0, p1))
    return out


def _uniq(vals, tol=0.015, keep=()):
    """Valori ordinati senza doppioni: quelli entro tol diventano uno solo (si preferiscono i 'keep')."""
    vals = sorted(vals)
    groups = []
    for v in vals:
        if groups and v - groups[-1][0] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    out = []
    for g in groups:
        kk = [v for v in g if any(abs(v - q) < 1e-9 for q in keep)]
        out.append(kk[0] if kk else sum(g) / len(g))
    return out


def exterior_dims(D, S, env, prm, gap0=0.9, step=0.75):
    """Quote esterne su tre linee per ogni lato dell'edificio (dall'interno verso l'esterno):
    1) infissi (interassi o luci), 2) muri e tramezzi, 3) misura totale.
    Restituisce lo spazio occupato oltre l'ingombro (m)."""
    k = D.k
    gap0, step = gap0 * k, step * k
    bx0, by0, bx1, by1 = env.bounds
    polys = [g for g in iter_polys(env) if g.area > 0.5]
    indoor = [r for r in S["rooms"] if not r["outdoor"]]
    modo = prm.get("quote_infissi", "interassi")
    mx = prm.get("muro_max", 0.80) + 0.15
    for n in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        horiz = n[1] != 0                        # quote orizzontali (lati sud/nord)
        A = (lambda p: p[0]) if horiz else (lambda p: p[1])
        lo, hi = (bx0, bx1) if horiz else (by0, by1)
        edge = {(0, -1): by0, (0, 1): by1, (-1, 0): bx0, (1, 0): bx1}[n]
        sg = n[0] + n[1]

        def pt(a, d):
            return (a, d) if horiz else (d, a)

        def visible(m):
            far = (m[0] + n[0] * 200, m[1] + n[1] * 200)
            st = (m[0] + n[0] * 0.02, m[1] + n[1] * 0.02)
            return not LineString([st, far]).intersects(env)
        # facciata vista da questo lato
        corners = [lo, hi]
        for g in polys:
            for p0, p1 in _outward_edges(g, n, 0.50):
                m = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
                if visible(m):
                    corners += [A(p0), A(p1)]
        # muri e tramezzi: facce dei vani affacciati sulla facciata (tra vano e esterno solo muro)
        walls = list(corners)
        for r in indoor:
            others = [q["poly"].buffer(-0.01) for q in S["rooms"] if q is not r]
            for p0, p1 in _outward_edges(r["poly"].simplify(0.02), n, 0.40):
                m = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
                seg = LineString([(m[0] + n[0] * 0.01, m[1] + n[1] * 0.01), (m[0] + n[0] * mx, m[1] + n[1] * mx)])
                if seg.intersection(env).length > mx - 0.12:
                    continue                     # non si arriva all'esterno: muro interno
                if any(seg.intersects(o) for o in others):
                    continue
                walls += [A(p0), A(p1)]
        # infissi sulla facciata di questo lato
        inf = [lo, hi]
        for o in S["openings"]:
            if not o.get("exterior") or o["horiz"] != horiz:
                continue
            if -o.get("side", 1) != sg:
                continue                         # apertura rivolta dall'altra parte
            u0, u1 = (o["rect"].bounds[0], o["rect"].bounds[2]) if horiz else (o["rect"].bounds[1], o["rect"].bounds[3])
            inf += [(u0 + u1) / 2] if modo == "interassi" else [u0, u1]
        chains = []
        ends = (lo, hi)
        if len(_uniq(inf, 0.02, ends)) > 2:
            chains.append(_uniq(inf, 0.02, ends))
        wl = _uniq(walls, 0.05, ends)
        if len(wl) > 2:
            chains.append(wl)
        chains.append([lo, hi])
        for i, ch in enumerate(chains):
            d = edge + sg * (gap0 + step * i)
            short_prev = False
            for a, b in zip(ch[:-1], ch[1:]):
                if b - a < 0.005:
                    continue
                loc = None
                if b - a < 0.45 * k:              # quote corte vicine: testo alternato sotto la linea
                    if short_prev:
                        # dal lato opposto a quello normale del testo (sopra per le orizzontali, a sinistra per le verticali)
                        loc = pt((a + b) / 2, d - 0.24 * k if horiz else d + 0.24 * k)
                    short_prev = not short_prev
                else:
                    short_prev = False
                # origine del richiamo appena prima della linea di quota: resta solo un trattino corto
                D.dim(pt(a, d - sg * 0.12 * k), pt(b, d - sg * 0.12 * k), pt(a, d), 0 if horiz else 90, location=loc)
    return gap0 + step * 2


def write_plan(S, pts, rgb, sections, layers, prm, out_dir, fname, title, rotate_deg=0.0):
    D = Drawing(layers, prm["scala"])
    zf = S["floor"]
    # ortofoto della pianta
    res = 0.01 if (S["grid"][2] * 2 < 8000 and S["grid"][3] * 2 < 8000) else 0.02
    m = (pts[:, 2] > zf - 0.1) & (pts[:, 2] < zf + min(2.3, S["h"] - 0.3))
    x0, y0 = S["grid"][0], S["grid"][1]
    x1, y1 = x0 + S["grid"][2] * 0.02, y0 + S["grid"][3] * 0.02
    img, Wp, Hp = ortho_image(pts[m, 0], pts[m, 1], -pts[m, 2], None if rgb is None else rgb[m], res, x0, x1, y0, y1)
    png = fname.replace(".dxf", "_ortofoto.png")
    Image.fromarray(img).save(os.path.join(out_dir, png))
    if abs(rotate_deg) < 1e-9:
        with open(os.path.join(out_dir, png.replace(".png", ".pgw")), "w") as f:
            f.write(f"{res}\n0\n0\n{-res}\n{x0 + res / 2}\n{y0 + Hp * res - res / 2}\n")
    D.image(png, Wp, Hp, (x0, y0), (Wp * res, Hp * res), visible=False)
    # profilo grezzo della nuvola alla quota di taglio
    zc = zf + prm["quota_taglio"]
    q = pts[(pts[:, 2] > zc - 0.05) & (pts[:, 2] < zc + 0.05)]
    G = Grid(x0, y0, x1, y1, 0.02)
    mask = nd.binary_closing(G.count(q[:, :2]) >= 1)
    for c in G.contours(mask):
        D.pline(c, "nuvola_sezione")
    # muri
    ou = unary_union([o["rect"] for o in S["openings"]]) if S["openings"] else None
    known = S["walls"].difference(ou) if ou else S["walls"]
    assumed = S["assumed"].difference(ou) if ou else S["assumed"]
    D.poly(known, "muri_sezionati", hatch="muri_riempimento", hcolor=8)
    D.poly(assumed, "muri_presunti", hatch="muri_presunti", hcolor=30, pattern="ANSI31")
    # terrazze scoperte
    for t in S.get("terraces", []):
        D.poly(t["poly"], "terrazze")
        c = t["poly"].representative_point()
        D.text(f"{t['name']}\\PS = {t['area']:.2f} m²\\Pquota {t['z']:+.2f}", c.x, c.y, 0.2, "vani_testo")
    # pilastri (riconosciuti dalla nuvola: elementi isolati da pavimento a soffitto)
    for k, q in enumerate(S.get("pillars", []), 1):
        D.poly(q["poly"], "pilastri", hatch="pilastri_riempimento", hcolor=8)
        lab = f"Pil.{k} Ø{q['d'] * 100:.0f}" if q["tondo"] else f"Pil.{k} {q['bx'] * 100:.0f}x{q['by'] * 100:.0f}"
        b_ = q["poly"].bounds
        D.text(lab, q["x"], b_[3] + 0.18 * D.k, 0.10, "testi")
    # vani
    for r in S["rooms"]:
        D.poly(r["poly"], "vani")
        pt = r["poly"].centroid if r["poly"].contains(r["poly"].centroid) else r["poly"].representative_point()
        D.text(f"{r['name']}\\PS = {r['area']:.2f} m²\\Ph = {r['h']:.2f} m", pt.x, pt.y, 0.2, "vani_testo")
    # aperture
    for o in S["openings"]:
        draw_opening(D, o)
    _env = unary_union([S["allw"]] + [r["poly"] for r in S["rooms"] if not r["outdoor"]]).bounds
    abaco_dxf(D, S, max(x1, _env[2] + 2.4 * D.k) + 1.5, y1 - 0.5)
    for ps in S["passages"]:
        _door(D, ps["rect"], ps["horiz"], ps["width"], "passaggi", leaf=False)
        xa, ya, xb, yb = ps["rect"].bounds
        D.text(f"P {ps['width'] * 100:.0f}", (xa + xb) / 2, (ya + yb) / 2, 0.12, "testi", rot=0 if ps["horiz"] else 90)
    # quote interne dei vani (vicino ai muri, per non coprire i testi)
    for r in S["rooms"]:
        P_ = r["poly"]
        bx = P_.bounds
        c_ = P_.representative_point()
        for horiz in (True, False):
            yy = bx[1] + min(0.45, (bx[3] - bx[1]) * 0.25)
            xx = bx[0] + min(0.45, (bx[2] - bx[0]) * 0.25)
            Ln = LineString([(bx[0] - 1, yy), (bx[2] + 1, yy)]) if horiz else LineString([(xx, bx[1] - 1), (xx, bx[3] + 1)])
            gi = Ln.intersection(P_)
            segs = [s for s in (gi.geoms if hasattr(gi, "geoms") else [gi]) if not s.is_empty and s.length > 0.3]
            if not segs:
                continue
            s = min(segs, key=lambda s: s.distance(c_))
            (a1, b1), (a2, b2) = s.coords[0], s.coords[-1]
            D.dim((a1, b1), (a2, b2), (a1, b1), 0 if horiz else 90)
    # quote esterne su tre linee (infissi, muri e tramezzi, totale) per ogni lato
    env = unary_union([S["allw"]] + [r["poly"] for r in S["rooms"] if not r["outdoor"]])
    bx0, by0, bx1, by1 = env.bounds
    ext = exterior_dims(D, S, env, prm)
    # tracce di sezione
    for sec in sections:
        if sec["axis"] == "y":
            a, b, d = (sec["lo"], sec["val"]), (sec["hi"], sec["val"]), (0, 0.6 * sec["look"])
        else:
            a, b, d = (sec["val"], sec["lo"]), (sec["val"], sec["hi"]), (0.6 * sec["look"], 0)
        D.line(a, b, "linee_sezione")
        for e in (a, b):
            D.line(e, (e[0] + d[0], e[1] + d[1]), "linee_sezione", lineweight=50)
            D.text(sec["name"], e[0] + d[0] * 1.4, e[1] + d[1] * 1.4, 0.35, "linee_sezione")
    D.text(f"{title}  -  quota di taglio {fmt_z(prm['quota_taglio'])} m dal pavimento  -  scala 1:{prm['scala']}\\P"
           f"Pavimento a quota {fmt_z(zf)} (riferimento nuvola). Tratteggio arancio = spessori presunti, da verificare.",
           bx0, by0 - ext - 0.8 * D.k, 0.3, "testi", "TOP_LEFT")
    D.save(os.path.join(out_dir, fname), rotate_deg)


def auto_sections(storeys):
    """Due sezioni automatiche nel vano interno più grande: una per direzione."""
    env = unary_union([s["allw"] for s in storeys] + [r["poly"] for s in storeys for r in s["rooms"]])
    bx = env.bounds
    S = next((s for s in storeys if s["rooms"]), storeys[0])
    ind = [r for r in S["rooms"] if not r["outdoor"]] or S["rooms"]
    if ind:
        c = max(ind, key=lambda r: r["area"])["poly"].representative_point()
    else:
        c = env.centroid   # nessun vano riconosciuto: sezioni nel centro dell'ingombro
    return [dict(name="A", axis="y", val=round(c.y, 2), lo=bx[0] - 0.8, hi=bx[2] + 0.8, look=1),
            dict(name="B", axis="x", val=round(c.x, 2), lo=bx[1] - 0.8, hi=bx[3] + 0.8, look=-1)]


def write_section(sec, storeys, pts, rgb, layers, prm, out_dir, fname):
    D = Drawing(layers, prm["scala"])
    ax_, val, look = sec["axis"], sec["val"], sec["look"]
    # ascissa della sezione da 0, crescente verso la destra di chi guarda nella direzione 'look'
    lo_, hi_ = sec["lo"], sec["hi"]
    sign = 1 if (ax_ == "y" and look > 0) or (ax_ == "x" and look < 0) else -1
    tou = (lambda c: c - lo_) if sign > 0 else (lambda c: hi_ - c)
    if ax_ == "y":
        Ln = LineString([(lo_, val), (hi_, val)])
        dist = (pts[:, 1] - val) * look
        U = tou(pts[:, 0])
        uu = lambda c: tou(c[0])
    else:
        Ln = LineString([(val, lo_), (val, hi_)])
        dist = (pts[:, 0] - val) * look
        U = tou(pts[:, 1])
        uu = lambda c: tou(c[1])
    Z = pts[:, 2]
    zlo = storeys[0]["floor"] - 1.5
    zhi = storeys[-1]["floor"] + storeys[-1]["h"] + 3.0
    ulo, uhi = 0.0, sec["hi"] - sec["lo"]
    # vista oltre il piano di sezione (ortofoto)
    m = (dist > 0.03) & (dist < 12) & (Z > zlo) & (Z < zhi)
    img, Wp, Hp = ortho_image(U[m], Z[m], dist[m], None if rgb is None else rgb[m], 0.01, ulo, uhi, zlo, zhi)
    png = fname.replace(".dxf", "_ortofoto.png")
    Image.fromarray(img).save(os.path.join(out_dir, png))
    D.image(png, Wp, Hp, (ulo, zlo), (Wp * 0.01, Hp * 0.01))
    # profilo grezzo della nuvola sul piano di taglio
    m = np.abs(dist) < 0.015
    G = Grid(ulo, zlo, uhi, zhi, 0.01)
    mask = nd.binary_closing(G.count(np.c_[U[m], Z[m]]) >= 1)
    for c in G.contours(mask):
        D.pline(c, "nuvola_sezione")
    allu = []
    for si, S in enumerate(storeys):
        zf, hs = S["floor"], S["h"]
        spans = []
        for r in S["rooms"]:
            gi = Ln.intersection(r["poly"])
            for s in (gi.geoms if hasattr(gi, "geoms") else [gi]):
                if s.is_empty or s.length < 0.05:
                    continue
                a, b = sorted([uu(s.coords[0]), uu(s.coords[-1])])
                spans.append((a, b, r))
        for a, b, r in spans:
            h = hs if r.get("stair") else r["h"]
            if r.get("stair"):
                D.text("doppia altezza / vano scala:\\Psoffitto da profilo nuvola", (a + b) / 2, zf + hs + 0.6, 0.15, "verificare")
            D.line((a, zf), (b, zf), "profilo")
            D.line((a, zf + h), (b, zf + h), "profilo")
            D.text(f"{r['name']}\\Ph = {r['h']:.2f} m", (a + b) / 2, zf + h / 2, 0.18, "vani_testo")
            D.dim((a, zf), (b, zf), (a, zf - 0.9 if si == 0 else zf + 0.25), 0)
            D.dim((a, zf), (a, zf + h), (a + 0.35, zf), 90)
            allu += [a, b]
        for wg, key, hk, pat in ((S["walls"], "muri_sezionati", "muri_riempimento", "SOLID"),
                                 (S["assumed"], "muri_presunti", "muri_presunti", "ANSI31")):
            gi = Ln.intersection(wg)
            for s in (gi.geoms if hasattr(gi, "geoms") else [gi]):
                if s.is_empty or s.length < 0.03:
                    continue
                a, b = sorted([uu(s.coords[0]), uu(s.coords[-1])])
                pieces = [(0, hs)]
                seg = LineString([s.coords[0], s.coords[-1]]).buffer(0.01)
                for o in S["openings"]:
                    if o["rect"].intersects(seg):
                        pieces = [(0, o["sill"]), (o["head"], hs)] if o["sill"] > 0 else [(o["head"], hs)]
                        lab = f"{o.get('code') or ('F' if o['kind'] == 'finestra' else 'PF' if o['kind'] == 'portafinestra' else 'P')} h {o['head'] - o['sill']:.2f}"
                        D.text(lab, (a + b) / 2, zf + (o["sill"] + o["head"]) / 2, 0.12, "testi", rot=90)
                        D.line((a, zf + o["sill"]), (b, zf + o["sill"]), "finestre")
                        D.line((a, zf + o["head"]), (b, zf + o["head"]), "finestre")
                        break
                for z0, z1 in pieces:
                    if z1 - z0 > 0.02:
                        D.poly(box(a, zf + z0, b, zf + z1), key, hatch=hk, hcolor=8 if pat == "SOLID" else 30, pattern=pat)
        if not spans:
            continue
        uA, uB = min(a for a, b, r in spans), max(b for a, b, r in spans)
        # solaio sotto il primo piano: presunto
        if si == 0:
            D.poly(box(uA - 0.35, zf - prm["solaio"], uB + 0.35, zf), "solai_presunti", hatch="solai_presunti", hcolor=30, pattern="ANSI31")
        # solaio sopra: misurato se c'è il piano superiore, altrimenti presunto
        if si + 1 < len(storeys):
            zn = storeys[si + 1]["floor"]
            if zn - (zf + hs) > 0.03:
                D.poly(box(uA - 0.35, zf + hs, uB + 0.35, zn), "solai_misurati", hatch="muri_riempimento", hcolor=8)
        else:
            D.poly(box(uA - 0.35, zf + hs, uB + 0.35, zf + hs + prm["solaio"]), "solai_presunti", hatch="solai_presunti", hcolor=30, pattern="ANSI31")
        xm = uB + 0.8
        D.level_mark(xm, zf, fmt_z(zf))
        D.level_mark(xm, zf + hs, fmt_z(zf + hs))
    if allu:
        D.text(f"SEZIONE {sec['name']}-{sec['name']}  -  scala 1:{prm['scala']}\\P"
               "Tratteggio arancio = spessori presunti (non rilevati). Sfondo = foto ortogonale dalla nuvola.",
               min(allu), storeys[0]["floor"] - 1.6, 0.3, "testi", "TOP_LEFT")
    D.save(os.path.join(out_dir, fname))


SIDES = {  # direzione verso l'esterno, nome, u = coordinata orizzontale vista, profondità
    "O": dict(d=(-1, 0), nome="lato -X", u=lambda p: -p[:, 1], depth=lambda p: p[:, 0]),
    "E": dict(d=(1, 0), nome="lato +X", u=lambda p: p[:, 1], depth=lambda p: -p[:, 0]),
    "S": dict(d=(0, -1), nome="lato -Y", u=lambda p: p[:, 0], depth=lambda p: p[:, 1]),
    "N": dict(d=(0, 1), nome="lato +Y", u=lambda p: -p[:, 0], depth=lambda p: -p[:, 1]),
}


def write_facades(storeys, pts, rgb, layers, prm, out_dir, fname, axis_names):
    """Prospetti ortofotografici per ogni lato in cui la nuvola vede l'esterno dell'edificio."""
    indoor = unary_union([r["poly"] for S in storeys for r in S["rooms"] if not r["outdoor"]])
    core = unary_union([indoor] + [S["walls"] for S in storeys])
    # dove il muro esterno è presunto, le facce interne dei muri non devono finire nel prospetto:
    # si esclude la fascia presunta tranne gli ultimi 12 cm verso l'esterno
    inner_assumed = unary_union([S["assumed"].intersection(indoor.buffer(prm["muro_esterno"] - 0.12, join_style=2)) for S in storeys])
    core_ext = unary_union([core, inner_assumed])
    bx = core.bounds
    G = Grid(bx[0] - 1.5, bx[1] - 1.5, bx[2] + 1.5, bx[3] + 1.5, 0.05)
    inside = G.raster(core_ext)
    dist, (ij_j, ij_i) = nd.distance_transform_edt(~inside, return_indices=True)
    dist = dist * 0.05
    i, j, ok = G.ij(pts[:, :2])
    sel = np.zeros(len(pts), bool)
    sel[ok] = (~inside[j[ok], i[ok]]) & (dist[j[ok], i[ok]] <= 0.8)
    zlo = storeys[0]["floor"] - 1.0
    zhi = storeys[-1]["floor"] + storeys[-1]["h"] + 4.0
    sel &= (pts[:, 2] > zlo) & (pts[:, 2] < zhi)
    idx = np.nonzero(sel)[0]
    ni = ij_i[j[idx], i[idx]]
    nj = ij_j[j[idx], i[idx]]
    vx = pts[idx, 0] - (G.x0 + (ni + 0.5) * 0.05)
    vy = pts[idx, 1] - (G.y0 + (nj + 0.5) * 0.05)
    side = np.where(np.abs(vx) >= np.abs(vy), np.where(vx < 0, "O", "E"), np.where(vy < 0, "S", "N"))
    D = Drawing(layers, prm["scala"])
    core_in = core.buffer(-0.01)
    off = 0.0
    made = []
    for key, sd in SIDES.items():
        k = idx[side == key]
        if len(k) < 20000:
            continue
        q = pts[k]
        u = sd["u"](q)
        dep = sd["depth"](q)
        ulo, uhi = np.percentile(u, 0.2), np.percentile(u, 99.8)
        v0, v1 = max(zlo, np.percentile(q[:, 2], 0.2)), min(zhi, np.percentile(q[:, 2], 99.8))
        img, Wp, Hp = ortho_image(u, q[:, 2], dep, None if rgb is None else rgb[k], 0.01, ulo, uhi, v0, v1)
        cover = (img.sum(2) < 765).mean() * (uhi - ulo) * (v1 - v0)
        if cover < 2.0:
            continue
        png = fname.replace(".dxf", f"_{key}_ortofoto.png")
        Image.fromarray(img).save(os.path.join(out_dir, png))
        D.image(png, Wp, Hp, (off, v0), (Wp * 0.01, Hp * 0.01))
        # aperture viste da questo lato
        dx, dy = sd["d"]
        for S in storeys:
            for o in S["openings"]:
                c = o["rect"].centroid
                xa, ya, xb, yb = o["rect"].bounds
                t = (xb - xa) if dx else (yb - ya)
                probe = Point(c.x + dx * (t / 2 + 0.3), c.y + dy * (t / 2 + 0.3))
                if (dx != 0 and o["horiz"]) or (dy != 0 and not o["horiz"]):
                    continue  # muro non rivolto verso questo lato
                if core_in.contains(probe):
                    continue  # l'apertura dà su un altro vano, non sull'esterno
                us = sd["u"](np.array([[xa, ya, 0], [xb, yb, 0]]))
                ua, ub = sorted(us)
                pa, pb = off + ua - ulo, off + ub - ulo
                z0, z1 = S["floor"] + o["sill"], S["floor"] + o["head"]
                D.pline([(pa, z0), (pb, z0), (pb, z1), (pa, z1)], "finestre", close=True)
                n = o.get("leaves", 1)
                for k in range(1, n):
                    D.line((pa + k * (pb - pa) / n, z0), (pa + k * (pb - pa) / n, z1), "finestre_ante")
                if o.get("code"):
                    L_, H_, _ = misure_cm(o)
                    D.text(f"{o['code']} {L_}x{H_}", (pa + pb) / 2, z0 - 0.2, 0.12, "testi")
                D.dim((pa, z1), (pb, z1), (pa, z1 + 0.3), 0)
        for S in storeys:
            D.line((off - 0.3, S["floor"]), (off + uhi - ulo + 0.3, S["floor"]), "profilo")
            D.level_mark(off + uhi - ulo + 0.6, S["floor"], fmt_z(S["floor"]) + " pav.")
        D.text(f"PROSPETTO {axis_names.get(key, sd['nome'])}  -  scala 1:{prm['scala']}\\P"
               "Ortofoto dalla nuvola: rappresenta solo le parti rilevate", off, v0 - 0.5, 0.25, "testi", "TOP_LEFT")
        made.append(axis_names.get(key, sd["nome"]))
        off += (uhi - ulo) + 3.0
    if made:
        D.save(os.path.join(out_dir, fname))
    return made
