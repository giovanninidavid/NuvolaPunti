"""Proposta automatica dei serramenti: sigla, numero di ante, verso di apertura, lato cerniera, misure.

Regole (proposte, da verificare in sopralluogo):
- Porta d'ingresso / portafinestra / finestra: apre verso l'interno dell'edificio.
- Porta tra due vani: apre verso il vano "servito" (camera, bagno...) e non verso il disimpegno:
  si sceglie il vano con meno collegamenti (porte e passaggi); a parita', il piu' piccolo.
  Un vano stretto (larghezza < 1.30 m, tipico corridoio) non riceve l'anta se l'altro lato e' un vano.
- Cerniera dal lato dell'angolo piu' vicino nel vano verso cui si apre (l'anta aperta sta contro il muro).
- Ante: porte <= 1.20 m una anta, oltre due ante; finestre <= 0.80 m una anta, <= 1.80 m due, oltre tre;
  portefinestre <= 0.90 m una anta, <= 2.00 m due, oltre tre.
"""
import math
from shapely.geometry import Point, LineString


def leaves_for(kind, w):
    if kind == "porta":
        return 1 if w <= 1.20 else 2
    if kind == "finestra":
        return 1 if w <= 0.80 else 2 if w <= 1.80 else 3
    return 1 if w <= 0.90 else 2 if w <= 2.00 else 3


def frame(o):
    """Sistema locale dell'apertura: u lungo il muro (u0..u1), t attraverso il muro (t0..t1)."""
    xa, ya, xb, yb = o["rect"].bounds
    if o["horiz"]:
        return xa, xb, ya, yb, (lambda u, t: (u, t))
    return ya, yb, xa, xb, (lambda u, t: (t, u))


def _room_at(rooms, p):
    pt = Point(p)
    best, bd = None, 0.12
    for r in rooms:
        d = r["poly"].distance(pt)
        if d < bd:
            best, bd = r, d
    return best


def _narrow(r):
    try:
        mrr = r["poly"].minimum_rotated_rectangle
        xs = list(mrr.exterior.coords)
        e1 = math.dist(xs[0], xs[1])
        e2 = math.dist(xs[1], xs[2])
        return min(e1, e2) < 1.30
    except Exception:
        return False


def _free_run(room, P, start, direction, length=3.0):
    """Lunghezza libera lungo la faccia del muro, dalla spalletta verso l'esterno dell'apertura."""
    a = P(*start)
    b = P(start[0] + direction * length, start[1])
    seg = LineString([a, b])
    inter = seg.intersection(room["poly"].buffer(0.005))
    pa = Point(a)
    for g in getattr(inter, "geoms", [inter]):
        if not g.is_empty and g.distance(pa) < 0.02:
            return g.length
    return 0.0


def _sweep_fit(o, room, n, hinge, side, u0, u1, t0, t1, P):
    """Frazione dell'area spazzata dalle ante che cade dentro il vano (1 = l'anta ci sta tutta)."""
    if room is None:
        return 0.0
    from shapely.geometry import Polygon
    w = u1 - u0
    tf = t1 if side == 1 else t0
    hinges = ([(u0, 1, w)] if hinge == 0 else [(u1, -1, w)]) if n == 1 else \
        [(u0, 1, w / 2), (u1, -1, w / 2)] if n == 2 else [(u0, 1, w / 3), (u1, -1, w / 3)]
    tot = ins = 0.0
    g = room["poly"].buffer(0.03)
    for uh, d, lw in hinges:
        pts = [P(uh, tf)] + [P(uh + d * lw * math.cos(a), tf + side * lw * math.sin(a))
                             for a in [i * math.pi / 2 / 12 for i in range(13)]]
        q = Polygon(pts)
        tot += q.area
        ins += q.intersection(g).area
    return ins / tot if tot > 0 else 0.0


def classify(S):
    """Arricchisce S['openings'] con: code, leaves, side (+1/-1 su t), hinge (0=u0, 1=u1),
    room_in (vano verso cui apre), room_out, exterior. Restituisce la lista."""
    rooms = S["rooms"]
    links = {}
    for r in rooms:
        g = r["poly"].buffer(0.10)
        links[id(r)] = sum(1 for o in S["openings"] if o["rect"].intersects(g)) + \
            sum(1 for p in S["passages"] if p["rect"].intersects(g))
    count = {"porta": 0, "finestra": 0, "portafinestra": 0}
    pref = {"porta": "P", "finestra": "F", "portafinestra": "PF"}
    order = sorted(S["openings"], key=lambda o: (pref[o["kind"]], -o["rect"].centroid.y, o["rect"].centroid.x))
    for o in order:
        u0, u1, t0, t1, P = frame(o)
        uc = (u0 + u1) / 2
        side_room = {}
        for s, tt in ((-1, t0 - 0.25), (1, t1 + 0.25)):
            found = None
            for du in (0.0, -(u1 - u0) / 4, (u1 - u0) / 4):
                found = _room_at(rooms, P(uc + du, tt))
                if found:
                    break
            side_room[s] = found
        inside = {s: (r is not None and not r["outdoor"]) for s, r in side_room.items()}
        if inside[1] and not inside[-1]:
            side, ext = 1, True
        elif inside[-1] and not inside[1]:
            side, ext = -1, True
        elif inside[1] and inside[-1]:
            ext = False
            ra, rb = side_room[-1], side_room[1]
            na, nb = _narrow(ra), _narrow(rb)
            if na != nb:
                side = 1 if na else -1
            else:
                ka = (links[id(ra)], ra["area"])
                kb = (links[id(rb)], rb["area"])
                side = -1 if ka < kb else 1
        else:
            side, ext = 1, True
        if o["kind"] != "porta":
            ext = True
        w = u1 - u0
        n = leaves_for(o["kind"], w)

        def proposal(sd):
            r = side_room.get(sd)
            hg = 0
            if n == 1 and r is not None:
                tf = (t1 if sd == 1 else t0) + sd * 0.03
                f0 = _free_run(r, P, (u0, tf), -1)
                f1 = _free_run(r, P, (u1, tf), +1)
                hg = 0 if f0 <= f1 else 1
            return hg, _sweep_fit(o, r, n, hg, sd, u0, u1, t0, t1, P)

        hinge, fit = proposal(side)
        # se l'anta aperta non entra nel vano (es. ripostiglio piccolo), apre dall'altra parte
        if fit < 0.85 and o["kind"] == "porta" and inside[-side]:
            h2, fit2 = proposal(-side)
            if fit2 > fit + 0.05:
                side, hinge = -side, h2
        room_in = side_room.get(side)
        room_out = side_room.get(-side)
        count[o["kind"]] += 1
        o.update(code=f"{pref[o['kind']]}{count[o['kind']]:02d}", leaves=n, side=side, hinge=hinge,
                 room_in=room_in["name"].split(" (")[0] if room_in else "",
                 room_out=room_out["name"].split(" (")[0] if room_out else "esterno",
                 exterior=bool(ext))
    return S["openings"]


def tipo_esteso(o):
    ante = {1: "1 anta", 2: "2 ante", 3: "3 ante"}.get(o.get("leaves", 1), "")
    nome = {"porta": "Porta", "finestra": "Finestra", "portafinestra": "Portafinestra"}[o["kind"]]
    if o["kind"] == "porta" and o.get("exterior"):
        nome = "Porta esterna"
    return f"{nome} {ante}"


def misure_cm(o):
    h = o["head"] - o["sill"]
    return int(round(o["width"] * 100)), int(round(h * 100)), int(round(o["sill"] * 100))


def etichetta(o):
    L, H, D = misure_cm(o)
    n = o.get("leaves", 1)
    s = f"{o.get('code', '')} {n}A {L}x{H}".strip()
    if o["kind"] == "finestra":
        s += f"\\Pdav. {D}"
    return s
