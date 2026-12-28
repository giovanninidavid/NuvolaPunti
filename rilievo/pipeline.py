"""Flusso completo: lettura -> analisi -> estrazione piani -> disegni DXF / IFC."""
import datetime
import math
import os
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import __version__
from .io_cloud import load_cloud
from .analysis import robust_crop, dominant_angle, refine_angle, rotate_xy, detect_levels, height_profile
from .extraction import extract_storey, fallback_storey, find_terraces
from .serramenti import classify, tipo_esteso, misure_cm, frame
from .dxf_out import leaf_hinges
from .dxf_out import (load_layers, write_plan, write_section, write_facades, auto_sections, ortho_image)
from .ifc_out import write_ifc
from .geometry import iter_polys

def _font(size):
    cands = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    try:
        import matplotlib
        cands.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf"))
    except ImportError:
        pass
    for c in cands:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


DEFAULTS = dict(
    voxel=0.01,            # sfoltimento della nuvola (m)
    scala=100,             # scala di rappresentazione (100 o 50)
    quota_taglio=1.20,     # altezza del piano di taglio della pianta dal pavimento (m)
    muro_esterno=0.35,     # spessore presunto dei muri perimetrali non rilevati (m)
    solaio=0.30,           # spessore presunto dei solai non rilevati (m)
    muro_max=0.80,         # spessore massimo di un muro tra due vani (m)
    porta_min=0.80,        # larghezza sotto cui una strozzatura separa due vani (m)
    vano_min=0.80,         # superficie minima di un vano (m²)
    tolleranza_soffitto=0.40,
    allinea=True,          # raddrizza i muri sugli assi
    coordinate_originali=True,  # riporta i disegni nel sistema della nuvola
    quote_infissi="interassi",  # prima linea delle quote esterne: "interassi" o "luci" (pieni e vuoti)
)


class Project:
    def __init__(self, log=print, progress=lambda f, msg="": None):
        self.log = log
        self.progress = progress
        self.prm = dict(DEFAULTS)
        self.pts = None
        self.rgb = None
        self.info = {}
        self.angle = 0.0
        self.levels = []
        self.storeys = []
        self.sections = []
        self.path = None

    # ---------- 1. lettura e analisi ----------
    def load(self, path, voxel=None):
        self.path = path
        v = voxel or self.prm["voxel"]
        t = time.time()
        self.log(f"Lettura di {os.path.basename(path)} (sfoltimento {v * 100:.1f} cm)...")
        p, c, info = load_cloud(path, v, progress=lambda f: self.progress(0.05 + 0.45 * f, "Lettura nuvola"))
        self.log(f"  punti letti: {info['punti_letti']:,}  dopo sfoltimento: {info['punti_dopo_sfoltimento']:,}  colore: {'sì' if info['colore'] else 'no'}".replace(",", "."))
        self.progress(0.52, "Pulizia")
        p, c = robust_crop(p, c)
        info["punti_utili"] = int(len(p))
        info["tempo_lettura_s"] = round(time.time() - t, 1)
        self.raw_pts, self.rgb, self.info = p, c, info

    def save_reduced(self, path, res=0.02):
        """Salva la nuvola sfoltita (un punto ogni 'res' m) in LAZ compresso, per inviarla o archiviarla."""
        import laspy
        p, c = self.raw_pts, self.rgb
        if p is None:
            raise ValueError("Prima leggere una nuvola.")
        lo = p.min(0)
        k = np.floor((p - lo) / res).astype(np.int64)
        key = (k[:, 0] * 2_000_003 + k[:, 1]) * 2_000_003 + k[:, 2]
        _, idx = np.unique(key, return_index=True)
        q = p[idx]
        hdr = laspy.LasHeader(point_format=2 if c is not None else 0, version="1.2")
        hdr.offsets = np.floor(q.min(0))
        hdr.scales = np.array([0.001, 0.001, 0.001])
        las = laspy.LasData(hdr)
        las.x, las.y, las.z = q[:, 0], q[:, 1], q[:, 2]
        if c is not None:
            cc = c[idx].astype(np.uint16) * 257
            las.red, las.green, las.blue = cc[:, 0], cc[:, 1], cc[:, 2]
        las.write(path)
        mb = os.path.getsize(path) / 1e6
        self.log(f"Nuvola sfoltita a {res * 100:.0f} cm: {len(q):,} punti, {mb:.0f} MB -> {path}".replace(",", "."))
        return dict(path=path, punti=int(len(q)), mb=round(mb, 1))

    def analyze(self, levels=None):
        p = self.raw_pts
        self.progress(0.56, "Rilevamento piani")
        self.levels = levels or detect_levels(p)[0]
        self.profilo = height_profile(p)
        for i, L in enumerate(self.levels):
            nota = "  (soffitto non piano: stimato dal punto piu' alto)" if L.get("soffitto_stimato") else ""
            self.log(f"  piano {i}: pavimento {L['floor']:+.2f}  soffitto {L['ceiling']:+.2f}  (h {L['ceiling'] - L['floor']:.2f}){nota}")
        self.progress(0.6, "Orientamento muri")
        L0 = self.levels[0]
        self.angle = 0.0
        if self.prm["allinea"]:
            a = dominant_angle(p, L0["floor"] + 1.0, L0["floor"] + 1.6)
            a = refine_angle(p, L0["floor"] + 0.5, L0["floor"] + 2.0, a)
            self.angle = 0.0 if abs(a) < 0.02 else a
        self.log(f"  rotazione dei muri rispetto agli assi: {self.angle:.2f}°")
        self.pts = rotate_xy(p, -self.angle)
        self.extract()

    def extract(self):
        prm = dict(door_split=self.prm["porta_min"], min_room_area=self.prm["vano_min"], max_wall=self.prm["muro_max"],
                   ext_wall=self.prm["muro_esterno"], ceil_band=self.prm["tolleranza_soffitto"])
        self.storeys = []
        n = len(self.levels)
        for i, L in enumerate(self.levels):
            self.progress(0.62 + 0.3 * i / n, f"Estrazione piano {i}")
            top = self.levels[i + 1]["floor"] - 0.05 if i + 1 < n else L["ceiling"] + 4.0
            self.log(f"Piano {i}:")
            try:
                S = extract_storey(self.pts, L, top, prm, log=self.log,
                                   top_ceil=(self.levels[i + 1]["floor"] + 0.40) if i + 1 < n else None)
                S["index"] = i
                classify(S)
                S["terraces"] = []
                if self.storeys and self.storeys[-1]["rooms"]:
                    try:
                        zf = L["floor"]
                        Pt = self.pts[(self.pts[:, 2] > zf - 0.3) & (self.pts[:, 2] < zf + 6.5)]
                        S["terraces"] = find_terraces(Pt, zf, S["rooms"], self.storeys[-1]["rooms"])
                    except Exception as e:  # noqa - le terrazze sono un di più
                        self.log(f"  terrazze non cercate: {e}")
                    for t in S["terraces"]:
                        self.log(f"  {t['name']}: {t['area']:.1f} m² a quota {t['z']:+.2f}")
                self.storeys.append(S)
            except ValueError as e:
                # il piano non si perde: pianta di base dalla sezione della nuvola, da completare a mano
                try:
                    S = fallback_storey(self.pts, L, top, cut=self.prm["quota_taglio"], reason=str(e))
                    S["index"] = i
                    self.storeys.append(S)
                    self.log(f"  piano {i}: vani non riconosciuti ({e}) -> pianta di base dalla sezione della nuvola")
                except ValueError as e2:
                    self.log(f"  piano {i} saltato: {e2}")
        if not self.storeys:
            raise RuntimeError("Nessun piano estratto. Controllare le quote di pavimento e soffitto.")
        if not self.sections:
            self.sections = auto_sections(self.storeys)
        self.progress(0.95, "Anteprima")

    # ---------- 2. anteprima per l'interfaccia ----------
    def preview(self, out_png, storey=0, max_px=1600):
        S = self.storeys[storey]
        from shapely.ops import unary_union
        env = unary_union([s["allw"] for s in self.storeys] + [r["poly"] for s in self.storeys for r in s["rooms"]])
        bx = env.bounds
        x0, y0, x1, y1 = bx[0] - 1.5, bx[1] - 1.5, bx[2] + 1.5, bx[3] + 1.5
        res = max(0.01, max(x1 - x0, y1 - y0) / max_px)
        zf = S["floor"]
        m = (self.pts[:, 2] > zf - 0.1) & (self.pts[:, 2] < zf + min(2.3, S["h"] - 0.3))
        img, Wp, Hp = ortho_image(self.pts[m, 0], self.pts[m, 1], -self.pts[m, 2], None if self.rgb is None else self.rgb[m],
                                  res, x0, x1, y0, y1)
        im = Image.fromarray(img).convert("RGB")
        im = Image.blend(im, Image.new("RGB", im.size, "white"), 0.45)
        dr = ImageDraw.Draw(im, "RGBA")
        tp = lambda x, y: ((x - x0) / res, (y1 - y) / res)
        def fill(geom, rgba):
            # riempimento che rispetta i fori (vani racchiusi dai muri)
            mk = Image.new("L", im.size, 0)
            md = ImageDraw.Draw(mk)
            for g in iter_polys(geom):
                md.polygon([tp(*c) for c in g.exterior.coords], fill=rgba[3])
                for h in g.interiors:
                    md.polygon([tp(*c) for c in h.coords], fill=0)
            im.paste(Image.new("RGB", im.size, rgba[:3]), (0, 0), mk)
        fill(S["walls"], (60, 60, 60, 230))
        fill(S["assumed"], (245, 150, 40, 170))
        for q in S.get("pillars", []):
            fill(q["poly"], (20, 20, 20, 255))
        for t in S.get("terraces", []):
            fill(t["poly"], (60, 170, 90, 60))
        dr = ImageDraw.Draw(im, "RGBA")
        for r in S["rooms"]:
            dr.line([tp(*c) for c in r["poly"].exterior.coords], fill=(0, 150, 60, 255) if r["outdoor"] else (30, 80, 220, 255), width=2)
        for o in S["openings"]:
            xa, ya, xb, yb = o["rect"].bounds
            col = (0, 170, 220, 220) if o["kind"] == "finestra" else (220, 40, 40, 220)
            dr.rectangle([tp(xa, yb), tp(xb, ya)], fill=col)
            u0, u1, t0, t1, P = frame(o)
            sd = o.get("side", 1)
            tf = t1 if sd == 1 else t0
            for uh, d, lw in leaf_hinges(o, u0, u1):
                arc = [tp(*P(uh + d * lw * math.cos(a), tf + sd * lw * math.sin(a))) for a in np.linspace(0, math.pi / 2, 16)]
                dr.line(arc, fill=col[:3] + (200,), width=1)
                dr.line([tp(*P(uh, tf)), tp(*P(uh, tf + sd * lw))], fill=col[:3] + (255,), width=2)
        font = _font(14)
        fs = _font(11)
        for o in S["openings"]:
            if o.get("code"):
                u0, u1, t0, t1, P = frame(o)
                sd = o.get("side", 1)
                c = P((u0 + u1) / 2, (t0 if sd == 1 else t1) - sd * 0.18)
                dr.text(tp(*c), o["code"], fill=(120, 0, 0, 255), font=fs, anchor="mm")
        for r in S["rooms"]:
            c = r["poly"].representative_point()
            dr.text(tp(c.x, c.y), f"{r['name'].split(' (')[0]}\n{r['area']:.1f} m²", fill=(0, 0, 0, 255), font=font, anchor="mm", align="center")
        for t in S.get("terraces", []):
            c = t["poly"].representative_point()
            dr.text(tp(c.x, c.y), f"{t['name']}\n{t['area']:.1f} m²", fill=(0, 100, 40, 255), font=font, anchor="mm", align="center")
        im.save(out_png)
        return dict(x0=x0, y0=y1, res=res, w=im.size[0], h=im.size[1])

    def summary(self):
        out = []
        for S in self.storeys:
            out.append(dict(
                piano=S["index"], pavimento=round(S["floor"], 3), altezza=round(S["h"], 2),
                vani=[dict(nome=r["name"], superficie=round(r["area"], 2), h=round(r["h"], 2), esterno=r["outdoor"]) for r in S["rooms"]]
                     + [dict(nome=f"{t['name']} (quota {t['z']:+.2f})", superficie=round(t["area"], 2), h=0, esterno=True) for t in S.get("terraces", [])],
                aperture=[dict(sigla=o.get("code", ""), tipo=o["kind"], descrizione=tipo_esteso(o), ante=o.get("leaves", 1),
                               larghezza=o["width"], altezza=round(o["head"] - o["sill"], 2), davanzale=o["sill"],
                               apre_verso=o.get("room_in", ""), origine=o.get("source", "")) for o in S["openings"]],
                passaggi=len(S["passages"]),
                pilastri=len(S.get("pillars", [])),
                avviso=("Vani non riconosciuti: pianta di base (muri dalla sezione della nuvola e ortofoto), "
                        "da completare a mano. Provare a correggere le quote di questo piano." if S.get("parziale") else "")))
        return out

    # ---------- 3. generazione elaborati ----------
    def generate(self, out_dir, outputs=("piante", "sezioni", "prospetti", "ifc"), layers_path=None, side_names=None,
                 piani=None):
        """piani: indici dei piani da esportare (None = tutti)."""
        tutti = self.storeys
        if piani is not None:
            scelti = [S for S in tutti if S["index"] in set(int(i) for i in piani)]
            if not scelti:
                raise ValueError("Nessun piano selezionato da esportare.")
            self.storeys = scelti
            self.log("  piani esportati: " + ", ".join(str(S["index"]) for S in scelti))
        try:
            return self._generate(out_dir, outputs, layers_path, side_names)
        finally:
            self.storeys = tutti

    def _generate(self, out_dir, outputs, layers_path, side_names):
        os.makedirs(out_dir, exist_ok=True)
        layers = load_layers(layers_path)
        rot = self.angle if (self.prm["coordinate_originali"] and abs(self.angle) > 1e-9) else 0.0
        files = []
        steps = len(outputs)
        k = 0
        if "piante" in outputs:
            for S in self.storeys:
                fn = f"pianta_piano{S['index']}.dxf"
                self.progress(0.05 + 0.9 * k / steps, f"Pianta piano {S['index']}")
                write_plan(S, self.pts, self.rgb, self.sections if S["index"] == self.storeys[0]["index"] else self.sections,
                           layers, self.prm, out_dir, fn, f"PIANTA PIANO {S['index']}", rotate_deg=rot)
                files.append(fn)
                self.log(f"  scritto {fn}")
            k += 1
        if "sezioni" in outputs:
            for sec in self.sections:
                fn = f"sezione_{sec['name']}{sec['name']}.dxf"
                self.progress(0.05 + 0.9 * k / steps, f"Sezione {sec['name']}")
                write_section(sec, self.storeys, self.pts, self.rgb, layers, self.prm, out_dir, fn)
                files.append(fn)
                self.log(f"  scritto {fn}")
            k += 1
        if "prospetti" in outputs:
            self.progress(0.05 + 0.9 * k / steps, "Prospetti")
            made = write_facades(self.storeys, self.pts, self.rgb, layers, self.prm, out_dir, "prospetti.dxf", side_names or {})
            if made:
                files.append("prospetti.dxf")
                self.log(f"  scritto prospetti.dxf ({', '.join(made)})")
            else:
                self.log("  prospetti: nessun fronte esterno rilevato nella nuvola")
            k += 1
        if "ifc" in outputs:
            self.progress(0.05 + 0.9 * k / steps, "Modello IFC")
            st = write_ifc(self.storeys, self.prm, os.path.join(out_dir, "modello.ifc"), rotate_deg=rot)
            self.ifc_origin = st.get("origine")
            files.append("modello.ifc")
            self.log(f"  scritto modello.ifc: {st['muri']} muri, {st['porte']} porte, {st['finestre']} finestre, {st['vani']} vani"
                     + (f", {st['pilastri']} pilastri" if st.get("pilastri") else ""))
        if any(S["openings"] for S in self.storeys):
            self.write_abaco(os.path.join(out_dir, "abaco_serramenti.csv"))
            files.append("abaco_serramenti.csv")
        for S in self.storeys:
            pv = f"anteprima_piano{S['index']}.png"
            self.preview(os.path.join(out_dir, pv), self.storeys.index(S), max_px=2400)
        self.write_readme(out_dir, files, rot)
        self.progress(1.0, "Completato")
        return files

    def write_abaco(self, path):
        """Abaco serramenti per Excel (separatore ';', misure in cm)."""
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Piano", "Sigla", "Tipo", "Ante", "Larghezza (cm)", "Altezza (cm)", "Davanzale (cm)",
                        "Apre verso", "Dall'altro lato", "Rilevata da", "Note"])
            for S in self.storeys:
                for o in sorted(S["openings"], key=lambda o: o.get("code", "")):
                    L, H, D = misure_cm(o)
                    w.writerow([S["index"], o.get("code", ""), tipo_esteso(o), o.get("leaves", 1), L, H,
                                D if o["kind"] == "finestra" else "", o.get("room_in", ""), o.get("room_out", ""),
                                "facciata" if o.get("source") == "facciata" else "interno",
                                "ante e verso proposti: verificare" + ("" if o.get("source") == "facciata" else "; misure da verificare")])

    def write_readme(self, out_dir, files, rot):
        L = []
        L.append("RILIEVO DA NUVOLA DI PUNTI - ELABORATI AUTOMATICI")
        L.append("=" * 50)
        L.append(f"Generato il {datetime.datetime.now():%d/%m/%Y %H:%M} con RilievoApp {__version__}")
        L.append(f"Nuvola: {self.info.get('file')}  - punti letti {self.info.get('punti_letti', 0):,}, utilizzati {self.info.get('punti_utili', 0):,}".replace(",", "."))
        L.append(f"Scala: 1:{self.prm['scala']}   Quota di taglio piante: {self.prm['quota_taglio']:.2f} m dal pavimento")
        L.append(f"Rotazione muri rilevata: {self.angle:.2f}°  ->  disegni {'nel sistema di coordinate della nuvola' if rot else 'allineati agli assi'}")
        L.append("")
        L.append("FILE")
        for fn in files:
            L.append(f"  {fn}")
        L.append("  *_ortofoto.png = immagini ortogonali a 1 cm/pixel, richiamate dai DXF: tenerle nella stessa cartella")
        L.append("")
        for S in self.storeys:
            L.append(f"PIANO {S['index']}  (pavimento {S['floor']:+.2f}, altezza tipica {S['h']:.2f} m)")
            for r in S["rooms"]:
                L.append(f"  {r['name']:<40} S = {r['area']:7.2f} m²   h = {r['h']:.2f} m")
            for t in S.get("terraces", []):
                L.append(f"  {t['name']:<40} S = {t['area']:7.2f} m²   quota {t['z']:+.2f} (senza copertura)")
            for k, q in enumerate(S.get("pillars", []), 1):
                dim = f"Ø {q['d'] * 100:.0f} cm" if q["tondo"] else f"{q['bx'] * 100:.0f} x {q['by'] * 100:.0f} cm"
                L.append(f"  Pil.{k:<3} Pilastro {'tondo' if q['tondo'] else 'rettangolare':<14} {dim:<14} (riconosciuto dalla nuvola - verificare)")
            for o in S["openings"]:
                L.append(f"  {o.get('code', ''):<5} {tipo_esteso(o):<26} L = {o['width']:.2f}  H = {o['head'] - o['sill']:.2f}  dav. = {o['sill']:.2f}  "
                         f"apre verso: {o.get('room_in') or '-'}  "
                         f"({'letta in facciata' if o.get('source') == 'facciata' else 'rilevata dall interno - verificare'})")
            L.append("")
        if "modello.ifc" in files:
            L.append("MODELLO IFC (Allplan, Dolmen e altri BIM)")
            L.append("  - Muri con asse e tipo (es. 'Muratura 30 cm', 'Tramezzo 10 cm') con strato di materiale dello spessore.")
            L.append("  - Muri 'portanti' (LoadBearing): STIMA in base allo spessore (>= 20 cm) e ai muri perimetrali: da verificare.")
            L.append("  - Quantita' IFC: lunghezze, superfici e volumi di muri, solai e vani.")
            o = getattr(self, "ifc_origin", None)
            if o and any(abs(v) > 0 for v in o):
                L.append(f"  - Coordinate grandi (georeferenziate): il modello IFC e' spostato vicino all'origine.")
                L.append(f"    Punto 0,0,0 del modello = X {o[0]:.2f}  Y {o[1]:.2f}  Z {o[2]:.2f} della nuvola")
                L.append("    (salvato anche nell'IFC come IfcMapConversion). I DXF restano nelle coordinate della nuvola.")
            L.append("")
        L.append("COSA VERIFICARE")
        L.append("  - Layer muri/solai PRESUNTI (arancio): spessori non rilevati, impostati a "
                 f"{self.prm['muro_esterno']:.2f} m (muri) e {self.prm['solaio']:.2f} m (solai).")
        L.append("  - Aperture rilevate dall'interno: posizione e dimensioni da controllare sull'ortofoto o sulla nuvola.")
        L.append("  - Serramenti: numero di ante, verso di apertura e lato cerniera sono PROPOSTI dall'app (regole tipiche):")
        L.append("    controllarli in sopralluogo. Abaco completo in abaco_serramenti.csv (si apre con Excel).")
        L.append("  - Nomi dei vani generici: assegnare la destinazione d'uso.")
        L.append("  - DWG: aprire i DXF in AutoCAD e 'Salva con nome' DWG, oppure ODA File Converter.")
        with open(os.path.join(out_dir, "LEGGIMI.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")
