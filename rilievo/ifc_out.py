"""Modello IFC4 (muri, aperture con porte/finestre, solai, vani) per Allplan e altri BIM."""
import math
import numpy as np
import ifcopenshell
import ifcopenshell.api as api
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union

from .geometry import rectangles, iter_polys


def write_ifc(storeys, prm, path, project_name="Rilievo da nuvola di punti", rotate_deg=0.0):
    f = ifcopenshell.file(schema="IFC4")
    run = lambda _uc, **kw: api.run(_uc, f, **kw)
    proj = run("root.create_entity", ifc_class="IfcProject", name=project_name)
    run("unit.assign_unit", length={"is_metric": True, "raw": "METERS"})
    ctx = run("context.add_context", context_type="Model")
    body = run("context.add_context", context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx)
    site = run("root.create_entity", ifc_class="IfcSite", name="Sito")
    bld = run("root.create_entity", ifc_class="IfcBuilding", name="Edificio rilevato")
    run("aggregate.assign_object", relating_object=proj, products=[site])
    run("aggregate.assign_object", relating_object=site, products=[bld])
    for e in (site, bld):
        run("geometry.edit_object_placement", product=e)

    t = math.radians(rotate_deg)
    Rz = np.eye(4)
    Rz[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]

    def M(x, y, z, ang=0.0):
        m = np.eye(4)
        c, s = math.cos(ang), math.sin(ang)
        m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        m[:3, 3] = [x, y, z]
        return Rz @ m

    def place(el, mat):
        run("geometry.edit_object_placement", product=el, matrix=mat, is_si=True)

    def box_rep(L, T, H):
        return run("geometry.add_wall_representation", context=body, length=float(L), height=float(H), thickness=float(T))

    def extrude_poly(poly, z0, H):
        pts = [f.createIfcCartesianPoint((float(x), float(y))) for x, y in list(poly.exterior.coords)]
        prof = f.createIfcArbitraryClosedProfileDef("AREA", None, f.createIfcPolyline(pts))
        solid = f.createIfcExtrudedAreaSolid(prof, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, float(z0)))),
                                             f.createIfcDirection((0.0, 0.0, 1.0)), float(H))
        return f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])

    def pset(el, name, props):
        ps = run("pset.add_pset", product=el, name=name)
        run("pset.edit_pset", pset=ps, properties=props)

    stats = dict(muri=0, porte=0, finestre=0, vani=0, piani=len(storeys))
    for si, S in enumerate(storeys):
        zf, hs = S["floor"], S["h"]
        sto = run("root.create_entity", ifc_class="IfcBuildingStorey", name=f"Piano {si} ({zf:+.2f})")
        sto.Elevation = float(zf)
        run("aggregate.assign_object", relating_object=bld, products=[sto])
        place(sto, M(0, 0, zf))
        rooms_in = [r for r in S["rooms"] if not r["outdoor"]]

        def wall_h(rc):
            near = [r["h"] for r in rooms_in if not r.get("stair") and r["poly"].distance(sbox(*rc)) < 0.3]
            return round(float(np.median(near)) if near else hs, 2)

        walls = []
        for geom, presunto in ((S["walls"], False), (S["assumed"], True)):
            for rc in rectangles(geom):
                x0, y0, x1, y1 = rc
                w, h = x1 - x0, y1 - y0
                if max(w, h) < 0.05:
                    continue
                H = wall_h(rc)
                stats["muri"] += 1
                el = run("root.create_entity", ifc_class="IfcWall",
                         name=f"Muro {stats['muri']:03d}" + (" (spessore presunto)" if presunto else ""), predefined_type="STANDARD")
                if w >= h:
                    L, T, mat = w, h, M(x0, y0, zf)
                else:
                    L, T, mat = h, w, M(x1, y0, zf, math.pi / 2)
                place(el, mat)
                run("geometry.assign_representation", product=el, representation=box_rep(L, T, H))
                run("spatial.assign_container", relating_structure=sto, products=[el])
                pset(el, "Pset_WallCommon", {"IsExternal": bool(presunto)})
                pset(el, "Rilievo_Nuvola", {"SpessoreMisurato": not presunto, "Spessore_m": round(T, 3), "Altezza_m": H})
                walls.append((sbox(*rc), el, w >= h, rc))

        for o in S["openings"]:
            hosts = [t_ for t_ in walls if t_[0].intersects(o["rect"]) and t_[0].intersection(o["rect"]).area > 0.003]
            if not hosts:
                continue
            g, el, hz, rc = max(hosts, key=lambda t_: t_[0].intersection(o["rect"]).area)
            xa, ya, xb, yb = o["rect"].bounds
            x0, y0, x1, y1 = rc
            hgt = max(0.3, o["head"] - o["sill"])
            if hz:
                L, T, mat = xb - xa, (y1 - y0) + 0.04, M(xa, y0 - 0.02, zf + o["sill"])
                fm = M(xa, (y0 + y1) / 2 - 0.03, zf + o["sill"])
            else:
                L, T, mat = yb - ya, (x1 - x0) + 0.04, M(x1 + 0.02, ya, zf + o["sill"], math.pi / 2)
                fm = M((x0 + x1) / 2 + 0.03, ya, zf + o["sill"], math.pi / 2)
            op = run("root.create_entity", ifc_class="IfcOpeningElement", name="Apertura")
            place(op, mat)
            run("geometry.assign_representation", product=op, representation=box_rep(L, T, hgt))
            run("feature.add_feature", feature=op, element=el)
            isdoor = o["kind"] != "finestra"
            if isdoor:
                stats["porte"] += 1
                nm = f"{'Portafinestra' if o['kind'] == 'portafinestra' else 'Porta'} {stats['porte']:02d}"
            else:
                stats["finestre"] += 1
                nm = f"Finestra {stats['finestre']:02d}"
            fl = run("root.create_entity", ifc_class="IfcDoor" if isdoor else "IfcWindow", name=nm)
            fl.OverallWidth = float(round(L, 3))
            fl.OverallHeight = float(round(hgt, 3))
            place(fl, fm)
            run("geometry.assign_representation", product=fl, representation=box_rep(L, 0.06, hgt))
            run("spatial.assign_container", relating_structure=sto, products=[fl])
            run("feature.add_filling", opening=op, element=fl)
            pset(fl, "Rilievo_Nuvola", {"Larghezza_m": round(L, 2), "Altezza_m": round(hgt, 2), "Davanzale_m": float(o["sill"]),
                                        "Origine": o.get("source", ""), "DaVerificare": o.get("source") != "facciata"})

        # solai: inferiore presunto al piano 0; superiore misurato se esiste il piano sopra
        env = unary_union([S["allw"]] + [r["poly"] for r in rooms_in]).buffer(0.001, join_style=2)
        for g in iter_polys(env):
            g = Polygon(g.exterior)
            slabs = []
            if si == 0:
                slabs.append((f"Solaio a terra / inferiore (spessore presunto {prm['solaio']:.2f})", -prm["solaio"], prm["solaio"], True))
            if si + 1 < len(storeys):
                th = storeys[si + 1]["floor"] - (zf + hs)
                if th > 0.03:
                    slabs.append((f"Solaio interpiano (spessore misurato {th:.2f})", hs, th, False))
            else:
                slabs.append((f"Solaio superiore (spessore presunto {prm['solaio']:.2f})", hs, prm["solaio"], True))
            for nm, z0, th, pres in slabs:
                el = run("root.create_entity", ifc_class="IfcSlab", name=nm, predefined_type="FLOOR" if z0 < 0.5 else "ROOF" if pres and si + 1 == len(storeys) else "FLOOR")
                place(el, M(0, 0, zf))
                run("geometry.assign_representation", product=el, representation=extrude_poly(g, z0, th))
                run("spatial.assign_container", relating_structure=sto, products=[el])
                pset(el, "Rilievo_Nuvola", {"SpessorePresunto": bool(pres), "Spessore_m": round(float(th), 3)})
        for r in S["rooms"]:
            if r["outdoor"]:
                el = run("root.create_entity", ifc_class="IfcSlab", name=f"Soletta {r['name']} (spessore presunto 0.20)", predefined_type="FLOOR")
                place(el, M(0, 0, zf))
                run("geometry.assign_representation", product=el, representation=extrude_poly(r["poly"], -0.20, 0.20))
                run("spatial.assign_container", relating_structure=sto, products=[el])
            sp = run("root.create_entity", ifc_class="IfcSpace", name=r["name"].split(" (")[0],
                     predefined_type="EXTERNAL" if r["outdoor"] else "INTERNAL")
            sp.LongName = f"Piano {si} - {r['name']}"
            place(sp, M(0, 0, zf))
            run("geometry.assign_representation", product=sp, representation=extrude_poly(r["poly"], 0, r["h"] if not r.get("stair") else hs))
            run("aggregate.assign_object", relating_object=sto, products=[sp])
            pset(sp, "Rilievo_Nuvola", {"Superficie_m2": round(r["area"], 2), "AltezzaNetta_m": round(r["h"], 2)})
            stats["vani"] += 1
    f.write(path)
    return stats
