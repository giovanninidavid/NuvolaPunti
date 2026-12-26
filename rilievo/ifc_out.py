"""Modello IFC4 (muri, aperture con porte/finestre, solai, vani) per Allplan, Dolmen e altri BIM.

Ogni muro ha: asse (Axis) + corpo estruso (Body), un tipo IfcWallType con strato di materiale
dello spessore del muro (IfcMaterialLayerSetUsage), Pset_WallCommon (IsExternal, LoadBearing) e
Qto_WallBaseQuantities. LoadBearing e' una stima (spessore >= MURO_PORTANTE) da verificare."""
import math
import numpy as np
import ifcopenshell
import ifcopenshell.api as api
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union

from .serramenti import frame, tipo_esteso
from .geometry import wall_rectangles, merge_wall_strips, iter_polys

MURO_PORTANTE = 0.20   # spessore oltre il quale un muro e' considerato portante (stima)
TRAMEZZO_MAX = 0.15


def write_ifc(storeys, prm, path, project_name="Rilievo da nuvola di punti", rotate_deg=0.0):
    f = ifcopenshell.file(schema="IFC4")
    run = lambda _uc, **kw: api.run(_uc, f, **kw)
    proj = run("root.create_entity", ifc_class="IfcProject", name=project_name)
    run("unit.assign_unit", length={"is_metric": True, "raw": "METERS"})
    ctx = run("context.add_context", context_type="Model")
    body = run("context.add_context", context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx)
    axis_ctx = run("context.add_context", context_type="Model", context_identifier="Axis", target_view="GRAPH_VIEW", parent=ctx)
    site = run("root.create_entity", ifc_class="IfcSite", name="Sito")
    bld = run("root.create_entity", ifc_class="IfcBuilding", name="Edificio rilevato")
    run("aggregate.assign_object", relating_object=proj, products=[site])
    run("aggregate.assign_object", relating_object=site, products=[bld])
    for e in (site, bld):
        run("geometry.edit_object_placement", product=e)

    t = math.radians(rotate_deg)
    Rz = np.eye(4)
    Rz[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]

    # Origine locale: con coordinate georeferenziate (grandi) il modello viene portato vicino a 0,0,0;
    # la posizione reale resta nell'IfcMapConversion (Allplan/Dolmen lavorano meglio cosi').
    xy = []
    for S in storeys:
        for g in [S["allw"]] + [r["poly"] for r in S["rooms"]]:
            if not g.is_empty:
                b = g.bounds
                xy += [(b[0], b[1]), (b[2], b[3]), (b[0], b[3]), (b[2], b[1])]
    xy = np.array(xy) @ Rz[:2, :2].T if xy else np.zeros((1, 2))
    z0 = float(storeys[0]["floor"]) if storeys else 0.0
    big = np.abs(xy).max() > 1000.0 or abs(z0) > 20.0
    O = np.array([math.floor(xy[:, 0].min()), math.floor(xy[:, 1].min()), round(z0, 2)]) if big else np.zeros(3)
    Tm = np.eye(4)
    Tm[:3, 3] = -O

    def M(x, y, z, ang=0.0):
        m = np.eye(4)
        c, s = math.cos(ang), math.sin(ang)
        m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        m[:3, 3] = [x, y, z]
        return Tm @ Rz @ m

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

    def qto(el, name, props):
        q = run("pset.add_qto", product=el, name=name)
        run("pset.edit_qto", qto=q, properties={k: float(v) for k, v in props.items()})

    mats = {}

    def material(nome, categoria):
        if nome not in mats:
            mats[nome] = run("material.add_material", name=nome, category=categoria)
        return mats[nome]

    wall_types = {}

    def wall_type(T, portante, presunto):
        if T <= TRAMEZZO_MAX:
            nome, mat = "Tramezzo", material("Tramezzo (da rilievo)", "brick")
        else:
            nome, mat = "Muratura", material("Muratura (da rilievo)", "masonry")
        key = (int(round(T * 100)), nome, presunto)
        if key not in wall_types:
            wt = run("root.create_entity", ifc_class="IfcWallType", predefined_type="STANDARD",
                     name=f"{nome} {key[0]} cm" + (" (presunto)" if presunto else ""))
            ls = run("material.add_material_set", name=f"{nome} {key[0]} cm", set_type="IfcMaterialLayerSet")
            ly = run("material.add_layer", layer_set=ls, material=mat)
            run("material.edit_layer", layer=ly, attributes={"LayerThickness": float(round(T, 3)), "Name": nome})
            run("material.assign_material", products=[wt], type="IfcMaterialLayerSet", material=ls)
            pset(wt, "Pset_WallCommon", {"LoadBearing": bool(portante)})
            wall_types[key] = wt
        return wall_types[key]

    if big:
        run("georeference.add_georeferencing")
        run("georeference.edit_georeferencing",
            projected_crs={"Name": "Coordinate della nuvola di punti", "Description": "Sistema del file di rilievo"},
            coordinate_operation={"Eastings": float(O[0]), "Northings": float(O[1]), "OrthogonalHeight": float(O[2]),
                                  "XAxisAbscissa": 1.0, "XAxisOrdinate": 0.0, "Scale": 1.0})
        pset(site, "Rilievo_Nuvola", {"OrigineX_m": float(O[0]), "OrigineY_m": float(O[1]), "OrigineZ_m": float(O[2])})

    stats = dict(origine=[float(v) for v in O], muri=0, porte=0, finestre=0, vani=0, piani=len(storeys))
    for si, S in enumerate(storeys):
        zf, hs = S["floor"], S["h"]
        sto = run("root.create_entity", ifc_class="IfcBuildingStorey", name=f"Piano {si} ({zf:+.2f})")
        sto.Elevation = float(zf - O[2])
        run("aggregate.assign_object", relating_object=bld, products=[sto])
        place(sto, M(0, 0, zf))
        rooms_in = [r for r in S["rooms"] if not r["outdoor"]]

        def wall_h(rc):
            near = [r["h"] for r in rooms_in if not r.get("stair") and r["poly"].distance(sbox(*rc)) < 0.3]
            return round(float(np.median(near)) if near else hs, 2)

        walls = []
        rect_mis, rect_pres = wall_rectangles([S["walls"], S["assumed"]])
        merged = merge_wall_strips([r + (0,) for r in rect_mis] + [r + (1,) for r in rect_pres], max_thick=prm.get("muro_max", 0.80))
        for rects, presunto in (([m[:4] for m in merged if m[4] == 0], False), ([m[:4] for m in merged if m[4] == 1], True)):
            for rc in rects:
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
                L, T = round(float(L), 3), max(0.01, round(float(T), 2))   # spessore al cm: un tipo per spessore
                portante = presunto or T >= MURO_PORTANTE
                place(el, mat)
                run("geometry.assign_representation", product=el,
                    representation=run("geometry.add_axis_representation", context=axis_ctx, axis=[(0.0, 0.0), (L, 0.0)]))
                run("geometry.assign_representation", product=el, representation=box_rep(L, T, H))
                run("type.assign_type", related_objects=[el], relating_type=wall_type(T, portante, presunto))
                run("spatial.assign_container", relating_structure=sto, products=[el])
                pset(el, "Pset_WallCommon", {"IsExternal": bool(presunto), "LoadBearing": bool(portante)})
                pset(el, "Rilievo_Nuvola", {"SpessoreMisurato": not presunto, "Spessore_m": T, "Altezza_m": H,
                                            "PortanteDaVerificare": True})
                qto(el, "Qto_WallBaseQuantities", {"Length": L, "Width": T, "Height": H,
                                                   "GrossSideArea": L * H, "GrossVolume": L * T * H})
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
            if o.get("code"):
                nm = f"{o['code']} {tipo_esteso(o)}"
            fl = run("root.create_entity", ifc_class="IfcDoor" if isdoor else "IfcWindow", name=nm)
            fl.OverallWidth = float(round(L, 3))
            fl.OverallHeight = float(round(hgt, 3))
            fl.Tag = o.get("code") or None
            n_ante = int(o.get("leaves", 1))
            # sistema locale IFC: y = verso di apertura, origine sulla spalletta sinistra (guardando verso +y)
            u0, u1, t0, t1, P = frame(o)
            sd = o.get("side", 1)
            ey = P(0, sd)
            ex = (ey[1], -ey[0])
            jl = P(u0, (t0 + t1) / 2) if ex == P(1, 0) else P(u1, (t0 + t1) / 2)
            fm = M(jl[0] - 0.03 * ey[0], jl[1] - 0.03 * ey[1], zf + o["sill"], math.atan2(ex[1], ex[0]))
            hinge_u = u0 if o.get("hinge", 0) == 0 else u1
            left = (hinge_u == u0) == (ex == P(1, 0))
            if isdoor:
                fl.PredefinedType = "DOOR"
                fl.OperationType = ("SINGLE_SWING_LEFT" if left else "SINGLE_SWING_RIGHT") if n_ante == 1 else "DOUBLE_DOOR_SINGLE_SWING" \
                    if n_ante == 2 else "USERDEFINED"
                if n_ante > 2:
                    fl.UserDefinedOperationType = f"{n_ante} ante"
            else:
                fl.PredefinedType = "WINDOW"
                fl.PartitioningType = {1: "SINGLE_PANEL", 2: "DOUBLE_PANEL_VERTICAL", 3: "TRIPLE_PANEL_VERTICAL"}[min(n_ante, 3)]
            place(fl, fm)
            run("geometry.assign_representation", product=fl, representation=box_rep(L, 0.06, hgt))
            run("spatial.assign_container", relating_structure=sto, products=[fl])
            run("feature.add_filling", opening=op, element=fl)
            ext = o["kind"] != "porta" or "presunto" in str(el.Name)
            pset(fl, "Pset_DoorCommon" if isdoor else "Pset_WindowCommon", {"IsExternal": bool(ext)})
            run("material.assign_material", products=[fl], type="IfcMaterial", material=material("Serramento (generico)", "wood"))
            pset(fl, "Rilievo_Nuvola", {"Larghezza_m": round(L, 2), "Altezza_m": round(hgt, 2), "Davanzale_m": float(o["sill"]),
                                        "Sigla": o.get("code", ""), "Ante": n_ante, "ApreVerso": o.get("room_in", ""),
                                        "AntePropostaDaVerificare": True,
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
                run("material.assign_material", products=[el], type="IfcMaterial", material=material("Solaio (da rilievo)", "concrete"))
                pset(el, "Pset_SlabCommon", {"LoadBearing": True})
                pset(el, "Rilievo_Nuvola", {"SpessorePresunto": bool(pres), "Spessore_m": round(float(th), 3)})
                qto(el, "Qto_SlabBaseQuantities", {"Depth": th, "GrossArea": g.area, "GrossVolume": g.area * th,
                                                   "Perimeter": g.length})
        for t in S.get("terraces", []):
            sp = run("root.create_entity", ifc_class="IfcSpace", name=t["name"], predefined_type="EXTERNAL")
            sp.LongName = f"Piano {si} - {t['name']} (senza copertura)"
            place(sp, M(0, 0, zf))
            run("geometry.assign_representation", product=sp, representation=extrude_poly(t["poly"], t["z"] - zf, 1.0))
            run("aggregate.assign_object", relating_object=sto, products=[sp])
            pset(sp, "Rilievo_Nuvola", {"Superficie_m2": round(t["area"], 2), "Quota_m": round(t["z"], 2), "Copertura": "nessuna"})
            qto(sp, "Qto_SpaceBaseQuantities", {"NetFloorArea": t["area"], "GrossPerimeter": t["poly"].length})
        for k, q in enumerate(S.get("pillars", []), 1):
            nm = f"Pilastro {k} " + (f"D{q['d'] * 100:.0f}" if q["tondo"] else f"{q['bx'] * 100:.0f}x{q['by'] * 100:.0f}")
            col = run("root.create_entity", ifc_class="IfcColumn", name=nm, predefined_type="COLUMN")
            place(col, M(0, 0, zf))
            run("geometry.assign_representation", product=col, representation=extrude_poly(q["poly"], 0, hs))
            run("spatial.assign_container", relating_structure=sto, products=[col])
            pset(col, "Pset_ColumnCommon", {"LoadBearing": True, "IsExternal": False})
            pset(col, "Rilievo_Nuvola", {"Sezione": "tonda" if q["tondo"] else "rettangolare",
                                         "Dimensioni_cm": nm.split(" ", 2)[2], "Note": "riconosciuto dalla nuvola - verificare"})
            stats["pilastri"] = stats.get("pilastri", 0) + 1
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
            run("geometry.assign_representation", product=sp, representation=extrude_poly(r["poly"], r.get("floor", zf) - zf, r["h"] if not r.get("stair") else hs))
            run("aggregate.assign_object", relating_object=sto, products=[sp])
            pset(sp, "Rilievo_Nuvola", {"Superficie_m2": round(r["area"], 2), "AltezzaNetta_m": round(r["h"], 2)})
            qto(sp, "Qto_SpaceBaseQuantities", {"NetFloorArea": r["area"], "GrossPerimeter": r["poly"].length,
                                                "Height": r["h"], "NetVolume": r["area"] * r["h"]})
            stats["vani"] += 1
    f.write(path)
    return stats
