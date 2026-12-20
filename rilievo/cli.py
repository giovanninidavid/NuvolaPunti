"""Uso da riga di comando (anche per elaborazioni in serie).

  python -m rilievo.cli nuvola.xyz [--out cartella] [--scala 100] [--taglio 1.20]
"""
import argparse
import os
import sys
from .pipeline import Project


def main(argv=None):
    ap = argparse.ArgumentParser(description="Nuvola di punti -> DXF (piante, sezioni, prospetti) e IFC")
    ap.add_argument("nuvole", nargs="+", help="file XYZ/TXT/PTS/LAS/LAZ/PLY/E57")
    ap.add_argument("--out", help="cartella di uscita (default: accanto al file)")
    ap.add_argument("--scala", type=int, default=100)
    ap.add_argument("--taglio", type=float, default=1.20, help="quota di taglio della pianta dal pavimento")
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--muro-esterno", type=float, default=0.35)
    ap.add_argument("--solaio", type=float, default=0.30)
    ap.add_argument("--layer", help="file JSON dei layer")
    ap.add_argument("--no-allinea", action="store_true")
    ap.add_argument("--quote-infissi", choices=["interassi", "luci"], default="interassi",
                    help="prima linea delle quote esterne: interassi degli infissi o pieni e vuoti")
    a = ap.parse_args(argv)
    for path in a.nuvole:
        pr = Project(log=print, progress=lambda f, m="": None)
        pr.prm.update(scala=a.scala, quota_taglio=a.taglio, voxel=a.voxel, muro_esterno=a.muro_esterno,
                      solaio=a.solaio, allinea=not a.no_allinea, quote_infissi=a.quote_infissi)
        pr.load(path)
        pr.analyze()
        out = a.out if (a.out and len(a.nuvole) == 1) else os.path.join(a.out or os.path.dirname(os.path.abspath(path)),
                                                                         os.path.splitext(os.path.basename(path))[0] + "_rilievo")
        files = pr.generate(out, layers_path=a.layer)
        print(f"Fatto: {len(files)} file in {out}")


if __name__ == "__main__":
    sys.exit(main())
