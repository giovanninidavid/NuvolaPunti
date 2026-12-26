"""Interfaccia locale: server su 127.0.0.1, si usa dal browser. Nessun dato esce dal computer."""
import json
import os
import numpy as np
import platform
import subprocess
import sys
import threading
import time
import traceback
import webbrowser

from flask import Flask, jsonify, request, send_file, send_from_directory

from . import __version__
from .pipeline import Project, DEFAULTS
from .dxf_out import auto_sections, DEFAULT_LAYERS
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
PREFS = os.path.join(os.path.expanduser("~"), ".rilievoapp.json")
app = Flask(__name__, static_folder=os.path.join(HERE, "static"))

STATE = dict(project=None, job=None, log=[], progress=0.0, step="", error=None, busy=False, stage="iniziale",
             previews={}, files=[], out_dir=None)
LOCK = threading.Lock()


def log(msg):
    STATE["log"].append(msg)
    STATE["log"] = STATE["log"][-400:]


def progress(f, msg=""):
    STATE["progress"] = float(f)
    if msg:
        STATE["step"] = msg


def run_job(fn, stage_ok):
    def target():
        try:
            fn()
            STATE["stage"] = stage_ok
        except Exception as e:  # noqa
            STATE["error"] = str(e)
            log("ERRORE: " + str(e))
            log(traceback.format_exc(limit=3))
        finally:
            STATE["busy"] = False
    if STATE["busy"]:
        return False
    STATE.update(busy=True, error=None, progress=0.0, step="")
    threading.Thread(target=target, daemon=True).start()
    return True


def load_prefs():
    try:
        with open(PREFS) as f:
            return json.load(f)
    except Exception:
        return {}


def save_prefs(d):
    try:
        p = load_prefs()
        p.update(d)
        with open(PREFS, "w") as f:
            json.dump(p, f, indent=1)
    except Exception:
        pass


def make_previews():
    pr = STATE["project"]
    out = os.path.join(os.path.expanduser("~"), ".rilievoapp_cache")
    os.makedirs(out, exist_ok=True)
    STATE["previews"] = {}
    for k, S in enumerate(pr.storeys):
        fn = os.path.join(out, f"anteprima_{k}.png")
        meta = pr.preview(fn, k)
        meta["file"] = fn
        meta["t"] = time.time()
        STATE["previews"][k] = meta


def bounds(pr):
    env = unary_union([s["allw"] for s in pr.storeys] + [r["poly"] for s in pr.storeys for r in s["rooms"]])
    return env.bounds


# ------------------------------------------------------------------ API
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


def last_update():
    """Avviso 'aggiornata' se l'ultimo aggiornamento risale a meno di 3 giorni."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("agg", os.path.join(os.path.dirname(HERE), "aggiorna.py"))
        agg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agg)
        p = os.path.join(agg.data_dir(), "ultimo_aggiornamento.json")
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < 3 * 86400:
            with open(p) as f:
                return json.load(f)
    except Exception:
        pass
    return None


@app.get("/api/info")
def info():
    return jsonify(app="RilievoApp", version=__version__, defaults=DEFAULTS, prefs=load_prefs(), layer_file=DEFAULT_LAYERS, aggiornamento=last_update())


@app.post("/api/scegli")
def scegli():
    """Apre la finestra di sistema per scegliere un file o una cartella."""
    kind = request.json.get("tipo", "file")
    path = ""
    try:
        if platform.system() == "Darwin":
            script = ('POSIX path of (choose file with prompt "Scegli la nuvola di punti")' if kind == "file"
                      else 'POSIX path of (choose folder with prompt "Scegli la cartella di destinazione")')
            r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
            path = r.stdout.strip()
        else:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = (filedialog.askopenfilename(title="Scegli la nuvola di punti",
                                               filetypes=[("Nuvole di punti", "*.xyz *.txt *.pts *.csv *.las *.laz *.ply *.e57"), ("Tutti", "*.*")])
                    if kind == "file" else filedialog.askdirectory(title="Scegli la cartella di destinazione"))
            root.destroy()
    except Exception as e:  # noqa
        return jsonify(ok=False, errore=str(e))
    return jsonify(ok=bool(path), path=path)


@app.post("/api/analizza")
def analizza():
    d = request.json
    path = d.get("path", "").strip()
    if not os.path.isfile(path):
        return jsonify(ok=False, errore="File non trovato: " + path)
    STATE["log"] = []
    pr = Project(log=log, progress=progress)
    pr.prm.update({k: v for k, v in d.get("parametri", {}).items() if k in DEFAULTS})
    STATE["project"] = pr
    save_prefs(dict(ultimo_file=path, parametri=d.get("parametri", {})))

    def job():
        pr.load(path)
        pr.analyze()
        make_previews()
        progress(1.0, "Analisi completata")
    ok = run_job(job, "analizzato")
    return jsonify(ok=ok)


@app.post("/api/ricalcola")
def ricalcola():
    pr = STATE["project"]
    if pr is None or pr.pts is None:
        return jsonify(ok=False, errore="Prima analizzare una nuvola.")
    d = request.json
    pr.prm.update({k: v for k, v in d.get("parametri", {}).items() if k in DEFAULTS})
    levels = d.get("piani")
    reset_angle = d.get("allinea") is not None and bool(d.get("allinea")) != pr.prm["allinea"]

    def job():
        if levels:
            lv = sorted((dict(floor=float(l["floor"]), ceiling=float(l["ceiling"])) for l in levels),
                        key=lambda l: l["floor"])
            for l in lv:
                if l["ceiling"] <= l["floor"] + 1.0:
                    raise ValueError(f"Piano a {l['floor']:+.2f}: il soffitto deve stare almeno 1 m sopra il pavimento.")
            pr.levels = lv
        pr.sections = []
        if reset_angle:
            pr.prm["allinea"] = bool(d.get("allinea"))
            pr.analyze(levels=pr.levels)
        else:
            pr.extract()
        make_previews()
        progress(1.0, "Ricalcolo completato")
    return jsonify(ok=run_job(job, "analizzato"))


@app.get("/api/stato")
def stato():
    return jsonify(busy=STATE["busy"], progress=STATE["progress"], step=STATE["step"], error=STATE["error"],
                   stage=STATE["stage"], log=STATE["log"][-60:])


@app.get("/api/risultato")
def risultato():
    pr = STATE["project"]
    if pr is None or not pr.storeys:
        return jsonify(ok=False)
    return jsonify(ok=True, info=pr.info, angolo=pr.angle, piani=pr.levels, riepilogo=pr.summary(),
                   profilo=getattr(pr, "profilo", None),
                   sezioni=pr.sections, anteprime={k: {kk: vv for kk, vv in v.items() if kk != "file"} for k, v in STATE["previews"].items()},
                   limiti=bounds(pr), parametri=pr.prm,
                   cartella_suggerita=os.path.splitext(pr.path)[0] + "_rilievo")


@app.get("/api/anteprima/<int:k>")
def anteprima(k):
    m = STATE["previews"].get(k)
    if not m:
        return ("", 404)
    return send_file(m["file"], mimetype="image/png", max_age=0)


@app.post("/api/sezioni")
def sezioni():
    pr = STATE["project"]
    secs = request.json.get("sezioni", [])
    b = bounds(pr)
    out = []
    for s in secs:
        ax_ = s["axis"]
        lo, hi = (b[0] - 0.8, b[2] + 0.8) if ax_ == "y" else (b[1] - 0.8, b[3] + 0.8)
        out.append(dict(name=str(s["name"])[:3].upper(), axis=ax_, val=float(s["val"]), lo=lo, hi=hi, look=1 if s.get("look", 1) > 0 else -1))
    pr.sections = out
    return jsonify(ok=True, sezioni=out)


@app.post("/api/genera")
def genera():
    pr = STATE["project"]
    if pr is None or not pr.storeys:
        return jsonify(ok=False, errore="Prima analizzare una nuvola.")
    d = request.json
    out_dir = d.get("cartella") or (os.path.splitext(pr.path)[0] + "_rilievo")
    pr.prm.update({k: v for k, v in d.get("parametri", {}).items() if k in DEFAULTS})
    outputs = d.get("elaborati") or ["piante", "sezioni", "prospetti", "ifc"]
    names = d.get("nomi_lati") or {}
    layers = d.get("file_layer") or None
    save_prefs(dict(parametri=d.get("parametri", {}), nomi_lati=names, file_layer=layers or ""))
    STATE["out_dir"] = out_dir

    def job():
        log(f"Generazione elaborati in {out_dir}")
        STATE["files"] = pr.generate(out_dir, outputs=outputs, layers_path=layers, side_names=names,
                                     piani=d.get("piani"))
        log("Completato.")
    return jsonify(ok=run_job(job, "generato"), cartella=out_dir)


@app.get("/api/file")
def files():
    return jsonify(cartella=STATE["out_dir"], file=STATE["files"])


@app.get("/api/nuvola3d")
def nuvola3d():
    """Nuvola sfoltita per la vista 3D: int32 n, float32 xyz (relativi a 'origine'), uint8 rgb."""
    pr = STATE["project"]
    if pr is None or getattr(pr, "pts", None) is None:
        return jsonify(ok=False), 404
    n_max = int(request.args.get("n", 600_000))
    p = pr.pts
    idx = np.random.default_rng(0).choice(len(p), n_max, replace=False) if len(p) > n_max else np.arange(len(p))
    q = p[idx]
    o = np.floor(q.mean(0))
    xyz = (q - o).astype(np.float32)
    if pr.rgb is not None:
        rgb = pr.rgb[idx].astype(np.uint8)
    else:  # senza colore: grigio secondo la quota
        z = q[:, 2]
        g = (80 + 150 * (z - z.min()) / max(np.ptp(z), 1e-6)).astype(np.uint8)
        rgb = np.c_[g, g, g]
    body = np.array([len(q)], np.int32).tobytes() + xyz.tobytes() + rgb.tobytes()
    resp = app.response_class(body, mimetype="application/octet-stream")
    resp.headers["X-Origine"] = ",".join(f"{v:.3f}" for v in o)
    return resp


@app.post("/api/salva_nuvola")
def salva_nuvola():
    pr = STATE["project"]
    if pr is None or getattr(pr, "raw_pts", None) is None:
        return jsonify(ok=False, errore="Prima analizzare una nuvola.")
    d = request.json or {}
    res = float(d.get("risoluzione", 0.02))
    base = os.path.splitext(pr.path)[0]
    path = d.get("path") or f"{base}_sfoltita_{res * 100:.0f}cm.laz"
    STATE["salvata"] = None

    def job():
        try:
            r = pr.save_reduced(path, res)
        except OSError as e:
            # cartella non scrivibile (disco esterno, cartella sincronizzata...): si salva sulla Scrivania
            alt = os.path.join(os.path.expanduser("~"), "Desktop", os.path.basename(path))
            log(f"Cartella della nuvola non scrivibile ({e}): salvo sulla Scrivania")
            r = pr.save_reduced(alt, res)
        STATE["salvata"] = r
        mostra_file(r["path"])
    return jsonify(ok=run_job(job, STATE["stage"]), path=path)


def mostra_file(path):
    """Apre la cartella del file con il file selezionato (Finder su Mac)."""
    try:
        if platform.system() == "Darwin":
            subprocess.Popen(["open", "-R", path])
        elif platform.system() == "Windows":
            subprocess.Popen(["explorer", "/select,", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except Exception as e:  # noqa
        log(f"Impossibile aprire la cartella: {e}")


@app.get("/api/salva_nuvola")
def salva_nuvola_esito():
    return jsonify(STATE.get("salvata") or {"errore": STATE.get("error") or "salvataggio non riuscito"})


@app.post("/api/apri")
def apri():
    path = request.json.get("path") or STATE["out_dir"]
    if not path or not os.path.exists(path):
        return jsonify(ok=False)
    if platform.system() == "Darwin":
        subprocess.Popen(["open", "-R", path] if os.path.isfile(path) else ["open", path])
    elif platform.system() == "Windows":
        os.startfile(os.path.dirname(path) if os.path.isfile(path) else path)  # noqa
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(path) if os.path.isfile(path) else path])
    return jsonify(ok=True)


@app.post("/api/esci")
def esci():
    threading.Timer(0.5, lambda: os._exit(0)).start()
    return jsonify(ok=True)


def _gia_aperta(port):
    """True se su questa porta risponde gia' una RilievoApp."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=1.5) as r:
            d = json.loads(r.read().decode("utf-8"))
        return d.get("app") == "RilievoApp" or ("layer_file" in d and "defaults" in d)
    except Exception:
        return False


def _porta_libera(port):
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def main():
    start = int(os.environ.get("RILIEVO_PORT", "8765"))
    port = None
    for p in range(start, start + 40):
        if _gia_aperta(p):
            url = f"http://127.0.0.1:{p}/"
            print(f"RilievoApp e' gia' aperta: {url}")
            if not os.environ.get("RILIEVO_NO_BROWSER"):
                webbrowser.open(url)
            return
        if _porta_libera(p):
            port = p
            break
    if port is None:
        print(f"Nessuna porta libera tra {start} e {start + 39}.")
        sys.exit(1)
    if port != start:
        print(f"La porta {start} e' occupata da un altro programma: uso la {port}.")
    url = f"http://127.0.0.1:{port}/"
    print(f"RilievoApp {__version__} - aperta nel browser: {url}")
    print("Per chiudere: pulsante 'Esci' nella pagina, oppure chiudere questa finestra.")
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        import flask.cli
        flask.cli.show_server_banner = lambda *a, **k: None
    except Exception:
        pass
    if not os.environ.get("RILIEVO_NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
