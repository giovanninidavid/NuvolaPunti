"""Aggiornamento automatico di RilievoApp da GitHub (solo libreria standard Python).

Uso: python aggiorna.py            -> controlla e, se serve, aggiorna
     python aggiorna.py --token    -> salva il token di accesso (repository privato)
Codici di uscita: 0 = nessun aggiornamento / non raggiungibile, 10 = aggiornata.
"""
import io
import json
import os
import platform
import shutil
import ssl
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

APP = os.path.dirname(os.path.abspath(__file__))
API = os.environ.get("RILIEVO_API", "https://api.github.com")
KEEP = {"aggiornamento.json"}          # file locali da non sovrascrivere
SKIP_DIRS = {".git", ".github", "__pycache__", ".venv"}


def data_dir():
    s = platform.system()
    if s == "Darwin":
        d = os.path.expanduser("~/Library/Application Support/RilievoApp")
    elif s == "Windows":
        d = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "RilievoApp")
    else:
        d = os.path.expanduser("~/.local/share/RilievoApp")
    os.makedirs(d, exist_ok=True)
    return d


def ver(s):
    try:
        return tuple(int(x) for x in s.strip().split("."))
    except Exception:
        return (0,)


def local_version():
    try:
        with open(os.path.join(APP, "VERSION")) as f:
            return f.read().strip()
    except OSError:
        return "0"


def ssl_contexts():
    """Certificati: prima quelli di certifi (Python di python.org su Mac), poi quelli di sistema."""
    out = []
    try:
        import certifi  # presente nell'ambiente dell'app
        out.append(ssl.create_default_context(cafile=certifi.where()))
    except Exception:
        pass
    out.append(ssl.create_default_context())
    return out


def get(url, token, raw=False, timeout=15):
    h = {"User-Agent": "RilievoApp-updater", "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    err = None
    for ctx in ssl_contexts():
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout, context=ctx) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except Exception as e:  # certificato non riconosciuto: prova il successivo
            err = e
    raise err


def config():
    try:
        with open(os.path.join(APP, "aggiornamento.json")) as f:
            c = json.load(f)
    except Exception:
        return None, None, None
    tok = os.environ.get("RILIEVO_TOKEN")
    tf = os.path.join(data_dir(), "token.txt")
    if not tok and os.path.exists(tf):
        with open(tf) as f:
            tok = f.read().strip() or None
    return c.get("repo"), c.get("ramo", "main"), tok


def save_token():
    import getpass
    print("Incolla il token GitHub di sola lettura (non verrà mostrato) e premi Invio.")
    print("Lascia vuoto per cancellare il token salvato.")
    t = getpass.getpass("Token: ").strip()
    tf = os.path.join(data_dir(), "token.txt")
    if t:
        with open(tf, "w") as f:
            f.write(t)
        try:
            os.chmod(tf, 0o600)
        except OSError:
            pass
        print("Token salvato.")
    elif os.path.exists(tf):
        os.remove(tf)
        print("Token cancellato.")


def install(zbytes):
    z = zipfile.ZipFile(io.BytesIO(zbytes))
    names = z.namelist()
    root = names[0].split("/")[0] + "/"
    tmp = tempfile.mkdtemp(prefix="rilievo_upd_")
    z.extractall(tmp)
    src = os.path.join(tmp, root)
    if not os.path.exists(os.path.join(src, "rilievo", "__init__.py")):
        raise RuntimeError("Archivio di aggiornamento non valido.")
    # sostituisce il pacchetto 'rilievo' per intero (elimina moduli non più usati)
    new_pkg = os.path.join(APP, "rilievo.nuovo")
    shutil.rmtree(new_pkg, ignore_errors=True)
    shutil.copytree(os.path.join(src, "rilievo"), new_pkg, ignore=shutil.ignore_patterns("__pycache__"))
    old_pkg = os.path.join(APP, "rilievo.vecchio")
    shutil.rmtree(old_pkg, ignore_errors=True)
    if os.path.exists(os.path.join(APP, "rilievo")):
        os.replace(os.path.join(APP, "rilievo"), old_pkg)
    os.replace(new_pkg, os.path.join(APP, "rilievo"))
    shutil.rmtree(old_pkg, ignore_errors=True)
    # gli altri file: copia atomica (sicura anche per lo script di avvio in esecuzione)
    for dirpath, dirnames, filenames in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not (rel == "." and d == "rilievo")]
        for fn in filenames:
            r = os.path.normpath(os.path.join(rel, fn))
            if r in KEEP or r.startswith("rilievo" + os.sep):
                continue
            dst = os.path.join(APP, r)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmpdst = dst + ".tmp_upd"
            shutil.copy2(os.path.join(dirpath, fn), tmpdst)
            if fn.endswith(".command") or fn.endswith(".sh") or ("Contents" + os.sep + "MacOS") in r:
                os.chmod(tmpdst, os.stat(tmpdst).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            os.replace(tmpdst, dst)
    shutil.rmtree(tmp, ignore_errors=True)


def fix_permissions():
    """Rende eseguibili i .command (il permesso si perde se lo ZIP passa da Dropbox, chiavette, ecc.)."""
    if os.name == "nt":
        return
    mac = os.path.join(APP, "RilievoApp.app", "Contents", "MacOS")
    files = [os.path.join(APP, fn) for fn in os.listdir(APP) if fn.endswith(".command")]
    if os.path.isdir(mac):
        files += [os.path.join(mac, fn) for fn in os.listdir(mac)]
    for p in files:
        try:
            os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass


def main():
    fix_permissions()
    if "--token" in sys.argv:
        save_token()
        return 0
    repo, ramo, tok = config()
    if not repo:
        return 0
    loc = local_version()
    try:
        rem = get(f"{API}/repos/{repo}/contents/VERSION?ref={ramo}", tok, raw=True).decode().strip()
    except Exception as e:
        msg = str(e)
        if "404" in msg and not tok:
            print("Aggiornamenti: repository privato, manca il token (usa 'Configura aggiornamenti').")
        elif "401" in msg or "403" in msg:
            print("Aggiornamenti: token non valido o scaduto (usa 'Configura aggiornamenti').")
        else:
            print("Aggiornamenti: server non raggiungibile, si usa la versione installata.")
        return 0
    if ver(rem) <= ver(loc):
        print(f"RilievoApp {loc}: già aggiornata.")
        return 0
    print(f"Nuova versione disponibile: {loc} -> {rem}. Scaricamento...")
    try:
        install(get(f"{API}/repos/{repo}/zipball/{ramo}", tok, timeout=120))
    except Exception as e:
        print(f"Aggiornamento non riuscito ({e}): si usa la versione installata.")
        return 0
    with open(os.path.join(data_dir(), "ultimo_aggiornamento.json"), "w") as f:
        json.dump(dict(da=loc, a=rem, quando=time.strftime("%d/%m/%Y %H:%M")), f)
    print(f"Aggiornata alla versione {rem}.")
    return 10


if __name__ == "__main__":
    sys.exit(main())
