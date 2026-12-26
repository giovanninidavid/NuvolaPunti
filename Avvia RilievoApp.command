#!/bin/bash
# RilievoApp - avvio per macOS (doppio clic).
# Ogni avvio: controlla gli aggiornamenti, installa i componenti se servono, apre l'app.
cd "$(dirname "$0")" || exit 1
echo "=== RilievoApp ==="

pausa() { read -n 1 -s -r -p "Premi un tasto per chiudere."; echo; }

# Python: prima le versioni per cui tutti i componenti esistono gia' pronti (niente compilazione).
PY=""
for c in python3.13 python3.12 python3.11 python3.10 \
         /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
         /opt/homebrew/opt/python@3.13/bin/python3.13 /opt/homebrew/opt/python@3.12/bin/python3.12 \
         /usr/local/opt/python@3.13/bin/python3.13 /usr/local/opt/python@3.12/bin/python3.12 \
         python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$c" >/dev/null 2>&1; then
    if "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo ""
  echo "Serve Python 3.10 o successivo (consigliato 3.13)."
  echo "Scaricalo da https://www.python.org/downloads/macos/ (installer 'macOS 64-bit universal2'),"
  echo "installalo e poi fai di nuovo doppio clic su 'Avvia RilievoApp'."
  open "https://www.python.org/downloads/macos/" 2>/dev/null
  pausa
  exit 1
fi

# 1) aggiornamenti (solo libreria standard: funziona anche se i componenti non sono ancora installati)
"$PY" aggiorna.py
if [ $? -eq 10 ]; then
  exec /bin/bash "$0"   # riparte con la versione appena scaricata
fi

# Componenti installati fuori dalla cartella dell'app: gli aggiornamenti non li toccano.
DATA="$HOME/Library/Application Support/RilievoApp"
[ "$(uname)" != "Darwin" ] && DATA="$HOME/.local/share/RilievoApp"
VENV="$DATA/venv"
mkdir -p "$DATA"
pwd > "$DATA/cartella_app.txt"   # per l'icona RilievoApp.app, anche se spostata in Applicazioni

pip_install() {
  "$VENV/bin/python" -m pip install --upgrade pip >/dev/null 2>&1
  # solo pacchetti gia' pronti: se per questo Python non esistono, si passa al piano B
  "$VENV/bin/python" -m pip install --only-binary=:all: -r requirements.txt
}

python_privato() {
  # Piano B: un Python 3.12 dedicato all'app (scaricato con 'uv'), senza toccare quello del Mac.
  echo ""
  echo "Questo Python ($("$PY" -V 2>&1)) non ha tutti i componenti pronti."
  echo "Scarico un Python 3.12 dedicato a RilievoApp (solo questa volta, qualche minuto)..."
  UVENV="$DATA/uv"
  if [ ! -x "$UVENV/bin/uv" ]; then
    "$PY" -m venv "$UVENV" && "$UVENV/bin/python" -m pip install --quiet uv || return 1
  fi
  export UV_PYTHON_INSTALL_DIR="$DATA/python"
  "$UVENV/bin/uv" python install --no-bin 3.12 || return 1
  rm -rf "$VENV"
  "$UVENV/bin/uv" venv --seed --python 3.12 "$VENV" || return 1
  pip_install
}

installa() {
  if [ ! -x "$VENV/bin/python" ]; then
    echo "Prima installazione dei componenti (serve internet, qualche minuto, solo questa volta)..."
    "$PY" -m venv "$VENV" || { echo "Creazione ambiente non riuscita"; pausa; exit 1; }
  fi
  if ! cmp -s requirements.txt "$VENV/.requirements"; then
    echo "Installazione/aggiornamento componenti..."
    if ! pip_install; then
      if ! python_privato; then
        echo ""
        echo "Installazione non riuscita. Controlla la connessione e riprova."
        echo "Se il problema resta, installa Python 3.13 da https://www.python.org/downloads/macos/"
        rm -rf "$VENV"
        pausa
        exit 1
      fi
    fi
    "$VENV/bin/python" -m pip install --only-binary=:all: pye57 >/dev/null 2>&1 || echo "(Lettura E57 non disponibile su questo Mac: usare LAS/LAZ/XYZ)"
    cp requirements.txt "$VENV/.requirements"
  fi
}

installa

echo "Avvio... si aprirà il browser. Per chiudere usa il pulsante 'Esci' nella pagina."
exec "$VENV/bin/python" -m rilievo.app
