#!/bin/bash
# RilievoApp - avvio per macOS (doppio clic).
# Prima volta: installa i componenti. Ogni avvio: controlla e scarica gli aggiornamenti.
cd "$(dirname "$0")" || exit 1
echo "=== RilievoApp ==="

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 \
         /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
         /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$c" >/dev/null 2>&1; then
    if "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo ""
  echo "Serve Python 3.10 o successivo."
  echo "Scaricalo da https://www.python.org/downloads/macos/ (installer 'macOS 64-bit universal2'),"
  echo "installalo e poi fai di nuovo doppio clic su 'Avvia RilievoApp'."
  open "https://www.python.org/downloads/macos/" 2>/dev/null
  read -n 1 -s -r -p "Premi un tasto per chiudere."
  exit 1
fi

# Componenti installati fuori dalla cartella dell'app: gli aggiornamenti non li toccano.
DATA="$HOME/Library/Application Support/RilievoApp"
[ "$(uname)" != "Darwin" ] && DATA="$HOME/.local/share/RilievoApp"
VENV="$DATA/venv"
mkdir -p "$DATA"

installa() {
  if [ ! -x "$VENV/bin/python" ]; then
    echo "Prima installazione dei componenti (serve internet, qualche minuto, solo questa volta)..."
    "$PY" -m venv "$VENV" || { echo "Creazione ambiente non riuscita"; read -n 1 -s; exit 1; }
    "$VENV/bin/python" -m pip install --upgrade pip >/dev/null
  fi
  if ! cmp -s requirements.txt "$VENV/.requirements"; then
    echo "Installazione/aggiornamento componenti..."
    "$VENV/bin/python" -m pip install -r requirements.txt || { echo "Installazione non riuscita: controlla la connessione e riprova."; read -n 1 -s; exit 1; }
    "$VENV/bin/python" -m pip install pye57 >/dev/null 2>&1 || echo "(Lettura E57 non disponibile su questo Mac: usare LAS/LAZ/XYZ)"
    cp requirements.txt "$VENV/.requirements"
  fi
}

installa
"$VENV/bin/python" aggiorna.py
if [ $? -eq 10 ]; then
  installa   # la nuova versione potrebbe richiedere componenti diversi
fi

echo "Avvio... si aprirà il browser. Per chiudere usa il pulsante 'Esci' nella pagina."
exec "$VENV/bin/python" -m rilievo.app
