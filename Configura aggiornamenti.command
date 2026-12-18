#!/bin/bash
# Salva (una volta per Mac) il token di sola lettura per scaricare gli aggiornamenti da un repository privato.
cd "$(dirname "$0")" || exit 1
DATA="$HOME/Library/Application Support/RilievoApp"
PYV="$DATA/venv/bin/python"
[ -x "$PYV" ] || PYV=python3
"$PYV" aggiorna.py --token
"$PYV" aggiorna.py
read -n 1 -s -r -p "Premi un tasto per chiudere."
