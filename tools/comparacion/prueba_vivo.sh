#!/bin/bash
# Prueba guiada por voz: graba con la mascara (SIEV en vivo), pasa PuReST por el MISMO video y los compara.
#   uso: tools/comparacion/prueba_vivo.sh [carpeta_salida]
# Protocolo (40 s): quieto, parpadeos, lados, arriba-abajo, ojos cerrados, quieto.
set -e
V="$(cd "$(dirname "$0")/../.." && pwd)"
SAL="${1:-$V/results/pruebas_vivo}"
mkdir -p "$SAL"
PY="$V/tools/sam2/.venv/bin/python"
BIN="${CARGO_TARGET_DIR:-$V/target}/release/examples/vivo_siev"
(cd "$V" && cargo build --release -p siev-tracking --example vivo_siev 2>&1 | grep -E '^error' -A5) && exit 1
FASES='[[0,6,"quieto"],[6,12,"parpadeos"],[12,22,"lados"],[22,30,"arriba-abajo"],[30,36,"cerrados"],[36,40,"quieto"]]'
# OJO: todo lo que el guion escriba en stdout le llega al programa como teclas; los avisos van a stderr
decir() { command -v espeak-ng >/dev/null && espeak-ng -v es-419 -s 150 "$1" >/dev/null 2>&1 & echo ">>> $1" >&2; }

guion() {
  sleep 3
  decir "Prueba en cinco segundos. Mire al frente."; sleep 5
  printf g
  decir "Quieto, mire al frente";               sleep 6
  decir "Parpadee, una vez por segundo";         sleep 6
  decir "Mire a los lados, lo más que pueda, despacio"; sleep 10
  decir "Ahora arriba y abajo";                  sleep 8
  decir "Cierre los ojos";                       sleep 6
  decir "Abra los ojos. Quieto al frente";       sleep 4
  printf g; sleep 1
  decir "Listo. Gracias."
  sleep 1; printf q
}
antes=$(ls "$SAL"/siev_*.mjpeg 2>/dev/null | wc -l)
guion | "$BIN" "" "$SAL" 2>&1 | grep --line-buffered -E 'grabando|listo|no encuentro|error' || true
base=$(ls -t "$SAL"/siev_*.mjpeg 2>/dev/null | head -1); base="${base%.mjpeg}"
[ "$(ls "$SAL"/siev_*.mjpeg 2>/dev/null | wc -l)" -gt "$antes" ] || { echo "no quedo grabacion"; exit 1; }
echo "$FASES" > "$base.fases.json"
echo "PuReST sobre el mismo video..."
EXT="$V/externos"
LD_LIBRARY_PATH="$EXT/env/lib" "$EXT/build_pure/vivo_pure" purest "$base.mjpeg" "$SAL" < /dev/null 2>&1 | grep -E 'procesando|listo' || true
"$PY" -I "$V/tools/comparacion/comparar_vivo.py" "$base" "$SAL/purest_$(basename "$base").csv" "$base.fases.json"
