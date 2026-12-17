#!/bin/bash
# Corre SIEV (banco, red en cada cuadro, meseta 0,9), PuRe y PuReST sobre una secuencia del gemelo.
#   uso: correr_gemelo.sh <dir_secuencia> <modelo.bin> <dir_salida>
#   requiere: nistagmo_pgm compilado; correr_pure en $PURE (por defecto externos/build_pure)
# MEJORAS=... cambia las mejoras del detector (la solucion congelada: reflejos,semilla,elipse,eloff,refosc,elcentro
# con SIEV_EL_RAYOS/ITER/RATIO/CAMBIO en el entorno). SOLO_SIEV=1 no corre PuRe / PuReST.
# Deja <salida>/siev/<seq>.jsonl y <salida>/{pure,purest}/<seq>_{od,oi}.csv
set -e
D="${1%/}"; MOD="$2"; OUT="$3"; SEQ=$(basename "$D")
V="$(cd "$(dirname "$0")/../.." && pwd)"
EXT="${EXT:-$V/externos}"; PURE="${PURE:-$EXT/build_pure/correr_pure}"
BIN="${CARGO_TARGET_DIR:-$V/target}/release/examples/nistagmo_pgm"
mkdir -p "$OUT/siev" "$OUT/pure" "$OUT/purest"
[ -f "$OUT/siev/$SEQ.jsonl" ] && exit 0
TMP=$(mktemp -d "${TMPDIR:-/tmp}/gemelo_XXXX"); trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/pgm"
ffmpeg -nostdin -v error -f mjpeg -i "$D/video.mjpeg" -pix_fmt gray -start_number 1 "$TMP/pgm/%06d.pgm"
SIEV_GEOM_APP=1 SIEV_MEJORAS="${MEJORAS:-reflejos,semilla}" SIEV_SEM_MESETA=0.9 SIEV_IA_CADA=1 SIEV_IA="$MOD" "$BIN" "$TMP/pgm" 0 0 0.5 > "$OUT/siev/$SEQ.log" 2>&1 &
pid=$!; wait $pid; mv "${TMPDIR:-/tmp}/siev_nistagmo_pgm_$pid.jsonl" "$OUT/siev/$SEQ.jsonl"
[ -n "$SOLO_SIEV" ] && exit 0
for a in pure purest; do
  LD_LIBRARY_PATH="$EXT/env/lib" "$PURE" $a "$TMP/pgm/%06d.pgm" 0 0 480 540 > "$OUT/$a/${SEQ}_od.csv" 2>/dev/null
  LD_LIBRARY_PATH="$EXT/env/lib" "$PURE" $a "$TMP/pgm/%06d.pgm" 480 0 480 540 > "$OUT/$a/${SEQ}_oi.csv" 2>/dev/null
done
