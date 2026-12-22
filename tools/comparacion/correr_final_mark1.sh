#!/bin/bash
# Medida de la Mark1 con los cuatro metodos sobre una grabacion: SIEV (banco, red en cada
# cuadro, meseta 0,9), SIEV sin red, PuRe y PuReST. Configuracion congelada en docs/paper1/MEDIDAS.md.
#   uso: correr_final_mark1.sh <dir_grabacion> <dir_salida> [modelo.bin]
#   MEJORAS=... cambia SIEV_MEJORAS (por defecto la de la medida del 11-12); las SIEV_EL_* pasan por el entorno.
#   <dir_grabacion> tiene pgm/ o crudo.mkv (se decodifica a una carpeta temporal en disco)
# Deja <salida>/{siev,sinred}/<seq>.jsonl (+ .log, .ms) y <salida>/{pure,purest}/<seq>_{od,oi}.csv
set -e
D="${1%/}"; OUT="$2"; SEQ=$(basename "$D")
[[ $SEQ =~ ^(E[0-9][0-9])_ ]] && SEQ=${BASH_REMATCH[1]}   # E09_<fecha>_<hora> -> E09 (como en data/)
V="$(cd "$(dirname "$0")/../.." && pwd)"
MOD="${3:-$V/model/siev_ojo_r06a.bin}"
EXT="${EXT:-$V/externos}"; PURE="${PURE:-$EXT/build_pure/correr_pure}"
BIN="${CARGO_TARGET_DIR:-$V/target}/release/examples/nistagmo_pgm"
mkdir -p "$OUT/siev" "$OUT/sinred" "$OUT/pure" "$OUT/purest"
[ -f "$OUT/purest/${SEQ}_oi.csv" ] && { echo "$SEQ: ya estaba"; exit 0; }
PGM="$D/pgm"
if [ ! -d "$PGM" ]; then
  TMP=$(mktemp -d "$OUT/tmp_XXXX"); trap 'rm -rf "$TMP"' EXIT
  PGM="$TMP/pgm"; mkdir "$PGM"
  ffmpeg -nostdin -v error -i "$D/crudo.mkv" -pix_fmt gray -f image2 "$PGM/%06d.pgm"
fi
n=$(ls "$PGM" | wc -l)
siev() {  # siev <carpeta> <modelo o vacio>
  local t0 t1 pid
  t0=$(date +%s%N)
  SIEV_GEOM_APP=1 SIEV_MEJORAS="${MEJORAS:-reflejos,semilla}" SIEV_SEM_MESETA=0.9 SIEV_IA_CADA=1 SIEV_IA="$2" "$BIN" "$PGM" 0 0 0.5 > "$OUT/$1/$SEQ.log" 2>&1 &
  pid=$!; wait $pid; t1=$(date +%s%N)
  mv "${TMPDIR:-/tmp}/siev_nistagmo_pgm_$pid.jsonl" "$OUT/$1/$SEQ.jsonl"
  echo "$(( (t1 - t0) / 1000000 )) $n" > "$OUT/$1/$SEQ.ms"   # ms totales (incluye leer los PGM) y cuadros
}
siev siev "$MOD"
siev sinred ""
for a in pure purest; do
  LD_LIBRARY_PATH="$EXT/env/lib" "$PURE" $a "$PGM/%06d.pgm" 0 54 360 270 > "$OUT/$a/${SEQ}_od.csv" 2>/dev/null
  LD_LIBRARY_PATH="$EXT/env/lib" "$PURE" $a "$PGM/%06d.pgm" 600 54 360 270 > "$OUT/$a/${SEQ}_oi.csv.tmp" 2>/dev/null
  mv "$OUT/$a/${SEQ}_oi.csv.tmp" "$OUT/$a/${SEQ}_oi.csv"
done
echo "$SEQ: $n cuadros, listo"
