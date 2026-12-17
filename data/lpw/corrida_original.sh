#!/bin/bash
# LPW con la solucion congelada (59d0a4e): misma config que el 11-12 + elcentro.
cd <repo>
O=<results>
D=<data>/publicos/lpw_mark1
BIN=${CARGO_TARGET_DIR:-$HOME/.cargo-target}/release/examples/reprocesar
mkdir -p $O/lpw
echo "inicio $(date +%H:%M) commit $(git rev-parse --short HEAD)"
export SIEV_CONFIG=$O/config_lpw_siev.json SIEV_TRAZAS=$O/lpw SIEV_IA_CADA=1 \
  SIEV_MEJORAS=elipse,eloff,refosc,elcentro SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_RATIO=0.5 SIEV_EL_CAMBIO=0.04
ls $D/*.mjpeg | xargs -P 4 -n 4 $BIN > $O/lpw.log 2> $O/lpw.err
for r in 1-11 12-22; do python3 -I tools/comparacion/evaluar_lpw_escala.py $D $O/lpw 0.4 $r; done > $O/lpw.txt
echo "fin $(date +%H:%M)"
