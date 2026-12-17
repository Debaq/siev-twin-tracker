#!/bin/bash
# Swirski con la solucion congelada (59d0a4e), misma config y variables que LPW (correr_lpw.sh)
cd <repo>
echo "inicio $(date +%H:%M) commit $(git rev-parse --short HEAD 2>/dev/null)"
export SIEV_CONFIG=<results>/config_lpw_siev.json SIEV_TRAZAS=<results>/trazas SIEV_IA_CADA=1 \
  SIEV_MEJORAS=elipse,eloff,refosc,elcentro SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_RATIO=0.5 SIEV_EL_CAMBIO=0.04
${CARGO_TARGET_DIR:-$HOME/.cargo-target}/release/examples/reprocesar <data>/swirski/swirski_mark1/*.mjpeg > <results>/siev.log 2> <results>/siev.err
for v in p1-left p1-right p2-left p2-right; do for a in pure purest; do
  LD_LIBRARY_PATH=../siev_externos/env/lib ../siev_externos/build_pure/correr_pure $a "<data>/swirski/orig/$v/frames/%d-eye.png" > <results>/pure/${a}_$v.csv
done; done
python3 -I tools/comparacion/evaluar_swirski.py <data>/swirski/orig <data>/swirski/swirski_mark1 <results>/trazas <results>/pure 0.5 | tee <results>/swirski.txt
echo "fin $(date +%H:%M)"
