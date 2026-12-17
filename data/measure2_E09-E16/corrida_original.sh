#!/bin/bash
# Segunda medida (MEDIDAS.md, "Segunda medida"), commit 59d0a4e. Una sola vez.
cd <repo>
O=<results>
export MEJORAS=reflejos,semilla,elipse,eloff,refosc,elcentro SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_RATIO=0.5 SIEV_EL_CAMBIO=0.04
echo "inicio $(date +%H:%M) commit $(git rev-parse --short HEAD)"
for d in fixtures/estudiantes/E09_* fixtures/estudiantes/E1[0-6]_*; do
  tools/comparacion/correr_final_mark1.sh "$d" "$O/final" &
  while [ "$(jobs -r | wc -l)" -ge 3 ]; do wait -n; done
done; wait
S=$(cd fixtures/estudiantes && ls -d E09_* E1[0-6]_*)
for r in relativa nueva; do
  python3 -I tools/comparacion/evaluar_mark1.py fixtures/estudiantes etiquetas_sam2_modal.jsonl "$O/final" --regla $r --json "$O/$r.json" $S > "$O/$r.txt" 2>&1
done
echo "fin $(date +%H:%M)"
