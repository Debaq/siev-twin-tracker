#!/bin/bash
# Reproduce the results of the paper. Run from the repository root.
#
#   ./reproduce.sh evaluate              Tables III-IV, sensitivity analyses, statistics and
#                                        Figs. 5-7 and the manual validation of the truth, from the
#                                        released per-frame outputs (no video needed).
#                                        Every regenerated file is compared with the released one.
#   ./reproduce.sh build                 Build the tracker (Rust) and, if EYEREC_DIR is set, PuRe/PuReST.
#   ./reproduce.sh lpw <LPW/LPW>         LPW persons 1-22: convert to the Mark1 layout, run the tracker,
#                                        evaluate (and PuRe/PuReST on the original video if built).
#   ./reproduce.sh swirski <swirski/orig>  Świrski et al. 2012: same as LPW.
#   ./reproduce.sh mark1 <recordings>    Run the four methods on Mark1 recordings (<recordings>/<seq>/crudo.mkv).
#                                        The volunteer recordings are not public (see README).
#
# Outputs go to results/ (never over data/).
set -euo pipefail
V="$(cd "$(dirname "$0")" && pwd)"; cd "$V"
OUT="$V/results"; mkdir -p "$OUT"
PY="${PYTHON:-python3}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$V/target}"
# Frozen solution (docs/paper1/MEDIDAS.md, "Segunda medida")
FROZEN="SIEV_MEJORAS=elipse,eloff,refosc,elcentro SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_RATIO=0.5 SIEV_EL_CAMBIO=0.04"

igual() {  # igual <generated> <released>: JSON compared as data, text ignoring the truth file name line
  if [[ "$1" == *.json ]]; then
    "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))==json.load(open(sys.argv[2])) else 1)" "$1" "$2"
  else
    diff -q <(grep -v "^regla de ojo abierto" "$1") <(grep -v "^regla de ojo abierto" "$2") > /dev/null
  fi && echo "  OK    $(basename "$2")" || echo "  DIFF  $1 vs $2"
}

evaluate() {
  local T=data/truth_sam2 E="$PY -I tools/comparacion/evaluar_mark1.py data/truth_sam2 truth_sam2.jsonl"
  local S1 S2; S1=$(cd $T && ls -d E0[1-8]); S2=$(cd $T && ls -d E09 E1[0-6])
  mkdir -p "$OUT/measure1" "$OUT/measure2/revision"
  echo "First sealed measurement, E01-E08 (earlier tracker version, outputs as recorded)"
  for r in nueva vieja; do
    $E data/measure1_E01-E08 --regla $r --json "$OUT/measure1/final_regla_$r.json" $S1 > "$OUT/measure1/final_regla_$r.txt"
    igual "$OUT/measure1/final_regla_$r.json" "data/measure1_E01-E08/final_regla_$r.json"
  done
  echo "Frozen solution, E09-E16 (Table III; relativa = main open-eye rule, nueva = fixed rule)"
  for r in relativa nueva; do
    $E data/measure2_E09-E16 --regla $r --json "$OUT/measure2/$r.json" $S2 > "$OUT/measure2/$r.txt"
    igual "$OUT/measure2/$r.json" "data/measure2_E09-E16/$r.json"
  done
  echo "Gate control and PuReST operating points (Table IV), rule sensitivity"
  local R="$OUT/measure2/revision" M="data/measure2_E09-E16"
  $E $M --regla relativa --compuerta --json "$R/compuerta.json" $S2 > "$R/compuerta.txt"; igual "$R/compuerta.json" "$M/revision/compuerta.json"
  $E $M --regla vieja --compuerta --json "$R/compuerta_vieja.json" $S2 > "$R/compuerta_vieja.txt"; igual "$R/compuerta_vieja.json" "$M/revision/compuerta_vieja.json"
  for c in 0.3 0.5 0.8 0.9; do
    $E $M --regla relativa --conf $c --json "$R/conf_$c.json" $S2 > "$R/conf_$c.txt"; igual "$R/conf_$c.json" "$M/revision/conf_$c.json"
  done
  for f in 0.4 0.5 0.7; do
    $E $M --regla relativa --factor $f --json "$R/factor_$f.json" $S2 > "$R/factor_$f.txt"; igual "$R/factor_$f.json" "$M/revision/factor_$f.json"
  done
  echo "Paired statistics (bootstrap CI, exact Wilcoxon, Holm)"
  { $PY -I tools/comparacion/estadistica_mark1.py "$OUT/measure2/relativa.json" --titulo "Medida congelada: "
    $PY -I tools/comparacion/estadistica_mark1.py "$R/compuerta.json" --titulo "PuReST con la compuerta de ojo cerrado de SIEV: "
  } > "$R/estadistica.txt"
  igual "$R/estadistica.txt" "$M/revision/estadistica.txt"
  echo "Main results: the same with the closed-eye class reviewed by hand (data/truth_sam2/closed_review.json)"
  local C="$OUT/measure2/closed_reviewed" MC="$M/closed_reviewed" RV="--revision-cerrados $T/closed_review.json"
  mkdir -p "$C/revision"
  for r in relativa nueva; do
    $E $M --regla $r $RV --json "$C/$r.json" $S2 > "$C/$r.txt"; igual "$C/$r.json" "$MC/$r.json"
  done
  $E $M --regla relativa --compuerta $RV --json "$C/revision/compuerta.json" $S2 > "$C/revision/compuerta.txt"; igual "$C/revision/compuerta.json" "$MC/revision/compuerta.json"
  $E $M --regla vieja --compuerta $RV --json "$C/revision/compuerta_vieja.json" $S2 > "$C/revision/compuerta_vieja.txt"; igual "$C/revision/compuerta_vieja.json" "$MC/revision/compuerta_vieja.json"
  for c in 0.3 0.5 0.8 0.9; do
    $E $M --regla relativa --conf $c $RV --json "$C/revision/conf_$c.json" $S2 > "$C/revision/conf_$c.txt"; igual "$C/revision/conf_$c.json" "$MC/revision/conf_$c.json"
  done
  for f in 0.4 0.5 0.7; do
    $E $M --regla relativa --factor $f $RV --json "$C/revision/factor_$f.json" $S2 > "$C/revision/factor_$f.txt"; igual "$C/revision/factor_$f.json" "$MC/revision/factor_$f.json"
  done
  { $PY -I tools/comparacion/estadistica_mark1.py "$C/relativa.json" --titulo "Medida congelada, cerrados revisados: "
    $PY -I tools/comparacion/estadistica_mark1.py "$C/revision/compuerta.json" --titulo "PuReST con la compuerta de ojo cerrado de SIEV, cerrados revisados: "
  } > "$C/revision/estadistica.txt"
  igual "$C/revision/estadistica.txt" "$MC/revision/estadistica.txt"
  echo "Figures 5, 6, 7 (Figs. 1-4 need the recordings or the synthetic set: see README)"
  $PY -I docs/paper1/manuscrito/figuras.py > "$OUT/figuras.log" 2>&1 && echo "  OK    docs/paper1/manuscrito/fig/" || { echo "  figuras.py failed, see $OUT/figuras.log"; exit 1; }
  echo "Manual validation of the SAM 2 truth (Section VI-A): two annotators vs SAM 2 and vs each other"
  mkdir -p "$OUT/manual_validation"
  local M=data/manual_validation
  $PY -I tools/validacion_manual/comparar.py $M/key.json $M/annotator_A.json $M/annotator_B.json \
    --dir-verdad data/truth_sam2 --verdad truth_sam2.jsonl > "$OUT/manual_validation/comparison.txt"
  igual "$OUT/manual_validation/comparison.txt" "$M/comparison.txt"
}

build() {
  cargo build --release --example nistagmo_pgm --example reprocesar --example vivo_siev
  if [ -n "${EYEREC_DIR:-}" ]; then
    cmake -S tools/comparacion -B externos/build_pure -DEYEREC_DIR="$EYEREC_DIR/cpp" ${OPENCV_PREFIX:+-DCMAKE_PREFIX_PATH=$OPENCV_PREFIX}
    cmake --build externos/build_pure --target correr_pure
  else
    echo "PuRe/PuReST not built: set EYEREC_DIR (see externos/README.md)"
  fi
}

pure_lib() { echo "${OPENCV_PREFIX:+$OPENCV_PREFIX/lib}"; }

lpw() {
  local SRC="${1:?LPW/LPW folder}" D="$OUT/lpw"; mkdir -p "$D/mark1" "$D/traces"
  $PY -I tools/dataset/lpw_a_mark1.py "$SRC" "$D/mark1" $(seq 1 22)
  env SIEV_CONFIG=data/lpw/config_lpw_siev.json SIEV_TRAZAS="$D/traces" SIEV_IA_CADA=1 $FROZEN \
    bash -c 'ls "$0"/*.mjpeg | xargs -P 4 -n 4 "$1"' "$D/mark1" "$CARGO_TARGET_DIR/release/examples/reprocesar" > "$D/reprocesar.log" 2>&1
  for r in 1-11 12-22; do $PY -I tools/comparacion/evaluar_lpw_escala.py "$D/mark1" "$D/traces" 0.4 $r; done | tee "$D/lpw.txt"
  if [ -x externos/build_pure/correr_pure ]; then
    for a in pure purest; do
      mkdir -p "$D/$a"
      for v in "$SRC"/*/*.avi; do
        p=$(basename "$(dirname "$v")"); n=$(basename "$v" .avi)
        LD_LIBRARY_PATH="$(pure_lib)" externos/build_pure/correr_pure $a "$v" > "$D/$a/${p}_$n.csv" 2>/dev/null
      done
      $PY -I tools/comparacion/evaluar_pure.py lpw "$SRC" "$D/$a" 12-22 | tee "$D/$a.txt"
    done
  fi
}

swirski() {
  local SRC="${1:?swirski/orig folder}" D="$OUT/swirski"; mkdir -p "$D/mark1" "$D/traces" "$D/pure"
  $PY -I tools/dataset/swirski_a_mark1.py "$SRC" "$D/mark1"
  env SIEV_CONFIG=data/lpw/config_lpw_siev.json SIEV_TRAZAS="$D/traces" SIEV_IA_CADA=1 $FROZEN \
    "$CARGO_TARGET_DIR/release/examples/reprocesar" "$D"/mark1/*.mjpeg > "$D/reprocesar.log" 2>&1
  if [ -x externos/build_pure/correr_pure ]; then
    for v in p1-left p1-right p2-left p2-right; do for a in pure purest; do
      LD_LIBRARY_PATH="$(pure_lib)" externos/build_pure/correr_pure $a "$SRC/$v/frames/%d-eye.png" > "$D/pure/${a}_$v.csv"
    done; done
  else
    echo "PuRe/PuReST not built: using the released outputs in data/swirski/pure"; cp data/swirski/pure/*.csv "$D/pure/"
  fi
  $PY -I tools/comparacion/evaluar_swirski.py "$SRC" "$D/mark1" "$D/traces" "$D/pure" 0.5 | tee "$D/swirski.txt"
}

mark1() {
  local SRC="${1:?folder with <seq>/crudo.mkv}" D="$OUT/mark1"
  export MEJORAS=reflejos,semilla,elipse,eloff,refosc,elcentro SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_RATIO=0.5 SIEV_EL_CAMBIO=0.04
  for d in "$SRC"/E[0-9][0-9]*/; do tools/comparacion/correr_final_mark1.sh "$d" "$D"; done
  echo "Compare $D/siev/<seq>.jsonl with data/measure2_E09-E16/siev/<seq>.jsonl (identical to the released traces in every field except filtered_* and origen: see README)."
}

case "${1:-}" in
  evaluate) evaluate ;;
  build) build ;;
  lpw) lpw "${2:-}" ;;
  swirski) swirski "${2:-}" ;;
  mark1) mark1 "${2:-}" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
