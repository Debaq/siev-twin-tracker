#!/bin/bash
# Uso: tools/sintetico/render.sh <guion.json> [salida]   (salida por defecto fixtures/sint_<nombre>)
# Variables: SINT_GUARDAR_CRUDO=1 conserva los PNG 16 bit; FRAMES=a:b renderiza solo un rango.
set -euo pipefail
AQUI="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$AQUI/../.." && pwd)"
GUION="$(realpath "$1")"
NOMBRE="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['nombre'])" "$GUION")"
SAL="${2:-$RAIZ/fixtures/sint_$NOMBRE}"
mkdir -p "$SAL"
EXTRA=()
[ -n "${FRAMES:-}" ] && EXTRA=(--frames "$FRAMES")
blender -b -P "$AQUI/render_blender.py" -- "$GUION" "$SAL" "${EXTRA[@]}" 2>&1 | grep -E "^(CUADRO|MEDIA|Error|Traceback)|rror" || true
python3 "$AQUI/postproceso.py" "$GUION" "$SAL"
