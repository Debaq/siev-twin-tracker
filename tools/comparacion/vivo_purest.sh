#!/bin/bash
# PuReST (o PuRe) en vivo con la mascara. Ver vivo_pure.cpp.
#   uso: tools/comparacion/vivo_purest.sh [purest|pure] [/dev/videoN o video] [carpeta_salida]
#   teclas en la terminal: g = grabar / parar, f = foto, q = salir
# Compilar (una vez): cmake --build externos/build_pure --target vivo_pure
V="$(cd "$(dirname "$0")/../.." && pwd)"
EXT="${EXT:-$V/externos}"
LD_LIBRARY_PATH="$EXT/env/lib" exec "$EXT/build_pure/vivo_pure" "${1:-purest}" "${2:-}" "${3:-$PWD/capturas_${1:-purest}}"
