#!/bin/bash
# SIEV en vivo con la mascara, configuracion congelada del paper. Ver crates/siev-tracking/examples/vivo_siev.rs.
#   uso: tools/comparacion/vivo_siev.sh [/dev/videoN] [carpeta_salida]
#   teclas en la terminal: g = grabar / parar, f = foto, q = salir
V="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="${CARGO_TARGET_DIR:-$V/target}/release/examples/vivo_siev"
[ -x "$BIN" ] || (cd "$V" && cargo build --release -p siev-tracking --example vivo_siev) || exit 1
exec "$BIN" "${1:-}" "${2:-$PWD/capturas_siev}"
