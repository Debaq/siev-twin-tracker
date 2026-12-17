#!/bin/bash
# Consumo en vivo con la mascara. Mide del proceso del metodo (sin la ventana ffplay, que es otro proceso):
#   CPU (% de un nucleo, desde /proc/<pid>/stat), RAM (VmRSS media y pico VmHWM), hilos,
#   cuadros/s logrados y CPU por cuadro (ms de CPU / cuadros procesados).
#   uso: tools/comparacion/medir_recursos.sh [segundos]
#   variables:
#     MODO=640x400@210          modo de la camara (por defecto 960x540@120, el de la medida)
#     METODOS="purest purest_1hilo siev"
#     CUOTAS="0 100 50 25"      limite de CPU en % de un nucleo (0 = sin limite); con limite se fija
#                               ademas a un solo nucleo (taskset -c 2), como un procesador chico
V="$(cd "$(dirname "$0")/../.." && pwd)"
SEG="${1:-30}"
SAL="$V/results/recursos_vivo/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SAL"
EXT="$V/externos"
PURE="$EXT/build_pure/vivo_pure"
SIEV="${CARGO_TARGET_DIR:-$V/target}/release/examples/vivo_siev"
TCK=$(getconf CLK_TCK)
decir() { command -v espeak-ng >/dev/null && espeak-ng -v es-419 -s 150 "$1" >/dev/null 2>&1 & echo ">>> $1" >&2; }

{
  echo "fecha: $(date '+%F %T')"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) hilos"
  echo "perfil: $(cat /sys/firmware/acpi/platform_profile 2>/dev/null), enchufado: $(cat /sys/class/power_supply/AC*/online 2>/dev/null)"
  echo "ram total: $(free -h | awk '/Mem:/{print $2}')"
} > "$SAL/maquina.txt"

medir() {  # $1 = nombre, $2 = binario, resto = comando
  local nom=$1 bin=$2; shift 2
  local log="$SAL/$nom.log" mues="$SAL/$nom.muestras"
  guion() { sleep 4; printf g; sleep "$SEG"; printf g; sleep 1; printf q; }
  guion | script -qfc "$*" "$log" >/dev/null 2>&1 &
  local pid=""
  for _ in $(seq 50); do pid=$(pgrep -n -f "^$bin") && break; sleep 0.1; done
  [ -n "$pid" ] || { echo "$nom: no arranco"; return; }
  sleep 4.3   # la grabacion parte a los 4 s: se mide dentro de ella
  local t0 c0; t0=$(date +%s.%N); c0=$(awk '{print $14+$15}' /proc/$pid/stat)
  : > "$mues"
  for _ in $(seq $((SEG - 1))); do
    sleep 1
    [ -d /proc/$pid ] || break
    echo "$(awk '{print $14+$15}' /proc/$pid/stat) $(awk '/VmRSS/{print $2}' /proc/$pid/status) $(awk '/Threads/{print $2}' /proc/$pid/status)" >> "$mues"
  done
  local t1 c1 hwm; t1=$(date +%s.%N); c1=$(awk '{print $14+$15}' /proc/$pid/stat); hwm=$(awk '/VmHWM/{print $2}' /proc/$pid/status)
  wait
  local cuadros fps
  cuadros=$(tr '\r' '\n' < "$log" | grep -m1 '^listo:' | grep -oE '[0-9]+ cuadros' | head -1 | cut -d' ' -f1)
  python3 -I - "$nom" "$t0" "$t1" "$c0" "$c1" "$TCK" "$hwm" "$mues" "$cuadros" "$SEG" <<'EOF' | tee -a "$SAL/resumen.txt"
import sys
nom, t0, t1, c0, c1, tck, hwm, mues, cuadros, seg = sys.argv[1:]
dt = float(t1) - float(t0); cpu_s = (float(c1) - float(c0)) / float(tck)
m = [l.split() for l in open(mues) if l.strip()]
rss = sorted(int(x[1]) for x in m); hil = max(int(x[2]) for x in m)
n = int(cuadros or 0); fps = n / float(seg) if n else float("nan")
print(f"{nom:18} CPU {100 * cpu_s / dt:5.1f} % de un nucleo   RAM {rss[len(rss) // 2] / 1024:6.1f} MB (pico {int(hwm) / 1024:6.1f} MB)   "
      f"hilos {hil:3d}   {fps:5.1f} cuadros/s   CPU por cuadro {1000 * cpu_s / dt / fps:5.2f} ms")
EOF
}

MODO="${MODO:-960x540@120}"; export MODO
METODOS="${METODOS:-purest purest_1hilo siev}"
CUOTAS="${CUOTAS:-0}"
echo "modo $MODO, metodos: $METODOS, cuotas: $CUOTAS" | tee -a "$SAL/resumen.txt"
n=$(( $(wc -w <<< "$METODOS") * $(wc -w <<< "$CUOTAS") ))
decir "Medición de consumo. $n tomas de $SEG segundos. Mire al frente y mueva los ojos con calma."
sleep 3
for cuota in $CUOTAS; do
  pre=""; et=""
  if [ "$cuota" != 0 ]; then
    pre="systemd-run --user --scope -q -p CPUQuota=${cuota}% taskset -c 2"; et="_cpu${cuota}"
  fi
  for met in $METODOS; do
    case $met in
      purest)       cmd="LD_LIBRARY_PATH='$EXT/env/lib' $pre '$PURE' purest '' '$SAL/cap'"; bin="$PURE" ;;
      # OpenCV reparte cada operacion en hilos que esperan girando: con un hilo se ve el costo del algoritmo
      purest_1hilo) cmd="OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 LD_LIBRARY_PATH='$EXT/env/lib' $pre '$PURE' purest '' '$SAL/cap'"; bin="$PURE" ;;
      siev)         cmd="$pre '$SIEV' '' '$SAL/cap'"; bin="$SIEV" ;;
    esac
    decir "$met${cuota:+ }$( [ "$cuota" = 0 ] && echo sin límite || echo "con $cuota por ciento de un núcleo")"
    sleep 2
    medir "$met$et" "$bin" "$cmd"
  done
done
decir "Listo"
rm -rf "$SAL/cap"
echo "resultados en $SAL"
