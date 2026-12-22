#!/bin/bash
# PuRe and PuReST on the tracker's eye regions (360x270: right eye x 0-360, left eye x 600-960, y 54-324).
# usage: correr_pure_region.sh <recordings> <out>   (<recordings>/<seq>/crudo.mkv; ./reproduce.sh build first)
set -e
SRC=${1:?recordings}; O=${2:?output folder}; V=$(cd "$(dirname "$0")/../.." && pwd)
PURE=$V/externos/build_pure/correr_pure
mkdir -p "$O/pure" "$O/purest"
for d in "$SRC"/E[0-9][0-9]*/; do
  s=$(basename "$d"); T=$(mktemp -d "$O/tmp_XXXX")
  ffmpeg -nostdin -v error -i "$d/crudo.mkv" -pix_fmt gray -f image2 "$T/%06d.pgm"
  for a in pure purest; do
    LD_LIBRARY_PATH="${OPENCV_PREFIX:+$OPENCV_PREFIX/lib}" "$PURE" $a "$T/%06d.pgm" 0 54 360 270 > "$O/$a/${s}_od.csv" 2>/dev/null
    LD_LIBRARY_PATH="${OPENCV_PREFIX:+$OPENCV_PREFIX/lib}" "$PURE" $a "$T/%06d.pgm" 600 54 360 270 > "$O/$a/${s}_oi.csv" 2>/dev/null
  done
  rm -rf "$T"; echo "done $s"
done
