"""Acierto en el set de Swirski (150 elipses a mano por video) de SIEV, PuRe y PuReST.

uso: python3 -I evaluar_swirski.py <swirski/orig> <swirski_mark1> <dir_trazas_siev> <dir_csv_pure> [escala]
  SIEV: trazas de `reprocesar` sobre el video pasado a la Mark1 (swirski_a_mark1.py), OD;
        desplazamiento fijo por geometria (0, 54), sin ajuste contra la verdad.
  PuRe / PuReST: correr_pure sobre las imagenes originales (<dir_csv_pure>/<pure|purest>_<video>.csv),
        marca = confianza > 0,66 (el umbral del autor).
  DeepVOG (17-12-2026, opcional): <dir_csv_pure>/deepvog_<video>.csv; marca = elipse ajustada (DV>0,96: umbral de sus autores).
Error en px de la imagen original (620x460); cuadro sin marca = fallo.
"""
import csv, glob, json, os, sys
import numpy as np

do, dm, dt, dp = sys.argv[1:5]
esc = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
base = os.path.basename(os.path.normpath(dm))
videos = sorted(os.path.basename(p) for p in glob.glob(os.path.join(do, "p*-*")))


def verdad(v):
    r = {}
    for l in open(os.path.join(do, v, "pupil-ellipses.txt")):
        if "|" in l:
            f, q = l.split("|")
            r[int(f)] = tuple(map(float, q.split()[:2]))
    return r


def siev(v):
    # verdad en el lienzo -> corrimiento del pegado: x_lienzo = x0 + x_orig * esc
    vm = {int(r["f"]): (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(os.path.join(dm, v + ".verdad.csv")))}
    vo = verdad(v)
    f0 = next(iter(vm))
    x0, y0 = vm[f0][0] - vo[f0][0] * esc, vm[f0][1] - vo[f0][1] * esc
    m = {}
    for l in open(os.path.join(dt, f"{base}_{v}.jsonl")):
        q = json.loads(l)
        if q["eye"] == "right" and q.get("raw_x") is not None:
            m[q["frame_idx"]] = ((q["raw_x"] - x0) / esc, (q["raw_y"] + 54 - y0) / esc)
    return m


def pure(alg, v, conf=0.66):
    m = {}
    ruta = os.path.join(dp, f"{alg}_{v}.csv")
    if not os.path.exists(ruta):
        return None
    for r in csv.DictReader(open(ruta)):
        if float(r["confianza"]) > conf and float(r["x"]) > 0:
            m[int(r["f"])] = (float(r["x"]), float(r["y"]))
    return m


fuentes = {"SIEV": siev, "PuReST": lambda v: pure("purest", v), "PuRe": lambda v: pure("pure", v),
           "DeepVOG": lambda v: pure("deepvog", v, -1.0)}
print(f"Swirski: {len(videos)} videos, error en px de 620x460, cuadro sin marca = fallo")
print(f"{'':8} {'<=5px':>7} {'cob':>7} {'err50':>7} {'p95':>7}   curva 1..15 px   | por video <=5px")
for nom, fn in fuentes.items():
    N = 0; E = []; pv = []
    for v in videos:
        ver = verdad(v); m = fn(v)
        if m is None:
            break
        e = [np.hypot(m[f][0] - x, m[f][1] - y) for f, (x, y) in ver.items() if f in m]
        N += len(ver); E += e
        pv.append(f"{v}:{100 * sum(x <= 5 for x in e) / len(ver):.0f}")
    if not N:
        continue
    e = np.array(E)
    print(f"{nom:8} {100 * (e <= 5).sum() / N:6.1f}% {100 * len(e) / N:6.1f}% {np.median(e):7.2f} {np.percentile(e, 95):7.1f}   "
          + " ".join(f"{100 * (e <= k).sum() / N:.0f}" for k in range(1, 16)) + "   | " + " ".join(pv))
