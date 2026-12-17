"""Acierto de SIEV en LPW pasado a la Mark1 a cualquier escala (lpw_a_mark1.py con LPW_ESCALA).

uso: python3 -I evaluar_lpw_escala.py <dir_lpw_mark1> <dir_trazas> <escala> [personas a-b]
Error en px de LPW original (px del lienzo / escala); cuadro sin marca = fallo. Solo OD.
"""
import csv, glob, json, os, sys
import numpy as np

dv, dt, esc = sys.argv[1], sys.argv[2], float(sys.argv[3])
a, b = (int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1-22").split("-"))
off = 540 * esc / 0.4 * 0.1          # geometria de la app: el OD empieza a 0,1 del alto
base = os.path.basename(os.path.normpath(dv))
N = 0; E = []; pp = {}
for fv in sorted(glob.glob(os.path.join(dv, "*.verdad.csv"))):
    n = os.path.basename(fv)[:-11]; p = int(n.split("_")[0])
    ft = os.path.join(dt, f"{base}_{n}.jsonl")
    if not a <= p <= b or not os.path.exists(ft):
        continue
    tr = {}
    for l in open(ft):
        q = json.loads(l)
        if q["eye"] == "right" and q.get("raw_x") is not None:
            tr[q["frame_idx"]] = (q["raw_x"], q["raw_y"] + off)
    v = {int(r["f"]): (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(fv))}
    e = [np.hypot(tr[f][0] - x, tr[f][1] - y) / esc for f, (x, y) in v.items() if f in tr]
    N += len(v); E += e; q = pp.setdefault(p, [0, 0]); q[0] += len(v); q[1] += sum(x <= 5 for x in e)
e = np.array(E)
print(f"{dt}: cuadros {N} | <=5px {100*(e<=5).sum()/N:.1f} % | cob {100*len(e)/N:.1f} % | err50 {np.median(e):.2f} p95 {np.percentile(e,95):.1f}")
print("   curva 1..15:", " ".join(f"{100*(e<=k).sum()/N:.0f}" for k in range(1, 16)))
print("   por persona:", " ".join(f"{p}:{100*q[1]/q[0]:.0f}" for p, q in sorted(pp.items())))
