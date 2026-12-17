"""Velocidad en la Mark1: ruido con el ojo quieto y error contra la velocidad de la verdad SAM 2.

uso: python3 -I velocidad_mark1.py <dir_fixtures> <fps> nombre=<dir_banco | dir_csv_pure> ...
Velocidad = diferencia central sobre 5 cuadros ((p[i+2] - p[i-2]) / 4 cuadros), en grados/s
(OD 0,47 grados/px, OI 0,40). Solo cuadros con ojo abierto (apertura > 0,5) y los 5 con marca.
 - quieto: cuadros donde la verdad se mueve < 5 grados/s; ruido tipico (1,4826 x MAD), desviacion
   tipica (sensible a saltos) y % de cuadros quietos con velocidad falsa > 20 grados/s.
 - error: |v - v_verdad| mediana y percentil 95, en todos los cuadros validos.
La verdad SAM 2 tiene su propio ruido (se informa como metodo "SAM2").
"""
import csv, json, os, sys
import numpy as np
S = ("mark1_dev1", "mark1_dev2", "mark1_dev3_dilated")
GR = {"od": 0.47, "oi": 0.40}


def cargar(d, s, o, n):
    P = np.full((n, 2), np.nan)
    if os.path.exists(os.path.join(d, s + ".jsonl")):
        for l in open(os.path.join(d, s + ".jsonl")):
            q = json.loads(l)
            if {"right": "od", "left": "oi"}.get(q.get("eye")) == o and q.get("status") == "detected" and q.get("raw_x") is not None and q["frame_idx"] < n:
                P[q["frame_idx"]] = (q["raw_x"], q["raw_y"])
    else:
        for r in csv.DictReader(open(os.path.join(d, f"{s}_{o}.csv"))):
            if float(r["confianza"]) > 0.66 and int(r["f"]) < n:
                P[int(r["f"])] = (float(r["x"]), float(r["y"]))
    return P


def vel(P, fps, k):
    v = np.full_like(P, np.nan)
    v[2:-2] = (P[4:] - P[:-4]) / 4 * fps * k
    return v


fx, fps = sys.argv[1], float(sys.argv[2])
met = [a.split("=", 1) for a in sys.argv[3:]]
print("grabacion metodo | ruido con ojo quieto, grados/s (h / v): tipico (robusto) | desviacion | % de cuadros quietos con > 20 grados/s | error vs SAM2 mediana / p95 | cuadros")
for s in S:
    ver = [json.loads(l) for l in open(os.path.join(fx, s, "etiquetas_sam2.jsonl"))]
    n = len(ver)
    filas = {}
    for o in ("od", "oi"):
        V = np.full((n, 2), np.nan)
        for i, q in enumerate(ver):
            e = q.get(o)
            if e and e.get("abierto") and e.get("pupila") and (e.get("apertura") or 0) > 0.5 and (e.get("conf") or 1) >= 0.5:
                V[i] = (e["pupila"]["cx"], e["pupila"]["cy"])
        vv = vel(V, fps, GR[o])
        quieto = np.hypot(vv[:, 0], vv[:, 1]) < 5
        for nom, d in [("SAM2", None)] + met:
            vm = vv if d is None else vel(cargar(d, s, o, n), fps, GR[o])
            ok = ~np.isnan(vm[:, 0]) & ~np.isnan(vv[:, 0])
            f = filas.setdefault(nom, {"qh": [], "qv": [], "e": []})
            f["qh"] += list(vm[ok & quieto, 0]); f["qv"] += list(vm[ok & quieto, 1])
            f["e"] += list(np.hypot(*(vm[ok] - vv[ok]).T))
    for nom, f in filas.items():
        e = np.array(f["e"]); qh = np.array(f["qh"]); qv = np.array(f["qv"])
        rob = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
        fuera = 100 * (np.hypot(qh, qv) > 20).mean()
        print(f"{s[17:]:>14} {nom:12} | tipico {rob(qh):5.2f} / {rob(qv):5.2f} | desv. {np.std(qh):6.2f} / {np.std(qv):6.2f} | >20 grados/s {fuera:5.2f} % | error {np.median(e):5.2f} / {np.percentile(e, 95):7.2f} | {len(e)}")
