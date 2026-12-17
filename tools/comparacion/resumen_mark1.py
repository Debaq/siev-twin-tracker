"""Resumen de una corrida del banco (jsonl de nistagmo_pgm) contra SAM 2, con la misma
regla que evaluar_pure.py, mas sesgo y temblor (desviacion respecto de la mediana de 5 cuadros).
uso: python3 -I resumen_mark1.py <dir_fixtures> <dir_resultados_banco> [...]"""
import json, os, sys
import numpy as np
S = ("mark1_dev1", "mark1_dev2", "mark1_dev3_dilated")


def hp(a):
    r = [a[i] - np.median(a[i - 2:i + 3]) for i in range(2, len(a) - 2) if not np.isnan(a[i - 2:i + 3]).any()]
    return np.std(r) if r else float("nan")


for d in sys.argv[2:]:
    print("==", os.path.basename(os.path.normpath(d)))
    for s in S:
        ver = [json.loads(l) for l in open(os.path.join(sys.argv[1], s, "etiquetas_sam2.jsonl"))]
        det = {}
        for l in open(os.path.join(d, s + ".jsonl")):
            q = json.loads(l); o = {"right": "od", "left": "oi"}.get(q.get("eye"))
            if o and q.get("status") == "detected" and q.get("raw_x") is not None:
                dx, dy = (0, 54) if o == "od" else (240, 54)
                det[(o, q["frame_idx"])] = (q["raw_x"] + dx, q["raw_y"] + dy)
        na = ma = nc = mc = 0; ex = []; ey = []; tem = []
        for o in ("od", "oi"):
            X = []; Y = []
            for i, q in enumerate(ver):
                e = q.get(o); r = det.get((o, i)); X.append(np.nan); Y.append(np.nan)
                if not e:
                    continue
                if not e.get("abierto", True):
                    if (e.get("apertura") or 0) < 0.1:
                        nc += 1; mc += r is not None
                elif (e.get("conf") or 1) >= 0.5 and e.get("pupila"):
                    na += 1; ma += r is not None
                    if r:
                        ex.append(r[0] - e["pupila"]["cx"]); ey.append(r[1] - e["pupila"]["cy"])
                        if (e.get("apertura") or 0) > 0.5:
                            X[-1], Y[-1] = r
            tem += [hp(np.array(X)), hp(np.array(Y))]
        e = np.hypot(ex, ey)
        print(f"  {s[17:]:>14}: cobertura {100*ma/na:.1f} % | cerrado {mc}/{nc} | err50 {np.median(e):.2f} err95 {np.percentile(e,95):.1f} | <=5px {100*(e<=5).sum()/na:.1f} % <=2px {100*(e<=2).sum()/na:.1f} % | sesgo y {np.median(ey):+.2f} | temblor OD {tem[0]:.2f}/{tem[1]:.2f} OI {tem[2]:.2f}/{tem[3]:.2f}")
