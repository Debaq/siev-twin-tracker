"""Evalua las salidas de correr_pure contra LPW original y contra la verdad SAM 2 de la Mark1.

uso: python3 -I evaluar_pure.py lpw <dir_LPW> <dir_csv> [personas, p. ej. 1-11]
     python3 -I evaluar_pure.py mark1 <dir_fixtures> <dir_csv>
Marca = salida con confianza > CONF (0 = toda salida con centro > 0; 0,66 = el umbral
que usa el autor para dibujar). En LPW cuadro sin marca = fallo, error en px de LPW.
"""
import csv, glob, json, os, sys
import numpy as np


def leer(ruta):
    return {int(r["f"]): (float(r["x"]), float(r["y"]), float(r["confianza"]), float(r["ms"])) for r in csv.DictReader(open(ruta))}


def lpw(dl, dc, personas):
    a, b = (int(x) for x in personas.split("-"))
    for conf in (0.0, 0.66):
        n = 0; errs = []; ms = []
        for f in sorted(glob.glob(os.path.join(dc, "*.csv"))):
            p, v = os.path.basename(f)[:-4].split("_")
            if not a <= int(p) <= b:
                continue
            ver = [tuple(map(float, l.split())) for l in open(os.path.join(dl, p, v + ".txt")) if l.strip()]
            d = leer(f)
            n += len(ver)
            for i, (x, y) in enumerate(ver):
                q = d.get(i)
                if q:
                    ms.append(q[3])
                if q and q[0] > 0 and q[2] > conf:
                    errs.append(np.hypot(q[0] - x, q[1] - y))
        e = np.array(errs)
        print(f"conf>{conf}: cuadros {n} cobertura {100*len(e)/n:.1f} % | <=5 px {100*(e<=5).sum()/n:.1f} % | err50 {np.median(e):.2f} err95 {np.percentile(e,95):.1f} | ms/cuadro {np.median(ms):.2f}")
        print("   curva 1..15 px:", " ".join(f"{100*(e<=k).sum()/n:.0f}" for k in range(1, 16)))


def mark1(df, dc):
    for conf in (0.0, 0.66):
        for s in ("mark1_dev1", "mark1_dev2", "mark1_dev3_dilated"):
            ver = [json.loads(l) for l in open(os.path.join(df, s, "etiquetas_sam2.jsonl"))]
            na = ma = nc = mc = 0; errs = []; ms = []
            for o in ("od", "oi"):
                d = leer(os.path.join(dc, f"{s}_{o}.csv"))
                for q in ver:
                    e = q.get(o)
                    r = d.get(q["f"] - 1)
                    if not e or not r:
                        continue
                    ms.append(r[3])
                    marca = r[0] > 0 and r[2] > conf
                    if not e.get("abierto", True):
                        if (e.get("apertura") or 0) < 0.1:
                            nc += 1; mc += marca
                    elif (e.get("conf") or 1) >= 0.5 and e.get("pupila"):
                        na += 1; ma += marca
                        if marca:
                            errs.append(np.hypot(r[0] - e["pupila"]["cx"], r[1] - e["pupila"]["cy"]))
            e = np.array(errs)
            print(f"conf>{conf} {s}: cobertura abierto {100*ma/na:.1f} % | marcas en cerrado {mc}/{nc} | err50 {np.median(e):.2f} err95 {np.percentile(e,95):.1f} px | <=5px {100*(e<=5).sum()/na:.1f} % | ms/ojo {np.median(ms):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "lpw":
        lpw(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "1-22")
    else:
        mark1(sys.argv[2], sys.argv[3])
