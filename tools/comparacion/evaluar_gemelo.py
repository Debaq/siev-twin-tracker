"""SIEV, PuRe y PuReST contra la verdad exacta del gemelo (salidas de correr_gemelo.sh).

uso: python3 -I evaluar_gemelo.py <dir_sintetico> <dir_resultados>
Por guion y en total, sumando los dos ojos:
 - cobertura: cuadros con marca / cuadros con la pupila > 50 % visible (`abierto`);
 - cerrado: marcas en cuadros con < 10 % de pupila visible;
 - error del centro (px de 960x540) contra el centro de la pupila completa;
 - velocidad: diferencia central sobre 5 cuadros a 120 cuadros/s, en grados/s con la escala
   de la Mark1 (OD 0,47, OI 0,40 grados/px); error contra la velocidad de la verdad, y % de
   cuadros quietos (verdad < 5 grados/s) con velocidad falsa > 20 grados/s.
PuRe / PuReST: marca = confianza > 0,66; DeepVOG (opcional, solo donde hay salida): elipse ajustada.
"""
import csv, glob, json, os, sys
import numpy as np
GR = {"od": 0.47, "oi": 0.40}
FPS = 120.0


def vel(P, k):
    v = np.full_like(P, np.nan)
    v[2:-2] = (P[4:] - P[:-4]) / 4 * FPS * k
    return v


def cargar(res, met, seq, o, n):
    P = np.full((n, 2), np.nan)
    if met == "siev":
        dx, dy = (0, 54) if o == "od" else (240, 54)
        for l in open(os.path.join(res, "siev", seq + ".jsonl")):
            q = json.loads(l)
            if {"right": "od", "left": "oi"}.get(q.get("eye")) == o and q.get("status") == "detected" and q.get("raw_x") is not None and q["frame_idx"] < n:
                P[q["frame_idx"]] = (q["raw_x"] + dx, q["raw_y"] + dy)
    else:
        for r in csv.DictReader(open(os.path.join(res, met, f"{seq}_{o}.csv"))):
            if float(r["x"]) > 0 and float(r["confianza"]) > (-1.0 if met == "deepvog" else 0.66) and int(r["f"]) < n:
                P[int(r["f"])] = (float(r["x"]), float(r["y"]))
    return P


def main():
    sint, res = sys.argv[1], sys.argv[2]
    A = {}
    for f in sorted(glob.glob(os.path.join(res, "siev", "*.jsonl"))):
        seq = os.path.basename(f)[:-6]
        guion = seq[5:seq.rindex("_s")]
        ver = [json.loads(l) for l in open(os.path.join(sint, seq, "verdad.jsonl"))]
        ext = [json.loads(l) for l in open(os.path.join(sint, seq, "verdad_extra.jsonl"))]
        n = len(ver)
        for o in ("od", "oi"):
            T = np.full((n, 2), np.nan)
            ab = np.zeros(n, bool); ce = np.zeros(n, bool)
            for i, q in enumerate(ver):
                e = q[o]
                if e["abierto"] and e["pupila"]:
                    T[i] = (e["pupila"]["cx"], e["pupila"]["cy"]); ab[i] = True
                elif ext[i][o + "_visible"] < 0.1:
                    ce[i] = True
            vt = vel(T, GR[o]); quieto = np.hypot(vt[:, 0], vt[:, 1]) < 5
            for met in ("siev", "pure", "purest", "deepvog"):
                if met == "deepvog" and not os.path.exists(os.path.join(res, met, f"{seq}_{o}.csv")):
                    continue
                P = cargar(res, met, seq, o, n)
                m = ~np.isnan(P[:, 0])
                vm = vel(P, GR[o]); ok = ~np.isnan(vm[:, 0]) & ~np.isnan(vt[:, 0])
                for g in (guion, "TODO"):
                    a = A.setdefault((g, met), dict(na=0, ma=0, nc=0, mc=0, e=[], ev=[], q=[], caras=set()))
                    a["na"] += ab.sum(); a["ma"] += (ab & m).sum(); a["nc"] += ce.sum(); a["mc"] += (ce & m).sum()
                    a["e"] += list(np.hypot(*(P[ab & m] - T[ab & m]).T))
                    a["ev"] += list(np.hypot(*(vm[ok] - vt[ok]).T))
                    a["q"] += list(np.hypot(vm[ok & quieto, 0], vm[ok & quieto, 1]))
                    a["caras"].add(seq)
    print("guion metodo | secuencias | cobertura | marcas en cerrado | error px mediana / p95 | error velocidad grados/s mediana / p95 | quietos con > 20 grados/s")
    for (g, met), a in sorted(A.items()):
        e = np.array(a["e"]); ev = np.array(a["ev"]); q = np.array(a["q"])
        print(f"{g:14} {met:7} | {len(a['caras']):3} | {100*a['ma']/max(a['na'],1):5.1f} % | {a['mc']:4}/{a['nc']:<5} | {np.median(e):5.2f} / {np.percentile(e,95):6.2f} | {np.median(ev):5.2f} / {np.percentile(ev,95):7.2f} | {100*(q>20).mean():5.2f} %")


if __name__ == "__main__":
    main()
