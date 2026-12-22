"""Medida de la Mark1 contra la verdad SAM 2 para los cuatro metodos (docs/paper1/MEDIDAS.md, medida 2).

uso: python3 -I evaluar_mark1.py <dir_fixtures> <archivo_verdad> <dir_resultados> [--regla relativa|nueva|vieja]
       [--fps 120] [--json salida.json] <seq> ...
  <dir_resultados> es la salida de correr_final_mark1.sh ({siev,sinred}/<seq>.jsonl, {pure,purest}/<seq>_{od,oi}.csv)
Regla nueva (11-12-2026): abierto = pupila en la verdad, conf >= 0,5 y apertura >= 0,5. Vieja: sin el corte
de apertura. Relativa (15-12-2026, segunda medida): el corte de apertura es 0,6 x la mediana de la apertura de
ese ojo en esa grabacion (cuadros con pupila y conf >= 0,5), en vez de 0,5 fijo; tambien para la velocidad.
Cerrado = sin pupila y apertura < 0,1, igual en las tres. El resto no cuenta.
Marca de PuRe / PuReST = confianza > 0,66. Coordenadas en px de 960x540; grados: OD 0,47 y OI 0,40 por px.
Saltos: |p - mediana(+-3 vecinos)| > 6 px en x o y (como tools/banco/metricas.py), sobre todas las marcas.
Velocidad: diferencia central sobre 5 cuadros, solo abiertos con apertura > 0,5 (como velocidad_mark1.py).
Analisis pedidos en la revision (16-12-2026; por defecto reproducen la medida congelada):
  --factor F   corte de la regla relativa = F x mediana (por defecto 0,6)
  --conf C     umbral de confianza de PuRe / PuReST (por defecto 0,66)
  --compuerta  a PuRe / PuReST se les quita la marca donde SIEV declaro el ojo cerrado (status blink):
               la compuerta de ojo cerrado de SIEV aplicada a los otros detectores
Revision a mano de la clase cerrada (17-12-2026):
  --revision-cerrados F   JSON (data/truth_sam2/closed_review.json): los ojos-cuadro de "pupil_visible"
               (cerrados en la verdad pero con algo de pupila visible) salen de la clase cerrada y no cuentan
Red sola (16-12-2026): --metodos siev,red,red_sigue,purest  lee {red,red_sigue}/<seq>_{od,oi}.csv de
  examples/red_sola.rs (centro = maximo del mapa de la red; marca = confianza >= --conf-red, 0,5 como el pipeline)
"""
import argparse, csv, json, os
import numpy as np

GR = {"od": 0.47, "oi": 0.40}
NOM = {"sinred": "Sin red", "siev": "SIEV", "pure": "PuRe", "purest": "PuReST", "red": "Red sola", "red_sigue": "Red sigue", "deepvog": "DeepVOG"}
ap = argparse.ArgumentParser()
ap.add_argument("fixtures"); ap.add_argument("verdad"); ap.add_argument("res"); ap.add_argument("seqs", nargs="+")
ap.add_argument("--factor", type=float, default=0.6); ap.add_argument("--conf", type=float, default=0.66)
ap.add_argument("--compuerta", action="store_true"); ap.add_argument("--revision-cerrados")
ap.add_argument("--metodos", default="sinred,siev,pure,purest"); ap.add_argument("--conf-red", type=float, default=0.5)
ap.add_argument("--conf-deepvog", type=float, default=-1.0)  # marca = elipse ajustada; 0.96 = umbral de sus autores
ap.add_argument("--regla", default="nueva"); ap.add_argument("--fps", type=float, default=120); ap.add_argument("--json")
a = ap.parse_args()
MET = tuple(a.metodos.split(","))
VISIBLE = json.load(open(a.revision_cerrados))["pupil_visible"] if a.revision_cerrados else []


def marcas(m, s, o, n):
    """Centro por cuadro (indice desde 0) en px de la imagen completa; nan sin marca. Y ms por cuadro si hay."""
    P = np.full((n, 2), np.nan); ms = []
    if m in ("siev", "sinred"):
        dx, dy = (0, 54) if o == "od" else (240, 54)
        for l in open(os.path.join(a.res, m, s + ".jsonl")):
            q = json.loads(l)
            if {"right": "od", "left": "oi"}.get(q.get("eye")) == o and q.get("status") == "detected" \
                    and q.get("raw_x") is not None and q["frame_idx"] < n:
                P[q["frame_idx"]] = (q["raw_x"] + dx, q["raw_y"] + dy)
    else:
        for r in csv.DictReader(open(os.path.join(a.res, m, f"{s}_{o}.csv"))):
            ms.append(float(r["ms"]))
            umbral_ok = (float(r["confianza"]) >= a.conf_red if m.startswith("red") else
                         float(r["confianza"]) > a.conf_deepvog if m.startswith("deepvog") else float(r["confianza"]) > a.conf)
            if float(r["x"]) > 0 and umbral_ok and int(r["f"]) < n:
                P[int(r["f"])] = (float(r["x"]), float(r["y"]))
        if a.compuerta and not m.startswith(("red", "deepvog")):
            for l in open(os.path.join(a.res, "siev", s + ".jsonl")):
                q = json.loads(l)
                if {"right": "od", "left": "oi"}.get(q.get("eye")) == o and q.get("status") == "blink" and q["frame_idx"] < n:
                    P[q["frame_idx"]] = np.nan
    return P, ms


def saltos(P):
    c = 0; ok = ~np.isnan(P[:, 0])
    for i in np.flatnonzero(ok):
        v = [P[j] for j in range(max(i - 3, 0), min(i + 4, len(P))) if j != i and ok[j]]
        if len(v) >= 3 and (np.abs(P[i] - np.median(v, axis=0)) > 6).any():
            c += 1
    return c


def vel(P, k):
    v = np.full_like(P, np.nan); v[2:-2] = (P[4:] - P[:-4]) / 4 * a.fps * k
    return v


def medir(s):
    ver = [json.loads(l) for l in open(os.path.join(a.fixtures, s, a.verdad))]
    n = len(ver); R = {m: dict(na=0, ma=0, nc=0, mc=0, err=[], errg=[], saltos=0, qh=[], qv=[], ev=[], ms=[]) for m in MET}
    R["dudosos"] = 0
    for o in ("od", "oi"):
        ab = np.zeros(n, bool); ce = np.zeros(n, bool); V = np.full((n, 2), np.nan); Vv = np.full((n, 2), np.nan)
        corte = 0.5
        if a.regla == "relativa":
            apo = [q[o].get("apertura") or 0 for q in ver
                   if q[o].get("abierto", True) and (q[o].get("conf") or 1) >= 0.5 and q[o].get("pupila")]
            corte = a.factor * float(np.median(apo)) if apo else 0.5
            R.setdefault("cortes", {})[o] = round(corte, 3)
        for i, q in enumerate(ver):
            e = q[o]; apx = e.get("apertura") or 0
            if not e.get("abierto", True):
                ce[i] = apx < 0.1
            elif (e.get("conf") or 1) >= 0.5 and e.get("pupila"):
                ab[i] = a.regla == "vieja" or apx >= corte
                V[i] = (e["pupila"]["cx"], e["pupila"]["cy"])
                if apx > corte:
                    Vv[i] = V[i]
        for s2, o2, f1, f2 in VISIBLE:
            if s2 == s[:3] and o2 == o:
                ce[f1 - 1:f2] = False          # cuadros 1-based -> indice desde 0
        R["dudosos"] += int((~ab & ~ce).sum())
        vv = vel(Vv, GR[o]); quieto = np.hypot(vv[:, 0], vv[:, 1]) < 5
        for m in MET:
            P, ms = marcas(m, s, o, n); r = R[m]; hay = ~np.isnan(P[:, 0])
            r["na"] += int(ab.sum()); r["ma"] += int((ab & hay).sum()); r["nc"] += int(ce.sum()); r["mc"] += int((ce & hay).sum())
            e = np.hypot(*(P[ab & hay] - V[ab & hay]).T)
            r["err"] += list(e); r["errg"] += list(e * GR[o]); r["saltos"] += saltos(P); r["ms"] += ms
            vm = vel(P, GR[o]); ok = ~np.isnan(vm[:, 0]) & ~np.isnan(vv[:, 0])
            r["qh"] += list(vm[ok & quieto, 0]); r["qv"] += list(vm[ok & quieto, 1]); r["ev"] += list(np.hypot(*(vm[ok] - vv[ok]).T))
    for m in ("siev", "sinred"):
        f = os.path.join(a.res, m, s + ".ms")
        if os.path.exists(f):
            t, k = map(int, open(f).read().split()); R[m]["ms2"] = t / k
    return R


def resumen(r):
    e = np.array(r["err"]); g = np.array(r["errg"]); qh = np.array(r["qh"]); qv = np.array(r["qv"]); ev = np.array(r["ev"])
    rob = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")
    p = lambda x, q: float(np.percentile(x, q)) if len(x) else float("nan")
    return dict(abiertos=r["na"], cobertura=100 * r["ma"] / max(r["na"], 1), cerrados=r["nc"], marcas_cerrado=r["mc"],
                err50=p(e, 50), err95=p(e, 95), err50_g=p(g, 50), err95_g=p(g, 95), a5px=100 * float((e <= 5).sum()) / max(r["na"], 1),
                saltos=r["saltos"], ruido_h=rob(qh), ruido_v=rob(qv),
                vel_falsa=100 * float((np.hypot(qh, qv) > 20).mean()) if len(qh) else float("nan"),
                vel_err50=p(ev, 50), vel_err95=p(ev, 95),
                ms=float(np.median(r["ms"])) if r["ms"] else r.get("ms2", float("nan")))


def fila(nom, m, x):
    t = f"{x['ms']:.2f} ms/ojo" if m in ("pure", "purest", "deepvog") else f"{x['ms']:.2f} ms/cuadro (2 ojos, con lectura)"
    print(f"  {nom:>8} {NOM[m]:8} | cob {x['cobertura']:5.1f} % de {x['abiertos']:6d} | cerrado {x['marcas_cerrado']:4d}/{x['cerrados']:<4d} | "
          f"err {x['err50']:.2f} / {x['err95']:5.1f} px ({x['err50_g']:.2f} / {x['err95_g']:.1f} gr) | <=5px {x['a5px']:5.1f} % | "
          f"saltos {x['saltos']:4d} | ruido {x['ruido_h']:.1f}/{x['ruido_v']:.1f} gr/s | >20gr/s {x['vel_falsa']:5.2f} % | "
          f"err vel {x['vel_err50']:.1f} / {x['vel_err95']:6.1f} | {t}")


print(f"regla de ojo abierto: {a.regla}; verdad: {a.verdad}" + (f"; revision de cerrados: {os.path.basename(a.revision_cerrados)}" if a.revision_cerrados else ""))
tot = {m: None for m in MET}; sal = {}; dud = 0
for s in a.seqs:
    R = medir(s); sal[s] = {}; dud += R["dudosos"]
    if "cortes" in R:
        print(f"  {s[:3]} corte de apertura: od {R['cortes']['od']:.2f}, oi {R['cortes']['oi']:.2f}")
    for m in MET:
        sal[s][m] = resumen(R[m]); fila(s[:3] if s[0] == "E" else s, m, sal[s][m])
        if tot[m] is None:
            tot[m] = {k: (list(v) if isinstance(v, list) else v) for k, v in R[m].items()}
        else:
            for k, v in R[m].items():
                tot[m][k] = tot[m][k] + v if k != "ms2" else tot[m].get("ms2", 0)
    print()
sal["TOTAL"] = {}
for m in MET:
    if "ms2" in tot[m]:
        tot[m]["ms2"] = float(np.mean([sal[s][m]["ms"] for s in a.seqs]))
    sal["TOTAL"][m] = resumen(tot[m]); fila("TOTAL", m, sal["TOTAL"][m])
print(f"cuadros-ojo dudosos (no cuentan): {dud}")
if a.json:
    json.dump(sal, open(a.json, "w"), indent=1)
