#!/usr/bin/env python3
"""Paired per-person statistics, SIEV vs PuReST, from the JSON written by evaluar_mark1.py.

    python3 -I tools/comparacion/estadistica_mark1.py data/measure2_E09-E16/relativa.json \
        [--titulo "..."] [--semilla 0] [--n 20000]

Per person: difference SIEV - PuReST; mean difference with a 95 % percentile bootstrap CI
(resampling persons); exact two-sided Wilcoxon signed-rank test (all 2^n sign flips);
Holm correction over the three primary metrics (closed-eye marks, p95 error, frames within 5 px);
d_z = mean / sd of the differences.
"""
import argparse
import itertools
import json

import numpy as np

METRICAS = [  # nombre, primaria, mayor es mejor
    ("cerrado", True, False),
    ("err95", True, False),
    ("a5px", True, True),
    ("err50", False, False),
    ("vel_falsa", False, False),
    ("cobertura", False, True),
]


def valor(r, m):
    if m == "cerrado":
        return 100.0 * r["marcas_cerrado"] / r["cerrados"]
    return r[m]


def wilcoxon_exacto(d):
    d = np.asarray([x for x in d if x != 0.0])
    n = len(d)
    rangos = np.argsort(np.argsort(np.abs(d))) + 1.0
    # rangos promedio en empates
    a = np.abs(d)
    for v in np.unique(a):
        idx = a == v
        rangos[idx] = rangos[idx].mean()
    w = rangos[d > 0].sum()
    total = rangos.sum()
    dist = [sum(r for r, s in zip(rangos, signos) if s) for signos in itertools.product((0, 1), repeat=n)]
    dist = np.array(dist)
    centro = total / 2
    return float(np.mean(np.abs(dist - centro) >= abs(w - centro) - 1e-9))


def holm(ps):
    orden = np.argsort(ps)
    m = len(ps)
    aj = np.empty(m)
    acc = 0.0
    for k, i in enumerate(orden):
        acc = max(acc, min(1.0, (m - k) * ps[i]))
        aj[i] = acc
    return aj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--a", default="siev")
    ap.add_argument("--b", default="purest")
    ap.add_argument("--titulo", default="")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    R = json.load(open(a.json))
    personas = [s for s in R if s.startswith("E") and a.a in R[s] and a.b in R[s]]
    filas = []
    for m, prim, mayor in METRICAS:
        d = np.array([valor(R[s][a.a], m) - valor(R[s][a.b], m) for s in personas])
        rng = np.random.default_rng(a.semilla)
        boot = d[rng.integers(0, len(d), size=(a.n, len(d)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        mejor = int(np.sum(d > 0)) if mayor else int(np.sum(d < 0))
        filas.append(dict(m=m, prim=prim, d=d, lo=lo, hi=hi, mejor=mejor, p=wilcoxon_exacto(d),
                          dz=d.mean() / d.std(ddof=1)))
    prim = [f for f in filas if f["prim"]]
    for f, h in zip(prim, holm(np.array([f["p"] for f in prim]))):
        f["holm"] = h
    n = len(personas)
    print(f"== {a.titulo}{a.a} - {a.b} por persona (n={n}); media de la diferencia e IC 95 % bootstrap; "
          f"Wilcoxon exacto dos colas; Holm sobre las 3 primarias")
    for f in filas:
        h = f"Holm={f['holm']:.3f}" if f["prim"] else " " * 10
        print(f"  {f['m']:<10} {'primaria ' if f['prim'] else 'explorat.'} dif {f['d'].mean():+7.2f} "
              f"IC95 [{f['lo']:+8.2f}, {f['hi']:+8.2f}] | {a.a} mejor en {f['mejor']}/{n} | "
              f"p={f['p']:.3f} {h} | d_z={f['dz']:+.2f}")


if __name__ == "__main__":
    main()
