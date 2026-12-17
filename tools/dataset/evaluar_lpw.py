"""Evalua trazas de `reprocesar` sobre LPW pasado a la Mark1 (lpw_a_mark1.py).

    python3 -I evaluar_lpw.py <dir_lpw_mark1> <dir_trazas> [<dir_trazas> ...]

Solo OD (el OI es la copia espejada). Error en px de LPW original (/ESCALA),
como lo reporta la literatura: tasa de deteccion = % de cuadros anotados con
marca a <= 5 px de la verdad. Desplazamiento traza -> lienzo fijo por la
geometria de la config (OD: (0, alto*0.1)), sin ajuste contra la verdad.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

ESCALA = 0.4
OFF = (0.0, 54.0)  # geometria(cfg, 960, 540)['right']


def evaluar(dv, dt):
    filas, tot = [], {'n': 0, 'marca': 0, 'err': []}
    for fv in sorted(glob.glob(os.path.join(dv, '*.verdad.csv'))):
        nombre = os.path.basename(fv)[:-len('.verdad.csv')]
        ft = os.path.join(dt, f'{os.path.basename(os.path.normpath(dv))}_{nombre}.jsonl')
        if not os.path.exists(ft):
            continue
        tr = {}
        for l in open(ft):
            q = json.loads(l)
            if q['eye'] == 'right' and q.get('raw_x') is not None:
                tr[q['frame_idx']] = (q['raw_x'] + OFF[0], q['raw_y'] + OFF[1])
        v = {int(r['f']): (float(r['x']), float(r['y'])) for r in csv.DictReader(open(fv))}
        err = np.array([np.hypot(tr[f][0] - x, tr[f][1] - y) / ESCALA for f, (x, y) in v.items() if f in tr])
        filas.append((nombre, len(v), len(err), err))
        tot['n'] += len(v); tot['marca'] += len(err); tot['err'].append(err)
    return filas, tot


def main():
    dv = sys.argv[1]
    for dt in sys.argv[2:]:
        filas, tot = evaluar(dv, dt)
        print(f'\n== {dt}')
        print(f'{"video":<8} {"cuadros":>7} {"cob%":>6} {"det5%":>6} {"err50":>6} {"err95":>6}')
        for nombre, n, m, e in filas:
            print(f'{nombre:<8} {n:>7} {100 * m / n:6.1f} {100 * (e <= 5).sum() / n:6.1f} '
                  f'{np.median(e) if m else float("nan"):6.2f} {np.percentile(e, 95) if m else float("nan"):6.1f}')
        e = np.concatenate(tot['err'])
        print(f'{"TOTAL":<8} {tot["n"]:>7} {100 * tot["marca"] / tot["n"]:6.1f} {100 * (e <= 5).sum() / tot["n"]:6.1f} '
              f'{np.median(e):6.2f} {np.percentile(e, 95):6.1f}')


if __name__ == '__main__':
    main()
