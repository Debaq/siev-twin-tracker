"""Pasa el set de Swirski et al. (2012, Cambridge) al formato de la Mark1, como lpw_a_mark1.py con LPW.

Swirski: 4 videos (p1-left, p1-right, p2-left, p2-right), 620x460, camara infrarroja bajo el ojo,
pupil-ellipses.txt con 150 elipses marcadas a mano por video ("f | cx cy a b angulo").
Cada cuadro se achica por ESCALA (iris ~270 px -> ~140, como la Mark1) y se pega en un lienzo
960x540 de modo que la pupila MEDIANA del video caiga donde cae el OD de la Mark1; el OI lleva el
mismo cuadro espejado (no se evalua). El resto del lienzo es el gris medio del cuadro.

    python3 -I swirski_a_mark1.py <swirski/orig> <salida>

Salida: <salida>/<video>.mjpeg y <salida>/<video>.verdad.csv (f,x,y en px del lienzo; desde 0).
"""
import glob
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ESCALA = float(os.environ.get('SW_ESCALA', '0.5'))
W, H = 960, 540
CENTRO_OD = (152, 125)   # pupila del OD en la Mark1 (igual que lpw_a_mark1.py)
CENTRO_OI = (830, 128)


def pegar(lienzo, a, x, y):
    h, w = a.shape
    X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, lienzo.shape[1]), min(y + h, lienzo.shape[0])
    if X1 > X0 and Y1 > Y0:
        lienzo[Y0:Y1, X0:X1] = a[Y0 - y:Y1 - y, X0 - x:X1 - x]


def convertir(dv, sal):
    ver = {}
    for l in open(os.path.join(dv, 'pupil-ellipses.txt')):
        if '|' in l:
            f, r = l.split('|')
            cx, cy = map(float, r.split()[:2])
            ver[int(f)] = (cx, cy)
    cuadros = sorted(glob.glob(os.path.join(dv, 'frames', '*-eye.png')), key=lambda p: int(os.path.basename(p).split('-')[0]))
    enc = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}',
                            '-r', '30', '-i', '-', '-c:v', 'mjpeg', '-q:v', '2', '-huffman', 'default', '-f', 'mjpeg',
                            sal + '.mjpeg'], stdin=subprocess.PIPE)
    mx, my = np.median(list(ver.values()), axis=0) * ESCALA
    x0, y0 = int(round(CENTRO_OD[0] - mx)), int(round(CENTRO_OD[1] - my))
    n = 0
    with open(sal + '.verdad.csv', 'w') as fv:
        fv.write('f,x,y\n')
        for i, ruta in enumerate(cuadros):
            assert int(os.path.basename(ruta).split('-')[0]) == i, f'falta el cuadro {i} en {dv}'
            im = Image.open(ruta).convert('L')
            pw, ph = int(im.width * ESCALA), int(im.height * ESCALA)
            a = np.asarray(im.resize((pw, ph), Image.LANCZOS))
            x1, y1 = int(round(CENTRO_OI[0] - (pw - mx))), int(round(CENTRO_OI[1] - my))
            lienzo = np.full((H, W), int(np.median(a)), np.uint8)
            pegar(lienzo, a, x0, y0)
            pegar(lienzo, a[:, ::-1], x1, y1)
            enc.stdin.write(lienzo.tobytes())
            if i in ver:
                fv.write(f'{i},{x0 + ver[i][0] * ESCALA:.2f},{y0 + ver[i][1] * ESCALA:.2f}\n')
            n += 1
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError(f'ffmpeg fallo en {dv}')
    k = open(sal + '.mjpeg', 'rb').read().count(b'\xff\xd8\xff')
    if k != n:
        raise RuntimeError(f'{sal}.mjpeg: {k} cuadros, esperados {n}')
    return n, len(ver)


def main():
    orig, salida = sys.argv[1], sys.argv[2]
    os.makedirs(salida, exist_ok=True)
    for dv in sorted(glob.glob(os.path.join(orig, 'p*-*'))):
        n, nv = convertir(dv, os.path.join(salida, os.path.basename(dv)))
        print(f'{os.path.basename(dv)}: {n} cuadros, {nv} marcados', flush=True)


if __name__ == '__main__':
    main()
