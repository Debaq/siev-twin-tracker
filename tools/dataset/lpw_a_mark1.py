"""Pasa videos de LPW (Tonsen et al. 2016) al formato de la Mark1 para probar el pipeline.

LPW: un ojo muy de cerca, 640x480, 95 fps, centro de pupila anotado por cuadro.
Mark1: 960x540 con los dos ojos (iris ~140 px de ancho). Cada cuadro de LPW se
achica por ESCALA (iris ~350 px -> ~140) y se pega de modo que la pupila MEDIANA
del video caiga donde cae el OD en la Mark1 (un corrimiento fijo por video, como
el operador que centra la mascara; en LPW la pupila cae en cualquier parte);
el OI lleva el mismo cuadro espejado (copia, no se evalua aparte). El resto del
lienzo es el gris medio del cuadro.

    python3 -I lpw_a_mark1.py <LPW/LPW> <salida> 1 2 3 4     (personas)

Salida: <salida>/<persona>_<video>.mjpeg (Huffman estandar, lo lee zune) y
<salida>/<persona>_<video>.verdad.csv (f,x,y en px del lienzo; desde 0).
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

# LPW_ESCALA=1.0: el cuadro de LPW a tamaño completo en un lienzo 2,5 veces mayor (misma
# disposicion; para medir cuanto pesa el achicado). Por defecto 0,4 = tamaño de la Mark1.
ESCALA = float(os.environ.get('LPW_ESCALA', '0.4'))
K = ESCALA / 0.4
W, H = int(round(960 * K)), int(round(540 * K))
CENTRO_OD = (152 * K, 125 * K)   # pupila del OD en la Mark1 (fixtures/mark1_dev1, SAM 2)
CENTRO_OI = (830 * K, 128 * K)


def pegar(lienzo, a, x, y):
    """Pega a en (x, y) recortando lo que sale del lienzo."""
    h, w = a.shape
    X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, lienzo.shape[1]), min(y + h, lienzo.shape[0])
    if X1 > X0 and Y1 > Y0:
        lienzo[Y0:Y1, X0:X1] = a[Y0 - y:Y1 - y, X0 - x:X1 - x]


def convertir(avi, txt, sal):
    ver = [tuple(map(float, l.split())) for l in open(txt) if l.strip()]
    dec = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', avi, '-vf', 'format=gray', '-fps_mode', 'passthrough',
                            '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}',
                            '-r', '95', '-i', '-', '-c:v', 'mjpeg', '-q:v', '2', '-huffman', 'default', '-f', 'mjpeg',
                            sal + '.mjpeg'], stdin=subprocess.PIPE)
    pw, ph = int(640 * ESCALA), int(480 * ESCALA)
    mx, my = np.median([v for v in ver if v[0] > 0], axis=0) * ESCALA
    x0, y0 = int(round(CENTRO_OD[0] - mx)), int(round(CENTRO_OD[1] - my))
    x1, y1 = int(round(CENTRO_OI[0] - (pw - mx))), int(round(CENTRO_OI[1] - my))
    n = 0
    with open(sal + '.verdad.csv', 'w') as fv:
        fv.write('f,x,y\n')
        while True:
            b = dec.stdout.read(640 * 480)
            if len(b) < 640 * 480:
                break
            im = Image.frombytes('L', (640, 480), b)
            if (pw, ph) != (640, 480):
                im = im.resize((pw, ph), Image.LANCZOS)
            a = np.asarray(im)
            lienzo = np.full((H, W), int(np.median(a)), np.uint8)
            pegar(lienzo, a, x0, y0)
            pegar(lienzo, a[:, ::-1], x1, y1)
            enc.stdin.write(lienzo.tobytes())
            if n < len(ver) and ver[n][0] > 0:
                fv.write(f'{n},{x0 + ver[n][0] * ESCALA:.2f},{y0 + ver[n][1] * ESCALA:.2f}\n')
            n += 1
    enc.stdin.close()
    if dec.wait() or enc.wait():
        raise RuntimeError(f'ffmpeg fallo en {avi}')
    if n != len(ver):
        print(f'AVISO {avi}: {n} cuadros, {len(ver)} anotaciones', file=sys.stderr)
    k = open(sal + '.mjpeg', 'rb').read().count(b'\xff\xd8\xff')
    if k != n:
        raise RuntimeError(f'{sal}.mjpeg: {k} cuadros, esperados {n}')
    return n


def main():
    lpw, salida, personas = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(salida, exist_ok=True)
    for p in personas:
        for f in sorted(os.listdir(os.path.join(lpw, p))):
            if f.endswith('.avi'):
                base = os.path.join(lpw, p, f[:-4])
                n = convertir(base + '.avi', base + '.txt', os.path.join(salida, f'{p}_{f[:-4]}'))
                print(f'{p}/{f}: {n} cuadros', flush=True)


if __name__ == '__main__':
    main()
