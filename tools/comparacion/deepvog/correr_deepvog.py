"""DeepVOG preentrenado (pydsgz/DeepVOG, pesos publicados) sobre E09-E16, sin reentrenar.
Entrada: la misma mitad de 480x540 que PuRe/PuReST (OD x 0-480, OI x 480-960 del cuadro 960x540),
preprocesada como el inferidor de los autores (gris /255, redimension a 240x320).
Centro = elipse de fit_ellipse sobre el mapa de pupila (umbral 0,5); confianza = computeEllipseConfidence.
Marca = elipse ajustada (centro > 0); la confianza se guarda, sin umbral. Coordenadas en px de 960x540.
Compatibilidad con numpy 2 / matplotlib actuales: np.mat -> np.asmatrix, parte real de los parametros, import
matplotlib.patches (compatibilidad_deepvog.patch). Uso: correr_deepvog.py <crudo.mkv> <salida_dir> <seq> [region]
Con "region": la region ocular del rastreador (360x270: OD x 0-360, OI x 600-960, y 54-324), que ya es 4:3 y
se reduce a 320x240 sin deformar."""
import sys, os, subprocess, time
import numpy as np
from skimage.transform import resize
sys.path.insert(0, os.environ.get("DEEPVOG_DIR", "externos/DeepVOG"))
from deepvog.model.DeepVOG_model import load_DeepVOG
from deepvog.draw_ellipse import fit_ellipse
from deepvog.CheckEllipse import computeEllipseConfidence

mkv, out, seq = sys.argv[1:4]
REG = len(sys.argv) > 4 and sys.argv[4] == "region"
W, H, B = 960, 540, 32
m = load_DeepVOG()
p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", mkv, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                     stdout=subprocess.PIPE)
f_od = open(os.path.join(out, f"{seq}_od.csv.tmp"), "w"); f_oi = open(os.path.join(out, f"{seq}_oi.csv.tmp"), "w")
for fh in (f_od, f_oi): fh.write("f,x,y,ancho,alto,angulo,confianza,ms\n")
EYES = (("od", 0, f_od), ("oi", 600 if REG else 480, f_oi))
CW, CH, Y0 = (360, 270, 54) if REG else (480, 540, 0)
idx = 0; fin = False
while not fin:
    fr = []
    while len(fr) < B:
        b = p.stdout.read(W * H)
        if len(b) < W * H: fin = True; break
        fr.append(np.frombuffer(b, np.uint8).reshape(H, W))
    if not fr: break
    for o, x0, fh in EYES:
        t0 = time.perf_counter()
        X = np.zeros((len(fr), 240, 320, 3))
        for i, a in enumerate(fr):
            X[i] = resize(a[Y0:Y0 + CH, x0:x0 + CW] / 255.0, (240, 320)).reshape(240, 320, 1)
        Y = m.predict(X, verbose=0, batch_size=len(fr))
        ms_lote = (time.perf_counter() - t0) * 1000
        for i in range(len(fr)):
            t1 = time.perf_counter()
            pr = Y[i, :, :, 1]; e = fit_ellipse(pr)
            if e is None:
                cx = cy = w = h = ang = conf = 0.0
            else:
                c, w, h, rad = e[2], e[3], e[4], e[5]
                conf = float(computeEllipseConfidence(pr, c, w, h, rad))
                cx = c[0] * CW / 320 + x0; cy = c[1] * CH / 240 + Y0; ang = np.rad2deg(rad)
            ms = ms_lote / len(fr) + (time.perf_counter() - t1) * 1000
            fh.write(f"{idx + i},{cx:.3f},{cy:.3f},{w:.3f},{h:.3f},{ang:.3f},{conf:.5f},{ms:.3f}\n")
    idx += len(fr)
    print(seq, idx, flush=True)
for fh in (f_od, f_oi): fh.close()
for o in ("od", "oi"):
    os.rename(os.path.join(out, f"{seq}_{o}.csv.tmp"), os.path.join(out, f"{seq}_{o}.csv"))
