"""DeepVOG preentrenado sobre bases publicas, en las mismas condiciones que PuRe/PuReST:
  lpw      LPW original 640x480 (como correr_pure sobre el .avi)
  lpwp     LPW achicado a 256x192 (Lanczos, MJPEG calidad 2, sin lienzo)
  swirski  imagenes originales 620x460 (<dir>/frames/%d-eye.png)
Cuadro completo -> gris /255 -> 240x320 (preprocesado de los autores); centro de fit_ellipse llevado a px de la
imagen ORIGINAL (en lpwp: px del cuadro achicado / 0,4). Confianza = computeEllipseConfidence; 0 si no hay elipse.
uso: correr_deepvog_pub.py <modo> <entrada> <salida.csv>"""
import sys, os, subprocess, tempfile, time
import numpy as np
from skimage.transform import resize
sys.path.insert(0, os.environ.get("DEEPVOG_DIR", "externos/DeepVOG"))
from deepvog.model.DeepVOG_model import load_DeepVOG
from deepvog.draw_ellipse import fit_ellipse
from deepvog.CheckEllipse import computeEllipseConfidence

modo, ent, sal = sys.argv[1:4]
B = 32
if modo == "lpw":
    src, W, H, k = ["-i", ent], 640, 480, 1.0
elif modo == "lpwp":
    tmp = tempfile.mkdtemp(); mj = os.path.join(tmp, "p.avi")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", ent, "-vf", "scale=256:192:flags=lanczos",
                    "-c:v", "mjpeg", "-q:v", "2", mj], check=True)
    src, W, H, k = ["-i", mj], 256, 192, 0.4
elif modo == "swirski":
    src, W, H, k = ["-start_number", "0", "-i", os.path.join(ent, "frames", "%d-eye.png")], 620, 460, 1.0
p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", *src, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                     stdout=subprocess.PIPE)
m = load_DeepVOG()
fh = open(sal + ".tmp", "w"); fh.write("f,x,y,ancho,alto,angulo,confianza,ms\n")
idx = 0; fin = False
while not fin:
    fr = []
    while len(fr) < B:
        b = p.stdout.read(W * H)
        if len(b) < W * H: fin = True; break
        fr.append(np.frombuffer(b, np.uint8).reshape(H, W))
    if not fr: break
    t0 = time.perf_counter()
    X = np.zeros((len(fr), 240, 320, 3))
    for i, a in enumerate(fr):
        X[i] = resize(a / 255.0, (240, 320)).reshape(240, 320, 1)
    Y = m.predict(X, verbose=0, batch_size=len(fr)); ms_l = (time.perf_counter() - t0) * 1000 / len(fr)
    for i in range(len(fr)):
        pr = Y[i, :, :, 1]; e = fit_ellipse(pr)
        if e is None:
            cx = cy = w = h = ang = conf = 0.0
        else:
            c, w, h, rad = e[2], e[3], e[4], e[5]
            conf = float(computeEllipseConfidence(pr, c, w, h, rad))
            cx = c[0] * W / 320 / k; cy = c[1] * H / 240 / k; ang = np.rad2deg(rad)
        fh.write(f"{idx + i},{cx:.3f},{cy:.3f},{w:.3f},{h:.3f},{ang:.3f},{conf:.5f},{ms_l:.3f}\n")
    idx += len(fr)
fh.close(); os.rename(sal + ".tmp", sal)
print(sal, idx)
