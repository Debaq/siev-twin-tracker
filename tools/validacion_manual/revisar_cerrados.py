"""Pagina local para revisar a mano la clase de ojo cerrado de la verdad SAM 2 (seccion VI-A del paper).

Muestra cada ojo-cuadro que la verdad marca como cerrado (sin pupila y apertura < 0,1), en la numeracion de
SAM 2 (decodificacion por defecto de ffmpeg), sin ninguna marca de seguidor. Clic rota: nada -> pupila
visible (sale de la clase) -> ojo abierto sin pupila visible (se queda) -> nada. "Exportar" descarga el JSON
en el formato de data/truth_sam2/closed_review.json, que lee evaluar_mark1.py --revision-cerrados.

    python3 -I tools/validacion_manual/revisar_cerrados.py <dir_grabaciones> <carpeta_salida> \
        [--verdad data/truth_sam2] [--seqs E09 ... E16] [--previa closed_review.json]

<dir_grabaciones>/<seq>*/crudo.mkv (no se publican). La salida (index.html + img/) queda en local: son
imagenes de ojos de voluntarios, no se sube a ningun servicio. --previa carga una revision anterior.
"""
import argparse, collections, glob, json, os, subprocess
import numpy as np, cv2

AQUI = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("videos"); ap.add_argument("salida")
ap.add_argument("--verdad", default=os.path.join(AQUI, "..", "..", "data", "truth_sam2"))
ap.add_argument("--archivo-verdad", default="truth_sam2.jsonl")
ap.add_argument("--seqs", nargs="+", default=[f"E{k:02d}" for k in range(9, 17)])
ap.add_argument("--previa")
a = ap.parse_args()

previa = json.load(open(a.previa)) if a.previa else {}
def estado(s, o, f):
    for clave, v in (("pupil_visible", 1), ("open_no_pupil", 2)):
        if any(s == x and o == y and c <= f <= d for x, y, c, d in previa.get(clave, [])):
            return v
    return 0

items = []
for s in a.seqs:
    dv = sorted(glob.glob(os.path.join(a.verdad, s + "*")))[0]   # E09 o E09_<fecha> (repo de desarrollo)
    ver = [json.loads(l) for l in open(os.path.join(dv, a.archivo_verdad))]
    for o in ("od", "oi"):
        for i, q in enumerate(ver):
            e = q[o]
            if (not e.get("abierto", True)) and (e.get("apertura") or 0) < 0.1:
                items.append(dict(s=s, o=o, f=i + 1, m=estado(s, o, i + 1)))

os.makedirs(os.path.join(a.salida, "img"), exist_ok=True)
quiero = collections.defaultdict(list)
for it in items:
    quiero[(it["s"], it["f"])].append(it)
for s in a.seqs:
    d = sorted(glob.glob(os.path.join(a.videos, s + "*")))[0]
    # decodificacion por defecto = numeracion de SAM 2 y de los seguidores (no usar -fps_mode passthrough)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", os.path.join(d, "crudo.mkv"), "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    c = 0
    while (b := p.stdout.read(960 * 540)) and len(b) == 960 * 540:
        c += 1
        for it in quiero.get((s, c), []):
            fr = np.frombuffer(b, np.uint8).reshape(540, 960)
            h = fr[60:420, :480] if it["o"] == "od" else fr[60:420, 480:]   # mitad del ojo, sin bordes
            cv2.imwrite(os.path.join(a.salida, "img", f"{s}_{it['o']}_{c}.jpg"), h, [cv2.IMWRITE_JPEG_QUALITY, 88])
    p.wait()
html = open(os.path.join(AQUI, "revisar_cerrados.html")).read().replace("/*DATOS*/[]", json.dumps(items))
open(os.path.join(a.salida, "index.html"), "w").write(html)
print(f"{len(items)} ojos-cuadro cerrados; abrir {os.path.join(a.salida, 'index.html')}")
