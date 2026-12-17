"""Convierte secuencias sinteticas (tools/sintetico, Modal) en mitades por ojo para siev_ojo.

Uso:
    python3 -I convertir_sintetico.py <dir_sintetico> <salida> [cada]

Mismo formato que convertir_annotix.py, a la escala que ve la red en la app
(960 px reducidos 3x = 640 px reducidos 2x):
  - cuadro 960x540 -> promedio de bloques 3x3 -> 320x180;
  - mitad izquierda = OD; mitad derecha = OI espejada (nasal a la derecha).

Etiqueta (presente, cx, cy, r) del iris en px de la mitad reducida:
  - centro = centro de la elipse de la pupila (mascara completa del render);
  - r = semieje mayor de la pupila * radio del iris / radio de la pupila (mm),
    el semieje mayor no se acorta con la mirada oblicua;
  - presente si la pupila se ve > 50 % (`abierto`), ausente si se ve < 10 %;
    lo de entremedio (entrecerrado, parpadeo a medias) se descarta: no hay
    centro confiable y no debe ensenarle a la red que un ojo achinado es cerrado.

Con CONV_TAPADAS=1 se guardan SOLO las mitades de entremedio (10-50 % visible), como
presentes y con el centro de la pupila completa (`pupila_completa`, desde la tanda 3):
sirve para probar si la red aprende el centro tapado. Los npz salen con prefijo `tap_`.

Se toma 1 de cada `cada` cuadros (defecto 4; a 120 fps los vecinos son casi iguales).
Salida: <salida>/<secuencia>.npz (imgs uint8 [M,180,160], lab float32 [M,4],
cuadro int32, lado uint8) e indice.json.
"""

import glob
import json
import os
import subprocess
import sys

import numpy as np

W, H, D = 960, 540, 3


def convertir(sec, salida, cada):
    esc = json.load(open(os.path.join(sec, "escena.json")))
    iris_mm = esc["ojo"]["iris_r"]
    ver = [json.loads(l) for l in open(os.path.join(sec, "verdad.jsonl"))]
    extra = [json.loads(l) for l in open(os.path.join(sec, "verdad_extra.jsonl"))]
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", os.path.join(sec, "video.mjpeg"),
                          "-vf", "format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (W * H)
    if n != len(ver) or n != len(extra) or len(raw) != n * W * H:
        raise RuntimeError(f"{sec}: {n} cuadros, {len(ver)} verdad, {len(extra)} extra")
    v = np.frombuffer(raw, np.uint8).reshape(n, H, W)
    imgs, labs, cuadros, lados = [], [], [], []
    desc = 0
    tapadas = os.environ.get("CONV_TAPADAS") == "1"
    for i in range(0, n, cada):
        a = v[i].reshape(H // D, D, W // D, D).mean(axis=(1, 3))
        a = np.clip(a + 0.5, 0, 255).astype(np.uint8)
        m = a.shape[1] // 2
        for lado, o in ((0, "od"), (1, "oi")):
            frac = extra[i][o + "_visible"]
            s = ver[i][o]
            if tapadas:
                p = s.get("pupila_completa")
                if not (p and 0.1 <= frac <= 0.5):
                    desc += 1
                    continue
                cx, cy = p["cx"] / D, p["cy"] / D
                r = p["a"] * iris_mm / (s["diam_mm"] / 2) / D
                if lado == 1:
                    cx = 2 * m - cx
                lab = (1.0, cx, cy, r)
            elif s["abierto"] and s["pupila"]:
                p = s["pupila"]
                cx, cy = p["cx"] / D, p["cy"] / D
                r = p["a"] * iris_mm / (s["diam_mm"] / 2) / D
                if lado == 1:
                    cx = 2 * m - cx
                lab = (1.0, cx, cy, r)
            elif frac < 0.1:
                lab = (0.0, 0.0, 0.0, 0.0)
            else:
                desc += 1
                continue
            h = a[:, :m] if lado == 0 else a[:, m:][:, ::-1]
            imgs.append(np.ascontiguousarray(h))
            labs.append(lab)
            cuadros.append(ver[i]["f"])
            lados.append(lado)
    nombre = ("tap_" if tapadas else "") + os.path.basename(os.path.normpath(sec))
    if not imgs:
        return {"secuencia": nombre, "cuadros": n, "mitades": 0, "con_iris": 0, "sin_iris": 0, "descartadas": desc, "r_mediana": None}
    labs = np.asarray(labs, np.float32)
    np.savez_compressed(os.path.join(salida, nombre + ".npz"), imgs=np.stack(imgs), lab=labs,
                        cuadro=np.asarray(cuadros, np.int32), lado=np.asarray(lados, np.uint8))
    con = labs[:, 0] > 0
    return {"secuencia": nombre, "cuadros": n, "mitades": len(imgs), "con_iris": int(con.sum()),
            "sin_iris": int((~con).sum()), "descartadas": desc,
            "r_mediana": round(float(np.median(labs[con, 3])), 1) if con.any() else None}


def main():
    origen, salida = sys.argv[1], sys.argv[2]
    cada = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    os.makedirs(salida, exist_ok=True)
    indice = []
    for sec in sorted(glob.glob(os.path.join(origen, "sint_*"))):
        fila = convertir(sec, salida, cada)
        print(fila, flush=True)
        indice.append(fila)
    json.dump(indice, open(os.path.join(salida, "indice.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
