#!/usr/bin/env python
"""Compara las pupilas marcadas a mano (export de Annotix: .tix, o .zip COCO) con la verdad SAM 2.

    comparar.py <clave.json> <persona1.tix> [<persona2.tix>] [--verdad etiquetas_sam2_modal.jsonl] [--dir-verdad fixtures/estudiantes]

La clave debe estar en la numeracion de SAM 2 (remapear_clave.py).

Cada anotacion COCO es una pupila (poligono o caja) sobre una imagen v_XXXX.png de
elegir_cuadros.py. El ojo se decide por el lado: centro x < 480 = od (izquierda de
la imagen), si no oi. Centro humano = centro de la elipse ajustada al poligono
(5 puntos o mas) o centro de la caja. Sin anotacion en un lado = "sin pupila".

Informa, en px de 960x540: distancia entre centros humano-SAM 2 (mediana, p95,
sesgo en x e y), acuerdo en "hay pupila", y lo mismo entre las dos personas.
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np

RAIZ = Path(__file__).resolve().parents[2]
EST = RAIZ / "fixtures" / "estudiantes"


def abrir(ruta):
    """annotations.json (export COCO o TIX) o project.json (proyecto nativo) de un .zip de Annotix, o un .json suelto."""
    if str(ruta).endswith((".zip", ".tix")):
        import zipfile
        with zipfile.ZipFile(ruta) as z:
            n = [x for x in z.namelist() if x.endswith(("annotations.json", "project.json"))][0]  # export o proyecto nativo
            return json.loads(z.read(n))
    return json.load(open(ruta))


def leer_coco(ruta):
    """{(imagen sin extension, ojo): (cx, cy)}; si hay dos en el mismo lado, la de mayor area.
    Acepta COCO (annotations con segmentation/bbox) y TIX nativo (images[].annotations[].data)."""
    c = abrir(ruta)
    formas = []                                  # (imagen, puntos Nx2 o None, caja o None)
    if "categories" in c:                        # COCO
        nom = {im["id"]: Path(im["file_name"]).stem for im in c["images"]}
        for an in c["annotations"]:
            seg = an.get("segmentation")
            pts = np.array(seg[0], np.float32).reshape(-1, 2) if isinstance(seg, list) and seg and len(seg[0]) >= 6 else None
            formas.append((nom[an["image_id"]], pts, an.get("bbox")))
        vistas = set(nom.values())
    else:                                        # TIX
        vistas = set()
        for im in c["images"]:
            v = Path(im["name"]).stem
            vistas.add(v)
            for an in im.get("annotations", []):
                d = an.get("data", {})
                if d.get("points"):
                    formas.append((v, np.array([[q["x"], q["y"]] for q in d["points"]], np.float32), None))
                elif "width" in d:
                    formas.append((v, None, [d["x"], d["y"], d["width"], d["height"]]))
    sal, area = {}, {}
    for v, pts, caja in formas:
        if pts is not None and len(pts) >= 5:
            (cx, cy), _, _ = cv2.fitEllipse(pts)
            ar = cv2.contourArea(pts)
        elif pts is not None:
            cx, cy = pts.mean(0); ar = cv2.contourArea(pts)
        else:
            x, y, w, h = caja
            cx, cy, ar = x + w / 2, y + h / 2, w * h
        k = (v, "od" if cx < 480 else "oi")
        if ar > area.get(k, -1):
            sal[k], area[k] = (float(cx), float(cy)), ar
    return sal, vistas


def leer_sam(clave, verdad, est=EST):
    sal, cache = {}, {}
    for v, q in clave.items():
        if q["seq"] not in cache:
            p = Path(est) / q["seq"] / verdad
            cache[q["seq"]] = {json.loads(l)["f"]: json.loads(l) for l in open(p)} if p.exists() else None
        t = cache[q["seq"]]
        if t is None or q["f"] not in t:
            continue
        for o in ("od", "oi"):
            e = t[q["f"]].get(o) or {}
            pu = e.get("pupila")
            sal[(v, o)] = (pu["cx"], pu["cy"]) if pu and e.get("conf", 1) >= 0.5 else None
    return sal


def resumen(nombre, a, b, claves, clave):
    """a, b: dict (imagen, ojo) -> centro o None/ausente. claves: pares (imagen, ojo) a comparar."""
    d, dx, dy, ambos, solo_a, solo_b, ninguno, por = [], [], [], 0, 0, 0, 0, {}
    for k in claves:
        pa, pb = a.get(k), b.get(k)
        if pa and pb:
            ambos += 1
            e = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
            d.append(e); dx.append(pa[0] - pb[0]); dy.append(pa[1] - pb[1])
            por.setdefault(clave[k[0]]["seq"][:3], []).append(e)
        elif pa:
            solo_a += 1
        elif pb:
            solo_b += 1
        else:
            ninguno += 1
    print(f"\n== {nombre}: {len(claves)} ojos comparados")
    print(f"  pupila en los dos {ambos}, solo en el primero {solo_a}, solo en el segundo {solo_b}, en ninguno {ninguno}")
    if d:
        d = np.array(d)
        print(f"  distancia entre centros: mediana {np.median(d):.2f} px, p95 {np.percentile(d, 95):.2f} px, max {d.max():.2f} px")
        print(f"  sesgo (primero - segundo): x {np.median(dx):+.2f} px, y {np.median(dy):+.2f} px")
        print("  mediana por persona:", "  ".join(f"{p} {np.median(v):.2f}" for p, v in sorted(por.items())))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("clave"); a.add_argument("coco", nargs="+")
    a.add_argument("--verdad", default="etiquetas_sam2_modal.jsonl")
    a.add_argument("--dir-verdad", default=str(EST), help="carpeta con <grabacion>/<verdad>")
    a = a.parse_args()
    clave = json.load(open(a.clave))["cuadros"]
    sam = leer_sam(clave, a.verdad, a.dir_verdad)
    hum = []
    for r in a.coco:
        h, vistas = leer_coco(r)
        hum.append((Path(r).stem, h, vistas))
    for nom, h, vistas in hum:
        ks = [k for k in sam if k[0] in vistas]
        sin = sorted({v for v in vistas if (v, "od") not in sam})
        if sin:
            print(f"{nom}: {len(sin)} imagenes sin verdad SAM 2 (no se comparan)")
        resumen(f"{nom} contra SAM 2", h, sam, ks, clave)
    if len(hum) == 2:
        ks = [(v, o) for v in sorted(hum[0][2] & hum[1][2]) for o in ("od", "oi")]
        resumen(f"{hum[0][0]} contra {hum[1][0]}", hum[0][1], hum[1][1], ks, clave)


if __name__ == "__main__":
    main()
