#!/usr/bin/env python
"""Figuras de ejemplo para las instrucciones de etiquetado (bien / mal).

Usa la grabacion de desarrollo mark1_dev1 (no es parte de la validacion).
    ejemplos.py <carpeta_salida>
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

RAIZ = Path(__file__).resolve().parents[2]
SEQ = RAIZ / "fixtures" / "mark1_dev1"
VERDE, ROJO, AMAR = (80, 220, 80), (60, 60, 235), (40, 200, 255)


def visible(im, e):
    """Poligono de la pupila visible: pixeles oscuros dentro de la elipse de SAM 2 agrandada."""
    m = np.zeros(im.shape, np.uint8)
    cv2.ellipse(m, ((e["cx"], e["cy"]), (2.3 * e["a"], 2.3 * e["b"]), e["ang"]), 255, -1)
    dentro = im[m > 0]
    u = (np.percentile(dentro, 10) + np.percentile(dentro, 90)) / 2
    b = ((cv2.GaussianBlur(im, (5, 5), 0) < u) & (m > 0)).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))    # tapa los reflejos
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = cv2.convexHull(max(cs, key=cv2.contourArea))
    n = len(c)
    return c[np.linspace(0, n, 9, endpoint=False).astype(int) % n].reshape(-1, 2) if n > 9 else c.reshape(-1, 2)


def dibuja(im, e, pts, color, titulo, sub, z=3, w=300, h=230):
    x0 = int(np.clip(e["cx"] - w / 2, 0, im.shape[1] - w)); y0 = int(np.clip(e["cy"] - h / 2, 0, im.shape[0] - h))
    c = cv2.cvtColor(cv2.resize(im[y0:y0 + h, x0:x0 + w], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    if pts is not None:
        p = ((np.asarray(pts, float) - [x0, y0]) * z).astype(np.int32)
        cv2.polylines(c, [p], True, color, 2, cv2.LINE_AA)
        for q in p:
            cv2.circle(c, tuple(int(v) for v in q), 6, color, -1, cv2.LINE_AA)
            cv2.circle(c, tuple(int(v) for v in q), 6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(c, (0, 0), (c.shape[1], 62), (25, 25, 25), -1)
    cv2.putText(c, titulo, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    cv2.putText(c, sub, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.rectangle(c, (0, 0), (c.shape[1] - 1, c.shape[0] - 1), color, 6)
    return c


def elipse_pts(e, k, n=9):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); a = np.deg2rad(e["ang"])
    x, y = k * e["a"] * np.cos(t), k * e["b"] * np.sin(t)
    return np.stack([e["cx"] + x * np.cos(a) - y * np.sin(a), e["cy"] + x * np.sin(a) + y * np.cos(a)], 1)


def main(sal):
    sal = Path(sal); sal.mkdir(parents=True, exist_ok=True)
    T = {json.loads(l)["f"]: json.loads(l) for l in open(SEQ / "etiquetas_sam2.jsonl")}
    lee = lambda f: cv2.imread(str(SEQ / "pgm" / f"{f:06d}.pgm"), 0)
    ok = lambda o, lo, hi: [f for f, t in T.items() if t.get(o) and t[o].get("pupila") and lo <= t[o]["apertura"] < hi and t[o]["conf"] > 0.7]
    abi, med = ok("od", 0.72, 2), ok("od", 0.38, 0.5)
    cer = [f for f, t in T.items() if t.get("od") and not t["od"].get("pupila") and t["od"]["apertura"] < 0.05]
    fa, fm, fc = abi[len(abi) // 2], med[len(med) // 2], cer[len(cer) // 2]
    ia, ea = lee(fa), T[fa]["od"]["pupila"]
    im_, em = lee(fm), T[fm]["od"]["pupila"]
    ic = lee(fc); ec = T[max(f for f in abi if f < fc)]["od"]["pupila"] if any(f < fc for f in abi) else ea
    pa = visible(ia, ea)
    cv2.imwrite(str(sal / "1_bien.png"), dibuja(ia, ea, pa, VERDE, "BIEN", "8 a 10 puntos sobre el borde de la pupila"))
    cv2.imwrite(str(sal / "2_bien_parpado.png"), dibuja(im_, em, visible(im_, em), VERDE, "BIEN: parpado encima", "Marca solo la parte de pupila que se ve"))
    cv2.imwrite(str(sal / "3_bien_cerrado.png"), dibuja(ic, ec, None, VERDE, "BIEN: ojo cerrado", "No se marca nada en este ojo"))
    cv2.imwrite(str(sal / "4_mal_iris.png"), dibuja(ia, ea, elipse_pts(T[fa]["od"]["iris"], 1.0), ROJO, "MAL: eso es el iris", "La pupila es solo el circulo negro del centro"))
    cv2.imwrite(str(sal / "5_mal_pocos.png"), dibuja(ia, ea, pa[::3][:3], ROJO, "MAL: muy pocos puntos", "Con 3 o 4 puntos se pierde la forma"))
    cv2.imwrite(str(sal / "6_mal_suelto.png"), dibuja(ia, ea, elipse_pts(ea, 1.3), ROJO, "MAL: demasiado grande", "Los puntos van justo donde cambia de negro a gris"))
    cv2.imwrite(str(sal / "7_mal_parpado.png"), dibuja(im_, em, elipse_pts(em, 1.0) + [0, -em["b"] * 0.55], ROJO, "MAL: adivina lo tapado", "No dibujes la pupila por debajo del parpado"))
    comp = cv2.cvtColor(ia, cv2.COLOR_GRAY2BGR)
    for o, col in (("od", VERDE), ("oi", VERDE)):
        e = T[fa][o].get("pupila")
        if e:
            cv2.polylines(comp, [visible(ia, e).astype(np.int32)], True, col, 2, cv2.LINE_AA)
    cv2.imwrite(str(sal / "0_cuadro_completo.png"), comp)
    print("cuadros:", fa, fm, fc)


if __name__ == "__main__":
    main(sys.argv[1])
