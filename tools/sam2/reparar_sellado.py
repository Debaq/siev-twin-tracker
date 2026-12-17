#!/usr/bin/env python
"""Repara huecos de la verdad SAM 2 de una grabacion sellada, sin usar el detector de SIEV.

Hueco: tramo de >= 5 cuadros donde la verdad dice "sin pupila" pero el umbral simple ve
una mancha oscura eliptica y solida (pupila visible). Pasa cuando SAM 2 pierde la pupila
en un parpadeo y no la retoma hasta el clic siguiente.

    reparar_sellado.py buscar fixtures/estudiantes/E06
        escribe tools/sam2/prompts/estudiantes/<carpeta>.reparo.json: los clics de antes mas
        uno al inicio de cada hueco (cuadro +2), y los tramos a recalcular por ojo
    modal run tools/sam2/modal_sam2.py::reparo --base estudiantes --seqs <carpeta>,...
        recalcula solo esos tramos y deja fixtures/.../reparo_sam2.json
    reparar_sellado.py aplicar fixtures/estudiantes/E06
        en esos tramos y ese ojo cambia pupila, abierto y conf por los recalculados (iris y
        apertura quedan como estaban, salvo donde tambien se habian perdido); respaldo en etiquetas_sam2_modal_previo.jsonl
"""
import json, shutil, sys
from pathlib import Path
import cv2, numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import prompts_sellado as P


def mancha_elipse(im, x0, x1):
    """(solidez, cx, cy, r) de la mancha oscura que mejor llena su elipse, o None."""
    v = cv2.GaussianBlur(im[:420, x0:x1], (5, 5), 0); mejor = None
    for pct in (2, 3, 5, 8):
        m = cv2.morphologyEx((v <= np.percentile(v, pct)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            a = cv2.contourArea(c)
            if not 400 <= a <= 12000 or len(c) < 5:
                continue
            (cx, cy), (w, h), _ = cv2.fitEllipse(c)
            if min(w, h) < 0.4 * max(w, h) or max(w, h) > 110:
                continue
            sol = a / (np.pi * w * h / 4 + 1e-6)
            if sol <= 1.05 and (mejor is None or sol > mejor[0]):
                mejor = (float(sol), float(cx + x0), float(cy), float(np.sqrt(a / np.pi)))
    return mejor


def buscar(seq):
    dpr = AQUI / "prompts" / seq.parent.name
    pr = json.load(open(dpr / f"{seq.name}.json"))
    L = {json.loads(l)["f"]: json.loads(l) for l in open(seq / "etiquetas_sam2_modal.jsonl")}
    M = {o: {} for o in P.LADOS}
    for f, im in P.cuadros(seq / "crudo.mkv"):
        for o, (x0, x1) in P.LADOS.items():
            if not L[f][o]["abierto"]:
                b = mancha_elipse(im, x0, x1)
                if b and b[0] >= 0.93:
                    M[o][f] = b
    tramos = []
    for o in P.LADOS:
        huecos, i = [], None
        for f in range(1, len(L) + 2):
            if f in M[o] and i is None:
                i = f
            if f not in M[o] and i is not None:
                if f - i >= 5:
                    huecos.append((i, f - 1))
                i = None
        x0, y0, x1, y1 = pr["recortes"][o]
        for a, b in huecos:
            _, cx, cy, r = M[o][a + 2]
            for q in P.prompts_ojo(o, a + 2, cx, cy, r):
                for k in ("pos", "neg"):
                    q[k] = [p for p in q[k] if x0 + 2 <= p[0] <= x1 - 2 and y0 + 2 <= p[1] <= y1 - 2]
                bx = q.get("box")
                if bx:
                    q["box"] = [max(bx[0], x0), max(bx[1], y0), min(bx[2], x1), min(bx[3], y1)]
                pr["prompts"].append(q)
            if tramos and tramos[-1]["ojo"] == o and a - tramos[-1]["hasta"] < 30:
                tramos[-1]["hasta"] = b
            else:
                tramos.append({"ojo": o, "desde": a + 2, "hasta": b})
    for t in tramos:                        # hasta que la verdad vuelva a tener pupila
        while t["hasta"] + 1 in L and not L[t["hasta"] + 1][t["ojo"]]["abierto"]:
            t["hasta"] += 1
    pr["tramos"] = tramos
    (dpr / f"{seq.name}.reparo.json").write_text(json.dumps(pr, indent=1))
    print(seq.name[:3], "tramos a reparar:", [(t["ojo"], t["desde"], t["hasta"]) for t in tramos] or "ninguno")


def aplicar(seq):
    rep = json.load(open(seq / "reparo_sam2.json"))
    et = seq / "etiquetas_sam2_modal.jsonl"
    if not (seq / "etiquetas_sam2_modal_previo.jsonl").exists():
        shutil.copy(et, seq / "etiquetas_sam2_modal_previo.jsonl")
    L = [json.loads(l) for l in open(seq / "etiquetas_sam2_modal_previo.jsonl")]  # siempre desde la corrida original
    por_f = {r["f"]: r for r in L}
    for t in rep:
        o = t["ojo"]; antes = despues = 0
        for l in t["jsonl"].splitlines():
            n = json.loads(l); v = por_f[n["f"]][o]
            antes += v["abierto"]; despues += n[o]["abierto"]
            v["pupila"], v["abierto"], v["conf"] = n[o]["pupila"], n[o]["abierto"], n[o]["conf"]
            if n[o]["abierto"] and (v["iris"] is None or v["apertura"] == 0):  # tambien se habia perdido el iris
                v["iris"], v["apertura"] = n[o]["iris"], n[o]["apertura"]
        print(f"{seq.name[:3]} {o} {t['desde']}-{t['hasta']}: con pupila {antes} -> {despues} de {t['hasta'] - t['desde'] + 1}")
    et.write_text("".join(json.dumps(r) + "\n" for r in L))


if __name__ == "__main__":
    {"buscar": buscar, "aplicar": aplicar}[sys.argv[1]](Path(sys.argv[2]))
