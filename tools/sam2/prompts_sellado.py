#!/usr/bin/env python
"""Clics SAM 2 para grabaciones selladas (fixtures/estudiantes), sin usar el detector de SIEV.

La pupila de cada clic sale de un umbral simple: la mancha oscura mas redonda de
cada lado de la imagen. Regla, igual para todas las grabaciones:
  - cuadro 1: la mejor mancha que haya (aunque el ojo este a medio cerrar); si no
    es redonda, se agrega ademas el primer cuadro siguiente donde si lo es;
  - cada --cada cuadros (1+cada, 1+2*cada, ...): el primer cuadro, buscando hasta
    --ventana cuadros hacia adelante, donde la mancha es redonda (>= --redondez) y
    esta a menos de --salto px del clic anterior de ese ojo. Si no hay, ese punto
    se salta.
Recortes por ojo: cubren el recorrido de la mancha (1 de cada 10 cuadros) con margen.
Cada clic se revisa a ojo en los mosaicos (--mosaicos DIR, fuera del repo: son
cuadros sellados) y se veta con --vetar "od:1201,oi:801".

    prompts_sellado.py fixtures/estudiantes/E01 --mosaicos /tmp/x

Escribe tools/sam2/prompts/estudiantes/<carpeta>.json (formato de etiquetar.py).
"""
import argparse, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

R_IRIS = 68.0   # radio nominal del iris en la Mark1 a 960x540 (px); solo ubica los clics


def prompts_ojo(ojo, f, cx, cy, r, R=R_IRIS):
    """Clics de pupila, iris y abertura. Las distancias de iris y abertura van en radios
    de iris y no de pupila: con la pupila dilatada (r ~ 40 px) los multiplos de r de
    prompts_clinica caen fuera del iris y SAM 2 agranda la pupila hasta la caja."""
    R = max(R, r + 12.0)
    m = r + 0.45 * (R - r)                  # mitad del anillo del iris
    P = lambda x, y: [round(x, 1), round(y, 1)]
    return [
        {"f": f, "ojo": ojo, "obj": "pupila", "pos": [P(cx, cy)],
         "neg": [P(cx - m, cy), P(cx + m, cy), P(cx, cy + m)],
         "box": [round(cx - 1.12 * r), round(cy - 1.12 * r), round(cx + 1.12 * r), round(cy + 1.12 * r)]},
        {"f": f, "ojo": ojo, "obj": "iris", "pos": [P(cx - m, cy), P(cx + m, cy), P(cx, cy + m)],
         "neg": [P(cx - 1.4 * R, cy), P(cx + 1.4 * R, cy), P(cx, cy - 1.25 * R)]},
        {"f": f, "ojo": ojo, "obj": "abertura", "pos": [P(cx, cy), P(cx - 0.7 * R, cy + 5), P(cx + 0.7 * R, cy + 5)],
         "neg": [P(cx, cy - 1.25 * R), P(cx, cy + 1.25 * R)]},
    ]

W, H = 960, 540
LADOS = {"od": (0, 400), "oi": (560, 960)}   # od = lado izquierdo de la imagen


def mancha(im, x0, x1):
    """(redondez, cx, cy, r) de la mancha oscura mas redonda, o None."""
    v = cv2.GaussianBlur(im[:420, x0:x1], (5, 5), 0)
    mejor = None
    for pct in (2, 3, 5, 8):
        m = (v <= np.percentile(v, pct)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            a = cv2.contourArea(c)
            if not 600 <= a <= 12000:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            red = a / (np.pi * r * r)
            if mejor is None or red > mejor[0]:
                mejor = (float(red), float(cx + x0), float(cy), float(np.sqrt(a / np.pi)))
    return mejor


def cuadros(mkv):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mkv), "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    f = 0
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H:
            break
        f += 1
        yield f, np.frombuffer(b, np.uint8).reshape(H, W)
    p.wait()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("secuencia")
    a.add_argument("--cada", type=int, default=200)
    a.add_argument("--ventana", type=int, default=100)
    a.add_argument("--redondez", type=float, default=0.8)
    a.add_argument("--salto", type=float, default=150.0)
    a.add_argument("--vetar", default="", help='clics a quitar: "od:1201,oi:801"')
    a.add_argument("--mosaicos", default=None)
    a = a.parse_args()
    seq = Path(a.secuencia)
    vetos = {tuple(v.split(":")) for v in a.vetar.split(",") if v}
    clics = {o: [] for o in LADOS}          # (f, cx, cy, r, redondez)
    falta = {o: 1 for o in LADOS}           # proximo punto pendiente
    recs = {o: [] for o in LADOS}           # recortes del cuadro para el mosaico
    n = 0
    paseo = {o: [] for o in LADOS}          # (cx, cy) de manchas redondas, 1 de cada 10 cuadros
    for f, im in cuadros(seq / "crudo.mkv"):
        n = f
        for o, (x0, x1) in LADOS.items():
            if f % 10 == 0:
                b = mancha(im, x0, x1)
                if b and b[0] >= a.redondez:
                    paseo[o].append(b[1:3])
            if f < falta[o]:
                continue
            if f >= falta[o] + a.ventana:    # no hubo cuadro bueno: saltar el punto
                falta[o] += a.cada
                if f < falta[o]:
                    continue
            b = mancha(im, x0, x1)
            if b is None:
                continue
            red, cx, cy, r = b
            if f > 1:
                if red < a.redondez:
                    continue
                if clics[o] and np.hypot(cx - clics[o][-1][1], cy - clics[o][-1][2]) > a.salto:
                    continue
            if (o, str(f)) in vetos:
                continue
            clics[o].append((f, cx, cy, r, red))
            falta[o] = 2 if (f == 1 and red < a.redondez) else 1 + ((f - 1) // a.cada + 1) * a.cada
            if a.mosaicos:
                c = cv2.cvtColor(im[:420, x0:x1].copy(), cv2.COLOR_GRAY2BGR)
                for q in prompts_ojo(o, f, cx, cy, r):
                    col = {"pupila": (0, 255, 0), "iris": (255, 160, 0), "abertura": (0, 200, 255)}[q["obj"]]
                    for x, y in q["pos"]:
                        cv2.circle(c, (int(x - x0), int(y)), 3, col, -1)
                    for x, y in q["neg"]:
                        cv2.drawMarker(c, (int(x - x0), int(y)), col, cv2.MARKER_TILTED_CROSS, 7, 1)
                cv2.circle(c, (int(cx - x0), int(cy)), int(r), (0, 255, 0), 1)
                cv2.putText(c, f"{o} {f} r{r:.0f} {red:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                recs[o].append(cv2.resize(c, (240, 252)))
    rec = {}
    for o, (x0, x1) in LADOS.items():
        xs, ys = np.array(paseo[o]).T
        y0 = int(max(np.percentile(ys, 1) - 110, 0)); y1 = int(min(max(np.percentile(ys, 99) + 110, y0 + 240), H))
        rec[o] = ([0, y0, int(max(350, min(np.percentile(xs, 99) + 130, 480))), y1] if o == "od"
                  else [int(min(610, max(np.percentile(xs, 1) - 130, 480))), y0, W, y1])
    pr = {"recortes": rec, "prompts": [q for o in LADOS for (f, cx, cy, r, _) in clics[o]
                                       for q in prompts_ojo(o, f, cx, cy, r)]}
    for q in pr["prompts"]:                 # los puntos que caen fuera del recorte se quitan
        x0, y0, x1, y1 = rec[q["ojo"]]
        for k in ("pos", "neg"):
            q[k] = [p for p in q[k] if x0 + 2 <= p[0] <= x1 - 2 and y0 + 2 <= p[1] <= y1 - 2]
        if "box" in q:
            bx = q["box"]; q["box"] = [max(bx[0], x0), max(bx[1], y0), min(bx[2], x1), min(bx[3], y1)]
    sal = AQUI / "prompts" / "estudiantes" / f"{seq.name}.json"
    sal.parent.mkdir(parents=True, exist_ok=True)
    sal.write_text(json.dumps(pr, indent=1))
    print(f"{seq.name}: {n} cuadros; clics od {len(clics['od'])}, oi {len(clics['oi'])}; recortes {rec} -> {sal}")
    for o in LADOS:
        print(f"  {o}:", " ".join(str(c[0]) for c in clics[o]))
    if a.mosaicos:
        d = Path(a.mosaicos); d.mkdir(parents=True, exist_ok=True)
        for o in LADOS:
            for k in range(0, len(recs[o]), 28):
                g = recs[o][k:k + 28] + [np.zeros((252, 240, 3), np.uint8)] * (-len(recs[o][k:k + 28]) % 7)
                cv2.imwrite(str(d / f"{seq.name[:3]}_{o}_{k // 28}.png"),
                            np.vstack([np.hstack(g[i:i + 7]) for i in range(0, len(g), 7)]))


if __name__ == "__main__":
    main()
