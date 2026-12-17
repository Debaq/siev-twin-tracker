#!/usr/bin/env python
"""Mosaicos de la verdad SAM 2 sola (sin detector) de una grabacion sellada, leyendo crudo.mkv.

    revisar_sellado.py fixtures/estudiantes/E01 --salida /tmp/x [--cada 100]

Cada celda: los dos ojos recortados con la elipse de pupila (verde) e iris (naranja),
y abajo abierto / apertura / conf por ojo. Entran: 1 de cada --cada cuadros, los
cambios de abierto y los saltos de la pupila de mas de --salto px entre cuadros
(hasta --max-raros, repartidos). Imprime un resumen por ojo. Los mosaicos son
cuadros sellados: la salida va fuera del repo.
"""
import argparse, json, subprocess
from pathlib import Path
import cv2, numpy as np

W, H = 960, 540
ap = argparse.ArgumentParser()
ap.add_argument("secuencia"); ap.add_argument("--salida", required=True)
ap.add_argument("--etiquetas", default="etiquetas_sam2_modal.jsonl")
ap.add_argument("--cada", type=int, default=100); ap.add_argument("--salto", type=float, default=8.0)
ap.add_argument("--max-raros", type=int, default=40); ap.add_argument("--solo", default="", help="cuadros sueltos: 10,20,30")
a = ap.parse_args()
seq = Path(a.secuencia)
L = [json.loads(l) for l in open(seq / a.etiquetas)]
rec = json.load(open(Path(__file__).resolve().parent / "prompts" / seq.parent.name / f"{seq.name}.json"))["recortes"]
y0 = min(rec["od"][1], rec["oi"][1]); y1 = max(rec["od"][3], rec["oi"][3])
sel, raros, prev = {}, {}, {}
for r in L:
    f = r["f"]
    if (f - 1) % a.cada == 0:
        sel[f] = ""
    for o in ("od", "oi"):
        e, p = r[o], prev.get(o)
        if p is not None and e["abierto"] != p["abierto"]:
            raros[f] = f"cambia {o}"
        elif p and e["pupila"] and p["pupila"] and np.hypot(e["pupila"]["cx"] - p["pupila"]["cx"],
                                                             e["pupila"]["cy"] - p["pupila"]["cy"]) > a.salto:
            raros[f] = f"salto {o}"
        prev[o] = e
for o in ("od", "oi"):
    ab = [r[o]["abierto"] for r in L]
    cf = [r[o]["conf"] for r in L if r[o]["abierto"]]
    rr = [r[o]["pupila"]["a"] for r in L if r[o]["pupila"]]
    cam = sum(1 for i in range(1, len(ab)) if ab[i] != ab[i - 1])
    print(f"{seq.name[:3]} {o}: {len(L)} cuadros; sin pupila {ab.count(False)} ({100 * ab.count(False) / len(L):.1f} %), "
          f"cambios {cam}; conf < 0,6 en {sum(c < 0.6 for c in cf)}; semieje mayor pupila p5/p50/p95 "
          f"{np.percentile(rr, 5):.0f}/{np.percentile(rr, 50):.0f}/{np.percentile(rr, 95):.0f} px")
if a.solo:
    sel = {int(x): "" for x in a.solo.split(",")}
else:
    ks = sorted(raros)
    for f in ks[::max(1, len(ks) // max(a.max_raros, 1))][:a.max_raros]:
        sel[f] = raros[f]
    print(f"  cuadros raros: {len(raros)} (se muestran {min(len(raros), a.max_raros)})")
por_f = {r["f"]: r for r in L}
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(seq / "crudo.mkv"), "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                     stdout=subprocess.PIPE)
cel, f, ult = [], 0, max(sel)
while f < ult:
    b = p.stdout.read(W * H); f += 1
    if len(b) < W * H:
        break
    if f not in sel:
        continue
    im = cv2.cvtColor(np.frombuffer(b, np.uint8).reshape(H, W).copy(), cv2.COLOR_GRAY2BGR)
    r = por_f[f]
    for o in ("od", "oi"):
        e = r[o]
        for k, col in (("iris", (0, 160, 255)), ("pupila", (0, 255, 0))):
            q = e[k]
            if q:
                cv2.ellipse(im, ((q["cx"], q["cy"]), (2 * q["a"], 2 * q["b"]), q["ang"]), col, 1)
    c = np.hstack([im[y0:y1, 0:350], im[y0:y1, 610:960]])
    c = np.vstack([c, np.zeros((34, 700, 3), np.uint8)])
    cv2.putText(c, f"{f} {sel[f]}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255) if sel[f] else (255, 255, 255), 1)
    for o, x in (("od", 5), ("oi", 355)):
        e = r[o]
        cv2.putText(c, f"{o} {'AB' if e['abierto'] else 'sin pupila'} ap={e['apertura']:.2f} c={e['conf']:.2f}",
                    (x, c.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cel.append(cv2.resize(c, (560, int(c.shape[0] * 0.8))))
p.kill()
d = Path(a.salida); d.mkdir(parents=True, exist_ok=True)
for k in range(0, len(cel), 15):
    g = cel[k:k + 15]; g += [np.zeros_like(g[0])] * (-len(g) % 3)
    cv2.imwrite(str(d / f"{seq.name[:3]}_verdad_{k // 15:02d}.png"), np.vstack([np.hstack(g[i:i + 3]) for i in range(0, len(g), 3)]))
print(f"  {len(cel)} celdas -> {d}")
