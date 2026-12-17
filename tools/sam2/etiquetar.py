#!/usr/bin/env python
"""Etiquetador offline con SAM 2 para secuencias PGM de la mascara VNG.

Uso: .venv/bin/python etiquetar.py <dir_secuencia> [--desde N --hasta M]
  <dir_secuencia> contiene pgm/000001.pgm ... y prompts.json
Salida: <dir_secuencia>/etiquetas_sam2.jsonl (una linea por cuadro, coords en px 960x540).

prompts.json:
{
 "recortes": {"od":[x0,y0,x1,y1], "oi":[x0,y0,x1,y1]},     # px imagen completa
 "prompts": [ {"f":300, "ojo":"od", "obj":"pupila",          # obj: pupila|iris|abertura
               "pos":[[160,160]], "neg":[[200,200]],          # clics en px imagen completa
               "box":[x0,y0,x1,y1]}, ... ]                    # box opcional
}
Varios cuadros de re-prompt por objeto: se aplican al llegar a ese cuadro (corrigen derivas).

apertura = alto vertical de la mascara de abertura palpebral (maximo por columna)
dividido por el diametro de referencia del iris del ojo (mediana de 2*a del iris
en cuadros con pupila visible y buena conf). 0 con parpado cerrado.
"""
import argparse, json, os, shutil, sys, time, tempfile
from pathlib import Path
import numpy as np, cv2, torch

AQUI = Path(__file__).resolve().parent
# Sin pupila ni iris, la apertura solo se informa si es >= este valor (diametro de iris). Un ojo con
# pupila fuera de imagen (mirada extrema) y abertura grande sale abierto=False pero apertura alta:
# metricas.py lo trata como dudoso (apertura >= 0.1), no como cerrado.
APERT_MIN_SIN_PUPILA = 0.3
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"  # GPU si hay, si no CPU
OBJS = ["pupila", "iris", "abertura"]
CFG = {"tiny": "configs/sam2.1/sam2.1_hiera_t.yaml", "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
       "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml", "large": "configs/sam2.1/sam2.1_hiera_l.yaml"}
CKPT = {"tiny": "sam2.1_hiera_tiny.pt", "small": "sam2.1_hiera_small.pt",
        "base_plus": "sam2.1_hiera_base_plus.pt", "large": "sam2.1_hiera_large.pt"}


def leer_pgm(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def mascara_brillos(im, umbral=200):
    """Reflejos de los LEDs (los mismos pixeles que rellena quitar_brillos)."""
    return cv2.dilate((im >= umbral).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def quitar_brillos(im, umbral=200):
    """Rellena reflejos especulares de los LEDs (si no, SAM 2 segmenta el reflejo en vez de la pupila)."""
    m = (im >= umbral).astype(np.uint8)
    if not m.any():
        return im
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    return cv2.inpaint(im, m, 3, cv2.INPAINT_TELEA)


def elipse(mask, off, minarea=12, refl=None):
    """mask bool (crop). Devuelve dict elipse en px imagen completa y razon de solidez.
    refl (bool, crop): reflejos; la elipse se ajusta sin los puntos del contorno pegados
    a ellos (el relleno del reflejo queda claro y SAM 2 lo deja fuera: mordida en el
    borde que corria el centro). La solidez sale del ajuste completo, como antes."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None, 0.0
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < minarea or len(c) < 5:
        return None, 0.0
    (cx, cy), (w, h), ang = cv2.fitEllipse(c)
    sol = float(area / (np.pi * max(w, h) / 2 * min(w, h) / 2 + 1e-6))
    if refl is not None and refl.any():
        cerca = cv2.dilate(refl.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        pts = c[:, 0, :]
        libre = pts[~cerca[pts[:, 1], pts[:, 0]]]
        if len(libre) < len(pts) and len(libre) >= max(5, len(pts) // 2):
            (cx, cy), (w, h), ang = cv2.fitEllipse(libre.reshape(-1, 1, 2).astype(np.int32))
    a, b = max(w, h) / 2, min(w, h) / 2
    if w < h:
        ang = ang + 90
    ang = ((ang + 90) % 180) - 90
    return {"cx": round(cx + off[0], 2), "cy": round(cy + off[1], 2), "a": round(a, 2),
            "b": round(b, 2), "ang": round(float(ang), 1)}, sol


def alto_abertura(mask):
    cols = mask.sum(axis=0)
    return float(cols.max()) if cols.size else 0.0


def construir(modelo, tam=512):
    """tam = lado de entrada del modelo (1024 nativo; 512 = ~4x mas rapido, suficiente para recortes de ~320 px)."""
    from sam2.build_sam import build_sam2_video_predictor
    ck = AQUI / "checkpoints" / CKPT[modelo]
    f = tam // 16
    ov = [f"++model.image_size={tam}",
          f"++model.memory_attention.layer.self_attention.feat_sizes=[{f},{f}]",
          f"++model.memory_attention.layer.cross_attention.feat_sizes=[{f},{f}]"]
    pred = build_sam2_video_predictor(CFG[modelo], str(ck), device=DISPOSITIVO, hydra_overrides_extra=ov)
    # SAM 2 guarda la memoria de mascaras en bfloat16. Casi siempre se junta con punteros de objeto
    # float32 y queda float32; si en un cuadro no hay punteros, llega bfloat16 pura a la atencion y
    # falla ("mat1 and mat2 must have the same dtype"). Pasarla a float32 aqui da los mismos numeros.
    orig = pred.memory_attention.forward
    pred.memory_attention.forward = lambda **k: orig(**{**k, "memory": k["memory"].float()})
    return pred


def procesar_ojo(pred, ojo, seq, frames, crop, prompts, args, log):
    x0, y0, x1, y1 = crop
    off = (x0, y0)
    pp = {}  # f -> obj -> dict
    paso = args.paso
    for p in prompts:
        if p["ojo"] == ojo:  # alinea a la rejilla de cuadros procesados
            fs = frames[0] + int(round((p["f"] - frames[0]) / paso)) * paso
            pp.setdefault(fs, {})[p["obj"]] = p
    if not pp:
        log(f"[{ojo}] sin prompts"); return {}
    fmin, fmax = frames[0], frames[-1]
    previos = [f for f in pp if f <= fmin]
    inicio = max(previos) if previos else min(pp)
    if inicio > fmin:
        log(f"[{ojo}] aviso: primer prompt en {inicio} > desde {fmin}; cuadros anteriores sin etiqueta")
    res = {}   # f -> {obj: (mask bool crop, conf_logit)}
    refl = {}  # f -> reflejos (bool crop), solo con --sin-borde-reflejo
    seed = None  # {obj: mask} para sembrar el tramo
    cur = inicio
    tmp = Path(tempfile.mkdtemp(prefix=f"sam2_{ojo}_"))
    t0 = time.time(); ncuad = 0
    try:
        while cur <= fmax:
            fin = min(cur + (args.tramo - 1) * paso, fmax)
            ids = list(range(cur, fin + 1, paso))
            for i in os.listdir(tmp):
                os.remove(tmp / i)
            for k, f in enumerate(ids):
                im = leer_pgm(seq / "pgm" / f"{f:06d}.pgm")[y0:y1, x0:x1]
                if args.sin_borde_reflejo:
                    refl[f] = mascara_brillos(im)
                im = quitar_brillos(im)
                cv2.imwrite(str(tmp / f"{k:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            # En GPU todo queda en la GPU: descargar a CPU en cada cuadro la hacia ir a ~1 s/cuadro.
            en_cpu = DISPOSITIVO == "cpu"
            st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=en_cpu, offload_state_to_cpu=en_cpu)
            # siembra: mascara del tramo anterior en el cuadro 0, luego prompts propios
            for oi, o in enumerate(OBJS, 1):
                if seed and o in seed and seed[o] is not None and cur not in pp:
                    pred.add_new_mask(st, 0, oi, torch.from_numpy(seed[o]))
            for f in ids:
                if f in pp or (f == cur and not seed):
                    d = pp.get(f, {})
                    if f == cur and not d:
                        d = pp[max(k for k in pp if k <= f)]
                    for o, p in d.items():
                        oi = OBJS.index(o) + 1
                        pts = [[x - x0, y - y0] for x, y in p.get("pos", [])] + [[x - x0, y - y0] for x, y in p.get("neg", [])]
                        lab = [1] * len(p.get("pos", [])) + [0] * len(p.get("neg", []))
                        box = p.get("box")
                        if box:
                            box = np.array([box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0], np.float32)
                        pred.add_new_points_or_box(st, ids.index(f), oi, points=np.array(pts, np.float32) if pts else None,
                                                   labels=np.array(lab, np.int32) if pts else None, box=box)
            ultimos = {}
            for k, oids, masks in pred.propagate_in_video(st):
                f = ids[k]
                dd = {}
                for oi, ml in zip(oids, masks):
                    ml = ml[0].float().cpu().numpy()
                    m = ml > 0
                    conf = float(1 / (1 + np.exp(-ml[m].mean()))) if m.any() else 0.0
                    dd[OBJS[oi - 1]] = (m, conf)
                if f == cur and seed is not None and cur not in pp:
                    ultimos[f] = dd
                    continue  # solapado: ya tenia resultado
                res[f] = dd
                ultimos[f] = dd
                ncuad += 1
                if ncuad % 25 == 0:
                    log(f"[{ojo}] f={f} {(time.time()-t0)/ncuad:.2f} s/cuadro")
            pred.reset_state(st)
            del st
            if fin >= fmax:
                break
            # siguiente tramo: parte del ultimo cuadro (hasta 60 atras) con todos los objetos buenos
            sig = fin
            for f in range(fin - (fin - cur) % paso, max(fin - 60 * paso, cur), -paso):
                d = res.get(f) or ultimos.get(f)
                if d and all(o in d and d[o][0].any() and d[o][1] > 0.6 for o in OBJS):
                    sig = f; break
            d = res.get(sig) or ultimos.get(sig)
            seed = {o: (d[o][0] if o in d and d[o][0].any() else None) for o in OBJS}
            cur = sig
            # si el siguiente cuadro de inicio tiene prompt propio, usa ese
            if cur in pp:
                seed = None
            elif all(v is None for v in seed.values()):
                # nada que seguir (ojo cerrado en el borde del bloque): salta al
                # proximo prompt; los cuadros del medio quedan sin etiqueta
                sig_pp = [k for k in pp if k > cur]
                if not sig_pp:
                    log(f"[{ojo}] sin mascara desde {cur} y sin mas prompts: fin")
                    break
                log(f"[{ojo}] sin mascara en {cur}: salta al prompt {min(sig_pp)}")
                cur, seed = min(sig_pp), None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return res, refl


def registros(res, ojo, off, frames, refl=None):
    """Convierte mascaras en dicts por cuadro (sin 'apertura' normalizada aun)."""
    out = {}
    for f in frames:
        d = res.get(f)
        if d is None:
            out[f] = None; continue
        r = {"pupila": None, "iris": None, "alto": 0.0}
        confs = {}
        for o in ("pupila", "iris"):
            m, c = d.get(o, (None, 0))
            if m is not None and m.any():
                e, sol = elipse(m, off, refl=(refl or {}).get(f) if o == "pupila" else None)
                if e is not None:
                    r[o] = e
                    confs[o] = c * float(np.clip(sol / 0.85, 0, 1))
        m, c = d.get("abertura", (None, 0))
        if m is not None and m.any():
            # tambien sin pupila/iris (pupila fuera de imagen con el ojo abierto): en main()
            # se descarta como ruido si la apertura normalizada es pequena
            r["alto"] = alto_abertura(m); confs["abertura"] = c
        if r["pupila"] is None and r["iris"] is None:
            confs["abertura"] = confs.get("abertura", 0)
        if r["pupila"] is not None:
            cf = min(confs.get("pupila", 0), confs.get("iris", confs["pupila"]))
        else:
            cf = 0.5 * confs.get("abertura", 0)
        r["conf"] = round(float(cf), 3)
        out[f] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("secuencia")
    ap.add_argument("--desde", type=int, default=None)
    ap.add_argument("--hasta", type=int, default=None)
    ap.add_argument("--tramo", type=int, default=200, help="cuadros por tramo (RAM ~12 MB/cuadro)")
    ap.add_argument("--modelo", default="tiny", choices=list(CFG))
    ap.add_argument("--salida", default="etiquetas_sam2.jsonl")
    ap.add_argument("--paso", type=int, default=1, help="procesa 1 de cada N cuadros (solo esos salen en el jsonl)")
    ap.add_argument("--tam", type=int, default=512, help="lado de entrada SAM2 (512 rapido, 1024 nativo)")
    ap.add_argument("--hilos", type=int, default=16)
    ap.add_argument("--guardar-mascaras", action="store_true", help="npz comprimido por tramo en masks_sam2/")
    ap.add_argument("--sin-borde-reflejo", action="store_true",
                    help="elipse de pupila sin los puntos del contorno pegados al reflejo")
    args = ap.parse_args()
    if DISPOSITIVO == "cpu":
        torch.set_num_threads(args.hilos)
    print(f"dispositivo: {DISPOSITIVO}", file=sys.stderr, flush=True)
    seq = Path(args.secuencia)
    pr = json.load(open(seq / "prompts.json"))
    n = len(list((seq / "pgm").glob("*.pgm")))
    desde = args.desde or 1
    hasta = min(args.hasta or n, n)
    frames = list(range(desde, hasta + 1, args.paso))
    log = lambda s: print(s, file=sys.stderr, flush=True)
    pred = construir(args.modelo, args.tam)
    todo = {}
    with torch.inference_mode():
        for ojo in ("od", "oi"):
            crop = pr["recortes"][ojo]
            res, refl = procesar_ojo(pred, ojo, seq, frames, crop, pr["prompts"], args, log)
            todo[ojo] = registros(res, ojo, (crop[0], crop[1]), frames, refl)
            if args.guardar_mascaras:
                d = seq / "masks_sam2"; d.mkdir(exist_ok=True)
                np.savez_compressed(d / f"{ojo}_{desde}_{hasta}.npz",
                                    **{f"{f}_{o}": m for f, dd in res.items() for o, (m, c) in dd.items()},
                                    **{f"{f}_reflejo": m for f, m in refl.items()})
            del res, refl
    # diametro de referencia del iris por ojo
    ref = {}
    for ojo, rs in todo.items():
        ds = [2 * r["iris"]["a"] for r in rs.values() if r and r["iris"] and r["pupila"] and r["conf"] > 0.6]
        ref[ojo] = float(np.median(ds)) if ds else None
        log(f"[{ojo}] diametro iris ref = {ref[ojo]}")
    with open(seq / args.salida, "w") as fo:
        for f in frames:
            lin = {"f": f}
            for ojo in ("od", "oi"):
                r = todo[ojo].get(f)
                if r is None:
                    lin[ojo] = {"abierto": False, "apertura": 0.0, "pupila": None, "iris": None, "conf": 0.0}
                    continue
                ap_ = round(r["alto"] / ref[ojo], 3) if ref[ojo] else 0.0
                if r["pupila"] is None and r["iris"] is None and ap_ < APERT_MIN_SIN_PUPILA:
                    ap_ = 0.0  # parpado cerrado: la mascara de abertura es solo una rendija/ruido
                lin[ojo] = {"abierto": r["pupila"] is not None, "apertura": ap_,
                            "pupila": r["pupila"], "iris": r["iris"], "conf": r["conf"]}
            fo.write(json.dumps(lin) + "\n")
    log(f"escrito {seq/args.salida}")


if __name__ == "__main__":
    main()
