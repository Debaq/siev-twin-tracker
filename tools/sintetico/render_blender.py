"""Uso: blender -b -P render_blender.py -- guion.json salida_dir [--frames a:b]
Escribe salida_dir/_crudo/%06d.png (gris 16 bit) y salida_dir/_verdad_base.jsonl
(elipses aparentes de pupila desde render de mascara)."""
import sys, os, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import escena, animar, aleatorio

args = sys.argv[sys.argv.index("--") + 1:]
guion = json.load(open(args[0]))
salida = args[1]
f0, f1 = 1, 10 ** 9
if "--frames" in args:
    a, b = args[args.index("--frames") + 1].split(":")
    f0, f1 = int(a), int(b)
# cara al azar (SINT_SEMILLA o guion["aleatorio"]); lo que fija el guion manda
_s = aleatorio.semilla(guion)
P = escena.mezclar(escena.mezclar(escena.PARAMS, aleatorio.cara(_s) if _s is not None else {}), guion.get("escena"))
escena.asegurar_holgura(P)  # el ojo no atraviesa la piel al cerrar
if guion.get("sueltos"):
    P["render"]["motion_blur"] = False  # cuadros sin relacion: el desenfoque los mezclaria
if os.environ.get("SINT_GPU") == "1":
    P["render"]["dispositivo"] = "GPU"
os.makedirs(salida + "/_crudo", exist_ok=True)
tmp = "/dev/shm/sint_%d" % os.getpid()
os.makedirs(tmp, exist_ok=True)
json.dump(P, open(salida + "/escena.json", "w"), indent=1)

H = escena.construir(P)
for _pre in P.get("diag", {}).get("ocultar", []):
    for _n, _o in bpy.data.objects.items():
        if _n.startswith(_pre):
            _o.hide_render = True
est = aleatorio.escalar_pupila(animar.estados(guion), P)
for e in est:
    escena.aplicar_estado(H, e, keyframe=True)
sc = bpy.context.scene
sc.frame_start, sc.frame_end = 1, len(est)
W, Hh = P["res"]
YY, XX = np.mgrid[0:Hh, 0:W]


def render_gris(ruta, prof16):
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "BW"
    sc.render.image_settings.color_depth = "16" if prof16 else "8"
    sc.render.filepath = ruta
    bpy.ops.render.render(write_still=True)


def leer(ruta):
    im = bpy.data.images.load(ruta)
    n = len(im.pixels)
    a = np.empty(n, dtype=np.float32)
    im.pixels.foreach_get(a)
    ch = n // (W * Hh)
    a = a.reshape(Hh, W, ch)[::-1, :, 0]
    bpy.data.images.remove(im)
    return a


def elipse(m, x0, x1):
    """Elipse por momentos sobre la mascara (ventana alrededor del blob > 0.5)."""
    w = m[:, x0:x1]
    b = w > 0.5
    if b.sum() < 15:
        return None, float(w[b].sum()) if b.any() else 0.0
    ys_, xs_ = np.nonzero(b)
    wy0, wy1 = max(ys_.min() - 4, 0), ys_.max() + 5
    wx0, wx1 = max(xs_.min() - 4, 0), xs_.max() + 5
    w = w[wy0:wy1, wx0:wx1]
    w = np.where(w < 0.08, 0.0, w)
    xs = XX[wy0:wy1, x0 + wx0:x0 + wx1]; ys = YY[wy0:wy1, x0 + wx0:x0 + wx1]
    s = float(w.sum())
    cx = float((w * xs).sum() / s); cy = float((w * ys).sum() / s)
    dx = xs - cx; dy = ys - cy
    sxx = float((w * dx * dx).sum() / s); syy = float((w * dy * dy).sum() / s); sxy = float((w * dx * dy).sum() / s)
    tr = sxx + syy; det = sxx * syy - sxy * sxy
    disc = math.sqrt(max(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-9)
    ang = 0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))
    return {"cx": round(cx, 2), "cy": round(cy, 2), "a": round(2 * math.sqrt(l1), 2),
            "b": round(2 * math.sqrt(l2), 2), "ang": round(ang, 1)}, s


salida_v = open(salida + "/_verdad_base.jsonl" if f0 == 1 else salida + "/_verdad_base_%d.jsonl" % f0, "w")
tt = []
for e in est:
    f = e["f"]
    if f < f0 or f > f1:
        continue
    t0 = time.time()
    sc.frame_set(f)
    ts = [time.time()]
    escena.aplicar_estado(H, e)  # re-aplica pupila/parpados (valores no animados)
    # mascaras
    res = {}
    for modo in (() if os.environ.get("SINT_SIN_MASCARAS") == "1" else ("mask_full", "mask_vis")):
        escena.modo_materiales(H, modo)
        render_gris(tmp + "/m.png", False)
        res[modo] = leer(tmp + "/m.png"); ts.append(time.time())
        if "--debug" in args:
            import shutil; shutil.copy(tmp + "/m.png", salida + "/_dbg_%s_%06d.png" % (modo, f))
    # el OD sale a la izquierda de la imagen
    if os.environ.get("SINT_SIN_MASCARAS") == "1":
        res = {"mask_full": np.zeros((Hh, W), np.float32), "mask_vis": np.zeros((Hh, W), np.float32)}
    lin = {"od": (0, W // 2), "oi": (W // 2, W)}
    sal = {"f": f, "t": round(e["t"], 6)}
    for lado in ("od", "oi"):
        x0, x1 = lin[lado]
        el, s_full = elipse(res["mask_full"], x0, x1)
        _, s_vis = elipse(res["mask_vis"], x0, x1)
        frac = (s_vis / s_full) if s_full > 0 else 0.0
        ab = frac > 0.5 and el is not None
        # el_full: pupila entera aunque el parpado la tape (verdad de la parte que no se ve)
        sal[lado] = {"el": el if ab else None, "el_full": el, "frac": round(frac, 3), "abierto": bool(ab)}
    salida_v.write(json.dumps(sal) + "\n"); salida_v.flush()
    escena.modo_materiales(H, "normal")
    render_gris(salida + "/_crudo/%06d.png" % f, True)
    ts.append(time.time())
    tt.append(time.time() - t0)
    print("etapas", [round(b - a, 2) for a, b in zip(ts, ts[1:])])
    print("CUADRO", f, "%.1fs" % tt[-1], flush=True)
print("MEDIA s/cuadro: %.2f" % (sum(tt) / max(len(tt), 1)))
