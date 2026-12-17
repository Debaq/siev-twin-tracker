"""Cadena de camara sobre los renders + ensamblado de verdad.jsonl.
Uso: python3 postproceso.py guion.json salida_dir [--semilla N]
Lee salida/_crudo/*.png (gris 16 bit) y salida/_verdad_base*.jsonl; escribe
salida/pgm/%06d.pgm (P5, gris, tras MJPEG) y salida/verdad.jsonl."""
import sys, os, json, glob, subprocess, shutil
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import animar, aleatorio

# Tabla de cuantizacion de luma medida en fixtures/mark1_dev2/crudo.mkv
QT_LUMA = [10, 6, 6, 10, 15, 25, 31, 37, 7, 7, 8, 11, 16, 36, 37, 33, 8, 7, 10, 15, 25, 35, 42, 35, 8, 10, 13, 17, 31, 53, 50, 38,
           11, 13, 22, 35, 42, 67, 63, 47, 15, 21, 33, 40, 50, 65, 70, 57, 30, 40, 48, 53, 63, 75, 75, 62, 45, 57, 58, 61, 70, 62, 63, 61]
# Ruido temporal medido (desv. tipica por nivel de gris) en cuadros reales vecinos.
RUIDO = {"niveles": [0, 20, 60, 100, 140, 180, 255], "sigma": [3.0, 3.0, 3.8, 3.1, 2.15, 1.5, 1.4]}

# Curva de tono (gamma): el render es mas plano y claro que el real.
TONO_GAMMA = 1.35

args = sys.argv[1:]
guion = json.load(open(args[0]))
salida = args[1]
semilla = int(args[args.index("--semilla") + 1]) if "--semilla" in args else 1
ganancia = 1.3
rng = np.random.default_rng(semilla)

esc = json.load(open(salida + "/escena.json"))
est = aleatorio.escalar_pupila(animar.estados(guion), esc)
# cadena de camara de la persona sorteada (aleatorio.py); sin sorteo, la medida
post = esc.get("post", {})
TONO_GAMMA = post.get("gamma", TONO_GAMMA)
ganancia *= post.get("ganancia_ruido", 1.0)
brillo = post.get("brillo", 1.0)  # tanda 1 (sin exposicion automatica)
media_obj = post.get("media")     # brillo medio buscado del cuadro final
expo = esc.get("render", {}).get("exposicion", 0.0)
if esc.get("aleatorio"):
    rng = np.random.default_rng(semilla * 1_000_003 + esc["aleatorio"]["semilla"])

# ---- verdad
base = {}
for fn in glob.glob(salida + "/_verdad_base*.jsonl"):
    for ln in open(fn):
        d = json.loads(ln)
        base[d["f"]] = d
os.makedirs(salida + "/pgm", exist_ok=True)
tmpj = salida + "/_jpg"
os.makedirs(tmpj, exist_ok=True)

with open(salida + "/verdad.jsonl", "w") as fv, open(salida + "/verdad_extra.jsonl", "w") as fx:
    for e in est:
        f = e["f"]
        if f not in base:
            continue
        b = base[f]
        fila = {"f": f, "t": round(e["t"], 6)}
        extra = {"f": f}
        for o in ("od", "oi"):
            s = e[o]
            fila[o] = {"h": round(s["h"], 4), "v": round(s["v"], 4), "tor": round(s["tor"], 4),
                       "apertura": round(s["apertura"], 4), "abierto": b[o]["abierto"],
                       "pupila": b[o]["el"], "pupila_completa": b[o].get("el_full"),
                       "diam_mm": round(s["diam_mm"], 3)}
            extra[o + "_visible"] = b[o]["frac"]
        fila["desliz_mm"] = [round(x, 4) for x in e["desliz_mm"]]
        fila["fase"] = e["fase"]
        fv.write(json.dumps(fila, separators=(",", ":")) + "\n")
        fx.write(json.dumps(extra, separators=(",", ":")) + "\n")

# ---- imagen: exposicion + ruido de sensor + JPEG con la tabla real
def a_lineal(v):
    """sRGB (0..1) del PNG de Blender -> lineal, deshaciendo los pasos de exposicion del render."""
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return lin * 2.0 ** (-expo)


def a_srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)  # la camara recorta (reflejos del LED saturados)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def tono(lin, k):
    return 255.0 * a_srgb(lin * k) ** TONO_GAMMA


_campo = {}


def campo_luz(forma):
    """Factor lineal por pixel: la luz cae hacia los bordes externos, distinto a cada
    lado (post.caida_bordes de aleatorio.py). Sin sorteo, 1."""
    c = post.get("caida_bordes")
    if not c:
        return 1.0
    if forma not in _campo:
        h, w = forma
        u = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        t = np.clip((np.abs(u) - c["inicio"]) / (1.0 - c["inicio"]), 0.0, 1.0)
        t = t * t * (3 - 2 * t)
        g = 1.0 - (1.0 - np.where(u < 0, c["izq"], c["der"])) * t
        v = 1.0 + c["vertical"] * np.linspace(-1.0, 1.0, h, dtype=np.float32)
        _campo[forma] = (v[:, None] * g[None, :]).astype(np.float32)
    return _campo[forma]


def leer_crudo(fn):
    a = np.asarray(Image.open(fn)).astype(np.float32)
    return a / 65535.0 if a.max() > 255 else a / 255.0


def desenfocar(a, sigma):
    """Mancha de la optica (gaussiana separable, en lineal y antes del recorte): el
    reflejo del LED queda redondo con halo y el borde de la pupila blando, como en la
    Mark1; sin esto el reflejo salia en bloques irregulares (10-12-2026)."""
    if not sigma or sigma <= 0:
        return a
    n = max(1, int(3 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    for eje in (0, 1):
        p = np.pad(a, [(n, n) if e == eje else (0, 0) for e in (0, 1)], mode="edge")
        a = sum(k[i] * (p[i:i + a.shape[0], :] if eje == 0 else p[:, i:i + a.shape[1]]) for i in range(2 * n + 1))
    return a


def lineal_crudo(fn):
    a = desenfocar(a_lineal(leer_crudo(fn)), post.get("desenfoque_px"))
    return a * campo_luz(a.shape)


crudos = sorted(glob.glob(salida + "/_crudo/*.png"))
k_expo = None
if media_obj is not None and crudos:
    # exposicion automatica fija por secuencia (no parpadea con el ojo): ganancia
    # que lleva el brillo medio del primer cuadro a post.media; biseccion en log2
    m0 = lineal_crudo(crudos[0])[::2, ::2]
    lo, hi = -8.0, 8.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tono(m0, 2.0 ** mid).mean() < media_obj else (lo, mid)
    k_expo = 2.0 ** ((lo + hi) / 2)
    # tope de saturacion: la camara real no quema media cara por llegar al brillo medio
    # (tanda 1: piel quemada en 18 de 20 caras; 10-12-2026: 33 % del cuadro en una cara
    # con la mascara corrida). post.recorte_max = fraccion maxima de pixeles en blanco
    k_media = k_expo
    if post.get("recorte_max") is not None:
        k_expo = min(k_expo, 1.0 / max(float(np.quantile(m0, 1.0 - post["recorte_max"])), 1e-6))
    json.dump({"ganancia": k_expo, "ganancia_por_media": k_media, "media_objetivo": media_obj,
               "media_primer_cuadro": float(tono(m0, k_expo).mean()), "exposicion_render": expo,
               "recorte_primer_cuadro": float((m0 * k_expo >= 1.0).mean())},
              open(salida + "/exposicion.json", "w"), indent=1)
lut_n = np.arange(256)
sig = np.interp(lut_n, RUIDO["niveles"], RUIDO["sigma"]) * ganancia
for fn in crudos:
    n = int(os.path.basename(fn)[:-4])
    if k_expo is not None:
        a = tono(lineal_crudo(fn), k_expo)
    else:
        a = leer_crudo(fn) * 255.0
        a = 255.0 * (np.clip(a * brillo, 0, 255) / 255.0) ** TONO_GAMMA
    s = sig[np.clip(a, 0, 255).astype(np.int32)]
    r = rng.standard_normal(a.shape).astype(np.float32)
    r = 0.5 * r + 0.25 * (np.roll(r, 1, 0) + np.roll(r, -1, 0))      # algo de correlacion espacial
    r = 0.5 * r + 0.25 * (np.roll(r, 1, 1) + np.roll(r, -1, 1))
    r /= r.std()
    a = a + r * s
    a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    Image.fromarray(a, "L").save("%s/%06d.jpg" % (tmpj, n), "JPEG", qtables=[QT_LUMA], subsampling=0, optimize=False)

# decodificar con ffmpeg a gris (mismo criterio que fixtures/README.md)
nums = sorted(int(os.path.basename(x)[:-4]) for x in glob.glob(tmpj + "/*.jpg"))
if nums:
    if nums == list(range(nums[0], nums[0] + len(nums))):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-start_number", str(nums[0]), "-i", tmpj + "/%06d.jpg",
                        "-pix_fmt", "gray", "-start_number", str(nums[0]), "-f", "image2", salida + "/pgm/%06d.pgm"], check=True)
    else:  # rango discontinuo (render parcial)
        for n in nums:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "%s/%06d.jpg" % (tmpj, n), "-pix_fmt", "gray",
                            "%s/pgm/%06d.pgm" % (salida, n)], check=True)
# SINT_MJPEG=1: guarda tambien video.mjpeg (los mismos JPEG concatenados, sin recodificar;
# 8x menos que los pgm y es lo que lee la app). Cuadro k del mjpeg = k-esimo de nums.
if os.environ.get("SINT_MJPEG") == "1" and nums:
    with open(salida + "/video.mjpeg", "wb") as fo:
        for n in nums:
            fo.write(open("%s/%06d.jpg" % (tmpj, n), "rb").read())
shutil.rmtree(tmpj)
if os.environ.get("SINT_GUARDAR_CRUDO") != "1":
    shutil.rmtree(salida + "/_crudo", ignore_errors=True)
    for fn in glob.glob(salida + "/_verdad_base*.jsonl"):
        os.remove(fn)
print("OK", len(nums), "cuadros ->", salida)
