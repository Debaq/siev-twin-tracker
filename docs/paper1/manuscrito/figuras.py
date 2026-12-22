"""Figuras del borrador del paper 1 (en ingles, como el manuscrito).

uso: python3 -I docs/paper1/manuscrito/figuras.py
Lee la segunda medida (data/measure2_E09-E16), la verdad SAM 2 de E09-E16 (data/truth_sam2),
LPW y el gemelo; escribe SVG y PNG en docs/paper1/manuscrito/fig/.
Figuras que necesitan imagenes (se saltan si faltan):
  SIEV_VIDEOS=<dir>      grabaciones Mark1 (<dir>/<seq>/crudo.mkv; no se publican)    -> fig_cerrado, fig_marcos
  SIEV_SINTETICO=<dir>   render de la tanda 2 (sint_sueltos_s*/, Zenodo)               -> fig_marcos
  SIEV_SINTETICO_DS=<dir> npz de la tanda 2 (sintetico_ds_t2/, Zenodo)                 -> fig_gemelo
Regla de ojo abierto: la relativa por ojo de MEDIDAS.md (0,6 x mediana de apertura).
Ojo cerrado: con la revision a mano de la clase cerrada (17-12-2026): los ojos-cuadro con pupila visible no cuentan.
"""
import csv, glob, json, os, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(AQUI, "..", "..", ".."))
FIX = os.path.join(REPO, "data", "truth_sam2")
VID = os.environ.get("SIEV_VIDEOS", "")
MED = os.path.join(REPO, "data", "measure2_E09-E16")
RES = MED
SAL = os.path.join(AQUI, "fig")
os.makedirs(SAL, exist_ok=True)

GR = {"od": 0.47, "oi": 0.40}
COL = {"siev": "#257de0", "purest": "#00b894", "pure": "#f47230", "sinred": "#8a8a8a", "deepvog": "#8c564b"}
DV = True  # DeepVOG en las curvas
NOM = {"siev": "Ours", "purest": "PuReST", "pure": "PuRe", "sinred": "No network", "deepvog": "DeepVOG"}
TINTA, SUAVE, REJA = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#c8c8c8",
                     "xtick.color": SUAVE, "ytick.color": SUAVE, "axes.labelcolor": SUAVE, "svg.fonttype": "none"})


def estilo(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=REJA, lw=0.6)
    ax.set_axisbelow(True)


def guardar(fig, nombre):
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(SAL, f"{nombre}.{ext}"), dpi=300)
    plt.close(fig)
    print("  ", nombre)


SEQS = sorted(os.path.basename(d) for d in glob.glob(os.path.join(FIX, "E09*")) + glob.glob(os.path.join(FIX, "E1[0-6]*")))


def verdad(s):
    return [json.loads(l) for l in open(os.path.join(FIX, s, "truth_sam2.jsonl"))]


REV = os.path.join(FIX, "closed_review.json")
VISIBLE = json.load(open(REV))["pupil_visible"]


def estados(ver, o, s):
    """abierto, cerrado y centro de la verdad por cuadro (regla relativa, cerrados revisados)."""
    n = len(ver)
    apo = [q[o].get("apertura") or 0 for q in ver if q[o].get("abierto", True) and (q[o].get("conf") or 1) >= 0.5 and q[o].get("pupila")]
    corte = 0.6 * float(np.median(apo))
    ab = np.zeros(n, bool); ce = np.zeros(n, bool); V = np.full((n, 2), np.nan)
    for i, q in enumerate(ver):
        e = q[o]; apx = e.get("apertura") or 0
        if not e.get("abierto", True):
            ce[i] = apx < 0.1
        elif (e.get("conf") or 1) >= 0.5 and e.get("pupila"):
            ab[i] = apx >= corte; V[i] = (e["pupila"]["cx"], e["pupila"]["cy"])
    for s2, o2, f1, f2 in VISIBLE:
        if s2 == s[:3] and o2 == o:
            ce[f1 - 1:f2] = False          # pupila visible: no es cerrado (cuadros 1-based)
    return ab, ce, V


def marcas(m, s, o, n):
    P = np.full((n, 2), np.nan)
    if m in ("siev", "sinred"):
        dx, dy = (0, 54) if o == "od" else (240, 54)
        for l in open(os.path.join(RES, m, s + ".jsonl")):
            q = json.loads(l)
            if {"right": "od", "left": "oi"}.get(q.get("eye")) == o and q.get("status") == "detected" \
                    and q.get("raw_x") is not None and q["frame_idx"] < n:
                P[q["frame_idx"]] = (q["raw_x"] + dx, q["raw_y"] + dy)
    else:
        for r in csv.DictReader(open(os.path.join(RES, m, f"{s}_{o}.csv"))):
            if float(r["x"]) > 0 and float(r["confianza"]) > 0.66 and int(r["f"]) < n:
                P[int(r["f"])] = (float(r["x"]), float(r["y"]))
    return P


# ---------------------------------------------------------------- Fig. curva de error en la Mark1
def etiqueta_linea(ax, y, texto, m, lw=1.5, ls="-"):
    """Etiqueta a la derecha del eje: muestra de la linea y texto, ambos con el color del metodo."""
    tr = ax.get_yaxis_transform()
    ax.plot([1.02, 1.07], [y, y], transform=tr, color=COL[m], lw=lw, ls=ls, clip_on=False, solid_capstyle="butt")
    ax.text(1.085, y, texto, transform=tr, va="center", color=COL[m], fontsize=6.6, fontweight="bold")


def fig_curva():
    MET = ("siev", "purest", "pure", "sinred") + (("deepvog",) if DV else ())
    err = {m: [] for m in MET}; nab = 0
    for s in SEQS:
        ver = verdad(s)
        for o in ("od", "oi"):
            ab, ce, V = estados(ver, o, s); nab += int(ab.sum())
            for m in MET:
                P = marcas(m, s, o, len(ver)); ok = ab & ~np.isnan(P[:, 0])
                err[m] += list(np.hypot(*(P[ok] - V[ok]).T) * GR[o])
    x = np.linspace(0, 4, 161)
    H = 1.85 if os.environ.get("FIG_BAJO") else 2.35
    fig, ax = plt.subplots(figsize=(3.45, H))
    Y = {m: 100 * np.searchsorted(np.sort(err[m]), x, side="right") / nab for m in MET}
    ylab, prev = {}, None   # etiquetas de arriba abajo, sin encimarse
    for m in sorted(MET, key=lambda m: -Y[m][-1]):
        ylab[m] = Y[m][-1] if prev is None else min(Y[m][-1], prev - 8.5)
        prev = ylab[m]
    for m in ("sinred", "pure", "deepvog", "purest", "siev"):
        if m not in MET:
            continue
        y = Y[m]
        ax.plot(x, y, color=COL[m], lw=2 if m == "siev" else 1.5, ls=(0, (4, 2)) if m == "sinred" else "-")
        etiqueta_linea(ax, ylab[m], f"{NOM[m]} {y[-1]:.0f} %", m, lw=2 if m == "siev" else 1.5,
                       ls=(0, (2, 1)) if m == "sinred" else "-")
    for v in (0.5, 1.0, 2.0):
        ax.axvline(v, color=REJA, lw=0.6, zorder=0)
    i1 = np.searchsorted(x, 1.0)
    ys = {m: 100 * np.searchsorted(np.sort(err[m]), 1.0, side="right") / nab for m in MET}
    # a 1°: abajo a la derecha, donde no hay curvas; cada valor con el color de su metodo
    filas = [("siev", "Ours")] + [("purest", "PuReST")] + ([("deepvog", "DeepVOG")] if DV else [])
    filas.sort(key=lambda q: ys[q[0]])  # de abajo arriba, de menor a mayor
    for k, (m, nom) in enumerate(filas):
        ax.text(3.95, 3 + 10 * k, f"{nom} {ys[m]:.0f} %", ha="right", va="bottom", color=COL[m], fontsize=7, fontweight="bold")
    ax.text(3.95, 3 + 10 * len(filas), "within 1°:", ha="right", va="bottom", color=SUAVE, fontsize=6.5)
    ax.text(1.02, 104, "at 4°:", transform=ax.get_yaxis_transform(), va="center", color=SUAVE, fontsize=6.5)
    if not DV:  # con DeepVOG la nota choca; el pie ya lo dice
        ax.text(3.95, 3, "E09–E16, both eyes;\nno mark = miss", ha="right", va="bottom", fontsize=6.3, color=SUAVE)
    ax.text(1.02, 99, "1°", color=SUAVE, fontsize=6.5, va="top")
    ax.set_xlim(0, 4); ax.set_ylim(0, 100)
    ax.set_xlabel("Accepted error of the pupil centre (°)")
    ax.set_ylabel("Open-eye frames within error (%)" if H >= 2.35 else "Frames within error (%)")
    estilo(ax)
    fig.subplots_adjust(left=0.13, right=0.68, top=1 - 0.12 / H, bottom=0.4 / H)
    guardar(fig, "fig_mark1_curva" + ("_bajo" if H < 2.35 else ""))
    return nab


# ---------------------------------------------------------------- Fig. por persona
def fig_personas():
    """Las tres metricas primarias en un panel: cambio relativo de nuestro rastreador frente a PuReST por
    voluntario (E09-E16), todas 'menos es mejor' (a 5 px se usa su complemento: cuadros a mas de 5 px o sin
    marca). p de Wilcoxon exacto / Holm sobre los valores pareados: los del texto, recalculados con relativa.json."""
    R = json.load(open(os.path.join(MED, "closed_reviewed", "relativa.json")))
    S = [s for s in R if s != "TOTAL"]
    cer = lambda x: 100 * x["marcas_cerrado"] / max(x["cerrados"], 1)
    filas = [("95th-percentile error", lambda x: x["err95"], "p = 0.016 (Holm 0.031)"),
             ("Frames > 5 px off or unmarked", lambda x: 100 - x["a5px"], "p = 0.016 (Holm 0.031)"),
             ("Marks with the eye closed", cer, "p = 0.008 (Holm 0.023)")]
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.axvspan(-100, 0, color=COL["siev"], alpha=0.08, lw=0)
    ax.axvspan(0, 100, color=COL["purest"], alpha=0.08, lw=0)
    ax.text(-50, -0.95, "← better with ours", ha="center", va="center", fontsize=6.8, color=COL["siev"], fontweight="bold")
    ax.text(50, -0.95, "better with PuReST →", ha="center", va="center", fontsize=6.8, color="#00876a", fontweight="bold")
    jit = np.linspace(-0.17, 0.17, len(S)); D = 1.25
    for k, (nom, g, p) in enumerate(filas):
        y0 = k * D
        r = np.array([100 * (g(R[s]["siev"]) / g(R[s]["purest"]) - 1) for s in S])
        gana = r < 0
        ax.scatter(r, y0 + 0.3 + jit, s=13, color=[COL["siev"] if q else "#00b894" for q in gana], edgecolor="white", lw=0.5, zorder=3)
        for s, x_, y_, q in zip(S, r, y0 + 0.3 + jit, gana):
            if not q:
                ax.annotate(s[:3], (x_, y_), xytext=(4, 0), textcoords="offset points", va="center", fontsize=5.6, color=SUAVE)
        md = float(np.median(r))
        ax.plot([md, md], [y0 + 0.07, y0 + 0.53], color=TINTA, lw=1.3, zorder=4)
        ax.text(-98, y0 - 0.02, f"{nom}\nbetter in {int(gana.sum())} of 8; median (bar) {md:.0f} %; {p}".replace(" -", " −"),
                fontsize=5.8, color=TINTA, va="bottom", linespacing=1.15,
                bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85), zorder=5)
    ax.axvline(0, color=TINTA, lw=0.7)
    ax.set_xlim(-100, 100); ax.set_ylim(2 * D + 0.65, -1.2); ax.set_yticks([])
    ax.set_xticks([-100, -50, 0, 50, 100]); ax.set_xticklabels(["−100", "−50", "0", "+50", "+100"])
    ax.set_xlabel("Ours relative to PuReST (%); dot: one volunteer", fontsize=6.6)
    estilo(ax, grid="x")
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.99, bottom=0.15)
    guardar(fig, "fig_mark1_personas")


# ---------------------------------------------------------------- Fig. ojo cerrado
def recorte(img, o, marca, ojo, h=310, margen=45):
    """Mitad del ojo (480 px de ancho) y una franja de h px de alto que contiene la marca y el centro del ojo
    (mediana de la pupila con el ojo abierto), para que se vea el ojo cerrado y donde cayo la marca."""
    x0 = 0 if o == "od" else 480
    arriba, abajo = min(marca[1], ojo[1]) - margen, max(marca[1], ojo[1]) + margen
    y0 = int(np.clip(round((arriba + abajo) / 2 - h / 2), 0, img.shape[0] - h))
    y0 = int(np.clip(y0, max(0, abajo - h), max(0, arriba)))
    return img[y0:y0 + h, x0:x0 + 480], x0, y0


def fig_cerrado():
    """Barras: marcas con ojo cerrado por metodo. Muestra al azar (semilla fija) de cuadros cerrados donde PuReST marca."""
    MET = ("sinred", "pure", "purest", "siev")
    tot = {m: 0 for m in MET}; ncer = 0; casos = []
    for s in SEQS:
        ver = verdad(s); n = len(ver)
        for o in ("od", "oi"):
            ab, ce, V = estados(ver, o, s); ncer += int(ce.sum())
            P = {m: marcas(m, s, o, n) for m in MET}
            for m in MET:
                tot[m] += int((ce & ~np.isnan(P[m][:, 0])).sum())
            # centro de referencia del ojo: mediana de la pupila con ojo abierto
            cx, cy = np.nanmedian(V[ab, 0]), np.nanmedian(V[ab, 1])
            for i in np.flatnonzero(ce & ~np.isnan(P["purest"][:, 0])):
                casos.append((s, o, int(i), cx, cy, P["purest"][i], P["siev"][i]))
    rng = np.random.default_rng(20261215)
    sel = [casos[k] for k in sorted(rng.choice(len(casos), 8, replace=False))]
    fig = plt.figure(figsize=(7.16, 1.95))
    ax = fig.add_axes([0.115, 0.2, 0.22, 0.68])
    orden = ("purest", "pure", "sinred", "siev")
    v = [100 * tot[m] / ncer for m in orden]
    ax.barh(range(4), v, color=[COL[m] for m in orden], height=0.62)
    for k, (m, x) in enumerate(zip(orden, v)):
        ax.text(x + 0.6, k, f"{x:.1f} %", va="center", fontsize=7, color=TINTA)
    ax.set_yticks(range(4)); ax.set_yticklabels([NOM[m] for m in orden], color=TINTA)
    ax.invert_yaxis(); ax.set_xlim(0, 30); ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Closed-eye frames with a mark (%)")
    estilo(ax, grid="x")
    for k, (s, o, i, cx, cy, pq, ps) in enumerate(sel):
        img = cuadro_mjpeg(os.path.join(VID, s), i)
        rec, x0, y0 = recorte(img, o, pq, (cx, cy))
        a2 = fig.add_axes([0.375 + (k % 4) * 0.155, 0.52 - (k // 4) * 0.47, 0.15, 0.42])
        a2.imshow(rec, cmap="gray", vmin=0, vmax=255); a2.set_xticks([]); a2.set_yticks([])
        a2.scatter([pq[0] - x0], [pq[1] - y0], marker="+", s=70, color=COL["purest"], lw=1.6)
        if not np.isnan(ps[0]):
            a2.scatter([ps[0] - x0], [ps[1] - y0], marker="x", s=40, color=COL["siev"], lw=1.4)
        a2.set_xlim(0, rec.shape[1]); a2.set_ylim(rec.shape[0], 0)
        for sp in a2.spines.values():
            sp.set_color("#c8c8c8")
    fig.text(0.375, 0.985, "Random closed-eye frames with a PuReST mark (+); × = SIEV mark",
             fontsize=7, color=TINTA, va="top")
    guardar(fig, "fig_cerrado")
    return {m: tot[m] for m in MET}, ncer


def cuadro_mjpeg(d, idx):
    """Cuadro idx (desde 0) en la numeracion de la verdad y de los seguidores: decodificacion por defecto de
    ffmpeg, que descarta los ~24 cuadros con instante repetido de crudo.mkv (4 922 cuadros). No usar
    select=eq(n,...): cuenta antes de ese descarte y da un cuadro hasta ~24 posiciones corrido."""
    v = [f for f in os.listdir(d) if f.endswith((".mjpeg", ".mkv", ".avi"))][0]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", os.path.join(d, v), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE)
    try:
        for k in range(idx + 1):
            b = p.stdout.read(540 * 960)
            if len(b) < 540 * 960:
                raise IndexError(f"{d}: no hay cuadro {idx}")
    finally:
        p.kill(); p.wait()
    return np.frombuffer(b, np.uint8).reshape(540, 960)


# ---------------------------------------------------------------- Fig. cuadro real y gemelo
def fig_marcos():
    real = plt.imread(os.path.join(VID, "mark1_dev1", "pgm", "000400.pgm"))
    # tanda 2 (10-12-2026, generador depurado): el set con que se entreno r06a
    sint = cuadro_mjpeg(os.path.join(os.environ["SIEV_SINTETICO"], "sint_sueltos_s148"), 3)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.15))
    for ax, im, tt in zip(axs, (real, sint), ("(a) Mark1 camera frame, 960×540 at 120 fps",
                                             "(b) Synthetic twin of the same camera, random face (seed)")):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(tt, loc="left", color=TINTA)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.03)
    guardar(fig, "fig_marcos")


# ---------------------------------------------------------------- Fig. muestras del gemelo
def fig_gemelo():
    # Ejemplos de la tanda 2: 8 con iris entero dentro del recorte y 4 cerrados, una cara distinta
    # por ejemplo, al azar (semilla fija). Al azar puro salen ojos cortados por el borde: tambien
    # estan en el entrenamiento, pero no muestran bien el gemelo.
    D = os.environ["SIEV_SINTETICO_DS"]
    rng = np.random.default_rng(7)
    fs = list(rng.permutation(sorted(glob.glob(os.path.join(D, "sint_sueltos_s*.npz")))))
    abiertos, cerrados = [], []
    for f in fs:
        d = np.load(f); im, lab = d["imgs"], d["lab"]
        h, w = im.shape[1:]
        ok = [j for j in range(len(im)) if lab[j, 0] == 1 and lab[j, 3] > 12
              and lab[j, 3] + 6 < lab[j, 1] < w - lab[j, 3] - 6 and lab[j, 3] + 6 < lab[j, 2] < h - lab[j, 3] - 6]
        no = [j for j in range(len(im)) if lab[j, 0] == 0]
        if len(abiertos) < 8 and ok:
            abiertos.append(im[ok[rng.integers(len(ok))]])
        elif len(cerrados) < 4 and no:
            cerrados.append(im[no[rng.integers(len(no))]])
        if len(abiertos) == 8 and len(cerrados) == 4:
            break
    muestras = abiertos[:4] + cerrados[:2] + abiertos[4:] + cerrados[2:]
    fig, axs = plt.subplots(2, 6, figsize=(3.45, 1.45))
    for ax, im in zip(axs.flat, muestras):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.03, hspace=0.03)
    guardar(fig, "fig_gemelo_muestras")


# ---------------------------------------------------------------- Fig. pipeline con imagenes reales
def fig_pipeline():
    """Etapas del pipeline congelado sobre un cuadro real (OD). Caja, radio de la mancha y elipse salen
    de la traza real (datos_fig_pipeline.json); mapa de calor, centro de pupila y confianza de la red, de
    `examples/mapa_red.rs` sobre la mitad entera (datos_red_abierto/cerrado.json). La mancha y los rayos
    se redibujan con la misma regla para mostrar (mancha: umbral cuya region conectada tiene el area de la
    medida; rayos: maximo del gradiente hacia afuera entre 0,5 r y 1,7 r + 4). Tiempos: medida en vivo con
    la mascara (RESULTADOS.md, vivo_siev, 960x540 a 120 fps)."""
    import cv2
    from matplotlib.patches import Ellipse, FancyArrowPatch, Circle
    D = json.load(open(os.path.join(AQUI, "datos_fig_pipeline.json")))["cuadros"]
    NA = json.load(open(os.path.join(AQUI, "datos_red_abierto.json")))
    NC = json.load(open(os.path.join(AQUI, "datos_red_cerrado.json")))
    pgm = lambda i: cv2.imread(os.path.join(VID, "mark1_dev1", "pgm", f"{i + 1:06d}.pgm"), 0)
    q = D["400"]; im = pgm(400); dy = 54
    cx, cy, r = q["raw_x"], q["raw_y"] + dy, q["raw_radius"]
    x0, y0, x1, y1 = q["search_box"]; y0 += dy; y1 += dy
    X0, Y0, W, H = 40, 30, 250, 210          # recorte comun de los paneles del ojo
    rec = lambda a: a[Y0:Y0 + H, X0:X0 + W]
    # Ventana predicta desde el cuadro anterior (native_video.rs, B4): semilado max(2 r + 2 |v|, 2,5 r) con
    # r = radio suavizado; centro = anterior + velocidad (~ el centro de este cuadro, |v| < 0,2 px).
    rv = q["trk_radius_smoothed"]; sp = np.hypot(q["velocity_x"], q["velocity_y"])
    mg = int(max(2 * rv + 2 * sp, 2.5 * rv))
    px, py = int(cx - x0), int(cy - y0)
    sx, sy = max(px - mg, 0), max(py - mg, 0)
    sw, sh = min(2 * mg, x1 - x0 - sx), min(2 * mg, y1 - y0 - sy)
    wx, wy = x0 + sx, y0 + sy                     # esquina de la ventana en el cuadro
    win = im[wy:wy + sh, wx:wx + sw].astype(np.int32)
    # Relleno de reflejos (mejoras::quitar_reflejos_con, con refosc: minimo de los vecinos no marcados)
    umbral = int(np.clip(win.mean() + 60, 170, 250))
    brillo = win >= umbral
    masc = np.zeros(win.shape, bool)
    if brillo.any() and brillo.sum() <= 0.04 * win.size:
        masc = cv2.dilate(brillo.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        m = masc.copy()
        for _ in range(8):
            cambios = []
            for yy, xx in np.argwhere(m):
                ys_, xs_ = slice(max(yy - 1, 0), yy + 2), slice(max(xx - 1, 0), xx + 2)
                v = win[ys_, xs_][~m[ys_, xs_]]
                if v.size:
                    cambios.append((yy, xx, v.min()))
            if not cambios:
                break
            for yy, xx, v in cambios:
                win[yy, xx] = v; m[yy, xx] = False
    win = win.astype(np.uint8)
    im_rell = im.copy(); im_rell[wy:wy + sh, wx:wx + sw] = win
    g = cv2.GaussianBlur(win, (0, 0), 2.5)        # suavizar_gauss, sigma de la app
    # Mancha: region conectada bajo el umbral que uso el pipeline en este cuadro (threshold_used)
    n, lab = cv2.connectedComponents((g <= q["threshold_used"]).astype(np.uint8))
    k = lab[int(cy - wy), int(cx - wx)]
    mancha = np.zeros(im.shape, bool); mancha[wy:wy + sh, wx:wx + sw] = lab == k
    bys, bxs = np.nonzero(lab == k); bc = (bxs.mean(), bys.mean())   # centro de la mancha (ventana)
    # Rayos (elipse::borde_por_rayos): cada 0,5 px desde 0,5 r - 1, gradiente (v[i+4] - v[i]) / 2,
    # primer maximo local >= 2, refinado por parabola; fuera los puntos sobre el reflejo (mascara + 1 px)
    gf = g.astype(np.float32); H_, W_ = gf.shape
    def muestra(x, y):
        xi, yi = int(np.floor(x)), int(np.floor(y))
        if xi < 0 or yi < 0 or xi + 1 >= W_ or yi + 1 >= H_:
            return None
        fx, fy = x - xi, y - yi
        return (gf[yi, xi] * (1 - fx) * (1 - fy) + gf[yi, xi + 1] * fx * (1 - fy)
                + gf[yi + 1, xi] * (1 - fx) * fy + gf[yi + 1, xi + 1] * fx * fy)
    rb = max(r, 4.0); r0, r1 = 0.5 * rb, 1.7 * rb + 4
    pts, fuera = [], []
    for kk in range(180):
        th = 2 * np.pi * kk / 180; ux, uy = np.cos(th), np.sin(th)
        v = [muestra(bc[0] + ux * (r0 - 1 + 0.5 * jj), bc[1] + uy * (r0 - 1 + 0.5 * jj)) for jj in range(int((r1 - r0) / 0.5) + 6)]
        if None in v[:6]:
            continue
        gr = [(v[ii + 4] - v[ii]) * 0.5 for ii in range(len(v) - 4) if v[ii + 4] is not None and v[ii] is not None]
        for ii in range(1, min(len(gr) - 1, int((r1 - r0) / 0.5))):
            g0, g1, g2 = gr[ii - 1], gr[ii], gr[ii + 1]
            if g1 >= 2 and g1 >= g0 and g1 > g2:
                den = g0 - 2 * g1 + g2
                d = np.clip(0.5 * (g0 - g2) / den, -1, 1) if abs(den) > 1e-6 else 0.0
                tt = r0 + 0.5 * (ii + d); xx, yy = bc[0] + ux * tt, bc[1] + uy * tt
                xr, yr = int(round(xx)), int(round(yy))
                sobre = masc[max(yr - 1, 0):yr + 2, max(xr - 1, 0):xr + 2].any()
                (fuera if sobre else pts).append((xx + wx, yy + wy))
                break
    pts, fuera = np.array(pts), np.array(fuera).reshape(-1, 2)
    bcx, bcy = bc[0] + wx, bc[1] + wy
    imc = pgm(2906)

    def calor(N, ax):
        m = np.array(N["mapa"]); paso = 4 * N["d"]         # celda del mapa en px del cuadro
        ext = (0 - X0, m.shape[1] * paso - X0, m.shape[0] * paso - Y0, 0 - Y0)
        ax.imshow(np.ma.masked_less(m, 0.04), cmap="magma", vmin=0, vmax=1, alpha=0.6, extent=ext,
                  interpolation="bilinear")
        ax.set_xlim(0, W); ax.set_ylim(H, 0)

    fig = plt.figure(figsize=(7.16, 2.25))
    yb, hb = 0.37, 0.50
    paneles = [(0.005, yb, 0.245, hb)] + [(0.262 + k * 0.148, yb, 0.138, hb) for k in range(5)]
    axs = [fig.add_axes(p) for p in paneles]
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#c8c8c8"); sp.set_linewidth(0.6)
    VERDE, AZUL, ROJO, NAR = "#00b894", COL["siev"], "#e0245e", "#ffb000"
    tit = dict(fontsize=6.8, color=TINTA, pad=2, linespacing=1.1)
    etiqueta = lambda ax, x, y, t, c: ax.text(x, y, t, color="white", fontsize=6.0, fontweight="bold", va="top",
                                              bbox=dict(boxstyle="round,pad=0.2", fc=c, ec="none"))
    # (a)
    ax = axs[0]; ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.add_patch(Rectangle((0, dy), 480, 540 - dy, fill=False, ec=AZUL, lw=1.0))
    ax.add_patch(Rectangle((480, dy), 480, 540 - dy, fill=False, ec=AZUL, lw=1.0, ls=(0, (3, 2))))
    ax.add_patch(Rectangle((X0, Y0), W, H, fill=False, ec="white", lw=0.8))
    ax.set_title("(a) One camera,\nboth eyes, 960×540", **tit)
    # (b) red: mapa, centro de pupila, iris, abierto
    ax = axs[1]; ax.imshow(rec(im), cmap="gray", vmin=0, vmax=255); calor(NA, ax)
    ax.plot(NA["cx"] - X0, NA["cy"] - Y0, "x", color="white", ms=6, mew=1.5)
    etiqueta(ax, 6, 8, f"open {NA['conf']:.2f}", AZUL)
    ax.set_title("(b) Network: pupil\ncentre, open?", **tit)
    # (c) caja de busqueda y mancha
    ax = axs[2]; ax.imshow(rec(im_rell), cmap="gray", vmin=0, vmax=255)
    ax.add_patch(Rectangle((x0 - X0, y0 - Y0), x1 - x0, y1 - y0, fill=False, ec=AZUL, lw=1.2))
    ax.add_patch(Rectangle((wx - X0, wy - Y0), sw, sh, fill=False, ec="white", lw=0.8, ls=(0, (2.5, 1.5))))
    m = np.zeros((*im.shape, 4)); m[mancha] = (1, 0.72, 0, 0.6); ax.imshow(rec(m))
    for f in (0.15, 0.75):
        ax.add_patch(Circle((NA["cx"] - X0, NA["cy"] - Y0), f * NA["r"], fill=False, ec=NAR, lw=0.6, ls=(0, (1.5, 1.5))))
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_title("(c) Box, window; glints\nfilled, dark blob", **tit)
    # (d) rayos
    ax = axs[3]; ax.imshow(rec(im_rell), cmap="gray", vmin=0, vmax=255)
    for (px, py) in pts[::3]:
        ax.plot([bcx - X0, px - X0], [bcy - Y0, py - Y0], color="#ffd166", lw=0.35, alpha=0.8)
    ax.plot(pts[:, 0] - X0, pts[:, 1] - Y0, ".", color=ROJO, ms=1.6)
    ax.set_title("(d) 180 rays:\nedge points", **tit)
    # (e) elipse, centro reportado y centro de la red
    ax = axs[4]; ax.imshow(rec(im), cmap="gray", vmin=0, vmax=255)
    ax.add_patch(Ellipse((cx - X0, cy - Y0), 2 * q["raw_a"], 2 * q["raw_b"], angle=q["raw_ang"], fill=False, ec=VERDE, lw=1.2))
    ax.plot(cx - X0, cy - Y0, "+", color=VERDE, ms=7, mew=1.4)
    ax.plot(NA["cx"] - X0, NA["cy"] - Y0, "x", color="white", ms=4, mew=1.0)
    ax.set_title("(e) RANSAC ellipse:\nreported centre (+)", **tit)
    # (f) cerrado
    ax = axs[5]; ax.imshow(rec(imc), cmap="gray", vmin=0, vmax=255); calor(NC, ax)
    etiqueta(ax, 6, 8, f"open {NC['conf']:.2f}", "#6b6b6b")
    ax.text(W / 2, H * 0.86, "closed: no mark", color="white", fontsize=6.3, ha="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc=AZUL, ec="none"))
    ax.set_title("(f) Network:\neye closed", **tit)
    for k in range(4):
        a, b = paneles[k], paneles[k + 1]
        fig.add_artist(FancyArrowPatch((a[0] + a[2] + 0.001, yb + hb / 2), (b[0] - 0.001, yb + hb / 2), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=7, color=SUAVE, lw=0.8))
    notas = ["R4: one sensor, one clock", "R1, R5: coarse, trained\nonly on the synthetic twin",
             "R2: no search far from\nthe pupil; no lash blobs", "R2: edge robust to\nglints and lids",
             "R3: fine centre on the\nreal image (× = network)", "R1: no false movement\nwith the eye closed"]
    for (px, py, pw, ph), t in zip(paneles, notas):
        fig.text(px + pw / 2, yb - 0.025, t, ha="center", va="top", fontsize=6.0, color=SUAVE, linespacing=1.12)
    # presupuesto de tiempo: 120 fps = 8,33 ms por cuadro (medido en vivo, ambos ojos, un hilo)
    axt = fig.add_axes((0.262, 0.03, 0.733, 0.13))
    etapas = [("decode", 1.2, "#b9b9b9"), ("network", 1.0, AZUL), ("blob + ellipse", 1.6, VERDE), ("display", 0.3, "#d9d9d9")]
    x = 0.0
    for nom, t, c in etapas:
        axt.barh(0, t, left=x, height=1.0, color=c, ec="white", lw=1.2)
        if t >= 0.6:
            axt.text(x + t / 2, 0, f"{nom} {t:.1f} ms", ha="center", va="center", fontsize=5.6,
                     color="white" if c in (AZUL, VERDE) else TINTA, linespacing=1.0)
        else:
            axt.text(x + t / 2, 0.6, f"{nom} {t:.1f} ms", ha="center", va="bottom", fontsize=5.4, color=SUAVE)
        x += t
    axt.barh(0, 1000 / 120 - x, left=x, height=1.0, color="none", ec="#c8c8c8", lw=0.6, ls=(0, (2, 2)))
    axt.text(x + (1000 / 120 - x) / 2, 0, f"free {1000 / 120 - x:.1f} ms", ha="center", va="center", fontsize=5.6, color=SUAVE)
    axt.set_xlim(0, 1000 / 120); axt.set_ylim(-0.6, 1.3); axt.axis("off")
    fig.text(0.005, 0.097, "Time per frame, both eyes,\none thread (live, 120 fps):", fontsize=6.0, color=TINTA, va="center", linespacing=1.1)
    fig.text(0.995, 0.165, "budget at 120 fps: 8.3 ms", fontsize=5.6, color=SUAVE, ha="right")
    guardar(fig, "fig_pipeline")


# ---------------------------------------------------------------- Fig. LPW
def fig_trazo(seq="E11", o="oi", i0=2700, W=480, columna=False, alto=3.6, nombre=None):
    """Trazo de VNG: posicion horizontal y velocidad de la verdad, SIEV y PuReST en 4 s. Tramo
    (E11 OI desde 2700; percentil 85 con ranking_tramos(), el codigo que eligio el 64 no quedo guardado) de los 224 de 4 s con >= 8 cuadros cerrados, >= 5 cuadros a > 100 grados/s y > 70 %
    abiertos, ordenados por (saltos > 10 px y marcas cerradas de PuReST) - (las de SIEV)."""
    s = [q for q in SEQS if q.startswith(seq)][0]
    ver = verdad(s); n = len(ver)
    ab, ce, V = estados(ver, o, s)
    sl = slice(i0, i0 + W); t = np.arange(W) / 120
    g = GR[o]; ref = np.nanmedian(V[sl, 0])
    pos = lambda P: (P[sl, 0] - ref) * g
    def vel(P):
        x = P[:, 0] * g; v = np.full(n, np.nan); v[2:-2] = (x[4:] - x[:-4]) / (4 / 120); return v[sl]
    S = marcas("siev", s, o, n); R = marcas("purest", s, o, n)
    fs = 5.4 if columna else 6.3
    fig, axs = plt.subplots(3, 1, figsize=(3.45, 2.35) if columna else (7.16, alto), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.25, 1, 1], hspace=0.12))
    for ax in axs:
        estilo(ax)
        for k in np.flatnonzero(ce[sl]):
            ax.axvspan(t[k] - 0.5 / 120, t[k] + 0.5 / 120, color="#dfe9f7", lw=0, zorder=0)
    ax = axs[0]
    ax.plot(t, pos(V), color="#9a9a9a", lw=2.6, label="ground truth (SAM 2)", solid_capstyle="round")
    ax.plot(t, pos(R), color=COL["purest"], lw=0.9, label="PuReST")
    ax.plot(t, pos(S), color=COL["siev"], lw=0.9, label="Ours")
    mR = ~np.isnan(R[sl, 0]) & ce[sl]
    ax.plot(t[mR], pos(R)[mR], "x", color=COL["purest"], ms=3.5, mew=0.9)
    ax.set_ylabel("position (°)" if columna or alto < 3.6 else "horizontal\nposition (°)")
    if columna:
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.98), fontsize=fs, ncol=3, frameon=False, handlelength=1.2,
                  columnspacing=0.8, borderaxespad=0)
    else:
        ax.legend(loc="upper left", fontsize=fs, ncol=3, frameon=False, handlelength=1.6)
    lim = np.nanpercentile(np.abs(pos(V)), 99.5) * 1.6 + 2
    ax.set_ylim(-lim, lim)
    vV = vel(V)
    for ax, P, m in ((axs[1], S, "siev"), (axs[2], R, "purest")):
        ax.plot(t, vV, color="#9a9a9a", lw=2.2)
        ax.plot(t, vel(P), color=COL[m], lw=0.8)
        for y in (-20, 20):
            ax.axhline(y, color=SUAVE, lw=0.5, ls=(0, (3, 2)))
        ax.set_ylim(-400, 400); ax.set_ylabel(f"{NOM[m]}\nvel. (°/s)" if columna else ("vel. (°/s)" if alto < 3.6 else f"velocity (°/s)\n{NOM[m]}"))
        if alto < 3.6 and not columna:
            ax.text(0.004, 0.96, NOM[m], transform=ax.transAxes, ha="left", va="top", fontsize=fs, color=COL[m], fontweight="bold")
        fuera = np.nansum(np.abs(vel(P)) > 400)
        if fuera:
            ax.text(t[-1], 390, f"{fuera} samples beyond ±400 °/s", ha="right", va="top", fontsize=fs, color=COL[m])
    axs[2].set_xlabel("time (s)"); axs[2].set_xlim(0, t[-1])
    if not columna:
        if alto >= 3.6:
            axs[0].text(t[-1], lim * 0.95, f"{seq}, {'left' if o == 'oi' else 'right'} eye; shaded: eye closed (ground truth)",
                        ha="right", va="top", fontsize=6.2, color=SUAVE)
        fig.subplots_adjust(left=0.1 if alto == 3.6 else 0.088, right=0.99, top=1 - 0.072 / alto, bottom=0.4 / alto)
        guardar(fig, nombre or ("fig_trazo" if alto == 3.6 else "fig_trazo_bajo"))
    else:
        for ax in axs:
            ax.tick_params(labelsize=fs); ax.yaxis.label.set_size(fs + 0.3)
        axs[2].xaxis.label.set_size(fs + 0.3)
        fig.subplots_adjust(left=0.19, right=0.985, top=0.94, bottom=0.13)
        guardar(fig, "fig_trazo_col")


def fig_lpw():
    cur = {"purest": [24, 57, 72, 79, 85, 88, 91, 92, 94, 94, 95, 95, 96, 96, 96],
           "pure": [27, 56, 66, 73, 78, 81, 84, 86, 87, 88, 89, 89, 90, 90, 90],
           "siev": [12, 45, 59, 65, 69, 72, 75, 77, 79, 80, 81, 82, 82, 82, 83]}
    if DV:  # DeepVOG sobre LPW original (data/lpw/lpw_deepvog.txt)
        cur["deepvog"] = [20, 47, 60, 67, 72, 76, 79, 81, 83, 84, 85, 85, 86, 86, 87]
    x = np.arange(1, 16)
    H = 1.8 if os.environ.get("FIG_BAJO") else 2.2
    fig, ax = plt.subplots(figsize=(3.45, H))
    ylab, prev = {}, None
    for m in sorted(cur, key=lambda m: -cur[m][-1]):  # de arriba abajo, separadas
        ylab[m] = cur[m][-1] if prev is None else min(cur[m][-1], prev - (11 if H < 2.2 else 8))
        prev = ylab[m]
    for m in ("pure", "deepvog", "purest", "siev"):
        if m not in cur:
            continue
        ax.plot(x, cur[m], color=COL[m], lw=1.8 if m == "siev" else 1.4, marker="o", ms=2.8, mec="white", mew=0.5)
        etiqueta_linea(ax, ylab[m], f"{NOM[m]} {cur[m][4]} %", m, lw=1.8 if m == "siev" else 1.4)
    ax.text(1.02, 104, "at 5 px:", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5, color=SUAVE)
    ax.text(14.8, 20, "LPW, persons 12–22", ha="right", fontsize=6.3, color=SUAVE)
    ax.axvline(5, color=SUAVE, lw=0.6, ls=(0, (3, 3)))
    ax.text(5.2, 6, "5 px (literature)", fontsize=6.5, color=SUAVE)
    ax.set_xlim(1, 15); ax.set_ylim(0, 100); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax.set_xlabel("Maximum accepted error (px of the LPW image)"); ax.set_ylabel("Frames within error (%)")
    estilo(ax)
    fig.subplots_adjust(left=0.13, right=0.64, top=1 - 0.176 / H, bottom=0.396 / H)
    guardar(fig, "fig_lpw" + ("_bajo" if H < 2.2 else ""))


if __name__ == "__main__":
    print("abiertos (cuadros-ojo):", fig_curva())
    fig_personas()
    if VID:
        print(fig_cerrado())
    else:
        print("fig_cerrado: falta SIEV_VIDEOS (grabaciones no publicadas), se salta")
    if VID and os.environ.get("SIEV_SINTETICO"):
        fig_marcos()
    else:
        print("fig_marcos: faltan SIEV_VIDEOS y SIEV_SINTETICO, se salta")
    if os.environ.get("SIEV_SINTETICO_DS"):
        fig_gemelo()
    else:
        print("fig_gemelo: falta SIEV_SINTETICO_DS, se salta")
    if VID:
        fig_pipeline()
    else:
        print("fig_pipeline: falta SIEV_VIDEOS, se salta")
    fig_lpw()
    fig_trazo(alto=2.3)
