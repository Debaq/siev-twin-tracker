"""Compara SIEV y PuReST sobre la MISMA grabacion de la mascara (prueba_vivo.sh).

uso: python3 -I comparar_vivo.py <base_siev> <csv_purest> [fases.json]
  <base_siev>: ruta sin extension de la grabacion de vivo_siev (.mjpeg, .tiempos, .csv)
  <csv_purest>: CSV de vivo_pure sobre ese .mjpeg (f = indice del cuadro)
  fases.json: [[inicio_s, fin_s, "nombre"], ...] del protocolo; con "quieto" y "cerrados" se mide
              velocidad falsa y marcas con ojos cerrados (se descartan 0,7 s al inicio y al final de cada fase)
No hay verdad: donde difieren, el mosaico muestra los cuadros para decidir a ojo quien acierta.
Escribe <base_siev>_comparacion.png, _difieren.png y _resumen.txt.
"""
import csv, json, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base, f_purest = sys.argv[1], sys.argv[2]
fases = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else []
GR = {"od": 0.47, "oi": 0.40}
COL = {"SIEV": "#257de0", "PuReST": "#00b894"}
FPS = 120.0

t_vid = [float(l) for l in open(base + ".tiempos") if l.strip()]
n = len(t_vid)
fila = {round(float(r["t_s"]), 6): r for r in csv.DictReader(open(base + ".csv"))}
S = {o: np.full((n, 2), np.nan) for o in ("od", "oi")}
sin_fila = 0
for i, t in enumerate(t_vid):
    r = fila.get(round(t, 6))
    if r is None:
        sin_fila += 1
        continue
    for o in ("od", "oi"):
        if r[o + "_x"]:
            S[o][i] = (float(r[o + "_x"]), float(r[o + "_y"]))
P = {o: np.full((n, 2), np.nan) for o in ("od", "oi")}
for r in csv.DictReader(open(f_purest)):
    i = int(r["f"])
    if i < n and float(r["confianza"]) > 0.66 and float(r["x"]) > 0:
        P[r["ojo"]][i] = (float(r["x"]), float(r["y"]))
M = {"SIEV": S, "PuReST": P}
t = (np.array(t_vid) - t_vid[0])


def en_fase(nombre, borde=0.7):
    m = np.zeros(n, bool)
    for a, b, nom in fases:
        if nom == nombre:
            m |= (t >= a + borde) & (t <= b - borde)
    return m


def saltos(X):
    c = 0; ok = ~np.isnan(X[:, 0])
    for i in np.flatnonzero(ok):
        v = [X[j] for j in range(max(i - 3, 0), min(i + 4, n)) if j != i and ok[j]]
        if len(v) >= 3 and (np.abs(X[i] - np.median(v, axis=0)) > 6).any():
            c += 1
    return c


def vel(X, k):
    v = np.full(n, np.nan)
    d = (X[4:] - X[:-4]) / 4 * FPS * k
    v[2:-2] = np.hypot(d[:, 0], d[:, 1])
    return v


lin = [f"Grabacion: {base}.mjpeg, {n} cuadros ({t[-1]:.1f} s, {n / max(t[-1], 1e-9):.1f} cuadros/s)",
       f"Cuadros del video sin fila de SIEV: {sin_fila}", ""]
quieto, cerrado = en_fase("quieto"), en_fase("cerrados")
dif_casos = []
for o in ("od", "oi"):
    lin.append(f"== {o.upper()} ==")
    for m in M:
        X = M[m][o]; hay = ~np.isnan(X[:, 0])
        v = vel(X, GR[o])
        txt = f"  {m:7} con marca {100 * hay.mean():5.1f} %   saltos > 6 px {saltos(X):5d}"
        if quieto.any():
            q = quieto & ~np.isnan(v)
            txt += f"   vel. > 20 °/s mirando quieto {100 * (v[q] > 20).mean() if q.any() else float('nan'):5.2f} %"
        if cerrado.any():
            txt += f"   marcas con ojos cerrados {100 * hay[cerrado].mean():5.1f} % de {int(cerrado.sum())}"
        lin.append(txt)
    a, b = M["SIEV"][o], M["PuReST"][o]
    ambos = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
    d = np.hypot(*(a[ambos] - b[ambos]).T)
    lin.append(f"  con marca en los dos: {int(ambos.sum())} cuadros; distancia SIEV-PuReST mediana {np.median(d):.2f} px "
               f"({np.median(d) * GR[o]:.2f}°), p95 {np.percentile(d, 95):.1f} px, > 5 px en {100 * (d > 5).mean():.1f} %")
    solo_s = int((~np.isnan(a[:, 0]) & np.isnan(b[:, 0])).sum()); solo_p = int((np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])).sum())
    lin.append(f"  solo SIEV marca: {solo_s} cuadros; solo PuReST marca: {solo_p} cuadros")
    for i in np.flatnonzero(ambos):
        dd = np.hypot(*(a[i] - b[i]))
        if dd > 5:
            dif_casos.append((dd, i, o))
    lin.append("")
open(base + "_resumen.txt", "w").write("\n".join(lin) + "\n")
print("\n".join(lin))

# --- figura: posicion horizontal y vertical en el tiempo, por ojo ---
fig, axs = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
for k, (o, eje, nomeje) in enumerate([("od", 0, "OD horizontal"), ("od", 1, "OD vertical"), ("oi", 0, "OI horizontal"), ("oi", 1, "OI vertical")]):
    ax = axs[k]
    for a, b, nom in fases:
        ax.axvspan(a, b, color="#f3f3f3" if k % 2 == 0 and nom != "cerrados" else ("#e4e4e4" if nom == "cerrados" else "white"), zorder=0)
        if k == 0:
            ax.text((a + b) / 2, 1.02, nom, transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="#555")
    for m in ("PuReST", "SIEV"):
        X = M[m][o]
        base_px = np.nanmedian(X[:, eje])
        ax.plot(t, (X[:, eje] - base_px) * GR[o] * (-1 if eje == 1 else 1), color=COL[m], lw=0.9 if m == "PuReST" else 1.2, label=m)
    ax.set_ylabel(nomeje + " (°)", fontsize=8)
    ax.set_ylim(-35, 35)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
axs[-1].set_xlabel("tiempo (s)")
fig.suptitle("Misma grabacion: SIEV y PuReST (sin verdad; un hueco = sin marca)", fontsize=10)
fig.tight_layout()
fig.savefig(base + "_comparacion.png", dpi=130)

# --- mosaico: los cuadros donde mas difieren (uno por cada 0,25 s como maximo) ---
dif_casos.sort(reverse=True)
elegidos, usados = [], []
for dd, i, o in dif_casos:
    if all(abs(i - j) > 30 for j in usados):
        elegidos.append((dd, i, o)); usados.append(i)
    if len(elegidos) == 12:
        break
if elegidos:
    fig, axs = plt.subplots(3, 4, figsize=(12, 7.2))
    for ax in axs.flat:
        ax.axis("off")
    for ax, (dd, i, o) in zip(axs.flat, sorted(elegidos, key=lambda x: x[1])):
        out = subprocess.run(["ffmpeg", "-v", "error", "-f", "mjpeg", "-i", base + ".mjpeg", "-vf", f"select=eq(n\\,{i})",
                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
        if len(out) != 960 * 540:
            continue
        im = np.frombuffer(out, np.uint8).reshape(540, 960)
        c = (M["SIEV"][o][i] + M["PuReST"][o][i]) / 2
        x0, y0 = int(max(min(c[0] - 110, 960 - 220), 0)), int(max(min(c[1] - 80, 540 - 160), 0))
        ax.imshow(im[y0:y0 + 160, x0:x0 + 220], cmap="gray", vmin=0, vmax=255)
        for m, mk in (("PuReST", "+"), ("SIEV", "x")):
            ax.scatter([M[m][o][i, 0] - x0], [M[m][o][i, 1] - y0], marker=mk, s=90, color=COL[m], lw=2)
        ax.set_title(f"{t[i]:.2f} s  {o.upper()}  difieren {dd:.0f} px", fontsize=8)
    fig.suptitle("Donde mas difieren: + PuReST, × SIEV (decidir a ojo)", fontsize=10)
    fig.tight_layout()
    fig.savefig(base + "_difieren.png", dpi=110)
print(f"figuras: {base}_comparacion.png, {base}_difieren.png")
