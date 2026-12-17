"""Figura: curva de acierto en LPW (personas 12-22) para SIEV, PuRe y PuReST.

uso: python3 figura_lpw.py docs/paper1/figuras/lpw_curvas_12_22.json docs/paper1/figuras/lpw_curva_12_22
El json trae, por metodo, el % de cuadros con error <= 1..15 px (cuadro sin marca = fallo).
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1]))
series = [("PuReST", "PuReST original", "#00b894", "s"), ("PuRe", "PuRe original", "#f47230", "^"), ("SIEV", "SIEV achicada", "#257de0", "o")]
tinta, suave = "#1f1f1f", "#6b6b6b"
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
x = list(range(1, 16))
for nom, clave, color, m in series:
    y = d[clave]
    ax.plot(x, y, color=color, lw=2, marker=m, ms=5, markeredgecolor="white", markeredgewidth=1)
    ax.annotate(f"{nom}  {y[-1]:.0f} %", (15, y[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=tinta, fontsize=9)
    ax.annotate(f"{y[4]:.1f}".replace(".", ","), (5, y[4]), xytext=(0, 7), textcoords="offset points", ha="center", color=tinta, fontsize=8)
ax.axvline(5, color=suave, lw=0.8, ls=(0, (3, 3)))
ax.text(5.15, 3, "5 px: corte habitual", color=suave, fontsize=8)
ax.set_xlim(1, 15); ax.set_ylim(0, 100); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
ax.set_xlabel("Error máximo aceptado (px de LPW)", color=suave, fontsize=9)
ax.set_ylabel("Cuadros dentro del error (%)", color=suave, fontsize=9)
ax.set_title("LPW, personas 12–22: cuadros con la pupila ubicada, según el error aceptado", loc="left", fontsize=10, color=tinta)
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c8c8c8")
ax.tick_params(colors=suave, labelsize=8)
fig.text(0.01, 0.01, "64 858 cuadros; cuadro sin marca = fallo. SIEV sobre LPW achicado al tamaño de la Mark1; PuRe y PuReST sobre el video original.",
         fontsize=7, color=suave)
fig.subplots_adjust(left=0.09, right=0.84, top=0.91, bottom=0.16)
for ext in ("png", "svg"):
    fig.savefig(f"{sys.argv[2]}.{ext}")
