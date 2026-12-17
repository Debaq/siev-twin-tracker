"""Escena Blender (bpy) de la mascara VNG. 1 unidad de Blender = 1 mm.

Marco de la cabeza: x = derecha del paciente, y = hacia delante (cara -> camara),
z = arriba. Los ojos miran a +y. La camara mira hacia -y; por eso el ojo
derecho del paciente (OD, x>0) sale a la IZQUIERDA de la imagen.
"""
import math
import copy
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler

PARAMS = {
    "res": [960, 540], "fps": 120,
    "ipd_mm": 66.0,
    "camara": {
        "pos": [4.0, 62.0, -22.0],      # mm, marco cabeza
        "apunta": [4.0, 10.0, -10.2],     # punto al que mira
        "focal_px": 720.0,              # distancia focal en px (r = 2 f sin(theta/2), equisolido)
        "tipo_lente": "FISHEYE_EQUISOLID",
        "obturador_s": 1 / 240,
    },
    "leds": {                            # LED de reflejos: marco de la camara (x der. imagen, y arriba, -z hacia la cara)
        "pos": [[-24.0, 0.0, -22.0], [24.0, 0.0, -22.0]],
        "radio_mm": 2.0, "potencia": 100.0,
    },
    "luces": {                           # iluminacion de la cara (no dan reflejos en la cornea)
        "pos": [[-9.0, -2.0, -14.0], [9.0, -2.0, -14.0]],
        "radio_mm": 3.0, "potencia": 11.0,
    },
    "mirada_base_deg": {"od": [-12.0, -6.0], "oi": [12.0, -6.0]},  # [h0, v0]: mirada de referencia (angulo = base + h)
    "ojo": {
        "r_globo": 12.0, "r_cornea": 7.8, "apex": 13.5, "ior": 1.376,
        "iris_r": 6.1, "prof_iris": 3.2,  # profundidad del iris bajo el apice
        "pupila_mm_defecto": 3.0,
        "color_iris": 0.26, "color_esclera": 0.78,
    },
    "parpados": {
        "zu_abierto": 4.5, "zl_abierto": -5.8, "z_cerrado": -2.5,
        "z_esquina": -1.0, "semiancho": 12.0, "exponente": 0.7,
        "sigue_v": 0.5, "domo_mm": 2.5, "domo_sigma": 10.0,
        # parpado apoyado sobre el globo: la piel sigue una esfera de radio apex + apoyo_mm
        # centrada en cada ojo (None = domo gaussiano de la tanda 1, que flotaba 3-5 mm)
        "apoyo_mm": None,
        # parpado superior caido del lado externo: fraccion de la abertura que tapa en la esquina
        "caida_lateral": 0.0,
        "pestanas_sup_mm": 3.6, "pestanas_inf_mm": 1.8, "n_pest_sup": 24, "n_pest_inf": 12,
    },
    "piel": {"albedo": 0.62, "base_y": 12.0, "celda_mm": 0.6},
    # rasgos de la zona del ojo (10-12-2026); todo en 0 = cara lisa de la tanda 1
    "rasgos": {"ceja": 0.0, "ceja_z": 11.0, "ceja_ancho": 2.5,   # oscurecimiento 0..1, altura y grosor (mm)
               "bolsa_mm": 0.0, "surco": 0.0,                     # bulto bajo el parpado inferior y su surco oscuro
               "pliegue_caido_mm": 0.0,                           # piel del parpado superior que cuelga
               # ojo cerrado real (Mark1): banda oscura y gruesa de pestanas juntas, mas densa
               # hacia una esquina, con un mechon; aparece al cerrar
               "banda_pest": 0.0, "banda_ancho": 1.5, "banda_sesgo": 0.0,   # oscurecimiento, grosor mm, -1 nasal..+1 externo
               "mechon": 0.0, "mechon_lado": 1.0, "mechon_mm": 2.5},
    "mascara_borde": {"activo": True, "y": 30.0, "z0": -24.0},
    "render": {"muestras": 8, "denoise": True, "muestras_mascara": 12, "dispositivo": "CPU",
               "motion_blur": True, "persistente": True,
               # pasos de exposicion del cuadro normal: Standard recorta en 1,0 y la piel
               # pasaba de 1 (techo plano en 12-80 % de la imagen, tanda 1); el
               # postproceso deshace la exposicion y ajusta el brillo (post.media)
               "exposicion": -3.0},
}


def mezclar(base, extra):
    r = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(r.get(k), dict):
            r[k] = mezclar(r[k], v)
        else:
            r[k] = v
    return r


# ---------------------------------------------------------------- mallas
def malla_casquete(nombre, radio, th0, th1, centro=(0, 0, 0), nseg=96, nring=28, mat=None, invertir=False):
    """Casquete esferico con eje polar +y. th en radianes desde +y."""
    verts, caras = [], []
    cx, cy, cz = centro
    rings = []
    for i in range(nring + 1):
        th = th0 + (th1 - th0) * i / nring
        rings.append(th)
    idx = []
    for i, th in enumerate(rings):
        if abs(th) < 1e-9 or abs(th - math.pi) < 1e-9:
            idx.append([len(verts)] * nseg)
            verts.append((cx, cy + radio * math.cos(th), cz))
        else:
            row = []
            for j in range(nseg):
                ph = 2 * math.pi * j / nseg
                row.append(len(verts))
                verts.append((cx + radio * math.sin(th) * math.cos(ph),
                              cy + radio * math.cos(th),
                              cz + radio * math.sin(th) * math.sin(ph)))
            idx.append(row)
    for i in range(nring):
        for j in range(nseg):
            a, b = idx[i][j], idx[i][(j + 1) % nseg]
            c, d = idx[i + 1][(j + 1) % nseg], idx[i + 1][j]
            f = [a, b, c, d]
            f = [x for k, x in enumerate(f) if x not in f[:k]]
            if len(f) >= 3:
                caras.append(f if not invertir else f[::-1])
    me = bpy.data.meshes.new(nombre)
    me.from_pydata(verts, [], caras)
    me.update()
    ob = bpy.data.objects.new(nombre, me)
    bpy.context.scene.collection.objects.link(ob)
    # orientar normales hacia fuera del centro de la esfera
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return ob


def malla_disco(nombre, radio, y, nseg=96, nring=6):
    verts = [(0, y, 0)]
    for i in range(1, nring + 1):
        for j in range(nseg):
            ph = 2 * math.pi * j / nseg
            verts.append((radio * i / nring * math.cos(ph), y, radio * i / nring * math.sin(ph)))
    caras = [[0, 1 + j, 1 + (j + 1) % nseg] for j in range(nseg)]
    for i in range(1, nring):
        for j in range(nseg):
            a = 1 + (i - 1) * nseg + j
            b = 1 + (i - 1) * nseg + (j + 1) % nseg
            caras.append([a, b, b + nseg, a + nseg])
    me = bpy.data.meshes.new(nombre)
    me.from_pydata(verts, [], caras)
    me.update()
    ob = bpy.data.objects.new(nombre, me)
    bpy.context.scene.collection.objects.link(ob)
    bm = bmesh.new(); bm.from_mesh(me)
    for f in bm.faces:
        f.normal_update()
        if f.normal.y < 0:
            f.normal_flip()
    bm.to_mesh(me); bm.free()
    return ob


def smax(a, b, k):
    return 0.5 * (a + b + np.sqrt((a - b) ** 2 + k * k))


def altura_cara(x, z, P):
    """Superficie continua de la cara: frente/cejas, mejillas, puente y dorso de la nariz,
    con un domo suave de parpado (1 a 3 mm) sobre cada globo."""
    c = P.get("cara", {})  # forma (aleatorio.py): por defecto la cara de siempre
    base = P["piel"]["base_y"] - c.get("curvatura", 0.0016) * x ** 2 + c.get("frente", 1.5) * np.exp(-((z - 9) / 5.0) ** 2) \
        - 3.0 * np.exp(-((z + 14) / 7.0) ** 2) * np.exp(-((np.abs(x) - 30) / 14.0) ** 2) * 0
    zz = np.clip(-z / 45.0, 0, 1)
    nar = c.get("nariz", 1.0) * (5.0 + 25.0 * zz ** 1.5) * np.exp(-(x / (8.0 + 0.12 * np.maximum(-z, 0))) ** 2)
    y = base + nar
    xe = P["ipd_mm"] / 2
    pl = P["parpados"]
    apoyo = pl.get("apoyo_mm")
    for s_ in (+1, -1):
        d2 = (x - s_ * xe) ** 2 + z ** 2
        if apoyo is None:
            y = y + pl["domo_mm"] * np.exp(-d2 / (2 * pl["domo_sigma"] ** 2))
        else:
            # el parpado descansa sobre el ojo: esfera que envuelve cornea y esclera en
            # toda mirada (el punto mas lejano del centro es el apice de la cornea)
            r = P["ojo"]["apex"] + apoyo
            y = smax(y, np.sqrt(np.maximum(r * r - d2, 0.0)), 0.8)
    rg = P.get("rasgos") or {}
    if rg.get("bolsa_mm") or rg.get("pliegue_caido_mm"):
        for s_ in (+1, -1):
            u = x - s_ * xe
            if rg.get("bolsa_mm"):
                y = y + rg["bolsa_mm"] * np.exp(-(u / 11.0) ** 2) * np.exp(-((z - (pl["zl_abierto"] - 4.5)) / 3.6) ** 2)
            if rg.get("pliegue_caido_mm"):  # mas marcado hacia afuera
                y = y + rg["pliegue_caido_mm"] * (1 + 0.6 * np.tanh(s_ * u / 6.0)) * np.exp(-(u / 11.0) ** 2) \
                    * np.exp(-((z - (pl["zu_abierto"] + 2.5)) / 1.6) ** 2)
    return y


def _puntos_ojo(P):
    """Casquete de cornea y esclera delantera en coordenadas del globo (y hacia la camara)."""
    O = P["ojo"]
    c = np.array([0.0, O["apex"] - O["r_cornea"], 0.0])
    t, f = np.meshgrid(np.linspace(0, 0.9, 10), np.linspace(0, 2 * math.pi, 24, endpoint=False))
    cor = c + O["r_cornea"] * np.stack([np.sin(t) * np.cos(f), np.cos(t), np.sin(t) * np.sin(f)], -1).reshape(-1, 3)
    t, f = np.meshgrid(np.linspace(0.4, 1.2, 9), np.linspace(0, 2 * math.pi, 24, endpoint=False))
    esc = O["r_globo"] * np.stack([np.sin(t) * np.cos(f), np.cos(t), np.sin(t) * np.sin(f)], -1).reshape(-1, 3)
    return np.concatenate([cor, esc])


def holgura_piel(P, rango_h=30.0, rango_v=20.0):
    """Minima distancia (mm, en y) de la piel por delante del globo/cornea en todo el
    rango de mirada. Negativa = el ojo atraviesa la piel y se ve a traves del parpado
    cerrado (la "media luna" de la tanda 1)."""
    pts = _puntos_ojo(P)
    xe = P["ipd_mm"] / 2
    peor = 1e9
    for lado, s in (("od", 1), ("oi", -1)):
        h0, v0 = P["mirada_base_deg"][lado]
        for h in np.linspace(-rango_h, rango_h, 7):
            for v in np.linspace(-rango_v, rango_v, 5):
                a, b = math.radians(v + v0), math.radians(-(h + h0))  # YXZ sin torsion: Rz @ Rx
                rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
                rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
                q = pts @ (rz @ rx).T
                peor = min(peor, float((altura_cara(q[:, 0] + s * xe, q[:, 2], P) - q[:, 1]).min()))
    return peor


def asegurar_holgura(P, minimo=0.6):
    """Sube el domo del parpado hasta que la piel cubra el ojo con `minimo` mm en
    toda mirada (en lo real el parpado cerrado descansa sobre la cornea)."""
    pl = P["parpados"]
    if pl.get("apoyo_mm") is not None:
        return P  # la esfera de apoyo ya deja apoyo_mm en toda mirada
    for _ in range(40):
        if holgura_piel(P) >= minimo:
            break
        pl["domo_mm"] = round(pl["domo_mm"] + 0.2, 3)
    return P


def malla_cara(P, dy=0.0, nombre="cara"):
    c = P["piel"]["celda_mm"]
    xs = np.arange(-78, 78 + c, c)
    zs = np.arange(-56, 48 + c, c)
    X, Z = np.meshgrid(xs, zs)
    Y = altura_cara(X, Z, P) + dy
    ny, nx = X.shape
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]
    caras = np.stack([i, i + 1, i + 1 + nx, i + nx], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(nombre)
    me.from_pydata(verts.tolist(), [], caras.tolist())
    me.update()
    ob = bpy.data.objects.new(nombre, me)
    bpy.context.scene.collection.objects.link(ob)
    bm = bmesh.new(); bm.from_mesh(me)
    for f in bm.faces:
        f.normal_update()
        if f.normal.y < 0:
            f.normal_flip()
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return ob


def malla_borde(P):
    """Tira negra de la mascara (borde inferior con muesca para la nariz)."""
    m = P["mascara_borde"]
    xs = np.linspace(-90, 90, 181)
    ze = m["z0"] - 0.010 * xs ** 2 * 0.0 + 0.004 * xs ** 2 - 22.0 * np.exp(-(xs / 16.0) ** 2) * 0 \
        - 0.0
    ze = m["z0"] + 0.0040 * xs ** 2 - 4.5 * np.exp(-(xs / 12.0) ** 2)
    verts, caras = [], []
    for k, x in enumerate(xs):
        verts.append((x, m["y"], ze[k]))
        verts.append((x, m["y"] + 0.0, ze[k] - 60.0))
    for k in range(len(xs) - 1):
        caras.append([2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2])
    me = bpy.data.meshes.new("borde")
    me.from_pydata(verts, [], caras)
    me.update()
    ob = bpy.data.objects.new("borde", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ------------------------------------------------------------- materiales
class N:
    """Ayudante para armar nodos."""

    def __init__(self, mat):
        mat.use_nodes = True
        self.t = mat.node_tree
        self.t.nodes.clear()

    def n(self, tipo, **kw):
        nodo = self.t.nodes.new(tipo)
        for k, v in kw.items():
            setattr(nodo, k, v)
        return nodo

    def link(self, a, b):
        self.t.links.new(a, b)

    def val(self, v, nombre=None):
        nodo = self.n("ShaderNodeValue")
        nodo.outputs[0].default_value = v
        if nombre:
            nodo.name = nombre
            nodo.label = nombre
        return nodo.outputs[0]

    def m(self, op, a, b=None, clamp=False):
        nodo = self.n("ShaderNodeMath", operation=op)
        nodo.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                nodo.inputs[i].default_value = x
            else:
                self.link(x, nodo.inputs[i])
        return nodo.outputs[0]


def mat_nueva(nombre):
    return bpy.data.materials.new(nombre)


def mat_negro(nombre):
    m = mat_nueva(nombre)
    k = N(m)
    e = k.n("ShaderNodeEmission")
    e.inputs[0].default_value = (0, 0, 0, 1)
    o = k.n("ShaderNodeOutputMaterial")
    k.link(e.outputs[0], o.inputs[0])
    return m


def mat_transparente(nombre):
    m = mat_nueva(nombre)
    k = N(m)
    e = k.n("ShaderNodeBsdfTransparent")
    o = k.n("ShaderNodeOutputMaterial")
    k.link(e.outputs[0], o.inputs[0])
    return m


def mat_blanco_emisivo(nombre):
    m = mat_nueva(nombre)
    k = N(m)
    e = k.n("ShaderNodeEmission")
    e.inputs[0].default_value = (1, 1, 1, 1)
    o = k.n("ShaderNodeOutputMaterial")
    k.link(e.outputs[0], o.inputs[0])
    return m


def mat_piel(nombre, P, modo):
    """modo: 'normal' (difusa) o 'mascara' (negra). Ambas con abertura palpebral
    como transparencia procedural (valores zu/zl por ojo, se animan por cuadro)."""
    m = mat_nueva(nombre)
    k = N(m)
    pos = k.n("ShaderNodeNewGeometry").outputs["Position"]
    sep = k.n("ShaderNodeSeparateXYZ")
    k.link(pos, sep.inputs[0])
    X, Z = sep.outputs[0], sep.outputs[2]
    pl = P["parpados"]
    xe = P["ipd_mm"] / 2
    dentro = None
    oscuro = None
    ceja = None
    bpest = None
    rg = P.get("rasgos") or {}
    for lado, s in (("od", +1), ("oi", -1)):
        u = k.m("SUBTRACT", X, s * xe)
        u2 = k.m("MULTIPLY", u, u)
        q = k.m("SUBTRACT", 1.0, k.m("DIVIDE", u2, pl["semiancho"] ** 2))
        p = k.m("POWER", k.m("MAXIMUM", q, 0.0), pl["exponente"])
        zu = k.val(0.0, f"zu_{lado}")
        zl = k.val(0.0, f"zl_{lado}")
        zc = pl["z_esquina"]
        eu = k.m("ADD", zc, k.m("MULTIPLY", k.m("SUBTRACT", zu, zc), p))
        el = k.m("ADD", zc, k.m("MULTIPLY", k.m("SUBTRACT", zl, zc), p))
        if pl.get("caida_lateral"):  # el parpado superior tapa mas hacia el lado externo
            tl = k.m("DIVIDE", k.m("MAXIMUM", k.m("MULTIPLY", u, float(s)), 0.0), pl["semiancho"])
            eu = k.m("ADD", el, k.m("MULTIPLY", k.m("SUBTRACT", eu, el),
                                    k.m("SUBTRACT", 1.0, k.m("MULTIPLY", tl, pl["caida_lateral"]))))
        def banda(c, ancho):
            t = k.m("DIVIDE", k.m("SUBTRACT", Z, c), ancho)
            return k.m("POWER", 2.718, k.m("MULTIPLY", k.m("MULTIPLY", t, t), -1.0))
        rim = k.m("MAXIMUM", banda(eu, 0.55), banda(el, 0.55))
        plie = banda(k.m("ADD", eu, k.m("MULTIPLY", p, 3.2)), 0.8)   # pliegue del parpado superior
        marcas = k.m("ADD", k.m("MULTIPLY", rim, 0.55), k.m("MULTIPLY", plie, 0.30))
        if rg.get("surco"):  # surco bajo la bolsa del parpado inferior
            marcas = k.m("ADD", marcas, k.m("MULTIPLY", banda(k.m("SUBTRACT", el, k.m("MULTIPLY", p, 6.0)), 1.3), rg["surco"]))
        d_i = k.m("SUBTRACT", 1.0, k.m("MULTIPLY", marcas, k.m("GREATER_THAN", q, 0.0)))
        if rg.get("banda_pest") or rg.get("mechon"):
            # 1 con los parpados juntos, 0 con mas de 3 mm de abertura en el centro
            cierre = k.m("MINIMUM", k.m("MAXIMUM", k.m("SUBTRACT", 1.0, k.m("DIVIDE", k.m("SUBTRACT", zu, zl), 3.0)), 0.0), 1.0)
            us = k.m("DIVIDE", k.m("MULTIPLY", u, float(s)), pl["semiancho"])  # -1 nasal .. +1 externo
            perfil = k.m("MAXIMUM", k.m("ADD", 1.0, k.m("MULTIPLY", us, rg.get("banda_sesgo", 0.0))), 0.2)
            bp = k.m("MULTIPLY", k.m("MULTIPLY", banda(k.m("SUBTRACT", eu, 0.4 * rg["banda_ancho"]), rg["banda_ancho"]), perfil),
                     rg.get("banda_pest", 0.0))
            du = k.m("SUBTRACT", us, 0.75 * rg.get("mechon_lado", 1.0))
            dzm = k.m("DIVIDE", k.m("SUBTRACT", Z, eu), rg["mechon_mm"])
            dum = k.m("DIVIDE", k.m("MULTIPLY", du, pl["semiancho"]), rg["mechon_mm"] * 1.6)
            mech = k.m("MULTIPLY", k.m("POWER", 2.718, k.m("MULTIPLY", k.m("ADD", k.m("MULTIPLY", dzm, dzm), k.m("MULTIPLY", dum, dum)), -1.0)),
                       rg.get("mechon", 0.0))
            b_i = k.m("MULTIPLY", k.m("MULTIPLY", k.m("MINIMUM", k.m("ADD", bp, mech), 1.0), cierre), k.m("GREATER_THAN", q, 0.0))
            bpest = b_i if bpest is None else k.m("MAXIMUM", bpest, b_i)
        if rg.get("ceja"):  # arco sobre el ojo, mas bajo hacia los extremos
            zcj = k.m("SUBTRACT", rg["ceja_z"], k.m("MULTIPLY", u2, 0.012))
            lim = k.m("MAXIMUM", k.m("SUBTRACT", 1.0, k.m("DIVIDE", u2, (pl["semiancho"] * 1.7) ** 2)), 0.0)
            cj = k.m("MULTIPLY", banda(zcj, rg["ceja_ancho"]), k.m("POWER", lim, 0.5))
            ceja = cj if ceja is None else k.m("MAXIMUM", ceja, cj)
        oscuro = d_i if oscuro is None else k.m("MINIMUM", oscuro, d_i)
        ins = k.m("MULTIPLY", k.m("LESS_THAN", Z, eu), k.m("GREATER_THAN", Z, el))
        ins = k.m("MULTIPLY", ins, k.m("GREATER_THAN", q, 0.0))
        dentro = ins if dentro is None else k.m("MAXIMUM", dentro, ins)
    tr = k.n("ShaderNodeBsdfTransparent")
    if modo == "normal":
        # variacion fina de albedo (poros / pecas) y bump
        tc = k.n("ShaderNodeTexCoord")
        ru = k.n("ShaderNodeTexNoise")
        ru.inputs["Scale"].default_value = 0.25
        ru.inputs["Detail"].default_value = 4
        k.link(tc.outputs["Object"], ru.inputs["Vector"])
        fino = k.n("ShaderNodeTexNoise")
        fino.inputs["Scale"].default_value = 3.0
        fino.inputs["Detail"].default_value = 6
        k.link(tc.outputs["Object"], fino.inputs["Vector"])
        mix_c = k.n("ShaderNodeMix")
        mix_c.data_type = "RGBA"
        mix_c.inputs[0].default_value = 0.0
        a = P["piel"]["albedo"]
        fac = k.m("ADD", 0.96, k.m("MULTIPLY", ru.outputs["Fac"], 0.08))
        fac = k.m("MULTIPLY", fac, k.m("ADD", 0.95, k.m("MULTIPLY", fino.outputs["Fac"], 0.1)))
        col = k.m("MULTIPLY", k.m("MULTIPLY", fac, a), oscuro)
        if bpest is not None:  # pestanas juntas: grumos verticales
            mpb = k.n("ShaderNodeMapping")
            mpb.inputs["Scale"].default_value = (3.0, 1.0, 0.5)
            k.link(tc.outputs["Object"], mpb.inputs["Vector"])
            grumo = k.n("ShaderNodeTexNoise")
            grumo.inputs["Scale"].default_value = 1.2
            grumo.inputs["Detail"].default_value = 4
            k.link(mpb.outputs[0], grumo.inputs["Vector"])
            col = k.m("MULTIPLY", col, k.m("SUBTRACT", 1.0, k.m("MULTIPLY", bpest, k.m("ADD", 0.55, k.m("MULTIPLY", grumo.outputs["Fac"], 0.45)))))
        if ceja is not None:  # pelos: ruido estirado a lo largo de la ceja
            mp = k.n("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (0.35, 1.0, 4.0)
            k.link(tc.outputs["Object"], mp.inputs["Vector"])
            pelo = k.n("ShaderNodeTexNoise")
            pelo.inputs["Scale"].default_value = 1.6
            pelo.inputs["Detail"].default_value = 5
            k.link(mp.outputs[0], pelo.inputs["Vector"])
            dens = k.m("MINIMUM", k.m("MAXIMUM", k.m("MULTIPLY", k.m("SUBTRACT", pelo.outputs["Fac"], 0.30), 3.0), 0.0), 1.0)
            col = k.m("MULTIPLY", col, k.m("SUBTRACT", 1.0, k.m("MULTIPLY", k.m("MULTIPLY", ceja, dens), rg["ceja"])))
        comb = k.n("ShaderNodeCombineColor")
        for i in range(3):
            k.link(col, comb.inputs[i])
        bump = k.n("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.08
        bump.inputs["Distance"].default_value = 0.3
        k.link(fino.outputs["Fac"], bump.inputs["Height"])
        bs = k.n("ShaderNodeBsdfPrincipled")
        k.link(comb.outputs[0], bs.inputs["Base Color"])
        bs.inputs["Roughness"].default_value = 0.55
        bs.inputs["Specular IOR Level"].default_value = 0.25
        k.link(bump.outputs[0], bs.inputs["Normal"])
        base = bs.outputs[0]
    else:
        e = k.n("ShaderNodeEmission")
        e.inputs[0].default_value = (0, 0, 0, 1)
        base = e.outputs[0]
    mx = k.n("ShaderNodeMixShader")
    k.link(dentro, mx.inputs[0])
    k.link(base, mx.inputs[1])
    k.link(tr.outputs[0], mx.inputs[2])
    o = k.n("ShaderNodeOutputMaterial")
    k.link(mx.outputs[0], o.inputs[0])
    return m


def mat_esclera(P):
    m = mat_nueva("esclera")
    k = N(m)
    bs = k.n("ShaderNodeBsdfPrincipled")
    bs.inputs["Base Color"].default_value = (P["ojo"]["color_esclera"],) * 3 + (1,)
    bs.inputs["Roughness"].default_value = 0.4
    o = k.n("ShaderNodeOutputMaterial")
    k.link(bs.outputs[0], o.inputs[0])
    return m


def mat_cornea(P):
    m = mat_nueva("cornea")
    k = N(m)
    gl = k.n("ShaderNodeBsdfGlass")
    gl.inputs["IOR"].default_value = P["ojo"]["ior"]
    gl.inputs["Roughness"].default_value = 0.0
    tr = k.n("ShaderNodeBsdfTransparent")
    lp = k.n("ShaderNodeLightPath")
    mx = k.n("ShaderNodeMixShader")
    k.link(lp.outputs["Is Shadow Ray"], mx.inputs[0])  # sombra: la luz atraviesa
    k.link(gl.outputs[0], mx.inputs[1])
    k.link(tr.outputs[0], mx.inputs[2])
    o = k.n("ShaderNodeOutputMaterial")
    k.link(mx.outputs[0], o.inputs[0])
    return m


def mat_iris(nombre, P, modo, lado="od"):
    """Iris con pupila: radio de pupila (mm) en el nodo Value 'pup_r'.
    modo 'normal' (textura) o 'mascara' (pupila emisiva blanca, resto negro)."""
    m = mat_nueva(nombre)
    k = N(m)
    tc = k.n("ShaderNodeTexCoord")
    sep = k.n("ShaderNodeSeparateXYZ")
    k.link(tc.outputs["Object"], sep.inputs[0])
    x, z = sep.outputs[0], sep.outputs[2]
    r = k.m("SQRT", k.m("ADD", k.m("MULTIPLY", x, x), k.m("MULTIPLY", z, z)))
    pr = k.val(2.0, "pup_r")
    en_pupila = k.m("LESS_THAN", r, pr)
    o = k.n("ShaderNodeOutputMaterial")
    if modo == "mascara":
        e = k.n("ShaderNodeEmission")
        k.link(en_pupila, e.inputs[1])  # fuerza 0/1 con color blanco
        e.inputs[0].default_value = (1, 1, 1, 1)
        k.link(e.outputs[0], o.inputs[0])
        return m
    rn = k.m("MAXIMUM", r, 0.3)
    vec = k.n("ShaderNodeCombineXYZ")
    kk = 9.0
    k.link(k.m("MULTIPLY", k.m("DIVIDE", x, rn), kk), vec.inputs[0])
    k.link(k.m("MULTIPLY", k.m("DIVIDE", z, rn), kk), vec.inputs[1])
    k.link(k.m("MULTIPLY", r, 0.9), vec.inputs[2])
    ru = k.n("ShaderNodeTexNoise")
    ru.inputs["Scale"].default_value = 1.0
    ru.inputs["Detail"].default_value = 5
    ru.inputs["Roughness"].default_value = 0.6
    k.link(vec.outputs[0], ru.inputs["Vector"])
    ramp = k.n("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.25, 0.25, 0.25, 1)
    cr.elements[1].position = 1.0
    cr.elements[1].color = (0.30, 0.30, 0.30, 1)
    e1 = cr.elements.new(0.30); e1.color = (0.80, 0.80, 0.80, 1)   # collarete
    e2 = cr.elements.new(0.70); e2.color = (0.55, 0.55, 0.55, 1)
    e3 = cr.elements.new(0.94); e3.color = (0.22, 0.22, 0.22, 1)   # anillo limbal
    k.link(k.m("DIVIDE", r, P["ojo"]["iris_r"]), ramp.inputs[0])
    tex = k.m("ADD", 0.45, k.m("MULTIPLY", ru.outputs["Fac"], 1.1 * P["ojo"].get("contraste_iris_" + lado, P["ojo"].get("contraste_iris", 1.0))))
    g = k.m("MULTIPLY", k.m("MULTIPLY", tex, P["ojo"].get("color_iris_" + lado, P["ojo"]["color_iris"]) / 0.5), 1.0)
    comb = k.n("ShaderNodeCombineColor")
    sepc = k.n("ShaderNodeSeparateColor")
    k.link(ramp.outputs[0], sepc.inputs[0])
    gg = k.m("MULTIPLY", g, sepc.outputs[0])
    for i in range(3):
        k.link(gg, comb.inputs[i])
    di = k.n("ShaderNodeBsdfDiffuse")
    k.link(comb.outputs[0], di.inputs[0])
    neg = k.n("ShaderNodeBsdfDiffuse")
    neg.inputs[0].default_value = (0.0, 0.0, 0.0, 1)
    mx = k.n("ShaderNodeMixShader")
    k.link(en_pupila, mx.inputs[0])
    k.link(di.outputs[0], mx.inputs[1])
    k.link(neg.outputs[0], mx.inputs[2])
    k.link(mx.outputs[0], o.inputs[0])
    return m


def mat_led(nombre, P, modo):
    m = mat_nueva(nombre)
    k = N(m)
    e = k.n("ShaderNodeEmission")
    e.inputs[0].default_value = (1, 1, 1, 1) if modo == "normal" else (0, 0, 0, 1)
    e.inputs[1].default_value = P["leds"]["potencia"] if modo == "normal" else 0.0
    o = k.n("ShaderNodeOutputMaterial")
    k.link(e.outputs[0], o.inputs[0])
    return m


def mat_borde(P, modo):
    m = mat_nueva("borde_" + modo)
    k = N(m)
    if modo == "normal":
        bs = k.n("ShaderNodeBsdfDiffuse")
        bs.inputs[0].default_value = (0.008, 0.008, 0.008, 1)
        base = bs.outputs[0]
    else:
        e = k.n("ShaderNodeEmission"); e.inputs[0].default_value = (0, 0, 0, 1)
        base = e.outputs[0]
    o = k.n("ShaderNodeOutputMaterial")
    k.link(base, o.inputs[0])
    return m


# ---------------------------------------------------------------- escena
def construir(P):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    if P["render"].get("dispositivo") == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        ok = False
        # SINT_GPU_TIPO=CUDA: en Modal el driver no trae el denoiser OptiX
        for tipo in ([os.environ["SINT_GPU_TIPO"]] if os.environ.get("SINT_GPU_TIPO") else ("OPTIX", "CUDA")):
            try:
                prefs.compute_device_type = tipo
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == tipo]
                for d in prefs.devices:
                    d.use = d.type == tipo
                if gpus:
                    cy.device = "GPU"
                    H_tipo = tipo
                    print("SINT_GPU", tipo, [d.name for d in gpus], flush=True)
                    ok = True
                    break
            except Exception as ex:
                print("SINT_GPU fallo", tipo, ex, flush=True)
        if not ok:
            print("SINT_GPU sin dispositivo: se usa CPU", flush=True)
        else:
            cy.denoiser = "OPTIX" if H_tipo == "OPTIX" else "OPENIMAGEDENOISE"
    sc.render.threads_mode = "AUTO"
    sc.render.resolution_x, sc.render.resolution_y = P["res"]
    sc.render.resolution_percentage = 100
    sc.render.fps = P["fps"]
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.display_settings.display_device = "sRGB"
    cy.use_denoising = False
    cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.denoising_prefilter = "FAST"
    cy.max_bounces = 4
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 3
    cy.transmission_bounces = 4
    cy.transparent_max_bounces = 8
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 5.0
    sc.render.use_motion_blur = True
    sc.render.use_persistent_data = bool(P["render"].get("persistente", True))
    sc.render.motion_blur_shutter = P["camara"]["obturador_s"] * P["fps"]
    sc.render.motion_blur_position = "CENTER"
    sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.004

    H = {"mats": {}, "objs": {}, "P": P}
    O = P["ojo"]
    # --- cara
    cara = malla_cara(P)
    mats = {"normal": mat_piel("piel", P, "normal"), "mask_vis": mat_piel("piel_m", P, "mascara"),
            "mask_full": mat_transparente("piel_t")}
    H["objs"]["cara"] = (cara, mats)
    # forro detras de la hendidura (comisuras / hueco de la orbita)
    forro = malla_cara(P, dy=-7.0, nombre="forro")
    mf = mat_nueva("forro")
    kf = N(mf)
    d_ = kf.n("ShaderNodeBsdfDiffuse"); d_.inputs[0].default_value = (0.25, 0.25, 0.25, 1)
    o_ = kf.n("ShaderNodeOutputMaterial"); kf.link(d_.outputs[0], o_.inputs[0])
    H["objs"]["forro"] = (forro, {"normal": mf, "mask_vis": mat_negro("forro_m"), "mask_full": mat_negro("forro_f")})
    # --- ojos
    xe = P["ipd_mm"] / 2
    th_esc = math.acos(min(1, (O["apex"] - O["prof_iris"]) / O["r_globo"]))
    th_cor = math.acos((O["apex"] - O["prof_iris"] - (O["apex"] - O["r_cornea"])) / O["r_cornea"])
    y_iris = O["apex"] - O["prof_iris"]
    for lado, s in (("od", +1), ("oi", -1)):
        e = bpy.data.objects.new("ojo_" + lado, None)
        sc.collection.objects.link(e)
        e.location = (s * xe, 0, 0)
        e.rotation_mode = "YXZ"
        H["objs"]["eje_" + lado] = e
        escl = malla_casquete("esclera_" + lado, O["r_globo"], th_esc, math.pi)
        cor = malla_casquete("cornea_" + lado, O["r_cornea"], 0.0, th_cor,
                             centro=(0, O["apex"] - O["r_cornea"], 0))
        iris = malla_disco("iris_" + lado, O["iris_r"] + 0.15, y_iris)
        for ob in (escl, cor, iris):
            ob.parent = e
        m_esc = mat_esclera(P)
        H["objs"]["esclera_" + lado] = (escl, {"normal": m_esc, "mask_vis": mat_negro("n1" + lado),
                                               "mask_full": mat_negro("n2" + lado)})
        mc = mat_cornea(P)
        H["objs"]["cornea_" + lado] = (cor, {"normal": mc, "mask_vis": mc, "mask_full": mc})
        mi = mat_iris("iris_" + lado, P, "normal", lado)
        mv = mat_iris("irism_" + lado, P, "mascara")
        mf = mat_iris("irismf_" + lado, P, "mascara")
        H["objs"]["iris_" + lado] = (iris, {"normal": mi, "mask_vis": mv, "mask_full": mf})
        H["pup_" + lado] = [mi, mv, mf]
    # --- camara + leds + borde
    cam = bpy.data.cameras.new("cam")
    cam.type = "PANO"
    cam.panorama_type = P["camara"]["tipo_lente"]
    cam.sensor_width = 36.0
    cam.fisheye_lens = P["camara"]["focal_px"] * 36.0 / P["res"][0]
    cam.clip_start, cam.clip_end = 1.0, 600.0
    cam.sensor_fit = "HORIZONTAL"
    camo = bpy.data.objects.new("camara", cam)
    sc.collection.objects.link(camo)
    sc.camera = camo
    H["cam"] = camo
    pos = Vector(P["camara"]["pos"])
    d = Vector(P["camara"]["apunta"]) - pos
    camo.rotation_mode = "QUATERNION"
    camo.rotation_quaternion = d.to_track_quat("-Z", "Y")
    if P["camara"].get("giro_deg"):  # mascara ladeada: giro sobre el eje optico
        camo.rotation_quaternion = camo.rotation_quaternion @ Euler((0, 0, math.radians(P["camara"]["giro_deg"]))).to_quaternion()
    camo.location = pos
    cam_q = camo.rotation_quaternion.copy()
    H["cam_base"] = pos.copy()
    for i, lp in enumerate(P["leds"]["pos"]):
        led = malla_casquete(f"led{i}", P["leds"]["radio_mm"], 0, math.pi, nseg=16, nring=8)
        led.parent = camo
        led.visible_camera = False
        led.location = (lp[0], lp[1], lp[2])
        H["objs"][f"led{i}"] = (led, {"normal": mat_led(f"led{i}", P, "normal"),
                                      "mask_vis": mat_led(f"ledm{i}", P, "mask"),
                                      "mask_full": mat_led(f"ledf{i}", P, "mask")})
    for i, lp in enumerate(P["luces"]["pos"]):
        lz = malla_casquete(f"luz{i}", P["luces"]["radio_mm"], 0, math.pi, nseg=16, nring=8)
        lz.parent = camo
        lz.visible_camera = False
        lz.visible_glossy = False
        lz.location = tuple(lp)
        bal = P["luces"].get("balance", [1.0] * len(P["luces"]["pos"]))  # luz desigual entre lados
        pl_ = dict(P); pl_["leds"] = {"potencia": P["luces"]["potencia"] * bal[i]}
        H["objs"][f"luz{i}"] = (lz, {"normal": mat_led(f"luz{i}", pl_, "normal"),
                                     "mask_vis": mat_led(f"luzm{i}", P, "mask"),
                                     "mask_full": mat_led(f"luzf{i}", P, "mask")})
    for lado in ("od", "oi"):
        for parte in ("sup", "inf"):
            me = bpy.data.meshes.new(f"pest_{parte}_{lado}")
            ob = bpy.data.objects.new(f"pest_{parte}_{lado}", me)
            sc.collection.objects.link(ob)
            mn = mat_nueva(f"pest_{parte}_{lado}"); kn = N(mn)
            cp = P["parpados"].get("color_pestanas", 0.02)
            dd = kn.n("ShaderNodeBsdfDiffuse"); dd.inputs[0].default_value = (cp, cp, cp, 1)
            oo = kn.n("ShaderNodeOutputMaterial"); kn.link(dd.outputs[0], oo.inputs[0])
            H["objs"][f"pest_{parte}_{lado}"] = (ob, {"normal": mn, "mask_vis": mat_negro(f"pm_{parte}_{lado}"),
                                                      "mask_full": mat_transparente(f"pt_{parte}_{lado}")})
    if P["mascara_borde"]["activo"]:
        b = malla_borde(P)
        H["objs"]["borde"] = (b, {"normal": mat_borde(P, "normal"), "mask_vis": mat_borde(P, "mask"),
                                  "mask_full": mat_borde(P, "mask")})
        H["borde_off"] = True
    # ancla de materiales
    for nombre, v in H["objs"].items():
        if isinstance(v, tuple):
            ob, mats = v
            ob.data.materials.append(mats["normal"])
    return H


def modo_materiales(H, modo):
    for nombre, v in H["objs"].items():
        if isinstance(v, tuple):
            ob, mats = v
            ob.data.materials[0] = mats[modo]
    cy = bpy.context.scene.cycles
    P = H["P"]
    if modo == "normal":
        cy.samples = P["render"]["muestras"]
        cy.use_denoising = P["render"]["denoise"]
        bpy.context.scene.view_settings.exposure = P["render"].get("exposicion", 0.0)
        bpy.context.scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.004
    else:
        cy.samples = P["render"]["muestras_mascara"]
        cy.use_denoising = False
        bpy.context.scene.view_settings.exposure = 0.0  # mascaras: blanco = 1, umbral 0,5
        bpy.context.scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    bpy.context.scene.render.use_motion_blur = (modo == "normal") and bool(P["render"].get("motion_blur", True))


def _set_valor(mat, nombre, v):
    mat.node_tree.nodes[nombre].outputs[0].default_value = v


def aplicar_estado(H, est, keyframe=False):
    """Pone ojos, pupila y parpados segun el estado de un cuadro."""
    P = H["P"]
    pl = P["parpados"]
    f = est["f"]
    for lado in ("od", "oi"):
        o = est[lado]
        e = H["objs"]["eje_" + lado]
        h0, v0 = P["mirada_base_deg"][lado]
        vt = o["v"] + v0
        e.rotation_euler = (math.radians(vt), math.radians(o["tor"]), math.radians(-(o["h"] + h0)))
        if keyframe:
            e.keyframe_insert("rotation_euler", frame=f)
        for m in H["pup_" + lado]:
            _set_valor(m, "pup_r", o["diam_mm"] / 2.0)
        a = o["apertura"]
        zc = pl["z_cerrado"]
        dz = pl["sigue_v"] * P["ojo"]["r_globo"] * math.sin(math.radians(vt))
        zu = zc + a * (pl["zu_abierto"] - zc) + dz
        zl = zc + a * (pl["zl_abierto"] - zc) + dz
        for m in H["objs"]["cara"][1].values():
            if m.node_tree and f"zu_{lado}" in m.node_tree.nodes:
                _set_valor(m, f"zu_{lado}", zu)
                _set_valor(m, f"zl_{lado}", zl)
        _pestanas(H, lado, a, zu, zl)
    cam = H["cam"]
    cam.location = H["cam_base"] + Vector(est["desliz_mm"])
    if keyframe:
        cam.keyframe_insert("location", frame=f)


def _borde(P, lado, x, zu, zl):
    pl = P["parpados"]
    q = max(1 - (x / pl["semiancho"]) ** 2, 0.0)
    p = q ** pl["exponente"]
    zc = pl["z_esquina"]
    eu, el = zc + (zu - zc) * p, zc + (zl - zc) * p
    if pl.get("caida_lateral"):
        s = 1 if lado == "od" else -1
        eu = el + (eu - el) * (1 - pl["caida_lateral"] * max(s * x, 0.0) / pl["semiancho"])
    return eu, el


def _tira(verts, caras, B, d0, largo, phi0, curl, ancho, nseg=3):
    """Pestana: tira curva de nseg segmentos, afinada hacia la punta."""
    pts = []
    pos = np.array(B, float)
    phi = math.radians(phi0)
    pts.append(pos.copy())
    for k_ in range(nseg):
        d = np.array([d0, math.cos(phi), math.sin(phi)])
        d /= np.linalg.norm(d)
        pos = pos + d * (largo / nseg)
        phi += math.radians(curl)
        pts.append(pos.copy())
    base = len(verts)
    for k_, p_ in enumerate(pts):
        w = ancho * (1 - k_ / (len(pts) - 0.3)) * 0.5
        verts.append((p_[0] - w, p_[1], p_[2]))
        verts.append((p_[0] + w, p_[1], p_[2]))
    for k_ in range(len(pts) - 1):
        a = base + 2 * k_
        caras.append([a, a + 1, a + 3, a + 2])


def _pestanas(H, lado, a, zu, zl):
    P = H["P"]
    pl = P["parpados"]
    xe = P["ipd_mm"] / 2 * (1 if lado == "od" else -1)
    for parte in ("sup", "inf"):
        n = pl["n_pest_" + parte]
        verts, caras = [], []
        xs = np.linspace(-0.9, 0.9, n) * pl["semiancho"]
        for u in xs:
            eu, el = _borde(P, lado, u, zu, zl)
            if parte == "sup":
                z = eu
                # angulo sobre el eje hacia delante: 30 grados con el ojo abierto (antes 55:
                # salian hacia arriba; en lo real salen hacia delante, a 45 o menos)
                phi = -35.0 + 65.0 * a
                largo = pl["pestanas_sup_mm"] * (0.6 + 0.4 * math.cos(u / pl["semiancho"] * 1.4))
                curl, ancho = 7.0 * a - 6.0 * (1 - a), 0.30
            else:
                z = el
                phi = -40.0 - 10.0 * a
                largo = pl["pestanas_inf_mm"] * (0.6 + 0.4 * math.cos(u / pl["semiancho"] * 1.4))
                curl, ancho = -6.0, 0.22
            jr = np.random.default_rng(int(abs(u) * 100) + (7 if parte == "sup" else 3))
            largo *= 0.7 + 0.6 * jr.random()
            phi += 25.0 * (jr.random() - 0.5)
            x = xe + u + 0.4 * (jr.random() - 0.5)
            y = float(altura_cara(np.array(x), np.array(z), P)) - 0.2
            abanico = 0.40 * u / pl["semiancho"] + 0.30 * (jr.random() - 0.5)  # se abren y se cruzan
            _tira(verts, caras, (x, y, z), abanico, largo, phi, curl, ancho)
        me = H["objs"][f"pest_{parte}_{lado}"][0].data
        me.clear_geometry()
        me.from_pydata(verts, [], caras)
        me.update()
