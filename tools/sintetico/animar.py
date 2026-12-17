"""Guion JSON -> estado por cuadro (sin bpy; se puede probar con python3 normal).

Convenciones (cabeza del paciente): x = derecha del paciente, y = hacia delante
(de la cara hacia la camara), z = arriba.
 h  (grados): + = mirada hacia la derecha del paciente
 v  (grados): + = mirada hacia arriba
 tor(grados): + = polo superior del ojo hacia la derecha del paciente
              (horario visto por el paciente)
"""
import math


def _suave(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def valor(spec, t):
    """Evalua una especificacion en el tiempo local t (s)."""
    if spec is None:
        return 0.0
    if isinstance(spec, (int, float)):
        return float(spec)
    if isinstance(spec, list):  # lista = suma
        return sum(valor(s, t) for s in spec)
    tipo = spec.get("tipo", "const")
    if tipo == "const":
        return float(spec.get("valor", 0.0))
    if tipo == "keys":  # [[t,val],...] lineal; "suave": true -> smoothstep entre claves
        k = spec["k"]
        if t <= k[0][0]:
            return float(k[0][1])
        for (t0, v0), (t1, v1) in zip(k, k[1:]):
            if t <= t1:
                u = (t - t0) / max(t1 - t0, 1e-9)
                if spec.get("suave"):
                    u = _suave(u)
                return v0 + (v1 - v0) * u
        return float(k[-1][1])
    if tipo == "nistagmo":
        # diente de sierra: fase lenta lineal (vel_dps, con signo) y fase rapida
        # de vuelta. Centrado: la onda oscila alrededor de "base".
        f = spec["freq_hz"]
        T = 1.0 / f
        q = spec.get("rapida_ms", 30.0) / 1000.0
        vel = spec["vel_dps"]
        ts = spec.get("t0", 0.0)
        if t < ts or t > spec.get("t1", 1e9):
            return float(spec.get("base", 0.0))
        tau = (t - ts) % T
        amp = vel * (T - q)  # excursion de la fase lenta
        if tau < T - q:
            x = vel * tau
        else:
            x = amp * (1 - (tau - (T - q)) / q)
        return spec.get("base", 0.0) + x - amp / 2
    if tipo == "sacada":
        t0 = spec["t"]
        d = spec.get("dur_ms", 40.0) / 1000.0
        a, b = spec.get("desde", 0.0), spec["hasta"]
        return a + (b - a) * _suave((t - t0) / d)
    if tipo == "seno":
        return spec.get("base", 0.0) + spec["amp"] * math.sin(
            2 * math.pi * spec["freq_hz"] * t + spec.get("fase", 0.0))
    raise ValueError(f"tipo desconocido: {tipo}")


def perfil_parpadeo(t, t0, dur):
    """0 = abierto, 1 = cerrado. Cierre 35 % de la duracion, apertura 65 %."""
    if t < t0 or t > t0 + dur:
        return 0.0
    u = (t - t0) / dur
    if u < 0.35:
        return _suave(u / 0.35)
    return 1.0 - _suave((u - 0.35) / 0.65)


def estados_sueltos(guion):
    """Cuadros sueltos, sin relacion entre si: mirada, abertura, pupila y corrimiento
    sorteados por cuadro. Para entrenar (muchas caras, pocos cuadros por cara).

    guion["sueltos"]: n, cerrados (fraccion con los dos ojos cerrados), entrecerrados,
    un_ojo (uno cerrado y el otro abierto), rango_h, rango_v (grados). El sorteo sale
    de la semilla de la cara (SINT_SEMILLA o guion["aleatorio"]["semilla"]), asi
    render y postproceso ven los mismos cuadros."""
    import os
    import numpy as np
    c = guion["sueltos"]
    sem = os.environ.get("SINT_SEMILLA") or (guion.get("aleatorio") or {}).get("semilla") or 0
    rng = np.random.default_rng(777_000 + int(sem))
    fps = guion.get("fps", 120)
    rh, rv = c.get("rango_h", 30.0), c.get("rango_v", 20.0)
    pc, pe, pu = c.get("cerrados", 0.18), c.get("entrecerrados", 0.12), c.get("un_ojo", 0.05)
    out = []
    for f in range(1, int(c.get("n", 30)) + 1):
        u = rng.uniform()
        h, v, verg = rng.uniform(-rh, rh), rng.uniform(-rv, rv), rng.uniform(-2.0, 2.0)
        diam, tor = rng.uniform(2.0, 7.0), rng.uniform(-5.0, 5.0)
        if u < pc:
            fase, ap = "suelto_cerrado", [0.0, 0.0]
        elif u < pc + pe:
            a = rng.uniform(0.15, 0.6)
            fase, ap = "suelto_entrecerrado", [a, a * rng.uniform(0.8, 1.2)]
        elif u < pc + pe + pu:
            fase, ap = "suelto_un_ojo", [0.0, rng.uniform(0.75, 1.0)]
            if rng.uniform() < 0.5:
                ap.reverse()
        else:
            a = rng.uniform(0.75, 1.0)
            fase, ap = "suelto_abierto", [a, min(1.0, a * rng.uniform(0.92, 1.08))]
        ojos = {}
        for i, o in enumerate(("od", "oi")):
            ojos[o] = {"h": float(h + (verg if i else -verg) / 2), "v": float(v + rng.uniform(-0.5, 0.5)),
                       "tor": float(tor), "apertura": float(max(0.0, min(1.0, ap[i]))),
                       "diam_mm": float(diam * rng.uniform(0.95, 1.05))}
        out.append({"f": f, "t": (f - 1) / fps, "fase": fase, "od": ojos["od"], "oi": ojos["oi"],
                    "desliz_mm": [float(x) for x in rng.uniform(-1.5, 1.5, 3)]})
    return out


def estados(guion):
    """Devuelve lista de dicts por cuadro (1..N)."""
    if guion.get("sueltos"):
        return estados_sueltos(guion)
    fps = guion.get("fps", 120)
    out = []
    t_seg0 = 0.0
    f = 0
    for seg in guion["segmentos"]:
        dur = seg["dur"]
        n = int(round(dur * fps))
        for i in range(n):
            f += 1
            tl = i / fps
            t = (f - 1) / fps
            ojos = {}
            for o in ("od", "oi"):
                s = {**seg.get("ojos", {}), **seg.get(o, {})}
                ap = valor(s.get("apertura", 1.0), tl)
                for p in seg.get("parpadeos", []):
                    ap *= 1.0 - perfil_parpadeo(tl, p["t"], p.get("dur_ms", 200) / 1000.0)
                ojos[o] = {
                    "h": valor(s.get("h"), tl), "v": valor(s.get("v"), tl),
                    "tor": valor(s.get("tor"), tl),
                    "apertura": max(0.0, min(1.0, ap)),
                    "diam_mm": valor(s.get("pupila_mm", 4.0), tl),
                }
            d = seg.get("desliz", {})
            out.append({"f": f, "t": t, "fase": seg.get("fase", ""),
                        "od": ojos["od"], "oi": ojos["oi"],
                        "desliz_mm": [valor(d.get(a), tl) for a in ("x", "y", "z")]})
        t_seg0 += dur
    return out
