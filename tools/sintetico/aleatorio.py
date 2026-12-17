"""Cara y camara al azar para el sintetico (aleatorizacion del dominio).

Un modelo entrenado con una sola cara aprende esa cara. Con una semilla se
sortea una persona (iris, pestanas, parpados, piel, forma de cara, distancia
entre ojos, pupila) y un montaje de mascara (camara, LEDs, luces, exposicion,
ruido). Misma semilla = misma persona: separar entrenamiento y prueba por
semilla, como por persona en lo real.

    SINT_SEMILLA=17 tools/sintetico/render.sh guion.json salida
    (o en el guion: "aleatorio": {"semilla": 17}; "escena" del guion manda sobre lo sorteado)

Sin bpy: se puede probar con python3 normal (`python3 aleatorio.py 17`).
Los rangos son aproximados (adulto, mascara VNG) y se ajustan mirando renders
contra cuadros reales; quedan en escena.json de cada secuencia.
"""
import json
import os
import sys

import numpy as np


def _u(rng, a, b):
    return float(rng.uniform(a, b))


def semilla(guion):
    """Semilla de la secuencia: SINT_SEMILLA o guion["aleatorio"]["semilla"]; None = cara fija."""
    s = os.environ.get("SINT_SEMILLA")
    if s:
        return int(s)
    return (guion.get("aleatorio") or {}).get("semilla")


def cara(s):
    """Sobreescrituras de escena.PARAMS para la semilla s."""
    rng = np.random.default_rng(10_000 + int(s))
    # iris: de cafe muy oscuro (bajo contraste, el caso dificil) a claro; los dos
    # ojos casi iguales (heterocromia leve)
    # 10-12-2026: rango mas ancho (antes 0,06-0,45), de casi negro a muy claro
    iris = _u(rng, 0.04, 0.60)
    contraste = _u(rng, 0.3, 1.5)
    ptosis = _u(rng, 0.0, 1.0) ** 2  # pocos con parpado muy caido
    # borde superior: en la Mark1 tapa el borde de arriba del iris (r ~6 mm); con 5,5
    # el iris salia entero con esclera encima (tanda 1)
    zu = 4.8 - 2.4 * ptosis
    p = {
        "ipd_mm": _u(rng, 57.0, 71.0),
        "camara": {
            "pos": [4.0 + _u(rng, -4, 4), 62.0 + _u(rng, -8, 8), -22.0 + _u(rng, -5, 5)],
            "apunta": [4.0 + _u(rng, -3, 3), 10.0, -10.2 + _u(rng, -3, 3)],
            "focal_px": 720.0 * _u(rng, 0.92, 1.08),
        },
        "leds": {
            "pos": [[-24.0 + _u(rng, -4, 4), _u(rng, -3, 3), -22.0 + _u(rng, -4, 4)],
                    [24.0 + _u(rng, -4, 4), _u(rng, -3, 3), -22.0 + _u(rng, -4, 4)]],
            "potencia": 100.0 * _u(rng, 0.8, 4.0),  # reflejos reales: puntos saturados
        },
        "luces": {"potencia": 11.0 * _u(rng, 0.6, 1.6)},
        "mirada_base_deg": {"od": [-12.0 + _u(rng, -4, 4), -6.0 + _u(rng, -4, 4)],
                            "oi": [12.0 + _u(rng, -4, 4), -6.0 + _u(rng, -4, 4)]},
        "ojo": {
            "iris_r": _u(rng, 5.6, 6.5),
            "color_iris_od": iris + _u(rng, -0.02, 0.02), "color_iris_oi": iris + _u(rng, -0.02, 0.02),
            "contraste_iris_od": contraste, "contraste_iris_oi": contraste * _u(rng, 0.9, 1.1),
            "color_esclera": _u(rng, 0.8, 1.1),  # factor sobre el albedo de la piel (abajo)
        },
        "parpados": {
            "zu_abierto": zu, "zl_abierto": _u(rng, -6.6, -4.8), "z_esquina": _u(rng, -2.0, 0.0),
            "semiancho": _u(rng, 10.5, 13.5), "exponente": _u(rng, 0.5, 1.0),
            "domo_mm": _u(rng, 1.0, 3.5), "domo_sigma": _u(rng, 8.0, 12.0),
            # rimel: pestanas largas, densas y muy oscuras (tramo 05 del video problema)
            # 10-12-2026: de casi sin pestanas a muy pobladas (antes 2,0-6,5 / 0,8-3,0 mm
            # y 14-40 / 6-20 pestanas)
            "pestanas_sup_mm": _u(rng, 1.5, 8.0), "pestanas_inf_mm": _u(rng, 0.5, 3.5),
            "n_pest_sup": int(rng.integers(6, 61)), "n_pest_inf": int(rng.integers(0, 29)),
            "color_pestanas": _u(rng, 0.005, 0.08),
        },
        "piel": {"albedo": _u(rng, 0.35, 0.80), "base_y": _u(rng, 10.5, 13.5)},
        "cara": {"nariz": _u(rng, 0.7, 1.3), "frente": _u(rng, 0.5, 2.5), "curvatura": _u(rng, 0.0012, 0.0022)},
        # cadena de camara (postproceso): tono, ruido y brillo medio del cuadro tras la
        # exposicion automatica (real: Mark1 105-126, mascara de produccion 108-138)
        "post": {"gamma": _u(rng, 1.15, 1.6), "ganancia_ruido": _u(rng, 0.8, 1.9), "media": _u(rng, 90.0, 145.0)},
        # tamano de pupila de la persona: escala el pupila_mm del guion
        "aleatorio": {"semilla": int(s), "pupila_factor": _u(rng, 0.7, 1.6)},
    }
    p["leds"]["radio_mm"] = _u(rng, 2.0, 5.0)  # tamano del reflejo (en lo real, manchas de 6-10 px)
    # esclera en IR: gris parecido a la piel, no blanca (tanda 1: 0,6-0,88 fijo, muy clara)
    p["ojo"]["color_esclera"] = min(0.9, p["ojo"]["color_esclera"] * p["piel"]["albedo"])
    # parpado apoyado sobre el globo (sorteo al final: no cambia el resto de la cara).
    # SINT_APOYO=0 vuelve al domo gaussiano de la tanda 1
    apoyo = _u(rng, 0.2, 0.5)
    if os.environ.get("SINT_APOYO", "1") != "0":
        p["parpados"]["apoyo_mm"] = apoyo
    # luz deteriorada y asimetrica hacia los bordes externos (Mark1 real, 10-12-2026:
    # el centro de la imagen es 2,3-3,1 veces mas brillante que un borde y 1,8-2,3
    # veces que el otro). Dos partes: potencia distinta de cada luz de la cara en el
    # render y caida por lado en el postproceso (factor lineal que queda en el borde;
    # 1 de cada 4 caras con un lado muy apagado). SINT_LUZ_BORDES=0 lo apaga
    bal = _u(rng, -0.45, 0.45)
    caida = [_u(rng, 0.35, 1.0), _u(rng, 0.35, 1.0)]
    if rng.uniform() < 0.25:
        caida[int(rng.integers(0, 2))] = _u(rng, 0.12, 0.35)
    inicio, vert = _u(rng, 0.15, 0.55), _u(rng, -0.25, 0.25)
    if os.environ.get("SINT_LUZ_BORDES", "1") != "0":
        p["luces"]["balance"] = [1.0 + bal, 1.0 - bal]
        p["post"]["caida_bordes"] = {"izq": caida[0], "der": caida[1], "inicio": inicio, "vertical": vert}
    # cejas, bolsas y parpado caido (10-12-2026). "edad" liga bolsas, surco y parpado
    # caido: la mayoria poco, algunos mucho. SINT_RASGOS=0 lo apaga
    edad = _u(rng, 0.0, 1.0)
    rasgos = {"ceja": _u(rng, 0.15, 0.85), "ceja_z": _u(rng, 8.0, 15.0), "ceja_ancho": _u(rng, 1.5, 3.5),
              "bolsa_mm": 1.4 * edad ** 1.5 * _u(rng, 0.5, 1.0), "surco": 0.35 * edad * _u(rng, 0.4, 1.0),
              "pliegue_caido_mm": 2.5 * edad ** 2 * _u(rng, 0.4, 1.0)}
    caida_lat = 0.6 * edad ** 2 * _u(rng, 0.3, 1.0)
    if os.environ.get("SINT_RASGOS", "1") != "0":
        p["rasgos"] = rasgos
        p["parpados"]["caida_lateral"] = caida_lat
    # reflejo del LED redondo como en la Mark1 (10-12-2026): LED mas chico (antes 2-5 mm,
    # con 4,5 o mas el reflejo salia grande y en bloques) y mancha de la optica en el
    # postproceso. SINT_REFLEJO=0 lo apaga
    radio_led, desenfoque = _u(rng, 1.8, 3.2), _u(rng, 0.7, 1.5)
    if os.environ.get("SINT_REFLEJO", "1") != "0":
        p["leds"]["radio_mm"] = radio_led
        p["post"]["desenfoque_px"] = desenfoque
    # tope de pixeles en blanco de la exposicion automatica (postproceso)
    recorte = _u(rng, 0.003, 0.04)
    if os.environ.get("SINT_RECORTE", "1") != "0":
        p["post"]["recorte_max"] = recorte
    # mascara corrida o ladeada (1 de cada 3 caras): la camara entera se desplaza y gira,
    # asi cambian tambien la perspectiva, el ojo de pez y el lugar de los reflejos.
    # SINT_CORRIDA=0 lo apaga
    corrida = rng.uniform() < 1 / 3
    dx, dz, giro = _u(rng, -12.0, 12.0), _u(rng, -6.0, 6.0), _u(rng, -8.0, 8.0)  # alto: con 9 los ojos salian del cuadro
    if corrida and os.environ.get("SINT_CORRIDA", "1") != "0":
        for q in ("pos", "apunta"):
            p["camara"][q][0] += dx
            p["camara"][q][2] += dz
        p["camara"]["giro_deg"] = giro
        p["aleatorio"]["corrida_mm"] = [dx, dz]
    # ojo cerrado como en la Mark1 (10-12-2026): banda oscura de pestanas juntas y mechon
    # en una esquina (la red marcaba ahi con el ojo cerrado). SINT_BANDA=0 lo apaga.
    # Va al final: las semillas de la tanda 2 siguen dando la misma cara
    banda = {"banda_pest": _u(rng, 0.25, 0.7), "banda_ancho": _u(rng, 1.4, 3.6), "banda_sesgo": _u(rng, -0.8, 0.8),
             "mechon": _u(rng, 0.0, 0.8), "mechon_lado": 1.0 if rng.uniform() < 0.5 else -1.0,
             "mechon_mm": _u(rng, 1.5, 3.5)}
    if os.environ.get("SINT_BANDA", "1") != "0":
        p.setdefault("rasgos", {}).update(banda)
    return p


def pupila_factor(P):
    return (P.get("aleatorio") or {}).get("pupila_factor", 1.0)


def escalar_pupila(est, P):
    """Aplica el tamano de pupila de la persona a los estados de animar.estados()."""
    f = pupila_factor(P)
    if f != 1.0:
        for e in est:
            for o in ("od", "oi"):
                e[o]["diam_mm"] = float(np.clip(e[o]["diam_mm"] * f, 1.5, 8.0))
    return est


if __name__ == "__main__":
    print(json.dumps(cara(int(sys.argv[1]) if len(sys.argv) > 1 else 1), indent=1))
