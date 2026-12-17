#!/usr/bin/env python
"""Pasa la clave de elegir_cuadros.py a la numeracion de cuadros de SAM 2 y del banco.

    remapear_clave.py <clave.json> <clave_sam2.json>

Los crudo.mkv de la Mark1 traen cuadros con timestamp repetido. elegir_cuadros.py
numero con `-fps_mode passthrough` (todos los cuadros), pero SAM 2 (modal_sam2.py) y el
banco (correr_final_mark1.sh) decodifican con ffmpeg por defecto, que descarta esos
cuadros: en E09 son 4947 contra 4922, y el desfase llega a ~20 cuadros al final.
Aqui se decodifican las dos formas, se empareja cada cuadro por su contenido (md5) y
se reescribe "f" en la numeracion por defecto ("f_passthrough" guarda la original).
Un cuadro elegido que el decodificado por defecto descarta queda con "f": null.
"""
import hashlib, json, subprocess, sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
EST = RAIZ / "fixtures" / "estudiantes"
TAM = 960 * 540


def hashes(mkv, modo):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mkv), *modo, "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    sal = []
    while (b := p.stdout.read(TAM)) and len(b) == TAM:
        sal.append(hashlib.md5(b).digest())
    if p.wait():
        raise SystemExit(f"ffmpeg fallo con {mkv}")
    return sal


def mapa(mkv):
    """{indice passthrough (1..): indice por defecto (1..) o None}. El por defecto es subsecuencia del passthrough."""
    todo, defe = hashes(mkv, ["-fps_mode", "passthrough"]), hashes(mkv, [])
    m, j = {}, 0
    for i, h in enumerate(todo):
        if j < len(defe) and defe[j] == h:
            m[i + 1] = j + 1
            j += 1
        else:
            m[i + 1] = None
    if j != len(defe):
        raise SystemExit(f"{mkv}: el decodificado por defecto no es subsecuencia del passthrough ({j}/{len(defe)})")
    return m, len(todo), len(defe)


def main(ent, sal):
    c = json.load(open(ent))
    por_seq = {}
    for v, q in c["cuadros"].items():
        por_seq.setdefault(q["seq"], []).append(v)
    nuevos, perdidos = {}, 0
    for s, vs in sorted(por_seq.items()):
        m, nt, nd = mapa(EST / s / "crudo.mkv")
        for v in vs:
            f = c["cuadros"][v]["f"]
            nuevos[v] = {"seq": s, "f": m[f], "f_passthrough": f}
            perdidos += m[f] is None
        dif = [m[c["cuadros"][v]["f"]] - c["cuadros"][v]["f"] for v in vs if m[c["cuadros"][v]["f"]]]
        print(f"{s}: {nt} cuadros passthrough, {nd} por defecto; desfase de los elegidos {min(dif)}..{max(dif)}")
    c["cuadros"] = dict(sorted(nuevos.items()))
    c["numeracion"] = "ffmpeg por defecto (como SAM 2 y el banco); f_passthrough = la de elegir_cuadros.py"
    Path(sal).write_text(json.dumps(c, indent=1))
    print(f"{len(nuevos)} cuadros -> {sal}; {perdidos} descartados por el decodificado por defecto (f null)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
