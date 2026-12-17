#!/usr/bin/env python
"""Elige cuadros al azar (semilla fija) para etiquetar la pupila a mano, a ciegas.

Sirve para validar la verdad SAM 2: una o dos personas marcan la pupila sin ver
SAM 2 ni el detector, y comparar.py mide humano-SAM 2 y humano-humano.

    elegir_cuadros.py <salida> [--por-persona 20] [--semilla 20261215] [--solo E09,E10] [--prefijo w]

La eleccion NO usa SAM 2 ni el detector: es uniforme sobre los cuadros del video.
Escribe:
  <salida>/imagenes/v_0001.png ...   cuadros completos 960x540, en orden barajado
  <salida>/clave.json                 v_0001 -> (grabacion, cuadro). No darsela a quien etiqueta.
Las imagenes son de grabaciones selladas: <salida> va fuera del repositorio.
OJO: numera con -fps_mode passthrough (todos los cuadros); SAM 2 y el banco usan el
decodificado por defecto, que descarta cuadros con timestamp repetido. Pasar la clave
por remapear_clave.py antes de comparar.
"""
import argparse, json, random, subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
EST = RAIZ / "fixtures" / "estudiantes"


def n_cuadros(mkv):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mkv), "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    nb = 0
    while t := p.stdout.read(1 << 24):
        nb += len(t)
    p.wait()
    return nb // (960 * 540)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("salida")
    a.add_argument("--por-persona", type=int, default=20)
    a.add_argument("--semilla", type=int, default=20261215)
    a.add_argument("--solo", default="", help="codigos separados por coma (por defecto todas las E??)")
    a.add_argument("--prefijo", default="v", help="letra de los nombres; usar otra para un lote posterior (personas agregadas)")
    a = a.parse_args()
    sal = Path(a.salida)
    if RAIZ in sal.resolve().parents:
        raise SystemExit("La salida debe quedar fuera del repositorio (cuadros sellados).")
    (sal / "imagenes").mkdir(parents=True, exist_ok=True)
    solo = {c for c in a.solo.split(",") if c}
    seqs = sorted(d.name for d in EST.iterdir() if d.name[0] == "E" and (d / "crudo.mkv").exists()
                  and (not solo or d.name[:3] in solo))
    elegidos = []
    for s in seqs:
        n = n_cuadros(EST / s / "crudo.mkv")
        rng = random.Random(f"{a.semilla}:{s}")      # por grabacion: agregar personas no cambia las demas
        for f in sorted(rng.sample(range(1, n + 1), a.por_persona)):
            elegidos.append((s, f))
        print(f"{s}: {n} cuadros, {a.por_persona} elegidos")
    orden = list(range(len(elegidos)))
    random.Random(a.semilla).shuffle(orden)
    nombre = {i: f"{a.prefijo}_{k + 1:04d}" for k, i in enumerate(orden)}
    clave = {}
    for s in seqs:
        mios = [(i, f) for i, (q, f) in enumerate(elegidos) if q == s]
        sel = "+".join(f"eq(n\\,{f - 1})" for _, f in mios)
        tmp = sal / "imagenes" / f"_tmp_{s[:3]}_%04d.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(EST / s / "crudo.mkv"), "-vf", f"select='{sel}'",
                        "-fps_mode", "passthrough", "-pix_fmt", "gray", str(tmp)], check=True)
        for k, (i, f) in enumerate(mios):
            (sal / "imagenes" / f"_tmp_{s[:3]}_{k + 1:04d}.png").rename(sal / "imagenes" / f"{nombre[i]}.png")
            clave[nombre[i]] = {"seq": s, "f": f}
    (sal / "clave.json").write_text(json.dumps({"semilla": a.semilla, "por_persona": a.por_persona,
                                                "cuadros": dict(sorted(clave.items()))}, indent=1))
    print(f"{len(clave)} imagenes en {sal / 'imagenes'}; clave en {sal / 'clave.json'}")


if __name__ == "__main__":
    main()
