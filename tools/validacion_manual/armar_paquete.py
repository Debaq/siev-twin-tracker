#!/usr/bin/env python
"""Arma el paquete de etiquetado para colaboradores.

    armar_paquete.py <carpeta_validacion> <carpeta_paquete>

<carpeta_validacion> es la salida de elegir_cuadros.py (imagenes/ y privado/clave.json).
Deja en <carpeta_paquete>:
  siev_pupilas.tix    proyecto Annotix (formato TIX) con las imagenes, tipo poligono, clase "pupila", sin anotaciones
  INSTRUCCIONES.pdf   instrucciones ilustradas (de instrucciones.html + ejemplos.py)
La clave no entra al paquete.
"""
import json, subprocess, sys, zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def main(val, paq):
    val, paq = Path(val), Path(paq)
    paq.mkdir(parents=True, exist_ok=True)
    ims = sorted((val / "imagenes").glob("*.png"))
    tix = {"version": "1.0",
           "project": {"name": "SIEV pupilas", "type": "polygon", "classes": [{"id": 0, "name": "pupila", "color": "#22C55E"}]},
           "images": [{"name": p.name, "annotations": [], "width": 960, "height": 540} for p in ims]}
    with zipfile.ZipFile(paq / "siev_pupilas.tix", "w", zipfile.ZIP_STORED) as z:
        z.writestr("annotations.json", json.dumps(tix))
        for p in ims:
            z.write(p, f"images/{p.name}")
    ej = paq / "_ejemplos"
    subprocess.run([sys.executable, str(AQUI / "ejemplos.py"), str(ej)], check=True)
    html = (AQUI / "instrucciones.html").read_text().replace("{{EJ}}", ej.resolve().as_uri()).replace("{{N}}", str(len(ims)))
    (paq / "_instrucciones.html").write_text(html)
    subprocess.run(["weasyprint", str(paq / "_instrucciones.html"), str(paq / "INSTRUCCIONES.pdf")], check=True)
    (paq / "_instrucciones.html").unlink()
    for p in ej.iterdir():
        p.unlink()
    ej.rmdir()
    print(f"{len(ims)} imagenes -> {paq / 'siev_pupilas.tix'}; {paq / 'INSTRUCCIONES.pdf'}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
