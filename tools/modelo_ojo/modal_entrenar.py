"""Entrena siev_ojo en Modal (GPU) con entrenar.py sin cambios.

    modal run tools/modelo_ojo/modal_entrenar.py --nombre r06a --epocas 40 --extra "--excluir test_*,sint_[!s]* --val sint_sueltos_s28?,sint_sueltos_s29?,sint_sueltos_s300"   # r06a

Datos: un Volume (`siev-vng-entreno`) con /annotix (npz de convertir_annotix.py) y
/sintetico_ds (npz de convertir_sintetico.py). Se suben una sola vez (--subir) y
se cuentan los npz contra lo local antes de entrenar.
Salida: <destino>/<nombre>/ (pt, onnx, metricas.json, historial.csv) y
<destino>/<nombre>.log, igual que las corridas locales. Mientras corre, el log
está en el volumen: `modal volume get siev-vng-entreno salidas/<nombre>.log -`.
"""
import io
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

AQUI = Path(__file__).resolve().parent
GPU = os.environ.get("SIEV_MODAL_GPU", "T4")
PROY = Path(os.environ.get("SIEV_DATOS", AQUI.parent.parent / "externos" / "datos")).expanduser()  # carpeta con sintetico_ds_t2/ (Zenodo)
LOCAL = {
    "annotix": PROY / "annotix",  # no se publica y r06a no lo usa (--excluir test_*)
    "sintetico_ds": PROY / "sintetico_ds",
    "sintetico_ds_t2": PROY / "sintetico_ds_t2",  # tanda 2 (10-12-2026, cuadros sueltos)
    "sintetico_ds_t3": PROY / "sintetico_ds_t3",  # tanda 3 (semillas 301-500, banda de pestañas)
    "sintetico_ds_t3x": PROY / "sintetico_ds_t3x",  # tanda 3, solo pupilas 10-50 % visibles (tap_*)
}

imagen = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy==2.5.5", "onnx==1.23.2", "onnxruntime==1.32.0",
                 "opencv-python-headless==5.1.0.95")
    .add_local_file(str(AQUI / "entrenar.py"), "/src/entrenar.py")
)
app = modal.App("siev-vng-entreno", image=imagen)
vol = modal.Volume.from_name("siev-vng-entreno", create_if_missing=True)


@app.function(volumes={"/datos": vol})
def contar() -> dict:
    return {k: len(list(Path("/datos", k).glob("*.npz"))) for k in LOCAL}


@app.function(gpu=GPU, cpu=8, memory=16384, timeout=5 * 3600, volumes={"/datos": vol})
def entrenar(nombre: str, epocas: int, extra: str) -> dict:
    # la salida y el log van al volumen (se guardan solos mientras corre): si se corta, queda lo hecho
    out = f"/datos/salidas/{nombre}"
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "-u", "/src/entrenar.py", "--datos", "/datos/annotix", "/datos/sintetico_ds", "/datos/sintetico_ds_t2",
           "/datos/sintetico_ds_t3", "/datos/sintetico_ds_t3x",
           "--out", out, "--nombre", f"siev_ojo_{nombre}", "--epocas", str(epocas), "--workers", "7"]
    cmd += shlex.split(extra)
    t0 = time.time()
    with open(f"{out}.log", "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    vol.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        t.add(out, arcname=nombre)
    return dict(ok=p.returncode == 0, log=open(f"{out}.log").read(), tar=buf.getvalue(), seg=round(time.time() - t0))


@app.local_entrypoint()
def main(nombre: str, epocas: int = 40, extra: str = "", subir: bool = False, subir_solo: str = "",
         destino: str = str(AQUI.parent.parent / "results" / "entreno")):
    esperado = {k: len(list(d.glob("*.npz"))) for k, d in LOCAL.items()}
    if subir:
        solo = [k for k in LOCAL if not subir_solo or k in subir_solo.split(",")]
        with vol.batch_upload(force=True) as b:
            for k, d in LOCAL.items():
                if k in solo:
                    b.put_directory(str(d), f"/{k}")
    remoto = contar.remote()
    print("npz locales", esperado, "| en el volumen", remoto)
    if remoto != esperado:
        raise SystemExit("El volumen no calza con lo local: correr con --subir")
    dest = Path(destino).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / nombre).exists():
        raise SystemExit(f"{dest / nombre} ya existe: elegir otro nombre")
    r = entrenar.remote(nombre, epocas, extra)
    (dest / f"{nombre}.log").write_text(r["log"])
    with tarfile.open(fileobj=io.BytesIO(r["tar"])) as t:
        t.extractall(dest, filter="data")
    print(f"{nombre}: {'ok' if r['ok'] else 'FALLA'} en {r['seg']} s -> {dest / nombre}")
    print("\n".join(r["log"].splitlines()[:6]))
    print("\n".join(l[:200] for l in r["log"].splitlines()[-3:]))
