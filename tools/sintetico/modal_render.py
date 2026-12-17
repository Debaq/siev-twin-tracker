"""Render del sintetico en Modal (GPU), una secuencia (guion + semilla) por contenedor.

    modal run tools/sintetico/modal_render.py --guiones prueba --semillas 1 --frames 1:6      # banco
    modal run tools/sintetico/modal_render.py --guiones mirada_grilla,nistagmo_largo --semillas 1-20

Semilla = persona sintetica (aleatorio.py); "fija" = cara fija de escena.PARAMS.
Salida: <salida>/sint_<guion>_s<semilla>/ con video.mjpeg (sin pgm), verdad.jsonl, verdad_extra.jsonl,
escena.json (defecto externos/datos/sintetico). Lo que ya existe no se rehace.
"""
import io
import os
import subprocess
import tarfile
import time
from pathlib import Path

import modal

AQUI = Path(__file__).resolve().parent
GPU = os.environ.get("SINT_MODAL_GPU", "T4")
BLENDER_URL = "https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz"

imagen = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libxi6", "libxxf86vm1", "libxfixes3", "libxrender1", "libgl1", "libsm6", "libxkbcommon0",
                 "libegl1", "libxext6", "ffmpeg", "xz-utils", "wget")
    .pip_install("numpy", "pillow")
    .run_commands(f"mkdir -p /bl && cd /bl && wget -q {BLENDER_URL} -O b.tar.xz && tar xf b.tar.xz && rm b.tar.xz"
                  " && ln -s /bl/blender-*/blender /usr/local/bin/blender")
    .add_local_dir(str(AQUI), "/src/sintetico", ignore=["__pycache__", "*.md", "modal_render.py"])
)
app = modal.App("siev-vng-sintetico", image=imagen)


@app.function(gpu=GPU, timeout=6 * 3600, retries=1)
def render(guion: str, semilla: str, frames: str = "") -> dict:
    src = "/src/sintetico"
    sal = f"/tmp/sint_{guion}_s{semilla}"
    os.makedirs(sal, exist_ok=True)
    env = dict(os.environ, SINT_GPU="1", SINT_GPU_TIPO="CUDA", SINT_MJPEG="1")
    if semilla != "fija":
        env["SINT_SEMILLA"] = semilla
    cmd = ["blender", "-b", "-P", f"{src}/render_blender.py", "--", f"{src}/guiones/{guion}.json", sal]
    if frames:
        cmd += ["--frames", frames]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    lineas = [l for l in p.stdout.splitlines() if l.startswith(("SINT_GPU", "MEDIA", "Error", "Traceback")) or "rror" in l]
    if p.returncode:
        raise RuntimeError(f"{guion} s{semilla}: blender {p.returncode}\n" + "\n".join(lineas[-20:]) + p.stderr[-2000:])
    tr = time.time() - t0
    subprocess.run(["python3", f"{src}/postproceso.py", f"{src}/guiones/{guion}.json", sal], env=env, check=True,
                   capture_output=True)
    n = len(list(Path(sal, "pgm").glob("*.pgm")))
    if Path(sal, "video.mjpeg").read_bytes().count(b"\xff\xd8\xff") != n:
        raise RuntimeError(f"{guion} s{semilla}: video.mjpeg no calza con {n} pgm")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        # sin pgm (500 KB/cuadro): video.mjpeg trae los mismos cuadros (ffmpeg -pix_fmt gray = pgm)
        for f in ("video.mjpeg", "verdad.jsonl", "verdad_extra.jsonl", "escena.json", "exposicion.json"):
            t.add(f"{sal}/{f}", arcname=f)
    return dict(nombre=f"sint_{guion}_s{semilla}", tar=buf.getvalue(), cuadros=n, render_s=round(tr, 1),
                gpu=next((l for l in lineas if l.startswith("SINT_GPU")), "?"))


def _semillas(s: str):
    out = []
    for parte in s.split(","):
        if "-" in parte:
            a, b = parte.split("-")
            out += [str(i) for i in range(int(a), int(b) + 1)]
        elif parte:
            out.append(parte)
    return out


@app.local_entrypoint()
def main(guiones: str, semillas: str = "1", frames: str = "",
         salida: str = str(AQUI.parent.parent / "externos" / "datos" / "sintetico")):
    base = Path(salida).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    trabajos = []
    for g in guiones.split(","):
        for s in _semillas(semillas):
            nombre = f"sint_{g}_s{s}" + (f"_f{frames.replace(':', '_')}" if frames else "")
            if (base / nombre / "verdad.jsonl").exists():
                print("ya existe:", nombre)
                continue
            trabajos.append((g, s, frames, nombre))
    print(len(trabajos), "secuencias")
    t0 = time.time()
    for r in render.starmap([t[:3] for t in trabajos], order_outputs=False, return_exceptions=True):
        if isinstance(r, BaseException):
            print("FALLO:", str(r)[:500])
            continue
        nombre = r["nombre"] + (f"_f{frames.replace(':', '_')}" if frames else "")
        d = base / nombre
        d.mkdir(exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(r["tar"])).extractall(d, filter="data")
        print(f"{nombre}: {r['cuadros']} cuadros, render {r['render_s']} s "
              f"({r['render_s'] / max(r['cuadros'], 1):.2f} s/cuadro) {r['gpu']}", flush=True)
    print(f"total {time.time() - t0:.0f} s")
