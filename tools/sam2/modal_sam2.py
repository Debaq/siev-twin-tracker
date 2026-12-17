"""Etiquetado SAM 2 en GPU con Modal (https://modal.com).

Sube el crudo.mkv de cada secuencia a un Volume, decodifica en la nube con el
mismo criterio que fixtures/README.md (-pix_fmt gray) y corre etiquetar.py en
una GPU por secuencia, en paralelo. Cada resultado se escribe en local apenas
termina su secuencia.

    modal run tools/sam2/modal_sam2.py::main --seqs mark1_dev2 --desde 300 --hasta 500   # prueba
    modal run tools/sam2/modal_sam2.py::main --seqs mark1_dev2,mark1_dev1,mark1_dev3_dilated

    modal run tools/sam2/modal_sam2.py::main --base estudiantes --seqs E01,...   # grabaciones selladas

Salida: fixtures/<seq>/etiquetas_sam2_modal.jsonl (no pisa etiquetas_sam2.jsonl).
Prompts: tools/sam2/prompts/<seq>.json.
Con --base <carpeta>: videos en fixtures/<carpeta>/<seq>/, prompts en
tools/sam2/prompts/<carpeta>/<seq>.json (de prompts_sellado.py); si no hay PGM
locales, los cuadros esperados se cuentan decodificando el video aqui.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1] if len(AQUI.parents) > 1 else AQUI  # en el contenedor no hay repo
GPU = os.environ.get("SAM2_GPU", "T4")
CK = "sam2.1_hiera_tiny.pt"

imagen = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "curl", "libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "numpy", "opencv-python-headless", "hydra-core", "iopath", "tqdm", "pillow")
    .run_commands(
        "SAM2_BUILD_CUDA=0 pip install --no-deps git+https://github.com/facebookresearch/sam2.git",
        f"mkdir -p /sam2/checkpoints && curl -sL -o /sam2/checkpoints/{CK} "
        f"https://dl.fbaipublicfiles.com/segment_anything_2/092824/{CK}",
    )
    .add_local_file(str(AQUI / "etiquetar.py"), "/sam2/etiquetar.py")
)
vol = modal.Volume.from_name("siev-vng-crudos", create_if_missing=True)
app = modal.App("siev-vng-sam2", image=imagen)


@app.function(gpu=GPU, volumes={"/crudos": vol}, timeout=4 * 3600)
def etiquetar(seq: str, prompts: str, n_esperado: int, extra: list[str]) -> dict:
    import torch

    t0 = time.time()
    d = Path("/tmp") / seq
    (d / "pgm").mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", f"/crudos/{seq}.mkv", "-pix_fmt", "gray",
                    "-f", "image2", str(d / "pgm" / "%06d.pgm")], check=True)
    n = len(list((d / "pgm").glob("*.pgm")))
    if n != n_esperado:
        raise RuntimeError(f"{seq}: {n} cuadros decodificados, esperados {n_esperado}")
    (d / "prompts.json").write_text(prompts)
    td = time.time() - t0
    t1 = time.time()
    # La salida se transmite al log de Modal (`modal app logs`) para ver el avance en vivo.
    p = subprocess.Popen(["python", "/sam2/etiquetar.py", str(d), "--modelo", "tiny", "--tam", "512", *extra],
                         cwd="/sam2", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    cola = []
    for ln in p.stdout:
        if "propagate in video" in ln or "frame loading" in ln:
            continue
        print(f"[{seq}] {ln.rstrip()}", flush=True)
        cola = (cola + [ln])[-40:]
    log = "".join(cola)
    if p.wait():
        raise RuntimeError(f"{seq}: etiquetar.py fallo\n{log}")
    return dict(seq=seq, jsonl=(d / "etiquetas_sam2.jsonl").read_text(), gpu=torch.cuda.get_device_name(0),
                decodificar_s=round(td, 1), etiquetar_s=round(time.time() - t1, 1), log=log)


@app.local_entrypoint()
def main(seqs: str, desde: int = 0, hasta: int = 0, base: str = ""):
    fix = RAIZ / "fixtures" / base if base else RAIZ / "fixtures"
    dpr = AQUI / "prompts" / base if base else AQUI / "prompts"
    lista = [s.strip() for s in seqs.split(",") if s.strip()]
    extra = (["--desde", str(desde)] if desde else []) + (["--hasta", str(hasta)] if hasta else [])
    ya = {e.path.lstrip("/") for e in vol.listdir("/")}
    faltan = [s for s in lista if f"{s}.mkv" not in ya]
    if faltan:
        with vol.batch_upload() as up:
            for s in faltan:
                print("subiendo", s)
                up.put_file(str(fix / s / "crudo.mkv"), f"/{s}.mkv")
    args = []
    for s in lista:
        n = len(list((fix / s / "pgm").glob("*.pgm")))
        if not n:  # sin PGM locales: mismo decodificado que en la nube, solo para contar
            pr = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(fix / s / "crudo.mkv"), "-pix_fmt", "gray",
                                   "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
            nb = 0
            while trozo := pr.stdout.read(1 << 24):
                nb += len(trozo)
            if pr.wait():
                raise RuntimeError(f"{s}: ffmpeg fallo al contar cuadros")
            n = nb // (960 * 540)
        args.append((s, (dpr / f"{s}.json").read_text(), n, extra))
    fallos = []
    for r in etiquetar.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):  # una secuencia que falla no bota a las demas
            fallos.append(str(r).splitlines()[0])
            print("FALLO:", str(r)[-600:])
            continue
        sal = fix / r["seq"] / "etiquetas_sam2_modal.jsonl"
        sal.write_text(r["jsonl"])
        nl = r["jsonl"].count("\n")
        print(f"{r['seq']}: {nl} cuadros en {r['etiquetar_s']} s ({nl / max(r['etiquetar_s'], 1e-9):.1f} cuadros/s, "
              f"{r['gpu']}); decodificar {r['decodificar_s']} s -> {sal}")
        print("  ...", r["log"].strip().splitlines()[-3:])
    if fallos:
        print("Secuencias con fallo:", fallos)


@app.function(gpu=GPU, volumes={"/crudos": vol}, timeout=3600)
def etiquetar_tramos(seq: str, prompts: str, n_esperado: int, tramos: list[dict]) -> dict:
    """Recalcula solo los tramos pedidos (reparar_sellado.py). Devuelve el jsonl de cada uno."""
    d = Path("/tmp") / seq
    (d / "pgm").mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", f"/crudos/{seq}.mkv", "-pix_fmt", "gray",
                    "-f", "image2", str(d / "pgm" / "%06d.pgm")], check=True)
    n = len(list((d / "pgm").glob("*.pgm")))
    if n != n_esperado:
        raise RuntimeError(f"{seq}: {n} cuadros decodificados, esperados {n_esperado}")
    (d / "prompts.json").write_text(prompts)
    sal = []
    for k, t in enumerate(tramos):
        p = subprocess.run(["python", "/sam2/etiquetar.py", str(d), "--modelo", "tiny", "--tam", "512", "--desde", str(t["desde"]),
                            "--hasta", str(t["hasta"]), "--salida", f"t{k}.jsonl"], cwd="/sam2", capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"{seq} tramo {t}: etiquetar.py fallo\n{p.stderr[-1500:]}")
        sal.append({**t, "jsonl": (d / f"t{k}.jsonl").read_text()})
    return dict(seq=seq, tramos=sal)


@app.local_entrypoint()
def reparo(seqs: str, base: str = "estudiantes"):
    fix, dpr = RAIZ / "fixtures" / base, AQUI / "prompts" / base
    args = []
    for s in [x.strip() for x in seqs.split(",") if x.strip()]:
        pr = json.loads((dpr / f"{s}.reparo.json").read_text())
        if pr["tramos"]:
            args.append((s, json.dumps(pr), sum(1 for _ in open(fix / s / "etiquetas_sam2_modal.jsonl")), pr["tramos"]))
    for r in etiquetar_tramos.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("FALLO:", str(r)[-800:])
            continue
        (fix / r["seq"] / "reparo_sam2.json").write_text(json.dumps(r["tramos"]))
        print(r["seq"], "tramos recalculados:", len(r["tramos"]))


@app.function(gpu=GPU, volumes={"/crudos": vol}, timeout=600)
def chequeo() -> dict:
    """Paso de verificacion: GPU, SAM 2, checkpoint, etiquetar.py y videos en el volumen."""
    import os
    import torch
    import sam2  # noqa: F401
    return dict(cuda=torch.cuda.is_available(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch=str(torch.__version__), checkpoint=os.path.exists(f"/sam2/checkpoints/{CK}"),
                etiquetar=os.path.exists("/sam2/etiquetar.py"), videos=sorted(os.listdir("/crudos")))


@app.local_entrypoint()
def verificar():
    print(chequeo.remote())
