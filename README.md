# SIEV twin tracker: pupil tracker, synthetic twin and evaluation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25336053.svg)](https://doi.org/10.5281/zenodo.25336053)

Code, network weights, ground truth and per-frame results for

> N. Baier-Quezada, V. Uribe-Hernández, H. Barrientos-Toledo, C. Vargas-Bustamante, B. Catipillan-Ulloa,
> F. López-Moncada, "A Single-Camera Binocular Videonystagmography Mask and a Hybrid Pupil Tracker Guided by
> a Network Trained Only on Its Synthetic Twin", submitted.

This repository is archived at Zenodo: doi:[10.5281/zenodo.25336053](https://doi.org/10.5281/zenodo.25336053) (all versions; v1.0.0 is
doi:[10.5281/zenodo.25336054](https://doi.org/10.5281/zenodo.25336054)).

Everything needed to check the numbers of the paper is here, except the videos of the volunteers' eyes
(see [Data that is not public](#data-that-is-not-public)). Licences: code PolyForm Noncommercial 1.0.0,
weights and data CC BY-NC 4.0, Blender scripts GPL-3.0 — see [LICENSE.md](LICENSE.md). Commercial use
needs a separate licence.

Code comments, variable names and the internal protocol notes are in Spanish.

## Quick check (no video, a few minutes)

```bash
pip install numpy matplotlib opencv-python-headless   # Python 3.10+
./reproduce.sh evaluate
```

Recomputes, from the released per-frame outputs and the SAM 2 ground truth, Table II (both open-eye
rules), the first sealed measurement on E01–E08, Table III (PuReST operating points and our closed-eye gate
applied to PuReST), the rule sensitivity, the paired statistics (bootstrap CI, exact Wilcoxon, Holm),
Figs. 5–7 and S11 and the manual validation of the SAM 2 truth (two annotators, Section VI-A), and compares each
regenerated file with the released one (`OK` / `DIFF`). `JOBS=<n>` sets how many evaluations run at a time.

## What reproduces what

| Paper | Command | Needs |
|---|---|---|
| Table II, Table III, statistics, Figs. 5–7 | `./reproduce.sh evaluate` | this repository |
| Manual validation of the truth (Section VI-A) | `./reproduce.sh evaluate` | this repository |
| Moving-eye twin (Sections VII-D, VII-F, Tables S9, S10) | `./reproduce.sh evaluate` | this repository |
| Fig. S11 and LPW numbers | `./reproduce.sh lpw <LPW>/LPW` | LPW download; PuRe/PuReST built for their curves |
| Świrski numbers | `./reproduce.sh swirski <swirski>/orig` | Świrski et al. download |
| Tracker outputs on the Mark1 (the `siev/` and `sinred/` traces) | `./reproduce.sh mark1 <recordings>` | the recordings (not public) |
| PuRe and PuReST on the Mark1 (`pure/`, `purest/`) | `tools/comparacion/correr_pure_region.sh <recordings> <out>` | the recordings (not public), PuRe/PuReST built |
| DeepVOG outputs (`deepvog/`) | `tools/comparacion/deepvog/` | DeepVOG (see `externos/README.md`); the recordings or the public datasets |
| Network only (`red/`) | `examples/red_sola.rs` | the recordings (not public) |
| Timing and live load (R4) | `tools/comparacion/medir_recursos.sh` | the Mark1 mask on a V4L2 device |
| Network r06a | see [Training](#training-the-network) | synthetic batch 2 (Zenodo), a GPU |
| Synthetic twin | `tools/sintetico/render.sh` (local) or `modal_render.py` | Blender 5.3 |
| SAM 2 ground truth | `tools/sam2/` | the recordings, SAM 2.1 tiny, a GPU |
| Figs. 1–4 (images) | `docs/paper1/manuscrito/figuras.py` with `SIEV_VIDEOS`, `SIEV_SINTETICO`, `SIEV_SINTETICO_DS` | recordings and synthetic set |

Checked before release, on the machine used for the paper (Linux x86-64, rustc 1.100.0):

- `./reproduce.sh evaluate`: every file identical to the released one.
- The tracker built from this repository, run with the frozen configuration on volunteer E09, gives a
  per-frame output that is **bit-identical** to `data/measure2_E09-E16/siev/E09.jsonl`.
- `./reproduce.sh swirski`: identical to `data/swirski/swirski.txt`.
- `./reproduce.sh lpw` (conversion, tracker and evaluation, persons 1–22): identical to `data/lpw/lpw.txt`.

Floating-point results are bit-exact only for the pinned toolchain and target (`rust-toolchain.toml`,
`Cargo.lock`); another toolchain may differ in the last bits.

## Layout

```
crates/siev-tracking/   tracker: decoding, eye boxes, network (siev_ojo.rs), ellipse edge (elipse.rs),
                        glint and eyelid handling, nystagmus analysis; examples/ holds the programs run
                        in the paper (nistagmo_pgm = Mark1 bench, reprocesar = LPW/Świrski, vivo_siev = live)
crates/zune-jpeg/       zune-jpeg 0.4.21 with colour decoding skipped (identical luma output, faster)
model/                  r06a weights (.bin for the tracker, .onnx), training log, metrics, per-epoch history
tools/sintetico/        synthetic twin (Blender + bpy): scene, randomisation per seed, camera chain
tools/modelo_ojo/       conversion of renders to training arrays, training script, weight export
tools/sam2/             SAM 2.1 ground truth: clicks without the tracker, repair after blinks, review
tools/comparacion/      running and evaluating the four methods; PuRe/PuReST drivers (C++)
tools/dataset/          LPW and Świrski converted to the Mark1 layout
tools/validacion_manual/ blinded manual-annotation sample (Annotix) and its comparison with SAM 2;
                        revisar_cerrados.py: local page for the hand review of the closed-eye class
docs/paper1/MEDIDAS.md  measurement protocol, written and frozen before each sealed measurement
data/truth_sam2/        SAM 2 ground truth per recording (pupil and iris ellipses, opening), E01–E16;
                        closed_review.json: hand review of the closed-eye class of E09–E16 (Section VI-A)
data/manual_validation/ pupil polygons of two independent annotators on 320 random frames (no images), the
                        frame key and the comparison with SAM 2
data/measure1_E01-E08/  first sealed measurement (earlier tracker version), outputs of the four methods
data/measure2_E09-E16/  frozen solution measured once: outputs of the six methods, tables, revision analyses;
                        closed_reviewed/ = the same tables with the reviewed closed-eye class (the paper's results)
data/twin_batch1/       moving-eye twin: exact truth of the 100 sequences and outputs of the trackers (DeepVOG on the
                        40 nystagmus and hard-face sequences)
data/lpw/, data/swirski/ outputs on the public datasets
```

`siev/` is our tracker, `sinred/` the same pipeline with the network replaced by fixed boxes,
`red/` the network alone, `pure/` and `purest/` the authors' implementations and `deepvog/` DeepVOG with its published
weights, one file per eye (`_od` / `_oi`). On E09–E16 PuRe, PuReST and DeepVOG run on the same 360×270 eye region as
our tracker. Version 1.0.0 had PuRe and PuReST on the 480×540 eye half and no DeepVOG; its outputs for our tracker
are the same as here.
The `corrida_original.sh` files are the exact commands run at the time, kept as a record; paths were
replaced by placeholders.

## Protocol

The tracker, its configuration, the open-eye rule and the evaluation were frozen in a commit before the
tracker was run on E09–E16, and run once (`docs/paper1/MEDIDAS.md`, section "Segunda medida"). In the
development repository the detector is at commit `20de6af` and the frozen solution at `59d0a4e`; this
repository is a copy of the tracking crate and tools at that state (later commits only added analysis
programs, which are included). Frozen configuration:

```
SIEV_GEOM_APP=1 SIEV_MEJORAS=reflejos,semilla,elipse,eloff,refosc,elcentro
SIEV_EL_RAYOS=180 SIEV_EL_ITER=300 SIEV_EL_RATIO=0.5 SIEV_EL_CAMBIO=0.04
SIEV_SEM_MESETA=0.9 SIEV_IA_CADA=1 SIEV_IA=model/siev_ojo_r06a.bin   (network threshold 0.5)
```

The runs of the measurement also had `reflejo_relativo`, the application's corneal-reflex module, switched on:
the options of `nistagmo_pgm` were matched as substrings of `SIEV_MEJORAS`, so `reflejos` turned it on too. It acts
on the output only (the `origen` and `filtered_*` fields of the released traces) and does not feed back into the
detector. The bench now enables it only when asked by name (`reflejo_rel`); rerunning the eight recordings gives
traces identical to the released ones in every field except `filtered_*` and `origen`. The times in the paper
are without it.

Changes made for the release, none of which affects a result: absolute paths replaced by paths inside the
repository, a test that needs an unreleased clip removed, `evaluar_pure.py` also prints the curve at the
0.66 threshold (the one in Fig. S11), and the statistics, first run inline, written out as
`tools/comparacion/estadistica_mark1.py` with a fixed seed.

### Closed-eye class reviewed after the measurement

Checking the frames of Fig. 4 showed that SAM 2 sometimes keeps an eye without a pupil for several frames
after it reopens. All 4 109 frame-eyes of E09–E16 labelled closed were then reviewed by hand on the images
only, without tracker marks, with `tools/validacion_manual/revisar_cerrados.py` (a local page that shows
every such frame-eye; `--previa` reloads a review), giving `data/truth_sam2/closed_review.json`: the 296 with part of the pupil visible
leave the closed class and do not count; the 52 with the eye open but the pupil hidden or out of the frame
stay. The truth files and the tracker outputs are unchanged. `evaluar_mark1.py --revision-cerrados` applies
the review; `./reproduce.sh evaluate` checks both the original tables (`data/measure2_E09-E16/`) and the
reviewed ones (`data/measure2_E09-E16/closed_reviewed/`, used in the paper). Only the closed-eye counts
change: marks with the eye closed go from 5.3 / 14.7 / 3.2 / 12.2 / 25.2 / 2.9 % to 2.8 / 13.1 / 0.7 / 9.9 / 22.4 / 0.03 % (ours, no
network, network only, PuRe, PuReST, DeepVOG), with the same ranking and the same paired test result.

## Building

```bash
./reproduce.sh build                     # Rust toolchain from rust-toolchain.toml; Linux (V4L2 for live use)
```

PuRe and PuReST are not included; how to get and build them is in [externos/README.md](externos/README.md).
Python tools need numpy and matplotlib; dataset conversion also needs Pillow and OpenCV (`opencv-python`),
and decoding of recordings needs `ffmpeg`.

## Training the network

r06a was trained only on synthetic batch 2 (200 random faces × 30 independent frames, seeds 101–300), on a
T4 GPU through Modal (`tools/modelo_ojo/modal_entrenar.py`). The same run locally:

```bash
python tools/modelo_ojo/entrenar.py --datos externos/datos/sintetico_ds_t2 --out results/entreno \
  --nombre siev_ojo_r06a --epocas 40 --workers 7 \
  --val 'sint_sueltos_s28?,sint_sueltos_s29?,sint_sueltos_s300'
python tools/modelo_ojo/exportar_pesos.py results/entreno/siev_ojo_r06a.onnx results/siev_ojo_r06a.bin  # needs onnx, onnxruntime
```

The exact command and output are in `model/entreno_r06a.log`; the best epoch (29) is chosen on the
validation faces. GPU training is not bit-reproducible; expect small differences in the weights.

## Data that is not public

The Mark1 recordings (16 volunteers, infrared video of the eyes) are not released. Every volunteer gave
written informed consent, including the publication of images of their eyes in the paper. Requests for
research use go to the corresponding author and are answered within what each volunteer's consent allows.
All numbers derived from them (ground truth and per-frame outputs of every method) are in `data/`.

## Contact

Nicolás Baier-Quezada, Escuela de Tecnología Médica, Sede Puerto Montt, Universidad Austral de Chile —
david.avila@uach.cl
