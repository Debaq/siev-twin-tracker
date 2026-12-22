# Third-party code and large data (not in the repository)

## PuRe and PuReST (comparison)

Reference implementations by Santini et al., non-commercial licence, used unmodified:

    git clone https://github.com/tcsantini/eyerec.git externos/eyerec
    git -C externos/eyerec checkout ec4ebfab479e8d31a5254b8a2e89a21ff8463969   # version used in the paper

They need OpenCV 4 (they do not build with OpenCV 5). We used OpenCV 4.10 from conda-forge:

    micromamba create -p externos/env -c conda-forge opencv=4.10 cmake cxx-compiler
    EYEREC_DIR=$PWD/externos/eyerec OPENCV_PREFIX=$PWD/externos/env ./reproduce.sh build

This builds `externos/build_pure/correr_pure` (offline, per frame) and, on request, `vivo_pure`
(live from the mask camera; needs OpenCV with highgui and V4L2).

## DeepVOG (comparison)

Published weights, not retrained, GPL-3.0; the patch only restores compatibility with current numpy and matplotlib:

    git clone https://github.com/pydsgz/DeepVOG.git externos/DeepVOG
    git -C externos/DeepVOG checkout $(cat tools/comparacion/deepvog/DEEPVOG_COMMIT)
    git -C externos/DeepVOG apply ../../tools/comparacion/deepvog/compatibilidad_deepvog.patch
    python tools/comparacion/deepvog/correr_deepvog.py <recording>/crudo.mkv <out> <seq> region   # Mark1
    python tools/comparacion/deepvog/correr_deepvog_pub.py lpw <video.avi> <out.csv>              # LPW

It needs TensorFlow (2.20 used) and scikit-image; about 0.7 s per eye on a laptop CPU.

## Public datasets

- LPW (Tonsen et al. 2016): download and unpack so that `<dir>/LPW/<person>/<video>.avi|.txt` exist,
  then `./reproduce.sh lpw <dir>/LPW`.
- Świrski et al. 2012: `<dir>/orig/p1-left/frames/*-eye.png` and `pupil-ellipses.txt` per video,
  then `./reproduce.sh swirski <dir>/orig`.

## Synthetic twin, batch 2 (training set of the network)

Rendered sequences (`sint_sueltos_s101` … `s300`: `video.mjpeg`, `verdad.jsonl`, `escena.json`) and the
training arrays made from them (`sintetico_ds_t2/*.npz`), published on Zenodo: [DOI pending].
Unpack into `externos/datos/`.
