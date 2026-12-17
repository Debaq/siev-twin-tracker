//! Versiones rapidas de filtros de `imageproc` que usa el detector, con el
//! MISMO resultado bit a bit (pruebas contra `imageproc` abajo):
//!
//! - `suavizar_gauss` = `imageproc::filter::gaussian_blur_f32`: mismo kernel,
//!   mismas operaciones f32 en el mismo orden por pixel (horizontal, truncado
//!   a u8, vertical), pero recorriendo filas contiguas para que el compilador
//!   vectorice. Rust no fusiona multiplicacion y suma (sin FMA implicito), asi
//!   que cada pixel da el mismo f32.
//! - `dilatar` / `erosionar` / `cerrar` = `imageproc::morphology::*_mut` con
//!   `Norm::LInf` sobre imagenes binarias 0/255: la distancia L-infinito <= k
//!   equivale a maximo / minimo en la ventana (2k+1)x(2k+1) recortada al borde
//!   (fuera de la imagen no cuenta como fondo ni como figura). Separable.
//!
//! Con AVX2 (detectado al ejecutar) el suavizado usa el mismo codigo compilado para
//! AVX2: mas pixeles por instruccion, mismas operaciones por pixel y sin FMA,
//! asi que el resultado no cambia. `SIEV_SIN_AVX=1` fuerza la ruta basica.

use image::GrayImage;

/// La CPU tiene AVX2 y no se pidio la ruta basica (`SIEV_SIN_AVX=1`).
#[cfg(target_arch = "x86_64")]
fn hay_avx2() -> bool {
    static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2.get_or_init(|| {
        !std::env::var("SIEV_SIN_AVX").is_ok_and(|v| v == "1") && std::arch::is_x86_feature_detected!("avx2")
    })
}

/// Kernel gaussiano 1D identico al de `imageproc` (`gaussian_kernel_f32`).
fn kernel_gauss(sigma: f32) -> Vec<f32> {
    let pdf = |x: f32| (sigma * (2.0 * std::f32::consts::PI).sqrt()).recip() * (-x.powi(2) / (2.0 * sigma.powi(2))).exp();
    let radio = (2.0 * sigma).ceil() as usize;
    let mut k = vec![0.0f32; 2 * radio + 1];
    for i in 0..radio + 1 {
        let v = pdf(i as f32);
        k[radio + i] = v;
        k[radio - i] = v;
    }
    let suma: f32 = k.iter().sum();
    k.iter_mut().for_each(|x| *x /= suma);
    k
}

/// Conversion f32 -> u8 de `imageproc` (`Clamp`): trunca, satura en 0 y 255.
#[inline(always)]
fn a_u8(x: f32) -> u8 {
    if x < 255.0 {
        if x > 0.0 { x as u8 } else { 0 }
    } else {
        255
    }
}

/// Igual a `imageproc::filter::gaussian_blur_f32(img, sigma)` (bit a bit).
pub fn suavizar_gauss(img: &GrayImage, sigma: f32) -> GrayImage {
    #[cfg(target_arch = "x86_64")]
    if hay_avx2() {
        // SAFETY: la CPU tiene AVX2 (`hay_avx2`).
        return unsafe { suavizar_gauss_avx2(img, sigma) };
    }
    suavizar_gauss_base(img, sigma)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn suavizar_gauss_avx2(img: &GrayImage, sigma: f32) -> GrayImage {
    suavizar_gauss_base(img, sigma)
}

#[inline(always)]
fn suavizar_gauss_base(img: &GrayImage, sigma: f32) -> GrayImage {
    assert!(sigma > 0.0, "sigma must be > 0.0");
    let k = kernel_gauss(sigma);
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut out = GrayImage::new(w as u32, h as u32);
    if w == 0 || h == 0 {
        return out;
    }
    let r = k.len() / 2;
    let src = img.as_raw();

    // Horizontal: fila con bordes replicados (continuidad) en f32. El
    // intermedio se trunca a u8 como en imageproc y se guarda ya como f32
    // (mismo valor) para no convertirlo de nuevo en cada coeficiente vertical.
    let mut medio = vec![0f32; w * h];
    let mut pad = vec![0f32; w + 2 * r];
    let mut acc = vec![0f32; w];
    for y in 0..h {
        let fila = &src[y * w..(y + 1) * w];
        for (j, p) in pad.iter_mut().enumerate() {
            let x = (j as isize - r as isize).clamp(0, w as isize - 1) as usize;
            *p = fila[x] as f32;
        }
        acc.iter_mut().for_each(|a| *a = 0.0);
        for (i, &ki) in k.iter().enumerate() {
            for (a, &p) in acc.iter_mut().zip(&pad[i..i + w]) {
                *a = *a + p * ki;
            }
        }
        for (m, &a) in medio[y * w..(y + 1) * w].iter_mut().zip(&acc) {
            *m = a_u8(a) as f32;
        }
    }

    // Vertical sobre el intermedio u8, fila por fila de salida.
    let dst: &mut [u8] = &mut out;
    for y in 0..h {
        acc.iter_mut().for_each(|a| *a = 0.0);
        for (i, &ki) in k.iter().enumerate() {
            let yy = (y as isize + i as isize - r as isize).clamp(0, h as isize - 1) as usize;
            for (a, &p) in acc.iter_mut().zip(&medio[yy * w..(yy + 1) * w]) {
                *a = *a + p * ki;
            }
        }
        for (d, &a) in dst[y * w..(y + 1) * w].iter_mut().zip(&acc) {
            *d = a_u8(a);
        }
    }
    out
}

/// Maximo (o minimo) en la ventana de radio `k` recortada al borde, separable.
/// (Con AVX2 no gana: imagenes chicas; medido 03-12-2026.)
fn ventana<const MAXIMO: bool>(img: &mut GrayImage, k: usize) {
    let maximo = MAXIMO;
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 || k == 0 {
        return;
    }
    // imageproc topa la distancia en ancho + alto: si eso ya es <= k, la
    // dilatacion pinta todo y la erosion borra todo (solo en imagenes diminutas).
    if w + h <= k {
        img.iter_mut().for_each(|p| *p = if maximo { 255 } else { 0 });
        return;
    }
    let op = |a: u8, b: u8| if MAXIMO { a.max(b) } else { a.min(b) };
    let datos: &mut [u8] = &mut *img;
    // Horizontal en un buffer aparte.
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let fila = &datos[y * w..(y + 1) * w];
        let salida = &mut tmp[y * w..(y + 1) * w];
        salida.copy_from_slice(fila);
        for d in 1..=k.min(w - 1) {
            // vecino a la izquierda (x - d) y a la derecha (x + d), donde existan
            for (s, &v) in salida[d..].iter_mut().zip(&fila[..w - d]) {
                *s = op(*s, v);
            }
            for (s, &v) in salida[..w - d].iter_mut().zip(&fila[d..]) {
                *s = op(*s, v);
            }
        }
    }
    // Vertical de tmp a la imagen.
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(k), (y + k).min(h - 1));
        let salida = &mut datos[y * w..(y + 1) * w];
        salida.copy_from_slice(&tmp[y0 * w..(y0 + 1) * w]);
        for yy in y0 + 1..=y1 {
            for (s, &v) in salida.iter_mut().zip(&tmp[yy * w..(yy + 1) * w]) {
                *s = op(*s, v);
            }
        }
    }
}

/// Igual a `imageproc::morphology::dilate_mut(img, Norm::LInf, k)` en imagenes 0/255.
pub fn dilatar(img: &mut GrayImage, k: u8) {
    ventana::<true>(img, k as usize);
}

/// Igual a `imageproc::morphology::erode_mut(img, Norm::LInf, k)` en imagenes 0/255.
pub fn erosionar(img: &mut GrayImage, k: u8) {
    ventana::<false>(img, k as usize);
}

/// Igual a `imageproc::morphology::close_mut(img, Norm::LInf, k)` en imagenes 0/255.
pub fn cerrar(img: &mut GrayImage, k: u8) {
    dilatar(img, k);
    erosionar(img, k);
}

/// Binariza: 255 donde `fuente <= umbral`, 0 en el resto (mismo tamaño).
pub fn binarizar(fuente: &GrayImage, umbral: u8, destino: &mut GrayImage) {
    debug_assert_eq!(fuente.dimensions(), destino.dimensions());
    for (d, &s) in destino.iter_mut().zip(fuente.iter()) {
        *d = if s <= umbral { 255 } else { 0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    use imageproc::distance_transform::Norm;

    fn azar(s: &mut u64) -> u32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 33) as u32
    }

    /// Tamaños chicos (bordes, kernel mas grande que la imagen) y tipicos.
    fn tamanos(s: &mut u64) -> Vec<(u32, u32)> {
        let mut v = vec![(1, 1), (1, 7), (7, 1), (2, 3), (5, 5), (11, 11), (12, 40), (40, 12)];
        for _ in 0..60 {
            v.push((1 + azar(s) % 200, 1 + azar(s) % 160));
        }
        v
    }

    #[test]
    fn suavizado_igual_a_imageproc() {
        let mut s = 99u64;
        for (w, h) in tamanos(&mut s) {
            // Ruido, escalones y degradados.
            let modo = azar(&mut s) % 3;
            let img = GrayImage::from_fn(w, h, |x, y| {
                Luma([match modo {
                    0 => (azar(&mut s) % 256) as u8,
                    1 => if (x / 7 + y / 5) % 2 == 0 { 30 } else { 220 },
                    _ => ((x * 3 + y * 5) % 256) as u8,
                }])
            });
            for sigma in [0.5f32, 1.0, 1.7, 2.5, 3.3] {
                let a = suavizar_gauss(&img, sigma);
                let b = imageproc::filter::gaussian_blur_f32(&img, sigma);
                assert_eq!(a.as_raw(), b.as_raw(), "{w}x{h} sigma {sigma} modo {modo}");
                // la ruta basica (sin AVX2) da lo mismo
                let c = suavizar_gauss_base(&img, sigma);
                assert_eq!(c.as_raw(), b.as_raw(), "base {w}x{h} sigma {sigma} modo {modo}");
            }
        }
    }

    #[test]
    fn morfologia_igual_a_imageproc() {
        let mut s = 7u64;
        for (w, h) in tamanos(&mut s) {
            let dens = 1 + azar(&mut s) % 9;
            let img = GrayImage::from_fn(w, h, |_, _| Luma([if azar(&mut s) % 10 < dens { 255 } else { 0 }]));
            for k in [1u8, 2, 3] {
                let (mut a, mut b) = (img.clone(), img.clone());
                dilatar(&mut a, k);
                imageproc::morphology::dilate_mut(&mut b, Norm::LInf, k);
                assert_eq!(a.as_raw(), b.as_raw(), "dilatar {w}x{h} k {k}");
                let (mut a, mut b) = (img.clone(), img.clone());
                erosionar(&mut a, k);
                imageproc::morphology::erode_mut(&mut b, Norm::LInf, k);
                assert_eq!(a.as_raw(), b.as_raw(), "erosionar {w}x{h} k {k}");
                let (mut a, mut b) = (img.clone(), img.clone());
                cerrar(&mut a, k);
                imageproc::morphology::close_mut(&mut b, Norm::LInf, k);
                assert_eq!(a.as_raw(), b.as_raw(), "cerrar {w}x{h} k {k}");
            }
        }
        // Todo figura y todo fondo.
        for v in [0u8, 255] {
            let img = GrayImage::from_pixel(30, 20, Luma([v]));
            let (mut a, mut b) = (img.clone(), img.clone());
            cerrar(&mut a, 2);
            imageproc::morphology::close_mut(&mut b, Norm::LInf, 2);
            assert_eq!(a.as_raw(), b.as_raw(), "plana {v}");
        }
    }
}
