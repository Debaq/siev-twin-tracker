//! Circulo inscrito: la pupila dentro de una mancha oscura que no es redonda.
//!
//! Con la imagen oscura la pupila (gris ~1) se pega a la sombra del parpado,
//! igual de oscura: ningun umbral las separa y la mancha pupila + parpado no
//! pasa los filtros de forma, o pasa con el centroide corrido hacia el parpado.
//! El circulo mas grande que cabe en la mancha cerca de la posicion esperada
//! es la pupila; su centro se ajusta despues con el borde propio de la pupila.

use image::GrayImage;

/// Busca en `mascara` (blanco = oscuro) el circulo inscrito mas grande, pesado
/// por cercania a `pred` (coordenadas de la mascara), y lo ajusta a su borde.
/// Devuelve (cx, cy, radio) en coordenadas de la mascara, o None si el radio
/// no queda entre 0,6 y 1,5 veces `r_esp`.
pub fn circulo_inscrito(mascara: &GrayImage, pred: (f32, f32), r_esp: f32) -> Option<(f32, f32, f32)> {
    let (w, h) = (mascara.width() as usize, mascara.height() as usize);
    if w < 8 || h < 8 || r_esp < 2.0 {
        return None;
    }
    // Huecos rellenos (reflejo corneal dentro de la pupila): fondo es solo lo
    // que se alcanza desde el borde de la ventana sin cruzar la mancha.
    let m: Vec<u8> = {
        let r = mascara.as_raw();
        let mut fuera = vec![false; w * h];
        let mut pila: Vec<usize> = Vec::new();
        for x in 0..w {
            pila.push(x);
            pila.push((h - 1) * w + x);
        }
        for y in 0..h {
            pila.push(y * w);
            pila.push(y * w + w - 1);
        }
        while let Some(i) = pila.pop() {
            if fuera[i] || r[i] > 128 {
                continue;
            }
            fuera[i] = true;
            let (x, y) = (i % w, i / w);
            if x > 0 { pila.push(i - 1); }
            if x + 1 < w { pila.push(i + 1); }
            if y > 0 { pila.push(i - w); }
            if y + 1 < h { pila.push(i + w); }
        }
        fuera.iter().map(|&f| if f { 0 } else { 255 }).collect()
    };
    let m = &m[..];
    // Distancia chamfer 3-4 al fondo; fuera de la ventana cuenta como fondo.
    const INF: u16 = u16::MAX / 2;
    let mut d: Vec<u16> = m.iter().map(|&v| if v > 128 { INF } else { 0 }).collect();
    let at = |x: usize, y: usize| y * w + x;
    for y in 0..h {
        for x in 0..w {
            let i = at(x, y);
            if d[i] == 0 {
                continue;
            }
            let mut v = d[i];
            v = v.min(if x > 0 { d[i - 1] + 3 } else { 3 });
            v = v.min(if y > 0 { d[i - w] + 3 } else { 3 });
            v = v.min(if x > 0 && y > 0 { d[i - w - 1] + 4 } else { 4 });
            v = v.min(if x + 1 < w && y > 0 { d[i - w + 1] + 4 } else { 4 });
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = at(x, y);
            if d[i] == 0 {
                continue;
            }
            let mut v = d[i];
            v = v.min(if x + 1 < w { d[i + 1] + 3 } else { 3 });
            v = v.min(if y + 1 < h { d[i + w] + 3 } else { 3 });
            v = v.min(if x + 1 < w && y + 1 < h { d[i + w + 1] + 4 } else { 4 });
            v = v.min(if x > 0 && y + 1 < h { d[i + w - 1] + 4 } else { 4 });
            d[i] = v;
        }
    }
    // Maximo pesado por cercania (como el puntaje del detector).
    let sigma = (2.5 * r_esp).max(15.0);
    let (mut mejor, mut bx, mut by) = (0.0f32, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let r = d[at(x, y)] as f32 / 3.0;
            if r < 0.6 * r_esp {
                continue;
            }
            let d2 = (x as f32 - pred.0).powi(2) + (y as f32 - pred.1).powi(2);
            let p = r * (0.3 + 0.7 * (-d2 / (2.0 * sigma * sigma)).exp());
            if p > mejor {
                mejor = p;
                bx = x;
                by = y;
            }
        }
    }
    if mejor == 0.0 {
        return None;
    }
    let r0 = d[at(bx, by)] as f32 / 3.0 + 0.5;
    if r0 > 1.5 * r_esp {
        return None;
    }
    let (cx0, cy0) = (bx as f32, by as f32);
    // Borde propio: pixeles de la mancha con un vecino de fondo, a 0,85-1,35 r0
    // del centro y lejos del borde de la ventana (alli la mancha sigue afuera).
    let mut pts: Vec<(f32, f32)> = Vec::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = at(x, y);
            if m[i] <= 128 {
                continue;
            }
            if m[i - 1] > 128 && m[i + 1] > 128 && m[i - w] > 128 && m[i + w] > 128 {
                continue;
            }
            let dd = ((x as f32 - cx0).powi(2) + (y as f32 - cy0).powi(2)).sqrt();
            if dd >= 0.85 * r0 && dd <= 1.35 * r0 + 1.0 {
                pts.push((x as f32, y as f32));
            }
        }
    }
    let (mut c, mut r) = ((cx0, cy0), r0);
    // Ajuste de circulo (Kasa) con dos recortes de puntos lejanos.
    for _ in 0..3 {
        if pts.len() < 12 {
            break;
        }
        let Some((fx, fy, fr)) = ajustar_circulo(&pts) else { break };
        if ((fx - cx0).powi(2) + (fy - cy0).powi(2)).sqrt() > 0.4 * r0 || (fr - r0).abs() > 0.3 * r0 {
            break;
        }
        c = (fx, fy);
        r = fr;
        pts.retain(|p| (((p.0 - fx).powi(2) + (p.1 - fy).powi(2)).sqrt() - fr).abs() <= 2.0);
    }
    if r < 0.6 * r_esp || r > 1.5 * r_esp {
        return None;
    }
    Some((c.0, c.1, r))
}

/// Circulo por minimos cuadrados algebraicos (Kasa).
fn ajustar_circulo(pts: &[(f32, f32)]) -> Option<(f32, f32, f32)> {
    let n = pts.len() as f64;
    let (mx, my) = pts.iter().fold((0.0f64, 0.0f64), |a, p| (a.0 + p.0 as f64, a.1 + p.1 as f64));
    let (mx, my) = (mx / n, my / n);
    let (mut suu, mut svv, mut suv, mut suuu, mut svvv, mut suvv, mut svuu) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let (u, v) = (p.0 as f64 - mx, p.1 as f64 - my);
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return None;
    }
    let (b1, b2) = (0.5 * (suuu + suvv), 0.5 * (svvv + svuu));
    let uc = (b1 * svv - b2 * suv) / det;
    let vc = (b2 * suu - b1 * suv) / det;
    let r = (uc * uc + vc * vc + (suu + svv) / n).sqrt();
    Some(((uc + mx) as f32, (vc + my) as f32, r as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    /// Disco de radio 20 en (60, 70) pegado a una franja de 16 px arriba (parpado).
    fn disco_con_franja() -> GrayImage {
        GrayImage::from_fn(160, 140, |x, y| {
            let disco = (x as f32 - 60.0).powi(2) + (y as f32 - 70.0).powi(2) <= 400.0
                && (x as f32 - 66.0).powi(2) + (y as f32 - 68.0).powi(2) > 9.0; // reflejo
            let franja = (40..56).contains(&y) && (20..150).contains(&x);
            Luma([if disco || franja { 255 } else { 0 }])
        })
    }

    #[test]
    fn separa_la_pupila_de_la_franja() {
        let (cx, cy, r) = circulo_inscrito(&disco_con_franja(), (62.0, 66.0), 20.0).unwrap();
        assert!((cx - 60.0).abs() < 1.5 && (cy - 70.0).abs() < 1.5, "centro {cx} {cy}");
        assert!((r - 20.0).abs() < 2.0, "radio {r}");
    }

    #[test]
    fn rechaza_tamano_ajeno() {
        assert!(circulo_inscrito(&disco_con_franja(), (60.0, 70.0), 50.0).is_none());
    }
}
